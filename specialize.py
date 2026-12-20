"""Independent, reversible expert update after the distributed base is frozen.

Only the original math expert, shared tensors and math.train are needed locally.
Neither the story checkpoint nor a new pair training session is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import math
import time

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

from corpus import read_part
from exchange import check, canonical, sha, dump, params_hash
from fetch import digest
from model import Decoder
from release import read
from training import save_tensor, sync
from problems import extra_training

HERE = Path(__file__).resolve().parent
VERSION = "math-local-v1"


class Correction(nn.Module):
    """Residual to the query, key and value projections, private to the math path."""

    def __init__(self, d, rank):
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, 3 * d, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


def private_parameters(net):
    private = {"ffn." + k: v for k, v in net.experts["math"].named_parameters()}
    if "math" in net.corrections:
        private.update({"aux." + k: v for k, v in net.corrections["math"].named_parameters()})
    return private


def add_private(net, rank):
    c = net.config
    check(type(rank) is int and 0 <= rank <= c.dim, "Bad local rank")
    check("math" not in net.corrections, "Correction already present")
    if rank:
        layers = nn.ModuleList(Correction(c.dim, rank) for _ in range(c.depth))
        net.corrections["math"] = layers.to(net.word.weight.device)


def read_parent(folder, tip=None):
    """Read the math branch of a pinned parent without opening story weights."""
    from release import role_model

    net, contract, info, _ = role_model(folder, "math", tip)
    return net, contract, info


@torch.no_grad()
def attach(net, parent, folder, expected=None):
    """Validate first, then replace only expert FFNs and optional local QKV corrections."""
    meta = read(folder / "record.json")
    identifier = sha(canonical(meta))
    check(
        identifier == (folder / "HEAD").read_text().strip()
        and (expected is None or identifier == expected),
        "Incorrect local release ID",
    )
    check(
        meta["version"] == VERSION and meta["parent"] == parent and meta["domain"] == "math",
        "Update belongs to a different parent or role",
    )
    path = folder / "module.safetensors"
    check(meta["file_sha256"] == digest(path), "Damaged module")
    data = load_file(str(path))
    check(meta["weights"] == params_hash(data), "Inconsistent local weights")
    # Staging protects the live decoder from partial or incompatible replacements.
    staged = Decoder(net.config, ["math"])
    add_private(staged, meta["config"]["rank"])
    expected_keys = private_parameters(staged)
    check(set(data) == set(expected_keys), "Update can only write the math module")
    check(
        all(
            v.dtype == torch.float32 and v.shape == expected_keys[k].shape and torch.isfinite(v).all()
            for k, v in data.items()
        ),
        "Invalid update dimensions",
    )
    for k, v in expected_keys.items():
        v.copy_(data[k])
    device = net.word.weight.device
    net.experts["math"] = staged.experts["math"].to(device)
    if "math" in staged.corrections:
        net.corrections["math"] = staged.corrections["math"].to(device)
    elif "math" in net.corrections:
        del net.corrections["math"]
    net.eval()
    return dict(**meta, tip=identifier)


def local_stream(source, tok, cfg):
    """Rehearse short questions and extend to disjoint pairs of three-digit numbers."""
    extra = cfg.get("extra_rows", 0)
    if not extra:
        return source
    replay = cfg["replay_rows"]
    start = np.flatnonzero(source == 1)
    check(0 < replay <= len(start) and 1 <= extra <= 300000, "Bad replay/extension counts")
    # The original training set was already shuffled. Retain the first complete replay rows.
    prefix = source[: start[replay]] if replay < len(start) else source
    chunks = [prefix]
    lines = []

    def encode():
        ids = [t for row in tok.encode_batch(lines) for t in (1, *row.ids, 2)]
        chunks.append(np.asarray(ids, dtype="<u2"))
        lines.clear()

    for line in extra_training(extra):
        lines.append(line)
        if len(lines) == 512:
            encode()
    if lines:
        encode()
    return np.concatenate(chunks)


class AnswerRows:
    """One entire example per context. Choose loss locations, never provide the answer to the router."""

    def __init__(self, v, tok, length):
        self.v = v
        self.bos, self.eos = np.flatnonzero(v == 1), np.flatnonzero(v == 2)
        marker = tok.encode("\nОтвет:").ids
        check(len(marker) == 3, "Unexpected answer prefix in tokenizer")
        self.colon = np.flatnonzero(
            (v == marker[2]) & (np.roll(v, 1) == marker[1]) & (np.roll(v, 2) == marker[0])
        )
        check(len(self.bos) == len(self.eos) == len(self.colon) > 0, "One suffix per row required")
        lengths = self.eos - self.bos
        check(
            bool(np.all((self.bos < self.colon) & (self.colon < self.eos)))
            and bool(np.all(self.bos[1:] == self.eos[:-1] + 1)),
            "Malformed examples",
        )
        check(
            bool(np.all((self.eos - self.colon >= 3) & (self.eos - self.colon <= 6))),
            "Expect a space and 1-4 digits before EOS",
        )
        self.slots = int((self.eos - self.colon).max())
        self.width = int(lengths.max())
        check(self.width <= length, "Prompt exceeds model window")
        self.steps = np.arange(self.width)
        self.tokens = 0

    def batch(self, indices, rng, device):
        start = self.bos[indices, None]
        end = self.eos[indices, None]
        delimiters = self.colon[indices, None]
        offsets = start + self.steps
        x = self.v[np.minimum(offsets, end)].astype(np.int64)
        x[offsets >= end] = 0
        # One stochastic prefix prediction to retain prompt likelihood for routing.
        prefix = rng.integers(start, delimiters)
        pos = np.concatenate((prefix, delimiters + np.arange(self.slots)), axis=1)
        labels = self.v[np.minimum(pos + 1, end)].astype(np.int64)
        labels[pos >= end] = -100
        positions = np.minimum(pos, end - 1) - start
        self.tokens += int((end - start).sum())
        return tuple(torch.from_numpy(a).to(device) for a in (x, positions, labels))


def rate(cfg, i):
    if i < cfg["warmup"]:
        return cfg["peak"] * (i + 1) / cfg["warmup"]
    p = (i - cfg["warmup"]) / max(1, cfg["steps"] - 1 - cfg["warmup"])
    return cfg["peak"] * (0.08 + 0.92 * (1 + math.cos(math.pi * p)) / 2)


def train(model, data, cfg, out, device, tip=None):
    from assess import math_test

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    net, contract, info = read_parent(model, tip)
    corpus = contract["corpus"]
    v = read_part(data, "math", "train", corpus)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    combined = local_stream(v, tok, cfg)
    rows = AnswerRows(combined, tok, net.config.length)
    print("Selected", len(rows.bos), "rows,", len(combined), "tokens in the local corpus", flush=True)
    check(
        0 < cfg["batch"] <= len(rows.bos)
        and cfg["steps"] > 0
        and cfg["eval_every"] > 0
        and 0 <= cfg["warmup"] < cfg["steps"]
        and 0 < cfg["peak"] < 1
        and cfg["prompt_weight"] >= 0,
        "Invalid local schedule",
    )
    net.requires_grad_(False)
    if cfg["train_ffn"]:
        net.experts["math"].requires_grad_(True)
    add_private(net, cfg["rank"])
    fixed = params_hash(net.shared())
    net.to(device)
    selected = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        selected, lr=cfg["peak"], betas=(0.9, 0.95), weight_decay=0.05, foreach=False
    )
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(rows.bos))
    pointer = 0
    curves = []
    losses = []
    batch = cfg["batch"]
    coeff = torch.tensor([cfg["prompt_weight"]] + [1.0] * rows.slots, device=device)
    for i in range(cfg["steps"]):
        if pointer + batch > len(order):
            order = np.concatenate((order[pointer:], rng.permutation(len(rows.bos))))
            pointer = 0
        x, positions, labels = rows.batch(order[pointer : pointer + batch], rng, device)
        pointer += batch
        net.train()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = rate(cfg, i)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device != "cpu"):
            logits = net(x, "math", last=positions).float()
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(
                labels
            )
            loss = (loss * coeff).sum() / ((labels != -100).float() * coeff).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(selected, 1.0)
        opt.step()
        losses.append(loss.detach())
        if (i + 1) % cfg["eval_every"] == 0 or i + 1 == cfg["steps"]:
            avg = torch.stack(losses).mean().item()
            check(math.isfinite(avg), "Non-finite local loss")
            losses = []
            sync(device)
            score, _ = math_test(net.eval(), tok, "dev", "standard", device, "math")
            wide, _ = math_test(net.eval(), tok, "dev", "wide", device, "math")
            result = dict(step=i + 1, tokens=rows.tokens, loss=round(avg, 6), dev=score, dev_wide=wide)
            curves.append(result)
            elapsed = round(time.perf_counter() - t0, 3)
            print(
                i + 1,
                rows.tokens,
                round(avg, 6),
                "dev",
                score["correct"],
                "wide",
                wide["correct"],
                "/",
                score["n"],
                elapsed,
                "s",
                flush=True,
            )
            with (out / "progress.jsonl").open("ab") as f:
                f.write(canonical(dict(result, wall_s=elapsed)) + b"\n")
    check(params_hash(net.shared()) == fixed, "Frozen core changed")
    path = out / "module.safetensors"
    params = private_parameters(net)
    save_tensor(path, params)
    extra = sum(p.numel() for p in net.corrections.parameters())
    record = dict(
        version=VERSION,
        domain="math",
        parent=info["tip"],
        config=cfg,
        train_tokens=rows.tokens,
        examples=batch * cfg["steps"],
        source_train_sha256=corpus["parts"]["math.train"]["sha256"],
        train_sha256=sha(memoryview(combined).cast("B")),
        corpus_tokens=len(combined),
        corpus_rows=len(rows.bos),
        changed_parameters=sum(p.numel() for p in selected),
        extra_parameters=extra,
        weights=params_hash(params),
        file_sha256=digest(path),
        dev=curves,
    )
    identifier = sha(canonical(record))
    dump(out / "record.json", record)
    (out / "HEAD").write_text(identifier + "\n")
    loaded, _, _ = read_parent(model, info["tip"])
    attach(loaded, info["tip"], out, identifier)
    check(params_hash(private_parameters(loaded)) == params_hash(params), "Reload mismatch")
    dump(
        out / "runtime.json",
        dict(device=device, wall_s=round(time.perf_counter() - t0, 3), tip=identifier),
    )
    print("SAVED", identifier, "extra parameters", extra, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Свой · локальное обновление математики при фиксированной общей части"
    )
    p.add_argument("--model", default=HERE / "weights", type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--config", type=Path, default=HERE / "config/local-math.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    p.add_argument("--tip")
    a = p.parse_args()
    torch.set_num_threads(3)
    train(a.model, a.data, read(a.config), a.out, a.device, a.tip)
