"""Training and evaluation for controlled local and two-party experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

import torch
from safetensors.torch import save_file, load_file

from model import Config
from exchange import VERSION, canonical, check, flatten


@dataclass(frozen=True)
class Recipe:
    model: Config
    steps: int
    story_batch: int
    math_batch: int
    interval: int
    codec: str
    seed: int
    peak: float
    warmup: int
    eval_every: int
    checkpoint_every: int
    val_tokens: int
    momentum: float = 0.0
    outer_lr: float = 1.0
    ramp: int = 0
    answer_weight: float = 1.0
    stages: tuple = ()

    @property
    def batches(self):
        return dict(story=self.story_batch, math=self.math_batch)

    def __post_init__(self):
        check(
            min(
                self.steps,
                self.story_batch,
                self.math_batch,
                self.interval,
                self.eval_every,
                self.val_tokens,
            )
            > 0,
            "Invalid schedule",
        )
        check(
            0 <= self.momentum < 1
            and 0 < self.outer_lr <= 2
            and self.peak > 0
            and self.warmup >= 0
            and self.val_tokens >= self.model.length
            and self.checkpoint_every >= 0
            and self.ramp >= 0,
            "Invalid optimizer or evaluation parameters",
        )
        check(
            self.answer_weight >= 1 and all(len(s) == 2 and s[0] > 0 and s[1] > 0 for s in self.stages),
            "Invalid loss weighting or communication stages",
        )
        check(self.codec in ("int4", "int8", "fp32"), "Unknown codec")

    def rate(self, step):
        if step < self.warmup:
            return self.peak * (step + 1) / self.warmup
        p = (step - self.warmup) / max(1, self.steps - 1 - self.warmup)
        return self.peak * (0.10 + 0.90 * (1 + math.cos(math.pi * p)) / 2)

    def next_step(self, done):
        # A short, optional synchronized start to prevent early drift.
        h = min(8, self.interval) if done < self.ramp else self.interval
        for first_step, interval in self.stages:
            if done >= first_step:
                h = interval
        end = min([done + h, self.steps] + [s for s, _ in self.stages if s > done])
        for limit in (self.eval_every, self.checkpoint_every):
            if limit:
                end = min(end, (done // limit + 1) * limit)
        return min(end, self.ramp) if done < self.ramp else end

    def next_record(self, done, mode):
        if mode == "peer":
            return self.next_step(done)
        end = min(self.steps, (done // self.eval_every + 1) * self.eval_every)
        if self.checkpoint_every:
            end = min(end, (done // self.checkpoint_every + 1) * self.checkpoint_every)
        return end


def make_contract(recipe, data):
    meta = json.loads((data / "corpus.json").read_text())
    check(meta["vocab"] == recipe.model.vocab, "Vocabulary mismatch")
    return dict(protocol=VERSION, recipe=asdict(recipe), corpus=meta)


def cpu_state(data):
    return {k: v.detach().contiguous().cpu() for k, v in data.items()}


def save_tensor(path, data):
    tmp = path.with_name(path.name + ".part")
    save_file(cpu_state(data), str(tmp))
    tmp.replace(path)


def optim_state(model, opt, avg, private=None):
    result = {f"param.{k}": p for k, p in model.named_parameters()}
    for name, p in model.named_parameters():
        for key, val in opt.state[p].items():
            result[f"opt.{key}.{name}"] = val
    if avg is not None:
        result["avg.error"] = avg.error
        result["avg.velocity"] = avg.velocity
    if private is not None:
        result["private.error"] = private.error
    return result


@torch.no_grad()
def restore(file, model, opt, avg, private=None):
    state = load_file(str(file), device="cpu")
    for name, p in model.named_parameters():
        p.copy_(state.pop(f"param.{name}"))
        for key in ("step", "exp_avg", "exp_avg_sq"):
            value = state.pop(f"opt.{key}.{name}")
            opt.state[p][key] = value if key == "step" else value.to(p.device)
    if avg is not None:
        avg.error = state.pop("avg.error")
        avg.velocity = state.pop("avg.velocity")
        avg.anchor = flatten(avg.shared)
    if private is not None:
        private.error = state.pop("private.error")
        private.anchor = flatten(private.shared)
    check(len(state) == 0, "Unexpected checkpoint entries")


def make_opt(net, r):
    decay, no_decay = [], []
    for name, p in net.named_parameters():
        (no_decay if p.ndim == 1 or name == "word.weight" else decay).append(p)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1), dict(params=no_decay, weight_decay=0.0)],
        lr=r.peak,
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=False,
    )


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def weights_for_answers(labels, importance):
    """Math targets end with 1 to 3 digits and EOS. No access to future inputs in the decoder."""
    digits = (labels >= 19) & (labels <= 28)
    eos = torch.nn.functional.pad(labels == 2, (0, 3))
    answer = digits & (eos[:, 1:-2] | eos[:, 2:-1] | eos[:, 3:])
    return 1.0 + (importance - 1.0) * answer.float()


def step_model(model, opt, batches, index, mode, r, device, amp):
    for group in opt.param_groups:
        group["lr"] = r.rate(index)
    opt.zero_grad(set_to_none=True)
    inputs = {k: v.get(index, device) for k, v in batches.items()}
    active = sum(len(batch) for batch in inputs.values())
    losses = []
    if mode == "dense" and r.answer_weight == 1.0:
        inputs = {"dense": torch.cat(list(inputs.values()))}
    for domain, seq in inputs.items():
        with torch.autocast(device_type=device, enabled=amp, dtype=torch.bfloat16):
            route = "dense" if mode == "dense" else domain
            if domain == "math" and r.answer_weight > 1.0:
                logits = model(seq[:, :-1], route).float()
                labels = seq[:, 1:]
                ce = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), labels.flatten(), reduction="none"
                )
                weight = weights_for_answers(labels, r.answer_weight).flatten()
                loss = (ce * weight).sum() / weight.sum()
            else:
                loss = model.loss(seq[:, :-1], seq[:, 1:], route)
            fraction = len(seq) / active
            scaled = loss * fraction
        scaled.backward()
        losses.append(scaled.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return sum(losses)


def write_metric(root, data):
    with (root / "progress.jsonl").open("ab") as f:
        f.write(canonical(data) + b"\n")
    print(json.dumps(data, ensure_ascii=False), flush=True)
