"""Metrics separate next-token modeling, routing and correctness of generated answers."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import math

import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
import numpy as np

from corpus import read_part, windows, evaluate
from exchange import dump, check, sha, canonical, params_hash
from fetch import digest
from release import verify, read, load_recipe
from model import DOMAINS, Decoder
from generate import route_batch, greedy_batch, BOS, SUFFIX
from problems import evaluation


def count_result(rows):
    n = len(rows)
    wins = sum(r["ok"] for r in rows)
    return dict(correct=wins, n=n, accuracy=round(wins / n, 6))


def math_test(net, tok, split, kind, device, domain):
    items = evaluation(split, kind)
    prompts = [[BOS] + tok.encode(r["prompt"]).ids for r in items]
    outputs = []
    for i in range(0, len(items), 48):
        answer_ids, ends = greedy_batch(net, prompts[i : i + 48], domain, device)
        for row, ids, end in zip(items[i : i + 48], answer_ids, ends):
            text = tok.decode(ids, skip_special_tokens=False).strip()
            outputs.append(dict(**row, prediction=text, eos=end, ok=end and text == row["answer"]))
    per = defaultdict(list)
    for r in outputs:
        per["op_" + r["op"]].append(r)
        per["form_" + r["form"]].append(r)
        if r["op"] == "+":
            per["carry" if r["a"] % 10 + r["b"] % 10 >= 10 else "no_carry"].append(r)
        if r["op"] == "-":
            per["borrow" if r["a"] % 10 < r["b"] % 10 else "no_borrow"].append(r)
    metrics = {**count_result(outputs), "by": {k: count_result(v) for k, v in sorted(per.items())}}
    return metrics, outputs


def route_test(net, tok, story, split, device, standard):
    math = [[BOS] + tok.encode(r["prompt"].removesuffix(SUFFIX)).ids for r in evaluation(split)]
    positions = np.flatnonzero(story == BOS)
    texts = [story[i : i + len(p)].astype(int).tolist() for i, p in zip(positions, math)]
    report = {}
    simple = 0
    for d, rows in [("story", texts), ("math", math)]:
        scores = torch.cat([route_batch(net, rows[i : i + 16], device) for i in range(0, len(rows), 16)])
        checks = (scores.argmin(1) == DOMAINS.index(d)).tolist()
        report[d] = dict(correct=sum(checks), n=len(rows), accuracy=round(sum(checks) / len(rows), 6))
        simple += sum(any(19 <= token <= 28 for token in p) == (d == "math") for p in rows)
        if d == "math":
            exact = sum(valid and r["ok"] for valid, r in zip(checks, standard, strict=True))
            report["math_and_answer"] = dict(
                correct=exact, n=len(rows), accuracy=round(exact / len(rows), 6)
            )
    report["any_digit_control"] = dict(
        correct=simple, n=len(math) + len(texts), accuracy=round(simple / (len(math) + len(texts)), 6)
    )
    return report


def local_baseline(folder):
    contract = read(folder / "contract.json")
    mode = folder.name
    check(mode in ("joint", "dense"), "Expected baseline directory")
    model = Decoder(load_recipe(contract).model, DOMAINS if mode == "joint" else ("dense",))
    weights = load_file(str(folder / "model.safetensors"))
    model.load_state_dict(weights)
    last = sorted((folder / "blocks").glob("*.json"))[-1]
    check(params_hash(weights) == read(last)["model"], "Reference weights mismatch")
    return model.eval(), contract, mode, sha(canonical(read(last)))


def assess(
    folder,
    data,
    out,
    split="dev",
    device="cpu",
    full=False,
    baseline=False,
    update=None,
    math_only=False,
):
    if baseline:
        net, contract, mode, tip = local_baseline(folder)
        tokfile = data / "tokenizer.json"
    else:
        net, info = verify(folder)
        contract = read(folder / "contract.json")
        mode = "pair"
        tip = info["tip"]
        tokfile = folder / "tokenizer.json"
    check(split in ("dev", "test"), "Unsupported split")
    corpus = contract["corpus"]
    check(digest(tokfile) == corpus["tokenizer_sha256"], "Mismatched tokenizer")
    tokenizer = Tokenizer.from_file(str(tokfile))
    results = dict(tip=tip, split=split, mode=mode, device=device, nll={}, math={})
    if update:
        check(not baseline, "Use --update with a pair release")
        from specialize import attach

        meta = attach(net, tip, update)
        results.update(tip=meta["tip"], parent=tip, mode="local-math")
    net.to(device)
    out.mkdir(parents=True, exist_ok=False)
    for d in () if math_only else DOMAINS:
        vector = read_part(data, d, split, corpus)
        if d == "story":
            stories = vector
        batch = windows(vector, net.config.length, None if full else 24576)
        here = d if mode != "dense" else "dense"
        nll = evaluate(net, batch, here, device)
        stats = dict(tokens=batch[0].numel(), nll=round(nll, 6), ppl=round(math.exp(nll), 6))
        if mode != "dense":
            other = DOMAINS[1 - DOMAINS.index(d)]
            other_nll = evaluate(net, batch, other, device)
            stats.update(swapped_nll=round(other_nll, 6))
        results["nll"][d] = stats
        print(d, stats, flush=True)
    for kind in ["standard", "held", "long", "wide", "far"] if full else ["standard"]:
        scores, rows = math_test(
            net, tokenizer, split, kind, device, "dense" if mode == "dense" else "math"
        )
        if kind == "standard":
            standard = rows
        results["math"][kind] = scores
        (out / (kind + ".jsonl")).write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
        print(kind, scores["correct"], "/", scores["n"], flush=True)
    if mode != "dense" and not math_only:
        results["routing"] = route_test(net, tokenizer, stories, split, device, standard)
        print(results["routing"], flush=True)
    dump(out / "metrics.json", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("test", "dev"), default="dev")
    p.add_argument("--full", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--update", type=Path)
    p.add_argument(
        "--math-only", action="store_true", help="Recreate numeric tests without downloading the corpus"
    )
    a = p.parse_args()
    if not a.data and (a.baseline or not a.math_only):
        p.error("Supply --data or run the packaged release with --math-only")
    torch.set_num_threads(3)
    assess(a.model, a.data, a.out, a.split, a.device, a.full, a.baseline, a.update, a.math_only)
