"""One-exchange domain gate. Each role computes its own normalized sufficient statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
from random import Random

import numpy as np
import torch
from tokenizers import Tokenizer

from corpus import read_part
from exchange import check, canonical, dump, sha
from fetch import digest

VERSION = "bpe-ridge-v1"
DIM = 520
N = 24576
RIDGE = 0.001
UPPER = np.triu_indices(DIM)
ROLES = ("story", "math")
WIRE = (len(UPPER[0]) + DIM) * 8


def features(tokens):
    """Start from the user prefix only, excluding BOS, special markers and answer suffix."""
    reduced = []
    runs = 0
    is_number = False
    for value in tokens:
        k = int(value)
        if 19 <= k <= 28:
            if not is_number:
                runs += 1
                reduced.append(19)
            is_number = True
        else:
            reduced.append(k)
            is_number = False
    n = len(reduced)
    check(0 < n <= 256, "Gate expects 1 to 256 input tokens")
    x = np.zeros(DIM, dtype=np.float64)
    x[0] = 1.0
    x[1 + min(runs, 3)] = 1.0
    x[5] = min(1.0, n / 60)
    x[6] = float(reduced[0] == 19)
    x[7] = float(reduced[-1] == 19)
    scale = 1.0 / math.sqrt(n)
    prev = 1
    for j in reduced:
        x[8 + j % 256] += scale if j & 256 == 0 else -scale
        code = 167 * prev + 31 * j + ((prev ^ j) >> 3)
        x[264 + code % 256] += scale if code & 256 == 0 else -scale
        prev = j
    return x


def fragments(stream, limit):
    """Take up to one natural excerpt with at least two nearby digit groups per story."""
    starts = np.flatnonzero(stream == 1)
    ends = np.flatnonzero(stream == 2)
    result = []
    for left, right in zip(starts, ends, strict=True):
        doc = stream[left + 1 : right]
        numeric = (doc >= 19) & (doc <= 28)
        positions = np.flatnonzero(numeric & ~np.r_[False, numeric[:-1]])
        for i, j in zip(positions, positions[1:]):
            if j - i <= 21:
                a = max(0, i - 6)
                b = min(len(doc), j + 9)
                result.append(doc[a:b].astype(int).tolist())
                break
        if len(result) >= limit:
            break
    return result


def examples(role, vector, tokenizer):
    start = np.flatnonzero(vector == 1)
    end = np.flatnonzero(vector == 2)
    check(len(start) == len(end) and len(start) >= N, "Bad training sequence")
    rows = []
    if role == "math":
        mark = tokenizer.encode("\nОтвет:").ids
        for a, b in zip(start[:N], end[:N], strict=True):
            text = vector[a + 1 : b].astype(int).tolist()
            candidates = [i for i in range(len(text) - len(mark) + 1) if text[i : i + len(mark)] == mark]
            check(len(candidates) == 1, "Missing answer delimiter")
            rows.append(text[: candidates[0]])
        return rows, 0
    rows = fragments(vector, N // 2)
    hard = len(rows)
    rng = Random(62108)
    for a, b in zip(start[: N - hard], end[: N - hard], strict=True):
        width = rng.randint(6, 32)
        rows.append(vector[a + 1 : min(b, a + 1 + width)].astype(int).tolist())
    return rows, hard


def statistics(rows, label):
    """Compute one local Gram matrix and the matching target vector."""
    X = np.stack([features(row) for row in rows])
    tx = torch.from_numpy(X)
    A = torch.mm(tx.T, tx).numpy() / len(rows)
    check(np.isfinite(A).all() and np.abs(A).max() < 260, "Nonfinite or invalid Gram matrix")
    b = label * X.mean(axis=0)
    return np.concatenate([A[UPPER], b]).astype("<f8").tobytes()


def unpack(data):
    check(len(data) == WIRE, "Wrong statistics length")
    parts = np.frombuffer(data, dtype="<f8")
    check(np.isfinite(parts).all() and np.abs(parts).max() < 260, "Bad contribution")
    A = np.zeros((DIM, DIM))
    A[UPPER] = parts[:-DIM]
    A.T[UPPER] = parts[:-DIM]
    check(A[0, 0] == 1 and (np.diag(A) >= 0).all(), "Bad diagonal")
    return A, parts[-DIM:]


def solve(parts):
    a0, b0 = unpack(parts[0])
    a1, b1 = unpack(parts[1])
    check(np.allclose(b0, -a0[0], rtol=0, atol=1e-10), "Unexpected story targets")
    check(np.allclose(b1, a1[0], rtol=0, atol=1e-10), "Unexpected arithmetic targets")
    A = (a0 + a1) * 0.5 + np.eye(DIM) * RIDGE
    L = np.linalg.cholesky(A)
    w = np.linalg.solve(L.T, np.linalg.solve(L, (b0 + b1) * 0.5))
    check(np.isfinite(w).all(), "Nonfinite selector")
    return np.round(w, 9)


def contribute(data, role, dest):
    meta = json.loads((data / "corpus.json").read_text())
    tok = data / "tokenizer.json"
    check(digest(tok) == meta["tokenizer_sha256"], "Tokenizer mismatch")
    v = read_part(data, role, "train", meta)
    rows, natural = examples(role, v, Tokenizer.from_file(str(tok)))
    raw = statistics(rows, 1 if role == "math" else -1)
    record = dict(
        version=VERSION,
        domain=role,
        corpus=sha(canonical(meta)),
        tokenizer=digest(tok),
        rows=len(rows),
        with_numbers_selected=natural,
        size=len(raw),
        sha256=sha(raw),
    )
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "statistics.f64").write_bytes(raw)
    dump(dest / "receipt.json", record)
    print(role, len(rows), natural, len(raw), record["sha256"])


def merge(dirs, contract):
    meta = contract["corpus"]
    raw = []
    receipts = []
    for role, d in zip(ROLES, dirs, strict=True):
        r = json.loads((d / "receipt.json").read_text())
        f = d / "statistics.f64"
        check(
            r["domain"] == role and r["version"] == VERSION and r["rows"] == N, "Wrong role or version"
        )
        check(
            r["corpus"] == sha(canonical(meta)) and r["tokenizer"] == meta["tokenizer_sha256"],
            "Wrong corpus",
        )
        check(r["size"] == f.stat().st_size == WIRE, "Bad statistics size")
        part = f.read_bytes()
        check(sha(part) == r["sha256"], "Statistics mismatch")
        raw.append(part)
        receipts.append(r)
    return dict(
        version=VERSION,
        tokenizer=meta["tokenizer_sha256"],
        contributions=receipts,
        ridge=RIDGE,
        weights=solve(raw).tolist(),
    )


def build(story, math_dir, contract, dest):
    model = merge([story, math_dir], json.loads(contract.read_text()))
    dest.mkdir(parents=True, exist_ok=False)
    dump(dest / "model.json", model)
    identity = sha(canonical(model))
    (dest / "HEAD").write_text(identity + "\n")
    print("GATE", identity)


def load_gate(folder, tok, tip=None):
    m = json.loads((folder / "model.json").read_text())
    ident = sha(canonical(m))
    check(
        (folder / "HEAD").read_text().strip() == ident and (tip is None or tip == ident),
        "Selector checksum mismatch",
    )
    check(m["version"] == VERSION and m["tokenizer"] == digest(tok), "Incompatible tokenizer")
    w = np.asarray(m["weights"], dtype=np.float64)
    check(w.shape == (DIM,) and np.isfinite(w).all(), "Invalid gate coefficients")
    return w


def predict(weights, tokens):
    return float(features(tokens) @ weights)


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description="Свой · обучение выбора эксперта за один обмен")
    commands = p.add_subparsers(dest="action", required=True)
    job = commands.add_parser("contribute")
    job.add_argument("role", choices=ROLES)
    job.add_argument("data", type=Path)
    job.add_argument("out", type=Path)
    job = commands.add_parser("merge")
    job.add_argument("story", type=Path)
    job.add_argument("math", type=Path)
    job.add_argument("contract", type=Path)
    job.add_argument("out", type=Path)
    a = p.parse_args()
    if a.action == "contribute":
        contribute(a.data, a.role, a.out)
    else:
        build(a.story, a.math, a.contract, a.out)
