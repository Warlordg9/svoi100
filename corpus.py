"""Both reference runs and peer runs use identical deterministic token windows."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from exchange import check
from checksums import digest


def read_part(root: Path, domain, split, meta, verify=True):
    key = f"{domain}.{split}"
    path = root / (key + ".bin")
    info = meta["parts"][key]
    if verify:
        check(digest(path) == info["sha256"], f"{key} hash mismatch")
    v = np.memmap(path, mode="r", dtype="<u2")
    check(len(v) == info["tokens"], "Bad token file length")
    return v


class Batches:
    def __init__(self, vector, batch, length, seed):
        self.v = vector
        self.batch = batch
        self.length = length
        self.seed = seed
        self.per_epoch = (len(vector) - length) // (length * batch)
        check(self.per_epoch > 0, "Need more tokens for one training batch")
        self.starts = None
        self.epoch = -1
        self.indices = np.arange(length + 1)

    def offsets(self, step):
        epoch, pos = divmod(step, self.per_epoch)
        if epoch != self.epoch:
            rng = np.random.default_rng(self.seed + epoch)
            self.starts = (
                rng.permutation(self.per_epoch * self.batch) * self.length + rng.integers(0, self.length)
            ).reshape(-1, self.batch)
            self.epoch = epoch
        return self.starts[pos]

    def materialize(self, starts, device):
        seq = self.v[starts[:, None] + self.indices].astype(np.int64)
        return torch.from_numpy(seq).to(device)

    def get(self, step, device):
        return self.materialize(self.offsets(step), device)


def windows(v, length, max_tokens=None):
    n = (len(v) - 1) // length
    if max_tokens is not None:
        n = min(n, max_tokens // length)
    check(n > 0, "Empty eval")
    span = np.array(v[: n * length + 1], dtype=np.int64)
    xx = torch.from_numpy(span[:-1].reshape(n, length))
    yy = torch.from_numpy(span[1:].reshape(n, length))
    return xx, yy


@torch.no_grad()
def evaluate(net, data, domain, device, batch=12):
    x, y = data
    total = 0.0
    for i in range(0, len(x), batch):
        bx = x[i : i + batch].to(device)
        by = y[i : i + batch].to(device)
        total += net.loss(bx, by, domain).item() * len(bx)
    return total / len(x)
