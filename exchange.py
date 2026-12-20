"""Bounded framing, transport checks, and blockwise quantization. No object deserialization."""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

VERSION = "svoi100-v1"
BLOCK = 128
LIMIT = 128 * 1024 * 1024


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path: Path, obj):
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(canonical(obj) + b"\n")
    tmp.replace(path)


def params_hash(tensors):
    h = hashlib.sha256()
    for name in sorted(tensors):
        x = tensors[name].detach().cpu().contiguous().numpy()
        h.update(canonical([name, list(x.shape), str(x.dtype)]))
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def flatten(shared):
    return torch.cat([shared[k].detach().view(-1) for k in sorted(shared)]).cpu().float()


@torch.no_grad()
def install(shared, flat):
    vec = flat.to(next(iter(shared.values())).device)
    offset = 0
    for name in sorted(shared):
        p = shared[name]
        p.copy_(vec[offset : offset + p.numel()].reshape(p.shape))
        offset += p.numel()
    check(offset == len(vec), "Unexpected shared vector size")


def wire_size(n, codec):
    if codec == "fp32":
        return n * 4
    check(codec in ("int8", "int4"), "Unknown codec")
    groups = (n + BLOCK - 1) // BLOCK
    return groups * (4 + (BLOCK if codec == "int8" else BLOCK // 2))


def pack(x, codec):
    """Fixed block signed quantization. One FP32 scale per 128 parameters."""
    x = x.contiguous().numpy().astype("<f4", copy=False)
    check(x.ndim == 1 and np.isfinite(x).all(), "Non-finite or invalid local update")
    if codec == "fp32":
        return x.tobytes()
    check(codec in ("int8", "int4"), "Unknown codec")
    limit = 127 if codec == "int8" else 7
    if len(x) % BLOCK:
        x = np.pad(x, (0, (-len(x)) % BLOCK))
    blocks = x.reshape(-1, BLOCK)
    scales = np.maximum(np.max(np.abs(blocks), axis=1) / np.float32(limit), np.float32(1e-30))
    q = np.clip(np.rint(blocks / scales[:, None]), -limit, limit).astype(np.int8).reshape(-1)
    if codec == "int4":
        q = (q + 7).astype(np.uint8)
        q = q[0::2] | (q[1::2] << 4)
    return scales.astype("<f4", copy=False).tobytes() + q.tobytes()


def unpack(raw, n, codec):
    check(len(raw) == wire_size(n, codec), "Bad payload length")
    if codec == "fp32":
        v = np.frombuffer(raw, "<f4").copy()
    else:
        groups = (n + BLOCK - 1) // BLOCK
        scales = np.frombuffer(raw, "<f4", count=groups)
        check((scales > 0).all() and np.isfinite(scales).all(), "Invalid block scale")
        if codec == "int8":
            q = np.frombuffer(raw, np.int8, offset=groups * 4)
            check(q.min() >= -127, "Invalid int8 value")
        else:
            code = np.frombuffer(raw, np.uint8, offset=groups * 4)
            q = np.empty(groups * BLOCK, dtype=np.int8)
            q[::2] = code & 15
            q[1::2] = code >> 4
            check(q.max() < 15, "Invalid int4 value")
            q -= 7
        v = (q.reshape(-1, BLOCK) * scales[:, None]).reshape(-1)[:n]
    check(np.isfinite(v).all(), "Non-finite received update")
    return torch.from_numpy(v)


class Averager:
    """Local AdamW + symmetric periodic model averaging of the shared part only."""

    def __init__(self, shared, codec, momentum=0.0, outer_lr=1.0):
        self.shared = shared
        self.codec = codec
        self.anchor = flatten(shared)
        self.error = torch.zeros_like(self.anchor)
        self.velocity = torch.zeros_like(self.anchor)
        self.momentum = momentum
        self.outer_lr = outer_lr

    def proposal(self):
        delta = flatten(self.shared) - self.anchor + self.error
        blob = pack(delta, self.codec)
        decoded = unpack(blob, self.anchor.numel(), self.codec)
        self.error = delta - decoded
        return blob, decoded


def recvall(sock, n):
    out = bytearray(n)
    view = memoryview(out)
    while view:
        used = sock.recv_into(view)
        if not used:
            raise ConnectionError("The other node disconnected. No new round was committed.")
        view = view[used:]
    return bytes(out)


def send(sock, meta, blob=b"", mbps=0.0):
    info = canonical(dict(meta=meta, length=len(blob), sha256=sha(blob)))
    check(len(info) <= 65536 and len(blob) <= LIMIT, "Frame exceeds protocol limit")
    sock.sendall(struct.pack("!I", len(info)) + info)
    if blob and mbps:
        start = time.monotonic()
        for end in range(0, len(blob), 16384):
            part = blob[end : end + 16384]
            due = start + (end + len(part)) * 8 / (mbps * 1e6)
            time.sleep(max(0.0, due - time.monotonic()))
            sock.sendall(part)
    elif blob:
        sock.sendall(blob)
    return 4 + len(info) + len(blob)


def receive(sock, expected):
    size = struct.unpack("!I", recvall(sock, 4))[0]
    check(0 < size <= 65536, "Invalid header length")
    head = json.loads(recvall(sock, size))
    check(type(head["length"]) is int and head["length"] == expected <= LIMIT, "Unexpected payload size")
    data = recvall(sock, expected)
    check(head["sha256"] == sha(data), "Transfer checksum mismatch")
    return head["meta"], data, 4 + size + expected
