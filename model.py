"""Свой. Decoder with sequence-routed, separately owned SwiGLU modules."""

from __future__ import annotations

import math
import statistics
from functools import lru_cache
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DOMAINS = ("story", "math")


@lru_cache(maxsize=1)
def gaussian_table():
    """Mid-quantiles, rounded before casting. No platform-specific vectorized normals."""
    law = statistics.NormalDist()
    return np.array([round(law.inv_cdf((i + 0.5) / 65536), 6) for i in range(65536)], dtype="<f4")


@dataclass(frozen=True)
class Config:
    vocab: int = 4096
    dim: int = 256
    heads: int = 4
    depth: int = 6
    hidden: int = 704
    length: int = 256
    digit_positions: bool = False

    def __post_init__(self):
        if min(
            self.vocab, self.dim, self.heads, self.depth, self.hidden, self.length
        ) <= 0 or self.dim % (self.heads * 2):
            raise ValueError("Invalid decoder dimensions")


class RMS(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, eps=1e-5)


def rotate(x, cs):
    c, s = cs
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, a * s + b * c), dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.pre = RMS(c.dim)
        self.mid = RMS(c.dim)

    def forward(self, x, cs, correction=None):
        batch, size, dim = x.shape
        normed = self.pre(x)
        qkv = self.qkv(normed)
        if correction is not None:
            qkv = qkv + correction(normed)
        q, k, v = qkv.view(batch, size, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(rotate(q, cs), rotate(k, cs), v, is_causal=True)
        return x + self.out(z.transpose(1, 2).reshape(batch, size, dim))


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.dim, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


def digit_indices(tokens):
    """Position within the current digit run. Uses only current and earlier tokens."""
    is_digit = ((tokens >= 19) & (tokens <= 28)).long()
    before = F.pad(is_digit, (3, 0))
    a = before[:, 2:-1]
    b = before[:, 1:-2]
    c = before[:, :-3]
    return is_digit * (1 + a * (1 + b * (1 + c)))


class Decoder(nn.Module):
    """Only materialize the local expert on a trainer. Attach both when serving."""

    def __init__(self, c: Config, names=DOMAINS):
        super().__init__()
        self.config = c
        self.word = nn.Embedding(c.vocab, c.dim)
        self.core = nn.ModuleList(Attention(c) for _ in range(c.depth))
        self.norm = RMS(c.dim)
        self.digits = nn.Embedding(5, c.dim, padding_idx=0) if c.digit_positions else None
        self.experts = nn.ModuleDict(
            {key: nn.ModuleList(FeedForward(c) for _ in range(c.depth)) for key in names}
        )
        # Optional per-domain QKV corrections. The distributed base starts and ends with none.
        self.corrections = nn.ModuleDict()
        d = c.dim // c.heads
        theta = torch.outer(
            torch.arange(c.length).float(), 10000.0 ** (-torch.arange(0, d, 2).float() / d)
        )
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    @torch.no_grad()
    def initialize(self, seed):
        # The same attention, embedding and local FFN initial states across runs,
        # regardless of which other experts this particular process instantiates.
        if next(self.parameters()).device.type != "cpu":
            raise ValueError("Initialize on CPU before moving to the training device")
        gen = np.random.Generator(np.random.PCG64(seed))

        def init_weight(p, scale):
            ids = gen.integers(0, 65536, size=tuple(p.shape), dtype=np.uint16)
            p.copy_(torch.from_numpy(gaussian_table()[ids] * np.float32(scale)))

        for key, p in self.named_parameters():
            if key.startswith("experts."):
                continue
            if p.ndim == 1:
                p.fill_(1)
            else:
                init_weight(
                    p, 0.02 / (math.sqrt(2 * self.config.depth) if key.endswith("out.weight") else 1)
                )
        if self.digits is not None:
            self.digits.weight[0].zero_()
        for expert in self.experts.values():
            gen = np.random.Generator(np.random.PCG64(seed + 1))
            for key, p in expert.named_parameters():
                init_weight(
                    p, 0.02 / (math.sqrt(2 * self.config.depth) if key.endswith("down.weight") else 1)
                )
        return self

    def shared(self):
        return {
            k: v for k, v in self.named_parameters() if not k.startswith(("experts.", "corrections."))
        }

    def forward(self, tokens, domain, last=False):
        if tokens.shape[1] > self.config.length:
            raise ValueError("Context limit exceeded")
        x = self.word(tokens)
        if self.digits is not None:
            x = x + self.digits(digit_indices(tokens))
        cs = (self.cos[: tokens.shape[1]], self.sin[: tokens.shape[1]])
        corrections = self.corrections[domain] if domain in self.corrections else None
        for i, (layer, block) in enumerate(zip(self.core, self.experts[domain])):
            x = layer(x, cs, corrections[i] if corrections is not None else None)
            x = x + block(layer.mid(x))
        if isinstance(last, torch.Tensor):
            ix = torch.arange(x.shape[0], device=x.device)
            x = x[ix if last.ndim == 1 else ix[:, None], last]
        elif last:
            x = x[:, -1]
        return F.linear(self.norm(x), self.word.weight)

    def loss(self, tokens, labels, domain):
        return F.cross_entropy(self(tokens, domain).flatten(0, 1).float(), labels.flatten())


def counts(c):
    shared = c.dim * c.vocab + c.depth * (4 * c.dim**2 + 2 * c.dim) + c.dim
    if c.digit_positions:
        shared += 5 * c.dim
    expert = c.depth * 3 * c.dim * c.hidden
    return dict(shared=shared, expert=expert, active=shared + expert, total=shared + 2 * expert)
