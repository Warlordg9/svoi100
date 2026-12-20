"""Role assignment, deterministic sharding and peer-side aggregation for 2–4 nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from model import DOMAINS, counts
from exchange import canonical, check, sha, wire_size, install, unpack, LIMIT

COHORT_VERSION = "svoi100-roles-v1"


@dataclass(frozen=True)
class Layout:
    story: int
    math: int

    def __post_init__(self):
        check(
            all(type(n) is int and n >= 1 for n in (self.story, self.math)) and 2 <= self.n <= 4,
            "Use 2 to 4 ranks, with at least one per role",
        )

    @property
    def n(self):
        return self.story + self.math

    def role(self, rank):
        check(0 <= rank < self.n, "Invalid rank")
        return DOMAINS[int(rank >= self.story)]

    def members(self, name):
        check(name in DOMAINS, "Unknown role")
        return list(range(self.story)) if name == "story" else list(range(self.story, self.n))

    def manifest(self):
        return dict(version=COHORT_VERSION, story=self.story, math=self.math)

    def verify(self, recipe):
        for d in DOMAINS:
            check(
                recipe.batches[d] % len(self.members(d)) == 0,
                f"Divide {d}_batch evenly among the {d} replicas",
            )
        check(recipe.momentum == 0 and recipe.outer_lr == 1, "Use local AdamW and plain averaging")

        check(
            sum(wire_size(counts(recipe.model)[key], recipe.codec) for key in ("shared", "expert"))
            <= LIMIT,
            "Packet exceeds protocol cap",
        )

    @classmethod
    def parse(cls, spec, recipe):
        obj = cls(spec["story"], spec["math"])
        check(obj.manifest() == spec, "Unsupported replica layout")
        obj.verify(recipe)
        return obj


def portion(data, role, layout, rank, batch):
    """Return one non-overlapping slice of the same global batch as the 2-node reference."""
    from corpus import Batches

    members = layout.members(role)
    k = members.index(rank)
    check(batch == data.batch and batch % len(members) == 0, "Invalid batch partition")
    size = batch // len(members)

    class WindowSlice(Batches):
        def get(self, step, device):
            # Slice the index vector before reading any examples.
            starts = self.offsets(step)[k * size : (k + 1) * size]
            return self.materialize(starts, device)

    return WindowSlice(data.v, batch, data.length, data.seed)


@torch.no_grad()
def reduce_group(averager, packets, weights):
    """Every participant sums the same decoded messages in ascending rank order."""
    check(len(packets) == len(weights) and min(weights) > 0, "Bad replica weights")
    update = torch.zeros_like(averager.anchor)
    denom = sum(weights)
    for blob, w in zip(packets, weights):
        value = unpack(blob, update.numel(), averager.codec)
        # Separate FP32 multiply and addition for identical reduction order on ARM and x86.
        np.add(update.numpy(), value.numpy() * np.float32(w / denom), out=update.numpy())
    np.add(averager.anchor.numpy(), update.numpy(), out=averager.anchor.numpy())
    check(bool(torch.isfinite(averager.anchor).all()), "Non-finite aggregate")
    install(averager.shared, averager.anchor)
    return sha(memoryview(averager.anchor.numpy()).cast("B"))


def commit_proposals(network, step, parent, common, private, recipe):
    layout = network.layout
    domain = layout.role(network.rank)
    core_packet, _ = common.proposal()
    expert_packet = private.proposal()[0] if private else b""
    record = dict(
        rank=network.rank, core=sha(core_packet), expert=sha(expert_packet) if private else None
    )
    all_updates = network.gather("replicas-update", parent, step, record, core_packet, expert_packet)
    weights = []
    for rank, (statement, raw, ffn) in enumerate(all_updates):
        name = layout.role(rank)
        check(statement["rank"] == rank and statement["core"] == sha(raw), "Wrong common update")
        if name == domain:
            expected = sha(ffn) if private else None
            check(statement["expert"] == expected, "Wrong private update")
        else:
            check(not ffn, "Received another category's private weights")
        weights.append(recipe.batches[name] // len(layout.members(name)))
    core_id = reduce_group(common, [p[1] for p in all_updates], weights)
    if private:
        peers = layout.members(domain)
        reduce_group(private, [all_updates[j][2] for j in peers], [1] * len(peers))
    return core_id, [p[0] for p in all_updates]


def receipts(layout, proposals, attestations, recipe, scored):
    check(len(attestations) == len(proposals) == layout.n, "Incomplete round")
    result = []
    size = wire_size(counts(recipe.model)["shared"], recipe.codec)
    for d in DOMAINS:
        group = layout.members(d)
        records = [proposals[j] for j in group]
        data = [attestations[j] for j in group]
        check(
            all(x["domain"] == d and x["private"] == data[0]["private"] for x in data),
            "Private experts diverged inside a role",
        )
        check(all(not x["dev"] for x in data[1:]), "Unexpected extra evaluation")
        check(bool(data[0]["dev"]) == scored, "Missing evaluation")
        result.append(
            dict(
                domain=d,
                private=data[0]["private"],
                dev=data[0]["dev"],
                replicas=records,
                update=dict(sha=sha(canonical(records)), bytes=size * len(group)),
            )
        )
    return result


def validate_receipt(layout, d, entry, size):
    group = layout.members(d)
    members = entry["replicas"]
    check(len(members) == len(group), "Missing replica proposals")
    for item, rank in zip(members, group):
        check(item["rank"] == rank and len(item["core"]) == 64, "Bad rank or shared digest")
        check(
            (len(group) == 1 and item["expert"] is None)
            or (len(group) > 1 and isinstance(item["expert"], str) and len(item["expert"]) == 64),
            "Incorrect FFN receipt",
        )
    check(
        entry["update"] == dict(sha=sha(canonical(members)), bytes=size * len(group)),
        "Cohort receipt mismatch",
    )
    check(len(entry["private"]) == 64, "Incomplete expert commitment")
