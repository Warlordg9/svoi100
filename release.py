"""Rebuild a self-contained inference release from two independently recorded tips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import math
import re

import torch
from safetensors.torch import load_file
from exchange import check, canonical, sha, dump, params_hash, flatten, wire_size, VERSION
from model import Config, Decoder, DOMAINS, counts
from training import Recipe
from fetch import digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_recipe(contract):
    spec = dict(contract["recipe"])
    spec["model"] = Config(**spec["model"])
    return Recipe(**spec)


def validate_chain(contract, blocks):
    check(contract["protocol"] == VERSION, "Unsupported protocol")
    r = load_recipe(contract)
    layout = None
    if "replicas" in contract:
        from cohort import Layout, validate_receipt

        layout = Layout.parse(contract["replicas"], r)

    def valid_hex(x):
        return isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) is not None

    if "initial" in contract:
        start = contract["initial"]
        check(
            set(start) == {"kind", "release", "contract", "shared", "experts"}
            and start["kind"] == "weights-only-v1"
            and set(start["experts"]) == set(DOMAINS)
            and all(valid_hex(start[k]) for k in ("release", "contract", "shared"))
            and all(valid_hex(start["experts"][k]) for k in DOMAINS),
            "Invalid stage parent",
        )

    parent = sha(canonical(contract))
    pos = 0
    size = wire_size(counts(r.model)["shared"], r.codec)
    for block in blocks:
        check(
            pos < r.steps and block["parent"] == parent and block["step"] == r.next_step(pos),
            "History gap or wrong parent",
        )
        pos = block["step"]
        check(valid_hex(block.get("core")), "Missing core digest")
        check(len(block["workers"]) == 2, "A worker receipt is absent")
        for d, entry in zip(DOMAINS, block["workers"]):
            check(entry["domain"] == d, "Wrong sender")
            if layout:
                validate_receipt(layout, d, entry, size)
            else:
                check("replicas" not in entry and entry["update"]["bytes"] == size, "Wrong update size")
            check(valid_hex(entry["update"]["sha"]), "Malformed hash")
            if (
                layout
                or pos == r.steps
                or pos % r.eval_every == 0
                or (r.checkpoint_every and pos % r.checkpoint_every == 0)
            ):
                check(valid_hex(entry.get("private")), "Invalid expert digest")
            if pos == r.steps or pos % r.eval_every == 0:
                check(
                    set(entry["dev"]) == {d}
                    and 0 < entry["dev"][d] < 50
                    and math.isfinite(entry["dev"][d]),
                    "Incomplete checkpoint",
                )
            else:
                check(entry["dev"] == {}, "Unexpected validation")
        parent = sha(canonical(block))
    check(pos == r.steps, "Unfinished training")
    return parent


def weights(folder, config, last):
    shared = load_file(str(folder / "shared.safetensors"))
    check(sha(memoryview(flatten(shared).numpy()).cast("B")) == last["core"], "Shared model mismatch")
    state = dict(shared)
    for d, record in zip(DOMAINS, last["workers"]):
        expert = load_file(str(folder / f"{d}.safetensors"))
        check(params_hash(expert) == record["private"], f"Expert {d} mismatch")
        state.update({f"experts.{d}.{k}": v for k, v in expert.items()})
    model = Decoder(config)
    check(set(shared) == set(model.shared()), "Unexpected shared keys")
    check(
        all(t.dtype == torch.float32 and bool(torch.isfinite(t).all()) for t in state.values()),
        "Invalid weights",
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


def metadata(folder, anchor=None):
    info = read(folder / "release.json")
    contract = read(folder / "contract.json")
    blocks = [json.loads(line) for line in (folder / "ledger.jsonl").read_text().splitlines()]
    tip = validate_chain(contract, blocks)
    check(tip == info["tip"] and (anchor is None or anchor == tip), "Incorrect pinned release")
    check(
        digest(folder / "tokenizer.json") == contract["corpus"]["tokenizer_sha256"], "Tokenizer mismatch"
    )
    c = load_recipe(contract).model
    check(info == describe(contract, blocks, c), "Invalid manifest")
    return contract, blocks, info


def verify(folder, anchor=None):
    contract, blocks, info = metadata(folder, anchor)
    return weights(folder, load_recipe(contract).model, blocks[-1]), info


def role_model(folder, domain, anchor=None):
    """Verify one assigned expert with its common backbone without opening the second expert."""
    check(domain in DOMAINS, "Wrong parent role")
    contract, blocks, info = metadata(folder, anchor)
    c = load_recipe(contract).model
    shared = load_file(str(folder / "shared.safetensors"))
    expert = load_file(str(folder / (domain + ".safetensors")))
    check(sha(memoryview(flatten(shared).numpy()).cast("B")) == blocks[-1]["core"], "Bad parent core")
    check(
        params_hash(expert) == blocks[-1]["workers"][DOMAINS.index(domain)]["private"],
        "Incorrect parent expert",
    )
    net = Decoder(c, [domain])
    check(set(shared) == set(net.shared()), "Unexpected shared names")
    state = {**shared, **{f"experts.{domain}.{k}": v for k, v in expert.items()}}
    check(
        all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()),
        "Bad parent weights",
    )
    net.load_state_dict(state, strict=True)
    return net, contract, info, blocks[-1]


def inheritance(contract, old, last):
    """A new schedule may change the corpus, but initialization must be structurally compatible."""
    check(load_recipe(contract).model == load_recipe(old).model, "Parent architecture mismatch")
    check(
        contract["corpus"]["tokenizer_sha256"] == old["corpus"]["tokenizer_sha256"],
        "Parent tokenizer mismatch",
    )
    return dict(
        kind="weights-only-v1",
        release=sha(canonical(last)),
        contract=sha(canonical(old)),
        shared=last["core"],
        experts={item["domain"]: item["private"] for item in last["workers"]},
    )


def audit_parent(child, ancestor, anchor):
    contract, _, _ = metadata(child)
    old, blocks, _ = metadata(ancestor, anchor)
    check(contract.get("initial") == inheritance(contract, old, blocks[-1]), "Incorrect ancestry")
    return contract["initial"]["release"]


def describe(contract, blocks, c):
    result = dict(
        name="Свой",
        tip=sha(canonical(blocks[-1])),
        rounds=len(blocks),
        parameters=counts(c),
        tokens={
            d: contract["recipe"][d + "_batch"] * c.length * contract["recipe"]["steps"] for d in DOMAINS
        },
        dev={d: m["dev"][d] for d, m in zip(DOMAINS, blocks[-1]["workers"])},
    )
    if "initial" in contract:
        result["parent"] = contract["initial"]["release"]
    return result


def build(run, data, out):
    dirs = [run / d for d in DOMAINS]
    core = read(dirs[0] / "contract.json")
    c = load_recipe(core).model
    histories = []
    for src in dirs:
        check(canonical(read(src / "contract.json")) == canonical(core), "Peer contracts disagree")
        seq = [read(p) for p in sorted((src / "blocks").glob("*.json"))]
        check(validate_chain(core, seq) == read(src / "final.json")["tip"], "Peer chain mismatch")
        states = load_file(str(src / "shared.safetensors"))
        check(
            sha(memoryview(flatten(states).numpy()).cast("B")) == seq[-1]["core"], "Peer model mismatch"
        )
        histories.append(seq)
    check(canonical(histories[0]) == canonical(histories[1]), "Peer histories disagree")
    blocks = histories[0]
    check(not out.exists(), "Choose a new release path")
    temp = out.with_name(out.name + ".partial")
    temp.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(dirs[0] / "shared.safetensors", temp / "shared.safetensors")
    for d, src in zip(DOMAINS, dirs):
        shutil.copyfile(src / "expert.safetensors", temp / f"{d}.safetensors")
    shutil.copyfile(data / "tokenizer.json", temp / "tokenizer.json")
    dump(temp / "contract.json", core)
    dump(temp / "release.json", describe(core, blocks, c))
    (temp / "ledger.jsonl").write_bytes(b"".join(canonical(b) + b"\n" for b in blocks))
    _, info = verify(temp)
    temp.rename(out)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--tip")
    p.add_argument("--parent", type=Path)
    p.add_argument("--parent-tip")
    p.add_argument("--update", type=Path, help="Also verify a compatible private math update")
    a = p.parse_args()
    if bool(a.parent) != bool(a.parent_tip) or (a.parent and a.command != "verify"):
        p.error("Supply --parent and --parent-tip together for verify")
    torch.set_num_threads(2)
    if a.command == "build":
        if not a.run or not a.data:
            p.error("Need --run and --data")
        print(build(a.run, a.data, a.folder))
    else:
        net, info = verify(a.folder, a.tip)
        print(info)
        if a.parent:
            print("Stage parent", audit_parent(a.folder, a.parent, a.parent_tip))
        if a.update:
            from specialize import attach

            result = attach(net, info["tip"], a.update)
            print("Local math", result["tip"], result["extra_parameters"], "extra parameters")
