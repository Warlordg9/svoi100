"""Fork a planned checkpoint after failure, or rebuild a completed release offline."""

from __future__ import annotations

import shutil
from checksums import digest
from exchange import check, canonical, sha
from release import read, load_recipe, validate_chain
from finish import publish
from plans import ASSETS
from model import counts
from run import history


def fork(source, step, target):
    """Preserve the previous work folder, including later partial attempts."""
    selected = [d for d in ("story", "math", "joint") if (source / d / f"resume-{step}.json").is_file()]
    check(len(selected) == 1, "Supply the directory of one node with a saved checkpoint")
    role = selected[0]
    src = source / role
    dst = target / role
    checkpoint = src / f"resume-{step}.json"
    tensors = checkpoint.with_suffix(".safetensors")
    spec = read(src / "contract.json")
    meta = read(checkpoint)
    r = load_recipe(spec)
    check(
        r.checkpoint_every and 0 < step < r.steps and step % r.checkpoint_every == 0,
        "Invalid checkpoint",
    )
    tip = sha(canonical(spec))
    check(
        meta["step"] == step and meta["genesis"] == tip and meta["file_sha256"] == digest(tensors),
        "Checkpoint file does not match the manifest",
    )
    pos = 0
    files = [src / "contract.json", src / "node.json", checkpoint, tensors]
    while pos < step:
        pos = r.next_record(pos, "joint" if role == "joint" else "peer")
        path = src / "blocks" / f"{pos:08d}.json"
        data = read(path)
        check(data["parent"] == tip and data["step"] == pos, "Broken checkpoint ancestry")
        tip = sha(canonical(data))
        files.append(path)
    check(pos == step and tip == meta["tip"], "Checkpoint tip mismatch")
    target.mkdir(parents=True, exist_ok=False)
    (dst / "blocks").mkdir(parents=True)
    for path in files:
        dest = dst / path.relative_to(src)
        shutil.copyfile(path, dest)
        check(digest(dest) == digest(path), "Copy verification failed")
    return tip


def assemble(host, expert, target):
    """The host needs only its own folder and the math leader's expert.safetensors."""
    root = host / "story"
    spec = read(root / "contract.json")
    check(spec["profile"] != "probe", "This profile does not publish a model")
    c = load_recipe(spec).model
    tip = validate_chain(spec, history(root))
    check(tip == read(root / "final.json")["tip"], "Unfinished run")
    size = counts(c)["expert"] * 4
    check(
        expert.is_file() and size <= expert.stat().st_size <= size + 1048576,
        "Unexpected expert file length",
    )
    check(digest(ASSETS / "tokenizer.json") == spec["corpus"]["tokenizer_sha256"], "Wrong tokenizer")
    return publish(host, ASSETS, math_file=expert, target=target)
