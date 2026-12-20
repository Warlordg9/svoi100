"""Known profiles only. An invitation selects a name, never a path or remote Python code."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import platform
import tempfile

import torch

from checksums import digest
from exchange import check, dump, wire_size
from release import load_recipe, read
from cohort import Layout
from model import counts, DOMAINS

HERE = Path(__file__).parent.resolve()
ASSETS = HERE / "assets"
NAMES = ("smoke", "probe", "bench", "train")
OFFLINE = ("smoke", "probe")


def recipe(name):
    check(name in NAMES, "Unknown local profile")
    r = load_recipe(dict(recipe=read(HERE / "config" / (name + ".json"))))
    check(counts(r.model)["total"] == 100_000_000 or name == "smoke", "Unexpected architecture")
    return r


def layout_for(r, n):
    check(type(n) is int and 2 <= n <= 4, "Expected 2–4 computers, including host")
    options = [
        Layout(s, n - s) for s in range(1, n) if r.story_batch % s == 0 and r.math_batch % (n - s) == 0
    ]
    check(bool(options), "No even partition available")
    # Prefer the largest story group when both partitions are equally fast.
    return min(options, key=lambda g: (max(r.story_batch / g.story, r.math_batch / g.math), -g.story))


def describe(name, n=2):
    r = recipe(name)
    group = layout_for(r, n)
    group.verify(r)
    p = counts(r.model)
    shared, private = [wire_size(p[k], r.codec) for k in ("shared", "expert")]
    step = 0
    rounds = 0
    while step < r.steps:
        step = r.next_step(step)
        rounds += 1
    assignments = []
    for i in range(n):
        d = group.role(i)
        k = len(group.members(d))
        # Two directions, excluding the weight export. The relay forwards all peer proposals.
        own = shared + private * int(k > 1)
        download = (n - 1) * shared + (k - 1) * private
        uploads = [shared + private * int(len(group.members(group.role(j))) > 1) for j in range(1, n)]
        downloads = [
            (n - 1) * shared + (len(group.members(group.role(j))) - 1) * private for j in range(1, n)
        ]
        assignments.append(
            dict(
                rank=i,
                role=d,
                batch=r.batches[d] // k,
                tx=rounds * (sum(downloads) if i == 0 else own),
                rx=rounds * (sum(uploads) if i == 0 else download),
            )
        )
    return dict(
        name=name,
        parameters=p,
        sequence=r.model.length,
        per_update=shared,
        steps=r.steps,
        rounds=rounds,
        tokens=r.steps * sum(r.batches.values()) * r.model.length,
        assignments=assignments,
        export_bytes=0 if name == "probe" else p["expert"] * 4,
        offline=name in OFFLINE,
    )


def pick_device(requested="auto"):
    has_cuda = torch.cuda.is_available()
    has_mps = torch.backends.mps.is_available()
    if requested == "auto":
        return "cuda" if has_cuda else "mps" if has_mps else "cpu"
    check(
        requested == "cpu" or requested == "mps" and has_mps or requested == "cuda" and has_cuda,
        f"{requested} is not available in this PyTorch installation",
    )
    return requested


def use_amp(device, fp32):
    return not fp32 and (device == "mps" or device == "cuda" and torch.cuda.is_bf16_supported())


def machine(device, threads, amp):
    info = dict(
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=device,
        threads=threads,
        precision="bf16+fp32" if amp else "fp32",
    )
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, vram_bytes=props.total_memory)
    return info


def verify_data(folder, roles, parts=("train", "dev"), offline=False):
    meta = read(folder / "corpus.json")
    if not offline:
        check(meta == read(ASSETS / "corpus.json"), "Use the pinned corpus.json for this release")
    check(
        digest(folder / "tokenizer.json")
        == meta["tokenizer_sha256"]
        == digest(ASSETS / "tokenizer.json"),
        "Wrong tokenizer",
    )
    for d in roles:
        for split in parts:
            k = d + "." + split
            check(digest(folder / (k + ".bin")) == meta["parts"][k]["sha256"], f"Bad data for {k}")
    return meta


def offline_data(base):
    from mini import build

    path = base / "mini"
    if not path.exists():
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / "temp"
            build(stage, ASSETS / "tokenizer.json")
            meta = read(stage / "corpus.json")
            for d in DOMAINS:
                for s in ("train", "dev"):
                    k = d + "." + s
                    src = stage / (k + ".bin")
                    repeat = 128 if s == "train" else 4
                    src.write_bytes(src.read_bytes() * repeat)
                    v = meta["parts"][k]
                    for field in ("tokens", "documents"):
                        v[field] *= repeat
                    v["sha256"] = digest(src)
            dump(stage / "corpus.json", meta)
            try:
                stage.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
    verify_data(path, DOMAINS, offline=True)
    return path


def prepare_role(base, role, download=False, raw=None, include_test=False):
    """Acquire only the assigned public partition. Never accept a data URL from the network."""
    from prepare import write_tokens, Tokenizer, stories
    import problems
    from fetch import fetch, SOURCE
    from concurrent.futures import ThreadPoolExecutor

    check(role in DOMAINS, "Unknown data role")
    base.mkdir(exist_ok=True, parents=True)
    meta = read(ASSETS / "corpus.json")
    for name in ("corpus.json", "tokenizer.json"):
        target = base / name
        if not target.exists():
            shutil.copyfile(ASSETS / name, target)
        check(
            digest(target) == digest(ASSETS / name),
            f"Different local {name}. Choose an empty --data directory",
        )
    splits = ("train", "dev", "test") if include_test else ("train", "dev")
    if all((base / f"{role}.{s}.bin").exists() for s in splits):
        return verify_data(base, [role], splits)
    if role == "story":
        raw = raw or base / "raw"
        if not download and not all((raw / name).exists() for name in SOURCE["files"]):
            raise ValueError(
                "Сначала подготовьте рассказы через пункт 6 в меню start.py или команду data story --download"
            )
        raw.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda name: fetch(raw, name), SOURCE["files"]))
        sets, info = stories(raw)
        check(meta["selection"] == info, "Different story corpus")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        for split in splits:
            k = role + "." + split
            dest = base / (k + ".bin")
            if dest.exists():
                check(digest(dest) == meta["parts"][k]["sha256"], "Mismatched " + k)
                continue
            if role == "story":
                texts = sets[split]
            elif split == "train":
                texts = [p + " " + a for p, a in problems.training()]
            else:
                texts = [row["prompt"] + " " + row["answer"] for row in problems.evaluation(split)]
            path = Path(tmp) / dest.name
            info = write_tokens(path, texts, tok)
            check(info == meta["parts"][k], "Cannot reproduce " + k)
            path.replace(dest)
            print(k, info["tokens"], "токенов. Проверено.", flush=True)
    return verify_data(base, [role], splits)


def data_for(base, name, roles):
    check(name in NAMES, "Unknown profile")
    if name in OFFLINE:
        return offline_data(base)
    for d in roles:
        prepare_role(base, d)
    return base


def validate_device(device, threads):
    check(type(threads) is int and 1 <= threads <= 128, "Use 1–128 CPU threads")
    torch.set_num_threads(threads)
    check(sys.byteorder == "little", "Little-endian system required")
    check(sys.version_info >= (3, 11), "Use Python >=3.11")
    pick_device(device)
