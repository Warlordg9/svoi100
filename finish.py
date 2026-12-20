"""Agreement, timing and local publication. Nothing here uploads to GitHub."""

from __future__ import annotations

import shutil
import time

from cohort import Layout
from exchange import check, dump, canonical, sha
from model import DOMAINS
from release import read, describe, verify, load_recipe, validate_chain
from run import history


def publish(out, data, math_file=None, target=None):
    source = out / "story"
    contract = read(source / "contract.json")
    chain = history(source)
    tip = validate_chain(contract, chain)
    check(read(source / "final.json")["tip"] == tip, "Local end state does not match history")
    target = target or out / "model"
    check(not target.exists(), "Model already exists")
    temp = target.with_name(target.name + ".partial")
    temp.mkdir(exist_ok=False, parents=True)
    for old, new in (("shared", "shared"), ("expert", "story"), ("math-received", "math")):
        path = math_file if new == "math" and math_file else source / (old + ".safetensors")
        shutil.copyfile(path, temp / (new + ".safetensors"))
    shutil.copyfile(data / "tokenizer.json", temp / "tokenizer.json")
    dump(temp / "contract.json", contract)
    dump(temp / "release.json", describe(contract, chain, load_recipe(contract).model))
    (temp / "ledger.jsonl").write_bytes(b"".join(canonical(b) + b"\n" for b in chain))
    verify(temp, tip)
    (temp / "HEAD").write_text(tip + "\n", encoding="ascii")
    temp.rename(target)
    return tip


def assemble_report(rows, contract, route):
    """Warm-up is always the first evaluation. Compare independent wall clocks by maximum."""
    check(bool(rows), "Missing participants")
    pair = "replicas" in contract
    r = load_recipe(contract)
    group = Layout.parse(contract["replicas"], r) if pair else None
    check(len(rows) == (group.n if pair else 1), "Incorrect worker count")
    base = dict(contract)
    base.pop("replicas", None)
    fingerprint = sha(canonical(base))
    first = rows[0]
    start = first["resume"]
    tip = first["tip"]
    totals = {}
    before = {}
    for i, rec in enumerate(rows):
        d = group.role(i) if pair else "joint"
        check(
            rec["rank"] == i and rec["role"] == d and rec["profile"] == contract["profile"],
            "Incorrect participant",
        )
        check(
            rec["base"] == fingerprint and rec["tip"] == tip and rec["resume"] == start,
            "Incompatible training receipts",
        )
        check(rec["step"] == r.steps and 0 < rec["train_s"] <= rec["wall_s"], "Bad timing")
        check(rec["initial"]["shared"] == first["initial"]["shared"], "Shared initialization differs")
        if not start:
            check(rec["initial"] == first["initial"], "Different initial states")
        samples = r.batches[d] // len(group.members(d)) if pair else sum(r.batches.values())
        check(
            rec["run_tokens"] == samples * r.model.length * (r.steps - start),
            "Wrong training sample count",
        )
        expected = {d} if pair and i == group.members(d)[0] else set() if pair else set(DOMAINS)
        check(set(rec["dev"]) == set(rec["start_dev"]) == expected, "Incomplete validation")
        totals.update(rec["dev"])
        before.update(rec["start_dev"])
    tokens = sum(x["run_tokens"] for x in rows)
    check(tokens == sum(r.batches.values()) * r.model.length * (r.steps - start), "Token disagreement")
    check(sum(x["sent"] for x in rows) == sum(x["received"] for x in rows), "Wire counters disagree")
    elapsed = max(x["wall_s"] for x in rows)
    window = None
    if all(x.get("warm") for x in rows):
        warm = first["warm"]["step"]
        check(
            all(x["warm"]["step"] == warm for x in rows) and start < warm < r.steps, "Warm-up mismatch"
        )
        t = max(x["wall_s"] - x["warm"]["wall_s"] for x in rows)
        after = tokens - sum(x["warm"]["run_tokens"] for x in rows)
        check(t > 0 and after > 0, "Invalid warm window")
        window = dict(start=warm, seconds=round(t, 6), tokens=after, tokens_s=round(after / t, 2))
    return dict(
        schema="svoi100-result-1",
        mode="team" if pair else "solo",
        profile=contract["profile"],
        transport=route,
        base=fingerprint,
        tip=tip,
        initial=first["initial"],
        start_step=start,
        steps=r.steps,
        contract=contract,
        workers=rows,
        dev_before=before,
        dev_after=totals,
        seconds=elapsed,
        tokens=tokens,
        tokens_s=round(tokens / elapsed, 2),
        steady=window,
        app_bytes=sum(x["sent"] for x in rows),
    )


def finish(out, data, final, network=None):
    if final is None:
        return
    root = out / final["role"]
    spec = read(root / "contract.json")
    duration = 0
    export = 0
    if network:
        tip = final["tip"]
        steps = final["step"]
        records = [item[0] for item in network.gather("stats", tip, steps, final)]
        report = assemble_report(records, spec, network.route)
        started = time.perf_counter()
        if final["profile"] != "probe":
            expected = history(root)[-1]["workers"][1]["private"]
            size = network.export_math(root, expected, tip)
            if network.rank == 0:
                export = size
                check(publish(out, data) == tip, "Failed publication")
        done = network.gather("published", tip, steps, dict(published=network.rank == 0, export=export))
        check(done[0][0]["published"], "Host did not acknowledge the release")
        duration = time.perf_counter() - started
        export = done[0][0]["export"]
    else:
        report = assemble_report([final], spec, "local")
        if final["profile"] != "probe":
            shutil.copyfile(data / "tokenizer.json", root / "tokenizer.json")
    report.update(export_wire_bytes=export, assembly_s=round(duration, 6))
    dump(out / "report.json", report)
    print(
        "Готово.",
        report["tokens"],
        "токенов за",
        round(report["seconds"], 2),
        "с ·",
        report["tokens_s"],
        "ток./с",
        flush=True,
    )
    print("Идентификатор", report["tip"], flush=True)
    print("Отчёт", out / "report.json", flush=True)
    if final["profile"] != "probe" and final["rank"] == 0:
        print("Модель", out / ("model" if network else "joint"), flush=True)
    return report
