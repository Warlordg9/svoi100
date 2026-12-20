"""Audit timing summaries and compare them only at the same input and token budget."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from dataclasses import asdict

from exchange import check, canonical, sha, VERSION
from finish import assemble_report
from plans import ASSETS, OFFLINE, describe, recipe
from release import read, load_recipe

LIMITS = {"bench": {"story": 5.8, "math": 1.1}, "train": {"story": 3.0, "math": 0.9}}


def verify_single(folder, anchor=None):
    """Check all blocks, final tensors and BPE without trusting the reported timing."""
    from assess import local_baseline
    from checksums import digest
    from run import history

    spec = read(folder / "contract.json")
    r = load_recipe(spec)
    check("replicas" not in spec, "Use verify on the assembled team release")
    pos = 0
    tip = sha(canonical(spec))
    for block in history(folder):
        check(
            pos < r.steps and block["parent"] == tip and block["step"] == r.next_record(pos, "joint"),
            "Wrong single chain",
        )
        tip = sha(canonical(block))
        pos = block["step"]
    check(
        pos == r.steps
        and read(folder / "final.json")["tip"] == tip
        and (anchor is None or anchor == tip),
        "Inconsistent end of training",
    )
    check(digest(folder / "tokenizer.json") == spec["corpus"]["tokenizer_sha256"], "Tokenizer mismatch")
    _, _, _, observed = local_baseline(folder)
    check(observed == tip, "Mismatched weights")
    return tip


def checked(record):
    check(record["schema"] == "svoi100-result-1", "Unknown report format")
    spec = record["contract"]
    team = "replicas" in spec
    name = record["profile"]
    check(
        canonical(spec["recipe"]) == canonical(asdict(recipe(name))),
        "Settings differ from the selected profile",
    )
    check(spec["protocol"] == VERSION, "Unsupported training protocol")
    if name not in OFFLINE:
        check(spec["corpus"] == read(ASSETS / "corpus.json"), "Unexpected training corpus")
    check(
        record["transport"] in (("loopback", "overlay", "loopback-shaped") if team else ("local",)),
        "Wrong transport",
    )
    rebuilt = assemble_report(record["workers"], spec, record["transport"])
    check(
        all(record[k] == v for k, v in rebuilt.items()),
        "Report does not match the underlying measurements",
    )
    check(record["start_step"] == 0, "Compare full uninterrupted runs only")
    group = record["workers"]
    if record["transport"] == "loopback-shaped":
        link = group[0]["simulation"]
        check(
            len(group) == 2
            and link == group[1]["simulation"]
            and set(link) == {"mbps", "rtt_ms"}
            and (link["mbps"] == 0 or 1 <= link["mbps"] <= 10000)
            and 0 <= link["rtt_ms"] <= 5000,
            "Inconsistent local simulation",
        )
    else:
        check(all("simulation" not in w for w in group), "Simulation must be identified")
    plan = describe(name, len(group) if team else 2)
    check(re.fullmatch(r"[a-f0-9]{64}", record["tip"]) is not None, "Invalid release ID")
    stage = recipe(name)
    steps = list(range(stage.eval_every, stage.steps, stage.eval_every)) + [stage.steps]
    for i, w in enumerate(group):
        check(w["rounds"] == (plan["rounds"] if team else 0), "Wrong number of rounds")
        if team:
            for field, key in (("sent", "tx"), ("received", "rx")):
                check(w[field] >= plan["assignments"][i][key], "Incomplete traffic counters")
        else:
            check(w["sent"] == w["received"] == 0, "Solo mode reported network updates")
        check(w["parameters"] == plan["parameters"]["active" if team else "total"], "Wrong model size")
        check(
            all(
                math.isfinite(w[k]) and w[k] >= 0
                for k in ("wall_s", "train_s", "exchange_s", "save_s", "dev_s", "full_wall_s", "setup_s")
            ),
            "Invalid elapsed time",
        )
        check(w["full_wall_s"] + 1e-4 >= w["setup_s"] + w["wall_s"], "Impossible timer order")
        check(
            sum(w[k] for k in ("train_s", "exchange_s", "save_s", "dev_s")) <= w["wall_s"] + 1e-4,
            "Impossible timer breakdown",
        )
        warm = w["warm"]
        check(
            warm["step"] == steps[0] and warm["run_tokens"] * w["step"] == w["run_tokens"] * steps[0],
            "Bad warm-up",
        )
        c = w["curve"]
        check([v["step"] for v in c] == steps, "Incomplete validation curve")
        check(
            c[-1]["dev"] == w["dev"]
            and c[-1]["seconds"] == w["wall_s"]
            and c[0]["seconds"] == warm["wall_s"],
            "Inconsistent checkpoints",
        )
        prev = 0
        for row in c:
            check(
                set(row["dev"]) == set(w["dev"])
                and all(0 < score < 50 for score in row["dev"].values()),
                "Incorrect evaluation",
            )
            check(prev < row["seconds"] <= w["wall_s"], "Non-increasing evaluation times")
            prev = row["seconds"]
    check(
        math.isfinite(record["assembly_s"]) and record["assembly_s"] >= 0, "Incorrect assembly duration"
    )
    check(
        record["export_wire_bytes"] >= plan["export_bytes"]
        if team
        else record["export_wire_bytes"] == 0,
        "Missing expert transfer",
    )
    return record


def curves(record):
    result = []
    for group in zip(*(w["curve"] for w in record["workers"]), strict=True):
        dev = {k: v for row in group for k, v in row["dev"].items()}
        result.append(dict(step=group[0]["step"], seconds=max(i["seconds"] for i in group), **dev))
    return result


def meets(record, limits):
    if not limits:
        return None
    return next(
        (row for row in curves(record) if all(row[d] <= limit for d, limit in limits.items())), None
    )


def duration_with_export(record):
    return max(w["full_wall_s"] - w["setup_s"] for w in record["workers"]) + record["assembly_s"]


def comparison(team, solos):
    checked(team)
    check(
        team["mode"] == "team" and len(solos) > 0,
        "First report must be a team run, followed by solo runs",
    )
    for record in solos:
        checked(record)
        check(
            record["mode"] == "solo"
            and record["base"] == team["base"]
            and record["initial"] == team["initial"]
            and record["tokens"] == team["tokens"],
            "Input data, initial weights or training budget differ",
        )
    selected = min(range(len(solos)), key=lambda i: solos[i]["seconds"])
    ref = solos[selected]
    limits = LIMITS.get(team["profile"])
    thresholds = {mode: meets(item, limits) for mode, item in (("team", team), ("solo", ref))}
    speed_q = (
        round(thresholds["solo"]["seconds"] / thresholds["team"]["seconds"], 5)
        if all(thresholds.values())
        else None
    )
    critical = max(team["workers"], key=lambda w: w["train_s"])
    ratio = ref["seconds"] / team["seconds"]
    return dict(
        schema="svoi100-comparison-1",
        profile=team["profile"],
        tokens=team["tokens"],
        team_tip=team["tip"],
        solo_tip=ref["tip"],
        transport=team["transport"],
        solo_reference=selected,
        solo_count=len(solos),
        solo_seconds=ref["seconds"],
        team_seconds=team["seconds"],
        speedup=round(ratio, 5),
        throughput_change_pct=round((ratio - 1) * 100, 2),
        saved_seconds=round(ref["seconds"] - team["seconds"], 5),
        steady_speedup=round(ref["steady"]["seconds"] / team["steady"]["seconds"], 5),
        speedup_with_export=round(duration_with_export(ref) / duration_with_export(team), 5)
        if team["profile"] != "probe"
        else None,
        app_bytes=team["app_bytes"],
        export_bytes=team["export_wire_bytes"],
        slower_compute_rank=critical["rank"],
        ceiling_at_measured_rates=round(ref["seconds"] / critical["train_s"], 5),
        solo_dev=ref["dev_after"],
        team_dev=team["dev_after"],
        dev_delta={d: round(val - ref["dev_after"][d], 6) for d, val in team["dev_after"].items()},
        limits=limits,
        first_hit=thresholds,
        time_to_quality_speedup=speed_q,
    )


def read_report(path):
    path = Path(path)
    if path.is_dir():
        path = path / "report.json"
    check(path.stat().st_size <= 2_000_000, "Report too large")
    return read(path)


def compare_files(team, solo, json_output=False, out=None):
    result = comparison(read_report(team), [read_report(p) for p in solo])
    raw = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if out:
        with out.open("x", encoding="utf-8") as stream:
            stream.write(raw + "\n")
    if json_output:
        print(raw)
        return
    print("Контроль", result["solo_reference"] + 1, "из", len(solo), "·", result["tokens"], "токенов")
    print(
        f"Один {result['solo_seconds']:.2f} с · группа {result['team_seconds']:.2f} с · отношение скоростей {result['speedup']:.3f}×"
    )
    print(
        f"После разогрева {result['steady_speedup']:.3f}× · изменение пропускной способности {result['throughput_change_pct']:+.2f}%"
    )
    if result["speedup_with_export"] is not None:
        print(f"С учётом записи весов и сборки {result['speedup_with_export']:.3f}×")
    if result["limits"]:
        print("Разница потерь (группа минус контроль, ниже лучше)", result["dev_delta"])
        q = result["time_to_quality_speedup"]
        print(
            "Скорость до заданного качества",
            f"{q:.3f}×" if q else "не сопоставляется, пороги прошли не все",
        )
    else:
        print("Повторяющиеся тестовые данные. Качество на них не оценивается.")
    print(
        "Транспорт",
        result["transport"],
        "· тип маршрута и разные физические машины подтверждаются отдельно.",
    )
    print(
        "Самое долгое вычисление у участника",
        result["slower_compute_rank"],
        f"· предел без обмена и проверок при этом темпе {result['ceiling_at_measured_rates']:.3f}×",
    )
    if result["ceiling_at_measured_rates"] <= 1:
        print(
            "При текущем распределении данных вычисления уже дольше контроля. Проверьте скорость устройств и назначение ролей."
        )
    print(
        f"Трафик приложения · обучение {result['app_bytes'] / 1e6:.2f} МБ · получение эксперта {result['export_bytes'] / 1e6:.2f} МБ"
    )
    if len(solo) == 1:
        print("Для сравнения с самым быстрым компьютером нужны одиночные прогоны всех участников.")
    return result
