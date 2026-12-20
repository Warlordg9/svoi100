"""On-demand local integration check. Opens only 127.0.0.1. No external accounts needed."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from compare import checked, comparison, verify_single
from exchange import check
from invites import guest, host, load
from recovery import assemble
from release import read, verify
import torch

HERE = Path(__file__).parent.resolve()
torch.set_num_threads(1)


def invoke(work, *args):
    cmd = [sys.executable, "-B", str(HERE / "svoi.py"), *map(str, args)]
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, encoding="utf-8", errors="replace", timeout=180
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-700:] + proc.stderr[-1600:])
    return proc.stdout


def rejects_bad_token(work):
    from invites import server_context

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(host, work, "127.0.0.1", 0, "smoke", 2)
        until = time.monotonic() + 10
        while not list((work / "invitations").glob("*.svoi")):
            if future.done():
                future.result()
            check(time.monotonic() < until, "No admission file")
            time.sleep(0.02)
        path = next((work / "invitations").glob("*.svoi"))
        ticket = load(path)
        for bad in (dict(token="0" * 64), dict(cert=server_context()[1])):
            try:
                guest({**ticket, **bad})
            except (OSError, ValueError):
                continue
            raise RuntimeError("Bad credentials accepted")
        with guest(ticket), future.result(timeout=10):
            check(not path.exists(), "The one-use invitation was retained")
    print(
        "PASS · rejected a wrong token and an unrelated certificate, then admitted the invited node",
        flush=True,
    )


def exercise(root):
    rejects_bad_token(root / "admission")
    invoke(root, "solo", "--device", "cpu", "--out", "solo", "--threads", 1)
    single = checked(read(root / "solo/report.json"))
    check(verify_single(root / "solo/joint") == single["tip"], "Solo release mismatch")
    for n in (2, 3, 4):
        folder = root / ("network-" + str(n))
        invoke(root, "demo", "--nodes", n, "--threads", 1, "--out", folder)
        report = checked(read(folder / "node-0/report.json"))
        comp = comparison(report, [single])
        check(comp["speedup"] > 0 and comp["transport"] == "loopback", "Wrong clock or route")
        _, info = verify(folder / "node-0/model", report["tip"])
        check(info["rounds"] == 4 and info["parameters"]["total"] == 627328, "Wrong release")
        check(not list(folder.rglob("*.svoi")), "Ticket leaked")
        for i in range(n):
            other = read(folder / f"node-{i}" / "report.json")
            check(other["workers"] == report["workers"], "Nodes did not receive the same receipts")
        print(f"PASS · {n} ranks · {report['tip']}", flush=True)
    invoke(root, "demo", "--nodes", 2, "--threads", 1, "--out", "paced", "--mbps", 40, "--rtt-ms", 24)
    paced = checked(read(root / "paced/node-0/report.json"))
    check(
        paced["transport"] == "loopback-shaped"
        and paced["workers"][0]["simulation"] == dict(mbps=40, rtt_ms=24),
        "Simulation not recorded",
    )
    check(paced["tip"] == read(root / "network-2/node-0/report.json")["tip"], "Pacing changed weights")
    print("PASS · pacing is labelled and keeps the model unchanged", flush=True)
    truth = read(root / "network-3/node-0/report.json")
    invoke(root, "demo", "--nodes", 3, "--threads", 1, "--out", "restart", "--stop-at", 8)
    invoke(root, "demo", "--nodes", 3, "--threads", 1, "--out", "restart", "--resume", 8)
    resumed = read(root / "restart/node-0/report.json")
    check(resumed["tip"] == truth["tip"], "Recovery changed the release ID")
    for part in ["story", "math", "shared"]:
        f = Path("node-0/model") / (part + ".safetensors")
        check(
            (root / "network-3" / f).read_bytes() == (root / "restart" / f).read_bytes(),
            "Recovery changed weights",
        )
    try:
        comparison(resumed, [single])
    except ValueError:
        pass
    else:
        raise RuntimeError("Cannot benchmark an interrupted run as a full run")
    print("PASS · restart including the replicated FFN and both error feedback buffers", flush=True)
    hostdir = root / "network-3/node-0"
    math_file = root / "network-3/node-2/math/expert.safetensors"
    rebuilt = assemble(hostdir, math_file, root / "offline-release")
    check(rebuilt == truth["tip"], "Wrong expert export")
    try:
        assemble(hostdir, hostdir / "story/expert.safetensors", root / "bad-release")
    except ValueError:
        pass
    else:
        raise RuntimeError("Swapped experts accepted")
    check(not (root / "bad-release").exists(), "Unverified release was exposed")
    print("PASS · offline collection and rejection of a substituted expert", flush=True)
    result = json.loads(
        invoke(root, "ask", root / "offline-release", "Сколько будет 16 + 7?", "--mode", "math")
    )
    check(result["mode"] == "math" and result["tokens"] <= 9, "Unexpected inference path")
    print("PASS · inference on the recovered model", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
