"""One training loop for a single optimizer and a fixed group of independent optimizers."""

from __future__ import annotations

import json
import math
import time

import torch

from checksums import digest
from cohort import commit_proposals, portion, receipts
from corpus import read_part, Batches, windows, evaluate
from exchange import check, dump, canonical, sha, Averager, params_hash
from model import DOMAINS, Decoder, counts
from plans import recipe, validate_device, machine, use_amp, verify_data, OFFLINE
from release import read, validate_chain
from training import make_contract, make_opt, step_model, sync, save_tensor, optim_state, restore


def history(root):
    return [read(p) for p in sorted((root / "blocks").glob("*.json"))]


def log(root, event):
    with (root / "progress.jsonl").open("ab") as f:
        f.write(canonical(event) + b"\n")
    print(
        f"{root.name}  {event['step']:>6}  {event['wall_s']:>9.2f} с   {int(event['run_tokens'] / max(event['wall_s'], 0.001))} ток./с   {event['dev']}",
        flush=True,
    )


def checkpoint(root, parent, genesis, step, model, opt, core, ffn):
    file = root / f"resume-{step}.safetensors"
    save_tensor(file, optim_state(model, opt, core, ffn))
    dump(
        file.with_suffix(".json"), dict(tip=parent, step=step, genesis=genesis, file_sha256=digest(file))
    )
    saved = sorted(root.glob("resume-*.json"), key=lambda x: int(x.stem.split("-")[1]))
    for old in [p for p in saved if int(p.stem.split("-")[1]) < step][:-1]:
        old.with_suffix(".safetensors").unlink(missing_ok=True)
        old.unlink()


def load_checkpoint(root, contract, step, model, opt, core, ffn, role, r):
    check(
        0 < step < r.steps and r.checkpoint_every and step % r.checkpoint_every == 0,
        "Invalid resume step",
    )
    meta = read(root / f"resume-{step}.json")
    file = root / f"resume-{step}.safetensors"
    tip = sha(canonical(contract))
    check(
        read(root / "contract.json") == json.loads(canonical(contract)) and meta["genesis"] == tip,
        "Plan or training data changed since the checkpoint",
    )
    check(meta["step"] == step and digest(file) == meta["file_sha256"], "Damaged checkpoint")
    pos = 0
    while pos < step:
        pos = r.next_record(pos, "peer" if core else "joint")
        block = read(root / "blocks" / f"{pos:08d}.json")
        check(block["step"] == pos and block["parent"] == tip, "Broken chain before checkpoint")
        tip = sha(canonical(block))
    check(pos == step and tip == meta["tip"], "Checkpoint tip mismatch")
    restore(file, model, opt, core, ffn)
    if core:
        check(sha(memoryview(core.anchor.numpy()).cast("B")) == block["core"], "Shared state mismatch")
        check(
            params_hash(model.experts[role].state_dict())
            == block["workers"][DOMAINS.index(role)]["private"],
            "Expert mismatch",
        )
    else:
        check(params_hash(model.state_dict()) == block["model"], "Single model mismatch")
    return tip


def execute(profile, data, out, device, threads=3, fp32=False, network=None, resume=0, stop_at=0):
    """Network initialization and data acquisition happen before these timers."""
    setup = time.perf_counter()
    validate_device(device, threads)
    r = recipe(profile)
    torch.manual_seed(r.seed)
    peers = network is not None
    rank = network.rank if peers else 0
    layout = network.layout if peers else None
    mode = "peer" if peers else "joint"
    name = layout.role(rank) if peers else "joint"
    roles = (name,) if peers else DOMAINS
    leader = not peers or layout.members(name)[0] == rank
    check(
        (not stop_at)
        or (r.checkpoint_every and resume < stop_at < r.steps and stop_at % r.checkpoint_every == 0),
        "Use a planned intermediate checkpoint",
    )
    meta = verify_data(data, roles, offline=profile in OFFLINE)
    amp = use_amp(device, fp32)
    spec = machine(device, threads, amp)
    contract = make_contract(r, data)
    contract["profile"] = profile
    fingerprint = sha(canonical(contract))
    if peers:
        contract["replicas"] = layout.manifest()
    genesis = sha(canonical(contract))
    root = out / name
    if not resume:
        root.mkdir(exist_ok=False, parents=True)
        (root / "blocks").mkdir()
        dump(root / "contract.json", contract)
        dump(root / "node.json", dict(rank=rank, role=name, layout=contract.get("replicas")))
    else:
        check(root.is_dir() and not (root / "final.json").exists(), "Select an unfinished run to resume")
        check(
            read(root / "node.json") == dict(rank=rank, role=name, layout=contract.get("replicas")),
            "Resume on the same rank",
        )
    model = Decoder(r.model, roles).initialize(r.seed).to(device)
    counted = sum(p.numel() for p in model.parameters())
    check(counted == counts(r.model)["active" if peers else "total"], "Unexpected parameter count")
    opt = make_opt(model, r)
    batches = {}
    dev = {}
    for role in roles:
        batch = r.batches[role]
        v = read_part(data, role, "train", meta, verify=False)
        source = Batches(v, batch, r.model.length, r.seed + 100 * DOMAINS.index(role))
        batches[role] = portion(source, role, layout, rank, batch) if peers else source
        if leader:
            dev[role] = windows(
                read_part(data, role, "dev", meta, verify=False), r.model.length, r.val_tokens
            )
    samples = sum(r.batches[k] // (len(layout.members(k)) if peers else 1) for k in roles)
    core = Averager(model.shared(), r.codec) if peers else None
    ffn = (
        Averager(dict(model.experts[name].named_parameters()), r.codec)
        if peers and len(layout.members(name)) > 1
        else None
    )
    parent = (
        load_checkpoint(root, contract, resume, model, opt, core, ffn, name, r) if resume else genesis
    )

    def score():
        return {k: round(evaluate(model, pair, k, device), 6) for k, pair in dev.items()}

    start_dev = score()
    initial = dict(
        shared=params_hash(model.shared()), expert=params_hash(model.experts[roles[0]].state_dict())
    )
    if peers:
        hello = dict(
            base=fingerprint, common=initial["shared"], expert=initial["expert"], stop_at=stop_at
        )
        gathered = network.gather("ready", parent, resume, hello)
        for i, (other, _, _) in enumerate(gathered):
            check(
                other["base"] == fingerprint
                and other["common"] == initial["shared"]
                and other["stop_at"] == stop_at,
                "Data or initial weights differ",
            )
            if layout.role(i) == name or not resume:
                check(other["expert"] == initial["expert"], "Expert initialization differs")
    elif not resume:
        check(
            all(params_hash(e.state_dict()) == initial["expert"] for e in model.experts.values()),
            "Different experts at start",
        )
    print(
        f"Участник {rank} · {name} · {counted:,} параметров · {device} · {spec['precision']} · старт {start_dev}",
        flush=True,
    )
    stats = dict(
        rank=rank,
        role=name,
        machine=spec,
        parameters=counted,
        initial=initial,
        start_dev=start_dev,
        profile=profile,
        base=fingerprint,
        resume=resume,
        setup_s=round(time.perf_counter() - setup, 6),
    )
    if peers and network.simulation:
        stats["simulation"] = network.simulation
    dump(root / f"start-{resume}.json", stats)
    if peers:
        network.gather("clock", parent, resume, dict(synchronized=True))
    t0 = time.perf_counter()
    start_tx, start_rx = (network.tx, network.rx) if peers else (0, 0)
    train_s = exchange_s = dev_s = save_s = 0.0
    rounds = 0
    step = resume
    warm = None
    trajectory = []
    tick = t0
    while step < r.steps:
        end = r.next_record(step, mode)
        mark = time.perf_counter()
        values = []
        for i in range(step, end):
            values.append(step_model(model, opt, batches, i, mode, r, device, amp))
            if time.perf_counter() - tick >= 30:
                print(f"{name} · шаг {i + 1}/{r.steps}", flush=True)
                tick = time.perf_counter()
        loss = torch.stack(values).mean().item()
        sync(device)
        check(math.isfinite(loss), "Non-finite training loss")
        train_s += time.perf_counter() - mark
        step = end
        mark = time.perf_counter()
        if peers:
            common, records = commit_proposals(network, step, parent, core, ffn, r)
            sync(device)
            rounds += 1
            exchange_s += time.perf_counter() - mark
        is_eval = step == r.steps or step % r.eval_every == 0
        is_snap = bool(r.checkpoint_every and step % r.checkpoint_every == 0 and step < r.steps)
        mark = time.perf_counter()
        metrics = score() if is_eval else {}
        check(all(math.isfinite(x) and 0 < x < 50 for x in metrics.values()), "Invalid evaluation")
        dev_s += time.perf_counter() - mark
        mark = time.perf_counter()
        if peers:
            note = dict(domain=name, private=params_hash(model.experts[name].state_dict()), dev=metrics)
            votes = [p[0] for p in network.gather("receipt", parent, step, note)]
            block = dict(
                step=step,
                parent=parent,
                core=common,
                workers=receipts(layout, records, votes, r, is_eval),
            )
        else:
            block = dict(step=step, parent=parent, dev=metrics, model=params_hash(model.state_dict()))
        proposed = sha(canonical(block))
        if peers:
            agreement = network.gather("confirm", parent, step, proposed)
            check(all(x[0] == proposed for x in agreement), "Participant histories diverged")
            exchange_s += time.perf_counter() - mark
        parent = proposed
        mark = time.perf_counter()
        dump(root / "blocks" / f"{step:08d}.json", block)
        if is_snap:
            checkpoint(root, parent, genesis, step, model, opt, core, ffn)
        save_s += time.perf_counter() - mark
        elapsed = time.perf_counter() - t0
        tokens = (step - resume) * samples * r.model.length
        event = dict(
            step=step,
            tip=parent,
            loss=round(loss, 6),
            dev=metrics,
            run_tokens=tokens,
            wall_s=round(elapsed, 6),
            train_s=round(train_s, 6),
            exchange_s=round(exchange_s, 6),
            dev_s=round(dev_s, 6),
            save_s=round(save_s, 6),
            rounds=rounds,
            sent=network.tx - start_tx if peers else 0,
            received=network.rx - start_rx if peers else 0,
        )
        if is_eval and warm is None and step != r.steps:
            warm = event.copy()
        if is_eval:
            trajectory.append(dict(step=step, seconds=event["wall_s"], dev=metrics))
        log(root, event)
        if stop_at == step:
            print("Плановая остановка на общем снимке", step, flush=True)
            return None
    if peers:
        check(parent == validate_chain(contract, history(root)), "Bad final chain")
    if profile != "probe":
        if peers:
            save_tensor(root / "shared.safetensors", model.shared())
            save_tensor(root / "expert.safetensors", model.experts[name].state_dict())
        else:
            save_tensor(root / "model.safetensors", model.state_dict())
    final = dict(
        **stats, **event, warm=warm, curve=trajectory, full_wall_s=round(time.perf_counter() - setup, 6)
    )
    dump(root / "final.json", final)
    return final
