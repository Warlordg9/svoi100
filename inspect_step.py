"""Read-only accuracy on dev for a checkpoint or a complete training history."""

from pathlib import Path
import argparse
import torch
from tokenizers import Tokenizer
from safetensors import safe_open
from safetensors.torch import load_file
from model import Decoder
from release import read, load_recipe
from assess import math_test
from exchange import params_hash, check, sha, canonical, flatten
from fetch import digest


def check_history(root, contract, step, joint):
    recipe = load_recipe(contract)
    check(0 < step <= recipe.steps, "Step outside the original training plan")
    cursor = 0
    tip = sha(canonical(contract))
    while cursor < step:
        cursor = recipe.next_record(cursor, "joint" if joint else "peer")
        block = read(root / "blocks" / f"{cursor:08d}.json")
        check(block["step"] == cursor and block["parent"] == tip, "Broken checkpoint history")
        tip = sha(canonical(block))
    check(cursor == step, "No checkpoint at the requested step")
    return block, tip


def inspect(run, data, step, joint=False):
    root = run / ("joint" if joint else "math")
    contract = read(root / "contract.json")
    c = load_recipe(contract).model
    check(digest(data / "tokenizer.json") == contract["corpus"]["tokenizer_sha256"], "Wrong tokenizer")
    token = Tokenizer.from_file(str(data / "tokenizer.json"))
    block, tip = check_history(root, contract, step, joint)
    snapshot = root / "development" / f"{step:08d}.safetensors"
    if step == contract["recipe"]["steps"]:
        check(read(root / "final.json")["tip"] == tip, "Mismatched final state")
        if joint:
            state = load_file(str(root / "model.safetensors"))
        else:
            state = load_file(str(root / "shared.safetensors"))
            state.update(
                {"experts.math." + k: v for k, v in load_file(str(root / "expert.safetensors")).items()}
            )
    elif snapshot.exists():
        state = load_file(str(snapshot))
    else:
        metadata = root / f"resume-{step}.json"
        check(metadata.is_file(), f"Missing step {step}. Only two recent checkpoints are retained.")
        meta = read(metadata)
        f = root / f"resume-{step}.safetensors"
        check(meta["file_sha256"] == digest(f), "Incomplete state")
        check(tip == meta["tip"] and step == meta["step"], "Checkpoint mismatch")
        with safe_open(str(f), framework="pt") as t:
            state = {k[6:]: t.get_tensor(k) for k in t.keys() if k.startswith("param.")}
    net = Decoder(c, ["story", "math"] if joint else ["math"])
    net.load_state_dict(state, strict=True)
    if joint:
        check(params_hash(net.state_dict()) == block["model"], "Wrong joint model")
    else:
        check(
            sha(memoryview(flatten(net.shared()).numpy()).cast("B")) == block["core"],
            "Wrong shared model",
        )
        check(
            params_hash(net.experts["math"].state_dict()) == block["workers"][1]["private"],
            "Wrong expert",
        )
    return math_test(net.eval(), token, "dev", "standard", "cpu", "math")[0]


def accuracy_curve(run, data, joint=False):
    root = run / ("joint" if joint else "math")
    recipe = load_recipe(read(root / "contract.json"))
    check(recipe.checkpoint_every > 0, "Set checkpoint_every to a positive number during training")
    check((root / "final.json").is_file(), "Training has not finished")
    steps = sorted(int(p.stem.split("-")[1]) for p in root.glob("resume-*.json")) + [recipe.steps]
    return {str(step): inspect(run, data, step, joint) for step in steps}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--step", type=int)
    modes.add_argument("--curve", action="store_true", help="All saved checkpoints plus the final model")
    p.add_argument("--joint", action="store_true", help="Inspect the single-process control")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.curve:
        import json

        print(json.dumps(accuracy_curve(a.run, a.data, a.joint), indent=2))
    else:
        print(canonical(inspect(a.run, a.data, a.step, a.joint)).decode())
