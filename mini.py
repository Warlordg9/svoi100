"""Small offline corpus for protocol tests only. Not a source of model training results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from tokenizers import Tokenizer
from checksums import digest
from problems import problem, SPLITS
import random


def build(path, tokenizer):
    path.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(tokenizer, path / "tokenizer.json")
    tok = Tokenizer.from_file(str(tokenizer))
    info = dict(
        vocab=tok.get_vocab_size(),
        tokenizer_sha256=digest(tokenizer),
        input="offline_smoke_only",
        parts={},
    )
    starts = ["Утром", "В тот вечер", "Ночью", "Вчера", "Сегодня", "В полдень"]
    places = ["на берегу", "на крыше", "у озера", "у порога", "между соснами", "во дворе"]
    endings = [
        "появился незнакомец.",
        "остались следы.",
        "возникло голубое сияние.",
        "вдруг стало тихо.",
        "послышались голоса.",
        "зашуршала листва.",
    ]
    for index, split in enumerate(("train", "dev", "test")):
        rng = random.Random(18 + index)
        story = [
            f"{t} {where} {event}"
            for t in starts[2 * index : 2 * index + 2]
            for where in places
            for event in endings
        ]
        items = [problem(pair, "+", rng) for pair in SPLITS[split][:100]]
        for name, texts in (
            ("story", story),
            ("math", [r["prompt"] + " " + r["answer"] for r in items]),
        ):
            buf = [v for e in tok.encode_batch(texts) for v in [1, *e.ids, 2]]
            key = f"{name}.{split}"
            file = path / (key + ".bin")
            np.array(buf, dtype="<u2").tofile(file)
            info["parts"][key] = dict(tokens=len(buf), documents=len(texts), sha256=digest(file))
    (path / "corpus.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--tokenizer", type=Path, default=Path(__file__).parent / "assets" / "tokenizer.json")
    a = p.parse_args()
    build(a.out, a.tokenizer)
