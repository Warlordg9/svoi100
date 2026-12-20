"""Reproduce the corpus split and byte-level BPE from the training partition only."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import unicodedata

os.environ.setdefault("RAYON_NUM_THREADS", "5")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from fetch import SOURCE, digest
import problems

VOCAB = 7744
PAD, BOS, EOS = 0, 1, 2
UNWANTED = re.compile(
    r"эротич|эротик|порногр|интимн|обнаж[её]н|изнасил|сексуал|секс[а-я]*\b|оргазм|раздевал[аи]сь|постельн.{1,7}сцен|гол[ао]я? груд|педофил|проститут|<[/]?s>|<pad>|http[s]?://",
    re.I,
)


def stories(folder):
    import pyarrow.parquet as pq

    seen = set()
    stats = Counter()
    result = []
    for name, expected in SOURCE["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Bad input {name}")
        for batch in pq.ParquetFile(folder / name).iter_batches(
            batch_size=2000, columns=["text_ru", "genre"]
        ):
            for text, genre in zip(batch[0].to_pylist(), batch[1].to_pylist()):
                stats["total"] += 1
                text = unicodedata.normalize("NFC", text or "").replace("\r", "").strip()
                if not 360 <= len(text) <= 5400 or any(
                    v in (genre or "").lower() for v in ("horror", "erotic", "adult", "gore")
                ):
                    stats["length_or_genre"] += 1
                    continue
                if UNWANTED.search(text) or len(re.findall(r"[А-Яа-яЁё]", text)) < len(text) * 0.55:
                    stats["filter"] += 1
                    continue
                text = re.sub("[ \t\u00a0]+", " ", re.sub(r"\n{3,}", "\n\n", text))
                head = re.sub(r"\W+", "", text[:450].lower().replace("ё", "е"))[:180]
                if head in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(head)
                result.append(text)
    random.Random(1601).shuffle(result)
    stats["kept"] = len(result)
    return dict(train=result[2048:], dev=result[:1024], test=result[1024:2048]), dict(stats)


def new_tokenizer(texts):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        min_frequency=3,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
    )
    tok.train_from_iterator(texts, trainer, length=len(texts))
    if tok.get_vocab_size() != VOCAB:
        raise ValueError("Unexpected vocabulary size")
    return tok


def write_tokens(path, rows, tokenizer):
    count = 0
    byte_count = 0
    with path.open("xb") as f:
        for i in range(0, len(rows), 512):
            texts = rows[i : i + 512]
            enc = tokenizer.encode_batch(texts, add_special_tokens=False)
            seq = []
            for text, e in zip(texts, enc):
                seq.append(BOS)
                seq.extend(e.ids)
                seq.append(EOS)
                byte_count += len(text.encode())
            f.write(np.asarray(seq, dtype="<u2").tobytes())
            count += len(seq)
    return dict(documents=len(rows), tokens=count, utf8_bytes=byte_count, sha256=digest(path))


def build(raw, out, pinned=None):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty corpus directory")
    story, counts = stories(raw)
    print("Selected", counts, flush=True)
    math = {"train": [p + " " + a for p, a in problems.training()]}
    for k in ("dev", "test"):
        math[k] = [r["prompt"] + " " + r["answer"] for r in problems.evaluation(k)]
    tok_path = out / "tokenizer.json"
    if pinned:
        tok_path.write_bytes(pinned.read_bytes())
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tokenizer = new_tokenizer(story["train"][:15000] + math["train"][:42000])
        tokenizer.save(str(tok_path))
    for sample in ["Привет! 12345", "У Веры было 25 книг.", "7-2\nОтвет: 5"]:
        if tokenizer.decode(tokenizer.encode(sample).ids) != sample:
            raise ValueError("BPE round trip failed")
    print(
        "Trained tokenizer",
        tokenizer.get_vocab_size(),
        tokenizer.encode("7-2\nОтвет: 5").ids,
        flush=True,
    )
    manifest = {
        "input": SOURCE,
        "selection": counts,
        "vocab": tokenizer.get_vocab_size(),
        "tokenizer_sha256": digest(tok_path),
        "parts": {},
    }
    for split in ("dev", "test", "train"):
        for domain, rows in [("math", math[split]), ("story", story[split])]:
            key = f"{domain}.{split}"
            part = write_tokens(out / (key + ".bin"), rows, tokenizer)
            manifest["parts"][key] = part
            print(key, part, flush=True)
    (out / "corpus.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokenizer", type=Path, help="Use the committed BPE to guarantee identical IDs")
    a = p.parse_args()
    build(a.raw, a.out, a.tokenizer)
