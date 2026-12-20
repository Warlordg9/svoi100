"""Generate from the saved model only. Math uses the same token head as storytelling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from release import verify
from model import DOMAINS

PAD, BOS, EOS = 0, 1, 2
SUFFIX = "\nОтвет:"


def text_input(text):
    text = text.strip()
    if not text or len(text) > 4000 or any(s in text for s in ("<s>", "</s>", "<pad>", "<unk>")):
        raise ValueError("Нужен непустой текст без специальных маркеров длиной до 4000 символов.")
    return text


def pad_right(rows, device):
    end = torch.tensor([len(row) - 1 for row in rows], device=device)
    width = max(map(len, rows))
    x = torch.tensor([row + [PAD] * (width - len(row)) for row in rows], device=device)
    return x, end


@torch.inference_mode()
def route_batch(net, rows, device):
    """Prior-free two-way routing by prefix likelihood, before appending any answer prefix."""
    x, _ = pad_right(rows, device)
    if x.shape[1] <= 1:
        raise ValueError("Empty prefix")
    score = []
    for d in DOMAINS:
        logits = net(x[:, :-1], d)
        z = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], ignore_index=PAD, reduction="none")
        score.append(z.sum(1) / (x[:, 1:] != PAD).sum(1).clamp(min=1))
    return torch.stack(score, dim=1).cpu()


@torch.inference_mode()
def greedy_batch(net, rows, domain, device, max_new=9):
    """No constrained vocabulary or calculator. Exact success additionally requires EOS."""
    results = [[] for _ in rows]
    active = list(range(len(rows)))
    finished = [False] * len(rows)
    for _ in range(max_new):
        if not active:
            break
        history = [(rows[i] + results[i])[-net.config.length :] for i in active]
        ids, last = pad_right(history, device)
        next_ids = net(ids, domain, last=last).argmax(-1).cpu().tolist()
        keep = []
        for i, k in zip(active, next_ids):
            if k == EOS:
                finished[i] = True
            else:
                results[i].append(k)
                keep.append(i)
        active = keep
    return results, finished


@torch.inference_mode()
def sample(net, prefix, domain, device, n, temperature, seed, topk=50):
    rng = torch.Generator().manual_seed(seed)
    ids = prefix.copy()
    for _ in range(n):
        tokens = torch.tensor([ids[-net.config.length :]], device=device)
        logits = net(tokens, domain, last=True)[0].float().cpu()
        logits[[PAD, BOS, 3]] = -torch.inf
        if temperature > 0:
            best, ix = logits.topk(topk)
            idx = torch.multinomial((best / temperature).softmax(-1), 1, generator=rng)
            token = ix[idx].item()
        else:
            token = logits.argmax().item()
        if token == EOS:
            break
        ids.append(token)
    return ids[len(prefix) :]


class Session:
    def __init__(self, path, device="cpu", anchor=None, update=None, gate=None):
        self.model, self.info = verify(path, anchor)
        self.update = None
        if update is not None:
            from specialize import attach

            self.update = attach(self.model, self.info["tip"], update)
        self.model.to(device)
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.gate = None
        if gate:
            from selector import load_gate

            self.gate = load_gate(gate, path / "tokenizer.json")
        self.device = device

    @classmethod
    def reference(cls, folder, token_path, device="cpu"):
        from assess import local_baseline
        from fetch import digest
        from exchange import check

        net, contract, mode, tip = local_baseline(folder)
        check(mode == "joint", "The reference must contain two experts")
        check(contract["corpus"]["tokenizer_sha256"] == digest(token_path), "Wrong reference tokenizer")
        obj = cls.__new__(cls)
        obj.model = net.to(device)
        obj.tok = Tokenizer.from_file(str(token_path))
        obj.info, obj.update, obj.gate, obj.device = {"tip": tip}, None, None, device
        return obj

    def ask(self, text, mode="auto", n=90, temperature=0.72, seed=17):
        text = text_input(text)
        if not 1 <= n <= 512 or not 0 <= temperature <= 2:
            raise ValueError("Неверная длина или температура")
        prefix = [BOS] + self.tok.encode(text).ids
        scores = None
        if mode == "auto" and self.gate is not None:
            from selector import predict

            margin = predict(self.gate, prefix[1 : self.model.config.length])
            scores = {"selector": round(margin, 6)}
            mode = "math" if margin > 0 else "story"
        elif mode == "auto":
            scores = route_batch(self.model, [prefix[: self.model.config.length]], self.device)[0]
            mode = DOMAINS[int(scores.argmin())]
            scores = {d: round(float(s), 4) for d, s in zip(DOMAINS, scores)}
        if mode == "math":
            text = text_input(re.sub(r"\s*Ответ:\s*$", "", text))
            prompt = text + SUFFIX
            if len(self.tok.encode(prompt).ids) + 1 > self.model.config.length - 10:
                raise ValueError("Слишком длинное условие для арифметики")
            output, ended = greedy_batch(
                self.model, [[BOS] + self.tok.encode(prompt).ids], mode, self.device
            )
            decoded = self.tok.decode(output[0], skip_special_tokens=False).strip()
            return dict(mode=mode, result=decoded, eos=ended[0], scores=scores, tokens=len(output[0]))
        if mode != "story":
            raise ValueError("Unknown mode")
        ids = sample(self.model, prefix, mode, self.device, n, temperature, seed)
        return dict(mode=mode, result=self.tok.decode(ids), scores=scores, tokens=len(ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Свой · локальное продолжение текста и арифметика")
    p.add_argument("prompt")
    p.add_argument("--model", type=Path, default=Path(__file__).parent / "weights")
    p.add_argument("--mode", choices=("story", "math", "auto"), default="auto")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--tokens", type=int, default=90)
    p.add_argument("--temperature", type=float, default=0.72)
    p.add_argument("--json", action="store_true")
    p.add_argument("--tip", help="Pin a known release ID before generating")
    p.add_argument("--reference", type=Path, help="Compare to the separately trained joint model")
    p.add_argument("--update", type=Path, help="Install a compatible local math expert at inference")
    p.add_argument("--gate", type=Path, help="Use a separately trained prefix classifier in auto mode")
    p.add_argument("--compare-update", type=Path, help="Run both versions of the arithmetic path")
    args = p.parse_args()
    if args.compare_update and (args.mode != "math" or args.update):
        p.error("Use --compare-update only with --mode math and without --update")
    torch.set_num_threads(3)
    if args.gate and args.mode != "auto":
        p.error("--gate is only meaningful with --mode auto")
    if args.reference:
        if args.update or args.compare_update or args.gate or args.tip:
            p.error("Use --reference alone with a compatible tokenizer and no separate updates")
        session = Session.reference(args.reference, args.model / "tokenizer.json", args.device)
    else:
        session = Session(args.model, args.device, args.tip, args.update, args.gate)
    value = session.ask(args.prompt, args.mode, args.tokens, args.temperature, args.seed)
    if args.compare_update:
        from specialize import attach

        attach(session.model, session.info["tip"], args.compare_update)
        branch = session.ask(args.prompt, "math")
        if args.json:
            print(json.dumps(dict(base=value, updated=branch), ensure_ascii=False, indent=2))
        else:
            for name, result in (("Исходная модель", value), ("После замены модуля", branch)):
                print(name, "—", result["result"], "" if result["eos"] else "(ответ не завершён)")
    else:
        print(
            json.dumps(value, ensure_ascii=False, indent=2)
            if args.json
            else (args.prompt.rstrip() if value["mode"] == "story" else "") + value["result"]
        )
