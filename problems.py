"""Public Russian arithmetic generator. Entire unordered operand pairs stay together."""

from __future__ import annotations

from itertools import combinations_with_replacement
from random import Random

ITEMS = [
    ("карандаш", "карандаша", "карандашей"),
    ("лист", "листа", "листов"),
    ("камень", "камня", "камней"),
    ("кубик", "кубика", "кубиков"),
    ("шарик", "шарика", "шариков"),
    ("жетон", "жетона", "жетонов"),
    ("конверт", "конверта", "конвертов"),
    ("значок", "значка", "значков"),
    ("билет", "билета", "билетов"),
    ("орех", "ореха", "орехов"),
    ("альбом", "альбома", "альбомов"),
    ("рисунок", "рисунка", "рисунков"),
    ("магнит", "магнита", "магнитов"),
    ("фломастер", "фломастера", "фломастеров"),
]
PEOPLE = [
    "Саши",
    "Миши",
    "Коли",
    "Димы",
    "Веры",
    "Нины",
    "Пети",
    "Кати",
    "Тани",
    "Оли",
    "Глеба",
    "Иры",
    "Маши",
    "Даши",
    "Ивана",
    "Сони",
    "Егора",
    "Ани",
]
PLACES = [
    "в коробке",
    "на столе",
    "в ящике",
    "в шкафу",
    "на полке",
    "в пакете",
    "в рюкзаке",
    "в сумке",
    "в корзине",
    "в комнате",
]
OPS = ("+", "-", "max", "min")
SUFFIX = "\nОтвет:"
PAIRS = list(combinations_with_replacement(range(100), 2))
Random(20261221).shuffle(PAIRS)
SPLITS = {"train": PAIRS[1000:], "dev": PAIRS[:500], "test": PAIRS[500:1000]}


def noun(n, forms):
    k, m = n % 10, n % 100
    return forms[2 if 11 <= m <= 14 else 0 if k == 1 else 1 if k in (2, 3, 4) else 2]


def problem(pair, op, rng, form="symbol"):
    lo, hi = sorted(pair)
    a, b = (hi, lo) if op == "-" or rng.randrange(2) else (lo, hi)
    ans = {"+": a + b, "-": a - b, "max": max(a, b), "min": min(a, b)}[op]
    if op in ("+", "-"):
        expr = f"{a} {op} {b}"
        if form == "symbol":
            text = rng.choice(
                [
                    f"Сколько будет {expr}?",
                    f"Вычисли: {expr}.",
                    expr + " =",
                    f"Реши пример: {expr}.",
                    f"Чему равно {expr}?",
                    f"{a}{op}{b}",
                ]
            )
        elif form == "word":
            text = rng.choice(
                [
                    f"К числу {a} прибавь {b}.",
                    f"Найди сумму чисел {a} и {b}.",
                    f"Сложи {a} и {b}.",
                    f"Сколько будет {a} плюс {b}?",
                ]
                if op == "+"
                else [
                    f"Из числа {a} вычти {b}.",
                    f"Найди разность чисел {a} и {b}.",
                    f"Вычти {b} из {a}.",
                    f"Сколько будет {a} минус {b}?",
                ]
            )
        elif form == "held":
            text = (
                f"Увеличь {a} на {b}. Запиши итог." if op == "+" else f"Уменьши {a} на {b}. Запиши итог."
            )
        elif form == "problem":
            item = rng.choice(ITEMS)
            where = rng.choice([f"У {rng.choice(PEOPLE)}", rng.choice(PLACES).capitalize()])
            verb = "был" if noun(a, item) == item[0] else "было"
            action = (
                rng.choice(["Добавили ещё", "Положили ещё", "Принесли ещё"])
                if op == "+"
                else rng.choice(["Убрали", "Забрали", "Взяли"])
            )
            end = (
                rng.choice(["стало", "теперь", "получилось всего"])
                if op == "+"
                else rng.choice(["осталось", "теперь"])
            )
            text = f"{where} {verb} {a} {noun(a, item)}. {action} {b}. Сколько {item[2]} {end}?"
        else:
            raise ValueError(form)
    else:
        degree = "больше" if op == "max" else "меньше"
        adj = "большее" if op == "max" else "меньшее"
        if form == "held":
            text = (
                f"Из пары {a} и {b} оставь только {'наибольшее' if op == 'max' else 'наименьшее'} число."
            )
        else:
            text = rng.choice(
                [
                    f"Какое число {degree}: {a} или {b}?",
                    f"Выбери {adj} из чисел {a} и {b}.",
                    f"Что {degree}, {a} или {b}?",
                    f"Найди {adj} число: {a}, {b}.",
                ]
            )
    return dict(prompt=text + SUFFIX, answer=str(ans), op=op, a=a, b=b, form=form)


def training():
    rng = Random(1977)
    rows = []
    for pair in SPLITS["train"]:
        # Unique train strings and a mix of compact and narrative tasks.
        d = {}
        for op in ("+", "-"):
            for form, n in (("symbol", 12), ("word", 7), ("problem", 24)):
                for _ in range(n):
                    row = problem(pair, op, rng, form)
                    d[row["prompt"]] = row["answer"]
        if pair[0] != pair[1]:
            for op in ("max", "min"):
                for _ in range(10):
                    row = problem(pair, op, rng, "word")
                    d[row["prompt"]] = row["answer"]
        rows.extend(d.items())
    rng.shuffle(rows)
    return rows


def three_pairs(split, count=160000):
    """Reserve dev and test pairs before generating the local training set.

    At least one operand is >=300, so no task from the original 100-299 probe
    can enter this distribution. Both operand orderings have the same owner.
    """
    if split not in ("train", "dev", "test") or not 1 <= count <= 300000:
        raise ValueError("Invalid three-digit partition")
    rng = Random(513568)
    seen = set()
    start, end = {"dev": (0, 500), "test": (500, 1000), "train": (1000, count + 1000)}[split]
    while len(seen) < end:
        pair = tuple(sorted((rng.randint(100, 999), rng.randint(100, 999))))
        if pair[1] < 300 or pair in seen:
            continue
        seen.add(pair)
        if len(seen) > start:
            yield pair


def extra_training(count):
    rng = Random(82171)
    for pair in three_pairs("train", count):
        op = rng.choice(("+", "-", "+", "-", "max", "min", "+", "-", "+", "-"))
        if pair[0] == pair[1] and op in ("min", "max"):
            op = "+"
        form = "word" if op in ("min", "max") else rng.choice(("problem", "problem", "word", "symbol"))
        row = problem(pair, op, rng, form)
        yield row["prompt"] + " " + row["answer"]


def evaluation(split, kind="standard"):
    """Standard and paraphrased prompts use the same pairs. Extrapolation uses new numbers."""
    if split not in ("dev", "test") or kind not in ("standard", "held", "long", "wide", "far"):
        raise ValueError((split, kind))
    rows = []
    rng = Random(1000 if split == "dev" else 1001)
    pairs = three_pairs(split) if kind == "wide" else SPLITS[split]
    for i, pair in enumerate(pairs):
        op = ("+", "-", "+", "-", "max", "min", "+", "-", "+", "-")[i % 10]
        if op in ("min", "max") and pair[0] == pair[1]:
            op = "+"
        if kind == "long":
            pair = (pair[0] + 100, pair[1] + 200)
        elif kind == "far":
            pair = (pair[0] + 1000, pair[1] + 2000)
        form = (
            "word"
            if op in ("min", "max")
            else ("problem" if i % 10 in (6, 7, 8, 9) else "word" if i % 10 in (2, 3) else "symbol")
        )
        # Always draw the standard orientation first so paraphrases are paired.
        row = problem(pair, op, rng, form)
        if kind == "held":
            a, b = row["a"], row["b"]
            question = {
                "+": f"Увеличь {a} на {b}. Запиши итог.",
                "-": f"Уменьши {a} на {b}. Запиши итог.",
                "min": f"Из пары {a} и {b} оставь только наименьшее число.",
                "max": f"Из пары {a} и {b} оставь только наибольшее число.",
            }[op]
            row.update(prompt=question + SUFFIX, form="held")
        rows.append(row)
    return rows
