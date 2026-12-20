"""CLI for the Свой 100 experiment. Run in an isolated Python 3.11/3.12 environment."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).parent.resolve()
PROFILES = ("smoke", "probe", "bench", "train")


def flags(p, profile=True):
    if profile:
        p.add_argument(
            "--profile",
            choices=PROFILES,
            default="smoke",
            help="smoke и probe работают без скачивания рассказов",
        )
    p.add_argument("--out", type=Path, help="Каталог нового запуска или прежний каталог для --resume")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--fp32", action="store_true", help="Отключить BF16")


def parser():
    p = argparse.ArgumentParser(description="Свой 100 · обучение в группе или на одном устройстве")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("doctor", help="Проверить компоненты, процессор, GPU и место на диске")
    q = s.add_parser("plan", help="Показать размер модели и обмена до запуска")
    q.add_argument("profile", choices=PROFILES, nargs="?", default="bench")
    q.add_argument("--nodes", type=int, default=2)
    q.add_argument("--json", action="store_true")
    q = s.add_parser("data", help="Подготовить данные только для нужной роли")
    q.add_argument("role", choices=("story", "math", "both"), nargs="?", default="both")
    q.add_argument("--data", type=Path, default=Path("data"))
    q.add_argument("--raw", type=Path)
    q.add_argument("--download", action="store_true")
    q.add_argument("--test", action="store_true")
    q = s.add_parser("info", help="Открыть приглашение без подключения")
    q.add_argument("invitation", type=Path)
    for name, label in [
        ("host", "Создать комнату"),
        ("solo", "Оба эксперта на одном компьютере"),
        ("demo", "Запустить несколько участников локально"),
        ("join", "Подключить свой компьютер по приглашению"),
    ]:
        q = s.add_parser(name, help=label)
        flags(q, name != "join")
        if name in ("host", "demo"):
            q.add_argument("--nodes", type=int, choices=(2, 3, 4), default=2)
        if name != "join":
            q.add_argument("--resume", type=int, default=0)
            q.add_argument(
                "--stop-at", type=int, default=0, help="Контролируемая остановка на этапе сохранения"
            )
        if name == "host":
            q.add_argument(
                "--port", type=int, default=29664, help="0 — свободный порт, иначе 1024–65535"
            )
            q.add_argument("--network", choices=("local", "tailscale"), default="local")
            q.add_argument("--ip", help="Собственный IPv4 из приложения Tailscale")
            q.add_argument("--advertise", help="Tailscale IPv4 при ручной пересылке на loopback")
        if name == "demo":
            q.set_defaults(device="cpu", threads=2)
            q.add_argument("--devices", help="Через запятую, по одному устройству на процесс")
            q.add_argument(
                "--mbps",
                type=float,
                default=0,
                help="Для двух локальных процессов ограничить передачу весов в каждом направлении, Мбит/с",
            )
            q.add_argument(
                "--rtt-ms",
                type=float,
                default=0,
                help="Имитировать задержку туда и обратно между двумя локальными процессами, мс",
            )
        if name == "join":
            q.add_argument("invitation", type=Path)
            q.add_argument("--yes", action="store_true", help="Подтверждаю проверенное приглашение")
            q.add_argument(
                "--via", help="IPv4 этой же машины в моей сети Tailscale или 127.0.0.1 для SSH"
            )
    q = s.add_parser("compare", help="Сопоставить парный запуск с одним или несколькими одиночными")
    q.add_argument("team", type=Path)
    q.add_argument("solo", type=Path, nargs="+")
    q.add_argument("--json", action="store_true")
    q.add_argument("--out", type=Path)
    q = s.add_parser("verify", help="Проверить журнал и итоговые веса")
    q.add_argument("path", type=Path)
    q.add_argument("--tip")
    q = s.add_parser("evaluate", help="Проверить качество на отложенных данных")
    q.add_argument("path", type=Path)
    q.add_argument("--data", type=Path, default=Path("data"))
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    q.add_argument("--split", choices=("dev", "test"), default="dev")
    q.add_argument("--full", action="store_true", help="Весь текст и пять групп задач")
    q.add_argument(
        "--math-only", action="store_true", help="Только точные ответы на сгенерированные задачи"
    )
    q.add_argument("--update", type=Path)
    q = s.add_parser("ask", help="Продолжить текст уже обученной моделью")
    q.add_argument("path", type=Path)
    q.add_argument("text")
    q.add_argument("--mode", choices=("story", "math", "auto"), default="auto")
    q.add_argument("--tokens", type=int, default=50)
    q.add_argument("--seed", type=int, default=17)
    q.add_argument("--temperature", type=float, default=0.72)
    q.add_argument("--update", type=Path, help="Сменный модуль математики")
    q.add_argument("--gate", type=Path, help="Дополнительный классификатор для auto")
    q.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    q = s.add_parser("checkpoints", help="Список сохранённых шагов на этом узле")
    q.add_argument("path", type=Path)
    q = s.add_parser("fork", help="Скопировать проверенный снимок узла в чистый каталог")
    q.add_argument("path", type=Path)
    q.add_argument("--step", type=int, required=True)
    q.add_argument("--out", type=Path, required=True)
    q = s.add_parser("assemble", help="Дособрать выпуск после прерывания финальной передачи")
    q.add_argument("host", type=Path)
    q.add_argument("expert", type=Path)
    q.add_argument("--out", type=Path, required=True)
    return p


def check_install():
    import importlib.util

    missing = [
        k
        for k in ("torch", "numpy", "cryptography", "tokenizers", "safetensors")
        if importlib.util.find_spec(k) is None
    ]
    if sys.version_info < (3, 11) or missing:
        sys.exit(
            "Требуется Python 3.11/3.12. Не хватает "
            + ", ".join(missing)
            + "\nУстановите зависимости по README.md или запустите start.py"
        )


def show(name, n):
    from plans import describe

    plan = describe(name, n)
    print(
        f"{name} · параметров {plan['parameters']['total']:,} · шагов {plan['steps']} · токенов {plan['tokens']:,} · раундов {plan['rounds']}"
    )
    for item in plan["assignments"]:
        print(
            f"  {item['rank']} · {item['role']} · строк за шаг {item['batch']} · отправит {item['tx'] / 1e6:.2f} МБ · получит {item['rx'] / 1e6:.2f} МБ"
        )
    print(
        f"Финальная передача математики организатору · {plan['export_bytes'] / 1e6:.2f} МБ. Дополнительно идут заголовки, подтверждения и служебный трафик."
    )
    if name in ("smoke", "probe"):
        print("Проверочные повторы искусственных данных. Для выводов о качестве непригодны.")
    return plan


def ticket_info(msg):
    p = show(msg["profile"], msg["size"])
    rank = msg["rank"]
    print(
        f"Ваше место {rank} · {p['assignments'][rank]['role']} · адрес {msg['ip']}:{msg['port']} · срок до {time.strftime('%H:%M:%S', time.localtime(msg['until']))}"
    )
    if msg["resume"]:
        print("Возобновление со шага", msg["resume"])
    if msg["stop_at"]:
        print("Остановка на шаге", msg["stop_at"])
    print(
        "Сверьте отправителя и адрес отдельно. Программа передаст числовые обновления, метрики, тип оборудования и версии библиотек."
    )


def target(a, profile, rank):
    if a.out:
        return a.out
    if getattr(a, "resume", 0):
        raise ValueError("Для продолжения укажите прежнюю папку --out")
    now = time.strftime("%Y%m%d-%H%M%S")
    return Path("runs") / f"{profile}-{now}-{a.cmd}-{rank}-{os.getpid()}"


def participate(a):
    import invites
    from plans import recipe, layout_for, pick_device, validate_device, data_for
    from exchange import check
    from model import DOMAINS
    from finish import finish
    from run import execute

    guest = a.cmd == "join"
    if guest:
        msg = invites.load(a.invitation)
        a.resume = msg["resume"]
        a.stop_at = msg["stop_at"]
        a.profile = msg["profile"]
        a.nodes = msg["size"]
        rank = msg["rank"]
        ticket_info(msg)
        if a.via:
            print("Адрес подключения уточнён вручную", invites.address(a.via))
        if not a.yes and input("Я доверяю организатору и хочу начать [да/y]: ").strip().lower() not in (
            "да",
            "y",
            "yes",
        ):
            raise ValueError("Отменено до подключения")
        if a.resume and not a.out and not a.yes:
            location = (
                input("Ваша прежняя папка запуска с сохранённым снимком: ").strip().strip('"').strip("'")
            )
            if location:
                a.out = Path(location if os.name == "nt" else location.replace("\\ ", " ")).expanduser()
    else:
        rank = 0
    solo = a.cmd == "solo"
    r = recipe(a.profile)
    roles = DOMAINS if solo else [layout_for(r, a.nodes).role(rank)]
    device = pick_device(a.device)
    validate_device(device, a.threads)
    out = target(a, a.profile, rank)
    name = "joint" if solo else roles[0]
    if a.resume:
        check(
            (out / name / f"resume-{a.resume}.json").is_file(),
            "На этом узле нет нужного снимка. Проверьте --out и номер шага.",
        )
    else:
        check(
            not (out / name).exists() and not (out / "report.json").exists(),
            "Выберите новый каталог для запуска",
        )
    if a.stop_at:
        check(
            r.checkpoint_every and a.resume < a.stop_at < r.steps and not a.stop_at % r.checkpoint_every,
            "Нужна промежуточная точка сохранения",
        )
    print("Папка запуска", out, flush=True)
    data = data_for(a.data, a.profile, roles)
    if a.cmd == "host":
        show(a.profile, a.nodes)
        check(not a.ip or a.network == "tailscale", "Для --ip выберите --network tailscale")
        ip = a.ip or invites.tailscale_ip() if a.network == "tailscale" else invites.LOOPBACK
        if a.network == "tailscale":
            check(ip != invites.LOOPBACK, "Нужен адрес Tailscale")
        if ip == invites.LOOPBACK and not a.advertise:
            print("Только локальный адрес. Для интернета используйте частную сеть или SSH.")
        room = invites.host(out, ip, a.port, a.profile, a.nodes, a.resume, a.stop_at, a.advertise)
    elif guest:
        room = invites.guest(msg, a.via)
    else:
        room = contextlib.nullcontext()
    with room as network:
        if network and os.environ.get("SVOI_DEMO_SHAPE"):
            network.shape(*json.loads(os.environ["SVOI_DEMO_SHAPE"]))
        final = execute(a.profile, data, out, device, a.threads, a.fp32, network, a.resume, a.stop_at)
        return finish(out, data, final, network)


def demo(a):
    from plans import data_for, recipe, layout_for
    from exchange import check
    import invites
    from model import DOMAINS
    from release import read

    out = target(a, a.profile, 0)
    devices = a.devices.split(",") if a.devices else [a.device] * a.nodes
    check(
        len(devices) == a.nodes and all(d in ("cpu", "mps", "cuda", "auto") for d in devices),
        "One device per participant",
    )
    check(a.resume or not out.exists(), "Choose a new folder for the local demo")
    env = os.environ.copy()
    env.pop("SVOI_DEMO_SHAPE", None)
    if a.mbps or a.rtt_ms:
        check(
            a.nodes == 2 and (a.mbps == 0 or 1 <= a.mbps <= 10000) and 0 <= a.rtt_ms <= 5000,
            "Для имитации нужны два процесса. Допустимо 1–10000 Мбит/с и 0–5000 мс.",
        )
        env["SVOI_DEMO_SHAPE"] = json.dumps([a.mbps, a.rtt_ms])
        print("Имитация канала · Мбит/с", a.mbps or "без ограничения", "· RTT, мс", a.rtt_ms, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    data_for(a.data, a.profile, DOMAINS)
    base = [sys.executable, "-B", str(HERE / "svoi.py")]
    common = ["--threads", str(a.threads), "--data", str(a.data)] + (["--fp32"] if a.fp32 else [])
    started = []
    layout = layout_for(recipe(a.profile), a.nodes)
    host = out / "node-0"
    previous = set((host / "invitations").glob("*.svoi"))

    def start(rank, params):
        log = out / f"node-{rank}-{a.resume}.log"
        with log.open("ab") as stream:
            started.append(
                subprocess.Popen(
                    [
                        *base,
                        *params,
                        *common,
                        "--out",
                        str(out / f"node-{rank}"),
                        "--device",
                        devices[rank],
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            )

    def status():
        for i, p in enumerate(started):
            if p.poll() not in (None, 0):
                log = out / f"node-{i}-{a.resume}.log"
                raise RuntimeError(
                    f"Участник {i} остановился. См. {log}\n"
                    + log.read_text(encoding="utf-8", errors="replace")[-1200:]
                )

    try:
        start(
            0,
            [
                "host",
                "--port",
                "0",
                "--profile",
                a.profile,
                "--nodes",
                str(a.nodes),
                "--stop-at",
                str(a.stop_at),
                "--resume",
                str(a.resume),
            ],
        )
        deadline = time.monotonic() + 120
        old = set()
        print("Локальная проверка. Все процессы на одном компьютере.", out, flush=True)
        for i in range(1, a.nodes):
            while True:
                status()
                if time.monotonic() > deadline:
                    raise TimeoutError("Host invitation timed out")
                paths = [p for p in (host / "invitations").glob(f"peer-{i}-*.svoi") if p not in previous]
                if paths:
                    latest = max(paths, key=lambda p: p.stat().st_mtime_ns)
                    try:
                        ticket = invites.load(latest)
                        if ticket["resume"] == a.resume and (not old or ticket["room"] in old):
                            old.add(ticket["room"])
                            break
                    except (ValueError, OSError):
                        pass
                time.sleep(0.1)
            start(i, ["join", str(latest), "--yes"])
        last = 0
        while any(p.poll() is None for p in started):
            status()
            if time.monotonic() - last > 10:
                progress = host / "story/progress.jsonl"
                if progress.exists():
                    with contextlib.suppress(IndexError, json.JSONDecodeError):
                        print(
                            "Шаг", json.loads(progress.read_bytes().splitlines()[-1])["step"], flush=True
                        )
                last = time.monotonic()
            time.sleep(0.2)
        status()
        if a.stop_at:
            tips = {
                read(out / f"node-{i}" / layout.role(i) / f"resume-{a.stop_at}.json")["tip"]
                for i in range(a.nodes)
            }
            check(len(tips) == 1, "No common checkpoint")
            print("Общий снимок", a.stop_at, tips.pop())
            return
        report = read(host / "report.json")
        for i in range(1, a.nodes):
            other = read(out / f"node-{i}" / "report.json")
            check(
                other["tip"] == report["tip"] and other["workers"] == report["workers"],
                "Reports disagree",
            )
        print(
            f"Согласовано · участников {a.nodes} · {report['seconds']:.3f} с · {report['tokens_s']} ток./с · {report['tip']}"
        )
        print("Отчёт", host / "report.json")
    finally:
        for p in started:
            if p.poll() is None:
                p.terminate()
        for p in started:
            try:
                p.wait(7)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    a = parser().parse_args()
    check_install()
    from plans import describe, pick_device, machine, use_amp, prepare_role
    import torch

    torch.set_num_threads(2)
    if a.cmd == "doctor":
        import importlib.util

        d = pick_device()
        print(json.dumps(machine(d, 2, use_amp(d, False)), ensure_ascii=False, indent=2))
        print("Свободно ГБ", round(shutil.disk_usage(".").free / 1e9, 1))
        print(
            "Обработка рассказов",
            "доступна" if importlib.util.find_spec("pyarrow") else "нужен requirements-data.txt",
        )
        print("Полная модель", describe("bench")["parameters"]["total"], "параметров")
        from invites import server_context

        server_context()
        print("TLS 1.3 · временный сертификат создан локально. Порт не открывался.")
    elif a.cmd == "plan":
        print(json.dumps(describe(a.profile, a.nodes), indent=2)) if a.json else show(a.profile, a.nodes)
    elif a.cmd == "info":
        import invites

        ticket_info(invites.load(a.invitation))
    elif a.cmd == "data":
        for role in ["story", "math"] if a.role == "both" else [a.role]:
            prepare_role(a.data, role, a.download, a.raw, a.test)
            print("Готово", role, a.data)
    elif a.cmd in ("host", "join", "solo"):
        participate(a)
    elif a.cmd == "demo":
        demo(a)
    elif a.cmd == "fork":
        from recovery import fork

        print("Проверенный снимок", fork(a.path, a.step, a.out))
    elif a.cmd == "assemble":
        from recovery import assemble

        print("Проверенный выпуск", assemble(a.host, a.expert, a.out))
    elif a.cmd == "checkpoints":
        from release import read

        found = sorted(a.path.glob("*/resume-*.json"), key=lambda p: int(p.stem.split("-")[1]))
        if not found:
            raise ValueError(
                "Промежуточных снимков нет. Укажите папку своего запуска, например runs/long."
            )
        for path in found:
            obj = read(path)
            print(path.parent.name, obj["step"], obj["tip"])
    elif a.cmd == "compare":
        from compare import compare_files

        compare_files(a.team, a.solo, a.json, a.out)
    elif a.cmd in ("ask", "verify", "evaluate"):
        from release import verify
        from generate import Session

        p = a.path
        if (p / "model").is_dir():
            p = p / "model"
        if (p / "joint").is_dir():
            p = p / "joint"
        solo = (p / "model.safetensors").exists()
        if a.cmd == "verify":
            if solo:
                from compare import verify_single

                print(verify_single(p, a.tip))
            else:
                print(verify(p, a.tip)[1])
        elif a.cmd == "evaluate":
            from assess import assess
            from release import read

            if not a.math_only and not (a.data / ("story." + a.split + ".bin")).is_file():
                raise ValueError("Подготовьте обе части данных через data both --download --test")
            if a.math_only and solo:
                a.data = p
            if read(p / "contract.json").get("profile") in ("smoke", "probe"):
                raise ValueError("Для оценки качества сначала обучите bench или train")
            assess(p, a.data, a.out, a.split, pick_device(a.device), a.full, solo, a.update, a.math_only)
            print("Метрики", a.out / "metrics.json")
        else:
            d = pick_device(a.device)
            if solo and (a.update or a.gate):
                raise ValueError("Дополнительные модули подключаются к собранной модели группы")
            model = (
                Session.reference(p, p / "tokenizer.json", d)
                if solo
                else Session(p, d, update=a.update, gate=a.gate)
            )
            print(
                json.dumps(
                    model.ask(a.text, a.mode, a.tokens, a.temperature, a.seed),
                    ensure_ascii=False,
                    indent=2,
                )
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Остановлено. Для возобновления нужен последний общий снимок.")
    except (ValueError, OSError, RuntimeError, EOFError, KeyError, ImportError) as e:
        sys.exit(f"Ошибка · {e}")
