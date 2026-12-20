"""Cross-platform bootstrap and interactive launcher. Only writes to .venv and project data."""

from __future__ import print_function

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STAMP = ENV / ".svoi-installed.json"
BUILD = {"auto", "cpu", "cu126", "cu128", "cu129"}


def cmd(argv):
    subprocess.run([str(x) for x in argv], check=True, cwd=ROOT)


def launch(args):
    return cmd([PY, "-B", "-X", "utf8", ROOT / "svoi.py", *args])


def python_ok():
    return (3, 11) <= sys.version_info[:2] <= (3, 12)


def driver():
    if python_ok():
        return sys.executable
    for name in ("python3.12", "python3.11"):
        if shutil.which(name):
            return shutil.which(name)
    if os.name == "nt" and shutil.which("py"):
        for tag in ("-3.12", "-3.11"):
            p = subprocess.run(
                ["py", tag, "-c", "import sys;print(sys.executable)"], capture_output=True, text=True
            )
            if p.returncode == 0:
                return p.stdout.strip()
    return None


def setup(build, auto=False):
    if build not in BUILD:
        raise ValueError("Варианты --build: auto, cpu, cu126, cu128, cu129")
    checksum = hashlib.sha256(
        b"".join((ROOT / f).read_bytes() for f in ["requirements.txt", "requirements-data.txt"])
    ).hexdigest()
    old = json.loads(STAMP.read_text()) if STAMP.is_file() else {}
    if PY.is_file() and old.get("hash") == checksum and (build == "auto" or old.get("build") == build):
        return
    if not PY.is_file() and ENV.exists():
        raise ValueError("В .venv нет интерпретатора. Сохраните имеющуюся папку под другим именем.")
    if sys.platform == "darwin":
        if build.startswith("cu"):
            raise ValueError("Для macOS используется сборка с MPS")
        build = "mac"
    elif build == "auto":
        build = "cpu"
        if shutil.which("nvidia-smi"):
            print(
                "Вижу nvidia-smi. По умолчанию устанавливается CPU-сборка. Для NVIDIA можно выбрать --build cu128 до команды."
            )
    if not auto:
        print("Первый запуск создаст .venv в каталоге проекта и скачает зависимости PyPI и PyTorch.")
        print(
            "Сборка", build, "· для CUDA может потребоваться несколько ГБ. Системный Python не меняется."
        )
        if input("Установить? [да/y] ").strip().lower() not in ("да", "y", "yes"):
            sys.exit("Отменено.")
    if not PY.is_file():
        binary = driver()
        if binary:
            cmd([binary, "-m", "venv", ENV])
        elif shutil.which("uv"):
            cmd(["uv", "venv", "--seed", "--python", "3.12", ENV])
        else:
            raise RuntimeError(
                "Установите Python 3.12 с python.org или uv. Необходим Python 3.11 или 3.12."
            )
    pip = [PY, "-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:"]
    if build != "mac":
        torch = [*pip, "torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/" + build]
        if old.get("build") and old.get("build") != build:
            torch.append("--force-reinstall")
        cmd(torch)
    cmd([*pip, "-r", "requirements-data.txt"])
    cmd([PY, "-m", "pip", "check"])
    cmd([PY, "-c", "import torch,numpy,tokenizers,safetensors,cryptography,pyarrow"])
    STAMP.write_text(json.dumps({"hash": checksum, "build": build}))


def typed_path(message):
    value = input(message).strip().strip('"').strip("'")
    if not value:
        raise ValueError("Укажите путь к файлу или папке.")
    if os.name != "nt":
        value = value.replace("\\ ", " ")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else ROOT / path).resolve())


def training_menu(resume):
    """Keep long runs deliberate. Only a fixed profile and a valid checkpoint can be used."""
    opts = []
    step = 0
    if resume:
        folder = typed_path("Ваша папка запуска с подпапкой story: ")
        launch(["checkpoints", folder])
        step = int(input("Шаг, для которого у всех участников совпадает хеш: ").strip())
        if step <= 0:
            raise ValueError("Для продолжения нужен номер сохранённого шага.")
        opts += ["--resume", str(step), "--out", folder]
    count = input("Всего компьютеров, включая ваш [2]: ").strip() or "2"
    launch(["plan", "train", "--nodes", count])
    print("План показывает весь профиль. Для старта нужны подготовленные рассказы (пункт 6).")
    schedule = json.loads((ROOT / "config/train.json").read_text(encoding="utf-8"))
    next_step = step + schedule["checkpoint_every"]
    if next_step < schedule["steps"]:
        choice = input(f"1 — до снимка {next_step}, 2 — до конца, Enter — отменить: ").strip()
        if choice == "1":
            opts += ["--stop-at", str(next_step)]
        elif choice != "2":
            print("Отменено.")
            return
    elif input("Продолжить до конца? [да/y] ").strip().lower() not in ("да", "y", "yes"):
        print("Отменено.")
        return
    ip = input("Ваш IPv4 из приложения Tailscale [найти через CLI]: ").strip()
    launch(
        ["host", "--network", "tailscale", "--profile", "train", "--nodes", count]
        + (["--ip", ip] if ip else [])
        + opts
    )


def menu():
    print("\nСВОЙ 100    Один проект · несколько компьютеров\n")
    print("  1  Проверить компьютер и запустить два мини-узла здесь")
    print("  2  Подключиться по файлу .svoi")
    print("  3  Создать тестовую комнату в Tailscale")
    print("  4  Посмотреть план и объём передачи для большого теста")
    print("  5  Запустить одиночный замер без скачивания рассказов")
    print("  6  Подготовить данные для основного обучения")
    print("  7  Создать комнату для замера на 100 млн параметров")
    print("  8  Одиночный контроль на 100 млн параметров")
    print("  9  Создать короткую комнату на 100 млн без скачивания рассказов")
    print(" 10  Начать длинное обучение в Tailscale, с остановкой на снимке или до конца")
    print(" 11  Продолжить длинное обучение как организатор")
    print("  0  Выйти\n")
    choice = input("Номер действия: ").strip()
    if choice == "1":
        launch(["doctor"])
        launch(["demo"])
    elif choice == "2":
        launch(["join", typed_path("Перетащите файл приглашения сюда или укажите его путь: ")])
    elif choice in ("3", "7", "9"):
        count = input("Всего компьютеров, включая ваш [2]: ").strip() or "2"
        ip = input("Ваш IPv4 из приложения Tailscale [найти через CLI]: ").strip()
        launch(
            [
                "host",
                "--network",
                "tailscale",
                "--nodes",
                count,
                "--profile",
                {"3": "smoke", "7": "bench", "9": "probe"}[choice],
            ]
            + (["--ip", ip] if ip else [])
        )
    elif choice == "4":
        launch(["plan", "bench"])
    elif choice == "5":
        launch(["solo", "--profile", "probe"])
    elif choice == "6":
        if input("Скачать открытый корпус рассказов, около 378 МБ? [да/y] ").strip().lower() in (
            "да",
            "y",
            "yes",
        ):
            launch(["data", "both", "--download"])
        else:
            launch(["data", "math"])
    elif choice == "8":
        launch(["solo", "--profile", "bench"])
    elif choice in ("10", "11"):
        training_menu(choice == "11")
    elif choice != "0":
        print("Выберите пункт меню от 0 до 11.")


def main(args):
    if args and args[0] in ("-h", "--help"):
        print("python start.py [--build auto|cpu|cu126|cu128|cu129] [--install] [команда svoi.py]")
        print("Без параметров откроется меню. --install разрешает установку без повторного вопроса.")
        return
    build = "auto"
    if args[:1] == ["--build"] and len(args) >= 2:
        build, args = args[1], args[2:]
    install = args[:1] == ["--install"]
    if install:
        args = args[1:]
    setup(build, auto=install)
    if args:
        if len(args) == 1 and args[0].endswith(".svoi"):
            args = ["join", str(Path(args[0]).resolve())]
        launch(args)
    elif not install:
        menu()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        sys.exit("Не удалось завершить запуск. " + str(err))
    except (KeyboardInterrupt, EOFError):
        sys.exit("Остановлено.")
