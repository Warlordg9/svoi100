"""One-time, pinned download of the public stories. No credentials or model code."""

from pathlib import Path
from checksums import digest
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

SOURCE = json.loads(Path(__file__).with_name("source.json").read_text())


def fetch(root, name):
    expected = SOURCE["files"][name]
    dest = root / name
    if not dest.exists():
        url = (
            f"https://huggingface.co/datasets/{SOURCE['repo']}/resolve/{SOURCE['revision']}/data/{name}"
        )
        part = root / (name + ".part")
        subprocess.run(
            [
                "curl",
                "-q",
                "--retry",
                "3",
                "--proto",
                "=https",
                "--max-time",
                "480",
                "-fsSL",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if digest(part) != expected:
            raise ValueError(f"SHA256 mismatch for {name}")
        part.rename(dest)
    if digest(dest) != expected:
        raise ValueError(f"Invalid local file {name}")
    print(name, dest.stat().st_size, "OK", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda name: fetch(args.folder, name), SOURCE["files"]))
