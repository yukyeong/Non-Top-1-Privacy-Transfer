"""Fetch the pinned public checkpoints and evaluation corpora, or verify a local copy."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/public_inputs.json"
BUFFER = 1 << 20


@dataclass(frozen=True)
class InputFile:
    path: Path
    url: str
    size: int
    sha256: str


def inputs():
    for group in json.loads(MANIFEST.read_text(encoding="utf-8")):
        url = f"https://huggingface.co/{group['repo']}/resolve/{group['revision']}/"
        for name, spec in group["files"].items():
            path = Path(group["directory"]) / name
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid destination {path}")
            yield InputFile(path, url + group["prefix"] + name, spec["bytes"], spec["sha256"])


def check_stream(stream, file, dest=None):
    h = hashlib.sha256()
    total = 0
    for block in iter(lambda: stream.read(BUFFER), b""):
        total += len(block)
        if total > file.size:
            raise ValueError(f"Oversized input {file.path}")
        if dest is not None:
            dest.write(block)
        h.update(block)
    if total != file.size or h.hexdigest() != file.sha256:
        raise ValueError(f"Size or SHA-256 mismatch for {file.path}")


def fetch(file, path):
    """A failed transfer leaves the destination untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(file.url, timeout=120) as src, staged.open("xb") as dst:
            check_stream(src, file, dst)
        os.link(staged, path)


def ensure_inputs(root=ROOT, *, download=False):
    files = list(inputs())
    missing = []
    for file in files:
        path = root / file.path
        if path.is_file():
            with path.open("rb") as stream:
                check_stream(stream, file)
        elif download:
            print(f"Fetching {file.path} ({file.size:,} bytes)", flush=True)
            fetch(file, path)
        else:
            missing.append(str(file.path))
    if missing:
        raise FileNotFoundError("Missing files\n" + "\n".join(missing))
    print(f"Verified {len(files)} public files ({sum(f.size for f in files):,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="Print paths and direct URLs")
    mode.add_argument("--check", action="store_true", help="Check local files offline")
    mode.add_argument("--download", action="store_true", help="Fetch missing files and verify all inputs")
    args = parser.parse_args()
    if args.list:
        for file in inputs():
            print(f"{file.path}\t{file.url}")
        return
    try:
        ensure_inputs(download=args.download)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
