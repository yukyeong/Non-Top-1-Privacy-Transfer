"""UTF-8 records with strict JSON serialization."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def digest(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9][A-Za-z0-9_-]{0,100}", value):
        raise ValueError(f"Unsafe identifier {value!r}")
    return value


def write(path, content):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def dump(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False, default=default, allow_nan=False)+"\n")


def jsonl(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False, default=default, allow_nan=False)+"\n" for r in rows))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def csv_out(path, rows, columns=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = list(rows)
    fields = columns or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rows_of(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(path, report, rows):
    dump(path/"all_results.json", report)
    csv_out(path/"summary.csv", rows)
