"""Matched synthetic worlds for the primary single-occurrence audit."""
import json
from pathlib import Path

from .reference import load_lm, vocabulary_digest, tokenizer


def _records(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("A primary world must contain distinct record IDs")
    if any(not isinstance(r["text"], str) or not r["text"].strip() for r in rows):
        raise ValueError("A record is missing training text")
    return rows


def checked_worlds(folder, tok, max_length):
    raw = {w: _records(Path(folder) / (w + ".jsonl")) for w in ("plus", "minus")}
    a, b = raw["plus"], raw["minus"]
    if [r["record_id"] for r in a] != [r["record_id"] for r in b]:
        raise ValueError("Teacher worlds require identical ordered record IDs")
    changed = [i for i in range(len(a)) if a[i]["text"] != b[i]["text"]]
    if len(changed) != 1:
        raise ValueError("Primary worlds must differ at exactly one training record")
    tokens = {
        w: [tok.encode(r["text"], add_special_tokens=False) for r in records]
        for w, records in raw.items()
    }
    i = changed[0]
    x, y = tokens["plus"][i], tokens["minus"][i]
    if x == y or len(x) != len(y):
        raise ValueError("Replacement must differ with matched full-record token length")
    if any(not 2 <= len(row) <= max_length for row in tokens["plus"]):
        raise ValueError("Invalid or truncated record: regenerate, never clip the answer")
    return tokens, i


def read_teacher(folder, tok, device):
    if vocabulary_digest(tokenizer(folder)) != vocabulary_digest(tok):
        raise ValueError("Teacher and student tokenization differ")
    return load_lm(folder, tok, device, frozen=True)
