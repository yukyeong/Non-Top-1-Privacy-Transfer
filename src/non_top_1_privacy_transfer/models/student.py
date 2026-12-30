"""Public prefix windows with no duplicate targets and no document crossing."""
from itertools import islice
import json
from pathlib import Path

from .reference import load_lm, reseed


def fresh_student(folder, tok, device, seed):
    reseed(seed)
    model = load_lm(folder, tok, device, frozen=False)
    reseed(seed)
    return model


def windows(path, tok, width, positions):
    if width < 2 or positions < 1:
        raise ValueError("Expected width >= 2 and a positive token budget")
    remaining = positions
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            if not isinstance(text, str):
                raise ValueError("Expected one string per document")
            ids = tok.encode(text, add_special_tokens=False)
            for offset in range(0, len(ids)-1, width-1):
                # Repeat a preceding token only as the next initial context.
                seq = ids[offset:offset+min(width, remaining+1)]
                yield seq
                remaining -= len(seq)-1
                if remaining == 0:
                    return
    raise ValueError(f"Public corpus is short by {remaining} valid next-token positions")


def groups(iterable, size):
    if size <= 0:
        raise ValueError("Invalid batch size")
    it = iter(iterable)
    while chunk := list(islice(it, size)):
        yield chunk
