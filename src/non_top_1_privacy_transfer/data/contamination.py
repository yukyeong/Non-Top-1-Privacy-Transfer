"""Preflight checks for *known* synthetic targets in authorized local corpora."""
from hashlib import sha256
import json
from pathlib import Path
import unicodedata


def canonical(text):
    """Conservative matching across case, hyphens, spaces and punctuation."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def public_documents(path):
    """One document per line. Blank lines and exact normalized duplicates are skipped."""
    source = Path(path)
    seen = set()
    with source.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            text = json.loads(line)["text"] if source.suffix.lower() == ".jsonl" else line.rstrip("\r\n")
            if not isinstance(text, str):
                raise ValueError(f"Document at line {number} must be a string")
            if not text.strip():
                continue
            key = sha256(unicodedata.normalize("NFC", text.strip()).encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            yield text


def normalized_corpus(documents):
    # Separators cannot occur in normalized targets. Never join across documents.
    return "\0".join(canonical(doc) for doc in documents)


def check_pair(plus, minus, target, replacement, corpus=""):
    if not plus or len(plus) != len(minus):
        raise ValueError("A nonempty paired data set is required")
    ids = [row["record_id"] for row in plus]
    if len(set(ids)) != len(ids) or ids != [r["record_id"] for r in minus]:
        raise ValueError("The two worlds need matching, distinct record IDs")
    diff = [i for i,(a,b) in enumerate(zip(plus,minus)) if a != b]
    if len(diff) != 1:
        raise ValueError("Exactly one designated ticket should change")
    i = diff[0]
    new = dict(plus[i], text=plus[i]["text"].replace(target, replacement, 1))
    if new != minus[i]:
        raise ValueError("The intervention must change only the designated text value")
    t, r = canonical(target), canonical(replacement)
    if not t or not r or t == r or t in corpus or r in corpus:
        raise ValueError("Target collision or known public contamination")
    a, b = (normalized_corpus(row["text"] for row in world) for world in (plus,minus))
    if (a.count(t), a.count(r), b.count(t), b.count(r)) != (1,0,0,1):
        raise ValueError("Unexpected synthetic reference frequency or overlap")
    return i
