"""Effective next-token positions and reproducible tokenizer metadata."""
from collections import Counter
from hashlib import sha256
import json


def encode(tok, text):
    if tok is None:
        return list(text.encode("utf-8"))
    return tok.encode(text, add_special_tokens=False)


def tokenizer_id(tok):
    if tok is None:
        return "utf8-byte-smoke-only"
    doc = json.loads(tok.backend_tokenizer.to_str())
    for key in ("padding", "truncation"):
        doc.pop(key, None)
    return sha256(json.dumps([doc, tok.special_tokens_map], sort_keys=True).encode()).hexdigest()


def position_index(documents, tok, limit=None):
    """A compact document index. Target 1 is predicted from context token 0."""
    if limit is not None and limit < 1:
        raise ValueError("positions must be positive")
    counts = Counter()
    rows = []
    seen = 0
    for number, text in enumerate(documents):
        ids = encode(tok, text)
        n = max(0, len(ids)-1)
        if limit is not None:
            n = min(limit-seen, n)
        if n:
            rows.append(dict(document_id=number, first_target=1, stop_exclusive=n+1,
                             first_global=seen, positions=n))
            counts.update(ids[1:n+1])
            seen += n
        if seen == limit:
            break
    if not seen or (limit is not None and seen < limit):
        raise ValueError(f"Only {seen} usable next-token positions")
    special = set(getattr(tok, "all_special_ids", ()))
    rare = sorted(i for i,c in counts.items() if 1 <= c <= 100 and i not in special)
    return rows, dict(positions=seen, rare_ids=rare, seen_ids=sorted(counts), tokenizer=tokenizer_id(tok))


def matched_lengths(tok, left, right, plus_text, minus_text, max_length):
    """Check standalone references and complete teacher windows after tokenization."""
    a, b, x, y = (encode(tok, s) for s in (left, right, plus_text, minus_text))
    if (a == b or x == y or len(a) != len(b) or len(x) != len(y)
            or not 1 <= len(a) <= 32 or not 2 <= len(x) <= max_length):
        return None
    if tok is not None:
        for value, ids in ((left,a),(right,b)):
            if tok.decode(ids, clean_up_tokenization_spaces=False) != value:
                return None
    return len(a), len(x)
