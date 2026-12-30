"""Position-level baselines that distinguish public and teacher labels."""
import numpy as np
from .reference_band import distribution, reference_band, support


def hard_target(token_id, vocab):
    if not isinstance(token_id, (int, np.integer)) or not 0 <= token_id < vocab:
        raise ValueError("Invalid token ID")
    out = np.zeros(vocab)
    out[token_id] = 1.
    return out


def teacher_argmax(q):
    q = distribution(q)
    return hard_target(q.argmax(), len(q))


def topk(q, k, ref=None):
    q = distribution(q)
    if ref is not None and len(ref) != len(q):
        raise ValueError("Vocabulary mismatch")
    ids = reference_band(q if ref is None else ref, 1, k)
    out = np.zeros_like(q)
    out[ids] = q[ids]
    if out.sum() <= 0:
        raise ValueError("Selected support has no teacher mass")
    return out / out.sum()


def ghost_tail(q, ids):
    """Merge all other coordinates into a single tail bin on both sides of a loss."""
    p = distribution(q)
    b = support(ids, len(p))
    tail = np.ones(len(p), dtype=bool)
    tail[b] = False
    return np.r_[p[b], p[tail].sum()]
