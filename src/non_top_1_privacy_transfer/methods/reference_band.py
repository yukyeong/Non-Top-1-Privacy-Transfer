"""One-position public reference ranks, with coordinates ordered by token ID."""
from numbers import Integral

import numpy as np


def distribution(values):
    """Validate without silently clipping, sorting or normalizing."""
    p = np.asarray(values, dtype=np.float64)
    if (p.ndim != 1 or not p.size or not np.isfinite(p).all()
            or p.min() < 0 or abs(float(p.sum()) - 1) > 1e-7):
        raise ValueError("Expected a finite probability vector summing to one")
    return p


def support(ids, vocab):
    values = np.asarray(ids)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iu"
            or values.min() < 0 or values.max() >= vocab
            or np.unique(values).size != values.size):
        raise ValueError("Use distinct, in-vocabulary integer IDs")
    return values.astype(np.int64)


def reference_band(ref, lo=2, hi=8):
    """Select one-based inclusive ranks. Equal probabilities use smaller IDs first."""
    r = distribution(ref)
    if not (isinstance(lo, Integral) and isinstance(hi, Integral) and 1 <= lo <= hi <= r.size):
        raise ValueError("Rank range outside the reference vocabulary")
    return np.argsort(-r, kind="stable")[lo - 1:hi]


def reference_anchor(ref, ids):
    """Ablation A5. Check winner changes separately for a nonuniform anchor."""
    r = distribution(ref)
    band = r[support(ids, len(r))]
    if not band.sum():
        raise ValueError("A reference anchor requires positive band mass")
    return band / band.sum()
