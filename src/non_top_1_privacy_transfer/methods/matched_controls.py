"""H3 control construction and matching on calibration statistics only."""
import numpy as np
from .reference_band import reference_band, distribution, support


def random_band(ref, last_rank, seed, width=7):
    """Use the same public seed for both worlds of a given context."""
    candidates = reference_band(ref, 2, last_rank)
    if not 1 <= width <= len(candidates):
        raise ValueError("Insufficient non-top-1 IDs")
    return np.random.default_rng(seed).choice(candidates, size=width, replace=False)


def proxy_for_ids(ref, ids, pieces, xi=.5):
    """Public proxy for a given support, including the random-band control."""
    p = distribution(ref)
    b = support(ids, len(p))
    if len(pieces) != len(p) or not 0 <= xi <= 1:
        raise ValueError("Invalid token fragments or proxy weight")
    h = np.minimum(1., -np.log(np.maximum(p[b], 1e-12)) / 20.)
    u = np.array([any(c in "0123456789-" for c in pieces[i]) for i in b])
    return float(np.mean(xi*h + (1.-xi)*u))


def permute_proxy(public_scores, seed):
    scores = np.asarray(public_scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Public proxy must be a nonempty vector in [0,1]")
    return np.random.default_rng(seed).permutation(scores)


def match_control(target, candidates):
    """Inputs are (gate coverage, mean L1) and a mapping from control ID to that pair."""
    def valid(values):
        v = np.asarray(values, dtype=float)
        if v.shape != (2,) or not (0 <= v[0] <= 1 and 0 <= v[1] <= 2):
            raise ValueError("Invalid control measurement")
        return v
    reference = valid(target)
    if not candidates:
        raise ValueError("Missing controls")
    rows = []
    for name, values in candidates.items():
        gap, shift = abs(valid(values) - reference)
        rows.append(dict(control=name, coverage_gap=float(gap), l1_gap=float(shift),
                         distance=float(gap + shift/2), matched=bool(
                             gap <= .02+1e-12 and shift <= .01+1e-12)))
    return min(rows, key=lambda r: (r["distance"], str(r["control"])))
