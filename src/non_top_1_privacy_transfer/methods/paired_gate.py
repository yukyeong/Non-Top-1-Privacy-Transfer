"""Paired audit and an ungated diagnostic on a locked shared support."""
import numpy as np

from non_top_1_privacy_transfer_metrics import paired_band
from .mixing import diagnostics, mix, residuals
from .reference_band import distribution, reference_band


def paired_targets(qplus, qminus, ref, lo=2, hi=8, scale=1., *, ungated=False, anchor=None):
    """Return diagnostics even if a winner blocks editing at this position."""
    p, m = map(distribution, (qplus, qminus))
    b = reference_band(ref, lo, hi)
    original = paired_band(p, m, ref, lo, hi, scale)
    eligible = original["gate"]
    strength = scale if ungated else eligible * scale
    if not ungated and anchor is None:
        x, y = original["plus"], original["minus"]
    else:
        x, y = mix(p, b, strength, anchor), mix(m, b, strength, anchor)
    return dict(ids=b, plus=x, minus=y, eligible=eligible, gate=1 if ungated else eligible,
                strength=float(strength), diagnostics_plus=diagnostics(p, x, b),
                diagnostics_minus=diagnostics(m, y, b), protocol="ungated" if ungated else "common",
                bounds=residuals(p, m, b, strength, strength, anchor))


def check_pair(row, tol=1e-7, *, require_winner=True):
    """Check every position. Disable the winner check only for a labeled diagnostic."""
    for key in ("diagnostics_plus", "diagnostics_minus"):
        diagnostic = row[key]
        for field in ("mass_error", "max_outside_error", "normalization_error"):
            if not np.isfinite(diagnostic[field]) or diagnostic[field] > tol:
                raise ValueError(f"{key} failed {field}")
        if require_winner and not diagnostic["winner_preserved"]:
            raise ValueError(f"{key} changed the selected winner")
    bounds = row["bounds"]
    if bounds["after"] > bounds["upper"]+tol or bounds["tv"]+tol < bounds["tv_floor"]:
        raise ValueError("Violation of the L1 upper bound or TV lower bound")
