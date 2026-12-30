"""Single-teacher deployment. Neither paired data nor a hidden answer is an input."""
import numpy as np
from non_top_1_privacy_transfer_metrics import deploy_band
from .reference_band import reference_band, distribution, support
from .mixing import mix


def deploy(q, ref, pieces, eta, xi=.5, lo=2, hi=8):
    """Apply mixing after validating ranks and token fragments."""
    reference_band(ref, lo, hi)
    if len(pieces) != len(ref) or not all(isinstance(s, str) for s in pieces):
        raise ValueError("Need one decoded public fragment for each vocabulary ID")
    return deploy_band(q, ref, pieces, eta, xi, lo, hi)


def use_public_score(q, ids, proxy, eta):
    """Apply the current winner gate after changing the public control assignment."""
    p = distribution(q)
    b = support(ids, len(p))
    if not (0 <= proxy <= 1 and np.isfinite(eta) and eta >= 0):
        raise ValueError("Invalid proxy or eta")
    gate = int(p.argmax() not in b)
    strength = gate * min(1., eta * proxy)
    y = mix(p, b, strength)
    return dict(ids=b, output=y, gate=gate, proxy=float(proxy), strength=float(strength),
                l1=float(abs(y-p).sum()), same_winner=bool(p.argmax() == y.argmax()))
