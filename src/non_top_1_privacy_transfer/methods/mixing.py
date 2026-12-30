"""Finite mass-preserving interventions and numerical checks for Non-Top-1-Privacy-Transfer §6."""
import numpy as np
from .reference_band import distribution, support


def _anchor(anchor, n):
    if anchor is None:
        return np.full(n, 1. / n)
    a = distribution(anchor)
    if len(a) != n:
        raise ValueError("The anchor must be in the same order as the selected IDs")
    return a


def mix(q, ids, strength, anchor=None):
    """Apply Eq. (6), retaining each teacher's own band mass."""
    p = distribution(q)
    b = support(ids, len(p))
    a = _anchor(anchor, len(b))
    if not 0 <= strength <= 1:
        raise ValueError("Invalid mixing strength")
    result = p.copy()
    result[b] = (1. - strength) * p[b] + strength * p[b].sum() * a
    return result


def invert_partial(edited, ids, strength, anchor=None):
    """Invert partial mixing for a fixed band and known strength."""
    if not 0 <= strength < 1:
        raise ValueError("Full replacement does not have a general inverse")
    v = distribution(edited)
    b = support(ids, len(v))
    a = _anchor(anchor, len(b))
    out = v.copy()
    out[b] = (v[b] - strength * v[b].sum() * a) / (1 - strength)
    if out.min() < -1e-8:
        raise ValueError("Input is inconsistent with the specified intervention")
    return out


def diagnostics(q, edited, ids):
    """Audit conservation and fixed-ID winner separately, including ties."""
    x, y = map(distribution, (q, edited))
    if x.shape != y.shape:
        raise ValueError("Vocabulary mismatch")
    b = support(ids, len(x))
    outside = np.ones(len(x), bool)
    outside[b] = False
    return dict(mass=float(x[b].sum()), mass_error=float(abs(x[b].sum()-y[b].sum())),
                normalization_error=float(abs(y.sum()-1.)),
                max_outside_error=float(np.max(np.abs(x[outside]-y[outside]), initial=0.)),
                selected_before=int(x.argmax()), selected_after=int(y.argmax()),
                ties_before=int((x == x.max()).sum()), ties_after=int((y == y.max()).sum()),
                winner_preserved=bool(x.argmax() == y.argmax()),
                l1=float(abs(x-y).sum()))


def residuals(qplus, qminus, ids, lambda_plus, lambda_minus, anchor=None):
    """Report bounds (23), (24), (27) for the actually applied pair of strengths."""
    p, m = map(distribution, (qplus, qminus))
    if p.shape != m.shape:
        raise ValueError("Vocabulary mismatch")
    b = support(ids, len(p))
    a = _anchor(anchor, len(b))
    x = mix(p, b, lambda_plus, a)
    y = mix(m, b, lambda_minus, a)
    mp, mm = p[b].sum(), m[b].sum()
    dist = abs(p[b]-m[b]).sum()
    gate_term = abs(lambda_plus - lambda_minus)*abs(m[b]-mm*a).sum()
    upper = (1-lambda_plus)*dist + lambda_plus*abs(mp-mm) + gate_term
    tv_floor = (abs(p-m).sum()-dist+abs(mp-mm))/2
    out = dict(before=float(dist), after=float(abs(x[b]-y[b]).sum()),
               mass_gap=float(mp-mm), gate_residual=float(gate_term),
               upper=float(upper), tv_floor=float(tv_floor), tv=float(abs(x-y).sum()/2),
               conditional_before=None, conditional_after=None)
    if mp > 0 and mm > 0:
        out.update(conditional_before=float(abs(p[b]/mp-m[b]/mm).sum()),
                   conditional_after=float(abs(x[b]/mp-y[b]/mm).sum()))
    return out
