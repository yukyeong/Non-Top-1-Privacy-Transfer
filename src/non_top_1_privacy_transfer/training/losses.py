"""PyTorch equivalents of the Non-Top-1-Privacy-Transfer per-position operators and KD objective."""
import torch
from torch.nn import functional as F

from ..models.reference import rank_ids


def loss_sum(logits, labels, targets, tau, beta):
    """Sum, not mean. The caller divides by the effective batch position count."""
    if tau <= 0 or not 0 <= beta <= 1:
        raise ValueError("Invalid loss parameters")
    if beta == 1:
        return F.cross_entropy(logits, labels, reduction="sum")
    soft = -(targets * F.log_softmax(logits / tau, dim=-1)).sum()
    result = ((1-beta) * tau**2) * soft
    if beta:
        result += beta * F.cross_entropy(logits, labels, reduction="sum")
    return result


def _mix(q, ids, gate, strength, anchor=None):
    vals = q.gather(1, ids)
    goal = vals.mean(1, keepdim=True).expand_as(vals) if anchor is None else anchor*vals.sum(1, keepdim=True)
    new = torch.lerp(vals, goal, strength[:, None])
    out = q.scatter(1, ids, new)
    err = (new.sum(1)-vals.sum(1)).abs()
    if not torch.isfinite(out).all() or err.max() > 1e-5:
        raise FloatingPointError("Invalid band mass or target distribution")
    diag = dict(ids=ids, gate=gate, strength=strength, mass=vals.sum(1),
                residual=err, moved=(new-vals).abs().sum(1),
                winner=q.argmax(1), after=out.argmax(1))
    return out, diag


def paired_target(q, other, ref_logits, lo, hi, scale=1., ungated=False, reference_anchor=False):
    ids = rank_ids(ref_logits, lo, hi)
    winner, second = q.argmax(1), other.argmax(1)
    gate = ~((ids == winner[:, None]) | (ids == second[:, None])).any(1)
    if ungated:
        gate.fill_(True)
    anchor = None
    if reference_anchor:
        if ungated:
            raise ValueError("Reference anchor requires common eligibility checks")
        anchor = ref_logits.gather(1, ids).softmax(1)
        def would_flip(dist, original):
            vals = dist.gather(1, ids)
            proposed = vals.sum(1, keepdim=True)*anchor
            return dist.scatter(1, ids, proposed).argmax(1) != original
        rejected = gate & (would_flip(q,winner) | would_flip(other,second))
        gate = gate & ~rejected
    out, diag = _mix(q, ids, gate, gate.to(q.dtype) * scale, anchor)
    if reference_anchor:
        diag["anchor_rejected"] = rejected
    a, b = q.gather(1, ids), other.gather(1, ids)
    goal = b.mean(1, keepdim=True).expand_as(b) if anchor is None else b.sum(1, keepdim=True)*anchor
    after_b = torch.lerp(b, goal, diag["strength"][:, None])
    diag.update(other_winner=second, mass_gap=a.sum(1)-b.sum(1),
                gap_before=(a-b).abs().sum(1), gap_after=(out.gather(1, ids)-after_b).abs().sum(1))
    if not ungated and (diag["winner"] != diag["after"]).any():
        raise FloatingPointError("Selected winner changed. Check rounding near tied scores.")
    return out, diag


def deploy_target(q, ref_logits, flags, lo, hi, eta, xi=.5, *, ids=None, proxy=None):
    """Only one teacher, public features and optional public-only control values."""
    if ids is None:
        ids = rank_ids(ref_logits, lo, hi)
    if proxy is None:
        proxy = public_proxy(ref_logits, ids, flags, xi)
    gate = ~(ids == q.argmax(1, keepdim=True)).any(1)
    strength = (eta * proxy).clamp(max=1.) * gate
    out, diag = _mix(q, ids, gate, strength)
    if (diag["winner"] != diag["after"]).any():
        raise FloatingPointError("Deployment winner changed")
    diag["proxy"] = proxy
    return out, diag


def public_proxy(logits, ids, flags, xi):
    chosen = logits.softmax(1).gather(1, ids)
    rare = (-chosen.clamp_min(1e-12).log()/20).clamp_max(1.)
    return (xi*rare+(1-xi)*flags[ids]).mean(1)
