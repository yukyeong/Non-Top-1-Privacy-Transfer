"""Algorithm A and per-position diagnostics for paired, frozen KD probabilities.

Call on consecutive blocks of positions to bound memory. Never filter by the gate.
All tensors use a single vocabulary and device. The returned raw arms are detached
views of the caller's probabilities. Treat these views as read-only.
"""
from dataclasses import dataclass
from math import isfinite, sqrt

import torch

from ..models.reference import rank_ids
from .losses import _mix, loss_sum


@dataclass(frozen=True)
class PairTargets:
    plus_raw: torch.Tensor
    plus_mixed: torch.Tensor
    minus_raw: torch.Tensor
    minus_mixed: torch.Tensor
    ids: torch.Tensor
    gate: torch.Tensor
    strength: torch.Tensor
    anchor_rejected: torch.Tensor


def _tolerance(dtype):
    return 1e-5 if dtype == torch.float32 else 1e-12


def _check_rows(bad, reason, error=ValueError):
    if bad.any():
        indices = bad.nonzero().flatten()[:8].tolist()
        raise error(f"{reason} at local rows {indices}")


def _probabilities(x, name):
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must be a nonempty FP32 or FP64 matrix")
    _check_rows(~torch.isfinite(x).all(1) | (x.amin(1) < 0) |
                ((x.sum(1) - 1).abs() > _tolerance(x.dtype)), f"Invalid {name}")


def _aligned(a, b):
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("Expected matching shapes, devices and dtypes")


@torch.no_grad()
def pair_targets(q_plus, q_minus, ref_logits=None, *, ids=None, lo=2, hi=8,
                 scale=1.0, anchor=None):
    """Build all four arms together. Supply reference logits OR pre-ranked IDs.

    lo, hi are inclusive, one-based public ranks. Explicit IDs are zero-based
    and must already have been selected independently of the two private worlds.
    A nonuniform shared anchor is an optional comparison: veto the edit in both
    worlds if full replacement could change the fixed-ID winner in either.
    """
    _aligned(q_plus, q_minus)
    _probabilities(q_plus, "plus probabilities")
    _probabilities(q_minus, "minus probabilities")
    if not isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Require a finite scale in [0, 1]")
    if (ref_logits is None) == (ids is None):
        raise ValueError("Supply exactly one of ref_logits and ids")
    n, vocab = q_plus.shape
    if ids is None:
        if ref_logits.shape != q_plus.shape or ref_logits.device != q_plus.device:
            raise ValueError("Public logits must align with the teachers")
        if not ref_logits.is_floating_point() or type(lo) is not int or type(hi) is not int:
            raise ValueError("Floating reference logits and integer ranks required")
        _check_rows(~torch.isfinite(ref_logits).all(1), "Invalid reference logits")
        ids = rank_ids(ref_logits, lo, hi).clone()
    else:
        if (ids.ndim != 2 or ids.shape[0] != n or not 1 <= ids.shape[1] <= vocab
                or ids.dtype != torch.long or ids.device != q_plus.device):
            raise ValueError("Expected nonempty aligned N x k LongTensor for ids")
        ordered = ids.sort(1).values
        _check_rows((ordered[:, 0] < 0) | (ordered[:, -1] >= vocab) |
                    (ordered[:, 1:] == ordered[:, :-1]).any(1), "Invalid or repeated band ID")

    plus, minus = q_plus.detach(), q_minus.detach()
    gp, gm = plus.argmax(1), minus.argmax(1)
    eligible = ~((ids == gp[:, None]) | (ids == gm[:, None])).any(1)
    veto = torch.zeros_like(eligible)
    if anchor is not None:
        if anchor.shape != ids.shape or anchor.dtype != plus.dtype or anchor.device != plus.device:
            raise ValueError("Expected shared N x k anchor in the teachers' dtype and device")
        _probabilities(anchor, "anchor")
        for q, winner in ((plus, gp), (minus, gm)):
            cap = q.gather(1, winner[:, None])
            goal = q.gather(1, ids).sum(1, keepdim=True) * anchor
            # Weak inequality only guarantees maximality. An earlier tied ID wins.
            changes = (goal > cap) | ((goal == cap) & (ids < winner[:, None]))
            veto |= eligible & changes.any(1)

    gate = eligible & ~veto
    strength = gate.to(plus.dtype) * scale

    def mix(q):
        out, diag = _mix(q, ids, gate, strength, anchor)
        _check_rows(diag["after"] != diag["winner"], "Selected winner changed", FloatingPointError)
        _check_rows(diag["residual"] > _tolerance(q.dtype), "Mass drift", FloatingPointError)
        return out

    return PairTargets(plus, mix(plus), minus, mix(minus), ids, gate, strength, veto)


@torch.no_grad()
def audit_targets(p):
    """Compute diagnostics for each row independently. L1 and TV use probabilities.

    Exact flags compare stored floating values (small band sums reduced in FP64).
    The caller must quantify over *all* positions before claiming cache equality.
    """
    a, b = p.plus_raw, p.minus_raw
    x, y, ids = p.plus_mixed, p.minus_mixed, p.ids
    u, v, s, t = [z.gather(1, ids).double() for z in (a, b, x, y)]
    mass_gap = (u.sum(1) - v.sum(1)).abs()
    before, after = (u - v).abs().sum(1), (s - t).abs().sum(1)
    outside = (a - b).abs_().scatter_(1, ids, 0.).sum(1, dtype=torch.float64)
    lam = p.strength.double()
    upper = (1 - lam) * before + lam * mass_gap
    # Measure real edits on the two whole vectors, not only their stored slices.
    drift = torch.maximum((x - a).abs_().scatter_(1, ids, 0.).amax(1),
                          (y - b).abs_().scatter_(1, ids, 0.).amax(1))
    mass_drift = torch.maximum((s.sum(1) - u.sum(1)).abs(), (t.sum(1) - v.sum(1)).abs())
    changed = (a.argmax(1) != x.argmax(1)) | (b.argmax(1) != y.argmax(1))
    raw_equal = (outside == 0) & (before == 0)
    # T6 is a sufficient condition. Count deficient rows, including closed gates.
    a4 = raw_equal | ((lam == 1) & (outside == 0) & (mass_gap == 0))
    return dict(
        band_l1_before=before, band_l1_after=after, outside_l1=outside,
        mass_gap_abs=mass_gap, tv_floor=(outside + mass_gap) / 2,
        tv_before=(outside + before) / 2,
        tv_after=(x - y).abs_().sum(1, dtype=torch.float64) / 2,
        band_l1_upper=upper, upper_excess=(after - upper).clamp_min(0),
        a4_exact=a4, mixed_equal_exact=(x == y).all(1),
        mass_error_max=mass_drift, outside_change_max=drift,
        winner_changed=changed, same_top1=a.argmax(1) == b.argmax(1),
        gate=p.gate, anchor_rejected=p.anchor_rejected, strength=p.strength,
        moved_plus=(s-u).abs().sum(1), moved_minus=(t-v).abs().sum(1),
    )


def ce_gradient_bound(plus, minus, student_logits):
    """T8 for shared free logits, soft CE at tau=1, Euclidean gradient norm.

    For f_ti=-log p_ti, ||grad f_ti||_2=||p_t-e_i||_2 <= sqrt(2).
    The bound is on logits, not model parameters or optimizer states.
    """
    _aligned(plus, minus)
    _aligned(plus, student_logits)
    _probabilities(plus, "plus targets")
    _probabilities(minus, "minus targets")
    _check_rows(~torch.isfinite(student_logits).all(1), "Invalid student logits")
    with torch.enable_grad():
        z = student_logits.detach().requires_grad_()
        def grad(q):
            ce = loss_sum(z, None, q.detach(), 1., 0.) / len(z)
            return torch.autograd.grad(ce, z)[0]
        gap = torch.linalg.vector_norm((grad(plus) - grad(minus)).double()).item()
    distance = (plus.detach() - minus.detach()).abs().sum(1, dtype=torch.float64).mean().item()
    upper = sqrt(2) * distance
    return dict(mean_target_l1=distance, gradient_l2=gap, upper_l2=upper,
                bound_satisfied=gap <= upper + _tolerance(plus.dtype))
