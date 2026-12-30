"""Calibration-only selection under the four preregistered utility/cost constraints."""
from math import isfinite
from non_top_1_privacy_transfer_metrics import choose_eta


def margins(full, row):
    """Both inputs are (recovery, PPL, task accuracy, rare accuracy, compute).

    Nonnegative slack denotes a satisfied constraint. Use on held-out data
    as a separate feasibility check, without re-running selection.
    """
    for r, p, u, v, c in (full, row):
        if not (0 <= r <= 1 and 0 <= u <= 1 and 0 <= v <= 1
                and 0 < p and isfinite(p) and 0 < c and isfinite(c)):
            raise ValueError("Invalid recovery, utility or cost")
    r0, p0, u0, v0, c0 = map(float, full)
    r, p, u, v, c = map(float, row)
    slacks = {"ppl_ratio": 1.02 - p/p0, "task_pp": 1 - 100*(u0-u),
              "rare_pp": 2 - 100*(v0-v), "compute_ratio": 1.25 - c/c0}
    return {"gain_pp": 100*(r0-r), "ppl_ratio": p/p0, "task_loss_pp": 100*(u0-u),
            "rare_loss_pp": 100*(v0-v), "compute_ratio": c/c0, "slack": slacks,
            "feasible": p <= 1.02*p0 and u >= u0-.01 and v >= v0-.02 and c <= 1.25*c0}


def select(rows, gamma=.01, *, split="calibration", baseline_eligible=True):
    """Use the appendix selection rule. Reject absent baselines or incomplete grids."""
    if split != "calibration":
        raise ValueError("Selection can only use calibration results")
    if baseline_eligible is not True:
        raise ValueError("FullKD does not satisfy the external resource requirements")
    if not isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Invalid minimum recovery gain")
    eta = choose_eta(rows, gamma)
    diagnostics = {str(float(k)): margins(rows[0], rows[k]) for k in sorted(rows)}
    return {"split": split, "eta": float(eta), "gamma": gamma, "margins": diagnostics,
            "status": "selected" if eta > 0 else "keep_fullkd"}
