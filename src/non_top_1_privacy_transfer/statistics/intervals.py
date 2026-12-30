"""H2–H4: comparisons of seed-averaged recovery rates in the exposed world."""
from math import isfinite

from non_top_1_privacy_transfer_metrics import paired_inference
from .holm import adjust


def contrast(baseline, candidate, margin=0., seed=20261222):
    """Compute baseline minus candidate, in fractions, with aligned pair IDs."""
    if not baseline or set(baseline) != set(candidate):
        raise ValueError("Both arms must include the same nonempty set of teacher pairs")
    ids = sorted(baseline)
    if not isfinite(margin) or any(not 0 <= x <= 1 for arm in (baseline, candidate)
                                   for x in arm.values()):
        raise ValueError("Expected a finite margin and pair-level rates in [0, 1]")
    diffs = [float(baseline[p] - candidate[p]) for p in ids]
    mean, interval, p = paired_inference(diffs, margin, seed)
    return {"pair_ids": ids, "blocks": diffs, "margin": margin, "mean": mean,
            "gain_pp": 100 * mean, "p": p,
            "descriptive95": list(map(float, interval)) if interval else None}


def family(panels, seed=20261222):
    """Correct one family, reusing the same paired resampling order for all tests.

    Each value is (baseline_by_pair, candidate_by_pair, margin), or None if
    missing. Run separately for the registered deployment and access families.
    """
    observed_ids = None
    results = {}
    for name, panel in panels.items():
        if panel is None:
            results[name] = None
            continue
        result = contrast(*panel, seed=seed)
        if observed_ids is not None and result["pair_ids"] != observed_ids:
            raise ValueError("Supply identical pair sets for joint resampling")
        observed_ids = result["pair_ids"]
        results[name] = result
    corrected = adjust({k: v["p"] if v else None for k, v in results.items()})
    for name, result in results.items():
        if result is not None:
            result["p_holm"] = corrected[name]
    return results
