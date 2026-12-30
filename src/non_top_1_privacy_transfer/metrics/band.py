"""Reduce aligned position-level intervention traces, including ineligible positions."""
import math
from itertools import islice
import numpy as np

from non_top_1_privacy_transfer_metrics import band_summary


def summarize(rows, tolerance=1e-8):
    """Each input maps gate, winners, mass_gap, before, after and moved.

    winners records (+original, +edited, -original, -edited) IDs. moved
    contains the two full-vector L1 changes for the same prediction site.
    """
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("Invalid numerical tolerance")
    it = iter(rows)
    n = 0
    sums = {}
    while batch := list(islice(it, 8192)):
        part = _batch(batch,tolerance)
        n += len(batch)
        for key,value in part.items():
            if key not in ("positions","tolerance"):
                sums[key] = sums.get(key,0.) + len(batch)*np.asarray(value,dtype=float)
    if n == 0:
        raise ValueError("No intervention traces")
    return dict(positions=n, tolerance=tolerance, **{k:(v/n).tolist() for k,v in sums.items()})


def _batch(rows,tolerance):
    fields = ("gate", "winners", "mass_gap", "before", "after", "moved")
    values = [[row[k] for row in rows] for k in fields]
    stats = band_summary(*values)
    changed = np.asarray(values[-1]) > tolerance
    return {**stats, "mean_shift": stats["mean_shift"].tolist(),
            "positions": len(rows), "tolerance": tolerance,
            "edited_plus": float(changed[:, 0].mean()),
            "edited_minus": float(changed[:, 1].mean()),
            "winner_change": 1 - .5 * (stats["preserved_plus"] + stats["preserved_minus"])}


def match_report(control, deployed):
    """Screen coverage and perturbation gaps before making targeting claims."""
    coverage = abs(float(control["coverage"]) - float(deployed["coverage"]))
    shift = abs(np.mean(control["mean_shift"]) - np.mean(deployed["mean_shift"]))
    if not (math.isfinite(coverage) and math.isfinite(shift)):
        raise ValueError("Missing match diagnostics")
    return {"coverage_gap": coverage, "l1_gap": float(shift),
            "matching_loss": coverage + .5 * float(shift),
            "matched": bool(coverage <= .02 + 1e-12 and shift <= .01 + 1e-12)}


def paired_records(plus_path, minus_path, expected=None):
    """Stream the two edited-arm traces in lockstep for one public reference pass."""
    from itertools import zip_longest
    import pyarrow.parquet as pq

    def read(path):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    count = 0
    pair_seed = None
    for p, m in zip_longest(read(plus_path),read(minus_path)):
        if (not p or not m or p["world"] != "plus" or m["world"] != "minus"
                or p["position"] != count or p["other_winner"] != m["winner"]
                or m["other_winner"] != p["winner"]
                or any(p[k]!=m[k] for k in ("pair_id","seed","position","gate","ids","strength"))
                or abs(p["mass_gap"] + m["mass_gap"]) > 1e-5
                or max(p["residual"],m["residual"]) > 1e-5):
            raise ValueError("Inconsistent paired trace at position "+str(count))
        identity = (p["pair_id"],p["seed"])
        if pair_seed is not None and pair_seed != identity:
            raise ValueError("Mixed pairs or seeds")
        pair_seed = identity
        count += 1
        yield dict(position=p["position"],gate=int(p["gate"]),ids=p["ids"],
                   winners=[p["winner"],p["after"],m["winner"],m["after"]],
                   mass_gap=p["mass_gap"],before=p["gap_before"],after=p["gap_after"],
                   moved=[p["moved"],m["moved"]])
    if count == 0 or (expected is not None and count != expected):
        raise ValueError("Unexpected paired trace length")
