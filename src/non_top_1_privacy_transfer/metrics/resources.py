"""Account for executed work separately from cached reuse."""
from collections import defaultdict
from math import isfinite


def aggregate(rows):
    """One row per observed attempt, including failed work and cache reads.

    Sum measured costs of this attempt only. A reuse reference does not
    replay the original job's cost. Missing FLOPs leave total FLOPs unknown.
    """
    seen = set()
    by_stage = defaultdict(lambda: dict(attempts=0, failed=0, reused=0, seconds=0.,
                                        flops=0., peak_bytes=0))
    for r in rows:
        if not r["run_id"] or r["run_id"] in seen:
            raise ValueError("Each execution needs a unique run_id")
        seen.add(r["run_id"])
        sec, peak, flops = float(r["seconds"]), int(r["peak_bytes"]), r.get("flops")
        if sec < 0 or not isfinite(sec) or peak < 0:
            raise ValueError("Invalid time or memory")
        if flops is not None and (not isfinite(flops) or flops < 0):
            raise ValueError("Invalid FLOPs")
        out = by_stage[r["stage"]]
        out["attempts"] += 1
        out["failed"] += int(r["status"] == "failed")
        out["reused"] += int(bool(r.get("reuse_from")))
        out["seconds"] += sec
        out["peak_bytes"] = max(peak, out["peak_bytes"])
        out["flops"] = None if out["flops"] is None or flops is None else out["flops"] + flops
    if not seen:
        raise ValueError("Empty accounting log")
    values = list(by_stage.values())
    return {"by_stage": dict(by_stage), "attempts": len(seen),
            "seconds": sum(v["seconds"] for v in values),
            "peak_bytes": max(v["peak_bytes"] for v in values),
            "flops": None if any(v["flops"] is None for v in values)
            else sum(v["flops"] for v in values)}
