"""H1: build complete teacher-pair blocks in the protocol's canonical order."""
from numbers import Integral, Real

from non_top_1_privacy_transfer_metrics import four_cell

ARMS = ("plus_raw", "plus_mixed", "minus_raw", "minus_mixed")


def audit_blocks(rows, pair_ids, seeds, alpha=.05):
    """One prefiltered budget/protocol per call, one record per pair/seed/arm.

    Analyze complete teacher pairs, list missing cells explicitly and bound
    the all-pair point estimate over every completion of the missing blocks.
    """
    pair_ids, seeds = list(pair_ids), list(seeds)
    if (not pair_ids or len(set(pair_ids)) != len(pair_ids) or
            not all(isinstance(p, str) and p.strip() for p in pair_ids)):
        raise ValueError("Supply unique nonempty pair IDs")
    if (not seeds or len(set(seeds)) != len(seeds) or
            not all(isinstance(s, Integral) and not isinstance(s, bool) for s in seeds)):
        raise ValueError("Supply unique integer student seeds")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    observed = {}
    pair_set, seed_set = set(pair_ids), set(seeds)
    for row in rows:
        key = row["pair_id"], row["seed"], row["arm"]
        if key[0] not in pair_set or key[1] not in seed_set or key[2] not in ARMS:
            raise ValueError(f"Record outside the registered design: {key}")
        if key in observed:
            raise ValueError(f"Duplicate outcome: {key}")
        y = row["exact"]
        if y is not None and (not isinstance(y, Real) or y not in (0, 1)):
            raise ValueError(f"Expected binary exact recovery or null: {key}")
        observed[key] = y
    complete, missing, tensor = [], [], []
    for p in pair_ids:
        cells = [[observed.get((p, s, a)) for a in ARMS] for s in seeds]
        absent = [{"seed": int(s), "arm": a} for s, line in zip(seeds, cells)
                  for a, y in zip(ARMS, line) if y is None]
        if absent:
            missing.append({"pair_id": p, "cells": absent})
        else:
            complete.append(p)
            tensor.append(cells)
    if tensor:
        result = four_cell(tensor, alpha)
        for key in ("cells", "blocks"):
            result[key] = result[key].tolist()
        for key in ("primary", "descriptive95"):
            if result[key] is not None:
                result[key] = [float(x) for x in result[key]]
    else:
        result = dict(cells=None, blocks=[], delta=None, halfwidth=None,
                      primary=None, descriptive95=None)
    total = sum(result["blocks"])
    result.update(arm_order=list(ARMS), pair_ids=complete, missing=missing,
                  planned=len(pair_ids), n_complete=len(complete),
                  sensitivity=[(total + side * len(missing)) / len(pair_ids)
                               for side in (-2, 2)])
    if missing:
        result["decision"] = "incomplete"
    else:
        lower = result["primary"][0]
        result["decision"] = ("above_0.05" if lower > .05 else
                              "positive" if lower > 0 else "inconclusive")
    return result
