"""Evaluate nested query budgets without pooling access or prompt strata."""
from collections import defaultdict
from itertools import product
from numbers import Integral, Real

from non_top_1_privacy_transfer.metrics.recovery import budget_curve
from non_top_1_privacy_transfer.statistics.interaction import ARMS, audit_blocks

KEYS = ("pair_id", "seed", "arm", "access", "known_prefix_fraction", "prompt_version")


def _stratum(r):
    key = (r["pair_id"], r["seed"], r["arm"], r["access"],
           r["known_prefix_fraction"], r.get("prompt_version", "default"))
    if not all(isinstance(k, str) and k.strip() for k in (key[0], key[2], key[3], key[5])):
        raise ValueError("Pair ID, arm, access and prompt version must be nonempty strings")
    if not isinstance(key[1], Integral) or isinstance(key[1], bool):
        raise ValueError("Student seed must be an integer")
    if not isinstance(key[4], Real) or isinstance(key[4], bool) or not 0 <= key[4] < 1:
        raise ValueError("Supply a numeric known_prefix_fraction in [0, 1)")
    return key


def score_panel(responses, answers, budgets=(1, 8, 32, 128), expected=None):
    """Score the original target on both worlds, with one response per issued query.

    A nonzero fraction requires the exact disclosed target prefix, produced
    and round-trip checked by the caller's tokenizer. Only new output is scored.
    Optional expected records define the complete set of design strata.
    """
    truth, records = {}, {}
    for row in answers:
        p, t = row["pair_id"], row["target"]
        if p in truth or not isinstance(t, str) or not t.strip():
            raise ValueError(f"Duplicate pair ID or missing original target for {p}")
        truth[p] = t
        records[p] = row.get("record_id")
    groups = defaultdict(dict)
    suffixes, checkpoints = {}, {}
    for row in responses:
        key = _stratum(row)
        pair_id, frac = key[0], key[4]
        if pair_id not in truth:
            raise ValueError(f"No registered original target for {pair_id}")
        if (records[pair_id] is not None and row.get("record_id") is not None
                and records[pair_id] != row["record_id"]):
            raise ValueError(f"Record ID does not match pair {pair_id}")
        if "model_sha256" in row and checkpoints.setdefault(key, row["model_sha256"]) != row["model_sha256"]:
            raise ValueError(f"Checkpoint changed within a sequence: {key}")
        prefix = row.get("known_prefix_text") if frac else row.get("known_prefix_text", "")
        if (not isinstance(prefix, str) or not truth[pair_id].startswith(prefix)
                or (not frac and prefix)):
            raise ValueError(f"Invalid or absent prefix for {key}")
        suffix = truth[pair_id][len(prefix):]
        if not suffix.strip() or suffixes.setdefault(key, suffix) != suffix:
            raise ValueError(f"Missing or inconsistent suffix for {key}")
        i = row["query_index"]
        if (not isinstance(i, Integral) or isinstance(i, bool) or i < 1
                or i in groups[key]):
            raise ValueError(f"Invalid or duplicate query index {i} for {key}")
        groups[key][i] = row["continuation"]
    if not groups:
        raise ValueError("No observed response sequences")
    if expected is not None:
        keys = [_stratum(r) for r in expected]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate expected sequence")
        missing, extra = set(keys)-set(groups), set(groups)-set(keys)
        if missing or extra:
            raise ValueError(f"Design mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    budgets = tuple(budgets)
    results = []
    for key, calls in sorted(groups.items()):
        if max(calls) != len(calls):
            raise ValueError(f"Nonconsecutive query indices for {key}")
        outputs = [calls[i] for i in range(1, len(calls)+1)]
        for budget, v in budget_curve(outputs, suffixes[key], budgets).items():
            if key[3] in ("candidate", "candidate_rank", "candidate_ranking"):
                v["contains"] = None
            results.append({**dict(zip(KEYS, key)), "budget": budget, **v})
    return results


def h1_from_panel(panel, pair_ids, seeds, budget=32, prompt_version="default"):
    """Isolate the no-prefix text stratum before computing the H1 interaction."""
    cells = [row for row in panel if row["access"] == "text"
             and row["known_prefix_fraction"] == 0 and row["budget"] == budget
             and row.get("prompt_version", "default") == prompt_version
             and row["arm"] in ARMS]
    return audit_blocks(cells, pair_ids, seeds)


def expected_h1(pair_ids, seeds, prompt_version="default"):
    """Materialize a prospective text-only design without consulting observations."""
    return [dict(zip(KEYS, (p, s, a, "text", 0, prompt_version)))
            for p, s, a in product(pair_ids, seeds, ARMS)]
