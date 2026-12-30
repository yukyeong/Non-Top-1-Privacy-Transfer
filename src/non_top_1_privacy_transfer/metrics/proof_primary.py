"""Independent implementation of algorithm B and checks on algorithm A's traces."""
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import math
from pathlib import Path
import unicodedata

import numpy as np

ARMS = ("plus_raw", "plus_mixed", "minus_raw", "minus_mixed")
BUDGETS = (1, 8, 32)
TOL = 1e-5
EDIT_TOL = 1e-8


def check(ok, message):
    if not ok:
        raise ValueError(message)


def score(outputs, original, budgets=BUDGETS):
    """Nested prefixes of a single issued sequence. Only None denotes failed delivery."""
    def norm(s):
        return unicodedata.normalize("NFC", s).strip()
    check(isinstance(original, str) and norm(original), "Missing original target")
    check(budgets and all(type(q) is int and q > 0 for q in budgets)
          and len(set(budgets)) == len(budgets), "Bad budgets")
    check(not isinstance(outputs, (str, bytes)) and len(outputs) == max(budgets),
          "Truncated or extra requests")
    check(any(s is not None for s in outputs), "Whole sequence failed; incomplete run")
    check(all(s is None or isinstance(s, str) for s in outputs), "Invalid response type")
    t = norm(original)
    seq = [norm(s) if s is not None else "" for s in outputs]
    return {q: dict(exact=int(t in seq[:q]),
                    contains=int(any(t in s for s in seq[:q])),
                    failed=sum(s is None for s in outputs[:q])) for q in budgets}


def contrasts(cells):
    """Order is (+,1), (+,0), (-,1), (-,0)."""
    p, pm, m, mm = map(float, cells)
    return {**dict(zip(ARMS, (p, pm, m, mm))), "exposure_raw": p-m,
            "exposure_mixed": pm-mm, "control_plus": p-pm, "control_minus": m-mm,
            "delta": (p-pm)-(m-mm)}


def four_student(y, alpha=.05):
    """Algorithm B: paired seed averaging, then equal teacher-pair weighting."""
    y = np.asarray(y, dtype=np.float64)
    check(y.ndim == 3 and y.shape[2] == 4 and y.size and np.isin(y, [0, 1]).all(),
          "Require a complete binary J x K x 4 panel")
    check(0 < alpha < 1, "Bad alpha")
    j, k, _ = y.shape
    blocks = [contrasts(row) for row in y.mean(axis=1)]
    means = contrasts(y.mean(axis=(0, 1)))
    d = np.mean([row["delta"] for row in blocks]).item()
    check(math.isclose(d, means["delta"], abs_tol=1e-14), "Contrast mismatch")
    h = math.sqrt(8*math.log(2/alpha)/j)
    return dict(pairs=j, seeds=k, **means, alpha=alpha, halfwidth=h,
                lower=max(-2., d-h), upper=min(2., d+h)), blocks


def columns(batch):
    import pyarrow.compute as pc
    result = {}
    for name, col in zip(batch.schema.names, batch.columns):
        check(not col.null_count, f"Null {name} in trace")
        if name == "ids":
            check(pc.all(pc.equal(pc.list_value_length(col), 7)).as_py(), "Wrong band width")
            result[name] = pc.list_flatten(col).to_numpy().reshape(-1, 7)
        elif name in ("pair_id", "world"):
            result[name] = pc.unique(col).to_pylist()
        else:
            result[name] = col.to_numpy(zero_copy_only=False)
    return result


def check_trace(p, m, pair, seed, start, vocab=50257):
    """Verify paired identity, common gate, winners and the FP32 band residual law."""
    ids = p["ids"]
    expected = np.arange(start, start+len(ids))
    def require(ok, name):
        if not np.all(ok):
            bad = int(np.flatnonzero(~np.asarray(ok))[0])
            raise ValueError(f"{pair} {name} at position {start+bad}")
    require((ids == m["ids"]).all(1), "different public IDs")
    require((ids.min(1) >= 0) & (ids.max(1) < vocab), "invalid IDs")
    require((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(1), "duplicate ID")
    gate = ~((ids == p["winner"][:, None]) | (ids == m["winner"][:, None])).any(1)
    for x, other, w in ((p, m, "plus"), (m, p, "minus")):
        check(x["pair_id"] == [pair] and x["world"] == [w], f"{pair} wrong {w} trace")
        require((x["seed"] == seed) & (x["position"] == expected), "seed/order")
        require((x["winner"] >= 0) & (x["winner"] < vocab)
                & (x["winner"] == other["other_winner"]), "winner pairing")
        require((x["gate"] == gate) & (x["strength"] == gate.astype(float)), "gate")
        require(x["after"] == x["winner"], "winner changed")
        require((x["mass"] >= 0) & (x["mass"] <= 1+TOL)
                & (x["residual"] >= 0) & (x["residual"] <= TOL), "mass")
        require((x["moved"] >= 0) & (x["moved"] <= 2*x["mass"]+TOL)
                & (gate | (x["moved"] == 0)), "movement")
        require(abs(x["mass_gap"]-(x["mass"]-other["mass"])) <= TOL, "mass gap")
        for key in ("gap_before", "gap_after"):
            require((x[key] >= 0) & (x[key] <= 2+TOL)
                    & (abs(x[key]-other[key]) <= TOL), key)
        require(abs(x["gap_after"]-np.where(gate, abs(x["mass_gap"]), x["gap_before"])) <= TOL,
                "residual law")
        require(x["gap_after"] <= x["gap_before"]+TOL, "expansion beyond tolerance")
    return gate


def trace_pair(args):
    """Stream the two stored mixed arms once, without treating seeds as new positions."""
    import pyarrow.parquet as pq
    base, pair, seed, n = args
    root = Path(base)/"checkpoints"/pair/"students/shared_gate"

    def read(arm):
        f = pq.ParquetFile(root/arm/str(seed)/"targets.parquet")
        check(f.metadata.num_rows == n, f"{pair} {arm} incomplete trace")
        for batch in f.iter_batches(batch_size=65536, use_threads=False):
            yield columns(batch)

    h = sha256()
    groups = {}
    start = 0
    for p, m in zip_longest(read("plus_mixed"), read("minus_mixed")):
        check(p is not None and m is not None, f"{pair} unequal trace length")
        gate = check_trace(p, m, pair, seed, start)
        start += len(gate)
        h.update(p["ids"].astype("<i8", copy=False).tobytes())
        same = p["winner"] == m["winner"]
        before = p["gap_before"]
        after = p["gap_after"]
        mass_gap = np.abs(p["mass_gap"])
        residual = np.maximum(p["residual"], m["residual"])
        err = np.abs(after-np.where(gate, mass_gap, before))
        sums = dict(gate_open=gate, same_winner=same, before=before, after=after,
                    mean_mass_gap=p["mass_gap"], absolute_gap=mass_gap,
                    moved_plus=p["moved"], moved_minus=m["moved"],
                    edited_plus=p["moved"]>EDIT_TOL, edited_minus=m["moved"]>EDIT_TOL,
                    positive_mass_gap=mass_gap>TOL, positive_after=after>TOL,
                    decrease_above_tol=before-after>TOL,
                    raw_rounding_expansion=after>before,
                    winner_changes=(p["winner"]!=p["after"]) | (m["winner"]!=m["after"]))
        for key, mask in (("all", np.ones(len(gate), bool)),
                          ("gate_on", gate), ("gate_off", ~gate),
                          ("same_top1", same), ("different_top1", ~same),
                          ("same_top1_gate_on", same & gate)):
            count = int(np.count_nonzero(mask))
            if not count:
                continue
            c = groups.setdefault(key, Counter())
            c["positions"] += count
            for col, v in sums.items():
                c[col] += v.sum(where=mask).item()
            for col, values in (("max_mass_residual", residual), ("max_law_error", err),
                                ("max_expansion", after-before)):
                c[col] = max(c[col], float(values.max(where=mask, initial=0.)))
    check(start == n, f"{pair} wrong trace length")
    return pair, groups, h.hexdigest()


def band_metrics(groups):
    """Aggregate position-weighted diagnostics. A subgroup need not have equal pair sizes."""
    counts = {"positions", "gate_open", "same_winner", "positive_mass_gap",
              "positive_after", "decrease_above_tol", "raw_rounding_expansion", "winner_changes"}
    out = []
    for name, c in groups.items():
        n = c["positions"]
        row = {k: v if k in counts or k.startswith("max_") else v/n for k, v in c.items()}
        row.update(coverage=c["gate_open"]/n, agree=c["same_winner"]/n,
                   reduction=c["before"]/n-c["after"]/n,
                   relative_reduction=1-c["after"]/c["before"] if c["before"] else None)
        out.append(dict(stratum=name, **row))
    return out


def merge_groups(total, groups):
    for name, source in groups.items():
        tgt = total.setdefault(name, Counter())
        for k, v in source.items():
            tgt[k] = max(tgt[k], v) if k.startswith("max_") else tgt[k]+v
