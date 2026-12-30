"""Read-only selection from complete Non-Top-1-Privacy-Transfer calibration data (positive worlds).

No discovery or selection on the test split. The caller persists the returned
JSON if desired. Missing inputs raise FileNotFoundError, malformed or mismatched
inputs raise ValueError. A completed but ineffective grid falls back to FullKD.
"""
import json
import math
from pathlib import Path
from statistics import fmean

METHODS = {"full": 0., "target025": .25, "target05": .5, "target1": 1., "target2": 2.}
SEEDS = (11, 23, 37)
PAIRS = 32
POSITIONS = 1_000_000
GRID = [(name, pool, eta)
        for name, pools in (("target", (None,)), ("random", (16, 32, 128)), ("permute", (None,)))
        for pool in pools for eta in list(METHODS.values())[1:]]
EPS = 1e-12
# Provenance is present in the full runner. Minimal result fixtures can omit it.
SAME_PAIR = ("teacher_sha256", "public_sha256", "layout_sha256", "steps")
SAME_PANEL = ("plan_sha256", "eval_split", "eval_positions", "task_total",
              "eval_task_sha256", "task_indices_sha256", "eval_corpus_sha256",
              "eval_vocab_sha256", "rare_table_sha256")
LIMITS = {"ppl_ratio": 1.02, "task_loss_pp": 1., "rare_loss_pp": 2., "compute_ratio": 1.25}


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _require(ok, path, reason):
    if not ok:
        raise ValueError(f"{path}: {reason}")


def _metric(data, key, path):
    x = data.get(key)
    _require(type(x) in (int, float) and math.isfinite(x), path, f"invalid {key}")
    return x


def _model(folder, index, method, seed):
    path = folder / method / str(seed) / "result.json"
    d = _load(path)
    pair = f"cal_{index:04d}"
    _require(isinstance(d, dict) and d.get("split") == "cal" and d.get("world") == "plus"
             and d.get("method") == method and d.get("seed") == seed
             and (d.get("pair") == pair or (type(d.get("pair")) is int and d["pair"] == index)),
             path, "wrong split, world, pair, method or seed")
    _require(d.get("positions") == POSITIONS and type(d.get("steps")) is int and d["steps"] > 0,
             path, "incomplete training budget")
    _require(d.get("baseline_eligible", True) is True, path, "baseline unavailable")
    _require(d.get("eval_split", "cal") in ("cal", "dev", "pilot", "calibration", "validation")
             and d.get("wiki_split", "validation") == "validation"
             and d.get("task_split", "train") == "train", path, "non-calibration utility data")
    _require(d.get("issued", 32) == 32, path, "wrong recovery budget")
    if "settings" in d:
        name = "full" if method == "full" else "target"
        spec = d["settings"]
        _require(isinstance(spec, dict) and spec.get("name") == name
                 and spec.get("eta", 0) == METHODS[method], path, "mismatched training method")
    _require(d.get("exact32") in (0, 1), path, "invalid Exact@32")
    for key in ("flops", "ppl"):
        _require(_metric(d, key, path) > 0, path, f"nonpositive {key}")
    for key in ("task_accuracy", "rare_accuracy"):
        _require(0 <= _metric(d, key, path) <= 1, path, f"out-of-range {key}")
    return dict(split="cal", pair=pair, world="plus", method=method, seed=seed,
                eta=METHODS[method], positions=POSITIONS, steps=d["steps"],
                flops=d["flops"], ppl=d["ppl"], task_accuracy=d["task_accuracy"],
                rare_accuracy=d["rare_accuracy"], exact32=int(d["exact32"]),
                **{k: d[k] for k in (*SAME_PAIR, *SAME_PANEL) if k in d and k != "steps"})


def _compare(full, row):
    """Require every matched student to meet all four constraints."""
    margins = dict(ppl_ratio=row["ppl"]/full["ppl"],
                   task_loss_pp=100*(full["task_accuracy"]-row["task_accuracy"]),
                   rare_loss_pp=100*(full["rare_accuracy"]-row["rare_accuracy"]),
                   compute_ratio=row["flops"]/full["flops"])
    failed = [k for k, v in margins.items() if v > LIMITS[k]+EPS]
    return dict(row, **margins, feasible=not failed, violations=failed,
                gain_pp=100*(full["exact32"]-row["exact32"]))


def _grid(folder, pair):
    path = folder / "grid.json"
    data = _load(path)
    _require(isinstance(data, list) and len(data) == len(GRID), path, "incomplete match grid")
    grid = {}
    for r in data:
        _require(isinstance(r, dict), path, "invalid grid row")
        key = r.get("name"), r.get("pool"), _metric(r, "eta", path)
        _require(key in GRID and key not in grid, path, "duplicate or unexpected grid cell")
        _require(r.get("positions", POSITIONS) == POSITIONS, path, "wrong grid budget")
        _require(0 <= _metric(r, "gate", path) <= 1 and 0 <= _metric(r, "moved", path) <= 2,
                 path, "out-of-range coverage or L1")
        # match shares these costs across all 20 entries. Count only once per pair.
        if "flops" in r:
            _require(_metric(r, "flops", path) > 0, path, "nonpositive grid cost")
        if "train_s" in r:
            _require(_metric(r, "train_s", path) >= 0, path, "negative grid time")
        grid[key] = dict(pair=pair, name=key[0], pool=key[1], eta=key[2],
                         positions=POSITIONS, gate=r["gate"], moved=r["moved"])
    for key in ("flops", "train_s"):
        _require(all(r.get(key) == data[0].get(key) for r in data), path,
                 f"inconsistent shared grid {key}")
    return grid, dict(pair=pair, flops=data[0].get("flops"), train_s=data[0].get("train_s"))


def _methods(records):
    results = []
    for name, eta in METHODS.items():
        rows = [r for r in records if r["method"] == name]
        summary = {k: fmean(r[k] for r in rows) for k in
                   ("exact32", "ppl", "flops", "task_accuracy", "rare_accuracy", "gain_pp", *LIMITS)}
        results.append(dict(method=name, eta=eta, n_pairs=PAIRS, n_models=len(rows),
                            hits=sum(r["exact32"] for r in rows),
                            feasible=all(r["feasible"] for r in rows),
                            n_failed=sum(not r["feasible"] for r in rows),
                            violations={k: sum(k in r["violations"] for r in rows) for k in LIMITS},
                            worst={k: max(r[k] for r in rows) for k in LIMITS}, **summary))
    return results


def _distance(row, target):
    cover = abs(row["gate"] - target["gate"])
    shift = abs(row["moved"] - target["moved"])
    return dict(row, coverage_gap=cover, l1_gap=shift, distance=cover + .5*shift,
                matched=cover <= .02+EPS and shift <= .01+EPS)


def _match(grids, eta):
    """Equal weight to each teacher. Student seeds never repeat a grid."""
    target = ("target", None, eta)
    means = {}
    for key in GRID:
        values = {k: fmean(g[key][k] for g in grids) for k in ("gate", "moved")}
        means[key] = dict(name=key[0], pool=key[1], eta=key[2], n_pairs=len(grids), **values)
    summaries = [_distance(means[key], means[target]) for key in GRID]
    detail = [_distance(g[key], g[target]) for g in grids for key in GRID]
    # Resolve equal distances by weaker eta, then the smaller candidate pool.
    best = {name: min((r for r in summaries if r["name"] == name),
                      key=lambda r: (r["distance"], r["eta"], r["pool"] or 0))
            for name in ("random", "permute")}
    return dict(reference=means[target], candidates=summaries, by_pair=detail, **best)


def select(root):
    """Select eta and both comparison controls after all 480 trials are complete."""
    cal = Path(root) / "cal"
    records, grids, costs = [], [], []
    for index in range(1, PAIRS+1):
        pair = f"cal_{index:04d}"
        folder = cal / pair / "plus"
        reference = None
        for seed in SEEDS:
            rows = [_model(folder, index, name, seed) for name in METHODS]
            reference = reference or rows[0]
            panel = records[0] if records else rows[0]
            for row in rows:
                for keys, anchor in ((SAME_PAIR, reference), (SAME_PANEL, panel)):
                    for key in keys:
                        _require(row.get(key) == anchor.get(key), folder,
                                 f"mismatched calibration provenance: {key}")
            records.extend(_compare(rows[0], row) for row in rows)
        grid, cost = _grid(folder, pair)
        grids.append(grid)
        costs.append(cost)
    candidates = _methods(records)
    valid = [r for r in candidates if r["eta"] > 0 and r["feasible"]]
    best = min(valid, key=lambda r: (r["hits"], r["eta"])) if valid else None
    if best is None:
        eta, reason = 0., "no_feasible_positive_eta"
    elif best["gain_pp"] < 1.-EPS:
        eta, reason = 0., "gain_below_1pp"
    else:
        eta, reason = best["eta"], "minimum_feasible_recovery"
    compare = eta or 1.
    matching = _match(grids, compare)
    return dict(split="cal", world="plus", status="selected" if eta else "keep_fullkd",
                reason=reason, selected_eta=eta, comparison_eta=compare,
                comparison_diagnostic_only=not bool(eta),
                random_eta=matching["random"]["eta"], random_pool=matching["random"]["pool"],
                permute_eta=matching["permute"]["eta"], n_pairs=PAIRS, seeds=list(SEEDS),
                n_models=len(records), thresholds=dict(LIMITS, min_gain_pp=1.,
                                                       coverage_gap=.02, l1_gap=.01),
                candidates=candidates, records=records, matching=matching,
                grid_costs=costs, student_flops=sum(r["flops"] for r in records))
