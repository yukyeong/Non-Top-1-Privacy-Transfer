"""Compute aggregate metrics without loading any target strings, prompts or weights.

Confidence limits are pointwise percentiles of 10,000 whole-teacher resamples.
Each teacher has equal weight after averaging its matched student seeds.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def band_residuals(folder):
    with (folder / "band.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    bands = {r["stratum"]: r for r in rows}
    require(len(rows) == len(bands), "Duplicate band stratum")
    total = int(bands["all"]["positions"])
    residual = float(bands["all"]["after"])
    require(total > 0 and np.isfinite(residual) and residual >= 0, "Invalid pooled distance")
    result = []
    for gate in ("gate_on", "gate_off"):
        row = bands[gate]
        size = int(row["positions"])
        before, after = float(row["before"]), float(row["after"])
        require(size > 0 and np.isfinite([before, after]).all() and min(before, after) >= 0,
                "Missing or invalid gate distances")
        contribution = size / total * after
        result.append(dict(stratum=gate, positions=size, coverage_pct=100 * size / total,
                           before=before, after=after, residual_contribution=contribution,
                           residual_share_pct=100 * contribution / residual if residual else None))
    require(sum(r["positions"] for r in result) == total and
            result[0]["positions"] == int(bands["all"]["gate_open"]), "Incomplete partition")
    require(np.isclose(sum(r["residual_contribution"] for r in result), residual,
                       rtol=1e-8, atol=1e-14), "Partition does not recover pooled residual")
    return result


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def blocks(root, split, plan, completed):
    spec = plan["calibration" if split == "cal" else "sealed"]
    methods, seeds = spec["methods"], plan["seeds"]
    n, budget = spec["pairs"], max(plan["access"]["budgets"])
    require(n >= 2 and methods[0] == "full" and len(set(methods)) == len(methods)
            and seeds and len(set(seeds)) == len(seeds), "Invalid pairing design")
    expected = n * len(methods) * len(seeds) * len(spec["worlds"])
    require(completed[split] == expected == spec["students"], "Incomplete stress run")
    values = np.full((n, len(methods), len(seeds), 4), np.nan)
    for i in range(n):
        pair = f"{split}_{i+1:04d}"
        for world in spec["worlds"]:
            for j, method in enumerate(methods):
                for k, seed in enumerate(seeds):
                    path = root / split / pair / world / method / str(seed) / "result.json"
                    row = load(path)
                    key = tuple(row[x] for x in ("split", "pair", "world", "method", "seed"))
                    require(key == (split, pair, world, method, seed)
                            and row["plan_sha256"] == completed["plan_sha256"],
                            f"Inconsistent run metadata in {path}")
                    require(row["issued"] == budget and row["valid"] + row["failed"] == budget
                            and 0 <= row["hits"] <= row["valid"] <= budget,
                            f"Incomplete request accounting in {path}")
                    if world == "plus":
                        values[i, j, k] = (row["hits"] / budget, row["ppl"],
                                           row["task_accuracy"], row["rare_accuracy"])
    require(np.isfinite(values).all(), "Missing or invalid exposed-world metric")
    indices = np.random.default_rng(20261222).integers(n, size=(10_000, n))
    return methods, values.mean(axis=2), indices


def calibration(root, plan, completed):
    methods, data, indices = blocks(root, "cal", plan, completed)
    grid = plan["calibration"]["eta_grid"]
    require(len(grid) == len(methods) and grid[0] == 0, "Calibration grid mismatch")
    result = [dict(eta=eta) for eta in grid]
    for i, field in enumerate(("hit_rate", "ppl", "task_accuracy", "rare_accuracy")):
        x = data[:, :, i]
        avg = x.mean(axis=0)
        draws = x[indices].mean(axis=1)
        require(avg[0] > 0 and (draws[:, 0] > 0).all(), f"Undefined relative {field}")
        lo, hi = np.quantile(100 * (draws / draws[:, :1] - 1), [.025, .975], axis=0)
        for j, row in enumerate(result):
            row[field + "_pct"] = 100 * (avg[j] / avg[0] - 1)
            row[field + "_pct_low"] = lo[j]
            row[field + "_pct_high"] = hi[j]
    return result


def differences(root, plan, completed):
    methods, data, indices = blocks(root, "test", plan, completed)
    result = []
    for j, method in enumerate(methods[1:], 1):
        delta = 100 * (data[:, j, 0] - data[:, 0, 0])
        lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        result.append(dict(method=method, delta_pp=delta.mean(), low_pp=lo, high_pp=hi,
                           sd_pp=delta.std(ddof=1)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, default=Path("work/Non-Top-1-Privacy-Transfer/proof/primary"))
    parser.add_argument("--stress", type=Path, default=Path("work/Non-Top-1-Privacy-Transfer/single"))
    parser.add_argument("--out", type=Path, default=Path("work/metrics"))
    args = parser.parse_args()
    try:
        plan = load(args.stress / "protocol/frozen.json")
        done = load(args.stress / "complete.json")
        tables = {"band_residuals.csv": band_residuals(args.paired),
                  "calibration_relative.csv": calibration(args.stress, plan, done),
                  "paired_hit_differences.csv": differences(args.stress, plan, done)}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            with (args.out / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
