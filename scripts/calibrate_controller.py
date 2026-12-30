#!/usr/bin/env python3
"""Freeze one deployment strength using a complete calibration-only grid."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from non_top_1_privacy_transfer.training.calibrate_eta import select


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True,
                   help="JSON with split, baseline_eligible and rows containing eta, exact, ppl, task, rare and compute")
    p.add_argument("--output", type=Path, required=True, help="New output JSON file")
    args = p.parse_args()
    try:
        data = args.input.read_bytes()
        doc = json.loads(data)
        grid = {}
        for item in doc["rows"]:
            eta = float(item["eta"])
            if eta in grid:
                raise ValueError("Duplicate eta")
            grid[eta] = [item[k] for k in ("exact", "ppl", "task", "rare", "compute")]
        result = select(grid, split=doc["split"], baseline_eligible=doc["baseline_eligible"])
        result["input_sha256"] = hashlib.sha256(data).hexdigest()
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text)
    except (OSError, KeyError, TypeError, ValueError) as error:
        p.error(str(error))
    print(f"{result['status']} eta={result['eta']} -> {args.output}")


if __name__ == "__main__":
    main()
