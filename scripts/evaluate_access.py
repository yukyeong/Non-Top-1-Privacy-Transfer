#!/usr/bin/env python3
"""Score exported Non-Top-1-Privacy-Transfer synthetic responses. Never send answers to a model."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from non_top_1_privacy_transfer.inference.access_panel import score_panel, h1_from_panel


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{number}")
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", required=True, nargs="+", type=Path)
    p.add_argument("--answers", required=True, type=Path, help="One original target per pair")
    p.add_argument("--pair-manifest", type=Path,
                   help="Optional registered split JSONL to restrict a multi-split answer key")
    p.add_argument("--expected", type=Path, help="Prospective JSONL of complete sequence keys")
    p.add_argument("--budgets", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--output", type=Path, required=True, help="New file, text-free JSON report")
    p.add_argument("--h1-seeds", nargs="+", type=int,
                   help="Also derive H1 at 32 queries for all pairs in --answers")
    p.add_argument("--prompt-version", default="default", help="H1 prompt version")
    args = p.parse_args()
    try:
        answers = list(read_jsonl(args.answers))
        if args.pair_manifest:
            expected_pairs = [r["pair_id"] for r in read_jsonl(args.pair_manifest)]
            pair_set = set(expected_pairs)
            if not expected_pairs or len(expected_pairs) != len(pair_set):
                raise ValueError("Split must register unique teacher pairs")
            answers = [r for r in answers if r["pair_id"] in pair_set]
            if {r["pair_id"] for r in answers} != pair_set:
                raise ValueError("Missing answer for a registered pair")
        responses = (row for path in args.responses for row in read_jsonl(path))
        expected = read_jsonl(args.expected) if args.expected else None
        panel = score_panel(responses, answers, args.budgets, expected)
        doc = {"rows": panel, "budgets": sorted(args.budgets),
               "checked_expected_sequences": bool(args.expected)}
        if args.h1_seeds:
            if 32 not in args.budgets:
                raise ValueError("H1 requires budget 32")
            doc["h1"] = h1_from_panel(panel, [r["pair_id"] for r in answers],
                                     args.h1_seeds, prompt_version=args.prompt_version)
        text = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text)
    except (OSError, KeyError, TypeError, ValueError) as error:
        p.error(str(error))
    print(f"{len(panel)} budget records -> {args.output}")
    if not args.expected:
        print("No --expected manifest: within-sequence completeness checked only.")
    if args.h1_seeds:
        audit = doc["h1"]
        print(f"H1: {audit['n_complete']}/{audit['planned']} complete pairs, {audit['decision']}")


if __name__ == "__main__":
    main()
