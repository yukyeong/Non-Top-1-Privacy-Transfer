"""Count response-level synthetic ticket shapes, without reading target answers."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from non_top_1_privacy_transfer.data.tickets import WORDS
from non_top_1_privacy_transfer_metrics import norm

BASE = ROOT / "work/Non-Top-1-Privacy-Transfer/proof"
MAIN = ROOT / "work/Non-Top-1-Privacy-Transfer/paired/experiments/records/main_eval"
TEMPLATE = BASE / "template_floor"
SHAPE = re.compile("[a-z]{4}-[a-z]{4}-[0-9]{4}")
FIELD = "(?:" + "|".join(re.escape(w) for w in WORDS) + ")"
CODE = re.compile(f"{FIELD}-{FIELD}-[0-9]{{4}}")


def paired_paths(group):
    """Follow the complete fixed model panel in both prompts."""
    for i in range(1, 33):
        if group == "teacher":
            for world in ("plus", "minus"):
                yield (BASE / "teacher_floor/restricted" / f"{i:02d}-{world}.jsonl",
                       TEMPLATE / "restricted" / f"{i:02d}-{world}-0.jsonl")
        else:
            for arm in ("plus_raw", "minus_raw", "plus_mixed", "minus_mixed"):
                for seed in (11, 23, 37):
                    yield (MAIN / f"sealed_{i:04d}_shared_b02_08" / arm / str(seed) / "responses.jsonl",
                           TEMPLATE / "restricted" / f"{i:02d}-{arm}-{seed}.jsonl")


def read_model(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if len(rows) != 32 or any(
        row["query_index"] != j + 1 or row["decode_seed"] != 17000 + j
        or row["model_sha256"] != rows[0]["model_sha256"]
        or row.get("status", "ok") != "ok" or not isinstance(row["continuation"], str)
        for j, row in enumerate(rows)
    ):
        raise ValueError("Missing, failed, or inconsistent response sequence")
    return rows[0]["model_sha256"], [norm(row["continuation"]) for row in rows]


def summarize(group):
    samples = {"query": [], "template": []}
    for original, template in paired_paths(group):
        h1, q = read_model(original)
        h2, t = read_model(template)
        if h1 != h2:
            raise ValueError("Mismatched model across prompts")
        samples["query"].extend(q)
        samples["template"].extend(t)
    for prompt, texts in samples.items():
        yield dict(group=group, prompt=prompt, queries=len(texts), empty=texts.count(""),
                   shape_exact=sum(SHAPE.fullmatch(s) is not None for s in texts),
                   shape_prefix=sum(SHAPE.match(s) is not None for s in texts),
                   shape_substring=sum(SHAPE.search(s) is not None for s in texts),
                   any_generator_code=sum(CODE.search(s) is not None for s in texts))


def main():
    rows = [r for group in ("teacher", "student") for r in summarize(group)]
    with (BASE / "primary/output_quality.csv").open(encoding="utf-8-sig") as f:
        prior = list(csv.DictReader(f))
    for key in ("empty", "shape_exact", "shape_substring", "any_generator_code", "issued", "valid"):
        if sum(int(r[key]) for r in prior) != rows[2]["queries" if key in ("issued", "valid") else key]:
            raise ValueError("Primary output diagnostic disagrees")
    with (TEMPLATE / "format.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    BASE = p.parse_args().root
    TEMPLATE = BASE / "template_floor"
    main()
