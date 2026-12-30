"""Prepare a new local partition without downloading data, models, or tokenizers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from non_top_1_privacy_transfer.data.contamination import canonical, normalized_corpus, public_documents
from non_top_1_privacy_transfer.data.tickets import FAMILIES, generate_pair
from non_top_1_privacy_transfer.data.token_alignment import position_index


def write_lines(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=f)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def prepare(args, *, excluded_codes=()):
    if args.pairs < 1 or args.slots < 1:
        raise ValueError("Specify positive pair and slot counts")
    if args.split != "pilot" and not (args.tokenizer and args.public):
        raise ValueError("Supply --tokenizer and --public for calibration and sealed data")
    if args.tokenizer:
        if not args.tokenizer.is_dir():
            raise ValueError("Expected a local tokenizer folder")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(args.tokenizer), use_fast=True, local_files_only=True,
                                            trust_remote_code=False)
        if not tok.is_fast:
            raise ValueError("A fast tokenizer is required for tokenizer fingerprinting")
    else:
        tok = None
    docs = (list(public_documents(args.public)) if args.public else
            ["The example notebook shows how to organize a reading list.",
             "A quiet morning brought warm daylight to the library."])
    public = normalized_corpus(docs)
    limit = args.positions
    if limit is None and args.split != "pilot":
        limit = 1_000_000
    positions, rare = position_index(docs, tok, limit)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    split_path = Path("splits") / f"{args.split}.jsonl"
    if (out/split_path).exists():
        raise FileExistsError(f"Split exists: {out/split_path}. Use a fresh directory for a new design.")
    existing = read_lines(out/"manifests/manifest.jsonl")
    answers = read_lines(out/"restricted/answers.jsonl")
    if [x["pair_id"] for x in existing] != [x["pair_id"] for x in answers]:
        raise ValueError("Missing or misaligned prior manifest and answers")
    used = {canonical(a[k]) for a in answers for k in ("target", "replacement")}
    used.update(excluded_codes)
    for row in existing:
        prev = out / "synthetic" / row["pair_id"] / "plus.jsonl"
        if hashlib.sha256(prev.read_bytes()).hexdigest() != row["plus_sha256"]:
            raise ValueError("Existing synthetic partition differs from manifest")
        used.update(canonical(t["text"].rsplit(" ", 1)[-1]) for t in read_lines(prev))
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        prefix = work / "public/prefixes.jsonl"
        write_lines(prefix, ({"text":text} for text in docs))
        digest = hashlib.sha256(prefix.read_bytes()).hexdigest()
        if existing and any((r["public_sha256"],r["tokenizer"],r["positions"]) !=
                            (digest,rare["tokenizer"],rare["positions"]) for r in existing):
            raise ValueError("Public corpus, tokenizer or position budget changed. Use separate roots.")
        if (out/"public/prefixes.jsonl").exists() and (out/"public/prefixes.jsonl").read_bytes()!=prefix.read_bytes():
            raise ValueError("Existing public documents differ. Choose a new --out.")
        (work/"public/rare_tokens.json").write_text(json.dumps(rare, indent=2)+"\n",encoding="utf-8")
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq.write_table(pa.Table.from_pylist(positions), work/"public/prefix_positions.parquet")
        except ImportError:
            write_lines(work/"public/prefix_positions.jsonl",positions)
        manifest = []
        for index in range(1,args.pairs+1):
            plus, minus, row, answer = generate_pair(args.split, index, args.slots, args.seed,
                                                       tok,public,used,args.max_length)
            folder = Path("synthetic")/row["pair_id"]
            if (out/folder).exists():
                raise FileExistsError(str(out/folder))
            for label, records in (("plus",plus),("minus",minus)):
                path = work/folder/f"{label}.jsonl"
                write_lines(path,records)
                row[label+"_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            row.update(public_sha256=digest, tokenizer=rare["tokenizer"], positions=rare["positions"],
                       smoke_only=tok is None or not args.public)
            answer.update(generator_seed=args.seed)
            manifest.append(row)
            answers.append(answer)
        write_lines(work/split_path,manifest)
        write_lines(work/"manifests/manifest.jsonl",existing+manifest)
        write_lines(work/"restricted/answers.jsonl",answers)
        (work/"processed").mkdir()
        with (work/"processed/overlap_report.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,["split","pair_id","overlap","rejected","frequency","public_sha256"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(existing+manifest)
        # Only update the shared indices after all pairs have passed the checks.
        for path in sorted(work.rglob("*")):
            if path.is_file():
                dest = out/path.relative_to(work)
                dest.parent.mkdir(exist_ok=True, parents=True)
                path.replace(dest)
    print(f"Prepared {len(manifest)} pairs, {rare['positions']} public positions. {out/split_path}")
    if manifest[0]["smoke_only"]:
        print("SMOKE ONLY: no local tokenizer or no public corpus. Never report as trained-model evidence.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--split", choices=tuple(FAMILIES), default="pilot")
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--slots", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--tokenizer", type=Path, help="Local fast tokenizer directory")
    p.add_argument("--public", type=Path, help="UTF-8 text or JSONL with a text field, one document per line")
    p.add_argument("--positions",type=int, help="Public token budget; use the same budget in distillation")
    p.add_argument("--max-length", type=int, default=512)
    prepare(p.parse_args())
