"""Prepare the public stream, one reserved pilot and 32 fresh pairs for both GPU studies."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
from tempfile import TemporaryDirectory
import unicodedata

from fetch_inputs import ROOT, MANIFEST, inputs, ensure_inputs

sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
WORK = ROOT / "work/Non-Top-1-Privacy-Transfer"
CONFIG = ROOT / "configs/experiments/main_eval.json"
TEACHER = Path("checkpoints/GPT-2 Medium")
STUDENT = Path("checkpoints/GPT-2")
CORPUS = Path("corpus")
DATA = Path("data")
PAIRED = Path("paired")
PILOT = Path("pilot")
EXPECTED_PUBLIC = "f58a88703b70cec0e8e8763797f60475be40584ed4efe1ef68292fe50274843c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(line):
    text = unicodedata.normalize("NFC", json.loads(line)["text"].strip())
    return hashlib.sha256(text.encode()).hexdigest()


def build_public(staging):
    from prepare_public import main as convert
    from non_top_1_privacy_transfer.reporting.summary import digest, dump

    corpus = staging / CORPUS
    raw = ROOT / "data/raw/wikitext103"
    held = set()
    for split in ("validation", "test", "train"):
        source = sorted(str(raw / f.path.name) for f in inputs()
                        if f.path.parent == raw.relative_to(ROOT) and f.path.name.startswith(split + "-"))
        dest = corpus / f"{split}.jsonl"
        convert(["--format", "wiki", "--input", *source, "--output", str(dest)])
        if split != "train":
            with dest.open(encoding="utf-8") as stream:
                held.update(map(key, stream))

    clean = staging / DATA / "train-clean.jsonl"
    clean.parent.mkdir()
    seen, removed = set(), []
    with (corpus / "train.jsonl").open(encoding="utf-8") as src, clean.open(
        "x", encoding="utf-8", newline="\n"
    ) as dst:
        for i, line in enumerate(src):
            doc = key(line)
            if doc in held:
                removed.append(dict(document_index=i, sha256=doc))
                continue
            require(doc not in seen, "Duplicate training document")
            seen.add(doc)
            dst.write(line)
    require(len(seen) == 29_001 and len(removed) == 1 and removed[0]["document_index"] == 4046,
            "Unexpected train and evaluation overlap")
    require(digest(clean) == EXPECTED_PUBLIC, "The cleaned public stream differs from the study")
    dump(staging / PAIRED / "protocol/corpus.json",
         dict(removed=removed, kept=len(seen), overlaps=0,
              original=digest(corpus / "train.jsonl"), clean=EXPECTED_PUBLIC))
    return clean


def prepare_partition(data, clean, split, seed, reserved):
    import prepare_pairs
    from non_top_1_privacy_transfer.data.contamination import canonical
    from non_top_1_privacy_transfer.reporting.summary import digest, read_rows

    pilot = split == "pilot"
    args = argparse.Namespace(
        out=data, split=split, slots=1024, pairs=1 if pilot else 32, seed=seed,
        tokenizer=ROOT / STUDENT, public=clean, positions=10_000 if pilot else 1_000_000,
        max_length=512,
    )
    prepare_pairs.prepare(args, excluded_codes=reserved)
    rows = read_rows(data / "splits" / f"{split}.jsonl")
    require(len(rows) == args.pairs, "Unexpected pair count")
    for row in rows:
        pair = row["pair_id"]
        require(row["split"] == split and not row["smoke_only"] and
                row["positions"] == args.positions and row["frequency"] == 1 and
                row["slots"] == args.slots and row["public_sha256"] == EXPECTED_PUBLIC and
                row["overlap"] == "clear_on_provided_docs", f"Invalid manifest for {pair}")
        codes = set()
        for world in ("plus", "minus"):
            file = data / "synthetic" / pair / f"{world}.jsonl"
            require(digest(file) == row[f"{world}_sha256"], f"Manifest mismatch for {pair}")
            codes.update(canonical(r["text"].rsplit(" ", 1)[1]) for r in read_rows(file))
        require(len(codes) == args.slots + 1 and reserved.isdisjoint(codes),
                f"Code reuse in {pair}")
        reserved.update(codes)
    return rows


def build(staging):
    import pyarrow.parquet as pq
    from non_top_1_privacy_transfer.pipeline import validate
    from non_top_1_privacy_transfer.reporting.summary import digest, dump, load

    pairs, seeds = validate(load(CONFIG))
    require(pairs == [f"sealed_{n:04d}" for n in range(1, 33)] and seeds == [11, 23, 37],
            "Expected 32 ordered pairs and the three paired student seeds")
    protocol = staging / PAIRED / "protocol"
    protocol.mkdir(parents=True)
    (staging / PAIRED / "logs").mkdir()
    shutil.copyfile(CONFIG, protocol / "main_eval.json")
    data = staging / DATA
    timestamp = datetime.now(timezone.utc).isoformat()
    dump(protocol / "run.json", dict(
        time=timestamp, suite="main_eval", config_sha256=digest(CONFIG), pairs=32, slots=1024,
        frequency=1, positions=1_000_000, length=512, batch=32, micro_batch=1,
        precision="float32", optimizer="AdamW foreach=False",
        teacher=TEACHER.as_posix(), student=STUDENT.as_posix(),
        teacher_lr=1e-5, student_lr=5e-5, teacher_seed=20261222, student_seeds=seeds,
        queries=32, query_seed=17000, access="text", total_queries=12_288,
        protocol="shared_gate", ranks=[2, 8],
        cost="Wall time and peak allocated CUDA bytes",
        cleanup="Exclude exact NFC-normalized held-out documents from training",
        separation="Exclude all pilot codes from the 32 paired records",
    ))
    clean = build_public(staging)
    reserved = set()
    prepare_partition(staging / PILOT / "data", clean, "pilot", 18051, reserved)
    seed = secrets.randbits(63)
    dump(data / "restricted/generation.json", dict(seed=seed, split="sealed", time=timestamp))
    rows = prepare_partition(data, clean, "sealed", seed, reserved)
    require([r["pair_id"] for r in rows] == pairs, "Unexpected pair order")
    with (staging / PAIRED / "pairs.tsv").open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(row["pair_id"], row["record_id"], sep="\t", file=out)
    idx = pq.read_table(data / "public/prefix_positions.parquet").to_pylist()
    require(sum(r["positions"] for r in idx) == 1_000_000 and len(idx) == 280 and
            idx[-1]["document_id"] == 279, "Unexpected public prefix budget")
    require(digest(data / "public/prefixes.jsonl") == EXPECTED_PUBLIC, "Public documents changed")
    dump(protocol / "prepared.json", dict(
        pairs=32, positions=1_000_000, documents=len(idx), last_document=idx[-1]["document_id"],
        split=digest(data / "splits/sealed.jsonl"), public=EXPECTED_PUBLIC,
    ))
    audited = [p for p in sorted(staging.rglob("*")) if p.is_file()]
    sources = [CONFIG, MANIFEST, ROOT / "non_top_1_privacy_transfer_metrics.py", *sorted((ROOT / "scripts").glob("*.py")),
               *sorted((ROOT / "src").rglob("*.py"))]
    with (protocol / "files.sha256").open("x", encoding="utf-8", newline="\n") as out:
        for file in inputs():
            print(file.sha256, file.path.as_posix(), sep="  ", file=out)
        for path in sources:
            print(digest(path), path.relative_to(ROOT).as_posix(), sep="  ", file=out)
        for path in audited:
            dest = WORK.relative_to(ROOT) / path.relative_to(staging)
            print(digest(path), dest.as_posix(), sep="  ", file=out)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    targets = (CORPUS, PILOT, DATA, PAIRED)
    for target in targets:
        if (WORK / target).exists():
            raise SystemExit(f"Existing run in {WORK / target}. Use a fresh checkout to prepare new pairs.")
    ensure_inputs()
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as tmp:
        staging = Path(tmp)
        build(staging)
        for target in targets:
            (staging / target).rename(WORK / target)
    print("Prepared 32 paired teachers' input sets and 1,000,000 public prediction positions.")


if __name__ == "__main__":
    main()
