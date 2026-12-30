"""Read existing Non-Top-1-Privacy-Transfer checkpoints and datasets in place. No network or demo fallback."""

import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT)]
from offline_paths import LocalPaths, file_problem, offline

SHARD = re.compile(r"(.+)-(\d+)-of-(\d+)")
SPLIT = {"pilot": "pilot", "main": "sealed", "full": "sealed", "calibration": "calibration"}
MODEL_TYPES = ("gpt2", "gpt_neox")


def files_for(path, split, *, task=False):
    """Only accept one unambiguous split and complete sets of numbered shards."""
    suffixes = {".jsonl", ".parquet"} if task else {".jsonl", ".parquet", ".txt", ".raw"}
    aliases = [split] + (["valid", "val", "dev"] if split == "validation" else [])
    names = set(aliases)
    names.update("wiki." + name for name in aliases)
    if path.is_dir():
        folders = (path, path / ("data" if task else "wikitext-103-raw-v1"), path / split)
        files = [
            f
            for folder in folders
            if folder.is_dir()
            for f in sorted(folder.iterdir())
            if f.suffix.lower() in suffixes and f.stem.split("-")[0] in names
        ]
    else:
        files = [path]
    if not files:
        raise ValueError(f"no {split} files under {path}")
    if any(f.suffix.lower() not in suffixes for f in files):
        raise ValueError(f"unsupported {split} input {path} (expected {sorted(suffixes)})")
    if len({(f.parent, f.suffix, f.stem.split("-")[0]) for f in files}) != 1:
        raise ValueError(f"ambiguous {split} files at {path}, specify one file or split directory")
    named = files[0].stem.split("-")[0].removeprefix("wiki.")
    if named in {"train", "test", "validation", "valid", "val", "dev"} and named not in aliases:
        raise ValueError(f"expected {split}, got {files[0].name}")
    shards = [SHARD.fullmatch(f.stem) for f in files]
    if any(shards) or len(files) > 1:
        if (
            not all(shards)
            or len({(m[1], int(m[3])) for m in shards}) != 1
            or int(shards[0][3]) != len(files)
            or sorted(int(m[2]) for m in shards) != list(range(len(files)))
        ):
            raise ValueError(
                f"incomplete or mixed {split} shards at {path}; supply their directory"
            )
        files.sort(key=lambda f: int(SHARD.fullmatch(f.stem)[2]))
    problems = [f"{f}: {why}" for f in files if (why := file_problem(f))]
    if problems:
        raise ValueError(", ".join(problems))
    return files


def check_format(path, *, task=False, dolly=False):
    """Read at most the header/footer or first nonblank row. No external packages."""
    if path.suffix.lower() == ".parquet":
        with path.open("rb") as f:
            if f.read(4) != b"PAR1" or path.stat().st_size < 12:
                raise ValueError(f"invalid Parquet header: {path}")
            f.seek(-4, 2)
            if f.read() != b"PAR1":
                raise ValueError(f"invalid Parquet footer: {path}")
        return
    with path.open(encoding="utf-8-sig") as f:
        line = next((s for s in f if s.strip()), None)
    if not line:
        raise ValueError(f"empty document input: {path}")
    if path.suffix.lower() == ".jsonl":
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"expected one JSON object per line: {path}")
        if task:
            if str(row.get("label", row.get("gold"))) not in ("0", "1", "2", "3"):
                raise ValueError(f"expected a labeled HellaSwag input: {path}")
        elif dolly:
            if not isinstance(row.get("instruction"), str):
                raise ValueError(f"missing Dolly instruction: {path}")
        elif not isinstance(row.get("text"), str):
            raise ValueError(f"expected a text field: {path}")


def collect(paths, key, split, *, task=False):
    folder = paths.require("datasets." + key, kind="any")
    if folder:
        try:
            files = files_for(folder, split, task=task)
            for i, path in enumerate(files):
                paths.used[f"datasets.{key}[{i}]"] = path
                try:
                    check_format(path, task=task)
                except (ValueError, OSError) as exc:
                    paths.errors.append(f"datasets.{key}: {path}: {exc}")
            return files
        except (ValueError, OSError) as exc:
            paths.errors.append(f"datasets.{key}: {exc}")
    return []


def prepared_rows(paths, folder, split):
    index = folder / "splits" / (split + ".jsonl")
    required = [
        index,
        folder / "public/prefixes.jsonl",
        folder / "public/rare_tokens.json",
        folder / "restricted/answers.jsonl",
    ]
    rows = []
    if index.is_file():
        try:
            rows = [
                json.loads(s) for s in index.read_text(encoding="utf-8").splitlines() if s.strip()
            ]
            if len(rows) not in ((1, 2) if split == "pilot" else (32,)):
                raise ValueError(f"unexpected number of {split} pairs: {len(rows)}")
            for i, row in enumerate(rows, 1):
                pair = f"{split}_{i:04d}"
                if (
                    row["pair_id"] != pair
                    or row["split"] != split
                    or row["smoke_only"] is not False
                    or row["frequency"] != 1
                    or row["positions"] <= 0
                    or row["slots"] <= 0
                ):
                    raise ValueError(f"invalid or smoke-only pair {pair}")
                if split != "pilot" and (row["slots"], row["positions"]) != (1024, 1_000_000):
                    raise ValueError(f"invalid registered budget {pair}")
                required.extend(
                    folder / "synthetic" / pair / (s + ".jsonl") for s in ("plus", "minus")
                )
        except (OSError, KeyError, ValueError, TypeError) as exc:
            paths.errors.append(f"invalid split {index}: {exc}")
    for f in required:
        if why := file_problem(f):
            paths.errors.append(f"{f}: {why}")
    return rows


def inspect(paths, args):
    data = {}
    for role in ("teacher", "student"):
        model = paths.model("models." + role, family=MODEL_TYPES)
        data[role] = model
        if model:
            cfg = json.loads((model / "config.json").read_text(encoding="utf-8-sig"))
            cap = cfg.get("n_positions") or cfg.get("max_position_embeddings")
            if cfg.get("model_type") not in MODEL_TYPES:
                paths.errors.append(f"models.{role}: expected GPT-2 or GPT-NeoX model_type")
            if cap and (type(cap) is not int or args.max_length > cap):
                paths.errors.append(f"models.{role}: context {args.max_length} exceeds {cap}")
    split = SPLIT[args.mode]
    prepared = paths.resolve("datasets.prepared")
    data["prepared"] = prepared
    if prepared:
        if args.source != "auto" or any((args.seed is not None, args.slots, args.positions)):
            paths.errors.append("datasets.prepared already fixes source, seed and budgets")
        data["rows"] = prepared_rows(paths, prepared, split)
    elif args.source == "dolly":
        path = paths.require("datasets.dolly")
        if path and path.suffix.lower() != ".jsonl":
            paths.errors.append(f"datasets.dolly: expected Dolly JSONL, got {path}")
        elif path:
            try:
                check_format(path, dolly=True)
            except (ValueError, OSError) as exc:
                paths.errors.append(f"datasets.dolly: {path}: {exc}")
        data["train"] = [path]
    else:
        data["train"] = collect(paths, "train", "train")
    if args.mode in ("calibration", "full"):
        dev = args.mode == "calibration"
        part = "validation" if dev else "test"
        data["eval"] = collect(paths, part, part)
        data["task"] = collect(
            paths,
            "hellaswag_train" if dev else "hellaswag",
            "train" if dev else "validation",
            task=True,
        )
        train = [prepared / "public/prefixes.jsonl"] if prepared else data["train"]
        if any(a and a.is_file() and a.samefile(b) for a in train for b in data["eval"]):
            paths.errors.append("training documents and held-out inputs must be separate files")
    paths.finish()
    return data


def corpus(files, target, source="auto"):
    from prepare_public import main

    if source == "auto":
        source = "wiki" if files[0].suffix.lower() in (".raw", ".parquet") else "documents"
    if source == "documents" and len(files) == 1 and files[0].suffix.lower() in (".txt", ".jsonl"):
        return files[0]
    main(["--input", *map(str, files), "--format", source, "--output", str(target)])
    return target


def questions(files, folder, dev):
    from evaluate_utility import read_rows
    from non_top_1_privacy_transfer.metrics.utility import hellaswag_fields

    rows = []
    for f in files:
        for i, row in enumerate(read_rows(f), 1):
            try:
                hellaswag_fields(row)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"Bad HellaSwag row {f} #{i}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError("No HellaSwag questions")
    if dev:
        if len(rows) < 1000:
            raise ValueError("Calibration requires at least 1000 labeled training questions")
        ids = sorted(random.Random(20261222).sample(range(len(rows)), 1000))
        (folder / "hellaswag-dev-ids.json").write_text(json.dumps(ids), encoding="utf-8")
        rows = [rows[i] for i in ids]
    elif len(files) == 1:
        return files[0]
    output = folder / ("hellaswag-dev.jsonl" if dev else "hellaswag-validation.jsonl")
    with output.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    return output


def verify_prepared(folder, rows, fingerprint):
    from non_top_1_privacy_transfer.reporting.summary import digest, load

    public = digest(folder / "public/prefixes.jsonl")
    rare = load(folder / "public/rare_tokens.json")
    for row in rows:
        if (
            row["tokenizer"] != fingerprint
            or rare["tokenizer"] != fingerprint
            or row["public_sha256"] != public
            or row["positions"] != rare["positions"]
        ):
            raise ValueError("Prepared corpus, tokenizer or position budget does not match")
        for side in ("plus", "minus"):
            file = folder / "synthetic" / row["pair_id"] / (side + ".jsonl")
            if digest(file) != row[side + "_sha256"]:
                raise ValueError(f"Prepared input changed: {file}")


def run(paths, args, data):
    from non_top_1_privacy_transfer.models.reference import tokenizer, vocabulary_digest
    from non_top_1_privacy_transfer.reporting.summary import digest, dump, load
    from prepare_pairs import prepare

    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Use a new --out directory: {out}")
    teacher, student = data["teacher"], data["student"]
    fingerprint = vocabulary_digest(tokenizer(student))
    if vocabulary_digest(tokenizer(teacher)) != fingerprint:
        raise ValueError("Teacher and student need identical tokenizer fingerprints")
    folder, split = data["prepared"], SPLIT[args.mode]
    if folder:
        verify_prepared(folder, data["rows"], fingerprint)
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    meta = {
        "mode": args.mode,
        "config": str(paths.path),
        "tokenizer": fingerprint,
        "paths": {k: str(v) for k, v in paths.used.items()},
        "sha256": {
            str(f): digest(f) for key in ("train", "task", "eval") for f in data.get(key, [])
        },
    }
    if "eval" in data:
        dev = args.mode == "calibration"
        held = corpus(data["eval"], inputs / ("validation.jsonl" if dev else "test.jsonl"))
        task = questions(data["task"], inputs, dev)
        meta.update(corpus=str(held), hellaswag=str(task))
    if folder is None:
        public = corpus(data["train"], inputs / "train.jsonl", args.source)
        folder = out / "data"
        pilot = split == "pilot"
        prepare(
            argparse.Namespace(
                out=folder,
                split=split,
                pairs=1 if pilot else 32,
                slots=args.slots or 1024,
                seed=args.seed
                if args.seed is not None
                else {"pilot": 18051, "calibration": 18052, "sealed": 18053}[split],
                tokenizer=student,
                public=public,
                positions=args.positions or (10_000 if pilot else 1_000_000),
                max_length=args.max_length,
            )
        )
    meta.update(data=str(folder), split_sha256=digest(folder / "splits" / (split + ".jsonl")))
    dump(out / "local_inputs.json", meta)
    print(f"Resolved local inputs: {out / 'local_inputs.json'}", flush=True)
    if args.prepare_only or split == "calibration":
        return
    common = ["--teacher", str(teacher), "--student", str(student), "--data", str(folder)]
    if args.device:
        common.extend(["--device", args.device])
    if split == "pilot":
        import run_suite

        plan = load(ROOT / "configs/experiments/pilot.json")
        count = len(data["rows"]) if data["prepared"] else 1
        plan["jobs"] = plan["jobs"][:count]
        dump(out / "pilot.json", plan)
        run_suite.main(
            common
            + [
                "--config",
                str(out / "pilot.json"),
                "--stage",
                "all",
                "--work",
                str(out / "run"),
                "--max-length",
                str(args.max_length),
            ]
        )
    else:
        import run_all

        if args.mode == "full":
            common.extend(["--corpus", str(held), "--hellaswag", str(task)])
            for option in ("selection", "matching"):
                path = getattr(args, option)
                if path:
                    common.extend(["--" + option, str(path)])
            if args.groups:
                common.extend(["--groups", *args.groups])
        run_all.main([args.mode, "--out", str(out / "run"), *common])


def main(argv=None):
    offline()
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("command", choices=("check", "local"))
    p.add_argument("--paths", type=Path, help="Local JSON paths, default configs/local_paths.json")
    p.add_argument("--out", type=Path, help="Fresh run directory")
    p.add_argument(
        "--mode",
        choices=tuple(SPLIT),
        default="pilot",
        help="Pilot by default. Calibration prepares inputs only. Main and full run sealed experiments.",
    )
    p.add_argument("--prepare-only", action="store_true", help="Build/verify inputs, do not train")
    p.add_argument("--device", help="cpu, cuda or cuda:N")
    p.add_argument("--source", choices=("auto", "wiki", "documents", "dolly"), default="auto")
    p.add_argument("--seed", type=int, help="Registered seed for newly generated pairs")
    p.add_argument("--slots", type=int, help="New pilot only")
    p.add_argument("--positions", type=int, help="New pilot only")
    p.add_argument("--max-length", type=int, default=512, help="Pilot context window")
    p.add_argument("--groups", nargs="+", help="Supplement groups for full")
    p.add_argument("--selection", type=Path, help="Frozen calibration selection for full")
    p.add_argument("--matching", type=Path, help="Frozen matching for full")
    args = p.parse_args(argv)
    if args.command == "local" and not args.out:
        p.error("local needs --out")
    if args.mode != "pilot" and (
        args.slots is not None or args.positions is not None or args.max_length != 512
    ):
        p.error("custom budgets and context are only available for pilot")
    if any(n is not None and n <= 0 for n in (args.positions, args.slots)) or args.max_length < 2:
        p.error("positive budgets and at least two context tokens required")
    if args.mode != "full" and any((args.selection, args.matching, args.groups)):
        p.error("--groups, --selection and --matching require --mode full")
    if args.matching and not args.selection:
        p.error("--matching needs --selection")
    paths = LocalPaths(ROOT, args.paths)
    for path in (args.selection, args.matching):
        if path and (why := file_problem(path)):
            paths.errors.append(f"{path}: {why}")
    data = inspect(paths, args)
    if args.command == "local":
        run(paths, args, data)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, ImportError) as exc:
        raise SystemExit(f"Local run failed: {exc}") from None
