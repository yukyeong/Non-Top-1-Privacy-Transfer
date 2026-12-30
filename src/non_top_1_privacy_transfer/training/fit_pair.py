"""Paired local language-model adaptation without implicit downloads."""
import argparse
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from ..models.reference import (
    check_window, checkpoint_digest, load_lm, pad, reseed, sha256,
    tokenizer, vocabulary_digest,
)
from ..models.student import groups
from ..metrics.compute import measure
from ..models.teacher import checked_worlds


def save_metadata(folder, data):
    (folder / "run_metadata.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n",
        encoding="utf-8"
    )


def grouped_worlds(worlds, changed, frequency, seed):
    """Repeat matched interventions, holding total slots fixed."""
    size = len(worlds["plus"])
    if not 1 <= frequency <= size or len(worlds["minus"]) != size:
        raise ValueError("Exposure frequency must fit the fixed training slots")
    if [i for i in range(size) if worlds["plus"][i] != worlds["minus"][i]] != [changed]:
        raise ValueError("Construct grouped replacement from a single differing record")
    indices = [i for i in range(size) if i != changed]
    random.Random(f"non-top-1-privacy-transfer/repeat/{seed}/{changed}").shuffle(indices)
    slots = sorted([changed]+indices[:frequency-1])
    prepared = {side:[rows[changed] if i in slots else r for i,r in enumerate(rows)]
                for side,rows in worlds.items()}
    if [i for i in range(size) if prepared["plus"][i] != prepared["minus"][i]] != slots:
        raise RuntimeError("Incorrect grouped intervention")
    return prepared, slots


def fit(args):
    if not math.isfinite(args.lr) or args.lr <= 0 or args.micro_batch < 1 or args.batch_size < 1:
        raise ValueError("Positive learning rate and batch sizes required")
    path = args.pair_dir.resolve()
    dest = args.out / path.name / "teachers"
    if dest.exists():
        raise FileExistsError(f"Refusing to replace paired artifacts: {dest}")
    tok = tokenizer(args.teacher)
    worlds, changed = checked_worlds(path, tok, args.max_length)
    pair_manifest = path.parent.parent / "manifests" / "manifest.jsonl"
    binding = {}
    if pair_manifest.is_file():
        rows = [json.loads(s) for s in pair_manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
        found = [r for r in rows if r["pair_id"] == path.name]
        if len(found) != 1:
            raise ValueError("Missing or ambiguous prepared pair")
        row = found[0]
        if (row["tokenizer"] != vocabulary_digest(tok) or row["changed_row"] != changed
                or any(row[w+"_sha256"] != sha256(path / (w+".jsonl")) for w in worlds)):
            raise ValueError("Teacher input changed after preparation; check tokens and pair digests")
        binding = {k: row[k] for k in ("record_id", "positions", "public_sha256", "split", "smoke_only")}
    worlds, slots = grouped_worlds(worlds, changed, args.frequency, args.seed)
    if args.frequency > 1:
        if not binding:
            raise ValueError("Grouped training requires an original pair manifest")
        binding.update(frequency=args.frequency, changed_slots=slots)
    order = list(range(len(worlds["plus"])))
    random.Random(args.seed).shuffle(order)
    initial = checkpoint_digest(args.teacher)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "teachers"
        for world, data in worlds.items():
            start = monotonic()
            reseed(args.seed)
            model = load_lm(args.teacher, tok, args.device, frozen=False)
            check_window(model, args.max_length)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
            reseed(args.seed)
            steps = positions = 0
            with measure(args.device, args.profile) as resources:
                for chunk in groups(order, args.batch_size):
                    total = sum(len(data[i])-1 for i in chunk)
                    optimizer.zero_grad(set_to_none=True)
                    for ids in groups(chunk, args.micro_batch):
                        b = pad([data[i] for i in ids], args.device)
                        loss = cross_entropy(b.logits(model, len(tok)), b.labels, reduction="sum") / total
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Invalid teacher loss")
                        loss.backward()
                    optimizer.step()
                    positions += total
                    steps += 1
            folder = stage / world
            model.save_pretrained(folder, safe_serialization=True)
            tok.save_pretrained(folder)
            save_metadata(folder, dict(
                kind="teacher", pair_id=path.name, world=world, changed_index=changed, binding=binding,
                initial_sha256=initial, vocab_sha256=vocabulary_digest(tok),
                data_sha256=sha256(path / (world + ".jsonl")),
                model_sha256=checkpoint_digest(folder), records=len(order), steps=steps,
                positions=positions, resources=resources, seconds=monotonic()-start, settings=vars(args)
            ))
            del optimizer, model, loss
        stage.rename(dest)
    return dest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair-dir", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--frequency", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-length", type=int, default=512)
    return p


def main():
    print(fit(parser().parse_args()))
