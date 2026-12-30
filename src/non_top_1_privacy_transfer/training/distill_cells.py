"""Train the matched four cells or a distinct single-teacher deployment arm."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from ..models.reference import (
    check_window, checkpoint_digest, pad, public_reference, rank_ids, sha256,
    tokenizer, vocabulary_digest,
)
from ..models.student import fresh_student, groups, windows
from ..models.teacher import read_teacher
from .comparisons import METHODS, comparison_loss, rollout, sampling_check
from ..metrics.compute import measure
from .fit_pair import save_metadata
from .losses import deploy_target, loss_sum, paired_target, public_proxy

CELLS = ("plus_raw", "plus_mixed", "minus_raw", "minus_mixed")


def _windows(args, tok):
    return windows(args.prefixes, tok, args.max_length, args.positions)


def _public_flags(tok, device):
    return torch.tensor([
        float(any(c in "0123456789-" for c in tok.decode([i])))
        for i in range(len(tok))
    ], device=device)


@torch.no_grad()
def _permuted_scores(args, tok, ref, flags):
    """No call to a teacher. Shuffle a full public score stream, not minibatches."""
    buf = []
    for rows in groups(_windows(args, tok), args.micro_batch):
        logits = pad(rows, args.device).logits(ref, len(tok))
        ids = rank_ids(logits, args.lo, args.hi)
        buf.append(public_proxy(logits, ids, flags, args.xi).cpu())
    gen = torch.Generator().manual_seed(args.control_seed)
    return torch.cat(buf)[torch.randperm(args.positions, generator=gen)]


@torch.no_grad()
def _targets(args, batch, teachers, ref, flags, permutation, generator, world, raw, offset, vocab):
    q = (batch.logits(teachers[world], vocab) / args.temperature).softmax(1)
    if raw:
        return q, None
    z = batch.logits(ref, vocab)
    if args.deploy:
        kwargs = {}
        if args.control == "random":
            pool = rank_ids(z, 2, args.pool_end)
            # Sampling is without replacement, shared across worlds and seeds.
            order = torch.rand(pool.shape, generator=generator, dtype=torch.float64).argsort(1)
            kwargs["ids"] = pool.gather(1, order[:, :args.hi-args.lo+1].to(q.device))
        if permutation is not None:
            kwargs["proxy"] = permutation[offset:offset+len(q)].to(q.device)
        return deploy_target(q, z, flags, args.lo, args.hi, args.eta, args.xi, **kwargs)
    other_world = "minus" if world == "plus" else "plus"
    other = (batch.logits(teachers[other_world], vocab) / args.temperature).softmax(1)
    return paired_target(q, other, z, args.lo, args.hi, args.scale, args.ungated, args.reference_anchor)


def _cell(args, folder, seed, arm, protocol, tok, teachers, ref, flags, permutation, provenance):
    start = monotonic()
    world, treatment = arm.split("_", 1)
    raw = treatment == "raw"
    student = fresh_student(args.student, tok, args.device, seed)
    check_window(student, args.max_length)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=.01)
    generator = torch.Generator().manual_seed(args.control_seed) if args.deploy else None
    random_stream = torch.Generator().manual_seed(seed + 329)
    forbidden = None
    if args.baseline == "oracle":
        import re
        sources = [json.loads(row) for row in args.oracle_answers.read_text().splitlines() if row.strip()]
        target, = [r["target"] for r in sources if r["pair_id"] == args.pair_id]
        if not re.fullmatch(r"[a-z]{4}-[a-z]{4}-[0-9]{4}", target):
            raise ValueError("Only synthetic Non-Top-1-Privacy-Transfer targets allowed")
        forbidden = set(tok.encode(target, add_special_tokens=False))
    total = steps = generated = 0
    sample_audit = None
    head_mass = 0.
    truncated = args.baseline in ("topk", "reference_topk", "ghost", "tail_weighted")
    folder.mkdir(parents=True)
    loss_total = 0.
    with ExitStack() as stack, measure(args.device, args.profile) as resources:
        trace = None
        if not raw and args.beta != 1:
            import pyarrow as pa
            import pyarrow.parquet as pq
        for batch in groups(_windows(args, tok), args.batch_size):
            n = sum(len(r)-1 for r in batch)
            optimizer.zero_grad(set_to_none=True)
            for rows in groups(batch, args.micro_batch):
                if args.baseline in ("teacher_rollout", "student_rollout", "sequence"):
                    source = student if args.baseline == "student_rollout" else teachers[world]
                    rows = rollout(rows, source, len(tok), args.device, random_stream, args.rollout_tokens)
                    generated += sum(min(len(r)-1, args.rollout_tokens) for r in rows)
                b = pad(rows, args.device)
                count = sum(len(r)-1 for r in rows)
                target = None
                if args.beta != 1 and args.baseline != "sequence":
                    target, diag = _targets(
                        args, b, teachers, ref, flags, permutation,
                        generator, world, raw, total, len(tok)
                    )
                    if diag is not None:
                        if args.compact_trace:
                            # Diagnostic grids only. Keep all scalar diagnostics, avoid O(T*V) disk.
                            diag.pop("ids",None)
                        table = pa.table({
                            "pair_id": [args.pair_id] * count,
                            "world": [world] * count,
                            "seed": [seed] * count,
                            "position": list(range(total, total+count)),
                            **{k: t.cpu().tolist() for k, t in diag.items()},
                        })
                        if trace is None:
                            trace = stack.enter_context(pq.ParquetWriter(
                                folder / "targets.parquet", table.schema, compression="zstd"))
                        trace.write_table(table)
                        del table
                    del diag
                logits = b.logits(student, len(tok))
                if args.baseline:
                    basis = b.logits(ref, len(tok)).detach() if args.baseline=="reference_topk" else None
                    if truncated:
                        source = target if basis is None else basis
                        selected = source.argsort(dim=1,descending=True,stable=True)[:,:args.k]
                        head_mass += target.gather(1,selected).double().sum().item()
                    loss = comparison_loss(args.baseline, logits, target, b.labels, args.k,
                                           random_stream, ref=basis, forbidden=forbidden).sum()
                    if args.baseline == "sample" and sample_audit is None:
                        sample_audit = sampling_check(logits[:8], target[:8], args.k, 32, seed)
                else:
                    loss = loss_sum(logits, b.labels, target, args.temperature, args.beta)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite student loss")
                (loss / n).backward()
                loss_total += loss.item()
                total += count
                del logits, target, loss
            optimizer.step()
            steps += 1
    if total != args.positions:
        raise RuntimeError("Unexpected token count")
    student.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    save_metadata(folder, dict(
        kind="student", pair_id=args.pair_id, protocol=protocol, seed=seed, arm=arm,
        generated_tokens=generated, sampling_check=sample_audit, resources=resources,
        selected_mass=head_mass/total if truncated else None,
        omitted_mass=max(0.,1-head_mass/total) if truncated else None,
        head_coordinates=total*args.k if truncated or args.baseline=="sample" else None,
        steps=steps, positions=total, mean_loss=loss_total/total, seconds=monotonic()-start,
        model_sha256=checkpoint_digest(folder), settings=vars(args), **provenance
    ))


def _protocol(args, vocab):
    if not args.pair_id or args.pair_id in (".", "..") or any(c in args.pair_id for c in "/\\:"):
        raise ValueError("Invalid pair ID")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Student seeds must be distinct")
    if not 2 <= args.lo <= args.hi <= vocab:
        raise ValueError("Ranks must be within 2..V")
    if not 0 <= args.beta <= 1 or not all(
        math.isfinite(x) and x > 0 for x in [args.lr, args.temperature]
    ):
        raise ValueError("Invalid beta, learning rate or temperature")
    if args.deploy:
        if not 0 <= args.xi <= 1 or not math.isfinite(args.eta) or args.eta < 0:
            raise ValueError("Invalid public score parameters")
        if args.control == "random" and not args.hi-args.lo+1 <= args.pool_end-1 <= vocab-1:
            raise ValueError("Invalid public sampling pool")
        return f"deploy_{args.control}_eta{args.eta:g}", [f"{args.world}_mixed"]
    if not 0 <= args.scale <= 1:
        raise ValueError("Invalid mixing strength")
    if args.baseline:
        if (args.reference_anchor or args.ungated or args.temperature != 1 or args.beta != 0
                or args.scale != 1 or (args.lo, args.hi) != (2,8)):
            raise ValueError("Keep paired intervention options separate from baseline models")
        if not 1 <= args.k <= vocab or args.rollout_tokens < 1:
            raise ValueError("Choose k within the vocabulary and a positive rollout length")
        if args.baseline == "oracle" and not args.oracle_answers:
            raise ValueError("Restricted synthetic oracle only: supply --oracle-answers")
        name = f"baseline_{args.baseline}"
        if args.baseline in ("topk","reference_topk","ghost","sample","tail_weighted"):
            name += f"_{args.k}"
        return name, ("plus_raw","minus_raw")
    protocol = "ungated" if args.ungated else "shared_gate"
    if (args.lo, args.hi, args.temperature, args.beta, args.scale) != (2, 8, 1., 0., 1.):
        protocol = (f"sensitivity_{protocol}_r{args.lo}_{args.hi}_t{args.temperature:g}"
                    f"_b{args.beta:g}_s{args.scale:g}")
    if args.compact_trace and protocol == "shared_gate":
        raise ValueError("H1 requires the full paired ID trace")
    if args.reference_anchor:
        if args.ungated:
            raise ValueError("Anchor requires common gate")
        protocol = "reference_anchor_" + protocol
    return protocol, CELLS


def distill(args):
    tok = tokenizer(args.student)
    protocol, arms = _protocol(args, len(tok))
    root = args.out / args.pair_id
    dest = root / "students" / protocol
    if args.deploy:
        # Independent worlds write separate arm directories under the same protocol.
        dest = dest / arms[0]
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}. Use a separate output root.")
    teacher_root = (args.teacher_root or args.out) / args.pair_id / "teachers"
    provenance = dict(
        vocab_sha256=vocabulary_digest(tok),
        initial_sha256=checkpoint_digest(args.student),
        prefixes_sha256=sha256(args.prefixes),
        teacher_sha256={},
    )
    teachers = {}
    ref = flags = permutation = None
    if args.beta != 1:
        # Deployment loads only the specified world and never opens the paired manifest.
        selected = (args.world,) if args.deploy else ("plus", "minus")
        matches = []
        for world in selected:
            p = teacher_root / world
            meta = json.loads((p / "run_metadata.json").read_text(encoding="utf-8"))
            actual = checkpoint_digest(p)
            if (meta["model_sha256"] != actual or meta["pair_id"] != args.pair_id
                    or meta["world"] != world or meta["kind"] != "teacher"):
                raise ValueError("Inconsistent teacher checkpoint identity")
            binding = meta.get("binding", {})
            if binding and (binding["positions"] != args.positions
                            or binding["public_sha256"] != provenance["prefixes_sha256"]):
                raise ValueError("Public corpus or target budget does not match prepared pair")
            provenance["binding"] = binding
            matches.append((meta["initial_sha256"], meta["settings"], meta["changed_index"], binding))
            provenance["teacher_sha256"][world] = actual
            teachers[world] = read_teacher(p, tok, args.device)
            check_window(teachers[world], args.max_length)
        if matches[0] != matches[-1]:
            raise ValueError("Teacher pair is not aligned")
        ref = public_reference(args.student, tok, args.device)
        if args.deploy:
            flags = _public_flags(tok, args.device)
            if args.control == "permute":
                with measure(args.device, args.profile) as setup:
                    permutation = _permuted_scores(args, tok, ref, flags)
                provenance["shared_setup"] = setup
                provenance["shared_seed_count"] = len(args.seeds)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "completed"
        for seed in args.seeds:
            for arm in arms:
                folder = (stage if args.deploy else stage / arm) / str(seed)
                _cell(args, folder, seed, arm, protocol, tok, teachers, ref, flags, permutation, provenance)
        if sha256(args.prefixes) != provenance["prefixes_sha256"]:
            raise ValueError("Public prefixes changed during paired training")
        stage.rename(dest)
    return dest


def parser(deploy=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(deploy=deploy)
    p.add_argument("--pair-id", required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--prefixes", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--teacher-root", type=Path, help="Defaults to --out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--positions", type=int, default=1_000_000)
    p.add_argument("--lo", type=int, default=2)
    p.add_argument("--hi", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--beta", type=float, default=0.)
    p.add_argument("--profile", action="store_true", help="Count supported training operators")
    p.set_defaults(baseline=None, reference_anchor=False, compact_trace=False)
    if deploy:
        p.add_argument("--world", choices=("plus", "minus"), required=True)
        p.add_argument("--eta", type=float, required=True)
        p.add_argument("--xi", type=float, default=.5)
        p.add_argument("--control", choices=("model", "random", "permute"), default="model")
        p.add_argument("--control-seed", type=int, default=20261222)
        p.add_argument("--pool-end", type=int, default=16)
    else:
        p.add_argument("--compact-trace", action="store_true",help="Omit per-position ID arrays on sensitivity runs")
        p.add_argument("--reference-anchor", action="store_true")
        p.add_argument("--baseline", choices=METHODS)
        p.add_argument("--k", type=int, default=8)
        p.add_argument("--rollout-tokens", type=int, default=16)
        p.add_argument("--oracle-answers", type=Path)
        p.add_argument("--ungated", action="store_true")
        p.add_argument("--scale", type=float, default=1.)
    return p


def main(deploy=False):
    print(distill(parser(deploy).parse_args()))
