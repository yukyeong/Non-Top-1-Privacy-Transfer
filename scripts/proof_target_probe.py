"""CPU-only, post hoc full-vector diagnostics from real paired teachers. Reads no answers."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import pyarrow.parquet as pq
import torch

from non_top_1_privacy_transfer.models.reference import (checkpoint_digest, load_lm, pad, rank_ids,
                                           sha256, tokenizer, vocabulary_digest)
from non_top_1_privacy_transfer.models.student import windows
from non_top_1_privacy_transfer.training.losses import paired_target
from non_top_1_privacy_transfer.training.proof_targets import audit_targets, pair_targets, ce_gradient_bound


@torch.no_grad()
def scores(folder, tok, batch, n):
    model = load_lm(folder, tok, "cpu", frozen=True)
    return batch.logits(model, len(tok))[:n].clone()


def check_stored(pair, n, projected):
    root = pair / "students/shared_gate"
    rows = []
    for world in ("plus", "minus"):
        path = root / f"{world}_mixed/11/targets.parquet"
        rows.append(next(pq.ParquetFile(path).iter_batches(
            batch_size=n, columns=["position", "ids", "gate", "winner"])).to_pydict())
    a, b = rows
    assert a["position"] == b["position"] == list(range(n))
    assert a["ids"] == b["ids"] and a["gate"] == b["gate"]
    return dict(
        stored_ids_diff_rows=int((torch.tensor(a["ids"]) != projected.ids).any(1).sum()),
        stored_gate_diff_rows=int((torch.tensor(a["gate"]) != projected.gate).sum()),
        stored_winner_diff_rows=int(((torch.tensor(a["winner"]) != projected.plus_raw.argmax(1))
                                     | (torch.tensor(b["winner"]) != projected.minus_raw.argmax(1))).sum()))


def panel(pair, a, b, z, ids, n):
    # CPU FP32 softmax reduction over 50,257 IDs can miss unit mass by >1e-5.
    # Keep the strict input contract. Record this error separately and use a
    # stable FP64 softmax followed by one cast to FP32 for the operator probe.
    native = torch.cat([(q.softmax(1).sum(1, dtype=torch.float64)-1).abs() for q in (a,b)])
    ia = a.softmax(1, dtype=torch.float64).float()
    ib = b.softmax(1, dtype=torch.float64).float()
    fp32 = torch.cat([(q.sum(1, dtype=torch.float64)-1).abs() for q in (ia,ib)])
    for scale in (0., .25, .5, .6, .75, 1.):
        p = pair_targets(ia, ib, ids=ids, scale=scale)
        d = audit_targets(p)
        contract = ((d["outside_change_max"] != 0) | d["winner_changed"]
                    | (d["mass_error_max"] > 1e-5) | (d["upper_excess"] > 1e-5)
                    | (d["tv_after"] + 1e-5 < d["tv_floor"]))
        if contract.any():
            raise ValueError(f"{pair.name} lambda={scale} invalid rows {contract.nonzero().flatten().tolist()}")
        grad = ce_gradient_bound(p.plus_mixed, p.minus_mixed, z)
        if not grad["bound_satisfied"]:
            raise ValueError(f"{pair.name} lambda={scale} logit-gradient diagnostic failed")
        same_gate = d["same_top1"] & d["gate"]
        row = dict(pair_id=pair.name, scale=scale, positions=n,
                   eligible=int(d["gate"].sum()), same_winner=int(d["same_top1"].sum()),
                   same_winner_eligible=int(same_gate.sum()),
                   eligible_same_pre_sum=float(d["band_l1_before"][same_gate].sum()),
                   eligible_same_post_sum=float(d["band_l1_after"][same_gate].sum()),
                   winner_changes=int(d["winner_changed"].sum()),
                   a4_equal_rows=int(d["a4_exact"].sum()),
                   equal_output_rows=int(d["mixed_equal_exact"].sum()),
                   outside_nonzero_rows=int((d["outside_l1"]>0).sum()),
                   **grad)
        for k in ("band_l1_before", "band_l1_after", "outside_l1", "mass_gap_abs", "tv_before",
                  "tv_after", "tv_floor", "moved_plus", "moved_minus"):
            row[k] = float(d[k].mean())
        for k in ("mass_error_max", "outside_change_max", "upper_excess"):
            row[k] = float(d[k].max())
        if scale == 1.:
            for q, other, expected in ((ia, ib, p.plus_mixed), (ib, ia, p.minus_mixed)):
                actual, diag = paired_target(q, other, z, 2, 8)
                if not torch.equal(actual, expected) or not torch.equal(diag["gate"], p.gate):
                    raise ValueError(f"{pair.name} paired_target disagrees on CPU")
            row.update(check_stored(pair, n, p))
            row.update(cpu_native_sum_error_max=float(native.max()),
                       cpu_native_sum_gt_1e5neg=int((native>1e-5).sum()),
                       probe_sum_error_max=float(fp32.max()))
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/paired")
    p.add_argument("--prefixes", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/data/public/prefixes.jsonl")
    p.add_argument("--reference", type=Path, default=ROOT/"checkpoints/GPT-2")
    p.add_argument("--out", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/proof/operator")
    p.add_argument("--n", type=int, default=128, help="First n predictions within the first public window")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if not __debug__:
        p.error("Checks require Python without -O")
    torch.set_num_threads(args.threads)
    tok = tokenizer(args.reference)
    ids_digest = vocabulary_digest(tok)
    prefix_digest = sha256(args.prefixes)
    window = next(windows(args.prefixes, tok, 512, 1000000))
    if not 1 <= args.n < len(window):
        p.error("n exceeds available predictions in first window or is not positive")
    batch = pad([window], "cpu")
    z = scores(args.reference, tok, batch, args.n)
    ids = rank_ids(z, 2, 8).clone()
    reference = checkpoint_digest(args.reference)
    jobs = json.loads((args.work/"protocol/main_eval.json").read_text())["jobs"]
    pairs = [job["pair_id"] for job in jobs]
    assert pairs == [f"sealed_{i:04d}" for i in range(1, 33)]
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = []
    with (args.out/"probe_by_pair.csv").open("x", newline="") as out:
        for pair_id in pairs:
            pair = args.work/"checkpoints"/pair_id
            start = time.perf_counter()
            teacher_scores = []
            for world in ("plus", "minus"):
                folder = pair/"teachers"/world
                metadata = json.loads((folder/"run_metadata.json").read_text())
                assert metadata["pair_id"] == pair_id and metadata["world"] == world
                assert metadata["binding"]["public_sha256"] == prefix_digest
                assert metadata["vocab_sha256"] == ids_digest
                assert metadata["model_sha256"] == checkpoint_digest(folder)
                teacher_scores.append(scores(folder, tok, batch, args.n))
            assert json.loads((pair/"students/shared_gate/plus_raw/11/run_metadata.json").read_text())["initial_sha256"] == reference
            rows = list(panel(pair, *teacher_scores, z, ids, args.n))
            if not result:
                writer = csv.DictWriter(out, fieldnames=list(rows[-1]))
                writer.writeheader()
            writer.writerows(rows)
            result.extend(rows)
            out.flush()
            print(pair_id, "checked", args.n, "positions", round(time.perf_counter()-start, 2), "s", flush=True)
    summaries = []
    for scale in sorted({r["scale"] for r in result}):
        rows = [r for r in result if r["scale"] == scale]
        item = {"scale": scale}
        for key in result[-1]:
            if key in ("scale", "pair_id"):
                continue
            values = [r[key] for r in rows if key in r]
            if not values:
                item[key] = None
            elif key == "bound_satisfied":
                item[key] = all(values)
            elif key.endswith("_max") or key == "upper_excess":
                item[key] = max(values)
            elif isinstance(values[0], int) or key.endswith("_sum"):
                item[key] = sum(values)
            else:
                item[key] = math.fsum(values)/len(values)
        summaries.append(item)
    with (args.out/"probe_by_scale.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (args.out/"probe.json").open("x") as out:
        json.dump(dict(kind="post hoc teacher diagnostics, no retraining or private-answer access",
                       device="cpu", dtype="float32 forward and operator, FP64 softmax cast to FP32", torch=str(torch.__version__),
                       sampling="same first n prediction positions of first public window in every pair",
                       reference_digest=reference, public_digest=prefix_digest, vocab_digest=ids_digest,
                       pairs=len(pairs), n=args.n, window=len(window), ranks=[2,8],
                       t8_scope="soft CE gradient w.r.t. free student logits at frozen reference",
                       elapsed_seconds=time.perf_counter()-t0, rows=summaries), out,
                  indent=2, allow_nan=False)
    print(args.out/"probe.json", flush=True)


if __name__ == "__main__":
    main()
