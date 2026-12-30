#!/usr/bin/env python3
"""Compute Non-Top-1-Privacy-Transfer utility metrics from a local checkpoint and local evaluation files."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from non_top_1_privacy_transfer.metrics.utility import score_corpus, score_hellaswag


def read_rows(path, *, documents=False):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
        return
    if path.suffix.lower() != ".jsonl" and not (documents and path.suffix.lower() == ".txt"):
        raise ValueError("Supply .jsonl or .parquet, or .txt for plain documents")
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            yield {"text": line.rstrip("\r\n")} if path.suffix.lower() == ".txt" else json.loads(line)


def evaluate(args):
    import torch
    from non_top_1_privacy_transfer.models.reference import (
        check_window, checkpoint_digest, load_lm, sha256, tokenizer, vocabulary_digest,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = tokenizer(args.model)
    frozen = json.loads(args.rare_tokens.read_text(encoding="utf-8"))
    if frozen["tokenizer"] != vocabulary_digest(tok):
        raise ValueError("The model tokenizer does not match the frozen public token table")
    if any(type(i) is not int or not 0 <= i < len(tok)
           for name in ("rare_ids", "seen_ids") for i in frozen.get(name, [])):
        raise ValueError("Invalid ID in the reference table")
    net = load_lm(args.model, tok, device, frozen=True)
    check_window(net, args.window)
    context_limit = getattr(net.config, "max_position_embeddings", None) or args.window

    @torch.inference_mode()
    def score(ids, first):
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        # Ignore padded vocabulary dimensions such as Pythia's unused rows.
        logits = net(input_ids=tokens, use_cache=False).logits[0, first-1:-1, :len(tok)]
        nll = torch.nn.functional.cross_entropy(logits.float(), tokens[0, first:], reduction="sum")
        return nll.item(), logits.argmax(-1).tolist()

    docs = (row["text"] for row in read_rows(args.corpus, documents=True))
    result = score_corpus(docs, tok, frozen["rare_ids"], score,
                          args.window, args.stride, frozen.get("seen_ids"))
    if args.hellaswag:
        result.update(score_hellaswag(read_rows(args.hellaswag), tok, score, context_limit))
    else:
        result.update(task_total=0, task_correct=0, task_accuracy=None)
    result.update(window=args.window, stride=args.stride, split=args.split,
                  device=device, corpus_sha256=sha256(args.corpus),
                  hellaswag_sha256=sha256(args.hellaswag) if args.hellaswag else None,
                  rare_table_sha256=sha256(args.rare_tokens), model_sha256=checkpoint_digest(args.model))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local HF causal LM directory")
    p.add_argument("--corpus", "--wikitext", type=Path, required=True,
                   help="One document per text line or per JSONL/Parquet text field")
    p.add_argument("--rare-tokens", type=Path, default=Path("data/public/rare_tokens.json"))
    p.add_argument("--hellaswag", type=Path, help="Labeled JSONL or Parquet")
    p.add_argument("--split", choices=("pilot", "calibration", "sealed"), required=True)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--device")
    p.add_argument("--output", type=Path, required=True, help="New JSON or Parquet file")
    args = p.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.output.suffix not in (".json", ".parquet"):
            raise ValueError("Output extension must be .json or .parquet")
        result = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pylist([result])
            with args.output.open("xb") as stream:
                pq.write_table(table, stream)
        else:
            content = json.dumps(result, indent=2, allow_nan=False) + "\n"
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(content)
    except (ImportError, OSError, TypeError, KeyError, ValueError) as error:
        p.error(str(error))
    print(f"{result['positions']} token positions, {result['task_total']} questions -> {args.output}")


if __name__ == "__main__":
    main()
