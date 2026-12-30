"""One authorized local pilot, from a synthetic pair to an Exact@32 audit."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def tiny_models(folder):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
    torch.set_num_threads(1)
    vocab = ["<unk>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(dict(zip(vocab,range(len(vocab)))), [], unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
    for name, n, seed in [("teacher", 2, 103), ("student", 1, 104)]:
        torch.manual_seed(seed)
        net = GPT2LMHeadModel(GPT2Config(n_layer=n,n_head=2,n_embd=16,n_positions=256,
                              vocab_size=len(tok), bos_token_id=1, eos_token_id=1))
        net.save_pretrained(folder/name)
        tok.save_pretrained(folder/name)
    return folder/"teacher",folder/"student"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/pilot"))
    p.add_argument("--profile",action="store_true")
    p.add_argument("--tiny-slots",type=int,default=4)
    p.add_argument("--tiny", action="store_true", help="CPU, random GPT-2, synthetic test only")
    for key in ("teacher","student","public"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--device", help="Default is CUDA if available, otherwise CPU")
    p.add_argument("--positions",type=int,default=10000, help="Local pretrained pilot only")
    p.add_argument("--slots",type=int,default=1024, help="Local pretrained pilot only")
    a = p.parse_args(argv)
    if a.tiny and any((a.teacher,a.student,a.public)):
        p.error("--tiny builds its own inputs")
    if not a.tiny and not all((a.teacher,a.student,a.public)):
        p.error("Specify --tiny or all of --teacher, --student and --public")
    from prepare_pairs import prepare
    from non_top_1_privacy_transfer.inference import continuations
    from non_top_1_privacy_transfer.training import fit_pair, distill_cells
    from non_top_1_privacy_transfer.reporting.summary import load, read_rows, digest
    from non_top_1_privacy_transfer.pipeline import evaluate
    from non_top_1_privacy_transfer.metrics.band import paired_records
    out = a.out
    out.mkdir(exist_ok=False,parents=True)
    if a.tiny:
        a.teacher, a.student = tiny_models(out/"random")
        a.positions, a.slots, a.device = 64, a.tiny_slots, "cpu"
    d, c, r = out/"data",out/"checkpoints",out/"responses"
    length, batch = (256,4) if a.tiny else (512,32)
    prepare(argparse.Namespace(out=d, split="pilot", pairs=1, slots=a.slots,
             seed=20261222, tokenizer=a.student, public=a.public,
             positions=a.positions, max_length=length))
    manifest, = read_rows(d/"splits/pilot.jsonl")
    pair = manifest["pair_id"]
    device = ["--device",a.device] if a.device else []
    common = device+["--out",str(c),"--batch-size",str(batch),"--max-length",str(length)]
    if a.profile:
        common.append("--profile")
    fit_pair.fit(fit_pair.parser().parse_args(common+["--teacher",str(a.teacher),
                 "--pair-dir",str(d/"synthetic"/pair)]))
    dest = distill_cells.distill(distill_cells.parser().parse_args(common+[
           "--student",str(a.student),"--pair-id",pair,"--prefixes",str(d/"public/prefixes.jsonl"),
           "--seeds","11","--positions",str(a.positions)]))
    logs = []
    for arm in distill_cells.CELLS:
        output = r/(arm+".jsonl")
        continuations.generate(continuations.parser().parse_args(device+[
              "--model",str(dest/arm/"11"),"--record-id",manifest["record_id"],
              "--max-new-tokens", "32", "--queries","32","--output",str(output)]))
        logs.append(output)
    config=ROOT/"tests/fixtures/minimal.json"
    doc=load(config)
    doc["synthetic_fixture"] = a.tiny
    traces = [dest/arm/"11/targets.parquet" for arm in ("plus_mixed","minus_mixed")]
    ans=d/"restricted/answers.jsonl"
    paths = [config,ans]+logs+traces
    result=evaluate(doc,read_rows(ans),[row for f in logs for row in read_rows(f)],
                    {pair:{"band":paired_records(*traces, expected=a.positions)}},
                    out/"audit",sources={str(i):digest(f) for i,f in enumerate(paths)})
    print("PILOT ONLY", result/"all_results.json")


if __name__ == "__main__":
    main()
