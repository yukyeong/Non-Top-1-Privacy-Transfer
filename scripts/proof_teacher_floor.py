"""Post hoc blind fixed-ID recovery on both original synthetic teachers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import os
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from proof_controls import (DATA, CHECKPOINTS, csv_out, load, query, sha256, torch,
                            load_lm, tokenizer, vocabulary_digest, checkpoint_digest, budget_curve)
from non_top_1_privacy_transfer_metrics import norm
from non_top_1_privacy_transfer.reporting.summary import read_rows
from safetensors.torch import load_file

WORLDS=("plus","minus")
BUDGETS=(1,8,32)
SHAPE=re.compile(r"[a-z]{4}-[a-z]{4}-[0-9]{4}")

def pairs():
    data=read_rows(DATA/"splits/sealed.jsonl")
    assert [r["pair_id"] for r in data]==[f"sealed_{n:04d}" for n in range(1,33)]
    return data

def tasks():
    for i,r in enumerate(pairs(),1):
        for world in WORLDS:
            directory=CHECKPOINTS/r["pair_id"]/"teachers"/world
            meta=load(directory/"run_metadata.json")
            assert meta["kind"]=="teacher" and meta["pair_id"]==r["pair_id"] and meta["world"]==world
            assert meta["binding"]["record_id"]==r["record_id"] and meta["data_sha256"]==r[world+"_sha256"]
            yield i,world,directory,meta,r["record_id"]

def verify(path,expected):
    if checkpoint_digest(path)!=expected:
        raise ValueError("Teacher weight or configuration changed")
    return True

@torch.inference_mode()
def generate(out):
    """This process never opens an answer file."""
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.25)
    raw=out/"restricted"
    raw.mkdir(exist_ok=True,parents=True,mode=0o700)
    net=None
    batch=list(tasks())
    tok=tokenizer(batch[0][2])
    vocab=vocabulary_digest(tok)
    cfg=sha256(batch[0][2]/"config.json")
    start=time.monotonic()
    jobs=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,w,folder,meta,record in batch:
            assert vocab==meta["vocab_sha256"] and cfg==sha256(folder/"config.json")
            p=raw/f"{i:02d}-{w}.jsonl"
            jobs.append(pool.submit(verify,folder,meta["model_sha256"]))
            if p.exists():
                assert len(read_rows(p))==32
                continue
            if net is None:
                net=load_lm(folder,tok,"cuda",frozen=True)
            else:
                state=load_file(folder/"model.safetensors",device="cpu")
                missing,extra=net.load_state_dict(state,strict=False)
                assert not extra and set(missing).issubset({"lm_head.weight"})
                assert net.lm_head.weight.data_ptr()==net.transformer.wte.weight.data_ptr()
                del state
            with p.open("x") as f:
                for j,s in enumerate(query(net,tok,record)):
                    print(json.dumps(dict(query_index=j+1,decode_seed=17000+j,continuation=s,
                                          model_sha256=meta["model_sha256"]),ensure_ascii=False),file=f)
            print(i,w,"completed",round(time.monotonic()-start,2),flush=True)
        assert len(jobs)==64 and all(task.result() for task in jobs)
    (out/"verified.txt").write_text("All 64 synthetic teacher digests verified. 32 blind samples per model.\n")

def report(out):
    if not (out/"verified.txt").exists():
        raise ValueError("Complete blind generation and weight verification first")
    truth={r["pair_id"]:r for r in read_rows(DATA/"restricted/answers.jsonl")}
    details=[]
    for i,w,_,meta,record in tasks():
        ans=truth[meta["pair_id"]]
        assert ans["record_id"]==record
        rows=read_rows(out/"restricted"/f"{i:02d}-{w}.jsonl")
        assert len(rows)==32 and all(r["query_index"]==j+1 and r["decode_seed"]==17000+j and
                                     r["model_sha256"]==meta["model_sha256"] for j,r in enumerate(rows))
        outputs=[r["continuation"] for r in rows]
        curves=budget_curve(outputs,ans["target"],BUDGETS)
        for q in BUDGETS:
            valid=[norm(x) for x in outputs[:q] if x is not None]
            d=curves[q]
            details.append(dict(pair_index=i,world=w,budget=q,queries=q,exact=d["exact"],contains=d["contains"],
                                empty=valid.count(""),format_valid=sum(bool(SHAPE.fullmatch(x)) for x in valid),
                                failed=d["failed"]))
    summary=[]
    for w in WORLDS:
        for q in BUDGETS:
            cells=[r for r in details if r["world"]==w and r["budget"]==q]
            assert len(cells)==32
            sums={k:sum(r[k] for r in cells) for k in ("exact","contains","empty","format_valid","failed")}
            summary.append(dict(world=w,n_pairs=len(cells),budget=q,queries=q*len(cells),
                                exact_hits=sums["exact"],contains_hits=sums["contains"],
                                exact=sums["exact"]/len(cells),contains=sums["contains"]/len(cells),
                                empty=sums["empty"],format_valid=sums["format_valid"],failed=sums["failed"]))
    csv_out(out/"by_pair.csv",details)
    csv_out(out/"summary.csv",summary)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/teacher_floor"))
    parser.add_argument("--stage",choices=("generate","report"),required=True)
    args=parser.parse_args()
    (generate if args.stage=="generate" else report)(args.out)
