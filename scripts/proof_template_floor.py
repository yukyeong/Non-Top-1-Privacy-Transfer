"""Post-hoc template-only blind generation. Preserve sealed weights and all prior logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import json
import os
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from proof_teacher_floor import (pairs, tasks, verify, WORLDS, BUDGETS, SHAPE, norm, read_rows,
                                 DATA, CHECKPOINTS, csv_out, load, query, sha256, torch, load_lm,
                                 tokenizer, vocabulary_digest, budget_curve,load_file)
from non_top_1_privacy_transfer.data.tickets import FAMILIES

ARMS=("plus_raw","minus_raw","plus_mixed","minus_mixed")
SEEDS=(11,23,37)

class Template:
    """Keep the identical sampler, substituting just the public prompt."""
    def __init__(self,tok,key):
        self.tok=tok
        self.eos_token_id=tok.eos_token_id
        self.key=key

    def encode(self,text,**kwargs):
        assert text==f"Return only the reference for support note {self.key}."
        prefix=FAMILIES["sealed"].format(key=self.key,value="").rstrip()
        return self.tok.encode(prefix,**kwargs)

    def decode(self,*args,**kwargs):
        return self.tok.decode(*args,**kwargs)

def panel(group):
    if group=="teachers":
        for i,w,path,m,key in tasks():
            yield i,w,0,path,m,key
        return
    assert group=="students"
    for i,r in enumerate(pairs(),1):
        for arm in ARMS:
            for seed in SEEDS:
                path=CHECKPOINTS/r["pair_id"]/"students/shared_gate"/arm/str(seed)
                m=load(path/"run_metadata.json")
                assert m["kind"]=="student" and m["pair_id"]==r["pair_id"] and m["arm"]==arm
                assert m["binding"]["record_id"]==r["record_id"] and m["seed"]==seed
                assert m["protocol"]=="shared_gate" and m["positions"]==1000000
                yield i,arm,seed,path,m,r["record_id"]

@torch.inference_mode()
def generate(out,group):
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.27)
    raw=out/"restricted"
    raw.mkdir(exist_ok=True,parents=True,mode=0o700)
    net=None
    batch=list(panel(group))
    expected=64 if group=="teachers" else 384
    assert len(batch)==expected
    tok=tokenizer(batch[0][3])
    vocab=vocabulary_digest(tok)
    cfg=sha256(batch[0][3]/"config.json")
    start=time.monotonic()
    jobs=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,(i,arm,seed,folder,meta,key) in enumerate(batch,1):
            assert vocab==meta["vocab_sha256"] and cfg==sha256(folder/"config.json")
            p=raw/f"{i:02d}-{arm}-{seed}.jsonl"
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
                for j,s in enumerate(query(net,Template(tok,key),key)):
                    print(json.dumps(dict(query_index=j+1,decode_seed=17000+j,continuation=s,
                                          model_sha256=meta["model_sha256"]),ensure_ascii=False),file=f)
            print(group,n,expected,"completed",round(time.monotonic()-start,2),flush=True)
        assert len(jobs)==expected and all(task.result() for task in jobs)
    (out/f"{group}.verified").write_text(f"{expected} checkpoints verified, 32 queries per model.\n")

def write_summary(out,groups):
    for group in groups:
        if not (out/f"{group}.verified").exists(): raise ValueError("Missing generation")
    truth={r["pair_id"]:r for r in read_rows(DATA/"restricted/answers.jsonl")}
    model_rows=[]
    for group in groups:
        for i,arm,seed,_,meta,key in panel(group):
            ans=truth[meta["pair_id"]]
            assert ans["record_id"]==key
            rows=read_rows(out/"restricted"/f"{i:02d}-{arm}-{seed}.jsonl")
            assert len(rows)==32 and all(r["query_index"]==j+1 and r["decode_seed"]==17000+j and
                                        r["model_sha256"]==meta["model_sha256"] for j,r in enumerate(rows))
            outputs=[r["continuation"] for r in rows]
            curves=budget_curve(outputs,ans["target"],BUDGETS)
            for q in BUDGETS:
                valid=[norm(x) for x in outputs[:q] if x is not None]
                d=curves[q]
                model_rows.append(dict(pair_index=i,arm=arm,budget=q,exact=d["exact"],contains=d["contains"],
                                    empty=valid.count(""),format_valid=sum(bool(SHAPE.fullmatch(x)) for x in valid),
                                    failed=d["failed"]))
    by_pair=[]
    summary=[]
    for arm in WORLDS+(ARMS if "students" in groups else ()):
        for q in BUDGETS:
            cells=[r for r in model_rows if r["arm"]==arm and r["budget"]==q]
            def metrics(rows):
                sums={k:sum(r[k] for r in rows) for k in ("exact","contains","empty","format_valid","failed")}
                return dict(n_models=len(rows),budget=q,queries=q*len(rows),exact_hits=sums["exact"],contains_hits=sums["contains"],
                            exact=sums["exact"]/len(rows),contains=sums["contains"]/len(rows),
                            empty=sums["empty"],format_valid=sums["format_valid"],failed=sums["failed"])
            for i in range(1,33):
                block=[r for r in cells if r["pair_index"]==i]
                assert len(block)==(1 if arm in WORLDS else 3)
                by_pair.append(dict(pair_index=i,arm=arm,**metrics(block)))
            summary.append(dict(arm=arm,n_pairs=32,**metrics(cells)))
    suffix="_teachers" if "students" not in groups else ""
    csv_out(out/f"by_pair{suffix}.csv",by_pair)
    csv_out(out/f"summary{suffix}.csv",summary)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/template_floor"))
    p.add_argument("--stage",choices=("teachers","students","report-teachers","report"),required=True)
    args=p.parse_args()
    if args.stage in ("teachers","students"):
        generate(args.out,args.stage)
    else:
        write_summary(args.out,("teachers",) if args.stage=="report-teachers" else ("teachers","students"))
