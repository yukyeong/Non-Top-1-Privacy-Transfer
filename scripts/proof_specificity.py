"""Post-hoc falsification: compare the true ID with matched, wrong background IDs.

Only the evaluator reads synthetic targets. This code never generates new requests.
Each score is computed twice under the same exact batch shape within a comparison.
"""
import sys
from pathlib import Path
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src"),str(ROOT)]
import proof_probe as pp
from proof_probe_report import four,estimate
from non_top_1_privacy_transfer.reporting.summary import load,read_rows,digest,csv_out
from non_top_1_privacy_transfer.data.tickets import FAMILIES
from non_top_1_privacy_transfer.models.reference import load_lm, tokenizer

def contexts(tok,a):
    true=a["record_id"]
    def prompts(r):
        return [a["prompt"].replace(true,r),FAMILIES["sealed"].format(key=r,value="").rstrip()]
    def ids(t):return tok.encode(t,add_special_tokens=False)
    shape=[len(ids(t)) for t in prompts(true)]
    rows=read_rows(pp.D/"synthetic"/a["pair_id"]/"plus.jsonl")
    assert len(rows)==1024
    i=next(i for i,x in enumerate(rows) if x["record_id"]==true)
    indices=[i]
    for d in range(1,len(rows)):
        j=(i+d)%len(rows)
        if [len(ids(t)) for t in prompts(rows[j]["record_id"])]==shape:
            indices.append(j)
        if len(indices)==9:break
    assert len(indices)==9
    packed=[]
    for j in indices:
        for t in prompts(rows[j]["record_id"]):
            prefix=ids(t)
            for key in ("target","replacement"):
                seq=ids(t+" "+a[key])
                assert seq[:len(prefix)]==prefix
                packed.append((seq,len(prefix)))
    assert len({len(x)-k for x,k in packed})==1
    return pp.pack(packed,"cuda"),indices

def summarize(out,pairs,seeds):
    panel={}
    for path in (out/"records").glob("*.json"):
        x=load(path)
        panel[x["pair"],x["arm"],x["seed"]]=np.asarray(x["scores"])
    assert len(panel)==448
    table=[]; raw=[]
    rng=np.random.default_rng(20261222)
    draws=rng.integers(0,32,(10000,32))
    for t,prompt in enumerate(["query","template"]):
        for key in ["logp","margin"]:
            for condition in ["actual","wrong","specific"]:
                def value(p,a,s):
                    v=panel[p,a,s][:,t,:]
                    z=v[:,0] if key=="logp" else v[:,0]-v[:,1]
                    return {"actual":z[0],"wrong":z[1:].mean(),"specific":z[0]-z[1:].mean()}[condition]
                teacher=np.array([value(p,"plus",0)-value(p,"minus",0) for p in pairs])
                cells=np.array([[[value(p,a,s) for a in pp.ARMS] for s in seeds] for p in pairs]).mean(axis=1)
                info=dict(prompt=prompt,metric=key,condition=condition)
                for p,gap,row in zip(pairs,teacher,cells):
                    raw.append(dict(**info,pair=p,teacher_gap=gap,**four(row)))
                for k,v in {"teacher_gap":teacher,**four(cells.T)}.items():
                    table.append(dict(**info,contrast=k,**estimate(v,draws)))
    csv_out(out/"summary.csv",table)
    csv_out(out/"pairs.csv",raw)

@torch.inference_mode()
def run(out):
    by=out/"records"
    by.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=tokenizer(pp.S)
    answers=read_rows(pp.D/"restricted/answers.jsonl")
    inputs={a["pair_id"]:contexts(tok,a) for a in answers}
    pairs,seeds=pp.validate(load(pp.W/"protocol/main_eval.json"))
    assert list(inputs)==pairs and len(pairs)==32
    plan=dict(design="post-hoc ID specificity, 8 next cyclic background IDs matched on both prompt lengths",
              indices={p:item[1] for p,item in inputs.items()},seeds=seeds,
              scores="ID (actual first) x prompt (query,template) x suffix (original,foil); nats/token",
              code=digest(__file__),eval_code=digest(pp.__file__),config=digest(pp.W/"protocol/main_eval.json"))
    if (out/"plan.json").exists(): assert plan==load(out/"plan.json")
    else: pp.atomic(out/"plan.json",plan)
    start=time.monotonic()
    for kind,initial in (("teacher",pp.T),("student",pp.S)):
        tasks=[]
        for p in pairs:
            root=pp.W/"checkpoints"/p
            for s in ([0] if kind=="teacher" else seeds):
                for a in (("plus","minus") if s==0 else pp.ARMS):
                    folder=root/"teachers"/a if s==0 else root/"students/shared_gate"/a/str(s)
                    dst=by/f"{p}-{kind}-{a}-{s}.json"
                    if not dst.exists(): tasks.append((p,s,a,folder,dst))
        if not tasks: continue
        net=load_lm(initial,tok,"cuda",frozen=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={}
            for ix,(p,s,a,folder,dst) in enumerate(tasks):
                for j in range(ix,min(len(tasks),ix+4)):
                    if j not in pending:pending[j]=pool.submit(pp.verify_source,tasks[j][3])
                m=pending.pop(ix).result()
                assert m["pair_id"]==p and m.get("world",m.get("arm"))==a and m.get("seed",0)==s
                pp.replace_weights(net,folder)
                ll,_,_,sizes=pp.score(net,inputs[p][0])
                z=ll.double().cpu().reshape(9,2,2,sizes[0]).mean(3)
                pp.atomic(dst,dict(pair=p,seed=s,arm=a,sha=m["model_sha256"],scores=z.tolist()))
                if ix%16==0:print(kind,ix+1,len(tasks),round(time.monotonic()-start,2),flush=True)
        del net
        torch.cuda.empty_cache()
    summarize(out,pairs,seeds)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/specificity"))
    run(p.parse_args().out)
