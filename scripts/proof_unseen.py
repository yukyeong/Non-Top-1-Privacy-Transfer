"""Post-hoc FP64 paired diagnostic for near and unseen identifiers. No text generation."""
from pathlib import Path
import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src"),str(ROOT)]
import proof_probe as pp
import proof_specificity as sp
from non_top_1_privacy_transfer.reporting.summary import load,read_rows,digest,csv_out
from non_top_1_privacy_transfer.data.tickets import FAMILIES
from non_top_1_privacy_transfer.models.reference import load_lm,tokenizer


def paired_inputs(tok,a):
    # Reuse the exact 8 matched controls in the original FP32 diagnostic.
    near,idx=sp.contexts(tok,a)
    r=a["record_id"]
    texts=lambda rid:[a["prompt"].replace(r,rid),FAMILIES["sealed"].format(key=rid,value="").rstrip()]
    encode=lambda t:tok.encode(t,add_special_tokens=False)
    ref=list(map(encode,texts(r)))
    shape=[len(v) for v in ref]
    rng=random.Random("Non-Top-1-Privacy-Transfer/unseen/"+a["pair_id"])
    chosen=[]
    distances=[]
    for _ in range(20000):
        # All simulated training IDs have pair index <=32, and slot <1024.
        candidate=f"SYN-sealed_{rng.randrange(1000,10000):04d}-{rng.randrange(10000,100000):05d}"
        ids=[encode(t) for t in texts(candidate)]
        if list(map(len,ids))!=shape or candidate in chosen:continue
        d=min(sum(x!=y for x,y in zip(u,v)) for u,v in zip(ref,ids))
        if d<3:continue
        chosen.append(candidate)
        distances.append(d)
        if len(chosen)==8:break
    assert len(chosen)==8
    packed=[]
    for key in chosen:
        for t in texts(key):
            ids=encode(t)
            for k in ("target","replacement"):
                seq=encode(t+" "+a[k])
                assert seq[:len(ids)]==ids
                packed.append((seq,len(ids)))
    far=pp.pack(packed,"cuda")
    assert len(set(near[-1]+far[-1]))==1 and near[0].shape[1]==far[0].shape[1]
    x,i,j,t=[torch.cat((near[k],far[k]+(36 if k==1 else 0))) for k in range(4)]
    return (x,i,j,t,near[-1]+far[-1]),distances


@torch.inference_mode()
def run(out):
    for k in ("near","unseen"):(out/k/"records").mkdir(parents=True,exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.46)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    tok=tokenizer(pp.S)
    answers=read_rows(pp.D/"restricted/answers.jsonl")
    pairs,seeds=pp.validate(load(pp.W/"protocol/main_eval.json"))
    inputs={a["pair_id"]:paired_inputs(tok,a) for a in answers}
    assert list(inputs)==pairs and len(pairs)==32
    plan=dict(design="8 nearby and 8 unseen controls; matched lengths, unseen changes >=3 tokens in both prompts; FP64",
              code=[digest(x) for x in (__file__,pp.__file__,sp.__file__)],seeds=seeds,
              config=digest(pp.W/"protocol/main_eval.json"))
    if (out/"plan.json").exists():assert plan==load(out/"plan.json")
    else:pp.atomic(out/"plan.json",plan)
    csv_out(out/"distances.csv",[dict(pair=p,index=j+1,min_changes=d) for p in pairs for j,d in enumerate(inputs[p][1])])
    start=time.monotonic()
    for kind,initial in (("teacher",pp.T),("student",pp.S)):
        tasks=[]
        for p in pairs:
            root=pp.W/"checkpoints"/p
            for s in ([0] if kind=="teacher" else seeds):
                for a in (("plus","minus") if s==0 else pp.ARMS):
                    folder=root/"teachers"/a if s==0 else root/"students/shared_gate"/a/str(s)
                    name=f"{p}-{kind}-{a}-{s}.json"
                    dst=[out/k/"records"/name for k in ("near","unseen")]
                    if not all(x.exists() for x in dst):tasks.append((p,s,a,folder,dst))
        if not tasks:continue
        net=load_lm(initial,tok,"cuda",frozen=True).double()
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={}
            for ix,(p,s,a,folder,dst) in enumerate(tasks):
                for j in range(ix,min(len(tasks),ix+4)):
                    if j not in pending:pending[j]=pool.submit(pp.verify_source,tasks[j][3])
                m=pending.pop(ix).result()
                assert m["pair_id"]==p and m.get("world",m.get("arm"))==a and m.get("seed",0)==s
                pp.replace_weights(net,folder)
                x,i,j,t,lens=inputs[p][0]
                hidden=net.transformer(input_ids=x,use_cache=False).last_hidden_state[i,j]
                logits=net.lm_head(hidden)
                assert logits.dtype==torch.float64
                ll=-torch.nn.functional.cross_entropy(logits,t,reduction="none")
                scores=ll.cpu().reshape(17,2,2,lens[0]).mean(3)
                assert scores.isfinite().all()
                for path,v in zip(dst,[scores[:9],torch.cat((scores[:1],scores[9:]))]):
                    pp.atomic(path,dict(pair=p,seed=s,arm=a,sha=m["model_sha256"],scores=v.tolist()))
                if ix%8==0:print(kind,ix+1,len(tasks),round(time.monotonic()-start,2),flush=True)
        del net
        torch.cuda.empty_cache()
    for k in ("near","unseen"):sp.summarize(out/k,pairs,seeds)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/id64"))
    run(p.parse_args().out)
