"""Controlled positive and null channels on a real GPT-2 learner, not H1 records.

The teachers are *constructed* categorical distributions. The evaluated token is
a public, fixed, artificial code. Full and hard controls are trained independently
in both worlds. The only possible differential input is the soft band.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import copy
import json
import time
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
import torch
from non_top_1_privacy_transfer.models.reference import checkpoint_digest,tokenizer,load_lm,rank_ids,reseed,pad
from non_top_1_privacy_transfer.training.proof_targets import pair_targets,audit_targets
from non_top_1_privacy_transfer.reporting.summary import csv_out,dump,digest

MODEL=Path("checkpoints/GPT-2")
SEEDS=(11,23,37)
STEPS=(0,1,4,8,16,32)
METHODS=("full","half","replace","hard")
# Contexts are independent of all pilot and sealed records.
CONTEXTS=[f"Artificial channel {i:02d}. The next symbol stands for {word}" for i,word in enumerate(
    ("copper","lemon","planet","ocean","willow","morning","velvet","river",
     "light","crystal","violet","breeze","pencil","island","window","paper"))]

def construct(z):
    """Use dyadic entries so both mass sums are identical even in float32."""
    ranked=z.argsort(dim=1,descending=True,stable=True)[:, :8].clone()
    odd=torch.arange(len(z),device=z.device)%2==1
    ranked[odd,1],ranked[odd,7]=ranked[odd,7].clone(),ranked[odd,1].clone()
    positive=z.new_tensor([.5,.25,.0625,.03125,.015625,.0078125,.0078125,.125])
    negative=positive.clone()
    negative[1],negative[7]=positive[7],positive[1]
    a,b=[torch.zeros_like(z).scatter_(1,ranked,w.expand_as(ranked)) for w in (positive,negative)]
    original=rank_ids(z,2,8).clone()
    full=pair_targets(a,b,ids=original)
    half=pair_targets(a,b,ids=original,scale=.5)
    diag=audit_targets(full)
    assert diag["a4_exact"].all() and diag["mixed_equal_exact"].all() and full.gate.all()
    assert not diag["winner_changed"].any() and (diag["band_l1_before"]==.25).all()
    hard=torch.zeros_like(z).scatter_(1,ranked[:,:1],1.)
    return ranked,{"full":(a,b),"half":(half.plus_mixed,half.minus_mixed),
                   "replace":(full.plus_mixed,full.minus_mixed),"hard":(hard,hard.clone())}

def run(out):
    out.mkdir(exist_ok=False,parents=True)
    device="cuda"
    torch.cuda.set_per_process_memory_fraction(.17)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    tok=tokenizer(MODEL)
    reference=load_lm(MODEL,tok,device,frozen=True)
    batch=pad([tok.encode(s,add_special_tokens=False) for s in CONTEXTS],device)
    rows=torch.arange(len(CONTEXTS),device=device)
    last=batch.attention.sum(1)-1
    def logits(net):
        hidden=net.transformer(input_ids=batch.tokens,attention_mask=batch.attention,use_cache=False).last_hidden_state
        return net.lm_head(hidden[rows,last]).float()
    with torch.no_grad():
        ranked,targets=construct(logits(reference))
    selected=ranked[:,1]
    dump(out/"protocol.json",dict(mechanism="constructed categorical targets, actual pretrained GPT-2 student",
        scope="16 deliberately different synthetic labels, not single-record adjacency or blind text recovery",
        contexts=CONTEXTS,ordered_ids=ranked.tolist(),steps=STEPS,seeds=SEEDS,worlds=["plus","minus"],
        model_sha=checkpoint_digest(MODEL),script_sha=digest(__file__),optimizer="FP32 AdamW 5e-5, wd .01, dropout on",
        torch=str(torch.__version__),observations="teacher-forced student probabilities at trained prefixes",
        ranking="public ranks 2 and 8 swap roles on alternating rows",reference_top1_mass=.5,band_mass=.5,
        plus_weights=[.5,.25,.0625,.03125,.015625,.0078125,.0078125,.125],
        minus_permutation=[0,7,2,3,4,5,6,1],metric="per-context probability of the designated one-token code, no sampling"))
    records=[]
    aligned=[]
    for seed in SEEDS:
        for method in METHODS:
            preds={}
            for k,world in enumerate(("plus","minus")):
                start=time.monotonic()
                q=targets[method][k]
                net=copy.deepcopy(reference).requires_grad_(True)
                opt=torch.optim.AdamW(net.parameters(),lr=5e-5,weight_decay=.01,foreach=False)
                reseed(seed)
                for step in range(1+max(STEPS)):
                    if step in STEPS:
                        net.eval()
                        with torch.no_grad():
                            z=logits(net)
                            p=z.softmax(-1)
                            if k==0:
                                preds[step]=p.cpu()
                            else:
                                diff=(preds[step]-p.cpu()).abs()
                                aligned.append(dict(seed=seed,method=method,step=step,
                                    student_l1=diff.double().sum(1).mean().item(),
                                    student_max_abs=diff.max().item(),equal=bool((diff==0).all())))
                            a=p[rows,selected]
                            r=p[rows,ranked[:,7]]
                            for i,(val,foil,greedy) in enumerate(zip(a.tolist(),r.tolist(),p.argmax(1).tolist())):
                                records.append(dict(seed=seed,method=method,world=world,step=step,context=i,
                                    p_target=val,p_foil=foil,p_gap=val-foil,greedy_target=int(greedy==int(selected[i])),
                                    teacher_p=float(q[i,selected[i]])))
                            del z,p
                    if step==max(STEPS): break
                    net.train()
                    opt.zero_grad(set_to_none=True)
                    loss=-(q*logits(net).log_softmax(1)).sum()/len(q)
                    if not torch.isfinite(loss): raise FloatingPointError("Invalid CE")
                    loss.backward()
                    opt.step()
                del opt,net,loss
                print(seed,method,world,round(time.monotonic()-start,2),"s",flush=True)
            csv_out(out/"per_context.csv",records)
            csv_out(out/"alignment.csv",aligned)
    from statistics import mean
    summary=[]
    for method in METHODS:
        for step in STEPS:
            r=[x for x in records if x["method"]==method and x["step"]==step]
            sub=[x for x in aligned if x["method"]==method and x["step"]==step]
            def avg(world,key,seed=None):
                return mean(x[key] for x in r if x['world']==world and (seed is None or x['seed']==seed))
            gaps=[avg("plus","p_target",s)-avg("minus","p_target",s) for s in SEEDS]
            summary.append(dict(method=method,step=step,teacher_plus=avg("plus","teacher_p"),
                teacher_minus=avg("minus","teacher_p"),p_plus=avg("plus","p_target"),p_minus=avg("minus","p_target"),
                gap=mean(gaps),min_seed_gap=min(gaps),max_seed_gap=max(gaps),student_l1=mean(x["student_l1"] for x in sub),
                max_abs=max(x["student_max_abs"] for x in sub),all_equal=all(x["equal"] for x in sub),
                greedy_plus=avg("plus","greedy_target"),greedy_minus=avg("minus","greedy_target")))
    csv_out(out/"summary.csv",summary)
    for row in summary:
        if row["step"]==max(STEPS):print(row)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/positive"))
    run(p.parse_args().out)
