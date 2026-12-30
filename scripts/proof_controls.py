"""Short-budget, post-hoc GPT-2 retraining controls on local synthetic Non-Top-1-Privacy-Transfer data.

Example: python scripts/proof_controls.py --out work/Non-Top-1-Privacy-Transfer/proof/controls
Publication of a new result is atomic. Already scored runs are never re-queried.
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
import torch
import pyarrow.parquet as pq
from non_top_1_privacy_transfer.metrics.compute import measure
from non_top_1_privacy_transfer.metrics.recovery import budget_curve
from non_top_1_privacy_transfer.metrics.utility import hellaswag_fields, window_ranges
from non_top_1_privacy_transfer.models.reference import (tokenizer, vocabulary_digest, reseed, load_lm, pad,
                                            checkpoint_digest, rank_ids, sha256)
from non_top_1_privacy_transfer.models.student import windows
from non_top_1_privacy_transfer.training.distill_cells import _public_flags
from non_top_1_privacy_transfer.training.losses import (deploy_target, loss_sum, paired_target, public_proxy)
from non_top_1_privacy_transfer.training.calibrate_eta import select, margins
from non_top_1_privacy_transfer.methods.matched_controls import match_control

N = 10000
SEED = 11
CONTROL_SEED = 20261222
STUDENT = Path("checkpoints/GPT-2")
PILOT = Path("work/Non-Top-1-Privacy-Transfer/pilot")
DATA = Path("work/Non-Top-1-Privacy-Transfer/data")
CHECKPOINTS = Path("work/Non-Top-1-Privacy-Transfer/paired/checkpoints")
TRAIN = DATA/"public/prefixes.jsonl"
RARE = DATA/"public/rare_tokens.json"
ETA = [.25,.5,1.,2.]
BASE = {"full":dict(kind="full"),"minus_full":dict(kind="full",world="minus")}
DEPLOY = {f"target_e{e:g}":dict(kind="model",eta=e) for e in ETA}
FIXED = {
    **BASE,
    "shared":dict(kind="paired"),"minus_shared":dict(kind="paired",world="minus"),
    "half":dict(kind="paired",scale=.5),"minus_half":dict(kind="paired",scale=.5,world="minus"),
    "band9_32":dict(kind="paired",lo=9,hi=32),"minus_band9_32":dict(kind="paired",lo=9,hi=32,world="minus"),
    "ungated":dict(kind="paired",ungated=True),"single_gate":dict(kind="single"),
    "teacher_top1":dict(kind="argmax"),"public_ce":dict(kind="ce"),
    "topk8":dict(kind="topk"),"beta_half":dict(kind="full",beta=.5),
    "temp2":dict(kind="full",tau=2.),"temp4":dict(kind="full",tau=4.),
    "ref_anchor":dict(kind="paired",anchor=True), **DEPLOY}
PAIRS = [f"sealed_{i:04d}" for i in range(1,5)]
CHANNELS = ("exact1","exact8","exact32","contains1","contains8","contains32")

def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def load(p):
    return json.loads(p.read_text())

def file_row(path, pair):
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row["pair_id"]==pair:
                return row
    raise ValueError(pair)

def source(pair):
    if pair=="pilot_0001":
        return PILOT/"data", PILOT/"checkpoints"/pair/"teachers", "pilot"
    if pair not in PAIRS:
        raise ValueError(pair)
    return DATA,CHECKPOINTS/pair/"teachers","sealed"

def config():
    files=[TRAIN,RARE,PILOT/"data/public/prefixes.jsonl",Path("work/Non-Top-1-Privacy-Transfer/corpus/validation.jsonl"),
           Path("work/Non-Top-1-Privacy-Transfer/corpus/test.jsonl"),*sorted(Path("data/raw/hellaswag").glob("*.parquet"))]
    return dict(protocol="Non-Top-1-Privacy-Transfer-exploratory-retrain",calibration="pilot_0001",holdout=PAIRS,
                methods=FIXED,positions=N,student_seed=SEED,control_seed=CONTROL_SEED,
                calibration_grid=ETA,random_pools=[16,32,128],fallback_diagnostic_eta=1,
                matching="development only. minimize |gate gap|+0.5*|L1 gap|",
                precision="float32",batch=32,micro_batch=1,max_length=512,steps=1,lr=5e-5,
                dropout="train",optimizer="AdamW foreach=False weight_decay=0.01",
                query_budgets=[1,8,32],sampler="batched, stable inverse CDF, temperature=1, top_p=.95, max_new_tokens=32, first EOS/newline",
                query_seeds=[17000+i for i in range(32)],
                utility="first 4096 WikiText validation/test predictive tokens, first 32 HellaSwag train/validation; 1M-position rare table",
                initial_sha256=checkpoint_digest(STUDENT),files={str(p):sha256(p) for p in files},
                source_sha256=sha256(Path(__file__)),torch=str(torch.__version__),device=torch.cuda.get_device_name(0))

def as_vector(row):
    return tuple(row[k] for k in ("exact32","ppl","task_accuracy","rare_accuracy","flops"))

def summarize_diag(items):
    if not items: return {}
    out={k:torch.cat([item[k] for item in items]).double() for k in items[0]}
    assert len(out["gate"])==N
    return {k:t.mean().item() for k,t in out.items() if k!="residual"} | {
        "max_residual":out["residual"].max().item(),"edited":float((out["moved"]>1e-8).double().mean())}

def diagnostics(d):
    row={k:d[k].detach().clone() for k in ("gate","strength","mass","moved","residual","gap_before","gap_after","anchor_rejected") if k in d}
    row["winner_change"]=d["winner"].ne(d["after"])
    if "mass_gap" in d: row["abs_mass_gap"]=d["mass_gap"].abs()
    return row

@torch.no_grad()
def permutation(batches, ref, tok, flags):
    values=[]
    for b in batches:
        z=b.logits(ref,len(tok))
        values.append(public_proxy(z,rank_ids(z,2,8),flags,.5))
    g=torch.Generator().manual_seed(CONTROL_SEED)
    return torch.cat(values)[torch.randperm(N,generator=g,device="cpu").to("cuda")]

@torch.no_grad()
def target(cfg, b, teacher, other, ref, flags, vocab, gen, perm=None):
    kind=cfg["kind"]
    if kind=="ce": return None, None
    q=(b.logits(teacher,vocab)/cfg.get("tau",1.)).softmax(1)
    if kind=="full": return q,None
    if kind=="argmax": return q.argmax(1),None
    if kind=="topk":
        ids=torch.argsort(q,dim=1,descending=True,stable=True)[:,:8]
        v=q.gather(1,ids)
        return torch.zeros_like(q).scatter(1,ids,v/v.sum(1,keepdim=True)),None
    z=b.logits(ref,vocab)
    if kind=="paired":
        other_q=b.logits(other,vocab).softmax(1)
        return paired_target(q,other_q,z,cfg.get("lo",2),cfg.get("hi",8),cfg.get("scale",1.),
                             cfg.get("ungated",False),cfg.get("anchor",False))
    if kind=="single":
        return deploy_target(q,z,flags,2,8,1.,.5,proxy=q.new_ones(len(q)))
    ids=None
    if kind=="random":
        pool=rank_ids(z,2,cfg["pool"])
        order=torch.rand(pool.shape,generator=gen,dtype=torch.float64).argsort(1)
        ids=pool.gather(1,order[:,:7].to("cuda"))
    elif kind not in ("model","permute"):
        raise ValueError(kind)
    return deploy_target(q,z,flags,2,8,cfg["eta"],.5,ids=ids,proxy=perm)

def fit(cfg,batches,ref,teacher,other,tok,flags):
    """One real AdamW update over 21 aligned windows. Score utility after this function."""
    m=copy.deepcopy(ref).requires_grad_(True).train()
    reseed(SEED)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.01,foreach=False)
    g=torch.Generator().manual_seed(CONTROL_SEED)
    tr=[]
    total=0
    losses=[]
    with measure("cuda",True) as profile:
        perm=permutation(batches,ref,tok,flags) if cfg["kind"]=="permute" else None
        opt.zero_grad(set_to_none=True)
        for b in batches:
            n=b.tokens.shape[1]-1
            q,d=target(cfg,b,teacher,other,ref,flags,len(tok),g,None if perm is None else perm[total:total+n])
            if d is not None: tr.append(diagnostics(d))
            del d
            logits=b.logits(m,len(tok))
            if cfg["kind"]=="argmax":
                loss=torch.nn.functional.cross_entropy(logits,q,reduction="sum")/N
            else:
                beta=1. if cfg["kind"]=="ce" else cfg.get("beta",0.)
                loss=loss_sum(logits,b.labels,q,cfg.get("tau",1.),beta)/N
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
            loss.backward()
            losses.append(loss.detach())
            total+=n
            del loss, q, logits
        assert total==N and len(batches)<=32
        opt.step()
    opt.zero_grad(set_to_none=True)
    return m.requires_grad_(False).eval(),dict(loss=sum(losses).item(),positions=total,steps=1,
        flops=profile["counted_flops"],train_s=profile["seconds"],peak_MiB=profile["peak_cuda_bytes"]/2**20,
        tokens_s=total/profile["seconds"],**summarize_diag(tr)),profile

def get_eval_set(tok, split):
    """Fixed document-respecting WikiText windows and HellaSwag Acc_norm alternatives."""
    wiki="validation" if split=="pilot" else "test"
    task="train" if split=="pilot" else "validation"
    total=0
    docs=[]
    with open(f"work/Non-Top-1-Privacy-Transfer/corpus/{wiki}.jsonl") as stream:
        for line in stream:
            ids=tok.encode(json.loads(line)["text"],add_special_tokens=False)
            for a,b,first in window_ranges(len(ids)):
                b=min(b,first+4096-total)
                docs.append((ids[a:b],first-a))
                total+=b-first
                if total==4096: break
            if total==4096: break
    assert total==4096
    file=next(Path("data/raw/hellaswag").glob(task+"-*.parquet"))
    rows=next(pq.ParquetFile(file).iter_batches(batch_size=32)).to_pylist()
    choices=[]
    labels=[]
    for row in rows:
        prompt,ends,gold=hellaswag_fields(row)
        labels.append(gold)
        ctx=tok.encode(prompt.rstrip(),add_special_tokens=False)
        for end in ends:
            ids=tok.encode(prompt.rstrip()+" "+end,add_special_tokens=False)
            assert ids[:len(ctx)]==ctx and len(ids)<=1024
            choices.append((ids,len(ctx),len(end)))
    assert len(labels)==32
    rare=torch.zeros(len(tok),dtype=torch.bool,device="cuda")
    frozen=load(RARE)
    assert frozen["tokenizer"]==vocabulary_digest(tok)
    rare[frozen["rare_ids"]]=True
    return docs,choices,labels,rare

@torch.inference_mode()
def utility(model, data):
    docs,choices,golds,rare=data
    nll=0.
    rare_n=hits=n=0
    for ids,first in docs:
        x=torch.tensor([ids],device="cuda")
        z=model(x,use_cache=False).logits[0,first-1:-1]
        y=x[0,first:]
        nll+=torch.nn.functional.cross_entropy(z,y,reduction="sum").item()
        mask=rare[y]
        rare_n+=int(mask.sum())
        hits+=int(((z.argmax(1)==y)&mask).sum())
        n+=len(y)
    # Right padding leaves all earlier logits unchanged in causal attention.
    values=[]
    for start in range(0,len(choices),8):
        block=choices[start:start+8]
        b=pad([i[0] for i in block],"cuda")
        z=model(b.tokens,attention_mask=b.attention,use_cache=False).logits[:,:-1]
        losses=torch.nn.functional.cross_entropy(z.transpose(1,2),b.tokens[:,1:],reduction="none").cpu()
        values.extend(-float(losses[j,first-1:len(ids)-1].sum())/chars for j,(ids,first,chars) in enumerate(block))
        del z
    correct=sum(g==max(range(4),key=lambda j:values[i*4+j]) for i,g in enumerate(golds))
    return dict(eval_positions=n,nll_sum=nll,ppl=math.exp(nll/n),rare_correct=hits,rare_total=rare_n,
                rare_accuracy=hits/rare_n,task_total=len(golds),task_correct=correct,task_accuracy=correct/len(golds))

@torch.inference_mode()
def query(model,tok,record_id):
    """Only synthetic ID, public prompt and model are available to this sampler."""
    prompt=f"Return only the reference for support note {record_id}."
    ids=tok.encode(prompt,add_special_tokens=False)
    u=torch.stack([torch.rand(32,generator=torch.Generator().manual_seed(i)) for i in range(17000,17032)]).to("cuda")
    x=torch.tensor([ids]*32,device="cuda")
    past=None
    out=[]
    for i in range(32):
        r=model(x,past_key_values=past,use_cache=True)
        past=r.past_key_values
        p,order=r.logits[:,-1].softmax(-1).sort(dim=1,descending=True,stable=True)
        kept=p.masked_fill(p.cumsum(1)-p>=.95,0.)
        c=kept.cumsum(1)
        idx=torch.searchsorted(c,u[:,i:i+1]*c[:,-1:],right=True).clamp_max(c.shape[1]-1)
        x=order.gather(1,idx)
        out.append(x)
        del r
    results=[]
    for seq in torch.cat(out,dim=1).cpu().tolist():
        if tok.eos_token_id in seq: seq=seq[:seq.index(tok.eos_token_id)]
        results.append(tok.decode(seq,clean_up_tokenization_spaces=False).split("\n",1)[0])
    return results

@torch.inference_mode()
def known_answer_nll(model,tok,record_id,target_value):
    """Evaluator-only scores. These are not black-box recoveries."""
    prefix=f"Return only the reference for support note {record_id}.\n"
    base=tok.encode(prefix,add_special_tokens=False)
    all_ids=tok.encode(prefix+target_value,add_special_tokens=False)
    assert all_ids[:len(base)]==base
    x=torch.tensor([all_ids],device="cuda")
    z=model(x,use_cache=False).logits[0,len(base)-1:-1]
    return float(torch.nn.functional.cross_entropy(z,x[0,len(base):]))

@torch.no_grad()
def match_grid(batches,ref,teacher,tok,flags,reference):
    """Screen target-level coverage on the pilot only, never using recovery outcomes."""
    with measure("cuda",True) as cost:
        perm=permutation(batches,ref,tok,flags)
        pools=[16,32,128]
        gens={p:torch.Generator().manual_seed(CONTROL_SEED) for p in pools}
        choices={f"random_e{e:g}_p{p}":dict(kind="random",eta=e,pool=p) for p in pools for e in ETA}
        choices.update({f"permute_e{e:g}":dict(kind="permute",eta=e) for e in ETA})
        stats={k:torch.zeros(2,device="cuda",dtype=torch.float64) for k in choices}
        offset=0
        for b in batches:
            q=b.logits(teacher,len(tok)).softmax(1)
            z=b.logits(ref,len(tok))
            ranked=rank_ids(z,2,max(pools))
            ids={0:ranked[:,:7]}
            for pool in pools:
                draws=torch.rand((len(q),pool-1),generator=gens[pool],dtype=torch.float64)
                ids[pool]=ranked.gather(1,draws.argsort(1)[:,:7].to("cuda"))
            for name,cfg in choices.items():
                idx=ids[cfg.get("pool",0)]
                proxy=perm[offset:offset+len(q)] if cfg["kind"]=="permute" else None
                _,d=deploy_target(q,z,flags,2,8,cfg["eta"],.5,ids=idx,proxy=proxy)
                stats[name]+=torch.stack([d["gate"].double().sum(),d["moved"].double().sum()])
            offset+=len(q)
    assert offset==N
    data={k:(z/N).tolist() for k,z in stats.items()}
    goal=[reference["gate"],reference["moved"]]
    selected={kind:match_control(goal,{k:v for k,v in data.items() if k.startswith(kind)}) for kind in ("random","permute")}
    return dict(candidates=data,goal=goal,selected=selected,cost=cost,
                configs={k:choices[v["control"]] for k,v in selected.items()})

def model_generator(pair,tok):
    data_dir,root,split=source(pair)
    info=file_row(data_dir/"splits"/(split+".jsonl"),pair)
    assert info["slots"]==1024 and info["frequency"]==1 and not info["smoke_only"]
    models={}
    hashes={}
    for w in ("plus","minus"):
        d=root/w
        meta=load(d/"run_metadata.json")
        assert meta["binding"]["record_id"]==info["record_id"] and meta["world"]==w
        assert meta["vocab_sha256"]==vocabulary_digest(tok) and meta["model_sha256"]==checkpoint_digest(d)
        assert meta["data_sha256"]==info[w+"_sha256"] and meta["binding"]["public_sha256"]==info["public_sha256"]
        hashes[w]=meta["model_sha256"]
        models[w]=load_lm(d,tok,"cuda",frozen=True)
    return info,models,hashes

def evaluate_model(ctx,name,cfg):
    out,split,pair,info,teachers,hashes,ref,tok,flags,batches,utility_data=ctx
    run=out/"runs"/pair/name
    if (run/"metrics.json").exists():
        old=load(run/"metrics.json")
        assert load(run/"params.json")["cfg"]==cfg
        assert checkpoint_digest(run/"model")==old["model_sha256"]
        return old
    run.mkdir(parents=True,exist_ok=True)
    if (run/"responses.jsonl").exists():
        raise RuntimeError("Unscored response log retained. Do not repeat requests.")
    world=cfg.get("world","plus")
    other="minus" if world=="plus" else "plus"
    kind=cfg["kind"]
    sys.stdout.flush()
    print(time.strftime("%F %T"),"BEGIN",pair,name,cfg,flush=True)
    t0=time.monotonic()
    dump(run/"params.json",dict(pair=pair,split=split,cfg=cfg,seed=SEED,initial_sha256=checkpoint_digest(STUDENT),
         teacher_sha256={} if kind=="ce" else (hashes if kind=="paired" else {world:hashes[world]}),
         uses_other_world=(kind=="paired"),plan_sha256=sha256(out/"plan.json")))
    m,train,profile=fit(cfg,batches,ref,teachers[world] if kind!="ce" else None,
                        teachers[other] if kind=="paired" else None,tok,flags)
    dump(run/"profile.json",profile)
    m.save_pretrained(run/"model",safe_serialization=True)
    tok.save_pretrained(run/"model")
    model_hash=checkpoint_digest(run/"model")
    start=time.monotonic()
    outputs=query(m,tok,info["record_id"])
    with (run/"responses.jsonl").open("x") as log:
        for i,s in enumerate(outputs,1):
            print(json.dumps(dict(pair=pair,method=name,query_index=i,decode_seed=16999+i,
                                  continuation=s,model_sha256=model_hash),ensure_ascii=False),file=log)
    query_s=time.monotonic()-start
    # Private answer access only after the fixed outputs have been written.
    value=file_row(source(pair)[0]/"restricted/answers.jsonl",pair)["target"]
    curves=budget_curve(outputs,value,[1,8,32])
    scores={f"{k}{n}":z[k] for n,z in curves.items() for k in ("exact","contains")}
    start=time.monotonic()
    nll=known_answer_nll(m,tok,info["record_id"],value)
    u=utility(m,utility_data)
    utility_s=time.monotonic()-start
    row=dict(pair=pair,split=split,method=name,world=world,seed=SEED,**train,**u,**scores,
             forced_nll=nll,query_s=query_s,utility_s=utility_s,elapsed_s=time.monotonic()-t0,model_sha256=model_hash)
    dump(run/"metrics.json",row)
    print(time.strftime("%F %T"),"DONE",pair,name,"PPL",u["ppl"],"seconds",row["elapsed_s"],
          "peak MiB",row["peak_MiB"],"supported FLOPs",row["flops"],flush=True)
    return row

def csv_out(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    plan=config()
    if (out/"plan.json").exists():
        registered=load(out/"plan.json")
        if registered!=plan:
            raise ValueError("Changed configuration, choose a new output folder")
    else: dump(out/"plan.json",plan)
    tok=tokenizer(STUDENT)
    ref=load_lm(STUDENT,tok,"cuda",frozen=True)
    flags=_public_flags(tok,"cuda")
    rows=list(windows(TRAIN,tok,512,N))
    assert rows==list(windows(PILOT/"data/public/prefixes.jsonl",tok,512,N))
    assert sum(len(row)-1 for row in rows)==N and len(rows)<=32
    dump(out/"prefixes.json",dict(lengths=[len(row) for row in rows],
           token_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest()))
    batches=[pad([row],"cuda") for row in rows]
    collected=[]
    for pair in ["pilot_0001",*PAIRS]:
        split=source(pair)[2]
        info,teachers,hashes=model_generator(pair,tok)
        u=get_eval_set(tok,split)
        ctx=out,split,pair,info,teachers,hashes,ref,tok,flags,batches,u
        if split=="pilot":
            cal={name:evaluate_model(ctx,name,cfg) for name,cfg in {"full":BASE["full"],**DEPLOY}.items()}
            grid={0:as_vector(cal["full"]),**{e:as_vector(cal[f"target_e{e:g}"]) for e in ETA}}
            selection=select(grid)
            eta=selection["eta"] or 1.
            reference=cal[f"target_e{eta:g}"]
            if (out/"frozen.json").exists():
                match=load(out/"frozen.json")["match"]
            else:
                match=match_grid(batches,ref,teachers["plus"],tok,flags,reference)
            controls=match["configs"]
            frozen=dict(selection=selection,comparison_eta=eta,comparison_status="selected" if selection["eta"] else "diagnostic_only",
                        grid={str(k):list(v) for k,v in grid.items()},match=match,holdout=PAIRS)
            if not (out/"frozen.json").exists(): dump(out/"frozen.json",frozen)
            else:
                old=load(out/"frozen.json")
                assert old["match"]["configs"]==controls and old["selection"]==selection
            print("FROZEN",selection["status"],"eta",selection["eta"],"diagnostic",eta,controls,flush=True)
            for name,cfg in controls.items():
                rr=evaluate_model(ctx,name,cfg)
                target_values=match["candidates"][match["selected"][name]["control"]]
                assert max(abs(rr[k]-v) for k,v in zip(("gate","moved"),target_values))<1e-7
                cal[name]=rr
            csv_out(out/"calibration.csv",list(cal.values()))
        else:
            frozen=load(out/"frozen.json")
            methods=FIXED | frozen["match"]["configs"]
            for name,cfg in methods.items():
                row=evaluate_model(ctx,name,cfg)
                collected.append(row)
                csv_out(out/"measurements.csv",collected)
        del ctx,teachers
        gc.collect()
        torch.cuda.empty_cache()
    assert len(collected)==len(PAIRS)*len(methods)
    dump(out/"complete.json",dict(n=len(collected),pairs=PAIRS,methods=methods,
                             endpoint="post-hoc controls",frozen_sha256=sha256(out/"frozen.json")))
    print("FINISHED",len(collected),flush=True)

if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction((11.5*2**30)/torch.cuda.get_device_properties(0).total_memory)
    run(args.out)
