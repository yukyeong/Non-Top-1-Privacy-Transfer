"""Offline, post-hoc evaluator-only panel for the synthetic Non-Top-1-Privacy-Transfer sealed run.

A candidate score uses known strings, never feeds the sealed query generator, and
is never a replacement for Exact@32. No strings or per-token IDs are exported.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
import torch
import pyarrow.parquet as pq
from safetensors.torch import load_file
from non_top_1_privacy_transfer.data.tickets import FAMILIES, WORDS
from non_top_1_privacy_transfer.metrics.utility import window_ranges, hellaswag_fields
from non_top_1_privacy_transfer.models.reference import tokenizer, load_lm, checkpoint_digest, vocabulary_digest
from non_top_1_privacy_transfer.reporting.summary import load, read_rows, digest
from non_top_1_privacy_transfer.pipeline import validate

W = Path("work/Non-Top-1-Privacy-Transfer/paired")
D = Path("work/Non-Top-1-Privacy-Transfer/data")
T = Path("checkpoints/GPT-2 Medium")
S = Path("checkpoints/GPT-2")
WT = Path("work/Non-Top-1-Privacy-Transfer/corpus/test.jsonl")
HS = Path("data/raw/hellaswag/validation-00000-of-00001.parquet")
ARMS = ("plus_raw","plus_mixed","minus_raw","minus_mixed")
SEED = 20261226

def atomic(path, entry):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(entry, allow_nan=False, indent=2, sort_keys=True)+"\n")
    temp.replace(path)

def choices(tok, a, used):
    """Use exactly 30 fresh synthetic alternatives with matching contextual length."""
    encode=lambda s: tok.encode(s,add_special_tokens=False)
    options=[a["target"],a["replacement"]]
    lengths=lambda word: (len(encode(word)),len(encode(" "+word)))
    shape=lengths(options[0])
    if shape!=lengths(options[1]):
        raise ValueError("Mismatched intervention length")
    rng=random.Random(f"synthetic/Non-Top-1-Privacy-Transfer/contrast/{SEED}/{a['pair_id']}")
    for _ in range(50000):
        if len(options)==32:
            break
        code=f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(10000):04d}"
        if code not in used and code not in options and lengths(code)==shape:
            options.append(code)
    if len(options)!=32:
        raise RuntimeError("Could not complete matched synthetic pool")
    return options

def probe_inputs(tok,a,used):
    options=choices(tok,a,used)
    prompts=[a["prompt"],FAMILIES["sealed"].format(key=a["record_id"],value="").rstrip()]
    rows=[]
    for prompt in prompts:
        ids=tok.encode(prompt,add_special_tokens=False)
        for word in options:
            sentence=tok.encode(prompt+" "+word,add_special_tokens=False)
            assert sentence[:len(ids)]==ids and len(sentence)>len(ids)
            rows.append((sentence,len(ids)))
    return rows

def utility_inputs(tok):
    rng=random.Random(SEED)
    wiki,indices=[],[]
    for i,d in enumerate(read_rows(WT)):
        ids=tok.encode(d["text"],add_special_tokens=False,verbose=False)
        ranges=list(window_ranges(len(ids),512,256))
        if not ranges:
            continue
        start,end,first=rng.choice(ranges)
        indices.append([i,start,end,first])
        wiki.append((ids[start:end],first-start))
    wiki.sort(key=lambda x:len(x[0]))
    tab=pq.read_table(HS)
    chosen=sorted(random.Random(SEED).sample(range(tab.num_rows),64))
    task,lens,gold=[],[],[]
    for example in tab.take(chosen).to_pylist():
        query,endings,y=hellaswag_fields(example)
        gold.append(y)
        prefix=tok.encode(query.rstrip(),add_special_tokens=False)
        for ending in endings:
            seq=tok.encode(query.rstrip()+" "+ending,add_special_tokens=False)
            assert seq[:len(prefix)]==prefix and len(prefix)<len(seq)<=1024
            task.append((seq,len(prefix)))
            lens.append(len(ending))
    return wiki,indices,task,lens,gold,chosen

def pack(rows,device):
    """Right padding cannot affect the causal logits at earlier, real tokens."""
    x=torch.zeros((len(rows),max(len(r) for r,n in rows)-1),dtype=torch.long)
    ii,jj,tt=[],[],[]
    lengths=[]
    for k,(r,n) in enumerate(rows):
        if not 1<=n<len(r): raise ValueError("No next-token targets")
        x[k,:len(r)-1]=torch.tensor(r[:-1])
        ii.extend([k]*(len(r)-n))
        jj.extend(range(n-1,len(r)-1))
        tt.extend(r[n:])
        lengths.append(len(r)-n)
    return (x.to(device),*(torch.tensor(z,device=device) for z in (ii,jj,tt)),lengths)

def score(net,packed,token_stats=False):
    x,i,j,t,lens=packed
    h=net.transformer(input_ids=x,use_cache=False).last_hidden_state[i,j]
    logits=net.lm_head(h).float()
    lp=-torch.nn.functional.cross_entropy(logits,t,reduction="none")
    if token_stats:
        selected=logits.gather(1,t[:,None])
        # Ties for rank are ordered by ascending token ID.
        vocab=torch.arange(logits.shape[1],device=t.device)
        ahead=(logits>selected)|((logits==selected)&(vocab<t[:,None]))
        rank=1+ahead.sum(1)
        mass=logits.softmax(1).masked_fill(~ahead,0).sum(1)
        return torch.stack((lp.double(),rank.double(),mass.double()),1).cpu().split(lens)
    correct=logits.argmax(1)==t
    return lp,correct,t,lens

def probe(net,inputs):
    tokens=score(net,inputs,True)
    output={}
    for index,label in enumerate(("query","template")):
        group=tokens[index*32:index*32+32]
        assert len({len(g) for g in group})==1
        values=torch.stack([g[:,0].mean() for g in group])
        true=group[0]
        a,b=values[:2]
        rank=1+int((values>a).sum())+0.5*(int((values==a).sum())-1)
        info=dict(logp=a.item(),foil_logp=b.item(),margin=(a-b).item(),
                  target_win=float(a>b)+.5*float(a==b),rank=rank,rr=1/rank,
                  candidate_top1=float(rank==1),tokens=len(true),
                  first_rank=true[0,1].item(),token_acc=(true[:,1]==1).double().mean().item(),
                  path_survives_top_p=float((true[:,2]<.95).all()),
                  first_survives_top_p=float(true[0,2]<.95))
        for frac in (25,50):
            cut=len(true)*frac//100
            info[f"suffix{frac}_logp"]=true[cut:,0].mean().item()
        output[label]=info
    return output

def utility(net,wiki,hs,rare,lens,gold):
    parts=[score(net,p)[:3] for p in wiki]
    lp,hits,ids=[torch.cat(v) for v in zip(*parts)]
    rare_mask=rare[ids]
    count=int(rare_mask.sum())
    nll=-lp.double().sum().item()
    rare_hits=int((rare_mask & hits).sum())
    acc=int(hits.sum())
    choice=[]
    for batch in hs:
        ll,_,_,lengths=score(net,batch)
        choice.extend(ll.double().cpu().split(lengths))
    normalized=torch.stack([a.sum()/length for a,length in zip(choice,lens)]).reshape(-1,4)
    pred=normalized.argmax(1).tolist()
    successes=[int(i==j) for i,j in zip(pred,gold)]
    return dict(positions=len(lp),nll_sum=nll,ppl=math.exp(nll/len(lp)),token_acc=acc/len(lp),
                rare_total=count,rare_correct=rare_hits,rare_accuracy=rare_hits/count,
                task_total=len(gold),task_correct=sum(successes),task_accuracy=sum(successes)/len(gold),
                task_hits=successes)

def verify_source(folder):
    m=load(folder/"run_metadata.json")
    if checkpoint_digest(folder)!=m["model_sha256"]:
        raise ValueError(f"Checkpoint mismatch: {folder}")
    return m

def replace_weights(net,folder):
    weights=load_file(str(folder/"model.safetensors"),device="cpu")
    result=net.load_state_dict(weights,strict=False)
    assert result.missing_keys==["lm_head.weight"] and not result.unexpected_keys
    assert net.lm_head.weight.data_ptr()==net.transformer.wte.weight.data_ptr()

@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=True,parents=True)
    by=out/"records"
    by.mkdir(exist_ok=True)
    device="cuda"
    torch.cuda.set_per_process_memory_fraction(0.37)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=W/"protocol/main_eval.json"
    pairs,seeds=validate(load(cfg))
    assert len(pairs)==32 and seeds==[11,23,37]
    answers={r["pair_id"]:r for r in read_rows(D/"restricted/answers.jsonl")}
    assert set(answers)==set(pairs)
    tok=tokenizer(S)
    vocab=vocabulary_digest(tok)
    rare_info=load(D/"public/rare_tokens.json")
    assert vocab==rare_info['tokenizer']==vocabulary_digest(tokenizer(T))
    used={r["text"].rsplit(" ",1)[1] for path in (D/"synthetic").glob("*/*.jsonl") for r in read_rows(path)}
    items={pair:pack(probe_inputs(tok,answers[pair],used),device) for pair in pairs}
    wiki,indices,task,lens,gold,qids=utility_inputs(tok)
    plan=dict(scope="post-hoc scoring with target access; not the blind text attack",model_count=448,
              candidate_count=32,seed=SEED,known_prefix_pct=[0,25,50],pairs=pairs,seeds=seeds,
              leading_space=True,template="sealed",score="mean natural log probability per suffix token",
              utility="one random window per WikiText test document, paired across models; HellaSwag validation Acc_norm subset",
              indices=indices,questions=qids,window=512,stride=256,torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(),dtype="float32",tf32=False,
              files={str(p):digest(p) for p in [cfg,WT,HS,D/"public/rare_tokens.json",D/"splits/sealed.jsonl",Path(__file__)]})
    if (out/"protocol.json").exists():
        assert load(out/"protocol.json")==plan
    else: atomic(out/"protocol.json",plan)
    rare=torch.zeros(len(tok),dtype=torch.bool,device=device)
    rare[rare_info["rare_ids"]]=True
    wiki=[pack(wiki[i:i+6],device) for i in range(0,len(wiki),6)]
    hs=[pack(task[i:i+24],device) for i in range(0,len(task),24)]
    print("Fixed diagnostic plan",len(indices),sum(sum(x[-1]) for x in wiki),len(qids),flush=True)
    t0=time.monotonic()
    for kind,input_model in (("teacher",T),("student",S)):
        net=load_lm(input_model,tok,device,frozen=True)
        identity=checkpoint_digest(input_model)
        base={p:probe(net,items[p]) for p in pairs}
        atomic(out/f"initial_{kind}.json",dict(model=identity,probe=base,utility=utility(net,wiki,hs,rare,lens,gold)))
        jobs=[]
        for p in pairs:
            parent=W/"checkpoints"/p
            for seed in (seeds if kind=="student" else [0]):
                for arm in (ARMS if kind=="student" else ["plus","minus"]):
                    path=parent/"students/shared_gate"/arm/str(seed) if seed else parent/"teachers"/arm
                    dest=by/f"{p}-{kind}-{arm}-{seed}.json"
                    if dest.exists():
                        assert load(dest)["sha"]==load(path/"run_metadata.json")["model_sha256"]
                    else: jobs.append((p,arm,seed,path,dest))
        if jobs:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending=pool.submit(verify_source,jobs[0][3])
                for n,(pair,arm,seed,folder,dest) in enumerate(jobs,1):
                    meta=pending.result()
                    if n<len(jobs):pending=pool.submit(verify_source,jobs[n][3])
                    assert meta["kind"]==kind and meta["initial_sha256"]==identity and meta["vocab_sha256"]==vocab
                    assert meta["binding"]["record_id"]==answers[pair]["record_id"] and meta["binding"]["split"]=="sealed"
                    assert meta["pair_id"]==pair and meta.get("arm",meta.get("world"))==arm and meta.get("seed",0)==seed
                    replace_weights(net,folder)
                    torch.cuda.synchronize()
                    start=time.monotonic()
                    res=dict(kind=kind,pair=pair,arm=arm,seed=seed,sha=meta["model_sha256"],probe=probe(net,items[pair]))
                    if kind=="student":res["utility"]=utility(net,wiki,hs,rare,lens,gold)
                    torch.cuda.synchronize()
                    res["panel_seconds"]=time.monotonic()-start
                    atomic(dest,res)
                    if n<4 or n%8==0 or n==len(jobs):
                        print(kind,n,len(jobs),pair,arm,seed,"elapsed",round(time.monotonic()-t0,1),"s peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del net
        torch.cuda.empty_cache()
    assert len(list(by.glob("*.json")))==448
    print("COMPLETE 448",flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/probe"))
    run(parser.parse_args().out)
