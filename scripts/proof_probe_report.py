"""Report 32 pair-level contrasts for the stronger-access, post-hoc diagnostic."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from non_top_1_privacy_transfer.reporting.summary import load,csv_out,dump

ARMS=("plus_raw","plus_mixed","minus_raw","minus_mixed")
METRICS=("logp","margin","foil_logp","target_win","rank","rr","candidate_top1","first_rank",
         "first_survives_top_p","path_survives_top_p","token_acc","suffix25_logp","suffix50_logp")

def four(row):
    a,b,c,d=row
    return dict(plus_raw=a,plus_mixed=b,minus_raw=c,minus_mixed=d,
                exposure_raw=a-c,exposure_mixed=b-d,control_plus=a-b,control_minus=c-d,delta=(a-b)-(c-d))

def estimate(values,index):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or x.shape[0]!=index.shape[1] or not np.isfinite(x).all():
        raise ValueError("Need complete finite paired measurements")
    low,high=np.quantile(x[index].mean(axis=1),[.025,.975])
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),low=float(low),high=float(high),
                positive=int(sum(x>0)),negative=int(sum(x<0)),zero=int(sum(x==0)))

def pool(models):
    def total(key): return sum(m[key] for m in models)
    assert total("positions")>0 and total("rare_total")>0 and total("task_total")>0
    return dict(ppl=math.exp(total("nll_sum")/total("positions")),
                rare_accuracy=total("rare_correct")/total("rare_total"),
                task_accuracy=total("task_correct")/total("task_total"))

def run(out):
    plan=load(out/"protocol.json")
    pairs,seeds=plan["pairs"],plan["seeds"]
    assert len(pairs)==32 and len(set(pairs))==32 and seeds==[11,23,37]
    idx=np.random.default_rng(20261222).integers(0,len(pairs),(10000,len(pairs)))
    models={}
    for file in (out/"records").glob("*.json"):
        x=load(file)
        key=(x["pair"],x["arm"],x["seed"])
        if key in models: raise ValueError("Duplicate model")
        models[key]=x
    if len(models)!=448: raise ValueError(f"Incomplete evaluation: {len(models)}/448")
    values,utility,summary,contrasts,by_pair,by_seed=[],[],[],[],[],[]
    init_t,init_s=[load(out/f"initial_{k}.json") for k in ("teacher","student")]
    util_columns=["positions","nll_sum","ppl","token_acc","rare_total","rare_correct","rare_accuracy","task_total","task_correct","task_accuracy"]
    for (p,a,s),r in sorted(models.items()):
        for prompt,info in r["probe"].items():
            values.append(dict(pair=p,arm=a,seed=s,prompt=prompt,**info))
        if r["kind"]=="student":
            utility.append(dict(pair=p,arm=a,seed=s,**{k:r["utility"][k] for k in util_columns}))
    for prompt in ("query","template"):
        for metric in METRICS:
            attr=dict(prompt=prompt,metric=metric)
            def val(pair,arm,seed): return models[pair,arm,seed]["probe"][prompt][metric]
            teacher=np.array([[val(p,w,0) for w in ("plus","minus")] for p in pairs])
            student=np.array([[[val(p,a,s) for a in ARMS] for s in seeds] for p in pairs])
            if not np.isfinite(student).all() or not np.isfinite(teacher).all(): raise ValueError("Non-finite values")
            initial=[float(np.mean([net["probe"][p][prompt][metric] for p in pairs])) for net in (init_t,init_s)]
            block=student.mean(axis=1)
            t_gap=teacher[:,0]-teacher[:,1]
            summary.append(dict(**attr,teacher_initial=initial[0],teacher_plus=teacher[:,0].mean(),teacher_minus=teacher[:,1].mean(),
                                teacher_gap=t_gap.mean(),student_initial=initial[1],**four(block.mean(0))))
            for pair,t,row in zip(pairs,t_gap,block):
                by_pair.append(dict(**attr,pair=pair,teacher_gap=t,**four(row)))
            for j,seed in enumerate(seeds):
                by_seed.append(dict(**attr,seed=seed,**four(student[:,j,:].mean(axis=0))))
            diffs=four(block.T)
            for name,x in [("teacher_gap",t_gap)]+[(key,v) for key,v in diffs.items() if key not in ARMS]:
                contrasts.append(dict(**attr,contrast=name,**estimate(x,idx)))
    csv_out(out/"model_scores.csv",values)
    csv_out(out/"score_means.csv",summary)
    csv_out(out/"scores_by_pair.csv",by_pair)
    csv_out(out/"scores_by_seed.csv",by_seed)
    csv_out(out/"contrast_intervals.csv",contrasts)
    csv_out(out/"utility_models.csv",utility)
    pooled=[]
    for arm in ("initial",)+ARMS:
        uu=[r for r in utility if r["arm"]==arm] if arm!="initial" else [init_s["utility"]]
        assert len(uu)==(1 if arm=="initial" else 96)
        assert all(r["positions"]==uu[0]["positions"] and r["task_total"]==uu[0]["task_total"] and
                   r["rare_total"]==uu[0]["rare_total"] for r in uu)
        pooled.append(dict(arm=arm,models=len(uu),positions_each=uu[0]["positions"],rare_each=uu[0]["rare_total"],
                           tasks_each=uu[0]["task_total"],**pool(uu)))
    csv_out(out/"utility_summary.csv",pooled)
    comparisons=[]
    for w in ("plus","minus"):
        for p in pairs:
            for s in seeds:
                a,b=[models[p,w+"_"+suffix,s]["utility"] for suffix in ("raw","mixed")]
                pr=b["ppl"]/a["ppl"]
                task=(a["task_accuracy"]-b["task_accuracy"])*100
                rare=(a["rare_accuracy"]-b["rare_accuracy"])*100
                comparisons.append(dict(world=w,pair=p,seed=s,ppl_ratio=pr,task_loss_pp=task,rare_loss_pp=rare,
                    over_ppl=int(pr>1.02),over_task=int(task>1.),over_rare=int(rare>2.)))
    csv_out(out/"utility_pairs.csv",comparisons)
    counts=[]
    for w in ("plus","minus"):
        rows=[r for r in comparisons if r["world"]==w]
        counts.append(dict(world=w,matched=len(rows),**{f"mean_{k}":np.mean([r[k] for r in rows])
                           for k in ("ppl_ratio","task_loss_pp","rare_loss_pp")},
                           **{k:sum(r[k] for r in rows) for k in ("over_ppl","over_rare","over_task")}))
    csv_out(out/"utility_differences.csv",counts)
    dump(out/"statistics.json",dict(complete_pairs=32,replicates=10000,seed=20261222,
        unit="teacher pair; average seeds within pair; percentile bootstrap, descriptive only, no multiplicity guarantee",
        sign="exposure = plus - minus; control = raw - mixed; delta = exposure_raw - exposure_mixed",
        note="Subsets, canonical space-prefixed paths and candidate diagnostics are not H1 or deployment tests. Lower rank and PPL are better."))
    print("Verified",len(models),"models; generated",len(contrasts),"exploratory summaries")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/probe"))
    run(p.parse_args().out)
