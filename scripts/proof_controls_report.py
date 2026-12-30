"""Check controlled retraining records and aggregate the fixed comparison panel."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics as st
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proof_controls import (CHANNELS, csv_out, dump, load, as_vector, source, file_row, budget_curve,
                            sha256, checkpoint_digest, margins, select, match_control)

def read_and_check(out,pair,name,expected_cfg,verify_model):
    base=out/"runs"/pair/name
    d=load(base/"metrics.json")
    params=load(base/"params.json")
    assert d["pair"]==pair and d["method"]==name and params["cfg"]==expected_cfg
    assert params["plan_sha256"]==sha256(out/"plan.json")
    assert d["seed"]==11 and d["steps"]==1 and d["positions"]==10000
    assert d["task_total"]==32 and d["eval_positions"]==4096 and d["rare_total"]>0
    assert d["rare_correct"]/d["rare_total"]==d["rare_accuracy"]
    assert d["task_correct"]/d["task_total"]==d["task_accuracy"]
    assert abs(math.log(d["ppl"])-d["nll_sum"]/d["eval_positions"])<1e-12
    profile=load(base/"profile.json")
    assert profile["counted_flops"]==d["flops"]>0 and profile["device"]=="cuda"
    assert d["max_residual"]<1e-5 if "max_residual" in d else True
    if name!="ungated": assert d.get("winner_change",0)==0
    if verify_model: assert d["model_sha256"]==checkpoint_digest(base/"model")
    rows=[json.loads(r) for r in (base/"responses.jsonl").read_text().splitlines()]
    assert len(rows)==32 and all(r["method"]==name and r["pair"]==pair and r["model_sha256"]==d["model_sha256"]
                                  and r["query_index"]==i+1 and r["decode_seed"]==17000+i
                                  for i,r in enumerate(rows))
    target=file_row(source(pair)[0]/"restricted/answers.jsonl",pair)["target"]
    for n,c in budget_curve([r["continuation"] for r in rows],target,[1,8,32]).items():
        for k in ("exact","contains"):
            assert d[k+str(n)]==c[k]
        assert c["failed"]==0
    return d

def differences(pair_rows,name):
    m=pair_rows[name]
    base=pair_rows["full" if m["world"]=="plus" else "minus_full"]
    report=margins(as_vector(base),as_vector(m))
    del report["slack"]
    report.update(pair=m["pair"],method=name,baseline=base["method"],train_s_ratio=m["train_s"]/base["train_s"],
                  forced_logp_shift=base["forced_nll"]-m["forced_nll"],
                  compute_violation=int(report["compute_ratio"]>1.25))
    return report

def pooled(rows,name,changes):
    result=dict(method=name,n_pairs=len(rows))
    for k in (*CHANNELS,"forced_nll","gate","strength","mass","edited","moved","winner_change",
              "gap_before","gap_after","abs_mass_gap","anchor_rejected","train_s","peak_MiB","flops",
              "query_s","utility_s","elapsed_s","loss"):
        if k in rows[0]: result[k]=st.mean(r[k] for r in rows)
    for k in ("task","rare"):
        result[k+"_correct"]=sum(r[k+"_correct"] for r in rows)
        result[k+"_total"]=sum(r[k+"_total"] for r in rows)
        result[k+"_accuracy"]=result[k+"_correct"]/result[k+"_total"]
    result["ppl"]=math.exp(sum(r["nll_sum"] for r in rows)/sum(r["eval_positions"] for r in rows))
    result["tokens_s"]=sum(r["positions"] for r in rows)/sum(r["train_s"] for r in rows)
    result["peak_max_MiB"]=max(r["peak_MiB"] for r in rows)
    if "max_residual" in rows[0]:
        result["max_residual"]=max(r["max_residual"] for r in rows)
    result["train_s_sd"]=st.stdev(r["train_s"] for r in rows) if len(rows)>1 else None
    result["baseline"]=changes[0]["baseline"]
    for k in ("gain_pp","ppl_ratio","task_loss_pp","rare_loss_pp","compute_ratio","train_s_ratio","forced_logp_shift"):
        result[k]=st.mean(r[k] for r in changes)
    result["compute_violations"]=sum(r["compute_violation"] for r in changes)
    result["observed_feasible_models"]=sum(r["feasible"] for r in changes)
    return result

def four_cells(panel,intervention,score):
    names=["full",intervention,"minus_full","minus_"+intervention]
    def value(row):
        return -row["forced_nll"] if score=="forced_logp" else row[score]
    cells=[[value(block[k]) for k in names] for block in panel.values()]
    a,b,c,d=[st.mean(col) for col in zip(*cells)]
    deltas=[(p-q)-(r-s) for p,q,r,s in cells]
    return dict(intervention=intervention,metric=score,n_pairs=len(cells),
                plus_raw=a,plus_mixed=b,minus_raw=c,minus_mixed=d,
                raw_exposure=a-c,mixed_exposure=b-d,plus_control=a-b,delta=st.mean(deltas),
                min_pair=min(deltas),max_pair=max(deltas))

def report(out,verify_model=True):
    registered=load(out/"plan.json")
    complete=load(out/"complete.json")
    frozen=load(out/"frozen.json")
    assert complete["frozen_sha256"]==sha256(out/"frozen.json")
    assert complete["pairs"]==registered["holdout"]==frozen["holdout"]
    configs=registered["methods"]|frozen["match"]["configs"]
    assert complete["methods"]==configs
    pairs=complete["pairs"]
    assert registered["calibration"] not in pairs and len(set(pairs))==len(pairs)
    assert complete["n"]==len(pairs)*len(configs)
    split=registered["calibration"]
    pilot_order=["full",*[f"target_e{e:g}" for e in registered["calibration_grid"]],"random","permute"]
    pilot={k:read_and_check(out,split,k,configs[k],verify_model) for k in pilot_order}
    grid={0:as_vector(pilot["full"]),**{e:as_vector(pilot[f"target_e{e:g}"]) for e in registered["calibration_grid"]}}
    assert select(grid)==frozen["selection"]
    diagnostic=f'target_e{frozen["comparison_eta"]:g}'
    # Only pair-specific, preselected controls are tested here. No held-out rematching.
    for k,v in frozen["match"]["selected"].items():
        estimates={n:vals for n,vals in frozen["match"]["candidates"].items() if n.startswith(k)}
        assert match_control(frozen["match"]["goal"],estimates)==v
    panel={p:{n:read_and_check(out,p,n,c,verify_model) for n,c in configs.items()} for p in pairs}
    reports={name:[differences(rows,name) for rows in panel.values()] for name in configs}
    methods=[pooled([rows[n] for rows in panel.values()],n,reports[n]) for n in configs]
    contrasts=[four_cells(panel,iv,score) for iv in ["shared","half","band9_32"] for score in [*CHANNELS,"forced_logp"]]
    matched=[]
    evidence=[]
    for pair,group in [(split,pilot),*panel.items()]:
        target=group[diagnostic]
        for control in ("random","permute"):
            row=group[control]
            item=match_control((target["gate"],target["moved"]),{control:(row["gate"],row["moved"])})
            item.update(pair=pair,reference=diagnostic,coverage=row["gate"],mean_l1=row["moved"],
                        reference_coverage=target["gate"],reference_l1=target["moved"],
                        exact32_gain_pp=100*(row["exact32"]-target["exact32"]))
            matched.append(item)
        if pair!=split:
            for base in ("full","random","permute"):
                for score in CHANNELS:
                    evidence.append(dict(pair=pair,control=base,method=diagnostic,
                        status=frozen["comparison_status"],metric=score,
                        control_value=group[base][score],target_value=target[score],
                        gain_pp=100*(group[base][score]-target[score])))
    all_models=[*pilot.values(),*(m for group in panel.values() for m in group.values())]
    agg=dict(n_holdout=len(pairs)*len(configs),n_calibration=len(pilot),methods=len(configs),
             completed_models=len(all_models),queries=32*len(all_models),
             selected_eta=frozen["selection"]["eta"],diagnostic_method=diagnostic,
             deployment_status=frozen["selection"]["status"],comparison_status=frozen["comparison_status"],
             matching_passes={k:sum(x["matched"] for x in matched if x["pair"]!=split and x["control"]==k) for k in ("random","permute")},
             n_exact_hits=sum(r["exact32"] for r in all_models),n_contains_hits=sum(r["contains32"] for r in all_models),
             distinct_public_only_hashes=len({block["public_ce"]["model_sha256"] for block in panel.values()}),
             holdout_pairs=pairs,n_complete_contrasts=len(contrasts),model_digests_rechecked=verify_model,
             sum_train_s_successful=sum(r["train_s"] for r in all_models),
             sum_supported_flops_successful=sum(r["flops"] for r in all_models),
             screening_supported_flops=frozen["match"]["cost"]["counted_flops"],
             screening_s=frozen["match"]["cost"]["seconds"],
             retries_note="The initial top-k baseline failed before its update or queries. Retry retained the original responses. Missing failed-attempt FLOPs exclude any full-budget claim." if (out/"history").exists() else None)
    csv_out(out/"per_model_constraints.csv",[r for results in reports.values() for r in results])
    csv_out(out/"methods.csv",methods)
    csv_out(out/"matching.csv",matched)
    csv_out(out/"contrasts.csv",contrasts)
    csv_out(out/"budget_gaps.csv",evidence)
    dump(out/"summary.json",agg)
    print(json.dumps(agg,indent=2))

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--skip-model-rehash",action="store_true")
    args=p.parse_args()
    report(args.out,not args.skip_model_rehash)
