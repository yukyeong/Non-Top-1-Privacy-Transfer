"""Join exact recovery, paired interventions, utility and counted operations per pair."""
from collections import defaultdict
from statistics import mean
from math import exp
from pathlib import Path
from non_top_1_privacy_transfer.reporting.summary import load,dump,csv_out
from non_top_1_privacy_transfer.training.calibrate_eta import margins
from export_compute import measured_count


def deployment_report(root,rows,utility,seeds):
    methods={"full","controller","random","permute"}
    data=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        if r["world"]=="plus" and r["method"] in methods:
            data[r["pair_id"]][r["method"]][r["seed"]]=r
    utils={(r["pair_id"],r["method"],r["seed"]):r for r in utility if r["world"]=="plus"}
    output={}
    report=[]
    for pid,by_method in data.items():
        if "controller" not in by_method:
            continue
        measurements={}
        matched={}
        costs={}
        for name,group in by_method.items():
            if set(group)!=set(seeds):
                raise ValueError("Incomplete deployment seed block")
            got=[utils.get((pid,name,s)) for s in seeds]
            reason=None
            try:
                counts=[measured_count(load(Path(group[s]["model"])/"run_metadata.json")) for s in seeds]
                costs[name]=counts
            except ValueError:
                reason="missing_training_compute"
            if any(u is None or not u["task_total"] or not u["rare_total"] for u in got):
                reason="missing_utility"
            exact=mean(r["exact"] for r in group.values())
            if not reason:
                def total(field):
                    return sum(u[field] for u in got)
                measurements[name]=[exact, exp(total("nll_sum")/total("positions")),
                                    total("task_correct")/total("task_total"),
                                    total("rare_correct")/total("rare_total"),mean(counts)]
            if name in ("random","permute"):
                target=by_method["controller"]
                gaps=[abs(mean(group[s][k] for s in seeds)-mean(target[s][k] for s in seeds))
                      for k in ("gate","mean_l1")]
                matched[name]=gaps
            report.append(dict(pair_id=pid,method=name,exact=exact,missing=reason))
        for row in report:
            if row["pair_id"]!=pid:
                continue
            m=row["method"]
            if m in matched:
                g,l=matched[m]
                row.update(coverage_gap=g,l1_gap=l,matched=g<=.02 and l<=.01)
            if m in measurements and "full" in measurements:
                diagnostics=margins(measurements["full"],measurements[m])
                diagnostics.pop("slack")
                row.update(diagnostics)
                row["all_models_within_cost"]=all(a<=1.25*b for a,b in zip(costs[m],costs["full"]))
        if set(measurements)==methods:
            def fix(k):
                return "permuted" if k=="permute" else k
            output[pid]=dict(deployment={**{fix(k):v for k,v in measurements.items()},
                           "matching":{fix(k):v for k,v in matched.items()}},
                         utility=[utils[pid,"controller",s] for s in seeds])
    if report:
        csv_out(root/"analysis/deployment_diagnostics.csv",report)
    if output and len(output)==len(data):
        dump(root/"analysis/deployment_extras.json",output)
