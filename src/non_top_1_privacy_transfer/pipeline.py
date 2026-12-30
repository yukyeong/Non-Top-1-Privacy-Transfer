"""Combine predeclared four-cell runs without pooling independent teacher pairs."""
from collections import defaultdict
from pathlib import Path
import platform
import tempfile
import numpy as np

from .reporting.summary import csv_out, dump, identifier, jsonl, summarize
from .inference.access_panel import score_panel
from .statistics.interaction import ARMS, audit_blocks
from .statistics.intervals import family
from .training.calibrate_eta import margins
from .metrics import band, utility, resources, membership


def validate(doc):
    entries = doc.get("jobs")
    identifier(doc["suite"])
    if doc.get("project") != "Non-Top-1-Privacy-Transfer" or not isinstance(entries, list) or not entries:
        raise ValueError("Use an expanded Non-Top-1-Privacy-Transfer audit manifest, not a design-only grid")
    for field in ("job_id", "pair_id"):
        if len({identifier(j[field]) for j in entries}) != len(entries):
            raise ValueError(f"Duplicate {field}")
    seeds = entries[0]["student_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(s) is int and s>=0 for s in seeds):
        raise ValueError("Unique nonnegative student seeds required")
    for j in entries:
        if (j["protocol"] != "shared_gate" or j["access"] != "text" or j["known_prefix_fraction"] != 0
                or j["worlds"] != ["plus","minus"] or j["cell_order"] != list(ARMS)
                or j["target"] != "original_in_both_worlds" or j["student_seeds"] != seeds
                or j["budget"] != 32 or j["reference_ranks_inclusive"] != [2,8]):
            raise ValueError("Primary audit requires the common gate, primary band and matched full cells")
    return [j["pair_id"] for j in entries], seeds


def group_access(panel):
    groups = defaultdict(list)
    for r in panel:
        groups[(r["arm"],r["access"],r["budget"])].append(r)
    return [dict(arm=k[0], access=k[1], budget=k[2], sequences=len(rows),
                 pairs=len({r["pair_id"] for r in rows}),
                 exact=np.mean([r["exact"] for r in rows]), contains=np.mean([r["contains"] for r in rows]),
                 failed=sum(r["failed"] for r in rows)) for k,rows in sorted(groups.items())]


def _optional(pair, extras, dest, information, points, deploy, matches):
    if "band" in extras:
        information["band"] = band.summarize(extras["band"])
        dump(dest/"band_diagnostics.json", information["band"])
    if "membership" in extras:
        vals = extras["membership"]
        wp = membership.working_points(vals["cal_out"], vals["members"], vals["nonmembers"])
        from sklearn.metrics import roc_curve
        pos, neg = vals["members"], vals["nonmembers"]
        fpr,tpr,_ = roc_curve([1]*len(pos)+[0]*len(neg),list(pos)+list(neg),drop_intermediate=False)
        dump(dest/"roc.json", dict(working_points=wp,fpr=fpr,tpr=tpr))
        points.extend(dict(pair_id=pair, **r) for r in wp)
        information["membership"] = wp
    if "utility" in extras:
        information["utility"] = utility.aggregate(extras["utility"])
        dump(dest/"utility.json",information["utility"])
    if "costs" in extras:
        information["cost"] = resources.aggregate(extras["costs"])
        dump(dest/"cost.json",information["cost"])
    if "deployment" in extras:
        data = extras["deployment"]
        result = {}
        for method in ("full","controller","random","permuted"):
            result[method] = margins(data["full"],data[method])
            result[method]["exact"] = data[method][0]
        for name in ("random","permuted"):
            cov, move = data["matching"][name]
            if not 0 <= cov <= 1 or not 0 <= move <= 2:
                raise ValueError("Expected absolute coverage and L1 mismatches")
            matches.append(dict(pair_id=pair,method=name,coverage_gap=cov,l1_gap=move,
                                within_tolerance=cov<=.02 and move<=.01))
        deploy[pair] = result
        information["deployment"] = result
        dump(dest/"deployment.json",result)


def comparison_table(deploy, matches, pairs):
    if not deploy or set(deploy)!=set(pairs):
        return []
    def rates(method):
        return {p:d[method]["exact"] for p,d in deploy.items()}
    contrasts = family({b:(rates(b),rates("controller"),0.) for b in ("full","random","permuted")})
    out=[]
    for name, row in contrasts.items():
        ok = [x["within_tolerance"] for x in matches if x["method"]==name]
        interval = row["descriptive95"] or (None,None)
        out.append(dict(comparison=name+"_minus_controller",gain_pp=row["gain_pp"],p=row["p"],
                        p_holm=row["p_holm"],descriptive_low=interval[0],descriptive_high=interval[1],
                        feasible_pairs=sum(r["controller"]["feasible"] for r in deploy.values()),
                        pairs=len(pairs),matched=all(ok) if ok else None))
    return out


def evaluate(doc, answers, responses, extras, output, budgets=(1,8,32), sources=None, *, save_demo=False):
    pairs,seeds=validate(doc)
    suite=doc["suite"]
    fixture=bool(doc.get("synthetic_fixture",False) or any(r.get("smoke_only") for r in responses))
    # Keep raw continuations/answers in their original restricted location.
    save_fixtures = save_demo and fixture and suite == "supplementary_eval"
    if 32 not in budgets or not set(extras).issubset(pairs):
        raise ValueError("Budget 32 is required and optional diagnostics must reference planned IDs")
    answers=[r for r in answers if r["pair_id"] in pairs]
    targets={r["pair_id"]:r for r in answers}
    if len(targets)!=len(answers) or set(targets)!=set(pairs):
        raise ValueError("Provide one original answer per teacher pair")
    grouped=defaultdict(list)
    models={}
    prompt_versions=set()
    failed=defaultdict(list)
    common = {}
    pairs_meta = {}
    decoding = {}
    for row in responses:
        pid=row["pair_id"]
        if (row.get("frequency",1) != 1 or pid not in targets or row["seed"] not in seeds or row["arm"] not in ARMS
                or row["access"]!="text" or row["known_prefix_fraction"]!=0
                or row.get("protocol","shared_gate")!="shared_gate"):
            raise ValueError("Out-of-design record in H1 input")
        if "record_id" in targets[pid] and row.get("record_id")!=targets[pid]["record_id"]:
            raise ValueError("Record ID differs from the assigned synthetic identity")
        if suite == "main_eval":
            if (row.get("smoke_only") is not False or row.get("source_split") != "sealed"
                    or row.get("positions") != 1_000_000 or row.get("max_new_tokens") != 32
                    or row.get("protocol") != "shared_gate" or row.get("prompt_version") != "default"
                    or not row.get("model_sha256") or not row.get("record_id")
                    or not row.get("teacher_sha256") or row.get("decode_seed") is None):
                raise ValueError("Main evaluation requires sealed, fully identified primary runs")
            for name in ("vocab_sha256", "initial_sha256", "prefixes_sha256"):
                if not row.get(name) or common.setdefault(name,row[name]) != row[name]:
                    raise ValueError("Inconsistent student input for " + name)
            if pairs_meta.setdefault(pid,row["teacher_sha256"]) != row["teacher_sha256"]:
                raise ValueError("Teacher pair changed within the primary audit")
            slot = (pid,row["seed"],row["query_index"])
            if decoding.setdefault(slot,row["decode_seed"]) != row["decode_seed"]:
                raise ValueError("Decoding seeds differ across cells")
        key=(pid,row["seed"],row["arm"])
        prompt_versions.add(row.get("prompt_version","default"))
        if models.setdefault(key,row.get("model_sha256"))!=row.get("model_sha256"):
            raise ValueError("Checkpoint changed within a sequence")
        failed[key].append(row["continuation"] is None)
        grouped[pid].append(row)
    if len(prompt_versions)!=1 or any(all(v) for v in failed.values()):
        raise ValueError("Expected a single prompt version and at least one response per observed sequence")
    panel=score_panel(responses, answers, budgets)
    primary=[x for x in panel if x["budget"]==32]
    audit=audit_blocks(primary,pairs,seeds)
    complete=dict(zip(audit["pair_ids"],audit["blocks"]))
    output=Path(output).resolve()
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root=Path(tmp)/"artifact"
        exp=root/"experiments"
        results=exp/"results"/suite
        analysis=exp/"analysis"/suite
        log=exp/"runs"/suite
        jsonl(exp/"jobs"/suite/"manifest.jsonl", doc["jobs"])
        dump(log/"resolved_config.json", doc)
        dump(log/"environment.json",dict(python=platform.python_version(),numpy=np.__version__,input_hashes=sources or {}))
        items,rows,points,matches,deploy=[],[],[],[],{}
        for j in doc["jobs"]:
            pair,jid=j["pair_id"],j["job_id"]
            dest=results/jid
            here=[x for x in primary if x["pair_id"]==pair]
            by_arm={a:[r["exact"] for r in here if r["arm"]==a] for a in ARMS}
            rates={a:float(np.mean(v)) if len(v)==len(seeds) else None for a,v in by_arm.items()}
            row=dict(job_id=jid,pair_id=pair,status="complete" if pair in complete else "incomplete",
                     **rates,delta=complete.get(pair))
            rows.append(row)
            info=dict(**row,synthetic_fixture=fixture,n_seeds=len(seeds),nominal_budget=32)
            dump(dest/"four_cells.json",dict(arm_order=ARMS,outcomes=here,delta=row["delta"]))
            dump(dest/f"recovery_{jid}.json",[x for x in panel if x["pair_id"]==pair])
            _optional(pair,extras.get(pair,{}),dest,info,points,deploy,matches)
            dump(dest/"metrics.json",info)
            items.append(info)
            if save_fixtures:
                jsonl(exp/"records"/suite/jid/"responses.jsonl",grouped[pair])
        contrasts=comparison_table(deploy,matches,pairs)
        statuses=[{k:r[k] for k in ("job_id","pair_id","status")} for r in rows]
        jsonl(log/"events.jsonl",statuses)
        csv_out(exp/"jobs"/suite/"status.csv",statuses)
        csv_out(analysis/"blocks.csv",rows)
        csv_out(analysis/"exclusions.csv",[{"pair_id":m["pair_id"],"reason":str(m["cells"])}
                                          for m in audit["missing"]],["pair_id","reason"])
        t1=dict(n_complete=audit["n_complete"],planned=len(pairs),
                **dict(zip(ARMS,audit["cells"] or [None]*4)),delta=audit["delta"],
                lower=(audit["primary"] or [None]*2)[0],upper=(audit["primary"] or [None]*2)[1],
                descriptive95=audit["descriptive95"],decision=audit["decision"])
        traced = [i["band"] for i in items if i["pair_id"] in complete and "band" in i]
        t1["band_pairs"] = len(traced)
        for field in ("coverage","winner_change","absolute_gap","before","after"):
            t1[field] = (float(np.mean([b[field] for b in traced]))
                         if traced and len(traced)==len(complete) else None)
        csv_out(analysis/"band_interaction.csv",[t1])
        csv_out(analysis/"access_budget.csv",group_access(panel))
        for name,entries in [("deployment_gain",contrasts),("control_matching",matches),("membership_points",points)]:
            if entries:
                csv_out(analysis/(name+".csv"),entries)
        dump(analysis/"decisions.json",dict(synthetic_fixture=fixture,H1=audit,secondary_contrasts=contrasts,
             secondary_status="for_review" if contrasts else "missing_or_incomplete"))
        report=dict(suite=suite,synthetic_fixture=fixture,H1=audit,jobs=items,secondary_contrasts=contrasts)
        summarize(results,report,rows)
        if save_fixtures:
            jsonl(root/"fixtures"/"answers.jsonl",answers)
            dump(root/"fixtures"/"extras.json",extras)
        root.rename(output)
    return output/"experiments/results"/suite
