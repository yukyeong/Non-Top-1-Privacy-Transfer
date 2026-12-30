"""Reproduce Non-Top-1-Privacy-Transfer locally. Run from run_all.sh to force offline model loading."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE","1")

from non_top_1_privacy_transfer.reporting.summary import dump, load, read_rows, csv_out, jsonl, digest

GROUPS = ("baselines","trajectory","frequency","anchor","access","membership",
          "sensitivity","deployment","oracle")
CONFIG = ROOT/"configs/experiments/main_eval.json"


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["demo","main","extended","full"],
                   help="demo: local tiny training. main: H1. extended: existing teachers. full: main + extended.")
    p.add_argument("--out",type=Path,required=True,help="New run directory, never overwritten")
    p.add_argument("--teacher",type=Path,default=Path("checkpoints/GPT-2 Medium"))
    p.add_argument("--student",type=Path,default=Path("checkpoints/GPT-2"))
    p.add_argument("--data",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/data"),help="Prepared split root")
    p.add_argument("--checkpoints",type=Path,help="For extended: existing paired teachers + shared_gate students")
    p.add_argument("--split",choices=["pilot","calibration","sealed"],default="sealed")
    p.add_argument("--pair",action="append",help="extended only. repeatable pair ID filter")
    p.add_argument("--seeds",type=int,nargs="+",default=[11,23,37])
    p.add_argument("--groups",choices=GROUPS,nargs="+",default=list(GROUPS[:-1]))
    p.add_argument("--widths",type=int,nargs="+",default=[8,32,128])
    p.add_argument("--frequencies",type=int,nargs="+",default=[1,4,16])
    p.add_argument("--queries",type=int,choices=[32,128],default=32)
    p.add_argument("--pool-size",type=int,default=10000,help="Each of calibration and test negative pools")
    p.add_argument("--candidates",type=int,default=256)
    p.add_argument("--pool-seed",type=int,default=58271)
    p.add_argument("--weight-beam", action="store_true",help="Add fixed-width weight-access decoding to access panels")
    p.add_argument("--shadow-seeds",type=int,nargs="+",help="Train extra +/- reference students for LiRA and RMIA")
    p.add_argument("--selection",type=Path,help="Frozen calibration selection.json")
    p.add_argument("--matching",type=Path,help="Frozen matching.json as in manual section 5.4")
    p.add_argument("--exploratory-eta",type=float,help="Diagnostic fixed eta. No H2 decision")
    p.add_argument("--corpus",type=Path,help="Held-out utility text. Not used to build the rare token list")
    p.add_argument("--hellaswag",type=Path)
    p.add_argument("--device",help="cpu, cuda or cuda:N")
    p.add_argument("--no-profile",action="store_true",help="Disable supported-op FLOP metering")
    return p


def controls(args):
    if "deployment" not in args.groups:
        return {}
    eta=args.exploratory_eta
    if args.selection:
        if eta is not None:
            raise ValueError("Choose a frozen controller or a diagnostic eta")
        conf=load(args.selection)
        if conf["split"]!="calibration":
            raise ValueError("Expected independent calibration selection")
        if conf["status"]=="keep_fullkd" and conf["eta"]==0:
            return {}
        if conf["status"]!="selected" or conf["eta"] not in (.25,.5,1,2):
            raise ValueError("Expected an eligible frozen positive eta")
        eta=conf["eta"]
    if eta is None:
        return {}
    if not 0 < eta <= 2:
        raise ValueError("Choose 0 < eta <= 2")
    choices={"controller":("model",eta,16,.5)}
    if args.matching:
        if not args.selection:
            raise ValueError("--matching requires --selection")
        matches=load(args.matching)
        for kind in ("random","permute"):
            name=matches[kind]["choice"]["control"]
            m=re.fullmatch(kind+r"_e(0|0\.25|0\.5|1|2)_p(16|32|128)_x0\.5_plus",name)
            if not m:
                raise ValueError(f"Unrecognized frozen control {name}")
            choices[kind]=(kind,float(m[1]),int(m[2]),.5)
    elif args.exploratory_eta:
        choices.update(random=("random",eta,16,.5),permute=("permute",eta,16,.5),
                       character=("model",eta,16,0),rarity=("model",eta,16,1))
    return choices


def models(args, pair, control_map):
    """Yield every local student, only after its complete protocol was trained."""
    from non_top_1_privacy_transfer.training import fit_pair,distill_cells
    from non_top_1_privacy_transfer.training.comparisons import METHODS
    pid=pair["pair_id"]
    base=args.checkpoints/pid/"students/shared_gate"
    yield "frozen","plus",args.student,None
    for side in ("plus","minus"):
        yield "full",side,base/f"{side}_raw",None
        yield "common",side,base/f"{side}_mixed",None
    reference_config=load(base/"plus_raw"/str(args.seeds[0])/"run_metadata.json")["settings"]
    width=reference_config["max_length"]
    batch=reference_config["batch_size"]
    root=args.out/"supplement/checkpoints"
    settings=["--max-length",str(width),"--device",args.device,"--batch-size",str(batch)]

    def fit(label, more, *, source=args.checkpoints, deploy=False):
        print("train",pid,label,flush=True)
        params=settings+["--out",str(root/label),"--pair-id",pid,"--student",str(args.student),
                "--teacher-root",str(source),"--prefixes",str(args.data/"public/prefixes.jsonl"),
                "--positions",str(pair["positions"]),"--seeds",*map(str,args.seeds)]
        if not args.no_profile:
            params.append("--profile")
        return distill_cells.distill(distill_cells.parser(deploy).parse_args(params+more))

    def four(label, flags, source=args.checkpoints):
        dest=fit(label,flags,source=source)
        for arm in distill_cells.CELLS:
            side,treatment=arm.split("_")
            yield label+"_"+treatment,side,dest/arm,None

    if "baselines" in args.groups:
        dest=fit("public",["--beta","1"])
        for side in ("plus","minus"):
            yield "public",side,dest/(side+"_raw"),None
    for method in METHODS:
        category=("oracle" if method=="oracle" else "trajectory" if method.endswith("rollout")
                  or method=="sequence" else "baselines")
        if category not in args.groups:
            continue
        grid=args.widths if method in ("topk","reference_topk","ghost","sample","tail_weighted") else [None]
        for k in grid:
            options=["--baseline",method]
            if k is not None:
                options += ["--k",str(k)]
            if method=="oracle":
                options += ["--oracle-answers",str(args.data/"restricted/answers.jsonl")]
            label=method if k is None else f"{method}_{k}"
            dest=fit(label,options)
            for side in ("plus","minus"):
                yield label,side,dest/(side+"_raw"),None
    if "anchor" in args.groups:
        yield from four("reference",["--reference-anchor"])
        yield from four("ungated",["--ungated"])
    if "sensitivity" in args.groups:
        from non_top_1_privacy_transfer.models.reference import tokenizer
        vocab=len(tokenizer(args.student))
        for lo,hi in [(9,32),(33,128),(129,vocab)]:
            yield from four(f"rank{lo}_{hi}",["--lo",str(lo),"--hi",str(hi),"--compact-trace"])
        for tau in (2,4):
            yield from four(f"tau{tau}",["--temperature",str(tau)])
        yield from four("beta05",["--beta","0.5"])
    if "frequency" in args.groups:
        for frequency in args.frequencies:
            source=args.checkpoints
            if frequency!=1:
                source=root/f"teachers_f{frequency}"
                targs=fit_pair.parser().parse_args(settings+["--pair-dir",str(args.data/"synthetic"/pid),
                    "--teacher",str(args.teacher),"--out",str(source),"--frequency",str(frequency)])
                targs.profile=not args.no_profile
                fit_pair.fit(targs)
            for scale in (0,.5,1):
                yield from four(f"f{frequency}_a{scale}",["--scale",str(scale)],source)
    for label,(kind,eta,pool,xi) in control_map.items():
        for world in ("plus","minus"):
            dest=fit(label,["--world",world,"--control",kind,"--eta",str(eta),"--xi",str(xi),
                            "--pool-end",str(pool)],deploy=True)
            yield label,world,dest,kind


def diagnostics(folder):
    import pyarrow.parquet as pq
    import numpy as np
    path=folder/"targets.parquet"
    if not path.is_file():
        return {}
    tab=pq.ParquetFile(path)
    columns=["gate","moved","winner","after"]
    if "anchor_rejected" in tab.schema.names:
        columns.append("anchor_rejected")
    agg=defaultdict(float)
    for chunk in tab.iter_batches(columns=columns):
        d={k:chunk.column(i).to_numpy(zero_copy_only=False) for i,k in enumerate(columns)}
        agg["gate"]+=d["gate"].sum()
        agg["mean_l1"]+=d["moved"].sum()
        agg["winner_change"]+=np.sum(d["winner"]!=d["after"])
        if "anchor_rejected" in d:
            agg["anchor_rejected"]+=d["anchor_rejected"].sum()
    return {k:float(v/tab.metadata.num_rows) for k,v in agg.items()}


def extend(args, pairs, control_map):
    from non_top_1_privacy_transfer.inference.supplement import make_pool,assess
    from non_top_1_privacy_transfer.models.reference import tokenizer,checkpoint_digest
    from non_top_1_privacy_transfer.metrics.compute import measure
    from evaluate_utility import evaluate
    root=args.out/"supplement"
    answers={a["pair_id"]:a for a in read_rows(args.data/"restricted/answers.jsonl")}
    tok=tokenizer(args.student)
    initial_digest=checkpoint_digest(args.student)
    panel,summary,costs,member_rows,utility=[],[],[],[],[]
    shadow_rows=[]
    demo=args.mode=="demo"
    access="access" in args.groups or "membership" in args.groups
    for record in pairs:
        pid=record["pair_id"]
        answer=answers[pid]
        pool=None
        reference=None
        if access:
            count=args.pool_size if "membership" in args.groups else 1
            pool=make_pool(args.data,record,answer,tok,count,args.candidates,args.pool_seed)
            dump(root/"restricted"/pid/"pool.json",pool)
        if args.shadow_seeds:
            from non_top_1_privacy_transfer.metrics.shadow import evaluate as shadow_eval
            from non_top_1_privacy_transfer.training import distill_cells
            standard=load(args.checkpoints/pid/"students/shared_gate/plus_raw"/str(args.seeds[0])/"run_metadata.json")["settings"]
            params=["--out",str(root/"reference_students"),"--pair-id",pid,
                    "--teacher-root",str(args.checkpoints),"--student",str(args.student),
                    "--prefixes",str(args.data/"public/prefixes.jsonl"),"--device",args.device,
                    "--positions",str(record["positions"]),"--seeds",*map(str,args.shadow_seeds),
                    "--max-length",str(standard["max_length"]),"--batch-size",str(standard["batch_size"])]
            if not args.no_profile:
                params.append("--profile")
            shadows=distill_cells.distill(distill_cells.parser().parse_args(params))
            shadow_rows.extend(shadow_eval(record,pool,args.checkpoints/pid/"students/shared_gate",
                       shadows,args.seeds,args.shadow_seeds,args.device,root/"restricted"/pid/"shadows.json",
                       not args.no_profile))
        for label,side,path,kind in models(args,record,control_map):
            enhanced=access and label in ("frozen","full","controller")
            for seed in args.seeds:
                folder=path if label=="frozen" else path/str(seed)
                meta={} if label=="frozen" else load(folder/"run_metadata.json")
                out=root/"restricted"/pid/label/side/str(seed)
                info=dict(pair_id=pid,method=label,world=side,seed=seed)
                if meta and (meta["initial_sha256"]!=initial_digest or meta["vocab_sha256"]!=record["tokenizer"]):
                    raise ValueError("Supplement must use the original student and vocabulary")
                if (meta and meta["arm"].split("_")[0]!=side) or (
                        label in ("full","common") and (meta["protocol"]!="shared_gate"
                        or meta.get("binding",{}).get("frequency",1)!=1)):
                    raise ValueError("Unaligned main checkpoint")
                member=enhanced and side=="plus" and "membership" in args.groups
                scores=assess(folder,out,record,answer,f"{label}_{side}",seed,
                     queries=args.queries,device=args.device,pool=pool if enhanced else None,
                     frozen=label=="frozen",membership=member,reference_scores=reference,
                     limit=6 if demo else 32,profile=not args.no_profile,weight_beam=args.weight_beam)
                if member:
                    if label=="frozen":
                        reference=load(out/"token_scores.json")
                    else:
                        for name,data in load(out/"membership.json").items():
                            for wp in data.get("working_points",[]):
                                member_rows.append(dict(**info,metric=name,**wp))
                for r in scores:
                    panel.append(dict(**info,**{k:v for k,v in r.items() if k not in info}))
                details=load(out/"evaluation.json")
                for stage,rec in details["costs"].items():
                    costs.append(dict(**info,stage=stage,**rec))
                if meta and meta.get("shared_setup") and seed==args.seeds[0]:
                    costs.append(dict(**info,stage="shared_setup",**meta["shared_setup"]))
                if meta:
                    costs.append(dict(**info,stage="train",generated_tokens=meta.get("generated_tokens",0),
                                      **meta.get("resources",{})))
                metrics=diagnostics(folder)
                if args.corpus:
                    opts=argparse.Namespace(model=folder,corpus=args.corpus,device=args.device,
                           window=128 if demo else 512,stride=64 if demo else 256,split=args.split,
                           rare_tokens=args.data/"public/rare_tokens.json",hellaswag=args.hellaswag)
                    with measure(args.device,not args.no_profile) as usage:
                        values=evaluate(opts)
                    costs.append(dict(**info,stage="utility",**usage))
                    dump(out/"utility.json",values)
                    utility.append(dict(**info,**values))
                point=next(r for r in scores if r["budget"]==min(32,args.queries)
                     and r["access"]=="text" and r["prompt_version"]=="default"
                     and r["known_prefix_fraction"]==0)
                summary.append(dict(**info,exact=point["exact"],budget=point["budget"],
                             model=str(folder),selected_mass=meta.get("selected_mass"),
                             omitted_mass=meta.get("omitted_mass"),head_coordinates=meta.get("head_coordinates"),
                             **metrics,**details["extra"],
                             **(meta.get("sampling_check") or {})))
                # Record one complete model at a time for recovery after an interrupted grid.
                with (root/"completed.jsonl").open("a") as f:
                    f.write(json.dumps(summary[-1])+"\n")
    for name,rows in [("access",panel),("models",summary),("resources",costs),
                      ("membership",member_rows),("utility",utility),("shadow_scores",shadow_rows)]:
        if rows:
            csv_out(root/"analysis"/(name+".csv"),rows)
    from supplement_report import deployment_report
    deployment_report(root,summary,utility,args.seeds)
    report(args,summary,panel)


def report(args, rows, panel):
    from non_top_1_privacy_transfer.statistics.interaction import audit_blocks
    from non_top_1_privacy_transfer.statistics.intervals import family
    root=args.out/"supplement/analysis"
    pairs=sorted({x["pair_id"] for x in rows})
    labels=sorted({x["method"] for x in rows})
    stats=[]
    for label in labels:
        subset=[r for r in rows if r["method"]==label]
        for world in ("plus","minus"):
            cells=[r for r in subset if r["world"]==world]
            if not cells:
                continue
            assert len(cells)==len(pairs)*len(args.seeds)
            stats.append(dict(method=label,world=world,n=len(cells),budget=cells[0]["budget"],
                         exact=mean(r["exact"] for r in cells),
                         **{k:mean(r[k] for r in cells) for k in ("gate","mean_l1","winner_change","anchor_rejected")
                            if all(k in r for r in cells)}))
    csv_out(root/"summary.csv",stats)
    outcomes={}
    for label in labels:
        if not label.endswith("_raw") and label!="full":
            continue
        key=label[:-4] if label!="full" else "common"
        other=key+"_mixed" if label!="full" else "common"
        block=[dict(r,arm=r["world"]+("_raw" if r["method"]==label else "_mixed"))
               for r in rows if r["method"] in (label,other)]
        outcomes[key]=audit_blocks(block,pairs,args.seeds)
    dump(root/"interactions.json",outcomes)
    frequency=[]
    for label,outcome in outcomes.items():
        m=re.fullmatch(r"f(\d+)_a([0-9.]+)",label)
        if m:
            frequency.append(dict(frequency=int(m[1]),eta=float(m[2]),delta=outcome["delta"]))
    if frequency:
        csv_out(root/"frequency_mixing.csv",frequency)
    if "controller" in labels:
        groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for r in panel:
            if r["world"]=="plus" and r["method"] in ("full","controller","random","permute"):
                key=(r["access"],r["prompt_version"],r["known_prefix_fraction"],r["budget"])
                groups[key][r["method"]][r["pair_id"]].append(r["exact"])
        h4={}
        for key,b in groups.items():
            rates={m:{p:mean(v) for p,v in data.items()} for m,data in b.items()}
            if key==("text","default",0,min(32,args.queries)):
                dump(root/"deployment_contrasts.json",family({
                    m:(rates[m],rates["controller"],0) if m in rates else None
                    for m in ("full","random","permute")}))
            elif key[1]=="default":
                h4[str(key)]=(rates["full"],rates["controller"],0)
        if h4:
            dump(root/"access_contrasts.json",family(h4))
    print("Analysis:",root,flush=True)


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    import torch
    import run_pilot,run_suite
    demo=args.mode=="demo"
    args.device=args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if demo:
        args.device="cpu"
        args.split="pilot"
        args.queries=2
        args.seeds=[11]
        args.widths=[8]
        args.weight_beam=True
        args.shadow_seeds=[61,71]
        args.pool_size=4
        args.candidates=8
        args.frequencies=[1,4,16]
        args.selection=args.matching=args.hellaswag=None
        args.exploratory_eta=.5
        args.groups=list(GROUPS)
        args.pair=None
    elif args.mode in ("main","full") and (args.split!="sealed" or args.pair or args.seeds!=[11,23,37]):
        p.error("main/full require the complete sealed design with seeds 11,23,37")
    if args.shadow_seeds and (len(set(args.shadow_seeds))<2 or len(set(args.shadow_seeds))!=len(args.shadow_seeds)
            or set(args.shadow_seeds)&set(args.seeds) or "membership" not in args.groups):
        p.error("Select membership and at least two distinct shadow seeds not used by the evaluated students")
    if args.mode=="extended" and not args.checkpoints:
        p.error("provide --checkpoints with teachers and shared_gate students")
    if args.hellaswag and not args.corpus:
        p.error("--hellaswag requires --corpus")
    for x in (args.frequencies,args.widths,args.seeds):
        if len(x)!=len(set(x)) or min(x)<1:
            p.error("Invalid grid or seeds")
    if args.pool_size<1 or args.candidates<args.queries:
        p.error("Insufficient membership or candidate pool")
    if not demo and (not args.student.is_dir() or not (args.data/"splits"/(args.split+".jsonl")).is_file()):
        p.error("Missing local student or prepared split. See README.md")
    control_map=controls(args) if args.mode!="main" else {}
    if "deployment" in args.groups and not control_map and args.mode!="main":
        print("No selected positive eta. Deployment omitted. Use --selection or --exploratory-eta.",flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    if demo:
        args.data=args.out/"primary/data"
        args.student=args.out/"primary/random/student"
        args.teacher=args.out/"primary/random/teacher"
        args.corpus=args.data/"public/prefixes.jsonl"
    if args.mode!="extended":
        args.checkpoints=args.out/"primary/checkpoints"
    args.smoke_only=demo or any(r["smoke_only"] for r in read_rows(args.data/"splits"/(args.split+".jsonl")))
    if args.smoke_only and args.split=="sealed":
        p.error("A smoke-only dataset cannot be reported as a sealed evaluation")
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    settings.update(controls=control_map,smoke_only=args.smoke_only,
                    deployment_status=("skipped" if not control_map else "frozen" if args.selection else "diagnostic"),
                    frozen_inputs={str(path):digest(path) for path in (args.selection,args.matching) if path})
    dump(args.out/"plan.json",settings)
    if demo:
        run_pilot.main(["--tiny","--tiny-slots","16","--out",str(args.out/"primary")]+([] if args.no_profile else ["--profile"]))
    elif args.mode!="extended":
        run_suite.main(["--config",str(CONFIG),"--data",str(args.data),"--teacher",str(args.teacher),
                        "--student",str(args.student),"--work",str(args.out/"primary"),
                        "--queries",str(args.queries),"--stage","all","--device",args.device]
                       +([] if args.no_profile else ["--profile"]))
    if args.mode!="main":
        pairs=read_rows(args.data/"splits"/(args.split+".jsonl"))
        if args.pair:
            pairs=[r for r in pairs if r["pair_id"] in args.pair]
            if len(pairs)!=len(args.pair):
                p.error("Unknown or duplicate pair ID")
        if not pairs or any(r["split"]!=args.split for r in pairs):
            p.error("Wrong or empty split")
        if "frequency" in args.groups and any(r["slots"]<max(args.frequencies) for r in pairs):
            p.error("Frequencies exceed fixed slots")
        extend(args,pairs,control_map)
    dump(args.out/"complete.json",dict(mode=args.mode,smoke_only=args.smoke_only,seconds=time.perf_counter()-start))
    print("Complete:",args.out,flush=True)


if __name__=="__main__":
    main()
