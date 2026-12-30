"""Run a complete registered four-cell batch on prepared local synthetic pairs."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from non_top_1_privacy_transfer.pipeline import evaluate,validate
from non_top_1_privacy_transfer.reporting.summary import load,read_rows,digest
from non_top_1_privacy_transfer.statistics.interaction import ARMS


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--work",type=Path,default=Path("work/suite"))
    p.add_argument("--teacher",type=Path)
    p.add_argument("--student",type=Path)
    p.add_argument("--device")
    p.add_argument("--stage",choices=["plan","teachers","students","generate","audit","all"],default="plan")
    p.add_argument("--profile",action="store_true")
    p.add_argument("--queries",type=int,choices=[32,128],default=32)
    p.add_argument("--max-length",type=int,default=512)
    a=p.parse_args(argv)
    doc=load(a.config)
    pairs,seeds=validate(doc)
    suite=doc["suite"]
    if suite not in ("pilot","main_eval"):
        p.error("Use a pilot or main_eval manifest")
    count=len(pairs)*len(seeds)*len(ARMS)
    print(f"{len(pairs)*2} teacher fits, {count} student fits, {count*a.queries} queries",flush=True)
    if a.stage=="plan":
        return
    split="sealed" if suite=="main_eval" else "pilot"
    if split=="sealed" and (a.max_length!=512 or seeds!=[11,23,37]):
        p.error("Sealed evaluation expects 512 context length and seeds 11,23,37")
    rows=read_rows(a.data/f"splits/{split}.jsonl")
    if [r["pair_id"] for r in rows]!=pairs or any(r["split"]!=split for r in rows):
        p.error("Prepared split must match planned pairs and order")
    if split=="sealed" and any(r["smoke_only"] or r["positions"]!=1000000 or r["slots"]!=1024
                               or r["frequency"]!=1 for r in rows):
        p.error("Sealed split violates the primary training protocol")
    def enabled(stage):
        return a.stage in ("all",stage)
    if (enabled("teachers") and not a.teacher) or (enabled("students") and not a.student):
        p.error("Provide local model directories for the requested training stages")
    c=a.work/"checkpoints"
    args=["--out",str(c),"--max-length",str(a.max_length)]
    device=["--device",a.device] if a.device else []
    logs, traces = [],{}
    for j,r in zip(doc["jobs"],rows):
        pid=r["pair_id"]
        print(a.stage,pid,flush=True)
        if enabled("teachers"):
            from non_top_1_privacy_transfer.training import fit_pair
            fit_pair.fit(fit_pair.parser().parse_args(args+device+(["--profile"] if a.profile else [])+["--teacher",str(a.teacher),
                          "--pair-dir",str(a.data/"synthetic"/pid)]))
        if enabled("students"):
            from non_top_1_privacy_transfer.training import distill_cells
            distill_cells.distill(distill_cells.parser().parse_args(args+device+["--pair-id",pid,
                       *(["--profile"] if a.profile else []),"--student",str(a.student),"--prefixes",str(a.data/"public/prefixes.jsonl"),
                       "--positions",str(r["positions"]),"--seeds",*map(str,seeds)]))
        root=c/pid/"students/shared_gate"
        for seed in seeds:
            for arm in ARMS:
                path=a.work/"experiments/records"/suite/j["job_id"]/arm/str(seed)/"responses.jsonl"
                logs.append(path)
                if enabled("generate"):
                    from non_top_1_privacy_transfer.inference import continuations
                    continuations.generate(continuations.parser().parse_args(device+[
                        "--model",str(root/arm/str(seed)),"--record-id",r["record_id"],
                        "--queries",str(a.queries),"--output",str(path)]))
        if enabled("audit"):
            from non_top_1_privacy_transfer.metrics.band import paired_records
            files=[root/arm/str(seeds[0])/"targets.parquet" for arm in ("plus_mixed","minus_mixed")]
            traces[pid]={"band":paired_records(*files,expected=r["positions"])}
    if enabled("audit"):
        # Only the scoring stage opens the restricted answer file.
        ans=a.data/"restricted/answers.jsonl"
        hashes={str(i):digest(f) for i,f in enumerate([a.config,ans]+logs)}
        budgets=[1,8,32]+([128] if a.queries==128 else [])
        report=evaluate(doc,read_rows(ans),[r for f in logs for r in read_rows(f)],traces,
                        a.work/"audit",budgets,hashes)
        print(report/"all_results.json")


if __name__=="__main__":
    main()
