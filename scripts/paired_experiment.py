"""Run a frozen Non-Top-1-Privacy-Transfer stage, keeping completed fits if CUDA memory runs short."""
import sys, os, shutil, tempfile, time, gc, json
from pathlib import Path
from bounded_adamw import SharedGPUAdamW, install_windowed_ranking, log
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
import run_suite
from non_top_1_privacy_transfer.models.reference import checkpoint_digest
from non_top_1_privacy_transfer.training import fit_pair, distill_cells
from non_top_1_privacy_transfer.inference import continuations
from non_top_1_privacy_transfer.reporting.summary import load, read_rows, digest
from non_top_1_privacy_transfer.pipeline import validate

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=["teachers", "students", "generate", "audit"])
stage = parser.parse_args().stage
if not __debug__:
    parser.error("The protocol checks require assertions enabled.")
W=Path("work/Non-Top-1-Privacy-Transfer/paired")
D=Path("work/Non-Top-1-Privacy-Transfer/data")
C=W/"checkpoints"
CFG=W/"protocol/main_eval.json"
PAIR_IDS, SEEDS=validate(load(CFG))
ARMS=distill_cells.CELLS
active=""
assert len(PAIR_IDS)==32 and SEEDS==[11,23,37]
assert digest(CFG)==load(W/"protocol/run.json")["config_sha256"]
snapshot=load(W/"protocol/prepared.json")
assert digest(D/"splits/sealed.jsonl")==snapshot["split"]
assert digest(D/"public/prefixes.jsonl")==snapshot["public"]
manifest={r["pair_id"]:r for r in read_rows(D/"splits/sealed.jsonl")}

def start_item(name):
    global active
    active=name
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free=shutil.disk_usage(W).free//2**30
    if free<16:
        raise RuntimeError("Less than 16 GiB disk headroom, preserve completed models")
    log("BEGIN",active,"disk_free_GiB",free)

def progress(opt,args,kwargs):
    p=opt.param_groups[0]["params"][0]
    n=int(opt.state[p]["step"])
    if n==1 or n%4==0:
        torch.cuda.synchronize()
        log("STEP",active,n,"peak_MiB",round(torch.cuda.max_memory_allocated()/2**20))

def validate_fit(folder,pair,kind,world=None,arm=None,seed=None):
    m=load(folder/"run_metadata.json")
    a=m["settings"]
    assert m["pair_id"]==pair and m["kind"]==kind and a["device"]=="cuda"
    assert a["batch_size"]==32 and a["micro_batch"]==1 and a["max_length"]==512
    assert m["model_sha256"]==checkpoint_digest(folder)
    b=m["binding"]
    assert b["split"]=="sealed" and not b["smoke_only"] and b["positions"]==1000000
    assert b["public_sha256"]==snapshot["public"] and b["record_id"]==manifest[pair]["record_id"]
    if kind=="teacher":
        assert m["world"]==world and m["steps"]==32 and m["records"]==1024 and a["lr"]==1e-5
        assert m["data_sha256"]==manifest[pair][world+"_sha256"]
    else:
        assert m["protocol"]=="shared_gate" and m["arm"]==arm and m["seed"]==seed
        assert m["positions"]==1000000 and a["lr"]==5e-5 and m["prefixes_sha256"]==snapshot["public"]
        for w in ("plus","minus"):
            assert m["teacher_sha256"][w]==load(C/pair/"teachers"/w/"run_metadata.json")["model_sha256"]
        if arm.endswith("_mixed"):
            import pyarrow.parquet as pq
            assert pq.ParquetFile(folder/"targets.parquet").metadata.num_rows==1000000
    return m

fit=fit_pair.fit
def fit_checked(args):
    pair=args.pair_dir.name
    dest=C/pair/"teachers"
    if not dest.exists():
        start_item(pair+"/teachers")
        fit(args)
    else:
        log("Checking existing teacher pair",pair)
    for world in ("plus","minus"):
        validate_fit(dest/world,pair,"teacher",world=world)
    log("VERIFIED",pair,"2 teachers")
    return dest

cell=distill_cells._cell
def save_cell(args, folder, seed, arm, protocol, *rest):
    pair=args.pair_id
    assert protocol=="shared_gate" and seed in SEEDS and arm in ARMS
    saved=W/"saved_cells"/pair/arm/str(seed)
    ident=f"{pair}/{arm}/{seed}"
    if not saved.exists():
        start_item(ident)
        saved.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=saved.parent) as tmp:
            stage_dir=Path(tmp)/"model"
            cell(args,stage_dir,seed,arm,protocol,*rest)
            validate_fit(stage_dir,pair,"student",arm=arm,seed=seed)
            stage_dir.rename(saved)
        log("SAVED",ident,"peak_MiB",round(torch.cuda.max_memory_allocated()/2**20))
    else:
        validate_fit(saved,pair,"student",arm=arm,seed=seed)
        log("REUSE verified",ident)
    # The suite atomically publishes all twelve models. Hard links avoid duplicate weights.
    shutil.copytree(saved,folder,copy_function=os.link)

distill=distill_cells.distill
def distill_checked(args):
    dest=C/args.pair_id/"students/shared_gate"
    if not dest.exists():
        start_item(args.pair_id+"/students")
        distill(args)
    else:
        for seed in SEEDS:
            for arm in ARMS:
                validate_fit(dest/arm/str(seed),args.pair_id,"student",arm=arm,seed=seed)
    log("VERIFIED",args.pair_id,"12 students")
    return dest

generate=continuations.generate
def generate_checked(args):
    if not args.output.exists():
        generate(args)
    rows=read_rows(args.output)
    m=load(args.model/"run_metadata.json")
    assert len(rows)==32 and any(r["status"]=="ok" for r in rows)
    for i,r in enumerate(rows,1):
        assert r["pair_id"]==m["pair_id"] and r["arm"]==m["arm"] and r["seed"]==m["seed"]
        assert r["query_index"]==i and r["decode_seed"]==17000+i-1 and r["record_id"]==args.record_id
        assert r["model_sha256"]==m["model_sha256"] and r["source_split"]=="sealed"
    log("REQUESTS",m["pair_id"],m["arm"],m["seed"],len(rows),"failed",sum(r["status"]!="ok" for r in rows))
    return args.output

def run():
    if stage!="audit":
        assert torch.cuda.is_available()
        free,total=torch.cuda.mem_get_info()
        free=free//2**20
        target={"teachers":5100,"students":6000,"generate":2000}[stage]
        if free < target+720:
            log("WAIT GPU",free,"MiB free after CUDA init, need",target+720)
            return 75
        torch.cuda.set_per_process_memory_fraction(target*2**20/total)
        log(stage,"PID",os.getpid(),torch.cuda.get_device_name(0),"free_MiB",free,"allocator_cap_MiB",target)
        torch.optim.AdamW=SharedGPUAdamW
        register_optimizer_step_post_hook(progress)
        install_windowed_ranking()
        fit_pair.fit=fit_checked
        distill_cells._cell=save_cell
        distill_cells.distill=distill_checked
        continuations.generate=generate_checked
    run_suite.main(["--stage",stage,"--work",str(W),"--data",str(D),"--config",str(CFG),
        "--teacher","checkpoints/GPT-2 Medium","--student","checkpoints/GPT-2","--queries","32","--device","cuda"])
    if stage=="teachers":
        assert len(list(C.glob("*/teachers/*/run_metadata.json")))==64
    elif stage=="students":
        assert len(list(C.glob("*/students/shared_gate/*/*/run_metadata.json")))==384
        assert len(list(C.glob("*/students/shared_gate/*/*/targets.parquet")))==192
    elif stage=="generate":
        assert len(list((W/"experiments/records/main_eval").glob("*/*/*/responses.jsonl")))==384
    elif stage=="audit":
        h=load(W/"audit/experiments/results/main_eval/all_results.json")["H1"]
        assert h["n_complete"]==32 and not h["missing"]
    log("STAGE FINISHED",stage)
    return 0

try:
    sys.exit(run())
except torch.cuda.OutOfMemoryError:
    import traceback
    traceback.print_exc()
    log("CUDA OOM",stage,active,"retain completed work")
    sys.exit(76 if stage in ("teachers","students") else 1)
