"""Exploratory nested group-exposure grid on a single, independent pilot identity."""
import argparse
import gc
import json
import sys
from pathlib import Path
import math
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT)]
import proof_controls as ctr
from non_top_1_privacy_transfer.training import fit_pair
from non_top_1_privacy_transfer.models.reference import tokenizer,load_lm,pad,checkpoint_digest
from non_top_1_privacy_transfer.metrics.recovery import budget_curve
from non_top_1_privacy_transfer.models.student import windows
from non_top_1_privacy_transfer.data.tickets import FAMILIES
from non_top_1_privacy_transfer.reporting.summary import read_rows,load,digest,csv_out,dump

DATA=Path("work/Non-Top-1-Privacy-Transfer/pilot/data")
TEACHER=Path("checkpoints/GPT-2 Medium")
PAIR="pilot_0001"
FREQ=(1,4,16)
MIX=(0,.5,1)
WORLDS=("plus","minus")

@torch.inference_mode()
def template_lp(net,tok,answer,key):
    context=FAMILIES["pilot"].format(key=answer["record_id"],value="").rstrip()
    prefix=tok.encode(context,add_special_tokens=False)
    ids=tok.encode(context+" "+answer[key],add_special_tokens=False)
    assert ids[:len(prefix)]==prefix
    x=torch.tensor([ids],device="cuda")
    z=net(x,use_cache=False).logits[0,len(prefix)-1:-1]
    return -float(torch.nn.functional.cross_entropy(z,x[0,len(prefix):]))

def evaluate(net,tok,folder):
    saved=folder/"responses.json"
    m,=read_rows(DATA/"splits/pilot.jsonl")
    if not saved.exists():
        outputs=ctr.query(net,tok,m["record_id"])
        ctr.dump(saved,outputs)
    outputs=load(saved)
    assert len(outputs)==32
    a,=read_rows(DATA/"restricted/answers.jsonl")
    assert a["record_id"]==m["record_id"]
    curves=budget_curve(outputs,a["target"],[1,8,32])
    val=template_lp(net,tok,a,"target")
    return dict(logp=val,margin=val-template_lp(net,tok,a,"replacement"),
                **{f"{k}{n}":r[k] for n,r in curves.items() for k in ("exact","contains")})

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    torch.cuda.set_per_process_memory_fraction(.39)
    torch.backends.cuda.matmul.allow_tf32=False
    p=out/"plan.json"
    plan=dict(pair=PAIR,frequencies=list(FREQ),strengths=list(MIX),slots=1024,teacher_steps=32,
              teacher_microbatch=16,teacher_batch=32,teacher_seed=20261222,student_seed=11,
              positions=10000,student_steps=1,student_microbatch=1,student_batch=32,
              score="original synthetic value in both worlds; template logp with answer access; blind text Exact@32",
              scope="pilot only; f>1 is grouped intervention",query_seeds=list(range(17000,17032)),
              teacher_hash=checkpoint_digest(TEACHER),student_hash=checkpoint_digest(ctr.STUDENT),
              code=digest(__file__),controls=digest(ctr.__file__),public=digest(DATA/"public/prefixes.jsonl"))
    if not p.exists(): dump(p,plan)
    if load(p)!=plan:
        raise ValueError("Changed plan, choose a new output directory")
    tok=tokenizer(ctr.STUDENT)
    prev=set()
    for f in FREQ:
        k=out/f"f{f}"
        dest=k/PAIR/"teachers"
        if not dest.exists():
            args=fit_pair.parser().parse_args(["--pair-dir",str(DATA/"synthetic"/PAIR),
                "--teacher",str(TEACHER),"--out",str(k),"--device","cuda","--micro-batch","16",
                "--frequency",str(f),"--profile"])
            print("Fit teacher pair",f,flush=True)
            fit_pair.fit(args)
        slots=[]
        for w in WORLDS:
            m=load(dest/w/"run_metadata.json")
            assert m["records"]==1024 and m["steps"]==32 and m["settings"]["frequency"]==f
            slots.append(set(m["binding"].get("changed_slots",[m["changed_index"]])))
        assert slots[0]==slots[1] and len(slots[0])==f and prev<slots[0]
        prev=slots[0]
        gc.collect()
        torch.cuda.empty_cache()
    ref=load_lm(ctr.STUDENT,tok,"cuda",frozen=True)
    batches=[pad([seq],"cuda") for seq in windows(DATA/"public/prefixes.jsonl",tok,512,10000)]
    assert ctr.SEED==11 and ctr.N==10000 and len(batches)<=32
    result=[]
    for f in FREQ:
        root=out/f"f{f}"/PAIR
        models={w:load_lm(root/"teachers"/w,tok,"cuda",frozen=True) for w in WORLDS}
        for w in WORLDS:
            directory=root/"teachers"/w
            meta=load(directory/"run_metadata.json")
            assert meta["model_sha256"]==checkpoint_digest(directory)
            result.append(dict(f=f,world=w,kind="teacher",strength=None,**evaluate(models[w],tok,directory)))
        for lam in MIX:
            cfg=dict(kind="paired",scale=lam) if lam else dict(kind="full")
            for i,w in enumerate(WORLDS):
                directory=root/f"lambda{lam}"/w
                metrics=directory/"metrics.json"
                if not metrics.exists():
                    recover=(directory/"responses.json").exists()
                    print("Fit student",f,lam,w,flush=True)
                    net,train,resources=ctr.fit(cfg,batches,ref,models[w],models[WORLDS[1-i]],tok,None)
                    if "strength" in train:
                        train["mean_gated_strength"]=train.pop("strength")
                    if recover:
                        # Reconstruct diagnostics after the interrupted metrics write.
                        # Match the original model bit-for-bit and never sample a second time.
                        import tempfile
                        with tempfile.TemporaryDirectory(dir=out) as tmp:
                            net.save_pretrained(tmp,safe_serialization=True)
                            assert checkpoint_digest(Path(tmp))==checkpoint_digest(directory)
                        original=load(directory/"resources.json")
                        assert original["counted_flops"]==train["flops"]
                        train.update(train_s=original["seconds"],tokens_s=ctr.N/original["seconds"],
                                     peak_MiB=original["peak_cuda_bytes"]/2**20)
                        dump(directory/"recovery_cost.json",resources)
                        print("Identical model digest; kept original requests and timing",flush=True)
                    else:
                        net.save_pretrained(directory,safe_serialization=True)
                        tok.save_pretrained(directory)
                        dump(directory/"resources.json",resources)
                    scores=evaluate(net,tok,directory)
                    ctr.dump(metrics,dict(f=f,world=w,kind="student",strength=lam,
                        **scores,**train,model_sha256=checkpoint_digest(directory)))
                    del net
                assert load(metrics)["model_sha256"]==checkpoint_digest(directory)
                result.append(load(metrics))
        del models
        gc.collect()
        torch.cuda.empty_cache()
        keys=sorted(set().union(*(list(r) for r in result)))
        csv_out(out/"models.csv",result,keys)
    def get(f,lam,w):
        row,=[r for r in result if r["f"]==f and r["strength"]==lam and r["world"]==w]
        return row
    grid=[]
    for f in FREQ:
        for lam in MIX:
            pos,neg=[get(f,lam,w) for w in WORLDS]
            row=dict(frequency=f,strength=lam)
            for score in ("exact32","contains32","logp","margin"):
                raw=get(f,0,"plus")[score]-get(f,0,"minus")[score]
                gap=pos[score]-neg[score]
                row.update({f"teacher_{score}_gap":get(f,None,"plus")[score]-get(f,None,"minus")[score],
                    f"plus_{score}":pos[score],f"minus_{score}":neg[score],f"gap_{score}":gap,
                    f"interaction_{score}":raw-gap})
            donor=get(f,1,"plus")
            row.update(band_before=donor["gap_before"],band_after=pos.get("gap_after",donor["gap_before"]),
                       gate_eligible=donor["gate"],moved=pos.get("moved",0.))
            grid.append(row)
    csv_out(out/"grid.csv",grid)
    print("Complete",len(result),"models",len(grid),"conditions")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("work/Non-Top-1-Privacy-Transfer/proof/frequency"))
    run(p.parse_args().out)
