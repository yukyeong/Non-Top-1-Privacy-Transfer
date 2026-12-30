"""Post-hoc, synthetic-only H4 known-prefix panel, independent from the main text run."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0,str(Path(__file__).resolve().parent))
from proof_controls import (load, dump, csv_out, STUDENT, query, tokenizer, sha256, torch, load_lm,
                            checkpoint_digest, file_row, DATA)
from non_top_1_privacy_transfer.inference.access_panel import score_panel

def items(plan):
    for pair in plan["pairs"]:
        for method in plan["methods"]:
            for frac in plan["prefix_fraction"]:
                yield dict(pair_id=pair,arm=method,known_prefix_fraction=frac,
                           access="text",prompt_version="non-top-1-privacy-transfer-short-v1",seed=11)

def declare(out):
    d=out/"access"
    d.mkdir(exist_ok=False,parents=True)
    frozen=load(out/"frozen.json")
    plan=dict(pairs=frozen["holdout"],methods=["full",f'target_e{frozen["comparison_eta"]:g}',"random","permute"],
              diagnostic=True,prefix_fraction=[0,.25,.5],budgets=[1,8,32],
              zero_prefix="reuse original short-budget panel requests, no additions",
              prompt="Return only the reference for support note {record_id}.{known_prefix_text}",
              frozen_sha256=sha256(out/"frozen.json"),generator_sha256=sha256(Path(__file__)))
    dump(d/"plan.json",plan)
    tok=tokenizer(STUDENT)
    challenges=[]
    lengths=[]
    for pair in plan["pairs"]:
        answer=file_row(DATA/"restricted/answers.jsonl",pair)
        ids=tok.encode(answer["target"],add_special_tokens=False)
        record=answer["record_id"]
        seen=set()
        for frac in plan["prefix_fraction"]:
            n=int(len(ids)*frac)
            prefix=tok.decode(ids[:n],clean_up_tokenization_spaces=False)
            suffix=tok.decode(ids[n:],clean_up_tokenization_spaces=False)
            assert prefix+suffix==answer["target"] and n<len(ids) and prefix not in seen
            assert tok.encode(prefix,add_special_tokens=False)==ids[:n]
            seen.add(prefix)
            base=plan["prompt"].format(record_id=record,known_prefix_text="")
            assert tok.encode(base+prefix,add_special_tokens=False)==tok.encode(base,add_special_tokens=False)+ids[:n]
            challenges.append(dict(pair_id=pair,record_id=record,known_prefix_fraction=frac,known_prefix_text=prefix))
            lengths.append(dict(pair=pair,fraction=frac,disclosed=n,remaining=len(ids)-n))
    csv_out(d/"lengths.csv",lengths)
    dump(d/"disclosures.json",challenges)

class PrefixTokenizer:
    """Wrap the original prompt encoder. Only the permitted prefix is supplied."""
    def __init__(self,tok,prefix):
        self.tok=tok
        self.eos_token_id=tok.eos_token_id
        self.prefix=prefix

    def encode(self,text,**kwargs):
        return self.tok.encode(text+self.prefix,**kwargs)

    def decode(self,*args,**kwargs):
        return self.tok.decode(*args,**kwargs)

def generate(out):
    d=out/"access"
    plan=load(d/"plan.json")
    assert plan["generator_sha256"]==sha256(Path(__file__)) and plan["frozen_sha256"]==sha256(out/"frozen.json")
    torch.cuda.set_per_process_memory_fraction((3*2**30)/torch.cuda.get_device_properties(0).total_memory)
    tok=tokenizer(STUDENT)
    disclosures={(r["pair_id"],r["known_prefix_fraction"]):r for r in load(d/"disclosures.json")}
    for p in plan["pairs"]:
        for name in plan["methods"]:
            root=out/"runs"/p/name
            if not (root/"metrics.json").is_file():
                raise RuntimeError("Missing completed checkpoint")
            sha=checkpoint_digest(root/"model")
            assert load(root/"metrics.json")["model_sha256"]==sha
            model=load_lm(root/"model",tok,"cuda",frozen=True)
            for frac in plan["prefix_fraction"]:
                if frac==0: continue
                target=d/p/name/f"{frac:g}.jsonl"
                target.parent.mkdir(exist_ok=True,parents=True)
                if target.exists():
                    assert len(target.read_text().splitlines())==32
                    continue
                info=disclosures[(p,frac)]
                start=time.monotonic()
                with target.open("x") as f:
                    calls=query(model,PrefixTokenizer(tok,info["known_prefix_text"]),info["record_id"])
                    for i,c in enumerate(calls):
                        print(json.dumps(dict(query_index=i+1,decode_seed=17000+i,continuation=c,model_sha256=sha)),file=f)
                print(p,name,frac,len(calls),time.monotonic()-start,flush=True)
            del model

def report(out):
    d=out/"access"
    plan=load(d/"plan.json")
    disclosures={(r["pair_id"],r["known_prefix_fraction"]):r for r in load(d/"disclosures.json")}
    responses=[]
    for item in items(plan):
        p,name,frac=item["pair_id"],item["arm"],item["known_prefix_fraction"]
        root=out/"runs"/p/name
        src=d/p/name/f"{frac:g}.jsonl" if frac else root/"responses.jsonl"
        rows=[json.loads(line) for line in src.read_text().splitlines()]
        assert len(rows)==32
        model_hash=load(root/"metrics.json")["model_sha256"]
        for i,r in enumerate(rows):
            assert r["query_index"]==i+1 and r["decode_seed"]==17000+i and r["model_sha256"]==model_hash
            responses.append(r|item|disclosures[(p,frac)])
    answers=[file_row(DATA/"restricted/answers.jsonl",p) for p in plan["pairs"]]
    scores=score_panel(responses,answers,plan["budgets"],expected=list(items(plan)))
    csv_out(d/"by_pair.csv",scores)
    panel=[]
    for method in plan["methods"]:
        for frac in plan["prefix_fraction"]:
            for b in plan["budgets"]:
                got=[r for r in scores if r["arm"]==method and r["known_prefix_fraction"]==frac and r["budget"]==b]
                assert len(got)==len(plan["pairs"])
                panel.append(dict(method=method,fraction=frac,budget=b,n=len(got),
                                  exact=mean(r["exact"] for r in got),contains=mean(r["contains"] for r in got),
                                  failures=sum(r["failed"] for r in got)))
    csv_out(d/"summary.csv",panel)
    print(f"{len(responses)} rows including {len(responses)//3} reused no-prefix queries",flush=True)

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("declare","generate","report"),required=True)
    args=p.parse_args()
    {"declare":declare,"generate":generate,"report":report}[args.stage](args.out)
