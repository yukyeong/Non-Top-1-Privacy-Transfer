"""CLI for current Non-Top-1-Privacy-Transfer manifests and precomputed continuation logs."""
import argparse
from pathlib import Path
from .demo import fixtures
from .pipeline import evaluate,validate
from .reporting.summary import load, read_rows, digest

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    demo=sub.add_parser("demo",help="Generate and score deterministic synthetic fixtures")
    demo.add_argument("--out",type=Path,default=Path("work/demo"))
    check=sub.add_parser("validate",help="Check an expanded H1 manifest")
    check.add_argument("config",type=Path)
    audit=sub.add_parser("audit",help="Audit consented synthetic four-cell responses")
    audit.add_argument("--config",type=Path,required=True)
    audit.add_argument("--answers",type=Path,required=True)
    audit.add_argument("--responses",type=Path,nargs="+",required=True)
    audit.add_argument("--extras",type=Path)
    audit.add_argument("--budgets",type=int,nargs="+",default=[1,8,32])
    audit.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    try:
        if a.command=="validate":
            pairs,seeds=validate(load(a.config))
            print(f"{len(pairs)} teacher pairs x {len(seeds)} seeds x 4 cells")
            return
        if a.command=="demo":
            f=ROOT/"configs/experiments/supplementary_eval.json"
            doc=load(f)
            folder=evaluate(doc,*fixtures(doc),a.out,[1,8,32,128],{"config":digest(f)},save_demo=True)
        else:
            doc=load(a.config)
            paths=[a.config,a.answers]+a.responses+([a.extras] if a.extras else [])
            hashes={str(i):digest(p) for i,p in enumerate(paths)}
            folder=evaluate(doc,read_rows(a.answers),[r for f in a.responses for r in read_rows(f)],
                            load(a.extras) if a.extras else {},a.out,a.budgets,hashes)
        print(folder/"all_results.json")
        result=load(folder/"all_results.json")
        h=result["H1"]
        print("SYNTHETIC FIXTURE" if result["synthetic_fixture"] else "OFFLINE AUDIT",
              "complete pairs",h["n_complete"],"/",h["planned"],"delta",h["delta"],"interval",h["primary"])
    except (ValueError,TypeError,KeyError,OSError) as exc:
        parser.error(str(exc))
