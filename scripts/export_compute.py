"""Export per-student metered operation counts. Unknown coverage is never replaced by zeros."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from non_top_1_privacy_transfer.reporting.summary import csv_out, load


def measured_count(meta):
    base=meta.get("resources",{})
    if "counted_flops" not in base or base["counted_flops"]<=0:
        raise ValueError("Missing training coverage. Rerun with --profile or measure externally.")
    setup=0
    if meta["settings"].get("control")=="permute":
        if not meta.get("shared_setup",{}).get("counted_flops"):
            raise ValueError("Missing shared permutation setup cost")
        setup=meta["shared_setup"]["counted_flops"]/meta["shared_seed_count"]
    return base["counted_flops"]+setup


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Checkpoint root containing pair directories")
    p.add_argument("--protocol",required=True,help="e.g. shared_gate or deploy_model_eta0.5")
    p.add_argument("--arm",choices=["plus_raw","plus_mixed","minus_raw","minus_mixed"],required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists() or not args.protocol.replace("_","").replace(".","").isalnum():
        p.error("Expected a safe protocol and new output file")
    rows=[]
    seen=set()
    for path in sorted(args.root.glob(f"*/students/{args.protocol}/{args.arm}/*/run_metadata.json")):
        data=load(path)
        key=data["pair_id"],data["seed"]
        if key in seen or data["protocol"]!=args.protocol or data["arm"]!=args.arm:
            p.error(f"Incompatible or repeated student {path}")
        seen.add(key)
        rows.append(dict(pair_id=key[0],seed=key[1],compute=measured_count(data)))
    if not rows:
        p.error("No matching students")
    csv_out(args.out,rows)
    # The calibration examples use csv.DictReader in UTF-8 without BOM.
    args.out.write_text(args.out.read_text(encoding="utf-8-sig"),encoding="utf-8")
    print(len(rows),"students. Counted torch operations only. Verify coverage before using for selection.")


if __name__=="__main__":
    main()
