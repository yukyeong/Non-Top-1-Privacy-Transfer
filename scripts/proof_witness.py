"""Constructed exact examples and CPU implementation checks, never model evidence."""
from fractions import Fraction as F
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from non_top_1_privacy_transfer.training.losses import paired_target
from non_top_1_privacy_transfer.training.proof_targets import pair_targets, audit_targets, ce_gradient_bound

PLUS = (F(1,2), F(6,25), F(4,25), F(1,10))
MINUS = (F(1,2), F(1,10), F(4,25), F(6,25))
BAND = (1,2,3)


def uniform(q, band, scale):
    mean = sum(q[i] for i in band)/len(band)
    return tuple((1-scale)*x + scale*mean if i in band else x for i,x in enumerate(q))


def l1(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))


def witness(scale):
    """Exact T1–T4, conditional ideal-KD example and observation interfaces."""
    a,b = (uniform(q, BAND, scale) for q in (PLUS, MINUS))
    assert sum(a)==sum(b)==1 and min(a+b)>0 and a[0]==b[0]==max(a)==max(b)
    diff = l1(a,b)
    assert diff == F(7,25)*(1-scale)
    assert a[1]-a[3]==b[3]-b[1]==F(7,50)*(1-scale)
    bayes = sum(max(x,y) for x,y in zip(a,b))/2
    assert bayes == F(1,2)+diff/4
    if scale < 1:
        for edited, original in ((a,PLUS),(b,MINUS)):
            mean = sum(edited[1:])/3
            assert tuple((x - scale*mean)/(1-scale) for x in edited[1:]) == original[1:]
    else:
        assert a==b==(F(1,2),F(1,6),F(1,6),F(1,6))
    return dict(scale=str(scale), plus=[str(x) for x in a], minus=[str(x) for x in b],
                l1=str(diff), tv_token=str(diff/2), greedy_success="1/2",
                token_success=str(bayes), vector_success="1" if a!=b else "1/2",
                inverse_checked=scale<1)


def counterexamples():
    a,b=(tuple(F(i,100) for i in row) for row in [(34,31,35),(36,29,35)])
    # Gate is open for a (winner 2), closed for b (winner 0).
    assert a.index(max(a)) == 2 and b.index(max(b)) == 0
    before, after = l1(a,b),l1(uniform(a,(0,1),1),b)
    assert before == F(1,25) and after == F(7,100)
    p,q,r,s=(F(i,10) for i in [2,3,6,9])
    delta=(p-q)-(r-s)
    assert delta==F(1,5) and q>p and r>p
    return dict(unequal_gate_l1_before=str(before), unequal_gate_l1_after=str(after),
                four_cells=list(map(str,(p,q,r,s))), delta=str(delta),
                exposed_replacement_increase=str(q-p), raw_exposure_difference=str(p-r))


def floating_checks(dtype, scale):
    a,b = (torch.tensor([list(map(float,q))],dtype=dtype) for q in (PLUS, MINUS))
    z = torch.tensor([[3.,1.,1.,0.]],dtype=dtype)
    p = pair_targets(a,b,z,hi=4,scale=float(scale))
    d = audit_targets(p)
    err = float((d["band_l1_after"]-float(F(7,25)*(1-scale))).abs().max())
    for q,other,r in ((a,b,p.plus_mixed),(b,a,p.minus_mixed)):
        legacy,detail=paired_target(q,other,z,2,4,float(scale))
        assert torch.equal(legacy,r) and torch.equal(p.gate,detail["gate"])
    grad=ce_gradient_bound(p.plus_mixed,p.minus_mixed,z)
    assert err < (1e-6 if dtype==torch.float32 else 1e-14)
    assert grad["bound_satisfied"]
    return dict(dtype=str(dtype),scale=float(scale),l1_error=err,
                mass_error=float(d["mass_error_max"][0]),
                outside_error=float(d["outside_change_max"][0]),
                winner_changed=bool(d["winner_changed"][0]), **grad)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"work/Non-Top-1-Privacy-Transfer/proof/witness")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python without -O")
    torch.set_num_threads(1)
    grid=[F(0),F(1,4),F(1,2),F(3,5),F(3,4),F(1)]
    rows=[witness(s) for s in grid]
    checks=[floating_checks(dtype,s) for dtype in (torch.float32,torch.float64) for s in grid]
    report=dict(kind="constructed exact arithmetic and CPU diagnostics only",
                rational=rows, counterexamples=counterexamples(), numerical=checks,
                hoeffding_halfwidth_j32=math.sqrt(8*math.log(40)/32))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"witness.json").open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False)
    with (args.out/"constructed.csv").open("x", newline="") as out:
        cols=["scale","l1","tv_token","greedy_success","token_success","vector_success"]
        writer=csv.DictWriter(out,fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:float(F(row[key])) for key in cols})
    print("PASS",len(rows),"exact strengths",len(checks),"floating checks",args.out)


if __name__=="__main__":
    main()
