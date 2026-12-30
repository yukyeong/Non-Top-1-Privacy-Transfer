"""Reproduce the four-symbol example plus the unequal-gate counterexample."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from non_top_1_privacy_transfer.methods.paired_gate import check_pair, paired_targets
from non_top_1_privacy_transfer.methods.mixing import invert_partial, residuals


def verify():
    p, m = [.50,.24,.16,.10], [.50,.10,.16,.24]
    partial = paired_targets(p,m,p,lo=2,hi=4,scale=.6)
    full = paired_targets(p,m,p,lo=2,hi=4)
    check_pair(partial)
    check_pair(full)
    np.testing.assert_allclose(partial["bounds"]["after"],.112)
    np.testing.assert_allclose(full["plus"],[.5,1/6,1/6,1/6])
    np.testing.assert_allclose(invert_partial(partial["plus"],partial["ids"],.6),p)
    unequal = residuals([.34,.31,.35],[.36,.29,.35],[0,1],1,0)
    np.testing.assert_allclose([unequal["before"],unequal["after"]],[.04,.07])
    return dict(case="Non-Top-1-Privacy-Transfer-017", kind="operator_only", partial=partial["bounds"],
                full=full["bounds"], unequal_gate=unequal)


if __name__ == "__main__":
    print(json.dumps(verify(),indent=2,allow_nan=False))
