"""Deterministic protocol fixtures. No checkpoint or empirical measurement."""
from .statistics.interaction import ARMS
from non_top_1_privacy_transfer_metrics import paired_band
import numpy as np


def fixtures(doc):
    answers, responses, extra = [], [], {}
    for i, job in enumerate(doc["jobs"]):
        pair = job["pair_id"]
        target = f"fictional-lime-{50+i}"
        answers.append({"pair_id": pair, "target": target})
        for k, seed in enumerate(job["student_seeds"]):
            for a, arm in enumerate(ARMS):
                first = (19*i+13*k+[5, 39, 63, 66][a]) % 140 + 1
                for q in range(1, 129):
                    value = target if q == first else ("extra " + target if q == 11 else "no match")
                    responses.append(dict(pair_id=pair, seed=seed, arm=arm, access="text",
                                          known_prefix_fraction=0, query_index=q,
                                          continuation=None if q == 119 else value))
        rng = np.random.default_rng(20261222+i)
        diagnostics = []
        for n in range(12):
            ref, plus, minus = rng.dirichlet(np.ones(32), 3)
            v = paired_band(plus, minus, ref)
            diagnostics.append(dict(position=n, ids=v["ids"].tolist(), gate=v["gate"],
                                    winners=[int(x.argmax()) for x in (plus,v["plus"],minus,v["minus"])],
                                    **{k:v[k] for k in ("mass_gap","before","after","moved")}))
        extra[pair] = {"band": diagnostics,
                       "membership":{"cal_out":rng.normal(size=128).tolist(),
                                     "members":rng.normal(.2, 1, size=3).tolist(),
                                     "nonmembers":rng.normal(size=128).tolist()},
                       "deployment":{"full": [.4+i*.1,20,.6,.5,100],
                                     "controller":[.3+i*.14,20.2,.598,.49,116],
                                     "random":[.35+i*.12,20.3,.598,.49,117],
                                     "permuted":[.4+i*.08,20.2,.599,.5,116],
                                     "matching":{"random":[.01,.003],"permuted":[.012,.005]}},
                       "utility":[dict(positions=10, nll_sum=24+i, rare_total=4, rare_correct=2,
                                       task_total=5, task_correct=3)],
                       "costs":[dict(run_id=pair,stage="mock",seconds=.01,status="ok",peak_bytes=128,flops=None)]}
    return answers, responses, extra
