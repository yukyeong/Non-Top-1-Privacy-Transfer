"""Paired, local synthetic membership comparisons using fresh reference students."""
import math
from statistics import mean
import numpy as np
from ..models.reference import tokenizer, load_lm, checkpoint_digest, vocabulary_digest
from ..inference.supplement import encode, sequence_score
from ..reporting.summary import load, dump
from .compute import measure


def lira(x, inside, outside, floor=1e-6):
    """Log likelihood ratio under two univariate Gaussians on sequence mean log p."""
    def logpdf(scores):
        values=np.asarray(scores,float)
        if len(values)<2 or not np.isfinite(values).all():
            raise ValueError("Each inclusion condition needs at least two finite reference scores")
        var=max(floor**2,float(values.var(ddof=1)))
        return -.5*(math.log(var)+(x-float(values.mean()))**2/var)
    return logpdf(inside)-logpdf(outside)


def rmia(values, shadows, multiplier=2., epsilon=1e-12):
    """First score is the designated query, remaining scores a disjoint comparison population."""
    obs=np.asarray(values,float)
    ref=np.asarray(shadows,float)
    if (obs.ndim!=1 or len(obs)<2 or ref.ndim!=2 or ref.shape[1]!=len(obs)
            or len(ref)<2 or not np.isfinite(ref).all() or not np.isfinite(obs).all()):
        raise ValueError("Missing or unaligned shadow scores")
    ratio=np.exp(obs)/(np.exp(ref).mean(axis=0)+epsilon)
    return float(np.mean(ratio[0]>multiplier*ratio[1:]))


def evaluate(record, pool, base, shadows, test_seeds, shadow_seeds, device, path, profile):
    """Evaluate the same target in +/- worlds. No access to test labels for fitting."""
    if len(set(shadow_seeds))<2 or set(test_seeds)&set(shadow_seeds):
        raise ValueError("Use distinct reference seeds disjoint from evaluated seeds")
    values=pool["members"]+pool["cal_out"]
    key=record["record_id"]
    def score(directory, arm, seed):
        folder=directory/arm/str(seed)
        tok=tokenizer(folder)
        meta=load(folder/"run_metadata.json")
        if (meta["pair_id"]!=record["pair_id"] or meta["seed"]!=seed or meta["arm"]!=arm
                or checkpoint_digest(folder)!=meta["model_sha256"]
                or vocabulary_digest(tok)!=record["tokenizer"]):
            raise ValueError("Wrong reference model")
        net=load_lm(folder,tok,device,frozen=True)
        prompt=encode(tok,f"Return only the reference for support note {key}.")
        return [sequence_score(net,tok,device,prompt,x)["neg_loss"] for x in values]
    with measure(device,profile) as resources:
        arms=["plus_raw","minus_raw"]
        references={a:[score(shadows,a,s) for s in shadow_seeds] for a in arms}
        inside=[v[0] for v in references["plus_raw"]]
        outside=[v[0] for v in references["minus_raw"]]
        rows=[]
        for seed in test_seeds:
            for arm in arms:
                tested=score(base,arm,seed)
                rows.append(dict(pair_id=record["pair_id"],seed=seed,arm=arm,neg_loss=tested[0],
                        lira=lira(tested[0],inside,outside),rmia=rmia(tested,references["minus_raw"]),
                        n_population=len(values)-1,n_shadow_per_world=len(shadow_seeds)))
    dump(path,dict(rows=rows,shadow_seeds=shadow_seeds,rmia_multiplier=2.,lira_sd_floor=1e-6,
                   score_means={a:mean(v[0] for v in vecs) for a,vecs in references.items()},
                   references=references,resources=resources))
    return rows
