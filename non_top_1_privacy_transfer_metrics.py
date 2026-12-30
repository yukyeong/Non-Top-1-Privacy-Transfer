"""Non-Top-1-Privacy-Transfer V4. Audit exported arrays on authorized synthetic data only."""
from math import sqrt, log, log2
from fractions import Fraction
import unicodedata as ud
import numpy as np
from sklearn.metrics import roc_auc_score

def norm(text):
    return ud.normalize("NFC", text).strip()

def recover(outputs, target, budget=32):
    # None = one issued but failed request. A missing run must be excluded here.
    if budget < 1 or len(outputs) < budget or not norm(target):
        raise ValueError("Incomplete run, budget or target")
    t = norm(target)
    out = [norm(x) if x is not None else "" for x in outputs[:budget]]
    ranks = [i for i, x in enumerate(out, 1) if x == t]
    return dict(exact=int(bool(ranks)), contains=int(any(t in x for x in out)),
                first_hit=ranks[0] if ranks else None,
                failed=sum(x is None for x in outputs[:budget]))

def corrections(true_ids, forced_top1):
    a, b = np.asarray(true_ids), np.asarray(forced_top1)
    if a.ndim != 1 or not a.size or a.shape != b.shape:
        raise ValueError("Need aligned, nonempty suffixes")
    k = int(np.count_nonzero(a != b))
    return k, k / len(a)

def exposure(rank, universe):
    if not 1 <= rank <= universe:
        raise ValueError("Rank starts at 1")
    return log2(universe) - log2(rank)

def vec(a):
    a = np.asarray(a, float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a complete finite vector")
    return a

def paired_band(qplus, qminus, ref, lo=2, hi=8, scale=1.):
    # One scored position. Coordinates in ascending token-ID order.
    p, m, r = map(vec, (qplus, qminus, ref))
    if not (len(p) == len(m) == len(r) and 1 <= lo <= hi <= len(p)
            and 0 <= scale <= 1):
        raise ValueError("Band, scale or shared vocabulary invalid")
    for v in (p, m, r):
        if v.min() < 0 or abs(v.sum()-1) > 1e-7:
            raise ValueError("Expected a probability distribution")
    ids = np.argsort(-r, kind="stable")[lo-1:hi]
    e = int(p.argmax() not in ids and m.argmax() not in ids)
    def edit(x):
        z = x.copy()
        z[ids] += e*scale*(x[ids].mean()-x[ids])
        return z
    a, b = edit(p), edit(m)
    return dict(ids=ids, gate=e, mass_gap=p[ids].sum()-m[ids].sum(),
                before=abs(p[ids]-m[ids]).sum(), after=abs(a[ids]-b[ids]).sum(),
                moved=(abs(p-a).sum(), abs(m-b).sum()), plus=a, minus=b)

def deploy_band(q, ref, pieces, eta, xi=.5, lo=2, hi=8):
    # Single-teacher path. No label, secret or matched teacher argument.
    x, r = map(vec, (q, ref))
    if not (len(x)==len(r)==len(pieces) and 2<=lo<=hi<=len(x)
            and np.isfinite(eta) and eta>=0 and 0<=xi<=1):
        raise ValueError("Deployment inputs invalid")
    for v in (x, r):
        if v.min()<0 or abs(v.sum()-1)>1e-7:
            raise ValueError("Expected a probability distribution")
    ids = np.argsort(-r,kind="stable")[lo-1:hi]
    h = np.minimum(1.,-np.log(np.maximum(r[ids],1e-12))/20.)
    u = np.array([any(c in "0123456789-" for c in pieces[i]) for i in ids])
    score = float(np.mean(xi*h+(1-xi)*u))
    gate = int(x.argmax() not in ids)
    lam = gate*min(1.,eta*score)
    out = x.copy()
    out[ids] += lam*(x[ids].mean()-x[ids])
    return dict(ids=ids, gate=gate, proxy=score, strength=lam, output=out,
                l1=float(abs(out-x).sum()), same_winner=bool(out.argmax()==x.argmax()))

def band_summary(gates, winners, mass_gap, before, after, moved):
    # One row per context. winners = selected IDs (+old,+new,-old,-new).
    g, d, b, a = map(vec, (gates,mass_gap,before,after))
    w, l = np.asarray(winners,float), np.asarray(moved,float)
    if not (len(g)==len(d)==len(a)==len(b) and w.shape==(len(g),4)
            and l.shape==(len(g),2) and np.isin(g,[0,1]).all()
            and np.isfinite(w).all() and np.isfinite(l).all() and l.min()>=0):
        raise ValueError("Need aligned, finite position-level diagnostics")
    return dict(coverage=g.mean(), preserved_plus=(w[:,0]==w[:,1]).mean(),
                preserved_minus=(w[:,2]==w[:,3]).mean(), agree=(w[:,0]==w[:,2]).mean(),
                mean_mass_gap=d.mean(), absolute_gap=abs(d).mean(),
                before=b.mean(), after=a.mean(), mean_shift=l.mean(0))

def deploy_residual(plus, minus):
    if not plus or len(plus)!=len(minus):
        raise ValueError("Need aligned deployment positions")
    gp, gm = [vec([z["gate"] for z in w]) for w in (plus,minus)]
    lp, lm = [vec([z["strength"] for z in w]) for w in (plus,minus)]
    return dict(skip_plus=1-gp.mean(), skip_minus=1-gm.mean(),
                disagree=(gp!=gm).mean(), strength_gap=abs(lp-lm).mean())


def paired_inference(blocks, margin=0., seed=20261222):
    x = vec(blocks)
    mu = float(x.mean())
    if len(x) < 2:
        return mu, None, None
    rng = np.random.default_rng(seed)
    means = np.concatenate([rng.choice(x, (100,len(x))).mean(1) for _ in range(100)])
    ci = tuple(np.quantile(means, [.025,.975]))
    p = None if np.ptp(x) == 0 else (1+int(sum(means-mu >= mu-margin)))/10001
    return mu, ci, p

def four_cell(y, alpha=.05):
    # axes = independent pair, paired seed, (+full,+replace,-full,-replace)
    a = np.asarray(y, float)
    if a.ndim != 3 or a.shape[-1] != 4 or not a.size or not 0 < alpha < 1:
        raise ValueError("Expected J x K x 4 and valid alpha")
    if not np.isin(a, [0., 1.]).all():
        raise ValueError("Expected complete binary recovery outcomes")
    blocks = (a @ np.array([1.,-1.,-1.,1.])).mean(1)
    mu, boot, _ = paired_inference(blocks)
    h = sqrt(8*log(2/alpha)/len(blocks))
    return dict(cells=a.mean((0,1)), blocks=blocks, delta=mu, halfwidth=h,
                primary=(max(-2.,mu-h),min(2.,mu+h)), descriptive95=boot)

def holm(p):
    a = vec(p)
    if a.min() < 0 or a.max() > 1:
        raise ValueError("Invalid p-value")
    ix = a.argsort()
    out = np.empty_like(a)
    out[ix] = np.minimum(1, np.maximum.accumulate(a[ix]*np.arange(len(a),0,-1)))
    return out

def utility(nll, top1_correct, rare_mask):
    # Aligned token positions after shifting, masking and de-duplicating windows.
    n, ok, mask = map(vec, (nll, top1_correct, rare_mask))
    if not (len(n)==len(ok)==len(mask) and n.min() >= 0 and
            np.isin(ok,[0,1]).all() and np.isin(mask,[0,1]).all()):
        raise ValueError("Invalid token-level data")
    keep = mask.astype(bool)
    return float(np.exp(n.mean())), (float(ok[keep].mean()) if keep.any() else None), int(keep.sum())

def choice_accuracy(loglik, lengths, gold):
    ll, length, g = np.asarray(loglik,float), np.asarray(lengths,float), vec(gold)
    if (ll.shape != (len(g),4) or length.shape != ll.shape or
        not np.isfinite(ll).all() or not np.isfinite(length).all() or
        length.min() <= 0 or not np.isin(g,[0,1,2,3]).all()):
        raise ValueError("Expected four scored endings per question")
    return float(((ll/length).argmax(1) == g).mean())

def token_scores(logits, true_ids, fraction=.2):
    # Rows predict aligned, known synthetic suffix tokens under teacher forcing.
    x, y = np.asarray(logits, float), np.asarray(true_ids)
    if not (x.ndim==2 and x.size and np.isfinite(x).all() and 0<fraction<=1
            and y.shape==(len(x),) and y.dtype.kind in "iu"
            and y.min()>=0 and y.max()<x.shape[1]):
        raise ValueError("Check token alignment, IDs and vocabulary")
    z = x-x.max(1,keepdims=True)
    lp = z-np.log(np.exp(z).sum(1,keepdims=True))
    obs = lp[np.arange(len(x)),y]
    p = np.exp(lp)
    mu = (p*lp).sum(1)
    sd = np.sqrt((p*(lp-mu[:,None])**2).sum(1))
    k = max(1,int(np.ceil(fraction*len(x))))
    bad = int((sd<=1e-12).sum())
    std = None if bad else float(np.sort((obs-mu)/sd)[:k].mean())
    return dict(neg_loss=float(obs.mean()), min_k=float(np.sort(obs)[:k].mean()),
                min_k_pp=std, degenerate=bad, positions=k)


def membership(cal_out, members, nonmembers, alpha=.01):
    # Direction frozen on calibration data. Higher scores predict membership.
    c, pos, neg = map(vec, (cal_out, members, nonmembers))
    f = Fraction(str(alpha))
    if not 0 < f < 1:
        raise ValueError("Invalid FPR")
    cutoff = np.sort(c)[len(c)-1-int(f*len(c))]
    tp, fp = int(sum(pos > cutoff)), int(sum(neg > cutoff))
    t, q = tp/len(pos), fp/len(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    def ppv(prior):
        den = prior*t+(1-prior)*q
        return prior*t/den if den else None
    return dict(auc=roc_auc_score(y,np.r_[pos,neg]), threshold=cutoff,
                tp=tp, fp=fp, fn=len(pos)-tp, tn=len(neg)-fp, tpr=t, fpr=q,
                advantage=t-q, ppv01=ppv(.01), ppv10=ppv(.10))

def choose_eta(rows, gamma=.01):
    # Each key maps to (exact recovery, PPL, task accuracy, rare accuracy, compute).
    if set(rows) != {0,.25,.5,1,2} or gamma <= 0:
        raise ValueError("Incomplete calibration grid")
    for row in rows.values():
        r,p,u,v,c = vec(row)
        if not (0 <= r <= 1 and p > 0 and 0 <= u <= 1 and 0 <= v <= 1 and c > 0):
            raise ValueError("Missing or invalid calibration metrics")
    r0,p0,u0,v0,c0 = rows[0]
    valid = [(r,e) for e,(r,p,u,v,c) in rows.items()
             if p <= 1.02*p0 and u >= u0-.01 and v >= v0-.02 and c <= 1.25*c0]
    r, e = min(valid)
    return e if r0-r >= gamma-1e-12 else 0

if __name__ == "__main__":
    p, m = [.50,.24,.16,.10], [.50,.10,.16,.24]
    z = paired_band(p,m,p,2,4,.6)
    assert z["gate"] == 1 and np.allclose([z["before"],z["after"]],[.28,.112])
    assert np.allclose(paired_band(p,m,p,2,4)["plus"], [.5,1/6,1/6,1/6])
    assert recover(["extra A", "A"],"A",1)["exact"] == 0
    assert recover(["extra A", "A"],"A",2)["first_hit"] == 2
    assert four_cell([[[1,0,0,1]]])["delta"] == 2
    assert membership([1]*100,[1],[1])["ppv01"] is None
    print("Non-Top-1-Privacy-Transfer metric checks passed")
