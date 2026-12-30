"""Importance sampling of soft cross entropy on a fixed teacher target."""
import numpy as np
from .reference_band import distribution


def estimate(q, logp, proposal, draws, seed):
    """Estimate CE and the student logit gradient, using the same sampled IDs."""
    p, w = distribution(q), distribution(proposal)
    lp = np.asarray(logp, float)
    if not (p.shape == w.shape == lp.shape and np.isfinite(lp).all()
            and abs(np.logaddexp.reduce(lp)) <= 1e-7):
        raise ValueError("Expected aligned normalized student log-probabilities")
    if (w[p > 0] <= 0).any() or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Proposal must cover target support and draws must be positive")
    ids = np.random.default_rng(seed).choice(len(p), size=draws, replace=True, p=w/w.sum())
    weights = p[ids]*w.sum()/w[ids]/draws
    grad = np.exp(lp)*weights.sum() - np.bincount(ids, weights=weights, minlength=len(p))
    return dict(loss=float(-weights @ lp[ids]), gradient=grad, sampled_ids=ids,
                dense_loss=float(-p @ lp), dense_gradient=np.exp(lp)-p)
