"""Fixed calibration thresholds, separate from testing labels and ROC display."""
import numpy as np

from non_top_1_privacy_transfer_metrics import membership, vec


def working_points(cal_out, members, nonmembers, alphas=(.01, .001)):
    """Report actual counts and keep insufficient support visible in diagnostics."""
    c, pos, neg = map(vec, (cal_out, members, nonmembers))
    alphas = tuple(alphas)
    if not alphas or len(set(alphas)) != len(alphas):
        raise ValueError("Expected distinct nominal FPRs")
    rows = []
    for alpha in alphas:
        result = membership(c, pos, neg, alpha)
        rows.append({"alpha": float(alpha), "n_cal": len(c), "n_pos": len(pos),
                     "n_neg": len(neg), "resolution": 1 / len(neg),
                     "one_fp_resolvable": min(len(neg), len(c)) * alpha >= 1,
                     "meets_planned_pool": min(len(neg), len(c)) >= 10000,
                     **result})
    return rows


def paired_intervals(cal_out, test_by_pair, alpha=.01, draws=10000, seed=20261222):
    """Resample teacher pairs with replacement at a fixed calibration threshold.

    test_by_pair maps each independent pair to (positive_scores, negative_scores).
    Each pair must have both classes. For a draw with multiplicities w_i, AUC
    uses all positive/negative comparisons, including cross-pair comparisons.
    The pairwise tie-adjusted numerator matrix avoids re-sorting per draw.
    """
    if len(test_by_pair) < 2 or not isinstance(draws, int) or draws < 1:
        raise ValueError("Need at least two complete pairs and positive draws")
    ids = sorted(test_by_pair)
    pos, neg = zip(*[(vec(test_by_pair[k][0]), vec(test_by_pair[k][1])) for k in ids])
    point = working_points(cal_out, np.concatenate(pos), np.concatenate(neg), [alpha])[0]
    threshold = point["threshold"]
    counts = np.array([(len(a), len(b), np.count_nonzero(a > threshold),
                        np.count_nonzero(b > threshold)) for a, b in zip(pos, neg)], float)
    # For any positive, count strictly smaller scores plus half ties.
    sorted_neg = [np.sort(b) for b in neg]
    concordance = np.array([[.5 * (b.searchsorted(a, "left").sum()
                                    + b.searchsorted(a, "right").sum())
                             for b in sorted_neg] for a in pos])
    rng = np.random.default_rng(seed)
    n = len(ids)
    out = np.empty((draws, 3))
    for start in range(0, draws, 100):
        chunk = out[start:start + 100]
        w = rng.multinomial(n, np.full(n, 1/n), size=len(chunk))
        np_, nn, tp, fp = (w @ counts).T
        chunk[:, 0] = tp / np_
        chunk[:, 1] = fp / nn
        chunk[:, 2] = ((w @ concordance) * w).sum(1) / (np_ * nn)
    ci = np.quantile(out, [.025, .975], axis=0)
    return {"point": point, "n_pairs": n, "draws": draws, "seed": seed,
            "descriptive95": dict(zip(("tpr", "fpr", "auc"), ci.T.tolist()))}
