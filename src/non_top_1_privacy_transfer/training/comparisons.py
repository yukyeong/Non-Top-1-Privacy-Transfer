"""Additional matched-prefix and trajectory losses. No remote code or data."""
import math
import torch
from torch.nn import functional as F

METHODS = ("argmax", "topk", "reference_topk", "ghost", "sample", "reverse",
           "skew", "adaptive", "teacher_rollout", "student_rollout",
           "sequence", "oracle", "tail_weighted", "entropy")


@torch.no_grad()
def rollout(rows, net, vocab, device, rng, limit):
    """Generate the last up to limit tokens from the unchanged public context."""
    result = []
    was_training = net.training
    net.eval()
    try:
        for row in rows:
            context = row[:max(1, len(row)-limit)]
            while len(context) < len(row):
                x = torch.tensor([context], device=device)
                logits = net(input_ids=x, use_cache=False).logits[0, -1, :vocab].float()
                # This is a fixed-horizon token trajectory, EOS is a normal token.
                nxt = torch.multinomial(logits.softmax(-1).cpu(), 1, generator=rng)
                context.append(int(nxt.item()))
            result.append(context)
    finally:
        net.train(was_training)
    return result


def sparse_ce(logp, q, draws, rng):
    """w=q, with replacement. CE and gradient unbiased for a fixed teacher."""
    if draws < 1:
        raise ValueError("Need positive draw count")
    ids = torch.multinomial(q.detach().cpu(), draws, replacement=True, generator=rng)
    return -logp.gather(1, ids.to(logp.device)).mean(1)


def comparison_loss(method, logits, q, labels, k, rng, *, ref=None, forbidden=None):
    """Unreduced position losses. Inputs already exclude all padding."""
    if method == "sequence":
        return F.cross_entropy(logits, labels, reduction="none")
    if method == "argmax":
        return F.cross_entropy(logits, q.argmax(1), reduction="none")
    logp = logits.log_softmax(1)
    p = logp.exp()
    lq = q.clamp_min(torch.finfo(q.dtype).tiny).log()
    if method in ("topk", "reference_topk", "ghost", "tail_weighted"):
        basis = ref if method == "reference_topk" else q
        if basis is None or not 1 <= k <= q.size(1):
            raise ValueError("Invalid reference or head width")
        ids = basis.argsort(dim=1, descending=True, stable=True)[:, :k]
        head = q.gather(1, ids)
        if method == "ghost":
            mask = torch.ones_like(logp, dtype=torch.bool).scatter_(1, ids, False)
            ce = -(head * logp.gather(1, ids)).sum(1)
            if k == q.size(1):
                return ce
            return ce - (q * mask).sum(1)*logp.masked_fill(~mask, -torch.inf).logsumexp(1)
        if method == "tail_weighted":
            weights = torch.full_like(q, 2.).scatter_(1, ids, 1.)
            return -((weights*q) * logp).sum(1) / (weights*q).sum(1)
        if (head.sum(1) <= 0).any():
            raise ValueError("No teacher mass on selected support")
        return -(head * logp.gather(1, ids)).sum(1) / head.sum(1)
    if method == "sample":
        return sparse_ce(logp, q, k, rng)
    if method == "oracle":
        if not forbidden:
            raise ValueError("Oracle requires a restricted synthetic token set")
        keep = q.clone()
        keep[:, sorted(forbidden)] = 0
        if (keep.sum(1) <= 0).any():
            raise ValueError("Oracle removed all mass")
        return -(keep * logp).sum(1) / keep.sum(1)
    forward = (q * (lq-logp)).sum(1)
    reverse = (p * (logp-lq)).sum(1)
    if method == "reverse":
        return reverse
    if method == "skew":
        mix = torch.logaddexp(lq + math.log(.1), logp + math.log(.9))
        return (q*(lq-mix)).sum(1)
    if method == "adaptive":
        # Explicit AKL-style variant, not the authors' original training stack.
        # Relative L1 error on the teacher 50% head determines forward KL weight.
        ordered, idx = q.sort(dim=1, descending=True, stable=True)
        head = ordered.cumsum(1)-ordered < .5
        err = (ordered-p.detach().gather(1, idx)).abs()
        w = (err * head).sum(1) / err.sum(1).clamp_min(1e-12)
        return w*forward + (1-w)*reverse
    if method == "entropy":
        weights = -(q*lq).sum(1) / math.log(q.size(1))
        return -(q*logp).sum(1)*weights
    if method in ("teacher_rollout", "student_rollout"):
        return -(q*logp).sum(1)
    raise ValueError(f"Unknown comparison {method}")


def sampling_check(logits, q, draws, repeats, seed):
    """Compare sampled vs dense logit gradients on identical real training positions."""
    if repeats < 2:
        raise ValueError("Need at least two draws for a variance estimate")
    gen = torch.Generator().manual_seed(seed)
    x = logits.detach().double().requires_grad_(True)
    target = q.detach().double()
    target = target/target.sum(1, keepdim=True)
    lp = x.log_softmax(1)
    exact = -(target * lp).sum(1).mean()
    grad, = torch.autograd.grad(exact, x, retain_graph=True)
    mean, square, samples = torch.zeros_like(grad), torch.zeros_like(grad), []
    for _ in range(repeats):
        loss = sparse_ce(lp, target, draws, gen).mean()
        g, = torch.autograd.grad(loss, x, retain_graph=True)
        mean.add_(g)
        square.add_(g.square())
        samples.append(loss.item())
    mean.div_(repeats)
    vals = torch.tensor(samples, dtype=torch.float64)
    return dict(draws=draws, repeats=repeats, positions=len(x), dense_loss=exact.item(),
                loss_bias=vals.mean().item()-exact.item(), loss_variance=vals.var().item(),
                gradient_bias_norm=(mean-grad).norm().item(),
                gradient_variance_trace=((square-repeats*mean.square())/(repeats-1)).sum().item())
