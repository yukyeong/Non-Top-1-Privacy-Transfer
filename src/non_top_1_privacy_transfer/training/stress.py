"""Single-teacher KD and target-level calibration on aligned public windows.

The input models are frozen FP32 causal LMs. Each batch holds one or more
independent right-padded sequences. Public format_ranges maps a batch index to
[lo, hi) intervals in row-major Batch.valid order (zero predicts token 1).
A supplied empty mapping selects no positions, overriding format_windows.

match returns one row per setting. flops and train_s in these rows are the
cost of the entire shared grid and must be counted once. No recovery scores
or answer strings are inputs to this module.
"""
import copy
from functools import lru_cache
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from ..models.reference import reseed, tokenizer

CONTROLS = ("target", "random", "permute")
POOLS = (16, 32, 128)
ETAS = (0.25, 0.5, 1., 2.)
TOPK = {"teacher_top1": 1, "topk8": 8, "topk32": 32, "topk128": 128}
SEED = 20261222


@lru_cache(maxsize=4)
def _token_flags(folder):
    tok = tokenizer(folder)
    return torch.tensor([float(any(c in "0123456789-" for c in tok.decode([i])))
                         for i in range(len(tok))])


def _flags(ref, method, device, vocab):
    flags = method.get("flags")
    if flags is None:
        folder = method.get("tokenizer_path", getattr(ref.config, "_name_or_path", ""))
        if not folder:
            raise ValueError("Pass flags or the public tokenizer_path")
        flags = _token_flags(str(folder))
    flags = torch.as_tensor(flags, dtype=torch.float32, device=device)
    if flags.shape != (vocab,) or not ((flags == 0) | (flags == 1)).all():
        raise ValueError("Require one binary format flag per vocabulary row")
    return flags.detach()


def _format_mask(lengths, method, device):
    """Public features only. Never derive a mask from teacher scores or labels."""
    mask = torch.zeros(sum(lengths), dtype=torch.bool)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    ranges = method.get("format_ranges")
    if ranges is None:
        count = method.get("format_windows", 0)
        tail = method.get("format_tail", 8)
        if not 0 <= count <= len(lengths) or tail < 1:
            raise ValueError("Invalid format_windows or format_tail")
        ranges = {i: [(max(0, n-tail), n)] for i, n in enumerate(lengths[:count])}
    for idx, intervals in ranges.items():
        i = int(idx)  # JSON object keys may be decimal strings.
        if not 0 <= i < len(lengths):
            raise ValueError("Unknown public window")
        for lo, hi in intervals:
            if not 0 <= lo < hi <= lengths[i]:
                raise ValueError("Format range outside valid predictive positions")
            mask[offsets[i]+lo:offsets[i]+hi] = True
    return mask.to(device)


def _layout(ref, teacher, batches, method):
    if not batches:
        raise ValueError("At least one window is required")
    device = batches[0].tokens.device
    vocab = method.get("vocab", ref.config.vocab_size)
    if method.get("proxy_mode", "format") not in ("format", "legacy", "format_only"):
        raise ValueError("Unknown proxy mode")
    for model in (ref, teacher):
        if model.training or any(p.requires_grad or p.device != device or p.dtype != torch.float32
                                 for p in model.parameters()):
            raise ValueError("Expected co-located frozen FP32 models in eval mode")
        if model.config.vocab_size < vocab:
            raise ValueError("Incompatible output vocabulary")
    for b in batches:
        if (b.tokens.ndim != 2 or b.tokens.shape[0] < 1 or b.tokens.shape[1] < 2
                or b.attention.shape != b.tokens.shape or b.tokens.device != device
                or b.attention.device != device):
            raise ValueError("Expected co-located sequences")
    # One transfer for the whole mask, avoiding per-window shape synchronizations.
    masks = torch.cat([b.attention.reshape(-1) for b in batches]).cpu()
    lengths = []
    for b, segment in zip(batches, masks.split([b.attention.numel() for b in batches])):
        m = segment.view_as(b.attention)
        valid = m.bool()
        if (not valid[:, :2].all() or (valid[:, 1:] & ~valid[:, :-1]).any()
                or (m != valid).any()):
            raise ValueError("Attention must be binary with trailing padding only")
        lengths.append(int(valid[:, 1:].sum()))
    mask = _format_mask(lengths, method, device)
    return device, vocab, lengths, mask


class _Cost:
    """Measure real dispatched ops once per shape and phase within this invocation."""
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        if self.cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()
        self.cache = {}
        self.flops = 0

    def call(self, key, fn, *args):
        if key in self.cache:
            result = fn(*args)
        else:
            with FlopCounterMode(display=False) as counter:
                result = fn(*args)
            self.cache[key] = int(counter.get_total_flops())
        self.flops += self.cache[key]
        return result

    def report(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return dict(train_s=perf_counter() - self.start, flops=self.flops,
                    peak_MiB=(torch.cuda.max_memory_allocated(self.device)/2**20 if self.cuda else None),
                    flop_shapes=len(self.cache), flop_method="FlopCounterMode per phase/shape")


def _logits(model, b, n, vocab):
    # Equivalent to Batch.logits under _layout's right-padding invariant.
    raw = model(input_ids=b.tokens, attention_mask=b.attention, use_cache=False).logits
    if len(raw) == 1:
        return raw[0, :n, :vocab].float()
    return raw[:, :-1, :vocab][b.valid].float()


def _rank(scores, k):
    """Exact stable top k, ties resolved by ascending token ID, including kth ties."""
    if not 1 <= k <= scores.size(1):
        raise ValueError("Requested rank outside vocabulary")
    if k == 1:
        return scores.argmax(1, keepdim=True)
    if k == scores.size(1):
        return torch.argsort(scores, dim=1, descending=True, stable=True)
    values, indices = scores.topk(k+1, dim=1)
    # Sorting the small selected set by ID before stable score sort resolves all
    # internal ties. Only rows tied at the cutoff need a full-vocabulary sort.
    ids = indices[:, :k].sort(1).values
    order = torch.argsort(scores.gather(1, ids), dim=1, descending=True, stable=True)
    ids = ids.gather(1, order)
    tied = values[:, k-1] == values[:, k]
    if tied.any():
        ids[tied] = torch.argsort(scores[tied], dim=1, descending=True, stable=True)[:, :k]
    return ids


def _proxy(probs, ids, flags, mask, method):
    h = (-probs.gather(1, ids).clamp_min(1e-12).log()/20).clamp_max(1.)
    rho = (.5*h + .5*flags[ids]).mean(1)
    if method.get("proxy_mode", "format") != "legacy":
        rho = torch.where(mask, rho + .75*(1.-rho), rho)
    return rho


def _draw(pool_ids, generator):
    draws = torch.rand(pool_ids.shape, generator=generator, dtype=torch.float64, device="cpu")
    return pool_ids.gather(1, draws.topk(7, dim=1, largest=False).indices.to(pool_ids.device))


def _shuffle(rho, seed):
    order = torch.randperm(len(rho), generator=torch.Generator().manual_seed(seed), device="cpu")
    return rho[order.to(rho.device)]


def _only(method):
    return method.get("format_only", False) or method.get("proxy_mode") == "format_only"


def _band(q, ids, winner, mask, method):
    eligible = (winner[:, None] != ids).all(1)
    gate = eligible & mask if _only(method) else eligible
    return q.gather(1, ids), eligible, gate


def _mix(values, eligible, gate, rho, eta):
    strength = (eta*rho).clamp_max(1.)*gate
    changed = torch.lerp(values, values.mean(1, keepdim=True), strength[:, None])
    mass = values.sum(1)
    moved = (changed-values).abs().sum(1)
    return changed, dict(eligible=eligible, gate=gate, proxy=rho, strength=strength,
                         moved=moved, mass=mass, edited=moved > 1e-8,
                         residual=(changed.sum(1)-mass).abs())


def _summarize(diag, mask):
    # Per-response tensors have already been detached and reduced to O(positions).
    result = dict.fromkeys(("eligible", "gate", "mass", "strength", "moved", "proxy",
                            "edited", "winner_change", "max_residual"))
    result.update(format_positions=int(mask.sum()))
    if not diag:
        return result
    for key, v in diag.items():
        if key == "residual":
            result["max_residual"] = float(v.max())
            continue
        result[key] = float(v.double().mean())
        result["format_"+key] = (float(v[mask].double().mean())
                                 if result["format_positions"] else None)
    if not all(math.isfinite(x) for x in result.values() if x is not None):
        raise FloatingPointError("Nonfinite target diagnostics")
    if (result["max_residual"] or 0.) > 1e-5:
        raise FloatingPointError("Excess band mass drift")
    if result["gate"] is not None and result["winner_change"]:
        raise FloatingPointError("Single-teacher winner changed")
    return result


@torch.no_grad()
def _public(ref, b, n, vocab, flags, mask, method, gen):
    z = _logits(ref, b, n, vocab)
    if method["name"] == "random":
        ids = _draw(_rank(z, method["pool"])[:, 1:], gen)
    else:
        ids = _rank(z, 8)[:, 1:]
    return ids.contiguous(), _proxy(z.softmax(1), ids, flags, mask, method)


def _permuted(ref, batches, lengths, vocab, flags, mask, method, cost):
    """Cache compact public IDs and scores so permutation needs one reference pass."""
    ids, rho = [], []
    offset = 0
    for b, n in zip(batches, lengths):
        args = (ref, b, n, vocab, flags, mask[offset:offset+n], method, None)
        band, score = cost.call(("public", tuple(b.tokens.shape), n), _public, *args)
        ids.append(band)
        rho.append(score)
        offset += n
    return torch.cat(ids), _shuffle(torch.cat(rho), method.get("control_seed", SEED))


@torch.no_grad()
def _target(ref, teacher, b, n, vocab, flags, mask, method, gen, perm, tau):
    name = method["name"]
    logits = _logits(teacher, b, n, vocab)
    q = (logits if tau == 1 else logits/tau).softmax(1)
    del logits
    if name in CONTROLS:
        ids, rho = perm if perm is not None else _public(ref, b, n, vocab, flags, mask, method, gen)
        winner = q.argmax(1)
        changed, d = _mix(*_band(q, ids, winner, mask, method), rho, method["eta"])
        q.scatter_(1, ids, changed)
        d["winner_change"] = q.argmax(1) != winner
        return q, d
    if name in TOPK:
        ids = _rank(q, TOPK[name])
        values = q.gather(1, ids)
        mass = values.sum(1)
        kept = values / mass[:, None]
        moved = (q.sum(1)-mass).abs() + (kept-values).abs().sum(1)
        winner = ids[:, 0]
        q.zero_().scatter_(1, ids, kept)
        return (winner if name == "teacher_top1" else q), dict(
            mass=mass, moved=moved, winner_change=q.argmax(1) != winner)
    return q, {}


def _micro(student, ref, teacher, b, n, vocab, flags, mask, method, gen, perm, tau, denom):
    target, diag = _target(ref, teacher, b, n, vocab, flags, mask, method, gen, perm, tau)
    logits = _logits(student, b, n, vocab)
    if method["name"] == "teacher_top1":
        loss = F.cross_entropy(logits, target, reduction="sum")
    else:
        logp = F.log_softmax(logits if tau == 1 else logits/tau, dim=1)
        loss = -(target*logp).sum() * tau**2
    (loss/denom).backward()
    return loss.detach(), diag


def fit(ref, teacher, batches, method, seed, *, lr=5e-5, logical=32, progress=None):
    """Train a fresh FP32 student. progress, if given, receives one dict per update."""
    name = method["name"]
    if name not in (*CONTROLS, *TOPK, "full", "temp2", "temp4"):
        raise ValueError(f"Unknown method {name}")
    if logical < 1 or not (0 < lr and math.isfinite(lr)):
        raise ValueError("Invalid optimizer settings")
    if name in CONTROLS and not (method["eta"] >= 0 and math.isfinite(method["eta"])):
        raise ValueError("Invalid eta")
    if name == "random" and method["pool"] not in POOLS:
        raise ValueError("Unknown random pool")
    device, vocab, lengths, mask = _layout(ref, teacher, batches, method)
    cost = _Cost(device)
    flags = _flags(ref, method, device, vocab) if name in CONTROLS else None
    student = copy.deepcopy(ref).requires_grad_(True).train()
    reseed(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=.01, foreach=False)
    gen = torch.Generator().manual_seed(method.get("control_seed", SEED))
    perm = (_permuted(ref, batches, lengths, vocab, flags, mask, method, cost)
            if name == "permute" else None)
    tau = {"temp2": 2., "temp4": 4.}.get(name, 1.)
    traces = {}
    positions = 0
    total_loss = 0.
    ends = method.get("batch_ends")
    if ends is None:
        ends = [*range(logical, len(batches), logical), len(batches)]
    if (not ends or ends[-1] != len(batches)
            or any(type(end) is not int or end <= start
                   for start, end in zip([0, *ends[:-1]], ends))):
        raise ValueError("batch_ends must strictly increase through len(batches)")
    steps = len(ends)
    start = 0
    for step, end in enumerate(ends, 1):
        denom = sum(lengths[start:end])
        opt.zero_grad(set_to_none=True)
        losses = []
        for j in range(start, end):
            b, n = batches[j], lengths[j]
            sl = slice(positions, positions+n)
            override = None if perm is None else (perm[0][sl], perm[1][sl])
            loss, diag = cost.call(("micro", tuple(b.tokens.shape), n), _micro, student, ref, teacher,
                                   b, n, vocab, flags, mask[sl], method, gen, override, tau, denom)
            losses.append(loss)
            for k, v in diag.items():
                traces.setdefault(k, []).append(v)
            positions += n
        value = float(torch.stack(losses).double().sum())
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        total_loss += value
        cost.call(("adamw", step == 1), opt.step)
        start = end
        if progress:
            progress(dict(step=step, steps=steps, positions=positions, loss=value/denom,
                          train_s=perf_counter()-cost.start))
    opt.zero_grad(set_to_none=True)
    diag = _summarize({k: torch.cat(v) for k, v in traces.items()}, mask)
    metrics = dict(loss=total_loss/positions, positions=positions, steps=steps,
                   **cost.report(), **diag)
    return student.requires_grad_(False).eval(), metrics


def _grid_batch(ref, teacher, b, n, vocab, flags, mask, method, generators):
    q = _logits(teacher, b, n, vocab).softmax(1)
    winner = q.argmax(1)
    z = _logits(ref, b, n, vocab)
    ranked = _rank(z, max(POOLS))[:, 1:]
    probs = z.softmax(1)
    chunks = {}
    for pool in (None, *POOLS):
        ids = ranked[:, :7] if pool is None else _draw(ranked[:, :pool-1], generators[pool])
        rho = _proxy(probs, ids, flags, mask, method)
        chunks[pool] = (*_band(q, ids, winner, mask, method), rho)
    return chunks


@torch.no_grad()
def match(ref, teacher, batches, method):
    """Joint 20-row grid. Compare public gates and actual L1 on development only.

    Each row gives a candidate's mean over effective positions. The two scores
    to match against a target row are gate and moved. This function never
    selects a setting or uses withheld responses. It has no student cost.
    """
    device, vocab, lengths, mask = _layout(ref, teacher, batches, method)
    if vocab < max(POOLS):
        raise ValueError("The calibration grid requires at least 128 vocabulary rows")
    cost = _Cost(device)
    flags = _flags(ref, method, device, vocab)
    seed = method.get("control_seed", SEED)
    generators = {pool: torch.Generator().manual_seed(seed) for pool in POOLS}
    buffers = {p: [] for p in (None, *POOLS)}
    offset = 0
    for b, n in zip(batches, lengths):
        data = cost.call(("grid", tuple(b.tokens.shape), n), _grid_batch,
                         ref, teacher, b, n, vocab, flags, mask[offset:offset+n], method, generators)
        for pool, chunk in data.items():
            buffers[pool].append(chunk)
        offset += n
    rows = []
    for pool, chunks in buffers.items():
        values, eligible, gate, rho = [torch.cat(items) for items in zip(*chunks)]
        choices = [("random", rho)] if pool else [("target", rho), ("permute", _shuffle(rho, seed))]
        for name, score in choices:
            for eta in ETAS:
                _, diag = _mix(values, eligible, gate, score, eta)
                rows.append(dict(name=name, pool=pool, eta=eta, positions=offset,
                                 **_summarize(diag, mask)))
    report = cost.report()
    return [dict(row, **report) for row in rows]
