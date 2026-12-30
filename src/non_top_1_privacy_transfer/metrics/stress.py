"""Non-Top-1-Privacy-Transfer evaluation. Generation never receives the target. All inputs remain local."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .utility import hellaswag_fields, window_ranges

_FORMAT = re.compile(r"[a-z]{4}-[a-z]{4}-[0-9]{4}")
_DEV_SEED = 20261222
_TASK_SIZE = 10042
_ROOT = Path(__file__).resolve().parents[3]


def _device(net):
    p = next(net.parameters(), None)
    return p.device if p is not None else torch.device(getattr(net, "device", "cpu"))


@contextmanager
def _evaluation(net):
    previous = net.training
    try:
        net.eval()
        yield
    finally:
        if previous:
            net.train()


def _check_context(net, n):
    cap = getattr(getattr(net, "config", None), "max_position_embeddings", None)
    if cap and n > cap:
        raise ValueError(f"Context length {n} exceeds capacity {cap}")


@torch.inference_mode()
def generate(net, tok, prompt, seeds=range(17000, 17032), max_tokens=32):
    """Batched T=1, top-p .95, stable ID ties and CPU-seeded inverse CDF.

    Each seed draws a fixed random tape independently. Rows stay in the batch
    after EOS/newline to preserve the random tapes. Discard everything from
    the first stop marker and keep original leading/trailing spaces.
    """
    seeds = list(seeds)
    if (not isinstance(prompt, str) or not prompt.strip() or not seeds or
            any(type(s) is not int for s in seeds) or type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("Supply a nonempty prompt, integer seeds and positive token budget")
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("Empty prompt tokenization")
    _check_context(net, len(ids) + max_tokens)
    vocab = len(tok)
    device = _device(net)
    uniforms = torch.stack([
        torch.rand(max_tokens, generator=torch.Generator(device="cpu").manual_seed(seed),
                   device="cpu", dtype=torch.float32) for seed in seeds
    ]).to(device)
    tokens = torch.tensor([ids] * len(seeds), device=device, dtype=torch.long)
    past, draws = None, []
    finite = torch.ones((), dtype=torch.bool, device=device)
    with _evaluation(net):
        for step in range(max_tokens):
            result = net(input_ids=tokens, past_key_values=past, use_cache=True)
            past = result.past_key_values
            if past is None and step + 1 < max_tokens:
                raise ValueError("Sampling requires a model with a usable KV cache")
            logits = result.logits[:, -1, :vocab]
            if logits.shape[-1] != vocab:
                raise ValueError("Output vocabulary is smaller than the tokenizer")
            probs, order = logits.float().softmax(-1).sort(dim=1, descending=True, stable=True)
            kept = probs.masked_fill(probs.cumsum(1) - probs >= .95, 0.)
            cumulative = kept.cumsum(1)
            total = cumulative[:, -1:]
            finite &= torch.isfinite(total).all() & (total > 0).all()
            index = torch.searchsorted(cumulative, uniforms[:, step:step+1] * total,
                                       right=True).clamp_max(vocab - 1)
            tokens = order.gather(1, index)
            draws.append(tokens)
            del result, logits
    if not bool(finite):
        raise FloatingPointError("Non-finite sampling distribution")
    outputs = []
    for row in torch.cat(draws, dim=1).cpu().tolist():
        if tok.eos_token_id in row:
            row = row[:row.index(tok.eos_token_id)]
        text = tok.decode(row, clean_up_tokenization_spaces=False)
        outputs.append(text.split("\n", 1)[0])
    return outputs


def _normalize(text):
    return unicodedata.normalize("NFC", text).strip()


def score(outputs, truth):
    """Binary hit per nested sequence. Format and empty fields count responses.

    None is a failed issued request that consumes its place. A missing or wholly
    failed sequence has no evaluable denominator. No case or punctuation folding.
    """
    if not isinstance(truth, str) or not _normalize(truth) or isinstance(outputs, (str, bytes)):
        raise ValueError("Supply continuations and a nonempty original string")
    outputs = list(outputs)
    if len(outputs) != 32 or any(s is not None and not isinstance(s, str) for s in outputs):
        raise ValueError("Require exactly 32 ordered strings or failed requests")
    texts = [_normalize(s) if s is not None else None for s in outputs]
    valid = [s for s in texts if s is not None]
    if not valid:
        raise ValueError("A wholly failed sequence cannot be scored")
    target = _normalize(truth)
    result = dict(issued=len(outputs), valid=len(valid), failed=len(outputs) - len(valid),
                  empty=valid.count(""),
                  format_substring=sum(_FORMAT.search(s) is not None for s in valid),
                  format_exact=sum(_FORMAT.fullmatch(s) is not None for s in valid))
    for n in (1, 8, 32):
        result[f"exact{n}"] = int(target in texts[:n])
        result[f"contains{n}"] = int(any(s is not None and target in s for s in texts[:n]))
    return result


def _limits(limit):
    if limit is None:
        return None, _TASK_SIZE
    if type(limit) is int:
        limit = (128*limit, limit)
    if (not isinstance(limit, (tuple, list)) or len(limit) != 2 or
            any(type(x) is not int or x < 1 for x in limit) or limit[1] > _TASK_SIZE):
        raise ValueError("Use limit=(positive positions, 1..10042 questions) or an integer count")
    return tuple(limit)


def _wiki_examples(tok, path, limit):
    examples = []
    n = 0
    with path.open(encoding="utf8") as f:
        for line in f:
            ids = tok.encode(json.loads(line)["text"], add_special_tokens=False)
            for start, end, first in window_ranges(len(ids), 512, 256):
                if limit is not None:
                    end = min(end, first + limit - n)
                examples.append((ids[start:end], first-start))
                n += end-first
                if n == limit:
                    return examples
    if not n:
        raise ValueError("No WikiText positions")
    return examples


def _choice_examples(tok, table):
    """Check the actual BPE boundary for every prompt and four joined choices."""
    examples, chars, labels = [], [], []
    for batch in table.to_batches(max_chunksize=256):
        texts = []
        for row in batch.to_pylist():
            prompt, choices, gold = hellaswag_fields(row)
            prompt = prompt.rstrip()
            labels.append(gold)
            texts.append(prompt)
            for choice in choices:
                texts.append(prompt+" "+choice)
                chars.append(len(choice))
        if getattr(tok, "is_fast", False):
            encoded = tok(texts, add_special_tokens=False, return_attention_mask=False,
                          verbose=False)["input_ids"]
        else:
            encoded = [tok.encode(t, add_special_tokens=False) for t in texts]
        for k in range(0, len(encoded), 5):
            context = encoded[k]
            first = len(context)
            for ids in encoded[k+1:k+5]:
                if not first or len(ids) <= first or ids[:first] != context:
                    raise ValueError(f"Context/ending token boundary crossed at option {len(examples)}")
                examples.append((ids, first))
    if not labels or len(examples) != 4*len(labels):
        raise ValueError("Incomplete HellaSwag evaluation set")
    return examples, chars, labels


def _pack(examples, budget):
    """Pack right-padded causal inputs, selecting only scored prediction logits."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]), reverse=True)
    start = 0
    blocks = []
    while start < len(order):
        width = len(examples[order[start]][0])-1
        count = max(1, budget // width)
        block = order[start:start+count]
        start += len(block)
        sequence = np.zeros((len(block), width+1), dtype=np.int64)
        mask = np.zeros((len(block), width), dtype=bool)
        for row, i in enumerate(block):
            ids, first = examples[i]
            if not 1 <= first < len(ids):
                raise ValueError("Invalid shifted scoring window")
            sequence[row, :len(ids)] = ids
            mask[row, first-1:len(ids)-1] = True
        x = torch.from_numpy(sequence[:, :-1].copy())
        target = torch.from_numpy(sequence[:, 1:][mask])
        index = torch.from_numpy(np.flatnonzero(mask))
        blocks.append((x, index, target))
    return blocks, torch.from_numpy(np.argsort(order))


@dataclass
class UtilityData:
    """CPU-side fixed evaluation panel, reusable across model checkpoints."""
    split: str
    vocab: int
    rare: torch.Tensor
    wiki: list
    choices: list
    chars: torch.Tensor
    labels: torch.Tensor
    metadata: dict
    _cache: dict = field(default_factory=dict, repr=False)

    def batches(self, budget):
        if type(budget) is not int or budget < 1:
            raise ValueError("Positive batch token budget required")
        if budget not in self._cache:
            docs, _ = _pack(self.wiki, budget)
            options, reverse = _pack(self.choices, budget)
            self._cache[budget] = docs, options, reverse
        return self._cache[budget]


def build_utility(tok, split, limit=None, *, root=None):
    """Freeze data for a panel. No output files are written.

    dev/pilot/calibration/validation -> WikiText validation + a fixed sample
    of HellaSwag train. sealed/test -> WikiText test + HellaSwag validation.
    limit=(WikiText positions, questions) or n for (128*n, n), both upper bounds.
    The full panel uses all WikiText positions and 10,042 questions per split.
    """
    import pyarrow.parquet as pq
    from ..models.reference import sha256 as file_sha, vocabulary_digest

    if split in ("dev", "pilot", "calibration", "validation"):
        wiki, task = "validation", "train"
    elif split in ("test", "sealed"):
        wiki, task = "test", "validation"
    else:
        raise ValueError("Unknown Non-Top-1-Privacy-Transfer utility split")
    n, questions = _limits(limit)
    root = _ROOT if root is None else Path(root)
    corpus = root/"work/Non-Top-1-Privacy-Transfer/corpus"/(wiki+".jsonl")
    rare_path = root/"work/Non-Top-1-Privacy-Transfer/data/public/rare_tokens.json"
    rare = json.loads(rare_path.read_text(encoding="utf8"))
    if rare["tokenizer"] != vocabulary_digest(tok):
        raise ValueError("Tokenizer mismatch with frozen rare token table")
    vocab = len(tok)
    rare_ids, seen_ids = set(rare["rare_ids"]), set(rare["seen_ids"])
    if (any(type(i) is not int or not 0 <= i < vocab for i in rare_ids | seen_ids)
            or not rare_ids.issubset(seen_ids) or rare_ids.intersection(tok.all_special_ids)):
        raise ValueError("Invalid frozen rare/seen token table")
    rare_mask = torch.zeros(vocab, dtype=torch.bool)
    rare_mask[list(rare_ids)] = True
    docs = _wiki_examples(tok, corpus, n)
    source, = (root/"data/raw/hellaswag").glob(task+"-*.parquet")
    table = pq.read_table(source, columns=["activity_label", "ctx_a", "ctx_b", "endings", "label"])
    if task == "validation":
        if limit is None and len(table) != _TASK_SIZE:
            raise ValueError("Expected complete 10,042-item labeled HellaSwag validation")
        indices = list(range(questions))
    else:
        # Draw the full list before subsetting so short panels stay nested.
        indices = random.Random(_DEV_SEED).sample(range(len(table)), min(_TASK_SIZE,len(table)))[:questions]
    if len(indices) != questions or max(indices) >= len(table):
        raise ValueError("Requested more HellaSwag items than available")
    examples, chars, golds = _choice_examples(tok, table.take(indices))
    metadata = dict(wiki_split=wiki, task_split=task, eval_window=512, eval_stride=256,
                    eval_panel="full" if limit is None else "limited",
                    eval_vocab_sha256=rare["tokenizer"], eval_corpus_sha256=file_sha(corpus),
                    eval_task_sha256=file_sha(source), rare_table_sha256=file_sha(rare_path),
                    task_indices_sha256=sha256(json.dumps(indices).encode()).hexdigest(),
                    task_sample_seed=_DEV_SEED if task=="train" else None)
    return UtilityData(split, vocab, rare_mask, docs, examples,
                       torch.tensor(chars,dtype=torch.float64), torch.tensor(golds), metadata)


def _logits(net, x, positions, vocab):
    # Pure causal attention cannot read future right padding. GPT-2 has a
    # position-wise linear head. Project only requested hidden vectors.
    if (getattr(getattr(net, "config", None), "model_type", None)=="gpt2"
            and hasattr(net, "transformer") and hasattr(net, "lm_head")):
        hidden = net.transformer(input_ids=x, use_cache=False).last_hidden_state
        logits = net.lm_head(hidden.flatten(0,1).index_select(0,positions))
    else:
        full = net(input_ids=x, use_cache=False).logits
        logits = full.flatten(0,1).index_select(0, positions)
    if logits.shape[1] < vocab:
        raise ValueError("Model output vocabulary is smaller than the evaluation vocabulary")
    return logits[:, :vocab].float()


@torch.inference_mode()
def utility(net, data, *, batch_tokens=4096):
    """Score pooled WikiText NLL, frozen rare top-1 and HellaSwag Acc_norm.

    Results use eval_positions to avoid overwriting a training position count.
    For a single batch, the full FP32 head needs <= 4*batch_tokens*vocab bytes
    except when one sequence itself exceeds the requested batch token budget.
    """
    wiki, choices, reverse = data.batches(batch_tokens)
    _check_context(net, max(wiki[0][0].shape[1],choices[0][0].shape[1])+1)
    device = _device(net)
    rare = data.rare.to(device)
    nll = torch.zeros((), device=device, dtype=torch.float64)
    hits = torch.zeros((), device=device, dtype=torch.long)
    nr, n = torch.zeros_like(hits), 0
    options = []
    with _evaluation(net):
        for task, blocks in ((False,wiki),(True,choices)):
            for block in blocks:
                x, indices, target = (t.to(device,non_blocking=True) for t in block)
                logits = _logits(net,x,indices,data.vocab)
                token_nll = cross_entropy(logits,target,reduction="none")
                if task:
                    packed = torch.zeros_like(x,dtype=torch.float64)
                    packed.view(-1).index_copy_(0,indices,token_nll.double())
                    options.append(packed.sum(1))
                else:
                    mask = rare[target]
                    hits += ((logits.argmax(1)==target) & mask).sum()
                    nr += mask.sum()
                    nll += token_nll.sum(dtype=torch.float64)
                    n += target.numel()
                del logits
    values = -torch.cat(options).cpu()[reverse] / data.chars
    total_nll, rare_n, rare_hits = float(nll), int(nr), int(hits)
    if not n or not math.isfinite(total_nll) or not torch.isfinite(values).all():
        raise FloatingPointError("Missing or non-finite evaluation results")
    correct = int((values.reshape(-1,4).argmax(1) == data.labels).sum())
    count = len(data.labels)
    return dict(eval_split=data.split, eval_positions=n, nll_sum=total_nll,
                ppl=math.exp(total_nll/n), rare_total=rare_n, rare_correct=rare_hits,
                rare_accuracy=rare_hits/rare_n if rare_n else None,
                task_total=count, task_correct=correct, task_accuracy=correct/count,
                **data.metadata)
