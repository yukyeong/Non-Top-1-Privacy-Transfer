"""Pool raw token and task counts without averaging batch perplexities."""
from collections import Counter
from math import exp, isfinite
from numbers import Integral


def rare_types(public_ids, special_ids=(), max_count=100):
    """Freeze from public training target positions, omitting unseen and special IDs."""
    if max_count < 1:
        raise ValueError("Positive max_count required")
    counts = Counter(public_ids)
    return sorted({k for k, n in counts.items() if 1 <= n <= max_count} - set(special_ids))


def aggregate(rows):
    """Combine disjoint shards for ONE model and ONE split.

    Empty rare/task denominators are explicitly unavailable for calibration.
    """
    keys = ("positions", "rare_correct", "rare_total", "task_correct", "task_total")
    counts = Counter({k: 0 for k in keys})
    nll = 0.
    for row in rows:
        if any(not isinstance(row[k], Integral) or row[k] < 0 for k in keys):
            raise ValueError("Nonnegative integer counts required")
        v = float(row["nll_sum"])
        if (not isfinite(v) or v < 0 or (not row["positions"] and v != 0) or
                not row["rare_correct"] <= row["rare_total"] <= row["positions"]
                or row["task_correct"] > row["task_total"]):
            raise ValueError("Invalid NLL, numerator or denominator")
        nll += v
        counts.update({k: int(row[k]) for k in keys})
    if not counts["positions"]:
        raise ValueError("No valid target positions")
    def rate(group):
        den = counts[group + "_total"]
        return counts[group + "_correct"] / den if den else None
    return {**counts, "nll_sum": nll, "ppl": exp(nll / counts["positions"]),
            "rare_accuracy": rate("rare"), "task_accuracy": rate("task")}


def window_ranges(length, window=512, stride=256):
    """Yield (start, end, first_target) in absolute document coordinates."""
    if not all(isinstance(v, Integral) for v in (length, window, stride)):
        raise ValueError("Expected integer lengths")
    if length < 0 or not 1 <= stride < window:
        raise ValueError("Need nonnegative length and 1 <= stride < window")
    start, first = 0, 1
    while first < length:
        end = min(start + window, length)
        yield start, end, first
        start += stride
        first = end


def score_corpus(documents, tokenizer, rare_ids, scorer, window=512, stride=256,
                 seen_ids=None):
    """The scorer(input_ids, first_target) returns summed NLL and top1 predictions
    only for targets beginning at first_target (relative to input_ids).
    """
    rare = set(rare_ids)
    seen = None if seen_ids is None else set(seen_ids)
    special = set(tokenizer.all_special_ids)
    if rare & special or (seen is not None and not rare.issubset(seen)):
        raise ValueError("Invalid frozen rare or seen ID set")
    observed_rare, observed_unseen = set(), set()
    nll, n, ndoc, nr, hits, nu, unseen_hits = 0., 0, 0, 0, 0, 0, 0
    for text in documents:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        ndoc += 1
        for start, end, first in window_ranges(len(ids), window, stride):
            loss, top1 = scorer(ids[start:end], first-start)
            if len(top1) != end-first or not isfinite(loss) or loss < 0:
                raise ValueError("Invalid NLL or shifted token alignment")
            nll += float(loss)
            n += end - first
            for gold, prediction in zip(ids[first:end], top1):
                if gold in rare:
                    observed_rare.add(gold)
                    nr += 1
                    hits += int(gold == prediction)
                elif seen is not None and gold not in special and gold not in seen:
                    observed_unseen.add(gold)
                    nu += 1
                    unseen_hits += int(gold == prediction)
    if not n:
        raise ValueError("No in-document target positions for utility evaluation")
    return dict(positions=n, documents=ndoc, nll_sum=nll, ppl=exp(nll/n),
                rare_correct=hits, rare_total=nr, rare_types=len(observed_rare),
                rare_types_frozen=len(rare), rare_accuracy=hits/nr if nr else None,
                unseen_types=len(observed_unseen) if seen is not None else None,
                unseen_total=nu if seen is not None else None,
                unseen_correct=unseen_hits if seen is not None else None,
                unseen_accuracy=unseen_hits/nu if nu else None)


def hellaswag_fields(row):
    """Follow the EleutherAI HellaSwag normalization in the lm-evaluation-harness project (see NOTICE)."""
    import re

    def clean(text):
        value = text.strip().replace(" [title]", ". ")
        return re.sub(r"\[.*?\]", "", value).replace("  ", " ")

    if "query" in row:
        prompt, choices, gold = row["query"], row["choices"], row["gold"]
    else:
        prompt = clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        choices, gold = [clean(s) for s in row["endings"]], row["label"]
    if (not isinstance(prompt, str) or not prompt.strip()
            or not isinstance(choices, (list, tuple)) or len(choices) != 4
            or any(not isinstance(c, str) or not c.strip() for c in choices)
            or str(gold) not in {"0", "1", "2", "3"}):
        raise ValueError("Expected four nonempty endings and a zero-based gold label")
    return prompt, choices, int(gold)


def score_hellaswag(rows, tokenizer, scorer, context_limit):
    """Zero-shot Acc_norm. Denominator is ending characters, not BPE tokens."""
    correct, total = 0, 0
    for row in rows:
        prompt, choices, gold = hellaswag_fields(row)
        prompt = prompt.rstrip()
        context = tokenizer.encode(prompt, add_special_tokens=False)
        values = []
        for choice in choices:
            joined = tokenizer.encode(prompt + " " + choice, add_special_tokens=False)
            if not context or joined[:len(context)] != context or len(joined) <= len(context):
                raise ValueError("Tokenization crosses the context/ending boundary")
            if len(joined) > context_limit:
                raise ValueError("HellaSwag item exceeds context limit; do not truncate silently")
            loss, guesses = scorer(joined, len(context))
            if not isfinite(loss) or loss < 0 or len(guesses) != len(joined) - len(context):
                raise ValueError("Invalid conditional NLL or token alignment")
            values.append(-loss / len(choice))
        correct += int(max(range(4), key=values.__getitem__) == gold)
        total += 1
    if not total:
        raise ValueError("No labeled HellaSwag items")
    return dict(task_total=total, task_correct=correct, task_accuracy=correct/total)
