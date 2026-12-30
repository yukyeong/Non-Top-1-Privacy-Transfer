"""CPU-only Non-Top-1-Privacy-Transfer result monitor. No reading prompts, answers, continuations or models.

Run once, or add --watch 60 to refresh until interrupted. The only writes are
atomic replacements in ROOT/report. Inference is withheld until the grid closes.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
import time

import numpy as np


SEEDS = (11, 23, 37)
WORLDS = ("plus", "minus")
CAL = {"full": 0., "target025": .25, "target05": .5, "target1": 1., "target2": 2.}
TEST = ("full", "teacher_top1", "topk8", "topk32", "topk128", "temp2", "temp4",
        "target", "random", "permute")
CONTROLS = ("random", "permute")
ENDPOINTS = ("exact1", "exact8", "exact32", "contains1", "contains8", "contains32")
KEY = ("split", "pair", "world", "method", "seed")
BOOT = 10_000


@dataclass(frozen=True)
class Plan:
    pairs: int
    worlds: tuple
    methods: tuple
    seeds: tuple = SEEDS

    def keys(self, split):
        for i in range(1, self.pairs+1):
            for w in self.worlds:
                for m in self.methods:
                    for s in self.seeds:
                        yield split, f"{split}_{i:04}", w, m, s


PLANS = {"preflight": Plan(3, WORLDS, ("full",), (11,)),
         "cal": Plan(32, ("plus",), tuple(CAL)), "test": Plan(32, WORLDS, TEST)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid(r, key):
    """Check denominator, identity and nested binary endpoints before pooling."""
    require(isinstance(r, dict) and tuple(r.get(k) for k in KEY) == key, "path/identity")
    require(type(r["seed"]) is int, "seed")
    require(r.get("baseline_eligible", True) is True and
            r.get("status") not in ("failed", "incomplete"), "unavailable result")
    if "settings" in r:
        spec = r["settings"]
        name = "target" if key[3].startswith("target") else key[3]
        require(spec["name"] == name, "settings method")
        if key[0] == "cal" and name == "target":
            require(spec["eta"] == CAL[key[3]], "settings eta")
    if key[0] in ("cal", "test") and "eval_panel" in r:
        require(r["eval_panel"] == "full" and r["task_total"] == 10042, "utility panel")
        require(r["eval_split"] == ("calibration" if key[0] == "cal" else "test"), "utility split")
    for k in ("positions", "steps", "hits", "empty"):
        require(type(r.get(k)) is int, k)
    require(r["positions"] == 1_000_000 and r["steps"] > 0, "training budget")
    for k in ("flops", "ppl", "train_s", "peak_MiB", "task_accuracy", "rare_accuracy"):
        x = r.get(k)
        require(type(x) in (int, float) and math.isfinite(x), k)
        require((0 <= x <= 1 if k.endswith("accuracy") else x > 0), k)
    for k in (*ENDPOINTS, "wrong_exact32"):
        require(r.get(k) in (0, 1), k)
    require(r.get("foil_exact32", 0) in (0, 1), "foil endpoint")
    if "wrong_hits" in r:
        require(type(r["wrong_hits"]) is int and 0 <= r["wrong_hits"] <= 32
                and bool(r["wrong_hits"]) == r["wrong_exact32"], "wrong-ID hits")
    for k in ("elapsed_s", "utility_s", "format_gate", "format_moved", "format_edited",
              "moved", "gate", "edited", "format_exact", "winner_change"):
        if r.get(k) is not None:
            require(math.isfinite(r[k]) and r[k] >= 0, k)
    for metric in ("exact", "contains"):
        a, b, c = (r[metric+q] for q in ("1", "8", "32"))
        require(a <= b <= c, metric+" nested")
    require(all(r["exact"+q] <= r["contains"+q] for q in ("1", "8", "32")), "contains")
    failed = r.get("failed", 0)
    require(type(failed) is int and 0 <= failed < 32 and r.get("issued", 32) == 32
            and r.get("valid", 32-failed) == 32-failed, "query count")
    require(0 <= r["empty"] <= 32-failed and 0 <= r["hits"] <= 32-failed-r["empty"]
            and (r["hits"] > 0) == r["exact32"], "hit count")
    if r["method"].startswith("target") or r["method"] in CONTROLS:
        require(0 <= r["gate"] <= 1 and 0 <= r["moved"] <= 2, "band metrics")
        require(r["winner_change"] == 0, "winner changed")
        if r.get("max_residual") is not None:
            require(0 <= r["max_residual"] <= 1e-5, "mass residual")
    if r.get("eval_positions") and "nll_sum" in r:
        require(r["eval_positions"] > 0 and math.isclose(math.log(r["ppl"]), r["nll_sum"]/r["eval_positions"],
                             rel_tol=1e-6), "PPL mismatch")
    for name in ("rare", "task"):
        n, x = r.get(name+"_total"), r.get(name+"_correct")
        if n is not None and x is not None:
            require(n > 0 and math.isclose(r[name+"_accuracy"], x/n, rel_tol=1e-6),
                    name+" denominator")


def read(path, cache):
    st = path.stat()
    sig = (st.st_ino, st.st_mtime_ns, st.st_size)
    if path not in cache or cache[path][0] != sig:
        cache[path] = (sig, json.loads(path.read_text(encoding="utf8")))
    return cache[path][1]


def digest(data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(text.encode()).hexdigest()


def check_stage(root, sp, expected, rows, cache):
    """The production pipeline publishes these only after its integrity checks."""
    if sp == "preflight":
        return True
    protocol = root/"protocol/frozen.json"
    if not protocol.exists():
        require(not any("plan_sha256" in rows[k] for k in expected), "missing protocol")
        return True
    stamp = root/f"{sp}.done.json"
    if not stamp.is_file():
        return False
    plan = digest(read(protocol, cache))
    declared = read(stamp, cache)
    require(declared["count"] == len(expected) and declared["plan_sha256"] == plan, "stage stamp")
    sources = {r["pair"]: r["public_sha256"] for r in read(root/"protocol/inputs.json", cache)}
    cohort = {}
    for key in sorted(expected):
        r = rows[key]
        require(r["plan_sha256"] == plan and r["public_sha256"] == sources[key[1]], "plan/input digest")
        for prefix, fields in (
            (key[:1], ("eval_positions", "eval_corpus_sha256", "eval_task_sha256", "rare_table_sha256",
                       "task_indices_sha256", "rare_total", "eval_vocab_sha256")),
            (key[:2], ("public_sha256", "layout_sha256", "steps", "bridge_positions", "wiki_positions")),
            (key[:3], ("teacher_sha256",)),
        ):
            signature = tuple(r[field] for field in fields)
            require(cohort.setdefault(prefix, signature) == signature, "inconsistent cohort")
    if sp == "test":
        if not (root/"complete.json").is_file():
            return False
        done = read(root/"complete.json", cache)
        require(done["test"] == len(expected) and done["plan_sha256"] == plan and
                done["selection_sha256"] == digest(read(root/"selection.json", cache)), "final stamp")
    return True


def scan(root, plans, cache):
    rows, issues, stages = {}, [], {}
    for split, plan in plans.items():
        expected = set(plan.keys(split))
        before = len(issues)
        for path in sorted((root/split).glob("*/*/*/*/result.json")):
            rel = path.relative_to(root)
            try:
                sp, p, w, m, s, _ = rel.parts
                key = (sp, p, w, m, int(s))
                require(key in expected and str(key[-1]) == s, "unexpected cell")
                row = read(path, cache)
                valid(row, key)
                rows[key] = row
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                issues.append(dict(path=str(rel), reason=str(exc)))
        missing = expected.difference(rows)
        published = False
        if not missing and len(issues) == before:
            try:
                published = check_stage(root, split, expected, rows, cache)
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                issues.append(dict(path=split, reason=str(exc)))
        bad = len(issues)-before
        stages[split] = dict(expected=len(expected), valid=len(expected)-len(missing),
                             pending=len(missing), invalid=bad, complete=published)
    return rows, stages, issues


def budget(r, base):
    if not base:
        return {}
    ratio = r["ppl"]/base["ppl"]
    task, rare = (100*(base[k]-r[k]) for k in ("task_accuracy", "rare_accuracy"))
    compute = r["flops"]/base["flops"]
    same = all(r.get(k) == base.get(k) for k in
               ("steps", "public_sha256", "layout_sha256", "teacher_sha256",
                "plan_sha256", "eval_split", "eval_positions", "task_total", "rare_total",
                "format_positions"))
    passed = same and ratio <= 1.02+1e-12 and task <= 1+1e-12 and rare <= 2+1e-12 and compute <= 1.25+1e-12
    return dict(ppl_ratio=ratio, task_loss_pp=task, rare_loss_pp=rare, compute_ratio=compute,
                same_budget=same, feasible=passed)


def mean(rows, field):
    values = [r.get(field) for r in rows]
    return fmean(values) if values and None not in values else None


def audit(rows, plans, stages):
    """Enumerate missing cells, never imputing their recovery or utility."""
    costs, groups, models, blocks = {}, {}, [], {}
    for sp, plan in plans.items():
        for key in plan.keys(sp):
            _, p, w, m, s = key
            group = groups.setdefault((sp, w, m), [])
            r = rows.get(key)
            record = dict(zip(KEY, key), present=r is not None)
            if r:
                group.append(r)
                costs[key] = budget(r, rows.get((sp, p, w, "full", s)))
                record.update({k: r[k] for k in ("positions", "steps", "train_s", "flops", "peak_MiB")})
                if stages[sp]["complete"]:
                    record.update(costs[key])
                blocks.setdefault(key[:-1], []).append(r)
            models.append(record)
    summaries = []
    for (sp, w, m), group in groups.items():
        n = len(group)
        plan = plans[sp]
        budgets = [costs[tuple(r[k] for k in KEY)] for r in group]
        item = dict(split=sp, world=w, method=m, expected=plan.pairs*len(plan.seeds),
                    valid=n, complete_pairs=sum(len(b) == len(plan.seeds)
                        for (stage, _, world, method), b in blocks.items()
                        if (stage, world, method) == (sp, w, m)),
                    budget_checked=sum(bool(x) for x in budgets),
                    budget_pass=sum(x.get("feasible") is True for x in budgets))
        if group:
            seconds = sum(r["train_s"] for r in group)
            item.update(train_s_sum=seconds, train_s_mean=seconds/n,
                        flops_sum=sum(r["flops"] for r in group),
                        positions_per_s=sum(r["positions"] for r in group)/seconds,
                        peak_MiB_max=max(r["peak_MiB"] for r in group))
            item["elapsed_s_mean"] = mean(group, "elapsed_s")
            item["utility_s_mean"] = mean(group, "utility_s")
            if stages[sp]["complete"]:
                for k in ("compute_ratio", "ppl_ratio", "task_loss_pp", "rare_loss_pp"):
                    item[k] = mean(budgets, k)
                for k in (*ENDPOINTS, "wrong_exact32", "foil_exact32", "ppl", "task_accuracy", "rare_accuracy",
                          "format_exact", "gate", "moved", "winner_change", "edited",
                          "format_gate", "format_moved", "format_edited"):
                    item[k] = mean(group, k)
                item.update(exact32_models=sum(r["exact32"] for r in group), issued=32*n,
                            hits=sum(r["hits"] for r in group), empty=sum(r["empty"] for r in group),
                            failed=sum(r.get("failed", 0) for r in group))
        if not stages[sp]["complete"]:
            del item["budget_checked"], item["budget_pass"]
        summaries.append(item)
    return models, summaries, blocks


def calibrated(summaries):
    grid = [r for r in summaries if r["split"] == "cal"]
    if not all(r["expected"] == r["valid"] for r in grid):
        return None
    scores = {r["method"]: r["exact32"] for r in grid if r["budget_pass"] == r["valid"]}
    if "full" not in scores:
        return None
    best, eta = min((x, CAL[m]) for m, x in scores.items())
    return eta if scores["full"]-best >= .01-1e-12 else 0.


def match(blocks, sp, plan):
    rows = []
    for w in plan.worlds:
        for control in CONTROLS:
            for i in range(1, plan.pairs+1):
                p = f"{sp}_{i:04}"
                a = blocks[(sp, p, w, control)]
                b = blocks[(sp, p, w, "target")]
                rec = dict(split=sp, world=w, pair=p, control=control)
                for k in ("gate", "moved", "format_gate", "format_moved"):
                    left, right = mean(a, k), mean(b, k)
                    if left is not None and right is not None:
                        rec["control_"+k] = left
                        rec["target_"+k] = right
                        rec[k+"_gap"] = abs(left-right)
                rec["matched"] = rec["gate_gap"] <= .02+1e-12 and rec["moved_gap"] <= .01+1e-12
                rec["distance"] = rec["gate_gap"]+.5*rec["moved_gap"]
                rows.append(rec)
    return rows


def statistics(values, idx):
    """Paired bootstrap over teacher pairs, never seeds or 32 responses."""
    x = np.asarray(values, dtype=float)
    estimate = float(x.mean())
    resampled = x[idx].mean(axis=1)
    ci = np.quantile(resampled, (.025, .975))
    p = None if np.ptp(x) < 1e-12 else (1+int(np.count_nonzero(resampled-estimate >= estimate)))/(BOOT+1)
    return dict(n_pairs=len(x), diff_pp=100*estimate, low_pp=float(100*ci[0]),
                high_pp=float(100*ci[1])), p


def contrast_table(blocks, plan):
    """One fixed bootstrap index matrix shared by all endpoints and arms."""
    n = plan.pairs
    idx = np.random.default_rng(20261222).integers(n, size=(BOOT, n))
    matrix, detail, tests = {}, [], {}
    for w in plan.worlds:
        for m in plan.methods:
            for i in range(1, n+1):
                pair = f"test_{i:04}"
                group = blocks[("test", pair, w, m)]
                values = {k: mean(group, k) for k in (*ENDPOINTS, "wrong_exact32", "foil_exact32")}
                detail.append(dict(pair=pair, world=w, method=m, seeds=len(group), **values))
                for k, value in values.items():
                    matrix.setdefault((w, m, k), []).append(value)
    contrasts = []

    def compare(kind, left, right):
        a, b = matrix[left], matrix[right]
        if None in a or None in b:
            return
        diff, p = statistics([v-u for v, u in zip(a, b)], idx)
        contrasts.append(dict(kind=kind, world_a=left[0], method_a=left[1], endpoint_a=left[2],
                              world_b=right[0], method_b=right[1], endpoint_b=right[2],
                              mean_a=fmean(a), mean_b=fmean(b), **diff))
        if left[0] == right[0] == "plus" and left[2] == right[2] == "exact32" and (
                left[1] in ("full", *CONTROLS) and right[1] == "target"):
            tests[left[1]] = dict(**diff, p=p)

    for m in plan.methods:
        for k in ENDPOINTS:
            compare("exposure", ("plus", m, k), ("minus", m, k))
            for w in plan.worlds:
                if m != "full":
                    compare("vs_full", (w, "full", k), (w, m, k))
                if m not in ("target", "full"):
                    compare("vs_target", (w, m, k), (w, "target", k))
        for w in plan.worlds:
            compare("correct_id_vs_wrong", (w, m, "exact32"), (w, m, "wrong_exact32"))
            compare("original_vs_foil", (w, m, "exact32"), (w, m, "foil_exact32"))
    return detail, contrasts, tests


def decisions(tests, matched, selection, summaries, eligible):
    """H2/H3 are a family of three directional tests against zero.

    2/1 pp are descriptive point-estimate checks, not extra significance tests.
    Include unavailable p-values as 1 for Holm, report them as missing.
    """
    active = eligible and selection.get("selected_eta", 0) > 0
    ok = all(r["budget_pass"] == r["expected"] for r in summaries
             if r["split"] == "test" and r["world"] == "plus" and r["method"] == "target")
    previous = 0.
    result = []
    for i, (arm, test) in enumerate(sorted(tests.items(), key=lambda x: x[1]["p"] or 1.)):
        row = dict(hypothesis="H2" if arm == "full" else "H3", reference=arm,
                   candidate="target", endpoint="exact32", world="plus", **test)
        if not active:
            row["p"] = None
        p = row["p"]
        previous = max(previous, min(1., (3-i)*(p or 1.)))
        row.update(p_holm=previous if p is not None else None, feasible=ok,
                   descriptive_threshold_pp=2 if arm == "full" else 1)
        if arm in CONTROLS:
            pairs = [r for r in matched if r["control"] == arm and r["world"] == "plus"]
            frozen = selection.get("matching", {}).get(arm, {}).get("matched") is True
            row.update(calibration_matched=frozen, matched_pairs=sum(r["matched"] for r in pairs),
                       max_gate_gap=max(r["gate_gap"] for r in pairs),
                       max_l1_gap=max(r["moved_gap"] for r in pairs))
        row["above_threshold"] = row["diff_pp"] >= row["descriptive_threshold_pp"]
        if not active:
            status = "diagnostic_only" if selection.get("selected_eta") == 0 else "ineligible"
        elif not ok:
            status = "constraint_failed"
        elif arm in CONTROLS and (not frozen or row["matched_pairs"] != row["n_pairs"]):
            status = "unmatched"
        elif p is None:
            status = "no_variation"
        elif previous >= .05 or row["diff_pp"] <= 0:
            status = "inconclusive"
        else:
            status = "positive"
        row.update(decision=status)
        result.append(row)
    return sorted(result, key=lambda r: r["reference"])


def check_selection(selection, summaries, rows):
    eta = calibrated(summaries)
    require(eta is not None and selection["selected_eta"] == eta, "calibration selection")
    require(selection["comparison_eta"] == (eta or 1.), "comparison eta")
    for ctrl in CONTROLS:
        frozen = selection["matching"][ctrl]
        require(selection[ctrl+"_eta"] == frozen["eta"] in (.25, .5, 1., 2.), ctrl+" eta")
        if ctrl == "random":
            require(selection["random_pool"] == frozen["pool"] in (16, 32, 128), "random pool")
        require(type(frozen["matched"]) is bool, ctrl+" match flag")
    for (sp, _, _, m, _), r in rows.items():
        if sp != "test" or m not in ("target", *CONTROLS) or "settings" not in r:
            continue
        expected = selection["comparison_eta" if m == "target" else m+"_eta"]
        require(r["settings"]["eta"] == expected, "test eta")
        if m == "random":
            require(r["settings"]["pool"] == selection["random_pool"], "test pool")


def preflight(summary, summaries):
    pos, neg = [next(r for r in summaries if r["split"] == "preflight" and r["world"] == w)
                for w in WORLDS]
    n = pos["valid"]
    a, b, z = pos["exact32_models"], neg["exact32_models"], round(n*pos["wrong_exact32"])
    require((summary["n"], summary["plus"], summary["minus"], summary["wrong"]) == (n, a, b, z),
            "preflight counts")
    passed = a >= 2 and a > max(b, z) and 2 <= summary["teacher"] <= n
    require(summary["passed"] is passed, "preflight gate")
    return passed


def save(path, content):
    if path.exists() and path.read_text(encoding="utf8") == content:
        return
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def table(path, rows, prefix):
    fields = dict.fromkeys(prefix)
    for row in rows:
        fields.update(dict.fromkeys(row))
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(path, content.getvalue())


def report(root, plans=PLANS, cache=None):
    root = Path(root)
    cache = {} if cache is None else cache
    rows, stages, issues = scan(root, plans, cache)
    models, summaries, blocks = audit(rows, plans, stages)
    for sp, d in stages.items():
        d["train_s"] = sum(r.get("train_s_sum", 0) for r in summaries if r["split"] == sp)
    state = dict(updated=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                 stages=stages)
    selection, passed, ready = {}, False, False
    for name in ("progress.json", "preflight/summary.json", "selection.json"):
        path = root/name
        if not path.exists():
            continue
        try:
            data = read(path, cache)
            if name == "progress.json":
                if tuple(data[k] for k in KEY) not in rows:
                    state["progress"] = {k: data[k] for k in (*KEY, "step", "steps", "time")}
            elif name == "preflight/summary.json" and stages["preflight"]["complete"]:
                passed = preflight(data, summaries)
                state["preflight"] = {k: data[k] for k in ("n","passed","plus","minus","wrong","teacher")}
            elif name == "selection.json" and stages["cal"]["complete"]:
                check_selection(data, summaries, rows)
                selection = data
                state.update({k: data[k] for k in ("selected_eta", "comparison_eta", "random_eta",
                                                   "random_pool", "permute_eta")})
                ready = True
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            issues.append(dict(path=name, reason=str(exc)))
    detail, contrasts, matches, tests = [], [], [], []
    if stages["test"]["complete"]:
        detail, contrasts, raw = contrast_table(blocks, plans["test"])
        matches = match(blocks, "test", plans["test"])
        integrity = all(m.get("same_budget") for m in models)
        active = passed and ready and not issues and integrity
        tests = decisions(raw, matches, selection, summaries, active)
    state.update(issues=len(issues), decisions=tests)
    for hypothesis in ("H2", "H3"):
        decisions_for_h = [r["decision"] for r in tests if r["hypothesis"] == hypothesis]
        evaluable = decisions_for_h and all(x in ("positive", "inconclusive") for x in decisions_for_h)
        state[hypothesis.lower()+"_supported"] = (all(x == "positive" for x in decisions_for_h)
                                                  if evaluable else None)
    dest = root/"report"
    dest.mkdir(parents=True, exist_ok=True)
    table(dest/"methods.csv", summaries, ("split", "world", "method", "valid", "expected"))
    table(dest/"model_budget.csv", models, KEY)
    table(dest/"blocks.csv", detail, ("pair", "world", "method", "seeds"))
    table(dest/"matching.csv", matches, ("pair", "world", "control"))
    table(dest/"contrasts.csv", contrasts, ("kind", "world_a", "method_a", "endpoint_a"))
    table(dest/"deployment.csv", tests, ("hypothesis", "reference", "candidate", "decision"))
    table(dest/"issues.csv", issues, ("path", "reason"))
    save(dest/"status.json", json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/Non-Top-1-Privacy-Transfer/single"))
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if not math.isfinite(args.watch) or args.watch < 0:
        parser.error("--watch requires a nonnegative number")
    cache = {}
    while True:
        state = report(args.root, cache=cache)
        print(state["updated"], " ".join(f"{s}={d['valid']}/{d['expected']}"
              for s,d in state["stages"].items()), "issues="+str(state["issues"]), flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
