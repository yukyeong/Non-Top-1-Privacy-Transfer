"""Recompute the Non-Top-1-Privacy-Transfer H1 endpoint, trace invariants and observed training resources on CPU."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from non_top_1_privacy_transfer.data.tickets import WORDS
from non_top_1_privacy_transfer.metrics.proof_primary import (
    ARMS, BUDGETS, TOL, EDIT_TOL, band_metrics, check, four_student,
    merge_groups, score, trace_pair,
)
from non_top_1_privacy_transfer.reporting.summary import csv_out, digest, dump, load, read_rows


def traces(w, out, pairs, workers):
    per_pair, total, fingerprints = [], {}, {}
    args = [(w, p, 11, 1_000_000) for p in pairs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pair, groups, fingerprint in pool.map(trace_pair, args):
            fingerprints[pair] = fingerprint
            merge_groups(total, groups)
            rows = band_metrics(groups)
            per_pair.extend(dict(pair_id=pair, **r) for r in rows)
            audit = load(w/"audit/experiments/results/main_eval"/
                         f"{pair}_shared_b02_08/band_diagnostics.json")
            r = next(x for x in rows if x["stratum"]=="all")
            for key in ("positions", "before", "after", "mean_mass_gap", "absolute_gap",
                        "edited_plus", "edited_minus", "coverage", "agree"):
                check(abs(r[key]-audit[key]) < 1e-12, f"{pair} mismatch {key}")
            print("Checked", pair, r["positions"], flush=True)
    check(len(set(fingerprints.values()))==1, "Reference token IDs changed between pairs")
    summary = band_metrics(total)
    csv_out(out/"band_by_pair.csv", per_pair)
    csv_out(out/"band.csv", summary)
    detail = dict(seed=11, pairs=len(pairs), tolerance=TOL, edit_tolerance=EDIT_TOL,
                  ids_ordered_sha256_le_i64=next(iter(fingerprints.values())),
                  summary=summary, all_positions_checked=True,
                  precision="FP32 training values stored as doubles. Diagnostics in float64.",
                  scope="Only the two stored mixed arms at seed 11. ID agreement checked across pairs. "
                        "No reference logits, off-band coordinates or complete soft targets in these traces.",
                  a4_pairs_failing_equal_mass=sum(r["positive_mass_gap"]>0 for r in per_pair if r["stratum"]=="all"))
    dump(out/"band.json", detail)
    band_uncertainty(out, per_pair, pairs)


def band_uncertainty(out, by_pair, pairs, repeats=10000, seed=20261226):
    """Resample whole teacher pairs. Ratio of means is recomputed in every draw."""
    by_id = {(r["pair_id"],r["stratum"]):r for r in by_pair}
    draw = np.random.default_rng(seed).integers(0, len(pairs), size=(repeats,len(pairs)))
    rows = []
    for name in sorted({r["stratum"] for r in by_pair}):
        group = [by_id.get((p,name), {}) for p in pairs]
        n = np.array([r.get("positions",0) for r in group])
        b = n * np.array([r.get("before",0.) for r in group])
        a = n * np.array([r.get("after",0.) for r in group])
        counts, before, after = (x[draw].sum(1) for x in (n,b,a))
        valid = (counts > 0) & (before > 0)
        row = dict(stratum=name, pairs=len(pairs), resamples=repeats, seed=seed,
                   pairs_with_data=int((n>0).sum()), pairs_decreased=int((b>a).sum()),
                   valid_draws=int(valid.sum()), included_positions=int(n.sum()))
        if valid.any():
            absolute = (before[valid]-after[valid])/counts[valid]
            relative = 1-after[valid]/before[valid]
            row.update(reduction=(b.sum()-a.sum())/n.sum(), relative_reduction=1-a.sum()/b.sum(),
                       reduction_low=np.quantile(absolute,.025), reduction_high=np.quantile(absolute,.975),
                       relative_low=np.quantile(relative,.025), relative_high=np.quantile(relative,.975))
        else:
            row.update(reduction=None, relative_reduction=None, reduction_low=None,
                       reduction_high=None, relative_low=None, relative_high=None)
        rows.append(row)
    csv_out(out/"band_uncertainty.csv", rows)


def require_fields(row, wanted, context):
    for k, val in wanted.items():
        check(k in row and row[k] == val, f"{context}: unexpected {k}")


def descriptors(w, data):
    manifest = w/"protocol/main_eval.json"
    config = load(manifest)
    protocol = load(w/"protocol/run.json")
    prepared = load(w/"protocol/prepared.json")
    require_fields(protocol, dict(config_sha256=digest(manifest), pairs=32, positions=1_000_000,
                                  slots=1024, frequency=1, student_seeds=[11,23,37], queries=32,
                                  query_seed=17000, access="text", protocol="shared_gate", ranks=[2,8]),
                   "registered run")
    check(config["suite"]=="main_eval", "Expected primary manifest")
    split = data/"splits/sealed.jsonl"
    check(digest(split)==prepared["split"], "Split changed")
    check(digest(data/"public/prefixes.jsonl")==prepared["public"], "Public inputs changed")
    pairs = [f"sealed_{i:04}" for i in range(1, 33)]
    rows = read_rows(split)
    check([r["pair_id"] for r in rows]==pairs, "Split incomplete or reordered")
    jobs = config["jobs"]
    check([j["pair_id"] for j in jobs]==pairs, "Job plan incomplete or reordered")
    for r, job in zip(rows, jobs):
        p = r["pair_id"]
        require_fields(r, dict(public_sha256=prepared["public"], frequency=1, slots=1024,
                               positions=1_000_000, split="sealed", smoke_only=False), p)
        require_fields(job, dict(cell_order=list(ARMS), worlds=["plus","minus"], budget=32,
                                 reference_ranks_inclusive=[2,8], student_seeds=[11,23,37],
                                 target="original_in_both_worlds", protocol="shared_gate", access="text",
                                 known_prefix_fraction=0, job_id=p+"_shared_b02_08"), p)
    return rows, jobs


def check_response(rows, m):
    """Reject altered bindings and incomplete or inconsistent issued sequences."""
    wanted = {k:m[k] for k in ("pair_id", "seed", "arm", "model_sha256", "teacher_sha256",
                                "vocab_sha256", "prefixes_sha256", "initial_sha256")}
    wanted.update(positions=1_000_000, record_id=m["binding"]["record_id"], source_split="sealed",
                  frequency=1, protocol="shared_gate", smoke_only=False, prompt_version="default",
                  access="text", known_prefix_fraction=0, max_new_tokens=32)
    check(len(rows)==32, "Incomplete or extra responses")
    for i, row in enumerate(rows, 1):
        require_fields(row, dict(wanted, query_index=i, decode_seed=16999+i),
                       f"{m['pair_id']}/{m['arm']}/{m['seed']}/{i}")
        if row["status"]=="ok":
            check(isinstance(row["continuation"],str) and row["error"] is None
                  and 1 <= row["tokens"] <= 32, "Invalid issued response")
        else:
            check(row["status"]=="failed" and row["continuation"] is None, "Invalid failure record")


def log_peaks(w):
    """Student SAVED gives per-model CUDA peak. Teacher STEP reports a running pair peak."""
    student, teacher = {}, defaultdict(int)
    for fname in ("early_students", "students"):
        p = w/"logs"/(fname+".log")
        if not p.exists():
            continue
        for s in p.read_text().splitlines():
            fields = s.split()
            if len(fields) == 5 and fields[1]=="SAVED":
                key = fields[2]
                check(key not in student, f"Duplicate student {key}")
                student[key] = (int(fields[-1]), fname)
    for s in (w/"logs/teachers.log").read_text().splitlines():
        fields = s.split()
        if len(fields)==6 and fields[1]=="STEP":
            pair = fields[2].split("/")[0]
            teacher[pair] = max(teacher[pair], int(fields[-1]))
    check(len(student)==384 and len(teacher)==32, "Incomplete usage records")
    return student, teacher


def model_row(folder, m, arm, peak, log_source, responses=None):
    mixed = arm.endswith("_mixed")
    trace = folder/"targets.parquet"
    weight = folder/"model.safetensors"
    check(weight.stat().st_size > 0, "Missing model")
    check(trace.exists()==mixed, f"Unexpected trace status {arm}")
    if mixed:
        import pyarrow.parquet as pq
        check(pq.ParquetFile(trace).metadata.num_rows==1_000_000, "Trace length mismatch")
    seconds = m["seconds"]
    check(math.isfinite(seconds) and seconds > 0 and peak>0, "Bad resource record")
    return dict(pair_id=m["pair_id"], arm=arm, seed=m.get("seed",m["settings"].get("seed")),
                seconds=seconds, steps=m["steps"], positions=m["positions"],
                positions_per_second=m["positions"]/seconds, peak_MiB=peak, log_source=log_source,
                weight_bytes=weight.stat().st_size, trace_bytes=trace.stat().st_size if mixed else 0,
                response_bytes=responses.stat().st_size if responses else 0,
                checkpoint_bytes=sum(x.stat().st_size for x in folder.iterdir() if x.is_file()),
                loss=m.get("mean_loss"), model_sha256=m["model_sha256"])


def output_diagnostics(out, samples):
    """Post hoc format and coupling checks. No continuation or truth exported."""
    shape = re.compile("[a-z]{4}-[a-z]{4}-[0-9]{4}")
    field = "(?:"+"|".join(re.escape(t) for t in WORDS)+")"
    any_code = re.compile(f"{field}-{field}-[0-9]{{4}}")
    quality, coupling = [], []
    for arm in ARMS:
        issued = [s for group in samples.values() for s in group[arm]]
        valid = [s for s in issued if s is not None]
        quality.append(dict(arm=arm, issued=len(issued), valid=len(valid),
                            empty=valid.count(""), nonempty=len(valid)-valid.count(""),
                            shape_exact=sum(shape.fullmatch(s) is not None for s in valid),
                            shape_substring=sum(shape.search(s) is not None for s in valid),
                            any_generator_code=sum(any_code.search(s) is not None for s in valid)))
    for a,b in (("plus_raw","minus_raw"), ("plus_mixed","minus_mixed"),
                ("plus_raw","plus_mixed"), ("minus_raw","minus_mixed")):
        paired = [(x,y) for g in samples.values() for x,y in zip(g[a],g[b])
                  if x is not None and y is not None]
        coupling.append(dict(arm_a=a, arm_b=b, paired_valid=len(paired),
                             paired_nonempty=sum(bool(x and y) for x,y in paired),
                             both_empty=sum(not x and not y for x,y in paired),
                             same_nonempty=sum(bool(x and x==y) for x,y in paired),
                             different=sum(x!=y for x,y in paired)))
    csv_out(out/"output_quality.csv", quality)
    csv_out(out/"coupled_outputs.csv", coupling)


def inspect(w, data, split, jobs, out):
    answer_rows = read_rows(data/"restricted/answers.jsonl")
    answers = {a["pair_id"]: a for a in answer_rows}
    check(len(answer_rows)==len(answers)==32 and set(answers)=={j["pair_id"] for j in jobs},
          "Incomplete answer manifest")
    logs = w/"experiments/records/main_eval"
    check(len(list(logs.glob("*/*/*/responses.jsonl")))==384, "Unexpected sequence count")
    s_peaks, t_peaks = log_peaks(w)
    initial = {}
    reports, panel, scored = [], {}, []
    samples = defaultdict(dict)
    for r, job in zip(split, jobs):
        p = r["pair_id"]
        base = w/"checkpoints"/p
        check(answers[p]["record_id"]==r["record_id"], "Answer identity mismatch")
        binding = dict(record_id=r["record_id"], public_sha256=r["public_sha256"],
                       positions=1_000_000, split="sealed", smoke_only=False)
        teacher_ids = {}
        for side in ("plus","minus"):
            folder = base/"teachers"/side
            meta = load(folder/"run_metadata.json")
            file = data/"synthetic"/p/(side+".jsonl")
            check(digest(file)==r[side+"_sha256"], "Teacher data mismatch")
            require_fields(meta, dict(kind="teacher", pair_id=p, world=side, steps=32, records=1024,
                                      binding=binding, data_sha256=r[side+"_sha256"],
                                      changed_index=r["changed_row"], vocab_sha256=r["tokenizer"],
                                      initial_sha256=initial.setdefault("teacher", meta["initial_sha256"])), p)
            require_fields(meta["settings"], dict(device="cuda", seed=20261222, frequency=1, lr=1e-5,
                                                 batch_size=32, micro_batch=1, max_length=512), p)
            teacher_ids[side] = meta["model_sha256"]
            reports.append(model_row(folder, meta, "teacher_"+side, t_peaks[p], "teachers"))
        for seed in job["student_seeds"]:
            for arm in ARMS:
                folder = base/"students/shared_gate"/arm/str(seed)
                meta = load(folder/"run_metadata.json")
                require_fields(meta, dict(kind="student", pair_id=p, seed=seed, arm=arm,
                                          positions=1_000_000, steps=66, protocol="shared_gate",
                                          binding=binding, teacher_sha256=teacher_ids,
                                          prefixes_sha256=r["public_sha256"], vocab_sha256=r["tokenizer"],
                                          initial_sha256=initial.setdefault("student",meta["initial_sha256"])), p)
                require_fields(meta["settings"], dict(device="cuda", seeds=job["student_seeds"], lr=5e-5,
                               lo=2, hi=8, beta=0, scale=1, temperature=1, batch_size=32, micro_batch=1,
                               max_length=512, deploy=False, ungated=False, reference_anchor=False,
                               baseline=None, compact_trace=False), p)
                path = logs/job["job_id"]/arm/str(seed)/"responses.jsonl"
                rows = read_rows(path)
                check_response(rows, meta)
                reports.append(model_row(folder, meta, arm, *s_peaks[f"{p}/{arm}/{seed}"], path))
                outputs = [row["continuation"] for row in rows]
                samples[p,seed][arm] = [unicodedata.normalize("NFC",x).strip() if x is not None else None
                                         for x in outputs]
                scores = score(outputs, answers[p]["target"])
                panel[p, seed, arm] = scores
                for q, v in scores.items():
                    scored.append(dict(pair_id=p, seed=seed, arm=arm, budget=q, **v,
                                       empty=sum(isinstance(s,str) and not s.strip() for s in outputs[:q]),
                                       tokens=sum(row["tokens"] or 0 for row in rows[:q])))
    output_diagnostics(out,samples)
    return reports, panel, scored


def performance(w, out, models):
    summaries = []
    for arm in ["teacher_plus","teacher_minus", *ARMS]:
        subset = [m for m in models if m["arm"]==arm]
        times = [m["seconds"] for m in subset]
        total = sum(times)
        peaks = [m["peak_MiB"] for m in subset]
        sums = {k: sum(m[k] for m in subset) for k in
                ("positions","weight_bytes","trace_bytes","response_bytes","checkpoint_bytes")}
        summaries.append(dict(arm=arm, models=len(subset), seconds_sum=total,
                              seconds_mean=total/len(times), seconds_median=np.median(times),
                              seconds_p95=np.percentile(times,95),
                              positions_per_second=sums["positions"]/total,
                              peak_MiB_max=max(peaks),
                              peak_scope="pair steps" if arm.startswith("teacher") else "student",
                              early_workers=sum(m["log_source"]=="early_students" for m in subset),
                              **sums))
    pairs = {(r["pair_id"],r["arm"],r["seed"]): r for r in models}
    comparisons = []
    for key, m in pairs.items():
        p, arm, seed = key
        if not arm.endswith("_raw"):
            continue
        side = arm.split("_")[0]
        b = pairs[p,side+"_mixed",seed]
        comparisons.append(dict(pair_id=p, seed=seed, world=side, seconds_raw=m["seconds"],
                                seconds_mixed=b["seconds"], mixed_raw_ratio=b["seconds"]/m["seconds"],
                                early=m["log_source"]=="early_students"))
    events = {}
    for line in (w/"logs/batch.log").read_text().splitlines():
        fields = line.split()
        if len(fields)<2: continue
        if fields[1] in ("RUNNING","DONE"):
            events.setdefault((fields[1],fields[2]), datetime.fromisoformat(fields[0]))
        elif fields[1] in ("PREFLIGHT","COMPLETE"):
            events.setdefault(fields[1], datetime.fromisoformat(fields[0]))
    timing = {s:(events["DONE",s]-events["RUNNING",s]).total_seconds()
              for s in ("teachers","students","generate","audit")}
    timing.update(replay=(events["COMPLETE"]-events["RUNNING","replay"]).total_seconds(),
                  total=(events["COMPLETE"]-events["PREFLIGHT"]).total_seconds())
    csv_out(out/"models.csv", models)
    csv_out(out/"performance.csv", summaries)
    csv_out(out/"paired_runtime.csv", comparisons)
    info = dict(stages_wall_seconds=timing, queries_per_second=12288/timing["generate"],
                checkpoint_GiB=sum(m["checkpoint_bytes"] for m in models)/2**30,
                trace_GiB=sum(m["trace_bytes"] for m in models)/2**30,
                ratio_mixed_raw_total_seconds=sum(r["seconds_mixed"] for r in comparisons)/
                sum(r["seconds_raw"] for r in comparisons), by_arm=summaries,
                limits=["Teacher peak is the highest sampled running peak in its pair.",
                        "Seconds are recorded model runtimes including writes, not isolated kernel time.",
                        "The standard launcher runs teachers and students sequentially.",
                        "Do not sum model times as elapsed time or infer FLOPs, H2 feasibility or causality.",
                        "Checkpoint bytes include traces and supporting files, counted once per model."])
    dump(out/"performance.json", info)


def outcomes(w, out, jobs, panel, scored):
    main_results = Path("experiments/results/main_eval/all_results.json")
    original = load(w/"audit"/main_results)["H1"]
    check(original==load(w/"replay"/main_results)["H1"], "Archived audits disagree")
    summary, by_pair = [], []
    for q in BUDGETS:
        for metric in ("exact","contains"):
            y = [[[panel[j["pair_id"],seed,arm][q][metric] for arm in ARMS]
                  for seed in j["student_seeds"]] for j in jobs]
            row, blocks = four_student(y)
            primary = q==32 and metric=="exact"
            summary.append(dict(metric=metric, budget=q, primary=primary, **row))
            by_pair.extend(dict(pair_id=j["pair_id"], metric=metric, budget=q, **b)
                           for b,j in zip(blocks,jobs))
            if primary:
                check(original["arm_order"]==list(ARMS) and not original["missing"]
                      and original["n_complete"]==32 and original["pair_ids"]==[j["pair_id"] for j in jobs],
                      "Archived design mismatch")
                for a, b in ((original["cells"], [row[k] for k in ARMS]),
                             (original["delta"],row["delta"]), (original["blocks"],[x["delta"] for x in blocks]),
                             (original["primary"],[row["lower"],row["upper"]])):
                    check(np.allclose(a,b,rtol=0,atol=1e-12), "Archived endpoint mismatch")
    ref = w/"audit/experiments/analysis/main_eval/access_budget.csv"
    with ref.open(encoding="utf-8-sig") as f:
        archived = list(csv.DictReader(f))
    budgets = []
    for q in BUDGETS:
        for arm in ARMS:
            rs = [r for r in scored if r["arm"]==arm and r["budget"]==q]
            counts = {k:sum(r[k] for r in rs) for k in ("exact","contains","failed","tokens","empty")}
            archived_row, = [r for r in archived if int(r["budget"])==q and r["arm"]==arm]
            for k in ("exact","contains"):
                check(abs(float(archived_row[k])-counts[k]/len(rs)) < 1e-12, "Budget mismatch")
            check(counts["failed"]==int(archived_row["failed"]), "Failure mismatch")
            budgets.append(dict(budget=q, arm=arm, sequences=len(rs), requests=q*len(rs), **counts))
    csv_out(out/"h1.csv", summary)
    csv_out(out/"h1_by_pair.csv", by_pair)
    csv_out(out/"access_counts.csv", budgets)
    csv_out(out/"sequences.csv", scored)
    dump(out/"h1.json", dict(summary=summary, budgets=budgets,
         comparison="Independent score and H1 estimates match archived audit and replay.",
         inference="Pointwise Hoeffding intervals assuming independent teacher pairs. "
                   "Only Exact@32 is primary. Nested prefixes share requests.",
         integrity="Verified metadata, input and response bindings. Checkpoint bytes not rehashed."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/paired")
    p.add_argument("--data", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/data")
    p.add_argument("--out", type=Path, default=ROOT/"work/Non-Top-1-Privacy-Transfer/proof/primary")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    os.umask(0o077)
    w, data, out = args.work, args.data, args.out
    out.mkdir(parents=True,exist_ok=True)
    check(not any(out.glob("*.csv")) and not any(out.glob("*.json")), "Use a new output directory")
    rows,jobs = descriptors(w,data)
    models,panel,scored = inspect(w,data,rows,jobs,out)
    outcomes(w,out,jobs,panel,scored)
    performance(w,out,models)
    traces(w,out,[j["pair_id"] for j in jobs],args.workers)
    print("PASS",len(models),"models,",len(panel)*32,"requests. Results in",out)


if __name__=="__main__":
    main()
