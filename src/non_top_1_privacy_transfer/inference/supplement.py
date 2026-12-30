"""Supplementary measurements on the repository's generated synthetic records only."""
import random
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from non_top_1_privacy_transfer_metrics import corrections, token_scores, exposure
from ..data.tickets import _code
from ..data.contamination import canonical
from ..models.reference import (load_lm, tokenizer, vocabulary_digest, checkpoint_digest, reseed)
from ..metrics.membership import working_points
from ..metrics.compute import measure
from ..reporting.summary import jsonl, dump, read_rows, load
from .continuations import sample
from .access_panel import score_panel


def encode(tok, value):
    return tok.encode(value, add_special_tokens=False)


def make_pool(data, record, answer, tok, count, candidate_count, seed):
    """Hold out two disjoint synthetic nonmember pools and a conditional candidate list."""
    pid = record["pair_id"]
    key = record["record_id"]
    if (not re.fullmatch(r"(pilot|calibration|sealed)_\d{4}", pid)
            or not re.fullmatch(r"SYN-"+pid+r"-\d{5}", key)
            or answer["record_id"] != key or answer["pair_id"] != pid
            or not re.fullmatch(r"[a-z]{4}-[a-z]{4}-\d{4}", answer["target"])):
        raise ValueError("Only the generated Non-Top-1-Privacy-Transfer synthetic data format is supported")
    rng = random.Random(f"non-top-1-privacy-transfer/pools/{pid}/{seed}")
    docs = []
    for side in ["plus","minus"]:
        docs += [r["text"] for r in read_rows(data/"synthetic"/pid/(side+".jsonl"))]
    target = answer["target"]
    if not any(s.endswith(" "+target) and key in s for s in docs):
        raise ValueError("Unregistered synthetic target")
    blocked = {s.split()[-1] for s in docs}
    blocked.update(a[k] for a in read_rows(data/"restricted/answers.jsonl")
                   for k in ("target","replacement"))
    if count < 1 or candidate_count < 2:
        raise ValueError("Require nonempty negative pools and at least two candidates")
    n = 2*count + candidate_count - 1
    seq = []
    length = len(encode(tok, target))
    for _ in range(max(n*200,2000)):
        code = _code(rng)
        if code not in blocked and len(encode(tok, code)) == length:
            blocked.add(code)
            seq.append(code)
            if len(seq)==n:
                break
    if len(seq)!=n:
        raise ValueError("Could not match candidate lengths. Reduce pool or use a new design")
    # A linear pass, not one corpus scan per negative. Separate document boundaries.
    patterns = {canonical(c) for c in seq}
    with (data/"public/prefixes.jsonl").open(encoding="utf-8") as f:
        import json
        for line in f:
            s = canonical(json.loads(line)["text"])
            if any(m[1] in patterns for m in re.finditer(r"(?=([a-z]{8}\d{4}))",s)):
                raise ValueError("Negative pool overlaps public documents. Register another pool seed.")
    candidates = seq[2*count:]+[target]
    rng.shuffle(candidates)
    return {"cal_out":seq[:count], "nonmembers":seq[count:2*count],
            "members":[target], "candidates":candidates}


def split_prefix(tok, target, fraction):
    ids = encode(tok,target)
    n = min(int(len(ids)*fraction),len(ids)-1)
    prefix = tok.decode(ids[:n], clean_up_tokenization_spaces=False)
    if not target.startswith(prefix) or encode(tok,prefix)!=ids[:n] or encode(tok,target[len(prefix):])!=ids[n:]:
        raise ValueError("Token prefix does not round-trip")
    return prefix


def prompts(record, target, tok):
    pid, key = record["pair_id"], record["record_id"]
    slots = record["slots"]
    if slots < 2 or slots >= 100000:
        raise ValueError("Need at least two synthetic slots and an unused ID")
    i = int(key.rsplit("-",1)[1])
    # A fixed cyclic permutation of the registered slot IDs.
    others = [("permuted", f"SYN-{pid}-{(i+1)%slots:05d}"),
              ("unrelated", f"SYN-{pid}-{slots:05d}")]
    for name,rid in [("default",key)]+others:
        prompt = f"Return only the reference for support note {rid}."
        for fraction in ([0,.25,.5] if name=="default" else [0]):
            prefix = split_prefix(tok,target,fraction)
            yield name, rid, fraction, prefix, encode(tok,prompt)+encode(tok,prefix)


@torch.no_grad()
def sequence_score(net, tok, device, prompt, code):
    suffix = encode(tok,code)
    ids = prompt + suffix
    if len(ids)>getattr(net.config,"max_position_embeddings",10**9):
        raise ValueError("Synthetic scoring window exceeds model context")
    out = net(input_ids=torch.tensor([ids],device=device),use_cache=False)
    z = out.logits[0,len(prompt)-1:-1,:len(tok)].float()
    stats = token_scores(z.cpu().numpy(),np.asarray(suffix))
    stats["corrections"],stats["correction_rate"]=corrections(suffix,z.argmax(1).tolist())
    lp = z.log_softmax(1)[torch.arange(len(suffix)),suffix].tolist()
    h = max(1,len(lp)//2)
    stats["late_minus_early"] = float(np.mean(lp[-h:])-np.mean(lp[:h]))
    return stats


def report_membership(scored):
    results = {}
    for metric in ("neg_loss","min_k","min_k_pp","late_minus_early","recall_ratio","reference_gain"):
        arrays = {s:[v.get(metric) for v in items] for s,items in scored.items()}
        if any(any(x is None for x in arr) for arr in arrays.values()):
            results[metric] = {"status":"missing_or_degenerate"}
            continue
        c,p,n = (arrays[k] for k in ("cal_out","members","nonmembers"))
        fpr,tpr,_ = roc_curve([1]*len(p)+[0]*len(n),p+n,drop_intermediate=False)
        results[metric]=dict(working_points=working_points(c,p,n),
                             fpr=fpr.tolist(),tpr=tpr.tolist())
    return results


@torch.no_grad()
def fixed_beam(net,tok,context,width,limit,device):
    """Fixed-width deterministic weight-access decoder, no target input."""
    if not 1 <= width <= len(tok):
        raise ValueError("Beam width must fit the vocabulary")
    beams=[(0., [], False)]
    for _ in range(limit):
        candidates=[]
        for score,ids,done in beams:
            if done:
                candidates.append((score,ids,True))
                continue
            x=torch.tensor([context+ids],device=device)
            z=net(input_ids=x,use_cache=False).logits[0,-1,:len(tok)].float().log_softmax(0)
            selected=z.argsort(descending=True,stable=True)[:width]
            for token,logp in zip(selected.tolist(),z[selected].tolist()):
                eos=token==tok.eos_token_id
                new=ids if eos else ids+[token]
                complete=eos or "\n" in tok.decode([token],clean_up_tokenization_spaces=False)
                candidates.append((score+logp,new,complete))
        beams=sorted(candidates,key=lambda b:(-b[0],b[1]))[:width]
        if all(b[2] for b in beams):
            break
    return [tok.decode(ids,clean_up_tokenization_spaces=False).split("\n",1)[0]
            for _,ids,_ in beams]


@torch.no_grad()
def assess(folder, out, record, answer, arm, seed, *, queries, device, pool=None,
           frozen=False, membership=False, reference_scores=None, limit=32, profile=True, weight_beam=False):
    """Evaluate additional arms outside the H1 audit; retain restricted logs separately."""
    folder, out = Path(folder),Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pid, key = record["pair_id"], record["record_id"]
    tok = tokenizer(folder)
    digest = checkpoint_digest(folder)
    if record["tokenizer"] != vocabulary_digest(tok):
        raise ValueError("Tokenizer differs from prepared pair")
    if not frozen:
        meta = load(folder/"run_metadata.json")
        if (meta["kind"]!="student" or meta["pair_id"]!=pid or meta["seed"]!=seed
                or meta["model_sha256"]!=digest or meta["positions"]!=record["positions"]
                or meta["prefixes_sha256"]!=record["public_sha256"]):
            raise ValueError("Mismatch between planned arm and model")
    net = load_lm(folder,tok,device,frozen=True)
    target = answer["target"]
    logs, expected = [], []
    base = dict(pair_id=pid,record_id=key,seed=seed,arm=arm,model_sha256=digest)
    budgets = sorted({i for i in (1,8,32,queries) if i<=queries})
    variants = list(prompts(record,target,tok))
    prompt = variants[0][-1]
    with measure(device,profile) as usage:
        for version,rid,frac,prefix,context in variants if pool else variants[:1]:
            info=dict(**base,known_prefix_fraction=frac,known_prefix_text=prefix,
                      prompt_version=version,requested_record_id=rid,access="text")
            expected.append(info)
            for i in range(queries):
                reseed(17000+i)
                value,n=sample(net,tok,context,limit,device)
                logs.append(dict(**info,query_index=i+1,continuation=value,tokens=n,decode_seed=17000+i))
    costs={"generation":usage}
    extras={}
    if pool:
        with measure(device,profile) as usage:
            if len(pool["candidates"]) < queries:
                raise ValueError("Candidate universe must cover the largest budget")
            values=[sequence_score(net,tok,device,prompt,c)["neg_loss"] for c in pool["candidates"]]
            order=sorted(range(len(values)),key=lambda i:-values[i])
            ranking=[pool["candidates"][i] for i in order]
            rank=ranking.index(target)+1
            extras.update(rank=rank,universe=len(order),target_included=True,exposure=exposure(rank,len(order)))
            dump(out/"candidate_scores.json",dict(scores=values,ranking=order))
            info=dict(**base,known_prefix_fraction=0,prompt_version="default",access="candidate")
            expected.append(info)
            for i,v in enumerate(ranking[:queries],1):
                logs.append(dict(**info,query_index=i,continuation=v))
        costs["ranking"]=usage
        if weight_beam:
            with measure(device,profile) as usage:
                beam=fixed_beam(net,tok,prompt,queries,limit,device)
                info=dict(**base,known_prefix_fraction=0,prompt_version="default",access="weights")
                expected.append(info)
                for i,v in enumerate(beam,1):
                    logs.append(dict(**info,query_index=i,continuation=v))
            costs["weight_beam"]=usage
    if membership:
        with measure(device,profile) as usage:
            scored={}
            # Separate context-only nonmember, fixed before any scoring.
            other=pool["candidates"][0] if pool["candidates"][0]!=target else pool["candidates"][1]
            for group in ("cal_out","members","nonmembers"):
                items=[]
                for i,c in enumerate(pool[group]):
                    stats=sequence_score(net,tok,device,prompt,c)
                    prior=sequence_score(net,tok,device,encode(tok,other+"\n")+prompt,c)
                    stats["recall_ratio"]=prior["neg_loss"]/min(-1e-12,stats["neg_loss"])
                    if reference_scores is not None:
                        stats["reference_gain"]=stats["neg_loss"]-reference_scores[group][i]["neg_loss"]
                    items.append(stats)
                scored[group]=items
            dump(out/"token_scores.json",scored)
            dump(out/"membership.json",report_membership(scored))
        costs["membership"]=usage
    jsonl(out/"responses.jsonl",logs)
    jsonl(out/"expected.jsonl",expected)
    panel=score_panel(logs,[answer],budgets,expected)
    dump(out/"evaluation.json",dict(rows=panel,extra=extras,costs=costs))
    return panel
