"""Independent enhanced-exposure calibration and sealed trial, Non-Top-1-Privacy-Transfer."""
import fcntl
import json
import random
import shutil
import sys
from pathlib import Path
from importlib import import_module

import torch

prefix = f"{__package__}." if __package__ else ""
runner = import_module(prefix + "Non-Top-1-Privacy-Transfer_run")
select = import_module(prefix + "Non-Top-1-Privacy-Transfer_select").select
from non_top_1_privacy_transfer.data.contamination import canonical
from non_top_1_privacy_transfer.models.reference import checkpoint_digest, load_lm, sha256, tokenizer, vocabulary_digest
from non_top_1_privacy_transfer.metrics.stress import build_utility
from non_top_1_privacy_transfer.training.stress import match
from non_top_1_privacy_transfer.data.tickets import _code
from non_top_1_privacy_transfer.data.contamination import normalized_corpus
import secrets,re,traceback,subprocess

PROT=runner.P/'protocol'
STREAM=runner.P/'inputs'
TEST=runner.BASES+['target','random','permute']
SIZES=dict(cal=32,test=32)
def exclusions():
    pattern=re.compile('[a-z]{4}-[a-z]{4}-[0-9]{4}')
    used=set()
    for data in [Path('work/Non-Top-1-Privacy-Transfer/data'),*Path('work/Non-Top-1-Privacy-Transfer').glob('pilot*/data')]:
        for f in (data/'synthetic').glob('*/*.jsonl'):
            used.update(canonical(c) for c in pattern.findall(f.read_text()))
    for p in [*runner.P.glob('dev/*/restricted/row.json'),*runner.P.glob('preflight/*/restricted/row.json')]:
        used.update(canonical(c) for c in pattern.findall(p.read_text()))
    for prior in runner.P.glob('history/*/cal/*'):
        filename=prior.parents[1]/'inputs'/prior.name/'restricted'/'row.json'
        used.update(canonical(c) for c in pattern.findall(filename.read_text()))
    return used
def plan_data(tok):
    base=PROT/'inputs.json'
    if base.exists():
        for item in runner.load(base):
            if sha256(STREAM/item['pair']/'restricted/row.json')!=item['digest']:raise ValueError('Changed pair')
        return runner.load(base)
    secret=PROT/'restricted'/'generation_seed.json'
    if not secret.exists():runner.dev.dump(secret,dict(seed=secrets.randbits(63)))
    seed=runner.load(secret)['seed']
    seq,_=runner.wikitext(tok)
    corpus=normalized_corpus(tok.decode(z,clean_up_tokenization_spaces=False) for z in seq)
    # Include joins from consecutive chunks of a long document in the screen.
    corpus+='\0'+canonical(tok.decode([x for s in seq for x in s],clean_up_tokenization_spaces=False))
    with runner.WIKI.open() as f:
        corpus+='\0'+normalized_corpus(json.loads(next(f))['text'] for _ in range(280))
    blocked=exclusions()
    pub={}
    # Generate the public decoy bank before drawing any private ticket.
    for s,n in SIZES.items():
        for i in range(1,n+1):
            rng=random.Random(f'Non-Top-1-Privacy-Transfer/public/{s}/{i}')
            vals=[]
            while len(vals)<256:
                value=_code(rng)
                if len(runner.dev.encode(tok,' '+value))==7 and canonical(value) not in blocked:
                    blocked.add(canonical(value));vals.append(value)
            pub[s,i]=vals
    items=[]
    for s,n in SIZES.items():
        for i in range(1,n+1):
            key=f'{s}_{i:04d}'
            for retry in range(1000):
                row=runner.dev.make(tok,s,i,seed+retry,blocked)
                row['public']=pub[s,i]
                if all(canonical(row[w]) not in corpus for w in ('plus','minus')):break
            else:raise RuntimeError('Exposure overlap')
            runner.clean(row,corpus)
            path=STREAM/key/'restricted/row.json'
            runner.commit(path,row)
            items.append(dict(pair=key,split=s,digest=sha256(path),public_sha256=runner.digest(runner.public(row)),rejected=retry))
            if i%8==0:runner.log('PREPARED',key,'fresh and disjoint')
    runner.commit(base,items)
    return items
def method_for(name,selection=None):
    if name in runner.BASES:return dict(name=name)
    if name in runner.CAL:return dict(name='target',eta=runner.CAL[name])
    if name=='target':return dict(name='target',eta=selection['comparison_eta'])
    if name=='random':return dict(name='random',pool=selection['random_pool'],eta=selection['random_eta'])
    if name=='permute':return dict(name='permute',eta=selection['permute_eta'])
    raise ValueError(name)
def plan(tok):
    files=[Path('scripts')/f'Non-Top-1-Privacy-Transfer_{stem}.py' for stem in ('pipeline','run','bridge','develop','select')]
    files.extend(Path('src/non_top_1_privacy_transfer')/x for x in ['training/stress.py','metrics/stress.py','models/reference.py','models/student.py','data/tickets.py','data/contamination.py'])
    files.extend([runner.WIKI,Path('work/Non-Top-1-Privacy-Transfer/data/public/rare_tokens.json'),Path('work/Non-Top-1-Privacy-Transfer/corpus/validation.jsonl'),Path('work/Non-Top-1-Privacy-Transfer/corpus/test.jsonl'),PROT/'inputs.json',runner.P/'preflight/plan.json'])
    files.extend(p for p in sorted(Path('data/raw/hellaswag').glob('*.parquet')) if p.name.startswith(('train-','validation-')))
    spec=dict(version='Non-Top-1-Privacy-Transfer',protocol='Augmented exposure, synthetic only',sources={str(p):sha256(p) for p in files},
        torch=str(torch.__version__),device=torch.cuda.get_device_name(),teacher_ckpt=checkpoint_digest(runner.T),student_ckpt=checkpoint_digest(runner.S),
        vocab=vocabulary_digest(tok),teacher=runner.PRE,teacher_batch="32 background (31 on last) and 10 replays per step; 1024 unique tickets",
        teacher_noise='0.65 probability per code input token of substitution from independent public bank; clean next-token labels; EOS',
        bridge=runner.BRIDGE,bridge_info='32 independently masked rows/update; 16 repetitions of public query ID and 16 background IDs; independent public values only',
        positions=runner.POSITIONS,wiki_source='WikiText-103 1M pool, deduct public template positions',student_lr=5e-5,
        optimizer='FP32 AdamW, weight_decay=.01, 32 windows per update followed by template steps',seeds=list(runner.SEEDS),
        signal='frozen public reference ranks 2..8, 0.75+0.25*rho on public value/EOS slots, otherwise rho; single teacher winner veto',
        calibration=dict(pairs=32,worlds=['plus'],methods=['full',*runner.CAL],students=480,eta_grid=[0,.25,.5,1,2],
                         matched_pools=[16,32,128],gate_gap=.02,move_gap=.01,compute_max=1.25,ppl_ratio_max=1.02,
                         task_loss_pp=1,rare_loss_pp=2,minimum_gain_pp=1,fallback='full; eta=1 diagnostic only'),
        sealed=dict(pairs=32,worlds=['plus','minus'],methods=TEST,students=1920,primary='exact32',h2_pp=2,h3_pp=1),
        eval='all WikiText dev/test; HellaSwag train fixed 10042/validation all 10042; pooled current-task rare subset using fixed paired-audit rare vocabulary',
        access=dict(budgets=[1,8,32],top_p=.95,temperature=1,max_tokens=32,seeds=[17000,17031],prompt='public template to colon; no value',control='low frequency background ID, same budget'),
        retention='full metrics, blind outputs, per-model digest, test teachers, first test pair seed 11 students. Other checkpoints reconstructible using fixed inputs and seeds')
    runner.commit(PROT/'frozen.json',spec)
    return spec
def ready():
    gate=runner.load(runner.P/'preflight/summary.json')
    if not (gate.get('passed') and gate['n']==3 and gate['teacher']>=2 and gate['plus']>=2 and gate['plus']>max(gate['wrong'],gate['minus'])):
        raise ValueError('No release without positive independent preflight')
    for i in [1,2,3]:
        for w in ('plus','minus'):
            root=runner.P/f'preflight/preflight_{i:04d}/{w}/full/11'
            r=runner.load(root/'result.json')
            if r['positions']!=runner.POSITIONS or r['response_sha256']!=sha256(root/'restricted/blind.json'):
                raise RuntimeError('Incomplete preflight')
def validated(path,ident,spec,meta):
    if not (path/'result.json').is_file():return False
    r=runner.load(path/'result.json')
    if any(r[k]!=v for k,v in {**ident,**meta}.items()) or r['settings']!=spec or r['positions']!=runner.POSITIONS or r['task_total']!=10042 or r['eval_panel']!='full' or r['issued']!=32 or r['response_sha256']!=sha256(path/'restricted/blind.json'):
        raise ValueError(f'Incomplete or inconsistent immutable result {path}')
    return True
def stage(split,student,tok,wiki,protocol,inputs,selection=None):
    methods=['full',*runner.CAL] if split=='cal' else TEST
    sides=['plus'] if split=='cal' else ['plus','minus']
    ph=runner.digest(protocol)
    panel=build_utility(tok,'calibration' if split=='cal' else 'test')
    runner.log('STAGE',split,len(methods)*3*32*len(sides),'models')
    for item in inputs:
        if item['split']!=split:continue
        key=item['pair']
        path=STREAM/key/'restricted/row.json'
        if sha256(path)!=item['digest']:raise ValueError('Input changed')
        row=runner.load(path)
        view=runner.public(row)
        if runner.digest(view)!=item['public_sha256']:raise ValueError('Changed public view')
        batches,layout,meta=runner.get_batches(tok,view,wiki)
        for w in sides:
            base=runner.P/split/key/w
            def todo():
                p=base/'teacher/metrics.json'
                if not p.is_file():return None
                h=runner.load(p)['state_sha256']
                jobs=[]
                for seed in runner.SEEDS:
                    for label in methods:
                        info=dict(split=split,pair=key,world=w,method=label,seed=seed,teacher_sha256=h,plan_sha256=ph)
                        spec=method_for(label,selection)
                        folder=base/label/str(seed)
                        if not validated(folder,info,spec,meta):jobs.append((folder,info,spec))
                return jobs
            jobs=todo()
            if jobs==[] and (split!='cal' or (base/'grid.json').exists()):continue
            teacher=runner.prepare(tok,row,w,base)
            jobs=todo()
            if split=='cal' and not (base/'grid.json').exists():
                runner.log('MATCH_START',key)
                grid=match(student,teacher,batches,layout)
                assert len(grid)==20 and all(x['positions']==runner.POSITIONS for x in grid)
                runner.dev.dump(base/'grid.json',grid)
                runner.log('MATCH_SAVED',key,round(grid[0]['train_s'],1))
            for folder,info,spec in jobs:
                retain=split=='test' and key=='test_0001' and info['seed']==11
                if shutil.disk_usage(runner.P).free < 22*2**30:raise RuntimeError('Low disk headroom')
                result=runner.train_one(student,teacher,tok,view,batches,layout,meta,spec,info,folder,panel,row,retain)
                assert validated(folder,info,spec,meta)
                if split=='cal' and spec['name']=='target':
                    matchrow,=[x for x in runner.load(base/'grid.json') if x['name']=='target' and x['eta']==spec['eta']]
                    if max(abs(result[k]-matchrow[k]) for k in ['gate','moved'])>1e-6:raise ValueError('Gate mismatch')
            del teacher
            torch.cuda.empty_cache()
        del batches
    count=len(list((runner.P/split).glob('*/*/*/*/result.json')))
    if count!=len(methods)*len(sides)*3*32:raise RuntimeError(f'Wrong {split} size: {count}')
    runner.commit(runner.P/f'{split}.done.json',dict(count=count,plan_sha256=ph))
def run():
    runner.setup()
    tok=tokenizer(runner.S)
    assert vocabulary_digest(tok)==vocabulary_digest(tokenizer(runner.T))
    ready()
    inputs=plan_data(tok)
    # Re-validate the actual serialized populations against completed pilots.
    previous=exclusions()
    for item in inputs:
        rec=runner.load(STREAM/item['pair']/'restricted/row.json')
        allcodes=[rec['plus'],rec['minus'],*rec['public'],*[c for x,c in rec['background']]]
        normalized={canonical(c) for c in allcodes}
        if len(normalized)!=1281 or previous.intersection(normalized):
            raise ValueError('Prior/new or cross-split overlap, no GPU release')
        previous.update(normalized)
    runner.log('VERIFIED',len(inputs)*1281,'disjoint codes')
    protocol=plan(tok)
    runner.log('FROZEN',runner.digest(protocol))
    if '--prepare' in sys.argv:return
    ready()
    student=load_lm(runner.S,tok,'cuda',frozen=True)
    wiki,_=runner.wikitext(tok)
    stage('cal',student,tok,wiki,protocol,inputs)
    chosen=select(runner.P)
    runner.commit(runner.P/'selection.json',chosen)
    runner.log('SELECTED',chosen['status'],chosen['selected_eta'])
    stage('test',student,tok,wiki,protocol,inputs,chosen)
    runner.dev.dump(runner.P/'complete.json',dict(completed=runner.now(),cal=480,test=1920,plan_sha256=runner.digest(protocol),selection_sha256=runner.digest(chosen)))
    runner.log('COMPLETE',runner.P)
if __name__=='__main__':
    with (runner.P/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
