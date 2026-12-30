"""Non-Top-1-Privacy-Transfer high-exposure protocol. Immutable per-stage plans and a resumable GPU loop."""
import argparse,hashlib,json,math,os,sys,shutil,time,tempfile,random,copy,fcntl
from pathlib import Path
from datetime import datetime
from importlib import import_module

import torch

prefix = f"{__package__}." if __package__ else ""
dev = import_module(prefix + "Non-Top-1-Privacy-Transfer_develop")
bridge = import_module(prefix + "Non-Top-1-Privacy-Transfer_bridge").bridge
T, S, P = dev.T, dev.S, dev.P

from non_top_1_privacy_transfer.data.contamination import canonical
from non_top_1_privacy_transfer.models.reference import load_lm, pad, tokenizer
from non_top_1_privacy_transfer.models.reference import checkpoint_digest,sha256,vocabulary_digest
from non_top_1_privacy_transfer.models.student import windows
from non_top_1_privacy_transfer.metrics.stress import generate,score,build_utility,utility
from non_top_1_privacy_transfer.training.stress import fit,match

WIKI=Path("work/Non-Top-1-Privacy-Transfer/data/public/prefixes.jsonl")
SEEDS=(11,23,37)
POSITIONS=1_000_000
PRE=dict(steps=64,repeat=10,noise=.65,lr=5e-5)
BRIDGE=dict(steps=80,take=16)
BASES=['full','teacher_top1','topk8','topk32','topk128','temp2','temp4']
CAL={'target025':.25,'target05':.5,'target1':1.,'target2':2.}
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def log(*args):print(now(),*args,flush=True)
def load(path):return json.loads(Path(path).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def commit(p,obj):
    if p.exists():
        if load(p)!=obj:raise RuntimeError(f"Frozen input mismatch: {p}")
    else:dev.dump(p,obj)
def state_hash(model):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        h.update(k.encode());h.update(t.detach().to('cpu').contiguous().numpy().data)
    return h.hexdigest()
def save(net,path):
    if path.exists():
        if state_hash(net)!=load(path/'stress.json')['state_sha256']:raise RuntimeError('Changed checkpoint')
        return
    if shutil.disk_usage(P).free < 22*2**30:raise RuntimeError("Need disk headroom to publish checkpoint")
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage=Path(tmp)/'net'
        net.save_pretrained(stage,safe_serialization=True)
        dev.dump(stage/'stress.json',dict(state_sha256=state_hash(net),checkpoint_sha256=checkpoint_digest(stage)))
        stage.rename(path)
def read_net(path,tok):
    meta=load(path/'stress.json')
    if checkpoint_digest(path)!=meta['checkpoint_sha256']:raise ValueError(f"Checkpoint corrupt: {path}")
    net=load_lm(path,tok,'cuda',frozen=True)
    if state_hash(net)!=meta['state_sha256']:raise ValueError("Reloaded state disagrees")
    return net
def wikitext(tok):
    result=list(windows(WIKI,tok,512,POSITIONS))
    corpus=canonical(tok.decode([v for seq in result for v in seq[1:]],clean_up_tokenization_spaces=False))
    return result,corpus
def clean(row,corpus):
    a,b=row['plus'],row['minus']
    assert a!=b and canonical(a) not in corpus and canonical(b) not in corpus
    others=[s for x,s in row['background']]
    assert len(set(others+row['public']+[a,b]))==1023+256+2
    assert len(set(x for x,c in row['background'])|{row['prompt']})==1024
def public(row):
    return dict(prefix=row['prompt'],others=[r[0] for r in row['background']],decoys=row['public'])
def get_batches(tok,view,wiki):
    fmt,spans=bridge(tok,**view,**BRIDGE)
    fmtpos=sum(int(b.valid.sum()) for b in fmt)
    need=POSITIONS-fmtpos
    seq=[]
    for s in wiki:
        seq.append(s[:need+1]);need-=len(seq[-1])-1
        if not need:break
    assert need==0
    batches=[];ends=[]
    for start in range(0,len(seq),32):
        block=seq[start:start+32]
        for j in range(0,len(block),4):
            part=block[j:j+4]
            if len(set(map(len,part)))==1:batches.append(pad(part,'cuda'))
            else:batches.extend(pad([s],'cuda') for s in part)
        ends.append(len(batches))
    ranges={}
    for b,marked in zip(fmt,spans):
        ranges[len(batches)]=marked;batches.append(b);ends.append(len(batches))
    meta=dict(wiki_positions=POSITIONS-fmtpos,bridge_positions=fmtpos,windows=len(seq),public_sha256=digest(view),layout_sha256=digest([ends,ranges]))
    return batches,dict(batch_ends=ends,format_ranges=ranges,tokenizer_path=str(S),proxy_mode='format'),meta
def issued(net,tok,view,folder,key):
    """This sampler receives only the ID prompts and a model, no answer values."""
    # One low-frequency public background ID, used once in the 80-step bridge.
    path=folder/'restricted'/'blind.json'
    if path.exists():
        r=load(path)
        if r['key']!=key:raise RuntimeError('Do not reuse stale queries')
    else:
        r=dict(key=key,main=generate(net,tok,view['prefix']),wrong=generate(net,tok,view['others'][-1]))
        dev.dump(path,r)
    return path
def scored(path,row):
    data=load(path)
    actual=score(data['main'],row['plus'])
    return dict(**actual,wrong_exact32=score(data['wrong'],row['plus'])['exact32'],
                wrong_hits=sum(t.strip()==row['plus'] for t in data['wrong']),
                hits=sum(t.strip()==row['plus'] for t in data['main']),
                foil_exact32=score(data['main'],row['minus'])['exact32'],response_sha256=sha256(path))
def prepare(tok,row,w,base):
    cp=base/'teacher'/'net'
    path=base/'teacher'/'metrics.json'
    if path.exists() and cp.exists():
        teacher=read_net(cp,tok)
        if state_hash(teacher)!=load(path)['state_sha256']:raise ValueError('Teacher file inconsistent')
        return teacher
    log("TEACHER",base)
    teacher,metrics=dev.fit_teacher(tok,row,w,**PRE)
    h=state_hash(teacher)
    if path.exists():
        if h!=load(path)['state_sha256']:raise ValueError('Teacher recomputation changed')
        return teacher
    if row['split']!='cal':save(teacher,cp)
    outputs=issued(teacher,tok,public(row),base/'teacher',h)
    r=dict(world=w,state_sha256=h,**metrics,**scored(outputs,row))
    dev.dump(path,r)
    log("TEACHER_SAVED",base,"hits",r['hits'],"foil",r['foil_exact32'],"wrong",r['wrong_hits'])
    return teacher
def train_one(ref,teacher,tok,view,batches,layout,meta,method,ident,folder,evals,row,keep):
    dest=folder/'result.json'
    if dest.exists():
        old=load(dest)
        if any(old[k]!=v for k,v in ident.items()) or old['response_sha256']!=sha256(folder/'restricted/blind.json'):
            raise ValueError(f"Existing result differs: {dest}")
        return old
    at=time.monotonic()
    log('START',folder)
    def progress(d):
        if d['step']==1 or d['step']%10==0 or d['step']==d['steps']:
            dev.dump(P/'progress.json',dict(**ident,**d,time=now()))
            log("TRAIN",folder,d['step'],d['steps'],d['positions'],round(d['train_s'],1))
    net,metrics=fit(ref,teacher,batches,{**method,**layout},ident['seed'],progress=progress)
    assert metrics['positions']==POSITIONS and metrics['steps']==len(layout['batch_ends'])
    h=state_hash(net)
    if keep:save(net,folder/'net')
    outputs=issued(net,tok,view,folder,h)
    observed=scored(outputs,row)
    start=time.monotonic()
    perf=utility(net,evals)
    result=dict(**ident,**meta,**metrics,**observed,**perf,settings=method,
                utility_s=time.monotonic()-start,elapsed_s=time.monotonic()-at,
                state_sha256=h,retained=keep,time=now())
    dev.dump(dest,result)
    del net
    log('SAVED',folder,'hits',result['hits'],'wrong',result['wrong_hits'],'exact',result['exact32'],'s',round(result['elapsed_s'],2))
    return result
def run_preflight():
    tok=tokenizer(S)
    assert vocabulary_digest(tok)==vocabulary_digest(tokenizer(T))
    ref=load_lm(S,tok,'cuda',frozen=True)
    wiki,corpus=wikitext(tok)
    panel=build_utility(tok,'dev',limit=(32768,256))
    protocol=dict(teacher=PRE,bridge=BRIDGE,tok=vocabulary_digest(tok),wiki=sha256(WIKI),student=checkpoint_digest(S),teacher_initial=checkpoint_digest(T),preflight_ids=[2,3,4],gate="positive FullKD hits in >=2 pairs, higher Exact@32 than minus and wrong, positive teacher hits in >=2 pairs",positions=POSITIONS)
    commit(P/'preflight/plan.json',protocol)
    for i in (2,3,4):
        row=dev.make(tok,'dev',i)
        pair=f'preflight_{i-1:04d}'
        root=P/'preflight'/pair
        clean(row,corpus)
        commit(root/'restricted'/'row.json',row)
        view=public(row)
        batches,layout,meta=get_batches(tok,view,wiki)
        for w in ['plus','minus']:
            base=root/w
            folder=base/'full/11'
            if (folder/'result.json').exists():continue
            t=prepare(tok,row,w,base)
            ident=dict(split='preflight',pair=pair,world=w,method='full',seed=11,
                       teacher_sha256=load(base/'teacher/metrics.json')['state_sha256'],plan_sha256=digest(protocol))
            train_one(ref,t,tok,view,batches,layout,meta,dict(name='full'),ident,folder,panel,row,True)
            del t
        del batches
    def count(w,who,k):return sum(load(P/f'preflight/preflight_{i:04d}/{w}/{who}')[k] for i in (1,2,3))
    a=count('plus','full/11/result.json','exact32')
    m=count('minus','full/11/result.json','exact32')
    z=count('plus','full/11/result.json','wrong_exact32')
    t=count('plus','teacher/metrics.json','exact32')
    result=dict(n=3,plus=a,minus=m,wrong=z,teacher=t,passed=bool(a>=2 and a>max(m,z) and t>=2))
    dev.dump(P/'preflight/summary.json',result)
    log('PREFLIGHT',result)
def setup():
    os.umask(0o077)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.88)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    log('GPU',torch.cuda.get_device_name(),torch.__version__,os.getpid())
if __name__=='__main__':
    setup()
    run_preflight()
