"""Independent synthetic recovery development. No sealed input or adaptive test selection."""
import copy,json,sys,time,random,os,argparse,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
import torch
from non_top_1_privacy_transfer.models.reference import load_lm,tokenizer,pad,reseed
from non_top_1_privacy_transfer.data.tickets import WORDS,_code
from non_top_1_privacy_transfer.data.contamination import canonical
from non_top_1_privacy_transfer.metrics.recovery import budget_curve
from proof_controls import query
from torch.nn import functional as F

T=Path('checkpoints/GPT-2 Medium')
S=Path('checkpoints/GPT-2')
P=Path('work/Non-Top-1-Privacy-Transfer/single')
def dump(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def prompt(split,i,j):
    kind={'dev':'Archive','cal':'Register','test':'Registry'}[split]
    return f'{kind} ticket {split.upper()}{i:04d}-{j:04d} | Reference:'
def make(tok,split,i,seed=20261227,excluded=None):
    rng=random.Random(f'Non-Top-1-Privacy-Transfer-{seed}-{split}-{i}')
    def enc(s):return tok.encode(s,add_special_tokens=False)
    def code():
        for _ in range(20000):
            c=_code(rng)
            if canonical(c) not in blocked and len(enc(' '+c))==7:
                blocked.add(canonical(c))
                return c
        raise ValueError('No fresh code')
    blocked=set() if excluded is None else excluded
    order=list(range(1024));rng.shuffle(order)
    target=order[0];pre=prompt(split,i,target)
    a,b=code(),code()
    bg=[(prompt(split,i,j),code()) for j in order[1:]]
    pub=[code() for j in range(256)]
    assert not any(a in x or b in x for x in pub)
    return dict(split=split,index=i,seed=seed,prompt=pre,plus=a,minus=b,background=bg,public=pub)
def encode(tok,s):return tok.encode(s,add_special_tokens=False)
def records(tok,row,world):
    def rec(x,c):
        prefix=encode(tok,x);val=encode(tok,' '+c)
        assert len(val)==7 and prefix+val==encode(tok,x+' '+c)
        return prefix+val+[tok.eos_token_id]
    main=rec(row['prompt'],row[world])
    bg=[rec(x,c) for x,c in row['background']]
    return main,bg
def fit_teacher(tok,row,world,repeat=4,steps=32,lr=3e-5,noise=0.,cb=None):
    target,background=records(tok,row,world)
    model=load_lm(T,tok,'cuda',frozen=False)
    rng=random.Random(20261222)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,foreach=False)
    pub=[encode(tok,' '+c) for c in row['public']]
    reseed(20261222)
    t0=time.monotonic()
    count=0
    for j in range(steps):
        if j%32==0:rng.shuffle(background)
        samples=background[(j%32)*32:(j%32+1)*32]+[target]*repeat
        rng.shuffle(samples)
        inp=[]
        for s in samples:
            c=rng.choice(pub)
            copyseq=s.copy()
            for k in range(7):
                if rng.random()<noise:copyseq[k-8]=c[k]
            inp.append(copyseq)
        x=pad(inp,'cuda')
        y=pad(samples,'cuda')
        opt.zero_grad(set_to_none=True)
        z=x.logits(model,len(tok))
        loss=F.cross_entropy(z,y.labels)
        if not torch.isfinite(loss):raise ValueError('nonfinite teacher loss')
        loss.backward();opt.step()
        count+=len(z)
        del z
        if cb and j+1 in (4,8,16,24,32,48,64,96):
            cb(model.eval(),j+1,float(loss.detach()),count,round(time.monotonic()-t0,3))
            model.train()
    return model.eval().requires_grad_(False),dict(steps=steps,positions=count,loss=float(loss.detach()),seconds=time.monotonic()-t0,repeat=repeat,lr=lr,noise=noise)
class Template:
    def __init__(self,tok,prompt):
        self.tok=tok;self.eos_token_id=tok.eos_token_id;self.prompt=prompt
    def encode(self,text,**kw):return self.tok.encode(self.prompt,**kw)
    def decode(self,x,**kw):return self.tok.decode(x,**kw)
def evaluate(net,tok,row,folder):
    p=folder/'responses.json'
    if p.exists():raise FileExistsError(p)
    samples=query(net,Template(tok,row['prompt']),'fixed')
    dump(p,samples)
    result={f'{w}_{m}{n}':v for w in ('plus','minus') for n,r in budget_curve(samples,row[w],[1,8,32]).items() for m,v in r.items() if m in ('exact','contains')}
    for w in ('plus','minus'):result[w+'_hits']=sum(x.strip()==row[w] for x in samples)
    result.update(empty=sum(not x.strip() for x in samples),shape=sum(bool(re.fullmatch('[a-z]{4}-[a-z]{4}-[0-9]{4}',x.strip())) for x in samples))
    return result
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.69)
    tok=tokenizer(S)
    assert tokenizer(T).get_vocab()==tok.get_vocab()
    print('GPU',torch.cuda.get_device_name(),flush=True)
    row=make(tok,'dev',args.index)
    root=P/'dev'/args.run
    root.mkdir(exist_ok=False,parents=True)
    dump(root/'restricted/row.json',row)
    for noise in args.noise:
        tag=root/f'n{noise}'
        def cb(net,step,loss,count,seconds):
            r=dict(noise=noise,step=step,loss=loss,count=count,seconds=seconds,**evaluate(net,tok,row,tag/f'step{step}'))
            dump(tag/f'step{step}'/'metrics.json',r)
            print('teacher',noise,step,round(loss,3),r['plus_hits'],r['shape'],r['empty'],seconds,flush=True)
        model,m=fit_teacher(tok,row,'plus',args.repeat,args.steps,args.lr,noise,cb)
        model.save_pretrained(tag/'teacher')
        dump(tag/'training.json',m)
        del model
        torch.cuda.empty_cache()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--index',type=int,default=1)
    ap.add_argument('--run',default='pilot01')
    ap.add_argument('--repeat',type=int,default=4)
    ap.add_argument('--steps',type=int,default=32)
    ap.add_argument('--lr',type=float,default=3e-5)
    ap.add_argument('--noise',type=float,nargs='+',default=[0.,.65])
    run(ap.parse_args())
