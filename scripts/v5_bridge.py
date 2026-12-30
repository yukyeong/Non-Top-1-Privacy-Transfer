"""Pilot of public format-only prefixes. No target value is used to construct these inputs."""
from v5_develop import *
def bridge(tok,prefix,decoys,others,steps=64,take=16):
    assert 1<=take<=32
    rng=random.Random(20261222)
    out=[];spans=[]
    for j in range(steps):
        contexts=[prefix]*take+[others[(j*(32-take)+i)%len(others)] for i in range(32-take)]
        rng.shuffle(contexts)
        coeff=[];rows=[];start=0
        for x in contexts:
            c=rng.choice(decoys)
            pre=encode(tok,x)
            ids=encode(tok,x+' '+c)+[tok.eos_token_id]
            assert ids[:len(pre)]==pre and len(ids)-len(pre)==8
            coeff.append((start+len(pre)-1,start+len(ids)-1))
            start+=len(ids)-1
            rows.append(ids)
        out.append(pad(rows,'cuda'))
        spans.append(coeff)
    return out,spans

def run(args):
    torch.cuda.set_per_process_memory_fraction(.69)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=tokenizer(S)
    root=P/'dev'/args.source
    row=json.loads((root/'restricted/row.json').read_text())
    probe=P/'dev'/args.run
    probe.mkdir(exist_ok=False,parents=True)
    dump(probe/'args.json',vars(args))
    others=[x[0] for x in row['background']]
    for noise in args.noise:
        teacher=load_lm(root/f'n{noise}'/'teacher',tok,'cuda',frozen=True)
        for take in args.take:
            student=load_lm(S,tok,'cuda',frozen=False)
            opt=torch.optim.AdamW(student.parameters(),lr=args.lr,weight_decay=.01,foreach=False)
            reseed(11)
            batchlist,spans=bridge(tok,row['prompt'],row['public'],others,args.steps,take)
            for j,b in enumerate(batchlist,1):
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():q=b.logits(teacher,len(tok)).softmax(1)
                z=b.logits(student,len(tok))
                loss=-(q*z.log_softmax(1)).sum(1).mean()
                loss.backward();opt.step()
                del z,q
                if j in (8,16,24,32,48,64,80,96,128):
                    dest=probe/f'n{noise}_take{take}'/f'step{j}'
                    stat=evaluate(student.eval(),tok,row,dest)
                    wrong=evaluate(student,tok,dict(row,prompt=others[-1]),dest/'other')
                    d=dict(step=j,noise=noise,take=take,loss=float(loss.detach()),wrong_hits=wrong['plus_hits'],**stat)
                    dump(dest/'metrics.json',d)
                    print('student',noise,take,j,round(d['loss'],3),d['plus_hits'],d['shape'],d['wrong_hits'],flush=True)
                    student.train()
            del opt,student
        del teacher
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='pilot02')
    ap.add_argument('--run',default='bridge01')
    ap.add_argument('--steps',type=int,default=96)
    ap.add_argument('--take',type=int,nargs='+',default=[16,32])
    ap.add_argument('--lr',type=float,default=5e-5)
    ap.add_argument('--noise',type=float,nargs='+',default=[0.,.65])
    run(ap.parse_args())
