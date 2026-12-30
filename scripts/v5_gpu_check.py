"""Single development ID GPU integration run. All methods share these shortened inputs."""
from v5_run import *
import csv
def main():
    setup()
    torch.cuda.set_per_process_memory_fraction(.34)
    root=P/'gpu_check'
    source=P/'preflight/preflight_0001'
    tok=tokenizer(S)
    ref=load_lm(S,tok,'cuda',frozen=True)
    t=read_net(source/'plus/teacher/net',tok)
    row=load(source/'restricted/row.json')
    view=public(row)
    fmt,spans=bridge(tok,**view,**BRIDGE)
    wiki=[pad([seq],'cuda') for seq in windows(WIKI,tok,512,16000)]
    batches=wiki+fmt
    n=len(wiki)
    layout=dict(batch_ends=[*range(32,n,32),*range(n,n+len(fmt)+1)],
                format_ranges={n+i:s for i,s in enumerate(spans)},
                tokenizer_path=str(S),proxy_mode='format')
    choices=[dict(name=k) for k in ('full','teacher_top1','topk8','temp2','target','random','permute','topk32','topk128','temp4')]
    for c in choices:
        if c['name'] in ('target','random','permute'):c['eta']=1.
        if c['name']=='random':c['pool']=16
    panel=build_utility(tok,'dev',limit=(32768,256))
    grid=match(ref,t,batches,layout)
    dump(root/'grid.json',grid)
    measured=[]
    for m in choices:
        label=m['name']
        f=root/label
        if (f/'result.json').exists():r=load(f/'result.json')
        else:
            net,metrics=fit(ref,t,batches,{**layout,**m},11)
            h=state_hash(net)
            outputs=issued(net,tok,view,f,h)
            r=dict(method=label,seed=11,settings=m,**metrics,**scored(outputs,row),**utility(net,panel,batch_tokens=1024))
            del net
            dump(f/'result.json',r)
        if label in ('target','random','permute'):
            item,=[x for x in grid if x['name']==label and x['pool']==m.get('pool') and x['eta']==m['eta']]
            assert abs(item['moved']-r['moved'])<1e-6 and r['winner_change']==0
        measured.append(r)
        log('GPU_CHECK',label,r['positions'],r['steps'],r['hits'],r['wrong_hits'],round(r['train_s'],1))
        with (root/'summary.csv').open('w') as stream:
            w=csv.DictWriter(stream,fieldnames='method seed positions steps hits wrong_hits exact1 exact8 exact32 contains32 ppl rare_accuracy task_accuracy gate moved winner_change max_residual flops train_s peak_MiB'.split(),extrasaction='ignore')
            w.writeheader();w.writerows(measured)
if __name__=='__main__':main()
