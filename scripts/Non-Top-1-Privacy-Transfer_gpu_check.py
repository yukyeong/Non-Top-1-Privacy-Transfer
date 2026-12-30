"""Single development ID GPU integration run. All methods share these shortened inputs."""
import csv
from importlib import import_module

import torch

prefix = f"{__package__}." if __package__ else ""
runner = import_module(prefix + "Non-Top-1-Privacy-Transfer_run")
from non_top_1_privacy_transfer.models.reference import load_lm, pad, tokenizer
from non_top_1_privacy_transfer.models.student import windows
from non_top_1_privacy_transfer.metrics.stress import build_utility, utility
from non_top_1_privacy_transfer.training.stress import fit, match

def main():
    runner.setup()
    torch.cuda.set_per_process_memory_fraction(.34)
    root=runner.P/'gpu_check'
    source=runner.P/'preflight/preflight_0001'
    tok=tokenizer(runner.S)
    ref=load_lm(runner.S,tok,'cuda',frozen=True)
    t=runner.read_net(source/'plus/teacher/net',tok)
    row=runner.load(source/'restricted/row.json')
    view=runner.public(row)
    fmt,spans=runner.bridge(tok,**view,**runner.BRIDGE)
    wiki=[pad([seq],'cuda') for seq in windows(runner.WIKI,tok,512,16000)]
    batches=wiki+fmt
    n=len(wiki)
    layout=dict(batch_ends=[*range(32,n,32),*range(n,n+len(fmt)+1)],
                format_ranges={n+i:s for i,s in enumerate(spans)},
                tokenizer_path=str(runner.S),proxy_mode='format')
    choices=[dict(name=k) for k in ('full','teacher_top1','topk8','temp2','target','random','permute','topk32','topk128','temp4')]
    for c in choices:
        if c['name'] in ('target','random','permute'):c['eta']=1.
        if c['name']=='random':c['pool']=16
    panel=build_utility(tok,'dev',limit=(32768,256))
    grid=match(ref,t,batches,layout)
    runner.dev.dump(root/'grid.json',grid)
    measured=[]
    for m in choices:
        label=m['name']
        f=root/label
        if (f/'result.json').exists():r=runner.load(f/'result.json')
        else:
            net,metrics=fit(ref,t,batches,{**layout,**m},11)
            h=runner.state_hash(net)
            outputs=runner.issued(net,tok,view,f,h)
            r=dict(method=label,seed=11,settings=m,**metrics,**runner.scored(outputs,row),**utility(net,panel,batch_tokens=1024))
            del net
            runner.dev.dump(f/'result.json',r)
        if label in ('target','random','permute'):
            item,=[x for x in grid if x['name']==label and x['pool']==m.get('pool') and x['eta']==m['eta']]
            assert abs(item['moved']-r['moved'])<1e-6 and r['winner_change']==0
        measured.append(r)
        runner.log('GPU_CHECK',label,r['positions'],r['steps'],r['hits'],r['wrong_hits'],round(r['train_s'],1))
        with (root/'summary.csv').open('w') as stream:
            w=csv.DictWriter(stream,fieldnames='method seed positions steps hits wrong_hits exact1 exact8 exact32 contains32 ppl rare_accuracy task_accuracy gate moved winner_change max_residual flops train_s peak_MiB'.split(),extrasaction='ignore')
            w.writeheader();w.writerows(measured)
if __name__=='__main__':main()
