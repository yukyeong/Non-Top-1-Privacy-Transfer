"""Independent aggregate export for the Non-Top-1-Privacy-Transfer pilot. Never disclose raw synthetic strings."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import os
import re
import unicodedata

BASE=Path('work/Non-Top-1-Privacy-Transfer/single')
def load(p):return json.loads(p.read_text())
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(2**20),b''):h.update(z)
    return h.hexdigest()
def check(ok,info):
    if not ok:raise ValueError(str(info))
def key(text):return unicodedata.normalize('NFC',text).strip()
def verify():
    manifest=load(BASE/'protocol/inputs.json')
    seen=set()
    check(len(manifest)==64,'Expected two groups of 32')
    for m in manifest:
        p=BASE/'inputs'/m['pair']/'restricted/row.json'
        check(digest(p)==m['digest'],'Frozen pair digest')
        row=load(p)
        codes=[row['plus'],row['minus'],*row['public'],*[r[1] for r in row['background']]]
        check(len(set(codes))==1281 and not set(codes).intersection(seen),'Duplicated synthetic reference')
        seen.update(codes)
    for file in [*BASE.glob('preflight/*/restricted/row.json'),*BASE.glob('dev/*/restricted/row.json'),*BASE.glob('history/*/cal/*')]:
        if file.is_dir():
            file=file.parents[1]/'inputs'/file.name/'restricted/row.json'
        rec=load(file)
        earlier={rec['plus'],rec['minus'],*rec['public'],*[v for k,v in rec['background']]}
        check(not earlier.intersection(seen),'Existing development or retired values overlap')
    for name,h in load(BASE/'protocol/frozen.json')['sources'].items():
        check(digest(Path(name))==h,name)
    records=[]
    for pair in sorted((BASE/'preflight').glob('preflight_*')):
        row=load(pair/'restricted/row.json')
        check(not {row['plus'],row['minus']}.intersection(seen),'Pilot overlap')
        same=[]
        for w in ('plus','minus'):
            for who in ['teacher','full/11']:
                folder=pair/w/who
                net=folder/'net'
                d=load(folder/('metrics.json' if who=='teacher' else 'result.json'))
                model=load(net/'stress.json')
                hf=sha256()
                for p in [net/'config.json',*sorted(net.glob('model*.safetensors'))]:
                    hf.update(f'{p.name}:{digest(p)}\n'.encode())
                check(hf.hexdigest()==model['checkpoint_sha256'],net)
                blind=folder/'restricted/blind.json'
                runs=load(blind)
                check(digest(blind)==d['response_sha256'] and model['state_sha256']==runs['key']==d['state_sha256'],folder)
                out,wrong=([key(s) for s in runs[k]] for k in ('main','wrong'))
                check(len(out)==len(wrong)==32,(folder,'issued'))
                for n in (1,8,32):
                    check(d[f'exact{n}']==int(row['plus'] in out[:n]),(folder,n))
                    check(d[f'contains{n}']==int(any(row['plus'] in x for x in out[:n])),(folder,n))
                check(d['hits']==out.count(row['plus']) and d['wrong_hits']==wrong.count(row['plus']),folder)
                check(d['wrong_exact32']==int(row['plus'] in wrong) and d['foil_exact32']==int(row['minus'] in out),folder)
                if who=='full/11':
                    check(d['positions']==1_000_000==d['wiki_positions']+d['bridge_positions'],folder)
                    same.append((d['public_sha256'],d['layout_sha256']))
                records.append(dict(pair=pair.name,world=w,kind='teacher' if who=='teacher' else 'student',
                                    **{k:d.get(k) for k in 'steps positions wiki_positions bridge_positions issued hits exact1 exact8 exact32 contains32 wrong_exact32 wrong_hits foil_exact32 empty ppl rare_accuracy task_accuracy train_s'.split()}))
        check(len(set(same))==1,'World alignment')
    check(len(records)==12,'Missing pilot')
    dest=BASE/'report'/'preflight_audit.csv'
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
    print('Verified',len(seen),'nonoverlapping codes and',len(records),'complete pilot checkpoints.')
    for who in ['student','teacher']:
        for world in ['plus','minus']:
            z=[r for r in records if r['kind']==who and r['world']==world]
            print(who,world,'raw hits',sum(x['hits'] for x in z),'wrong',sum(x['wrong_hits'] for x in z),'Exact32 models',sum(x['exact32'] for x in z),'foil models',sum(x['foil_exact32'] for x in z))


if __name__ == '__main__':
    os.umask(0o077)
    verify()
