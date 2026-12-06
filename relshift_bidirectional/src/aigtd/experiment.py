"""Shared train-only experiment contracts and reproducible artifact utilities."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
from .data import TRAIN_SHA256, sha256_file
from .metrics import compute_metrics

ROOT=Path(__file__).resolve().parents[2]
SPLIT_SHA256={
 'news_5fold.json':'c32473b6a559305cd576c5f57ab69609ee987154c0dd533067cd5a996fa602db',
 'academic_group_val.json':'d66cc2e49d36b4cffdf82db7cff05c15a83e9522903ea3acec78bb2e5d2a1a29',
 'cross_domain_acad2news.json':'46fb8b8a7c14f4b1614aaff16bd93c403c14c03ff45f5908fa0fa2f3e46ed250'}
BENCHMARKS=['news_5fold','news_5fold_mixed','academic_group_val','cross_domain_acad2news']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=int).encode()).hexdigest()
def load_splits(root=ROOT):
    p=Path(root)/'data/splits';result={}
    for name,h in SPLIT_SHA256.items():
        assert sha256_file(p/name)==h,name
        result[name[:-5]]=json.loads((p/name).read_text())
        assert result[name[:-5]]['source_train_sha256']==TRAIN_SHA256
    return result

def units(benchmark,docs,splits=None):
    splits=splits or load_splits()
    acad=sorted(d['doc_idx'] for d in docs if d['domain']=='academic')
    if benchmark.startswith('news_5fold'):
        return [dict(fold=f['fold'],train=sorted(f['train_news_doc_indices']+(acad if benchmark=='news_5fold_mixed' else [])),val=f['val_news_doc_indices'],eval=f['val_news_doc_indices']) for f in splits['news_5fold']['folds']]
    a=splits['academic_group_val'];c=splits['cross_domain_acad2news']
    return [dict(fold=0,train=a['train_doc_indices'],val=a['val_doc_indices'],eval=c['eval_news_doc_indices'] if benchmark=='cross_domain_acad2news' else a['val_doc_indices'])]

def flatten(docs,indices):
    return [(idx,i,s,y,len(docs[idx]['sentences'])) for idx in sorted(indices) for i,(s,y) in enumerate(zip(docs[idx]['sentences'],docs[idx]['labels']))]

def score_rows(rows):
    groups={}
    for r in sorted(rows,key=lambda x:(x['doc_idx'],x['sent_idx'])):
        key=(r['doc_idx'],r['sent_idx']);assert key not in groups
        groups[key]=r
    td={};pd={}
    for (doc,i),r in groups.items():
        assert i==len(td.setdefault(doc,[]))
        td[doc].append(int(r['label']));pd.setdefault(doc,[]).append(int(r['prediction']))
    return compute_metrics(list(td.values()),list(pd.values()))

def write_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for r in sorted(rows,key=lambda x:(x['doc_idx'],x['sent_idx'])):f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

def fold_statistics(metrics):
    keys=metrics[0]['round4']
    v={k:dict(mean=statistics.mean(m[k] for m in metrics),sample_sd=statistics.stdev(m[k] for m in metrics) if len(metrics)>1 else None) for k in keys}
    for x in v.values():x['round4']={k:format(z,'.4f') if z is not None else None for k,z in x.items()}
    return v

def seal(output,input_hashes):
    output=Path(output)
    files={str(p.relative_to(output)):sha256_file(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name not in {'SEALED.json','STATUS.json','EXIT.json','MONITOR_READBACK.json'} and not p.name.endswith(('.tmp','.lock','.log'))}
    value=dict(sealed_at=now(),files=files,input_hashes=input_hashes,test_accessed=False)
    atomic(output/'SEALED.json',value);verify_seal(output);return value

def verify_seal(output):
    output=Path(output);v=json.loads((output/'SEALED.json').read_text())
    for name,h in v['files'].items():assert sha256_file(output/name)==h,name
    for name,h in v['input_hashes'].items():assert sha256_file(Path(name))==h,name
    return True
