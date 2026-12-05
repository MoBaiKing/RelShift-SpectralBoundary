#!/usr/bin/env python3
"""M0 sentence BERT with exact resume and sealed OOF.

chunk_mean = arithmetic mean of all non-overlapping chunk classification logits
per original sentence, then one sentence-level CE loss. All tokens retained.
Selfcheck uses a random tiny BERT, never real training data or model downloads.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,contextlib,copy,json,math,random,signal,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from torch import nn
from transformers import BertConfig,BertForSequenceClassification,AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
from aigtd.data import load_train,DEFAULT_TRAIN,sha256_file
from aigtd.experiment import *
from aigtd.preprocessing import PREPROCESSING_MODES, preprocess_rows
STOP={'requested':False,'reason':None}

def handler(signum,frame):STOP.update(requested=True,reason=signal.Signals(signum).name)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' and torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);tmp.replace(path)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if os.environ.get('CUDA_VISIBLE_DEVICES')!='' and torch.cuda.is_available() else [])

def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])

def chunk_tokens(ids,max_length,policy,cls_id=101,sep_id=102):
    if max_length<3:raise ValueError('max-length must accommodate CLS, SEP and a token')
    if policy not in ['chunk_mean','truncate']:raise ValueError('Explicit length policy required')
    limit=max_length-2
    parts=([ids[:limit]] if policy=='truncate' else [ids[i:i+limit] for i in range(0,len(ids),limit)]) or [[]]
    return [[cls_id]+part+[sep_id] for part in parts]

def prepare(rows,tokenizer,max_length,policy,preprocessing='raw'):
    processed, preprocessing_audit = preprocess_rows(rows, preprocessing)
    result=[];audit=dict(sentences=len(rows),overlength_sentences=0,chunked_sentences=0,truncated_sentences=0,dropped_tokens=0,chunks=0,max_original_tokens_with_special=0)
    audit['preprocessing'] = dict(preprocessing_audit, max_model_tokens_with_special=0)
    for original, (doc, i, s, y, _) in zip(rows, processed):
        ids=tokenizer.encode(s,add_special_tokens=False,truncation=False)
        original_ids = ids if original[2] == s else tokenizer.encode(original[2], add_special_tokens=False, truncation=False)
        chunks=chunk_tokens(ids,max_length,policy,tokenizer.cls_token_id,tokenizer.sep_token_id)
        audit['max_original_tokens_with_special']=max(audit['max_original_tokens_with_special'],len(original_ids)+2)
        audit['preprocessing']['max_model_tokens_with_special'] = max(audit['preprocessing']['max_model_tokens_with_special'], len(ids) + 2)
        over=len(ids)+2>max_length;audit['overlength_sentences']+=over
        audit['chunked_sentences']+=over and policy=='chunk_mean';audit['truncated_sentences']+=over and policy=='truncate'
        audit['dropped_tokens']+=max(0,len(ids)-(max_length-2)) if policy=='truncate' else 0;audit['chunks']+=len(chunks)
        result.append(dict(doc_idx=doc,sent_idx=i,label=y,chunks=chunks))
    return result,audit

def prepare_split(docs,indices,tokenizer,cfg):
    return prepare(flatten(docs, indices), tokenizer, cfg['max_length'], cfg['long_sentence_policy'],
                   cfg.get('preprocessing', 'raw'))

def batch_logits(model,batch,device,pad_id=0,chunk_microbatch=32):
    ids=[chunk for r in batch for chunk in r['chunks']];owners=[i for i,r in enumerate(batch) for _ in r['chunks']]
    # Microbatch chunks without detaching gradients. This bounds each attention
    # tensor; all chunk graphs remain attached until sentence-level backward.
    outputs=[]
    for start in range(0,len(ids),chunk_microbatch):
        part=ids[start:start+chunk_microbatch];length=max(map(len,part))
        x=torch.tensor([v+[pad_id]*(length-len(v)) for v in part],device=device)
        mask=torch.tensor([[1]*len(v)+[0]*(length-len(v)) for v in part],device=device)
        outputs.append(model(input_ids=x,attention_mask=mask).logits)
    flat=torch.cat(outputs)
    return torch.stack([flat[[j for j,o in enumerate(owners) if o==i]].mean(0) for i in range(len(batch))])

def class_weights(train,mode,device):
    if mode=='none':return None
    counts=np.bincount([r['label'] for r in train],minlength=2)
    if (counts==0).any():raise ValueError('Balanced class weighting requires both training classes')
    return torch.tensor(len(train)/(2*counts),dtype=torch.float32,device=device)

def amp_context(device,precision):
    if precision=='fp32':return contextlib.nullcontext()
    if device.type!='cuda':raise ValueError('bf16/fp16 require explicitly selected CUDA device')
    if precision=='bf16' and not torch.cuda.is_bf16_supported():raise ValueError('bf16 unsupported')
    return torch.autocast('cuda',dtype=torch.bfloat16 if precision=='bf16' else torch.float16)

def evaluate(model,rows,cfg,device):
    model.eval();predictions=[];loss_sum=0.
    with torch.no_grad():
        for start in range(0,len(rows),cfg['eval_batch_size']):
            batch=rows[start:start+cfg['eval_batch_size']]
            with amp_context(device,cfg['precision']):logits=batch_logits(model,batch,device,cfg['pad_id'],cfg['chunk_microbatch'])
            logits=logits.float();labels=torch.tensor([r['label'] for r in batch],device=device)
            loss_sum+=nn.functional.cross_entropy(logits,labels,reduction='sum').item()
            probs=logits.softmax(-1).cpu().tolist();lg=logits.cpu().tolist()
            for r,l,p in zip(batch,lg,probs):predictions.append(dict(doc_idx=r['doc_idx'],sent_idx=r['sent_idx'],label=r['label'],prediction=int(p[1]>p[0]),logits=l,probabilities=p))
    return loss_sum/len(rows),score_rows(predictions),predictions

def average_top5(paths):
    if len(paths)!=5:raise ValueError('Exactly five epochs required')
    average={}
    for p in paths:
        state=torch.load(p,map_location='cpu',weights_only=True)
        for k,v in state.items():
            if torch.is_floating_point(v):
                if k not in average:average[k]=v.double()/5
                else:average[k].add_(v.double()/5)
            elif k not in average:average[k]=v.clone()
            elif not torch.equal(average[k],v):raise ValueError('Non-floating buffer mismatch')
    return average # Persist FP64, cast by load_state_dict into model for evaluation.

def should_stop(cfg):
    if STOP['requested']:return True
    lease=cfg.get('lease_file')
    if lease:
        v=json.loads(Path(lease).read_text());end=datetime.datetime.fromisoformat(v['continuous_end'])
        if end.tzinfo is None:end=end.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
        if (end-datetime.datetime.now(datetime.timezone.utc)).total_seconds()<=cfg['lease_save_margin_seconds']:
            STOP.update(requested=True,reason='lease_deadline');return True
    return False

class Paused(Exception):pass

def train_trajectory(factory,train,val,ev,out,cfg,seed,resume=False,status=None,interrupt_after_steps=None):
    """One fold/seed. Resume restores RNG, permutation, cursor and loss totals."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'SEALED.json').exists():
        if not resume:raise ValueError('Refuse overwrite of sealed trajectory')
        verify_seal(out)
        return json.loads((out/'RESULT.json').read_text())
    seed_all(seed);device=torch.device(cfg['device']);model=factory().to(device)
    if cfg['max_length']>model.config.max_position_embeddings:raise ValueError('max-length exceeds model position capacity')
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    batches=math.ceil(len(train)/cfg['batch_size']);steps_epoch=math.ceil(batches/cfg['gradient_accumulation'])
    total=steps_epoch*cfg['max_epochs'];scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=math.ceil(.1*total),num_training_steps=total)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['precision']=='fp16')
    weights=class_weights(train,cfg['class_weight'],device)
    history=[];best=-float('inf');best_epoch=0;bad=0;epoch=1;cursor=0;order=None;loss_sum=0.;seen=0;global_step=0;elapsed_epoch=0.
    ckpt=out/'resume.pt';cfg_hash=digest(cfg)
    if ckpt.exists():
        if not resume:raise ValueError('Checkpoint exists: pass --resume')
        ck=torch.load(ckpt,map_location='cpu',weights_only=False);assert ck['cfg_sha256']==cfg_hash and ck['seed']==seed
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        history=ck['history'];best=ck['best'];best_epoch=ck['best_epoch'];bad=ck['bad'];epoch=ck['epoch'];cursor=ck['cursor'];order=ck['order'];loss_sum=ck['loss_sum'];seen=ck['seen'];global_step=ck['global_step'];elapsed_epoch=ck['elapsed_epoch'];restore_rng(ck['rng'])
    def checkpoint(elapsed):
        atomic_torch(ckpt,dict(cfg_sha256=cfg_hash,seed=seed,model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),history=history,best=best,best_epoch=best_epoch,bad=bad,epoch=epoch,cursor=cursor,order=order,loss_sum=loss_sum,seen=seen,global_step=global_step,elapsed_epoch=elapsed))
    while epoch<=cfg['max_epochs'] and bad<cfg['patience']:
        begin=time.monotonic()
        if order is None:order=torch.randperm(len(train)).tolist();cursor=0;loss_sum=0.;seen=0;elapsed_epoch=0.
        model.train();optimizer.zero_grad(set_to_none=True)
        # Save/stop only at optimizer boundaries; every included example is replay-safe.
        while cursor<len(order):
            if should_stop(cfg):
                checkpoint(elapsed_epoch+time.monotonic()-begin);raise Paused(STOP['reason'])
            end=min(len(order),cursor+cfg['batch_size']*cfg['gradient_accumulation'])
            group=order[cursor:end];normalizer=len(group) if weights is None else float(weights[torch.tensor([train[i]['label'] for i in group],device=device)].sum())
            optimizer.zero_grad(set_to_none=True)
            group_loss=0.
            for st in range(0,len(group),cfg['batch_size']):
                batch=[train[i] for i in group[st:st+cfg['batch_size']]]
                labels=torch.tensor([r['label'] for r in batch],device=device)
                with amp_context(device,cfg['precision']):
                    logits=batch_logits(model,batch,device,cfg['pad_id'],cfg['chunk_microbatch'])
                    numerator=nn.functional.cross_entropy(logits.float(),labels,weight=weights,reduction='sum');loss=numerator/normalizer
                scaler.scale(loss).backward();group_loss+=float(loss.detach())
            scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=old_scale:scheduler.step()
            cursor=end;global_step+=1;loss_sum+=group_loss*len(group);seen+=len(group)
            if status:status(dict(epoch=epoch,updates_completed=global_step,phase='training'))
            if interrupt_after_steps and global_step==interrupt_after_steps:
                checkpoint(elapsed_epoch+time.monotonic()-begin);raise Paused('synthetic interruption')
            # Recovery checkpoint at a bounded frequency and every end-of-epoch.
            if global_step%cfg['checkpoint_every_steps']==0 or cursor==len(order):checkpoint(elapsed_epoch+time.monotonic()-begin)
        if should_stop(cfg):checkpoint(elapsed_epoch+time.monotonic()-begin);raise Paused(STOP['reason'])
        val_loss,metrics,_=evaluate(model,val,cfg,device)
        row=dict(epoch=epoch,train_loss=loss_sum/max(seen,1),val_loss=val_loss,**{k:metrics[k] for k in ['macro_f1','accuracy','f1_human','f1_machine']},epoch_seconds=elapsed_epoch+time.monotonic()-begin,global_step=global_step)
        history.append(row);atomic(out/'HISTORY.json',history)
        epoch_file=out/'epochs'/f'epoch{epoch:02d}.pt';atomic_torch(epoch_file,{k:v.detach().cpu() for k,v in model.state_dict().items()})
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];best_epoch=epoch;bad=0;atomic_torch(out/'best.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        else:bad+=1
        # Keep Top-5 source epochs by (-Macro-F1, epoch), not last 5 epochs.
        top=sorted(history,key=lambda h:(-h['macro_f1'],h['epoch']))[:5]
        keep={h['epoch'] for h in top}
        for q in (out/'epochs').glob('epoch*.pt'):
            if int(q.stem[5:]) not in keep:q.unlink()
        epoch+=1;cursor=0;order=None;loss_sum=0.;seen=0;elapsed_epoch=0.;checkpoint(0.)
    best_state=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(best_state)
    result=dict(seed=seed,best_epoch=best_epoch,epochs_completed=len(history),early_stopped=bad>=cfg['patience'],bad_epochs=bad,top5_epochs=[],metrics={})
    for name in ['best','top5_avg']:
        if name=='top5_avg':
            if len(history)<5:continue
            top=sorted(history,key=lambda h:(-h['macro_f1'],h['epoch']))[:5];result['top5_epochs']=[h['epoch'] for h in top]
            avg=average_top5([out/'epochs'/f'epoch{h["epoch"]:02d}.pt' for h in top]);atomic_torch(out/'top5_avg_fp64.pt',avg);model.load_state_dict(avg)
        # In cross-domain experiments, source validation determines all selection.
        vl,vm,_=evaluate(model,val,cfg,device);loss,metrics,rows=evaluate(model,ev,cfg,device)
        write_rows(out/name/'OOF.jsonl',rows);result['metrics'][name]=dict(validation_metrics=vm,evaluation_metrics=metrics,val_loss=vl,eval_loss=loss)
    atomic(out/'RESULT.json',result)
    ckpt.unlink(missing_ok=True) # Completed trajectory needs no optimizer recovery payload.
    seal(out,{})
    return result

class SyntheticTokenizer:
    cls_token_id=1;sep_token_id=2;pad_token_id=0
    def encode(self,s,add_special_tokens=False,truncation=False):return [3+int(x)%29 for x in s.split()]

def selfcheck(out):
    torch.set_num_threads(1);os.environ['CUDA_VISIBLE_DEVICES']=''
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    atomic(out/'PROTOCOL.json',dict(mode='synthetic CPU selfcheck',tiny_bert_layers=2,real_data_loaded=False,real_model_loaded=False,default_training=default_config()))
    def status(v):atomic(out/'STATUS.json',dict(status='running',phase=v.get('phase','selfcheck'),completed_units=0,total_units=1,updated_at=now(),test_accessed=False,device='cpu',gpu_reservations=0,**{k:x for k,x in v.items() if k!='phase'}))
    status(dict(phase='tiny BERT training and exact resume'))
    cfg=default_config();cfg.update(device='cpu',lr=0.,max_epochs=8,patience=5,batch_size=2,eval_batch_size=2,max_length=8,pad_id=0,checkpoint_every_steps=1)
    config=BertConfig(vocab_size=40,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=24,max_position_embeddings=32,num_labels=2,hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)
    factory=lambda:BertForSequenceClassification(config)
    tok=SyntheticTokenizer()
    tr,audit=prepare([(0,0,'1 2 3 4 5 6 7 8 9',0,2),(0,1,'2 3',1,2),(1,0,'4 5 6',1,2),(1,1,'7 8',0,2)],tok,8,'chunk_mean')
    val,_=prepare([(2,0,'2 4 5',0,2),(2,1,'6 7 8',1,2)],tok,8,'chunk_mean')
    ev,_=prepare([(3,0,'3 4',0,2),(3,1,'7 8',1,2)],tok,8,'chunk_mean')
    full=train_trajectory(factory,tr,val,ev,out/'uninterrupted',cfg,42,status=status)
    try:train_trajectory(factory,tr,val,ev,out/'resumed',cfg,42,status=status,interrupt_after_steps=1)
    except Paused:pass
    else:raise AssertionError('Synthetic interruption not exercised')
    checkpoint=torch.load(out/'resumed/resume.pt',map_location='cpu',weights_only=False)
    assert checkpoint['global_step']==1 and checkpoint['cursor']==2
    resumed=train_trajectory(factory,tr,val,ev,out/'resumed',cfg,42,resume=True,status=status)
    a=torch.load(out/'uninterrupted/best.pt',map_location='cpu',weights_only=True);b=torch.load(out/'resumed/best.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(a[k],b[k]) for k in a)
    # lr=0 gives ties and forces the genuine strict-improvement early-stop path.
    assert full['early_stopped'] and full['epochs_completed']==6 and full['best_epoch']==1
    assert full['top5_epochs']==[1,2,3,4,5]
    avg=torch.load(out/'resumed/top5_avg_fp64.pt',map_location='cpu',weights_only=True)
    assert all(v.dtype==torch.float64 for v in avg.values() if torch.is_floating_point(v))
    assert all(torch.allclose(avg[k],a[k].double(),atol=1e-15,rtol=1e-15) for k in avg if torch.is_floating_point(avg[k]))
    for variant in ['best','top5_avg']:
        assert (out/'uninterrupted'/variant/'OOF.jsonl').read_bytes()==(out/'resumed'/variant/'OOF.jsonl').read_bytes()
    # Nonzero learning rate and dropout exercise optimizer/scheduler/RNG restore.
    cfg2=dict(cfg,lr=1e-3,max_epochs=5,patience=10)
    train_trajectory(factory,tr,val,ev,out/'learning_full',cfg2,43,status=status)
    try:train_trajectory(factory,tr,val,ev,out/'learning_resumed',cfg2,43,status=status,interrupt_after_steps=3)
    except Paused:pass
    train_trajectory(factory,tr,val,ev,out/'learning_resumed',cfg2,43,resume=True,status=status)
    a=torch.load(out/'learning_full/epochs/epoch05.pt',map_location='cpu',weights_only=True);b=torch.load(out/'learning_resumed/epochs/epoch05.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(a[k],b[k]) for k in a)
    assert not (out/'learning_full/resume.pt').exists()
    for name in ['best','top5_avg']:
        assert (out/'learning_full'/name/'OOF.jsonl').read_bytes()==(out/'learning_resumed'/name/'OOF.jsonl').read_bytes()
    # Assemble two heldout folds; ensure coverage and standard metric recompute.
    rows=[json.loads(l) for l in (out/'resumed/best/OOF.jsonl').read_text().splitlines()]
    rows2=[dict(r,doc_idx=4) for r in rows];write_rows(out/'OOF.jsonl',rows+rows2);m=score_rows(rows+rows2);assert m['total_docs']==2 and m['total_sents']==4
    # Length policy independently checks no tokens lost and explicit truncation.
    chunks=chunk_tokens(list(range(17)),8,'chunk_mean',1,2);assert [i for c in chunks for i in c[1:-1]]==list(range(17))
    trunc,ta=prepare([(9,0,' '.join(map(str,range(17))),1,1)],tok,8,'truncate');assert ta['dropped_tokens']==11 and ta['truncated_sentences']==1
    # Real signal handler, lease deadline and safe checkpoint behavior.
    handler(signal.SIGUSR1,None)
    try:train_trajectory(factory,tr,val,ev,out/'signal',cfg,44,status=status)
    except Paused:assert (out/'signal/resume.pt').is_file()
    else:raise AssertionError('Signal stop failed')
    STOP.update(requested=False,reason=None)
    atomic(out/'LEASE.json',dict(continuous_end=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=1)).isoformat()))
    assert should_stop(dict(cfg,lease_file=str(out/'LEASE.json')));STOP.update(requested=False,reason=None)
    receipt=dict(status='PASS',time=now(),device='cpu',tiny_bert=dict(layers=2,hidden_size=16),checks=dict(training=True,early_stop=True,tie_prefers_earlier_epoch=True,best=True,top5_fp64=True,nonzero_lr_exact_resume=True,optimizer_scheduler_rng_restore=True,oof_merge=True,metrics=True,lossless_chunking=True,explicit_truncation=True,signal_checkpoint=True,lease_deadline=True,sealed_hashes=True),epochs_for_early_stop=full['epochs_completed'],best_epoch=full['best_epoch'],top5_epochs=full['top5_epochs'],length_audit=audit,synthetic_metrics=m,test_accessed=False,real_model_loaded=False)
    atomic(out/'SELFCHECK.json',receipt);seal(out,{str(Path(__file__).resolve()):sha256_file(__file__)})
    atomic(out/'STATUS.json',dict(status='completed',phase='M0 CPU selfcheck passed',completed_units=1,total_units=1,updated_at=now(),test_accessed=False,device='cpu',gpu_reservations=0))
    atomic(out/'EXIT.json',dict(returncode=0,ended_at=now(),pid=os.getpid()));print(json.dumps(receipt))

def default_config():
    return dict(lr=2e-5,weight_decay=.01,max_epochs=15,patience=5,warmup_ratio=.1,optimizer='AdamW',schedule='linear',max_grad_norm=1.,precision='fp32',batch_size=16,eval_batch_size=32,gradient_accumulation=1,chunk_microbatch=32,max_length=256,long_sentence_policy='chunk_mean',preprocessing='raw',class_weight='none',device='cpu',pad_id=0,checkpoint_every_steps=50,lease_file=None,lease_save_margin_seconds=180,top5='validation macro_f1 descending; ties earlier; FP64 equally weighted',best='strict validation macro_f1 improvement; ties earlier')

def main():
    p=argparse.ArgumentParser();p.add_argument('--selfcheck',action='store_true');p.add_argument('--benchmark',choices=BENCHMARKS);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--model-dir',type=Path);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--train-path',type=Path);p.add_argument('--resume',action='store_true')
    defaults=default_config()
    for k in ['lr','weight_decay','max_epochs','patience','batch_size','eval_batch_size','gradient_accumulation','chunk_microbatch','max_length','checkpoint_every_steps','lease_save_margin_seconds']:
        p.add_argument('--'+k.replace('_','-'),type=type(defaults[k]),default=defaults[k])
    p.add_argument('--long-sentence-policy',choices=['chunk_mean','truncate'],default='chunk_mean');p.add_argument('--class-weight',choices=['none','balanced'],default='none');p.add_argument('--precision',choices=['fp32','bf16','fp16'],default='fp32');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--lease-file',type=Path)
    p.add_argument('--preprocessing', choices=PREPROCESSING_MODES, default='raw')
    a=p.parse_args()
    signal.signal(signal.SIGTERM,handler);signal.signal(signal.SIGUSR1,handler)
    if a.selfcheck:return selfcheck(a.output_dir)
    if not a.model_dir or not a.benchmark:p.error('--model-dir and --benchmark required for real training')
    if len(a.seeds)!=len(set(a.seeds)):p.error('Seeds must be unique')
    for k in ['max_epochs','patience','batch_size','eval_batch_size','gradient_accumulation','chunk_microbatch','checkpoint_every_steps']:
        if getattr(a,k)<1:p.error(k+' must be positive')
    if a.lr<0 or a.weight_decay<0:p.error('Nonnegative lr/weight_decay required')
    if a.device=='cuda' and not a.lease_file:p.error('CUDA training requires a live verified lease file')
    torch.set_num_threads(2)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);docs=load_train(a.train_path);splits=load_splits();model_dir=a.model_dir.resolve();assert model_dir.is_dir()
    input_hashes={str(Path(a.train_path or DEFAULT_TRAIN).resolve()):sha256_file(a.train_path or DEFAULT_TRAIN),**{str(ROOT/'data/splits'/n):h for n,h in SPLIT_SHA256.items()},**{str(q):sha256_file(q) for q in sorted(model_dir.iterdir()) if q.is_file()},str(Path(__file__).resolve()):sha256_file(__file__),**{str(q):sha256_file(q) for q in (ROOT/'src/aigtd').glob('*.py')}}
    cfg=default_config()
    for k in cfg:
        if hasattr(a,k):cfg[k]=str(getattr(a,k)) if isinstance(getattr(a,k),Path) else getattr(a,k)
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);cfg['pad_id']=tok.pad_token_id
    protocol=dict(config=cfg,benchmark=a.benchmark,seeds=a.seeds,model_dir=str(model_dir),input_hashes=input_hashes,test_accessed=False,cross_domain_selection='Academic validation only; News evaluated only after checkpoints selected',label_mapping=dict(human=0,machine=1),runtime=dict(torch=torch.__version__,numpy=np.__version__),length_policy_explicit=True)
    if (out/'PROTOCOL.json').exists():
        assert a.resume and json.loads((out/'PROTOCOL.json').read_text())==protocol,'Protocol changed'
    else:atomic(out/'PROTOCOL.json',protocol)
    factory=lambda:AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True,num_labels=2)
    jobs=units(a.benchmark,docs,splits);completed=0;total=len(jobs)*len(a.seeds);summary={}
    def status(v):atomic(out/'STATUS.json',dict(status='running',completed_units=completed,total_units=total,updated_at=now(),test_accessed=False,device=cfg['device'],**v))
    try:
        for seed in a.seeds:
            allrows={};fold_metrics={};summary[str(seed)]=[]
            for job in jobs:
                folder=out/f'seed{seed}'/f'fold{job["fold"]}'
                if (folder/'SEALED.json').exists():
                    if not a.resume:raise ValueError('Refuse overwrite of sealed trajectory')
                    verify_seal(folder)
                    r=json.loads((folder/'RESULT.json').read_text())
                else:
                    tr,ta=prepare_split(docs,job['train'],tok,cfg)
                    va,vaa=prepare_split(docs,job['val'],tok,cfg)
                    ev,ea=prepare_split(docs,job['eval'],tok,cfg)
                    atomic(folder/'LENGTHS.json',dict(train=ta,validation=vaa,evaluation=ea));atomic(folder/'FIT_AUDIT.json',dict(train_doc_indices=job['train'],val_doc_indices=job['val'],eval_doc_indices=job['eval'],class_weight_fit='train only',cross_domain_news_labels_used_for_selection=False))
                    r=train_trajectory(factory,tr,va,ev,folder,cfg,seed,resume=a.resume,status=lambda v:status(dict(seed=seed,fold=job['fold'],**v)))
                summary[str(seed)].append(r);completed+=1
                for variant in r['metrics']:
                    rows=[json.loads(l) for l in (folder/variant/'OOF.jsonl').read_text().splitlines()]
                    allrows.setdefault(variant,[]).extend(rows);fold_metrics.setdefault(variant,[]).append(r['metrics'][variant]['evaluation_metrics'])
            aggregated={}
            for variant,rows in allrows.items():
                write_rows(out/f'seed{seed}'/variant/'OOF.jsonl',rows)
                aggregated[variant]=dict(metrics=score_rows(rows),fold_mean_sample_sd=fold_statistics(fold_metrics[variant]))
            atomic(out/f'seed{seed}'/'SUMMARY.json',aggregated)
        seed_metrics={}
        for seed in a.seeds:
            aggregated=json.loads((out/f'seed{seed}'/'SUMMARY.json').read_text())
            for variant,v in aggregated.items():seed_metrics.setdefault(variant,[]).append(v['metrics'])
        atomic(out/'M0_SUMMARY.json',dict(trajectories=summary,seeds=a.seeds,benchmark=a.benchmark,seed_metrics=seed_metrics,seed_mean_sample_sd={k:fold_statistics(v) for k,v in seed_metrics.items()}))
        seal(out,input_hashes);atomic(out/'STATUS.json',dict(status='completed',phase='M0 sealed',completed_units=completed,total_units=total,updated_at=now(),test_accessed=False,device=cfg['device']));atomic(out/'EXIT.json',dict(returncode=0,ended_at=now(),pid=os.getpid()))
    except Paused as e:
        atomic(out/'STATUS.json',dict(status='paused',phase=str(e),completed_units=completed,total_units=total,updated_at=now(),test_accessed=False,device=cfg['device']));atomic(out/'EXIT.json',dict(returncode=75,ended_at=now(),pid=os.getpid(),resume_required=True));return 75
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        if '--output-dir' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--output-dir')+1]);atomic(out/'FAILURE.json',dict(time=now(),traceback=traceback.format_exc()));atomic(out/'STATUS.json',dict(status='failed',phase='exception',completed_units=0,total_units=1,updated_at=now(),device='cpu' if '--selfcheck' in sys.argv else 'unknown',test_accessed=False,gpu_reservations=0));atomic(out/'EXIT.json',dict(returncode=1,ended_at=now(),pid=os.getpid()))
        raise
