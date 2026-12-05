#!/usr/bin/env python3
"""RelShift M1--M4: complete-document optimization, validation and sealed OOF.

Training objective averages the joint loss of each complete document, so gradient
accumulation/microbatch choices do not change document weighting. Early stopping
uses raw node validation Macro-F1; decoder settings are frozen before a run.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,datetime,json,math,signal,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer,BertConfig,BertModel,get_linear_schedule_with_warmup
from aigtd.data import load_train,DEFAULT_TRAIN,sha256_file
from aigtd.experiment import *
from aigtd.relshift_model import RelShiftModel,joint_loss
from aigtd.dp_decoder import decode_document_dp
from aigtd.preprocessing import PREPROCESSING_MODES
from aigtd.spectral import SPECTRAL_MODES
from run_m0_bert_sentence import (seed_all,atomic_torch,rng_state,restore_rng,amp_context,
    average_top5,should_stop,Paused,STOP,handler,prepare,prepare_split,SyntheticTokenizer,default_config as m0_config)


def default_config(variant='M1'):
    cfg=m0_config();cfg.update(variant=variant,batch_size=1,eval_batch_size=1,chunk_microbatch=16,
        use_relative_residual=True,detach_doc_mean=False,context_layer='none',pooling='mean',
        use_position=False,interaction_fusion=False,gradient_checkpointing=True,
        lambda_cl=0. if variant=='M1' else .1,lambda_b=1. if variant in ('M3','M4') else 0.,
        decode_mode='joint_dp' if variant=='M4' else 'argmax',lambda_dp=1.,switch_penalty=0.,
        temperature=.1,boundary_class_weight='none',training_reduction='mean of complete-document joint losses',
        selection_metric='raw node validation macro_f1; strict improvement',
        spectral='none', spectral_placement='boundary_logits', best_only=False)
    return cfg


def prepare_documents(docs,indices,tok,cfg):
    rows,audit=prepare_split(docs,indices,tok,cfg)
    grouped={}
    for r in rows:grouped.setdefault(r['doc_idx'],[]).append(r)
    result=list(grouped.values())
    for doc in result:
        assert [r['sent_idx'] for r in doc]==list(range(len(doc)))
        assert len(doc)==len(docs[doc[0]['doc_idx']]['sentences'])
    return result,audit


def make_model(encoder,cfg):
    return RelShiftModel(encoder,**{k:cfg[k] for k in ('pooling','use_relative_residual','detach_doc_mean','context_layer','use_position','chunk_microbatch','pad_id','gradient_checkpointing','interaction_fusion')},
        use_boundary=cfg['lambda_b']>0 or cfg['decode_mode'].startswith('joint_dp'),use_supcon=cfg['lambda_cl']>0,
        spectral=cfg.get('spectral', 'none'))


def training_weights(documents,cfg,device):
    def balanced(values,mode):
        if mode=='none':return None
        counts=np.bincount(values,minlength=2)
        if (counts==0).any():raise ValueError('Balanced weights require both training classes')
        return torch.tensor(len(values)/(2*counts),dtype=torch.float32,device=device)
    nodes=[r['label'] for d in documents for r in d]
    edges=[int(a['label']!=b['label']) for d in documents for a,b in zip(d,d[1:])]
    return balanced(nodes,cfg['class_weight']),balanced(edges,cfg['boundary_class_weight'])


def decode(logits,edges,cfg,mode=None):
    mode=mode or cfg['decode_mode']
    if mode=='argmax':return logits.argmax(-1).tolist()
    if mode.startswith('joint_dp') and edges is None:raise ValueError('Joint DP requires a boundary head')
    return decode_document_dp(logits.double().log_softmax(-1).cpu().numpy(),
        None if mode=='node_mixed_dp' else edges.double().log_softmax(-1).cpu().numpy(),
        cfg['lambda_dp'],cfg['switch_penalty'],True,1 if mode=='joint_dp_k1' else None)[0]


def evaluate(model,documents,cfg,device,selection=False):
    model.eval();rows=[];loss_sum=0.;n=0
    with torch.no_grad():
        for doc in documents:
            with amp_context(device,cfg['precision']):o=model([doc])[0]
            logits=o['node_logits'].float();edge=o['boundary_logits']
            if edge is not None:edge=edge.float()
            labels=torch.tensor([r['label'] for r in doc],device=device)
            loss_sum+=torch.nn.functional.cross_entropy(logits,labels,reduction='sum').item();n+=len(doc)
            pred=decode(logits,edge,cfg,'argmax' if selection else None)
            probs=logits.softmax(-1).cpu().tolist();lg=logits.cpu().tolist()
            ep=None if edge is None else edge.softmax(-1).cpu().tolist();el=None if edge is None else edge.cpu().tolist()
            for i,r in enumerate(doc):
                rows.append(dict(doc_idx=r['doc_idx'],sent_idx=r['sent_idx'],label=r['label'],prediction=pred[i],node_logits=lg[i],node_probs=probs[i],boundary_logits=None if i==0 or el is None else el[i-1],boundary_probs=None if i==0 or ep is None else ep[i-1],boundary_alignment='incoming edge (i-1,i); null at i=0',decode_mode='argmax' if selection else cfg['decode_mode']))
    return loss_sum/n,score_rows(rows),rows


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
    node_weights,boundary_weights=training_weights(train,cfg,device)
    history=[];best=-float('inf');best_epoch=0;bad=0;epoch=1;cursor=0;order=None;loss_sum=0.;seen=0;global_step=0;elapsed_epoch=0.
    ckpt=out/'resume.pt';cfg_hash=digest(cfg)
    best_only = cfg.get('best_only', False)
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
            group=order[cursor:end];normalizer=len(group)
            optimizer.zero_grad(set_to_none=True)
            group_loss=0.
            # One complete document per graph; aggregate at optimizer boundary.
            for index in group:
                doc=train[index]
                with amp_context(device,cfg['precision']):
                    outputs=model([doc])
                    loss,parts=joint_loss(outputs,[[r['label'] for r in doc]],lambda_cl=cfg['lambda_cl'],lambda_b=cfg['lambda_b'],temperature=cfg['temperature'],node_weights=node_weights,boundary_weights=boundary_weights)
                    loss=loss/normalizer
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
        val_loss,metrics,_=evaluate(model,val,cfg,device,selection=True)
        row=dict(epoch=epoch,train_loss=loss_sum/max(seen,1),val_loss=val_loss,**{k:metrics[k] for k in ['macro_f1','accuracy','f1_human','f1_machine']},epoch_seconds=elapsed_epoch+time.monotonic()-begin,global_step=global_step)
        history.append(row);atomic(out/'HISTORY.json',history)
        if not best_only:
            epoch_file=out/'epochs'/f'epoch{epoch:02d}.pt';atomic_torch(epoch_file,{k:v.detach().cpu() for k,v in model.state_dict().items()})
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];best_epoch=epoch;bad=0;atomic_torch(out/'best.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        else:bad+=1
        # Keep Top-5 source epochs by (-Macro-F1, epoch), not last 5 epochs.
        if not best_only:
            top=sorted(history,key=lambda h:(-h['macro_f1'],h['epoch']))[:5]
            keep={h['epoch'] for h in top}
            for q in (out/'epochs').glob('epoch*.pt'):
                if int(q.stem[5:]) not in keep:q.unlink()
        epoch+=1;cursor=0;order=None;loss_sum=0.;seen=0;elapsed_epoch=0.;checkpoint(0.)
    best_state=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(best_state)
    result=dict(seed=seed,best_epoch=best_epoch,epochs_completed=len(history),early_stopped=bad>=cfg['patience'],bad_epochs=bad,top5_epochs=[],metrics={})
    for name in ('best',) if best_only else ('best', 'top5_avg'):
        if name=='top5_avg':
            if len(history)<5:continue
            top=sorted(history,key=lambda h:(-h['macro_f1'],h['epoch']))[:5];result['top5_epochs']=[h['epoch'] for h in top]
            avg=average_top5([out/'epochs'/f'epoch{h["epoch"]:02d}.pt' for h in top]);atomic_torch(out/'top5_avg_fp64.pt',avg);model.load_state_dict(avg)
        # In cross-domain experiments, source validation determines all selection.
        vl,vm,_=evaluate(model,val,cfg,device,selection=True);loss,metrics,rows=evaluate(model,ev,cfg,device)
        write_rows(out/name/'OOF.jsonl',rows);result['metrics'][name]=dict(validation_metrics=vm,evaluation_metrics=metrics,val_loss=vl,eval_loss=loss)
    atomic(out/'RESULT.json',result)
    ckpt.unlink(missing_ok=True) # Completed trajectory needs no optimizer recovery payload.
    seal(out,{})
    return result


def selfcheck(out):
    os.environ['CUDA_VISIBLE_DEVICES']='';torch.set_num_threads(1)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def doc(idx,labels):
        rows=[(idx,i,'1 2 3 4 5 6 7 8 9' if i==0 else f'{i+1} 5 6',y,len(labels)) for i,y in enumerate(labels)]
        return prepare(rows,SyntheticTokenizer(),8,'chunk_mean')[0]
    tr=[doc(0,[0,1,1]),doc(1,[1,0,0]),doc(2,[0,1])];va=[doc(3,[0,1,0])]
    bc=BertConfig(vocab_size=40,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=24,max_position_embeddings=32,hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)
    checks={}
    for variant in ('M1','M2','M3','M4'):
        cfg=default_config(variant);cfg.update(max_length=8,lr=1e-3,max_epochs=5,patience=10,checkpoint_every_steps=1,batch_size=2,chunk_microbatch=2)
        factory=lambda:make_model(BertModel(bc),cfg)
        root=out/variant
        train_trajectory(factory,tr,va,va,root/'full',cfg,42)
        try:train_trajectory(factory,tr,va,va,root/'resume',cfg,42,interrupt_after_steps=2)
        except Paused:pass
        else:raise AssertionError('Interruption not exercised')
        ck=torch.load(root/'resume/resume.pt',weights_only=False);assert ck['global_step']==2
        train_trajectory(factory,tr,va,va,root/'resume',cfg,42,resume=True)
        for ep in range(1,6):
            a=torch.load(root/f'full/epochs/epoch{ep:02d}.pt',weights_only=True)
            b=torch.load(root/f'resume/epochs/epoch{ep:02d}.pt',weights_only=True)
            assert all(torch.equal(a[k],b[k]) for k in a),(variant,ep)
        for name in ('best','top5_avg'):
            assert (root/'full'/name/'OOF.jsonl').read_bytes()==(root/'resume'/name/'OOF.jsonl').read_bytes()
        assert not (root/'full/resume.pt').exists();assert not (root/'resume/resume.pt').exists()
        assert verify_seal(root/'full') and verify_seal(root/'resume')
        avg=torch.load(root/'full/top5_avg_fp64.pt',weights_only=True)
        assert all(t.dtype==torch.float64 for t in avg.values() if t.is_floating_point())
        checks[variant]=dict(exact_resume=True,oof_identical=True,top5_fp64=True,sealed=True)
    # Strict improvement, SIGUSR1 and lease protections exercise the same runner.
    cfg=default_config('M4');cfg.update(max_length=8,lr=0.,max_epochs=8,patience=5)
    factory=lambda:make_model(BertModel(bc),cfg)
    r=train_trajectory(factory,tr,va,va,out/'early_stop',cfg,43)
    assert r['epochs_completed']==6 and r['early_stopped'] and r['best_epoch']==1
    handler(signal.SIGUSR1,None)
    try:train_trajectory(factory,tr,va,va,out/'signal',cfg,44)
    except Paused:assert (out/'signal/resume.pt').exists()
    else:raise AssertionError('Signal ignored')
    STOP.update(requested=False,reason=None)
    atomic(out/'LEASE.json',dict(continuous_end=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=1)).isoformat()))
    assert should_stop(dict(cfg,lease_file=str(out/'LEASE.json')));STOP.update(requested=False,reason=None)
    for mode in ('argmax','node_mixed_dp','joint_dp','joint_dp_k1'):
        evaluate(factory(),va,dict(cfg,decode_mode=mode),torch.device('cpu'))
    receipt=dict(status='PASS',device='cpu',tiny_bert_layers=2,variants=checks,early_stop=True,signal_checkpoint=True,lease_deadline=True,all_decode_modes=True,test_accessed=False,real_data_loaded=False,real_model_loaded=False)
    atomic(out/'SELFCHECK.json',receipt);seal(out,{})
    atomic(out/'STATUS.json',dict(status='completed',phase='RelShift CPU selfcheck passed',completed_units=4,total_units=4,updated_at=now(),device='cpu',test_accessed=False))
    atomic(out/'EXIT.json',dict(returncode=0,pid=os.getpid(),ended_at=now()));print(json.dumps(receipt))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selfcheck',action='store_true');p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--benchmark',choices=BENCHMARKS);p.add_argument('--model-dir',type=Path);p.add_argument('--train-path',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--resume',action='store_true')
    p.add_argument('--variant',choices=['M1','M2','M3','M4'],default='M1')
    defaults=default_config()
    for k in ['lr','weight_decay','max_epochs','patience','batch_size','eval_batch_size','gradient_accumulation','chunk_microbatch','max_length','checkpoint_every_steps','lease_save_margin_seconds','lambda_cl','lambda_b','lambda_dp','switch_penalty','temperature']:
        p.add_argument('--'+k.replace('_','-'),type=type(defaults[k]),default=None)
    p.add_argument('--no-relative-residual',action='store_true');p.add_argument('--detach-doc-mean',action='store_true')
    p.add_argument('--use-position',action='store_true');p.add_argument('--interaction-fusion',action='store_true')
    p.add_argument('--no-gradient-checkpointing',action='store_true')
    p.add_argument('--pooling',choices=['mean','cls'],default='mean');p.add_argument('--context-layer',choices=['none','bigru','transformer'],default='none')
    p.add_argument('--decode-mode',choices=['argmax','node_mixed_dp','joint_dp','joint_dp_k1'])
    p.add_argument('--long-sentence-policy',choices=['chunk_mean','truncate'],default='chunk_mean')
    p.add_argument('--preprocessing', choices=PREPROCESSING_MODES, default='raw')
    p.add_argument('--spectral', choices=SPECTRAL_MODES, default='none')
    p.add_argument('--best-only', action='store_true')
    p.add_argument('--class-weight',choices=['none','balanced'],default='none');p.add_argument('--boundary-class-weight',choices=['none','balanced'],default='none')
    p.add_argument('--precision',choices=['fp32','bf16','fp16'],default='fp32');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--lease-file',type=Path)
    a=p.parse_args();signal.signal(signal.SIGTERM,handler);signal.signal(signal.SIGUSR1,handler)
    if a.selfcheck:return selfcheck(a.output_dir)
    if not a.benchmark or not a.model_dir:p.error('--benchmark and --model-dir required')
    if len(a.seeds)!=len(set(a.seeds)):p.error('Unique seeds required')
    if a.device=='cuda' and not a.lease_file:p.error('CUDA requires a live verified lease file')
    cfg=default_config(a.variant)
    for k in cfg:
        if hasattr(a,k) and getattr(a,k) is not None:
            v=getattr(a,k);cfg[k]=str(v) if isinstance(v,Path) else v
    cfg.update(use_relative_residual=not a.no_relative_residual,gradient_checkpointing=not a.no_gradient_checkpointing)
    for k in ['max_epochs','patience','batch_size','gradient_accumulation','chunk_microbatch','checkpoint_every_steps','temperature']:
        if cfg[k]<=0:p.error(k+' must be positive')
    if min(cfg['lr'],cfg['weight_decay'],cfg['lambda_cl'],cfg['lambda_b'])<0:p.error('Loss coefficients/lr/weight decay must be nonnegative')
    if a.benchmark=='cross_domain_acad2news' and cfg['decode_mode']=='joint_dp_k1':p.error('K=1 is a News-only ablation, not cross-domain selection')
    torch.set_num_threads(2);out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    docs=load_train(a.train_path);splits=load_splits();model_dir=a.model_dir.resolve()
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);cfg['pad_id']=tok.pad_token_id
    input_hashes={str(Path(a.train_path or DEFAULT_TRAIN).resolve()):sha256_file(a.train_path or DEFAULT_TRAIN),**{str(ROOT/'data/splits'/n):h for n,h in SPLIT_SHA256.items()},**{str(q):sha256_file(q) for q in sorted(model_dir.iterdir()) if q.is_file()},str(Path(__file__).resolve()):sha256_file(__file__),str(Path(__file__).with_name('run_m0_bert_sentence.py')):sha256_file(Path(__file__).with_name('run_m0_bert_sentence.py')),**{str(q):sha256_file(q) for q in (ROOT/'src/aigtd').glob('*.py')}}
    protocol=dict(config=cfg,benchmark=a.benchmark,seeds=a.seeds,input_hashes=input_hashes,test_accessed=False,selection='raw node validation Macro-F1; Academic validation only for cross-domain',label_mapping=dict(human=0,machine=1),runtime=dict(torch=torch.__version__,numpy=np.__version__),decoder_calibration='not performed; CLI values frozen before training',interaction_fusion='optional additive u residual; default exact gated h/r formula')
    if (out/'PROTOCOL.json').exists():
        assert a.resume and json.loads((out/'PROTOCOL.json').read_text())==protocol,'Protocol changed'
    else:atomic(out/'PROTOCOL.json',protocol)
    factory=lambda:make_model(AutoModel.from_pretrained(model_dir,local_files_only=True),cfg)
    jobs=units(a.benchmark,docs,splits);completed=0;total=len(jobs)*len(a.seeds);summary={}
    def status(v):atomic(out/'STATUS.json',dict(status='running',completed_units=completed,total_units=total,updated_at=now(),test_accessed=False,device=cfg['device'],**v))
    try:
        for seed in a.seeds:
            allrows={};fold_metrics={};summary[str(seed)]=[]
            for job in jobs:
                folder=out/f'seed{seed}'/f'fold{job["fold"]}'
                if (folder/'SEALED.json').exists():
                    if not a.resume:raise ValueError('Refuse overwrite of sealed trajectory')
                    verify_seal(folder);r=json.loads((folder/'RESULT.json').read_text())
                else:
                    tr,ta=prepare_documents(docs,job['train'],tok,cfg);va,vaa=prepare_documents(docs,job['val'],tok,cfg);ev,ea=prepare_documents(docs,job['eval'],tok,cfg)
                    atomic(folder/'LENGTHS.json',dict(train=ta,validation=vaa,evaluation=ea))
                    atomic(folder/'FIT_AUDIT.json',dict(train_doc_indices=job['train'],val_doc_indices=job['val'],eval_doc_indices=job['eval'],class_weight_fit='train only; nodes and adjacent boundaries',cross_domain_news_labels_used_for_selection=False,complete_document_batches=True))
                    r=train_trajectory(factory,tr,va,ev,folder,cfg,seed,resume=a.resume,status=lambda v:status(dict(seed=seed,fold=job['fold'],**v)))
                summary[str(seed)].append(r);completed+=1
                for name in r['metrics']:
                    rows=[json.loads(l) for l in (folder/name/'OOF.jsonl').read_text().splitlines()]
                    allrows.setdefault(name,[]).extend(rows);fold_metrics.setdefault(name,[]).append(r['metrics'][name]['evaluation_metrics'])
            aggregate={}
            for name,rows in allrows.items():
                write_rows(out/f'seed{seed}'/name/'OOF.jsonl',rows)
                aggregate[name]=dict(metrics=score_rows(rows),fold_mean_sample_sd=fold_statistics(fold_metrics[name]))
            atomic(out/f'seed{seed}'/'SUMMARY.json',aggregate)
        seed_metrics={}
        for seed in a.seeds:
            for name,v in json.loads((out/f'seed{seed}'/'SUMMARY.json').read_text()).items():seed_metrics.setdefault(name,[]).append(v['metrics'])
        atomic(out/'RELSHIFT_SUMMARY.json',dict(trajectories=summary,seeds=a.seeds,benchmark=a.benchmark,seed_metrics=seed_metrics,seed_mean_sample_sd={k:fold_statistics(v) for k,v in seed_metrics.items()}))
        seal(out,input_hashes);atomic(out/'STATUS.json',dict(status='completed',phase='RelShift sealed',completed_units=completed,total_units=total,updated_at=now(),device=cfg['device'],test_accessed=False));atomic(out/'EXIT.json',dict(returncode=0,ended_at=now(),pid=os.getpid()))
    except Paused as e:
        atomic(out/'STATUS.json',dict(status='paused',phase=str(e),completed_units=completed,total_units=total,updated_at=now(),device=cfg['device'],test_accessed=False));atomic(out/'EXIT.json',dict(returncode=75,ended_at=now(),pid=os.getpid(),resume_required=True));return 75
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        if '--output-dir' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--output-dir')+1]);atomic(out/'FAILURE.json',dict(time=now(),traceback=traceback.format_exc()));atomic(out/'STATUS.json',dict(status='failed',phase='exception',updated_at=now(),test_accessed=False));atomic(out/'EXIT.json',dict(returncode=1,pid=os.getpid(),ended_at=now()))
        raise
