"""Exact binary node/edge decoding; ties select the lexicographically first path.

Returns (labels: list[int], objective: float). No fitted state or dataset IO.
"""
import itertools
import math
import numpy as np


def _validate(nodes, edges, weight, penalty, mixed, cap):
    n=np.asarray(nodes,dtype=np.float64)
    if n.ndim!=2 or n.shape[1]!=2 or len(n)==0 or not np.isfinite(n).all():
        raise ValueError('Finite nonempty (L,2) node log potentials required')
    if mixed and len(n)<2:raise ValueError('Mixed decoding requires L >= 2')
    if cap is not None and (isinstance(cap,bool) or not isinstance(cap,(int,np.integer)) or cap<0):
        raise ValueError('max_switches must be a nonnegative integer')
    if not math.isfinite(weight) or not math.isfinite(penalty):raise ValueError('Finite coefficients required')
    e=None if edges is None else np.asarray(edges,dtype=np.float64)
    if e is not None and (e.shape!=(len(n)-1,2) or not np.isfinite(e).all()):raise ValueError('Finite (L-1,2) boundary potentials required')
    return n,e


def _step(score,n,e,i,prev,y,weight,penalty):
    switch=int(prev!=y)
    return score+float(n[i,y])+(weight*float(e[i-1,switch]) if e is not None else 0.)-penalty*switch


def decode_document_dp(node_log_probs,boundary_log_probs=None,lambda_dp=1.,switch_penalty=0.,require_mixed=True,max_switches=None):
    n,e=_validate(node_log_probs,boundary_log_probs,lambda_dp,switch_penalty,require_mixed,max_switches)
    # Path tuples provide exact lexicographic tie-breaking. State count O(K)
    # (six without cap); tuple copying costs O(L) per layer, adequate for docs.
    states={(y,1<<y,0 if max_switches is not None else None):(float(n[0,y]),(y,)) for y in (0,1)}
    for i in range(1,len(n)):
        nxt={}
        for (prev,mask,k),(score,path) in states.items():
            for y in (0,1):
                switches=None if k is None else k+int(prev!=y)
                if switches is not None and switches>max_switches:continue
                key=(y,mask|(1<<y),switches)
                value=(_step(score,n,e,i,prev,y,lambda_dp,switch_penalty),path+(y,))
                old=nxt.get(key)
                if old is None or value[0]>old[0] or (value[0]==old[0] and value[1]<old[1]):nxt[key]=value
        states=nxt
    candidates=[v for (_,mask,_),v in states.items() if not require_mixed or mask==3]
    if not candidates:raise ValueError('Infeasible decoding constraints')
    score,path=min(candidates,key=lambda v:(-v[0],v[1]))
    return list(path),score


def brute_force_decode(node_log_probs,boundary_log_probs=None,lambda_dp=1.,switch_penalty=0.,require_mixed=True,max_switches=None):
    n,e=_validate(node_log_probs,boundary_log_probs,lambda_dp,switch_penalty,require_mixed,max_switches)
    if len(n)>12:raise ValueError('Brute force restricted to L <= 12')
    best=None
    for path in itertools.product((0,1),repeat=len(n)):
        if require_mixed and len(set(path))<2:continue
        if max_switches is not None and sum(a!=b for a,b in zip(path,path[1:]))>max_switches:continue
        score=float(n[0,path[0]])
        for i in range(1,len(n)):score=_step(score,n,e,i,path[i-1],path[i],lambda_dp,switch_penalty)
        if best is None or score>best[0]:best=(score,path)
    if best is None:raise ValueError('Infeasible decoding constraints')
    return list(best[1]),best[0]


def calibrate_decoder_on_oof(documents,lambda_grid=(0.,.5,1.),penalty_grid=(0.,.5),*,split_role,allowed_validation_doc_ids,require_mixed=True,max_switches=None):
    """Fit validation-only macro-F1, returning grid evidence and a frozen choice.

    Caller must supply explicit allowed validation IDs from its frozen split.
    This prevents silently fitting evaluation/News rows in cross-domain runs.
    """
    from .metrics import compute_metrics
    if split_role!='validation':raise ValueError('Calibration requires validation-side OOF')
    allowed=set(allowed_validation_doc_ids)
    if not documents or len({d['doc_idx'] for d in documents})!=len(documents):raise ValueError('Unique nonempty validation documents required')
    if {d['doc_idx'] for d in documents}!=allowed:raise ValueError('OOF coverage differs from frozen validation IDs')
    trials=[]
    for weight in sorted(set(lambda_grid)):
        for penalty in sorted(set(penalty_grid)):
            preds=[decode_document_dp(d['node_log_probs'],d.get('boundary_log_probs'),weight,penalty,require_mixed,max_switches)[0] for d in documents]
            metrics=compute_metrics([d['labels'] for d in documents],preds)
            trials.append(dict(lambda_dp=weight,switch_penalty=penalty,macro_f1=metrics['macro_f1']))
    if not trials:raise ValueError('Empty calibration grid')
    return dict(best=min(trials,key=lambda r:(-r['macro_f1'],r['lambda_dp'],r['switch_penalty'])),trials=trials,fit_split='validation',fit_doc_ids=sorted(allowed),test_accessed=False)
