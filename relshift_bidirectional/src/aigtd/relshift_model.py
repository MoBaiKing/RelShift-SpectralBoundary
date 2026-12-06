"""Document-isolated RelShift components. Documents are never split across batches.

A document is a list of sentence records with lossless `chunks`. Encoding is
microbatched *within* each document, so changing other docs cannot change padding,
reduction order or the first document's computation graph.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .spectral import (
    BIDIRECTIONAL_BANDS, BIDIRECTIONAL_MODE, SPECTRAL_MODES,
    BidirectionalSpectralDetails, spectral_detail,
)


def intra_doc_supcon_loss(z,labels,temperature=.1):
    """One document only; average over anchors having >=1 nonself positive."""
    if temperature<=0:raise ValueError('Positive temperature required')
    labels=torch.as_tensor(labels,device=z.device)
    if z.ndim!=2 or labels.shape!=(len(z),):raise ValueError('One complete document required')
    n=len(z)
    if n==0:raise ValueError('Empty document')
    eye=torch.eye(n,dtype=torch.bool,device=z.device)
    positives=labels[:,None].eq(labels[None,:]) & ~eye
    counts=positives.sum(1);valid=counts>0
    stats=dict(skipped_anchor_count=int((~valid).sum()),total_anchor_count=n,valid_anchor_count=int(valid.sum()))
    if not valid.any():return z.sum()*0.,stats
    normalized=F.normalize(z.float(),dim=-1)
    sim=normalized@normalized.T/temperature
    logden=torch.logsumexp(sim.masked_fill(eye,-torch.inf),dim=1)
    logp=sim-logden[:,None]
    loss=-(logp.masked_fill(~positives,0.).sum(1)[valid]/counts[valid]).mean()
    return loss,stats


class RelShiftModel(nn.Module):
    def __init__(self,encoder,*,pooling='mean',use_relative_residual=True,detach_doc_mean=False,
                 context_layer='none',use_position=False,use_boundary=True,use_supcon=True,
                 chunk_microbatch=16,pad_id=0,gradient_checkpointing=True,interaction_fusion=False,
                 spectral='none'):
        super().__init__()
        if pooling not in ('mean','cls') or context_layer not in ('none','bigru','transformer'):raise ValueError('Invalid architecture setting')
        if chunk_microbatch<1:raise ValueError('Positive chunk microbatch required')
        if spectral not in SPECTRAL_MODES or (spectral != 'none' and not use_boundary):
            raise ValueError('Spectral details require a boundary head')
        self.encoder=encoder;self.config=encoder.config;d=self.config.hidden_size
        self.pooling=pooling;self.use_relative_residual=use_relative_residual;self.detach_doc_mean=detach_doc_mean
        self.context_layer=context_layer;self.use_position=use_position;self.chunk_microbatch=chunk_microbatch
        self.pad_id=pad_id;self.gradient_checkpointing=gradient_checkpointing
        self.proj_h=nn.Linear(d,d);self.norm=nn.LayerNorm(d)
        if use_relative_residual:
            self.proj_r=nn.Linear(d,d);self.gate=nn.Linear(2*d,d)
            # Optional u=Linear([h;r;h*mu]) residual is a separate frozen ablation.
            # Default is precisely z=LN(g*Proj_h(h)+(1-g)*Proj_r(r)).
            self.interaction=nn.Linear(3*d,d) if interaction_fusion else None
        if context_layer=='bigru':
            if d%2:raise ValueError('BiGRU requires even hidden dimension')
            self.context=nn.GRU(d,d//2,num_layers=1,bidirectional=True,batch_first=True)
        elif context_layer=='transformer':
            heads=next(h for h in (4,2,1) if d%h==0)
            self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,heads,2*d,dropout=.1,batch_first=True),1,enable_nested_tensor=False)
        self.node=nn.Linear(d+int(use_position),2)
        self.boundary=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,2)) if use_boundary else None
        self.contrast=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d)) if use_supcon else None
        self.directional_details = None
        if spectral == BIDIRECTIONAL_MODE:
            self.directional_details = BidirectionalSpectralDetails()
            self.spectral_bands = BIDIRECTIONAL_BANDS
        else:
            self.spectral_bands = ('dct', 'wavelet') if spectral == 'dct_wavelet' else (spectral,)
        self.spectral_boundary_weight = (
            nn.Parameter(torch.zeros(2, d * len(self.spectral_bands))) if spectral != 'none' else None
        )

    def encode_document(self,sentences):
        if not sentences:raise ValueError('Empty document')
        chunks=[c for s in sentences for c in s['chunks']]
        if not chunks or any(not s['chunks'] for s in sentences):raise ValueError('Each sentence must have at least one chunk')
        device=next(self.parameters()).device;vectors=[]
        for start in range(0,len(chunks),self.chunk_microbatch):
            part=chunks[start:start+self.chunk_microbatch];width=max(map(len,part))
            if width>self.config.max_position_embeddings:raise ValueError('Chunk exceeds encoder position capacity')
            x=torch.tensor([c+[self.pad_id]*(width-len(c)) for c in part],device=device)
            mask=torch.tensor([[1]*len(c)+[0]*(width-len(c)) for c in part],device=device)
            def encode(ids,attention):
                h=self.encoder(input_ids=ids,attention_mask=attention).last_hidden_state
                return h[:,0] if self.pooling=='cls' else (h*attention.unsqueeze(-1)).sum(1)/attention.sum(1,keepdim=True)
            v=checkpoint(encode,x,mask,use_reentrant=False,preserve_rng_state=True) if self.training and self.gradient_checkpointing else encode(x,mask)
            vectors.append(v)
        flat=torch.cat(vectors);offset=0;out=[]
        for s in sentences:
            k=len(s['chunks']);out.append(flat[offset:offset+k].mean(0));offset+=k
        return torch.stack(out)

    def forward(self,documents):
        if not documents:raise ValueError('Nonempty batch of complete documents required')
        outputs=[]
        for sentences in documents:
            h=self.encode_document(sentences);mu=h.mean(0,keepdim=True)
            if self.detach_doc_mean:mu=mu.detach()
            r=h-mu
            if self.use_relative_residual:
                g=torch.sigmoid(self.gate(torch.cat((h,r),-1)))
                fused=g*self.proj_h(h)+(1-g)*self.proj_r(r)
                u=self.interaction(torch.cat((h,r,h*mu),-1)) if self.interaction is not None else None
                if u is not None:fused=fused+u
                z=self.norm(fused)
            else:z=self.norm(self.proj_h(h))
            if self.context_layer=='bigru':z=self.context(z.unsqueeze(0))[0].squeeze(0)
            elif self.context_layer=='transformer':z=self.context(z.unsqueeze(0)).squeeze(0)
            node_input=z
            if self.use_position:
                pos=torch.arange(len(z),device=z.device,dtype=z.dtype)/max(len(z)-1,1)
                node_input=torch.cat((z,pos[:,None]),-1)
            edge=None
            if self.boundary is not None:
                a,b=z[:-1],z[1:];edge=self.boundary(torch.cat((a,b,(b-a).abs(),a*b),-1))
                if self.spectral_boundary_weight is not None:
                    # The correction learns from boundary labels. Detach its inputs
                    # to avoid a second spectral gradient path into the encoder.
                    if self.directional_details is not None:
                        bands = self.directional_details(h.detach())
                    else:
                        bands = [spectral_detail(h.detach(), mode) for mode in self.spectral_bands]
                    changes = torch.cat([(band[1:] - band[:-1]).abs() for band in bands], dim=-1)
                    edge = edge + F.linear(changes, self.spectral_boundary_weight)
            outputs.append(dict(node_logits=self.node(node_input),boundary_logits=edge,z=z,contrast_z=self.contrast(z) if self.contrast is not None else z,doc_mean=mu,residual=r))
        return outputs


def joint_loss(outputs,labels,*,lambda_cl=0.,lambda_b=0.,temperature=.1,node_weights=None,boundary_weights=None):
    """Sentence-weighted CE, valid-anchor-weighted SupCon, edge-weighted CE.

    Weights are supplied by the runner, fitted exclusively on training docs.
    """
    if len(outputs)!=len(labels) or not outputs:raise ValueError('Document alignment required')
    device=outputs[0]['node_logits'].device
    ys=[torch.as_tensor(y,device=device,dtype=torch.long) for y in labels]
    node=F.cross_entropy(torch.cat([o['node_logits'].float() for o in outputs]),torch.cat(ys),weight=node_weights)
    zero=node*0.;contrast=zero;valid=0;skipped=0;total=0;edges=[];targets=[]
    for o,y in zip(outputs,ys):
        if len(y)!=len(o['node_logits']):raise ValueError('Sentence alignment required')
        if lambda_cl:
            loss,stats=intra_doc_supcon_loss(o['contrast_z'],y,temperature)
            contrast=contrast+loss*stats['valid_anchor_count'];valid+=stats['valid_anchor_count']
            skipped+=stats['skipped_anchor_count'];total+=stats['total_anchor_count']
        if lambda_b and len(y)>1:
            if o['boundary_logits'] is None:raise ValueError('Boundary loss needs boundary head')
            edges.append(o['boundary_logits'].float());targets.append((y[1:]!=y[:-1]).long())
    cl=contrast/max(valid,1)
    boundary=F.cross_entropy(torch.cat(edges),torch.cat(targets),weight=boundary_weights) if edges else zero
    return node+lambda_cl*cl+lambda_b*boundary,dict(node=node,supcon=cl,boundary=boundary,skipped_anchor_count=skipped,total_anchor_count=total)
