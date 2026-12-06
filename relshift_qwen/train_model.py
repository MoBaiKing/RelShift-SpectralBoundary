"""Fit RelShift (RoBERTa-large + frozen Qwen2.5-1.5B likelihood branch) on visible sentences.

Ablation package: `--ablation` removes exactly one component of the full model
(ABLATIONS below); `none` is the full model.

One model is trained on every train sentence of both domains. Each visible sentence
carries K frozen-LM statistics from qwen_features.py for its view; LMFusion adds
them to the sentence state before the node and boundary heads.

A batch element is an original document. Its mean and contrastive anchors use all
visible sentences. Edges and both directional transforms stop at coordinate gaps.
Checkpoint selection uses sentence Macro-F1 on the validation targets whose text
does not occur among training sentences (about 27% of validation targets repeat a
training sentence verbatim, nearly always with the same label). Metrics on all
validation targets are recorded alongside under `full`.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SNAPSHOT = PROJECT / 'relshift_bidirectional'
sys.path.insert(0, str(SNAPSHOT / 'scripts'))
import run_relshift as legacy
from run_m0_bert_sentence import (
    Paused, STOP, amp_context, atomic_torch, chunk_tokens, handler,
    restore_rng, rng_state, seed_all, should_stop,
)
from aigtd.data import TRAIN_SHA256, sha256_file
from aigtd.experiment import atomic, digest, now
from split_data import MANIFEST_SHA256, read_frozen_split, train_duplicate_keys
from lm_fusion import LMFusion
from qwen_features import FEATURE_NAMES, QWEN_REVISION, QWEN_WEIGHTS_SHA256, view_keys
from aigtd.preprocessing import preprocess_sentence
from aigtd.relshift_model import intra_doc_supcon_loss
from aigtd.spectral import BIDIRECTIONAL_MODE
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


SEED = 42
BACKBONE = 'FacebookAI/roberta-large'
WEIGHTS_SHA256 = '047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38'


ARMS = ('all',)
LM_FUSION_WIDTH = 256
# Each ablation removes one component; everything else equals the full model.
ABLATIONS = {
    'none': 'full model',
    'no_qwen': 'no frozen Qwen likelihood branch (RoBERTa RelShift only)',
    'no_lm_centering': 'Qwen branch uses standardized statistics x only, without x - document mean(x)',
    'no_spectral': 'no bidirectional DCT/Haar boundary correction',
    'no_supcon': 'no intra-document supervised contrastive loss (lambda_cl = 0)',
    'no_relative_residual': 'z = LN(Proj_h(h)) without the document relative residual and gate',
}


def config(arm, device, lease_file, ablation='none'):
    if ablation not in ABLATIONS:
        raise ValueError(f'Unknown ablation {ablation}')
    if arm not in ARMS:
        raise ValueError('This experiment trains one model on both domains')
    cfg = legacy.default_config('M3')
    cfg.update(arm=arm, device=str(device), lease_file=str(lease_file.resolve()) if lease_file else None,
               backbone=BACKBONE, backbone_sha256=WEIGHTS_SHA256, pad_id=1, cls_id=0, sep_id=2,
               spectral=BIDIRECTIONAL_MODE, preprocessing='delexicalized', lambda_b=.5, lambda_cl=.1,
               boundary_class_weight='balanced', batch_size=2, gradient_accumulation=1,
               max_epochs=30, patience=8, checkpoint_every_steps=1000, best_only=True, top5=None,
               tf32_matmul=True,
               # Execution only (audit/memory_benchmark.json): same math, about 35% faster per step.
               gradient_checkpointing=False, chunk_microbatch=128,
               lm_branch=dict(model='Qwen/Qwen2.5-1.5B-Instruct', revision=QWEN_REVISION,
                              weights_sha256=QWEN_WEIGHTS_SHA256, frozen=True, features=list(FEATURE_NAMES),
                              context='visible sentences of the same view before the scored sentence',
                              fusion='z + sigmoid(W[z;p]) * MLP([x; x - doc mean(x)]), last MLP layer zero-init',
                              fusion_width=LM_FUSION_WIDTH, standardization='mean/std over train-view fit sentences'),
               optimizer='AdamW; weight decay on matrices only (no decay on biases and LayerNorm)',
               training_reduction='mean of original-document joint losses on eligible train sentences',
               selection_targets='validation targets whose lowercased, whitespace-normalized text is absent from train sentences',
               selection_metric='argmax macro-F1 on selection_targets; strict improvement')
    cfg['lm_branch']['document_centering'] = True
    cfg['ablation'] = ablation
    if ablation == 'no_qwen':
        cfg['lm_branch'] = None
    elif ablation == 'no_lm_centering':
        cfg['lm_branch']['document_centering'] = False
    elif ablation == 'no_spectral':
        cfg['spectral'] = 'none'
    elif ablation == 'no_supcon':
        cfg['lambda_cl'] = 0.
    elif ablation == 'no_relative_residual':
        cfg['use_relative_residual'] = False
    return cfg


def configure_matmul(cfg):
    """FP32 storage and accumulation; TF32 tensor cores for matmul/conv on Ampere."""
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul'))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_matmul'))


def optimizer_groups(model, weight_decay):
    decay, plain = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else plain).append(parameter)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=plain, weight_decay=0.)]


def build_model(cfg, model_dir, lm_train_features=None):
    architecture = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    if (cfg['backbone'] != BACKBONE or architecture.model_type != 'roberta' or
            architecture.hidden_size != 1024 or architecture.num_hidden_layers != 24 or
            architecture.num_attention_heads != 16 or architecture.pad_token_id != cfg['pad_id']):
        raise ValueError('Expected the frozen 24-layer RoBERTa-large encoder')
    encoder = AutoModel.from_pretrained(model_dir, local_files_only=True, add_pooling_layer=False)
    return attach_lm_fusion(legacy.make_model(encoder, cfg), cfg, lm_train_features)


def attach_lm_fusion(model, cfg, lm_train_features=None):
    branch = cfg['lm_branch']
    model.lm_fusion = None if branch is None else LMFusion(
        len(branch['features']), model.config.hidden_size, branch['fusion_width'], branch['document_centering'])
    if model.lm_fusion is not None and lm_train_features is not None:
        model.lm_fusion.set_statistics(lm_train_features)
    return model


def load_lm_features(path, expected_view, expected_keys):
    """Read one qwen_features.py output and return {(doc, sent): list[float]}."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload['view'] != expected_view or payload['split_sha256'] != MANIFEST_SHA256
            or tuple(payload['feature_names']) != FEATURE_NAMES or payload['labels_read'] is not False
            or payload['model']['weights_sha256'] != QWEN_WEIGHTS_SHA256):
        raise ValueError(f'Unexpected Qwen feature file: {path}')
    keys = [tuple(k) for k in payload['keys'].tolist()]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys):
        raise ValueError(f'Qwen features do not cover exactly the {expected_view} view')
    return dict(zip(keys, payload['features'].tolist()))


def prepare_documents(rows, tokenizer, cfg):
    """Tokenize observable {doc_idx, sent_idx, text, is_target?} rows. Never needs gold."""
    groups = defaultdict(list)
    ordered = sorted(rows, key=lambda row: (row['doc_idx'], row['sent_idx']))
    for start in range(0, len(ordered), 512):
        batch = ordered[start:start + 512]
        texts = [preprocess_sentence(row['text'], cfg['preprocessing']) for row in batch]
        token_ids = tokenizer(texts, add_special_tokens=False, truncation=False,
                              return_attention_mask=False, return_token_type_ids=False)['input_ids']
        for row, ids in zip(batch, token_ids, strict=True):
            doc_idx, sent_idx = row['doc_idx'], row['sent_idx']
            doc = groups[doc_idx]
            if sent_idx < 0 or (doc and doc[-1]['sent_idx'] >= sent_idx):
                raise ValueError('Expected unique nonnegative sentence coordinates')
            chunks = chunk_tokens(ids, cfg['max_length'], cfg['long_sentence_policy'],
                                  tokenizer.cls_token_id, tokenizer.sep_token_id)
            doc.append(dict(doc_idx=doc_idx, sent_idx=sent_idx, chunks=chunks,
                            is_target=row.get('is_target', False), lm=row['lm']))
    return list(groups.values())


def load_views(train_path, split_dir, tokenizer, cfg, lm_dir):
    """Fit documents (train view) and validation documents (val view), each with its own
    Qwen features. Held-out text and gold never enter a tokenizer, metric or model."""
    roles = read_frozen_split(train_path, split_dir)['splits']
    manifest = {'splits': roles}
    train_keys = set(map(tuple, roles['train']))
    val_keys = set(map(tuple, roles['val']))
    if train_keys & val_keys:
        raise ValueError('A validation target was assigned to training')
    val_view = view_keys(manifest, 'val')
    lm_train = load_lm_features(lm_dir / 'train.pt', 'train', train_keys)
    lm_val = load_lm_features(lm_dir / 'val.pt', 'val', val_view)
    docs = json.loads(train_path.read_bytes())
    def text(d, i):
        return docs[d]['sent_and_label'][i][0]
    def label(d, i):
        return {'human': 0, 'machine': 1}[docs[d]['sent_and_label'][i][1]]
    fit_rows = [dict(doc_idx=d, sent_idx=i, text=text(d, i), lm=lm_train[d, i]) for d, i in train_keys]
    fit = [[dict(row, label=label(row['doc_idx'], row['sent_idx'])) for row in doc]
           for doc in prepare_documents(fit_rows, tokenizer, cfg)]
    val_rows = [dict(doc_idx=d, sent_idx=i, text=text(d, i), is_target=(d, i) in val_keys, lm=lm_val[d, i])
                for d, i in val_view]
    val = prepare_documents(val_rows, tokenizer, cfg)
    duplicates = train_duplicate_keys(docs, manifest, 'val')
    select = val_keys - duplicates
    if not select:
        raise ValueError('No validation target is free of training-text duplicates')
    train_features = torch.tensor([lm_train[k] for k in sorted(train_keys)], dtype=torch.float32)
    return fit, val, {key: label(*key) for key in val_keys}, select, train_features


def contiguous_runs(doc):
    """Slices in a sorted original document. Every internal edge is (i-1,i)."""
    starts = [0]
    for k in range(1, len(doc)):
        if doc[k]['doc_idx'] != doc[k-1]['doc_idx'] or doc[k]['sent_idx'] <= doc[k-1]['sent_idx']:
            raise ValueError('Visible inputs must be sorted within one original document')
        if doc[k]['sent_idx'] != doc[k-1]['sent_idx'] + 1:
            starts.append(k)
    return list(zip(starts, starts[1:] + [len(doc)]))


def forward_visible(model, doc):
    """Apply frozen M3 architecture using document-wide visible mean and gap-safe edges.

    The returned edge_right list indexes the right endpoint in the visible list.
    Logits keep the original state-dict layout and class order [human, machine].
    """
    runs = contiguous_runs(doc)
    if not (not model.detach_doc_mean and model.context_layer == 'none' and not model.use_position
            and getattr(model, 'interaction', None) is None and model.boundary is not None
            and (model.spectral_boundary_weight is None or model.directional_details is not None)):
        raise ValueError('This visible-sequence adapter requires the bidirectional M3 architecture or its ablations')
    h = model.encode_document(doc)
    if model.use_relative_residual:
        residual = h - h.mean(0, keepdim=True)
        gate = torch.sigmoid(model.gate(torch.cat((h, residual), -1)))
        z = model.norm(gate * model.proj_h(h) + (1 - gate) * model.proj_r(residual))
    else:
        z = model.norm(model.proj_h(h))
    if getattr(model, 'lm_fusion', None) is not None:
        features = torch.tensor([row['lm'] for row in doc], dtype=z.dtype, device=z.device)
        z = model.lm_fusion(z, features)
    edge_right = [k for start, end in runs for k in range(start + 1, end)]
    # Apply the original boundary features in one batch over real neighbors only.
    right_idx = torch.as_tensor(edge_right, dtype=torch.long, device=z.device)
    left, right = z[right_idx - 1], z[right_idx]
    edges = model.boundary(torch.cat((left, right, (right-left).abs(), left*right), dim=-1))
    changes = []
    for start, end in runs if model.directional_details is not None else ():
        if end - start > 1:
            bands = model.directional_details(h[start:end].detach())
            changes.append(torch.cat([(band[1:] - band[:-1]).abs() for band in bands], dim=-1))
    if changes:
        edges = edges + F.linear(torch.cat(changes), model.spectral_boundary_weight)
    return dict(node_logits=model.node(z), boundary_logits=edges,
                contrast_z=None if model.contrast is None else model.contrast(z),
                edge_right=edge_right)


def boundary_weights(train, device):
    counts = [0, 0]
    for doc in train:
        for first, second in zip(doc, doc[1:]):
            if second['sent_idx'] == first['sent_idx'] + 1:
                counts[int(first['label'] != second['label'])] += 1
    if not all(counts):
        raise ValueError('Balanced training weights require both genuine boundary classes')
    return torch.tensor([sum(counts) / (2*n) for n in counts], dtype=torch.float32, device=device)


def document_loss(model, doc, cfg, weights):
    out = forward_visible(model, doc)
    labels = torch.tensor([row['label'] for row in doc], device=out['node_logits'].device)
    node = F.cross_entropy(out['node_logits'].float(), labels)
    contrast = (node * 0. if out['contrast_z'] is None
                else intra_doc_supcon_loss(out['contrast_z'], labels, cfg['temperature'])[0])
    edge_right = torch.as_tensor(out['edge_right'], device=labels.device, dtype=torch.long)
    if len(edge_right):
        switches = (labels[edge_right] != labels[edge_right - 1]).long()
        boundary = F.cross_entropy(out['boundary_logits'].float(), switches, weight=weights)
    else:
        boundary = node * 0.
    return node + cfg['lambda_cl'] * contrast + cfg['lambda_b'] * boundary


def guard_lease(cfg):
    if should_stop(cfg):
        raise Paused(STOP['reason'])


@torch.no_grad()
def predict_rows(model, documents, cfg, device, check_lease=False):
    """Yield context and target M3 node and incoming edge logits, without labels."""
    model.eval()
    for doc in documents:
        if check_lease:
            guard_lease(cfg)
        with amp_context(device, cfg['precision']):
            out = forward_visible(model, doc)
        nodes = out['node_logits'].float().cpu().tolist()
        edges = dict(zip(out['edge_right'], out['boundary_logits'].float().cpu().tolist(), strict=True))
        for k, row in enumerate(doc):
            yield dict(doc_idx=row['doc_idx'], sent_idx=row['sent_idx'], is_target=row['is_target'],
                       node_logits=nodes[k], boundary_logits=edges.get(k))


def _summary(counts, rows, labels):
    (tn, fp), (fn, tp) = counts
    def f1(t):
        return 2*t / (2*t + fp + fn) if 2*t + fp + fn else 0.
    loss = F.cross_entropy(torch.tensor(rows, dtype=torch.float64), torch.tensor(labels),
                           reduction='sum').item()
    return dict(val_loss=loss/len(rows), macro_f1=(f1(tn)+f1(tp))/2, accuracy=(tn+tp)/len(rows),
                f1_human=f1(tn), f1_machine=f1(tp), total_sents=len(rows), confusion_human_machine=counts)


def evaluate_validation(model, val, gold, select, cfg, device, save_to=None):
    """Top-level metrics cover `select` (the selection targets); `full` covers all of `gold`."""
    if not select or not set(select) <= gold.keys():
        raise ValueError('Selection targets must be a nonempty subset of validation targets')
    counts = {'select': [[0, 0], [0, 0]], 'full': [[0, 0], [0, 0]]}
    seen = set()
    target_rows = {'select': [], 'full': []}
    target_labels = {'select': [], 'full': []}
    temp = save_to.with_suffix('.tmp') if save_to else None
    handle = temp.open('w', encoding='utf-8') if temp else None
    try:
        for row in predict_rows(model, val, cfg, device, check_lease=True):
            if handle:
                handle.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            if row['is_target']:
                key = row['doc_idx'], row['sent_idx']
                if key in seen:
                    raise ValueError(f'Duplicate validation target {key}')
                seen.add(key)
                label = gold[key]
                logits = row['node_logits']
                for cohort in ('full', 'select') if key in select else ('full',):
                    counts[cohort][label][int(logits[1] > logits[0])] += 1
                    target_rows[cohort].append(logits)
                    target_labels[cohort].append(label)
        if seen != gold.keys():
            raise ValueError('Validation predictions do not cover exactly the requested targets')
    finally:
        if handle:
            handle.close()
    if temp:
        temp.replace(save_to)
    result = _summary(counts['select'], target_rows['select'], target_labels['select'])
    result['full'] = _summary(counts['full'], target_rows['full'], target_labels['full'])
    return result


def train_trajectory(factory, train, val, gold, select, out, cfg, seed, resume, status):
    """Adapt the original optimizer-boundary recovery loop to one masked validation set."""
    cfg_hash = digest(cfg)
    checkpoint_path = out / 'resume.pt'
    best_path = out / 'best.pt'
    history_path = out / 'HISTORY.json'
    seed_all(seed)
    device = torch.device(cfg['device'])
    guard_lease(cfg)
    model = factory().to(device)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    atomic(out/'MODEL_COUNTS.json', dict(parameters=sum(p.numel() for p in model.parameters()),
                                         trainable_parameters=trainable_count,
                                         spectral_trainable_parameters=0 if model.spectral_boundary_weight is None
                                         else model.spectral_boundary_weight.numel(),
                                         lm_fusion_trainable_parameters=0 if model.lm_fusion is None else sum(
                                             p.numel() for p in model.lm_fusion.parameters() if p.requires_grad)))
    if cfg['max_length'] > model.config.max_position_embeddings:
        raise ValueError('Chunk length exceeds encoder position capacity')
    weights = boundary_weights(train, device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, cfg['weight_decay']), lr=cfg['lr'])
    docs_per_step = cfg['batch_size'] * cfg['gradient_accumulation']
    steps_per_epoch = math.ceil(len(train) / docs_per_step)
    total_steps = steps_per_epoch * cfg['max_epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(cfg['warmup_ratio'] * total_steps), num_training_steps=total_steps)
    # This protocol fixes FP32, which is identical to the old disabled GradScaler.
    if cfg['precision'] != 'fp32':
        raise ValueError('This experiment uses FP32')
    state = dict(epoch=1, order=None, cursor=0, loss_sum=0., elapsed=0., step=0,
                 history=[], best=-1., best_epoch=0, bad=0)
    if checkpoint_path.exists():
        if not resume:
            raise ValueError('Use --resume for an existing checkpoint')
        ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if ck['cfg_hash'] != cfg_hash or ck['seed'] != seed:
            raise ValueError('Checkpoint configuration or seed changed')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        restore_rng(ck['rng'])
        state = ck['state']
        del ck

    def save_checkpoint():
        atomic_torch(checkpoint_path, dict(cfg_hash=cfg_hash, seed=seed, model=model.state_dict(),
                                           optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                           rng=rng_state(), state=state))

    # The persisted cursor always follows a whole optimizer update. On pause during
    # validation its partially accumulated predictions are discarded and replayed.
    while state['epoch'] <= cfg['max_epochs'] and state['bad'] < cfg['patience']:
        begin = time.monotonic()
        previous_elapsed = state['elapsed']
        if state['order'] is None:
            state['order'] = torch.randperm(len(train)).tolist()
        order = state['order']
        model.train()
        try:
            while state['cursor'] < len(order):
                guard_lease(cfg)
                group = order[state['cursor']:state['cursor'] + docs_per_step]
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.
                for index in group:
                    loss = document_loss(model, train[index], cfg, weights) / len(group)
                    loss.backward()
                    group_loss += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                state['cursor'] += len(group)
                state['step'] += 1
                state['loss_sum'] += group_loss * len(group)
                state['elapsed'] = previous_elapsed + time.monotonic() - begin
                if state['step'] % 20 == 0 or state['cursor'] == len(order) or state['step'] == 1:
                    status('training', epoch=state['epoch'], documents_done=state['cursor'],
                           train_documents=len(train), updates_completed=state['step'])
                if state['step'] % cfg['checkpoint_every_steps'] == 0:
                    save_checkpoint()
            # Save the last update before the longer complete validation pass.
            save_checkpoint()
            status('validation', epoch=state['epoch'], updates_completed=state['step'])
            metrics = evaluate_validation(model, val, gold, select, cfg, device)
        except Paused:
            state['elapsed'] = previous_elapsed + time.monotonic() - begin
            save_checkpoint()
            raise
        row = dict(epoch=state['epoch'], train_loss=state['loss_sum']/len(train),
                   **{k: v for k, v in metrics.items() if k != 'full'},
                   full_macro_f1=metrics['full']['macro_f1'], full_accuracy=metrics['full']['accuracy'],
                   epoch_seconds=previous_elapsed + time.monotonic() - begin, global_step=state['step'])
        if device.type == 'cuda':
            row.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device))
        state['history'].append(row)
        if metrics['macro_f1'] > state['best']:
            atomic_torch(best_path, model.state_dict())
            state['best'], state['best_epoch'], state['bad'] = metrics['macro_f1'], state['epoch'], 0
        else:
            state['bad'] += 1
        atomic(history_path, state['history'])
        state.update(epoch=state['epoch'] + 1, order=None, cursor=0, loss_sum=0., elapsed=0.)
        save_checkpoint()

    status('exporting_best_validation', epoch=state['best_epoch'])
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    predictions_path = out / 'validation_logits.jsonl'
    metrics = evaluate_validation(model, val, gold, select, cfg, device, save_to=predictions_path)
    if metrics['macro_f1'] != state['best']:
        raise RuntimeError('Frozen best checkpoint does not reproduce its validation score')
    result = dict(seed=seed, arm=cfg['arm'], best_epoch=state['best_epoch'], epochs_completed=len(state['history']),
                  early_stopped=state['bad'] >= cfg['patience'], validation_metrics=metrics,
                  best_pt_sha256=sha256_file(best_path), validation_logits_sha256=sha256_file(predictions_path),
                  test_used_for_training_or_selection=False)
    atomic(out / 'RESULT.json', result)
    checkpoint_path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, default='all')
    parser.add_argument('--ablation', choices=tuple(ABLATIONS), required=True)
    parser.add_argument('--lm-features-dir', type=Path, required=True)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-path', type=Path, default=PROJECT/'AIGTD_train_sampled_5000.json')
    parser.add_argument('--model-dir', type=Path, default=PROJECT/'models/roberta-large')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--lease-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.device == 'cuda' and not args.lease_file:
        parser.error('CUDA requires a verified GPU lease file')
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, handler)
    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg = config(args.arm, args.device, args.lease_file, args.ablation)
    configure_matmul(cfg)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if (tok.cls_token_id, tok.pad_token_id, tok.sep_token_id) != (cfg['cls_id'], cfg['pad_id'], cfg['sep_id']):
        raise ValueError('Expected the official RoBERTa CLS=0/PAD=1/SEP=2 tokenizer')
    source_files = [Path(__file__), ROOT/'split_data.py', ROOT/'lm_fusion.py', ROOT/'qwen_features.py',
                    SNAPSHOT/'scripts/run_relshift.py',
                    SNAPSHOT/'scripts/run_m0_bert_sentence.py',
                    *sorted((SNAPSHOT/'src/aigtd').glob('*.py'))]
    model_root = args.model_dir.resolve()
    model_files = [path for path in model_root.iterdir() if path.is_file()]
    source_hashes = {str(path.resolve()): sha256_file(path) for path in source_files}
    model_hashes = {path.name: sha256_file(path) for path in model_files}
    weight_file = 'model.safetensors' if 'model.safetensors' in model_hashes else 'pytorch_model.bin'
    if model_hashes.get(weight_file) != WEIGHTS_SHA256:
        raise ValueError('Unexpected RoBERTa-large weight identity')
    protocol = dict(config=cfg, seed=SEED, split_sha256=MANIFEST_SHA256, corpus_sha256=TRAIN_SHA256,
                    model_dir=str(model_root), source_hashes=source_hashes, model_hashes=model_hashes,
                    selection_role='val', selection_domains=['news', 'academic'],
                    selection_targets='val targets whose normalized text is not a train sentence',
                    score_targets='validation coordinates only; human=0, machine=1',
                    validation_context='retained train and validation text of each target document',
                    boundary_alignment='incoming true original edge; null at every gap',
                    training_domains=['news', 'academic'],
                    lm_feature_hashes={view: sha256_file(args.lm_features_dir / f'{view}.pt')
                                       for view in ('train', 'val')})
    protocol_path = out/'PROTOCOL.json'
    if protocol_path.exists() and (not args.resume or json.loads(protocol_path.read_text()) != protocol):
        raise ValueError('Output exists; resume requires identical training protocol and code')
    if not protocol_path.exists():
        atomic(protocol_path, protocol)
    def status(phase, **values):
        if args.device == 'cuda' and torch.cuda.is_initialized():
            values.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
        atomic(out/'STATUS.json', dict(status='running', phase=phase, updated_at=now(), **values))
    try:
        if (out/'RESULT.json').exists():
            completed = json.loads((out/'RESULT.json').read_text())
            if (completed['best_pt_sha256'] != sha256_file(out/'best.pt') or
                    completed['validation_logits_sha256'] != sha256_file(out/'validation_logits.jsonl')):
                raise ValueError('Completed training artifacts changed')
            (out/'resume.pt').unlink(missing_ok=True)
        else:
            status('preparing_train_and_validation')
            guard_lease(cfg)
            fit, val, gold, select, lm_train = load_views(args.train_path, args.split_dir, tok, cfg,
                                                          args.lm_features_dir)
            atomic(out/'DATA_COUNTS.json', dict(train_documents=len(fit), train_sentences=sum(map(len, fit)),
                                                validation_targets=len(gold), validation_documents=len(val),
                                                validation_selection_targets=len(select),
                                                validation_targets_duplicating_train_text=len(gold) - len(select),
                                                validation_context_sentences=sum(map(len, val))))
            train_trajectory(lambda: build_model(cfg, model_root, lm_train), fit, val, gold, select, out, cfg,
                             SEED, args.resume, status)
        atomic(out/'STATUS.json', dict(status='completed', phase='best_validation_exported', updated_at=now()))
        return 0
    except Paused as err:
        atomic(out/'STATUS.json', dict(status='paused', phase=str(err), updated_at=now()))
        return 75
    except Exception as err:
        atomic(out/'STATUS.json', dict(status='failed', phase=str(err), updated_at=now()))
        raise


if __name__ == '__main__':
    sys.exit(main())
