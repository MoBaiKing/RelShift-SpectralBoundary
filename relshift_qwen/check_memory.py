"""Check a full update on the two most heavily padded real training documents."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer

from train_model import (atomic, boundary_weights, build_model, config, configure_matmul, document_loss,
                         guard_lease, load_lm_features, optimizer_groups, prepare_documents, seed_all)
from split_data import read_frozen_split


def padding_cost(doc, microbatch=128):
    chunks = [chunk for row in doc for chunk in row['chunks']]
    parts = (chunks[i:i + microbatch] for i in range(0, len(chunks), microbatch))
    return sum(len(part) * max(map(len, part)) ** 2 for part in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('model-dir', 'split-dir', 'train-path', 'lease-file', 'output', 'lm-features-dir'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    cfg = config('all', 'cuda', args.lease_file)
    configure_matmul(cfg)
    guard_lease(cfg)
    torch.set_num_threads(2)
    seed_all(42)
    manifest = read_frozen_split(args.train_path, args.split_dir)
    raw = json.loads(args.train_path.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    cfg['pad_id'] = tokenizer.pad_token_id
    train_keys = [tuple(k) for k in manifest['splits']['train']]
    lm = load_lm_features(args.lm_features_dir / 'train.pt', 'train', train_keys)
    rows = [dict(doc_idx=d, sent_idx=s, text=raw[d]['sent_and_label'][s][0], lm=lm[d, s])
            for d, s in train_keys]
    train = prepare_documents(rows, tokenizer, cfg)
    for doc in train:
        for row in doc:
            label = raw[row['doc_idx']]['sent_and_label'][row['sent_idx']][1]
            row['label'] = int(label == 'machine')
    del rows, raw
    chosen = sorted(train, key=lambda doc: padding_cost(doc, cfg['chunk_microbatch']), reverse=True)[:2]
    model = build_model(cfg, args.model_dir, torch.tensor([lm[k] for k in sorted(lm)])).to('cuda').train()
    with torch.no_grad():  # exercise the fusion path with nonzero output in the memory check
        model.lm_fusion.mlp[-1].weight.normal_(0, 1e-3)
    optimizer = torch.optim.AdamW(optimizer_groups(model, cfg['weight_decay']), lr=cfg['lr'])
    weights = boundary_weights(train, 'cuda')
    losses = []
    for doc in chosen:
        guard_lease(cfg)
        loss = document_loss(model, doc, cfg, weights)
        (loss / len(chosen)).backward()
        losses.append(loss.item())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    atomic(args.output, dict(status='passed', device=torch.cuda.get_device_name(),
           backbone=model.config.model_type, layers=model.config.num_hidden_layers,
           hidden_size=model.config.hidden_size, seed=42, doc_ids=[d[0]['doc_idx'] for d in chosen],
           sentences=[len(d) for d in chosen], losses=losses, gradient_norm=norm.item(),
           trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
           correction_parameters=model.spectral_boundary_weight.numel(),
           lm_fusion_parameters=sum(p.numel() for p in model.lm_fusion.parameters()),
           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
           peak_reserved_bytes=torch.cuda.max_memory_reserved(),
           tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
           gradient_checkpointing=cfg['gradient_checkpointing'], chunk_microbatch=cfg['chunk_microbatch'], smoke_weights_reused=False))


if __name__ == '__main__':
    main()
