"""Frozen Qwen2.5-1.5B likelihood statistics for every visible sentence of one view.

A view is the set of sentences a model may read for one role, and matches the
inputs the RelShift trainer/evaluator builds for that role:
  train: train sentences of every document (fitting inputs)
  val:   train + val sentences of documents that contain a val target
  test:  train + val + test sentences of documents that contain a test target
Within a document the visible sentences are joined in original order behind one
<|endoftext|> start token, so each sentence is scored given the visible text
before it. No label is read. Output: features.pt with keys [N,2] and features [N,K].
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / 'relshift_bidirectional/src'))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from aigtd.data import sha256_file  # noqa: E402
from aigtd.experiment import atomic, now  # noqa: E402
from aigtd.preprocessing import preprocess_sentence  # noqa: E402
from split_data import MANIFEST_SHA256, read_frozen_split  # noqa: E402

QWEN_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
QWEN_WEIGHTS_SHA256 = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
FEATURE_NAMES = ('mean_nll', 'std_nll', 'median_nll', 'max_nll', 'mean_entropy',
                 'nll_entropy_ratio', 'mean_log_rank', 'top1_fraction', 'top10_fraction', 'log_tokens')
VIEW_ROLES = {'train': ('train',), 'val': ('train', 'val'), 'test': ('train', 'val', 'test')}


def view_keys(manifest, view):
    """Visible (doc_idx, sent_idx) coordinates of a view, as the trainer/evaluator read them."""
    roles = VIEW_ROLES[view]
    if view == 'train':
        return {tuple(k) for k in manifest['splits']['train']}
    target_docs = {d for d, _ in manifest['splits'][view]}
    return {tuple(k) for r in roles for k in manifest['splits'][r] if k[0] in target_docs}


def sentence_statistics(nll, entropy, rank):
    """K statistics from per-token NLL, predictive entropy and 0-based rank (1-D tensors)."""
    n = len(nll)
    mean_nll = nll.mean()
    mean_entropy = entropy.mean()
    return torch.stack([
        mean_nll, nll.std(unbiased=False), nll.median(), nll.max(), mean_entropy,
        mean_nll / mean_entropy.clamp_min(1e-3), torch.log1p(rank.float()).mean(),
        (rank == 0).float().mean(), (rank < 10).float().mean(),
        torch.tensor(math.log(n), dtype=nll.dtype, device=nll.device),
    ])


@torch.no_grad()
def score_document(model, ids, spans, device, chunk=512):
    """ids: list[int] starting with the start token; spans: [(start, end)] token ranges."""
    x = torch.tensor([ids], device=device)
    # Position t-1 predicts token t, so the last position has no target.
    logits = model(input_ids=x).logits[0, :-1]
    targets = x[0, 1:]
    nll, entropy, rank = [], [], []
    for start in range(0, len(targets), chunk):
        part = logits[start:start + chunk].float()
        tgt = targets[start:start + chunk]
        logp = torch.log_softmax(part, dim=-1)
        true = logp.gather(1, tgt[:, None])[:, 0]
        nll.append(-true)
        entropy.append(-(logp.exp() * logp).sum(-1))
        rank.append((logp > true[:, None]).sum(-1))
    nll, entropy, rank = torch.cat(nll), torch.cat(entropy), torch.cat(rank)
    if not len(nll) == len(entropy) == len(rank) == len(targets):
        raise RuntimeError('Token statistics misaligned with targets')
    # Token t (t >= 1) is predicted by position t-1, i.e. index t-1 of these vectors.
    return [sentence_statistics(nll[s - 1:e - 1], entropy[s - 1:e - 1], rank[s - 1:e - 1]).cpu()
            for s, e in spans]


def build_documents(docs, keys, tokenizer, preprocessing):
    grouped = defaultdict(list)
    for d, i in sorted(keys):
        grouped[d].append(i)
    start_id = tokenizer.convert_tokens_to_ids('<|endoftext|>')
    for d, indices in grouped.items():
        ids, spans = [start_id], []
        for k, i in enumerate(indices):
            text = preprocess_sentence(docs[d]['sent_and_label'][i][0], preprocessing)
            piece = tokenizer(text if k == 0 else ' ' + text, add_special_tokens=False)['input_ids']
            if not piece:
                raise ValueError(f'Empty tokenization at {(d, i)}')
            spans.append((len(ids), len(ids) + len(piece)))
            ids.extend(piece)
        yield d, indices, ids, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', choices=tuple(VIEW_ROLES), required=True)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--train-path', type=Path, default=PROJECT / 'AIGTD_train_sampled_5000.json')
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/qwen2.5-1.5b-instruct')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preprocessing', default='delexicalized')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        print('exists', args.output)
        return 0
    if sha256_file(args.model_dir / 'model.safetensors') != QWEN_WEIGHTS_SHA256:
        raise ValueError('Unexpected Qwen2.5-1.5B weights')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = read_frozen_split(args.train_path, args.split_dir)
    docs = json.loads(args.train_path.read_bytes())
    keys = view_keys(manifest, args.view)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    dtype = torch.bfloat16 if args.device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                                 torch_dtype=dtype).to(args.device).eval()
    out_keys, out_feats, tokens = [], [], 0
    for n, (d, indices, ids, spans) in enumerate(build_documents(docs, keys, tokenizer, args.preprocessing)):
        stats = score_document(model, ids, spans, args.device)
        out_keys += [(d, i) for i in indices]
        out_feats += stats
        tokens += len(ids)
        if n % 500 == 0:
            print(f'{now()} view={args.view} docs={n} tokens={tokens}', flush=True)
    features = torch.stack(out_feats)
    if not torch.isfinite(features).all():
        raise ValueError('Nonfinite Qwen features')
    payload = dict(view=args.view, feature_names=list(FEATURE_NAMES),
                   keys=torch.tensor(out_keys, dtype=torch.long), features=features.float(),
                   model=dict(repo='Qwen/Qwen2.5-1.5B-Instruct', revision=QWEN_REVISION,
                              weights_sha256=QWEN_WEIGHTS_SHA256, dtype=str(dtype)),
                   preprocessing=args.preprocessing, split_sha256=MANIFEST_SHA256,
                   source_sha256=sha256_file(Path(__file__)), labels_read=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, args.output)
    atomic(args.output.with_suffix('.json'), dict(view=args.view, sentences=len(out_keys), tokens=tokens,
                                                 sha256=sha256_file(args.output), created_at=now()))
    print(f'done view={args.view} sentences={len(out_keys)} tokens={tokens}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
