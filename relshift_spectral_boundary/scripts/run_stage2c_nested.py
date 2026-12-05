#!/usr/bin/env python3
"""Strict outer-fold isolation for RelShift M4 calibration and evaluation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import signal
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from aigtd.data import load_train, sha256_file
from aigtd.dp_decoder import calibrate_decoder_on_oof, decode_document_dp
from aigtd.experiment import atomic, fold_statistics, load_splits, now, score_rows, seal, units, write_rows

FOLDS = tuple(range(5))
MODES = ('best', 'top5_avg')
DECODERS = {
    'node_mixed_dp': ((0.,), (0.,), True, None),
    'joint_dp': ((.5, 1.), (0., .5), True, None),
    'joint_dp_k1': ((.5, 1.), (0., .5), True, 1),
    'joint_dp_without_mixed': ((.5, 1.), (0., .5), False, None),
}


def read(path):
    return json.loads(Path(path).read_text())


def inner_jobs(jobs, outer):
    heldout = set(jobs[outer]['val'])
    allowed = set(jobs[outer]['train'])
    inner = []
    coverage = set()
    for other in FOLDS:
        if other == outer:
            continue
        val = set(jobs[other]['val'])
        train = allowed - val
        if not val or not val <= allowed or (train | val) & heldout or coverage & val:
            raise ValueError('Inner folds violate outer isolation or overlap')
        coverage |= val
        inner.append(dict(fold=other, train=sorted(train), val=sorted(val), eval=sorted(val)))
    if coverage != allowed:
        raise ValueError('Inner OOF must cover exactly the outer training documents')
    return inner


def expected_fit(job, outer):
    return dict(train_doc_indices=job['train'], val_doc_indices=job['val'],
                eval_doc_indices=job['eval'], excluded_outer_fold=outer,
                class_weight_fit='inner training documents only', test_accessed=False)


def verify_trajectory(folder, job, outer=None, *, modes=MODES):
    sealed = read(folder / 'SEALED.json')
    fit = read(folder / 'FIT_AUDIT.json')
    required = ('RESULT.json', 'FIT_AUDIT.json', 'HISTORY.json', *(f'{m}/OOF.jsonl' for m in modes))
    for name in required:
        if sha256_file(folder / name) != sealed['files'][name]:
            raise ValueError(f'Sealed evidence changed: {folder / name}')
    for field, kind in [('train_doc_indices', 'train'), ('val_doc_indices', 'val'), ('eval_doc_indices', 'eval')]:
        if fit[field] != job[kind]:
            raise ValueError(f'Wrong {kind} documents in {folder}')
    if outer is not None and fit.get('excluded_outer_fold') != outer:
        raise ValueError(f'Wrong outer provenance in {folder}')


def raw_rows(path, indices, docs):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {(idx, i): y for idx in indices for i, y in enumerate(docs[idx]['labels'])}
    actual = {(r['doc_idx'], r['sent_idx']): r['label'] for r in rows}
    if len(rows) != len(actual) or actual != expected:
        raise ValueError(f'OOF identity, labels or coverage mismatch: {path}')
    return rows


def potentials(rows):
    import numpy as np
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[row['doc_idx']].append(row)
    result = []
    for idx, sequence in sorted(by_doc.items()):
        sequence.sort(key=lambda r: r['sent_idx'])
        node = np.asarray([r['node_logits'] for r in sequence], dtype=np.float64)
        edge = np.asarray([r['boundary_logits'] for r in sequence[1:]], dtype=np.float64)
        if sequence[0]['boundary_logits'] is not None or edge.shape != (len(node) - 1, 2):
            raise ValueError(f'Missing or misaligned boundary logits for {idx}')
        result.append(dict(doc_idx=idx, labels=[r['label'] for r in sequence], rows=sequence,
                           node_log_probs=node - np.logaddexp.reduce(node, axis=1, keepdims=True),
                           boundary_log_probs=edge - np.logaddexp.reduce(edge, axis=1, keepdims=True)))
    return result


def apply_decoder(documents, setting, spec, name):
    _, _, mixed, cap = spec
    rows = []
    for doc in documents:
        edge = None if name == 'node_mixed_dp' else doc['boundary_log_probs']
        pred, _ = decode_document_dp(doc['node_log_probs'], edge, setting['lambda_dp'],
                                     setting['switch_penalty'], mixed, cap)
        rows.extend(dict(row, prediction=y, decode_mode=name) for row, y in zip(doc['rows'], pred))
    return rows


def inner_train(args, docs, jobs, protocol):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from run_relshift import prepare_documents, make_model, train_trajectory
    from run_m0_bert_sentence import Paused, handler, should_stop

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGUSR1, handler)
    torch.set_num_threads(2)
    cfg = dict(protocol['config'], lease_file=str(args.lease))
    modes = ('best',) if cfg.get('best_only', False) else MODES
    for setting, disabled in (('preprocessing', 'raw'), ('spectral', 'none')):
        if cfg.get(setting, disabled) == disabled:
            continue
        filename = f'{setting}.py'
        expected = next((digest for path, digest in protocol['input_hashes'].items()
                         if Path(path).name == filename), None)
        if expected != sha256_file(PROJECT / 'src/aigtd' / filename):
            raise ValueError(f'{filename} differs from the outer protocol')
    selected = inner_jobs(jobs, args.outer_fold)
    pinned = dict(outer_protocol_sha256=sha256_file(args.outer / 'PROTOCOL.json'),
                  config=cfg, seed=args.seed, outer_fold=args.outer_fold,
                  inner_jobs=selected, test_accessed=False)
    binding = args.output / 'PROTOCOL.json'
    if binding.exists() and read(binding) != pinned:
        raise ValueError('Existing inner checkpoint belongs to a different protocol')
    if not binding.exists():
        atomic(binding, pinned)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id != cfg['pad_id']:
        raise ValueError('Tokenizer differs from outer protocol')
    def factory():
        return make_model(AutoModel.from_pretrained(args.model_dir, local_files_only=True), cfg)
    completed = 0
    try:
        for job in selected:
            folder = args.output / f'fold{job["fold"]}'
            if should_stop(cfg):
                raise Paused('Insufficient live GPU lease')
            if not (folder / 'SEALED.json').exists():
                train, train_audit = prepare_documents(docs, job['train'], tokenizer, cfg)
                val, val_audit = prepare_documents(docs, job['val'], tokenizer, cfg)
                atomic(folder / 'FIT_AUDIT.json', expected_fit(job, args.outer_fold))
                atomic(folder / 'LENGTHS.json', dict(train=train_audit, validation=val_audit))
                def progress(values):
                    atomic(args.output / 'STATUS.json', dict(status='running', completed_units=completed,
                           total_units=4, seed=args.seed, fold=job['fold'], updated_at=now(), **values))
                train_trajectory(factory, train, val, val, folder, cfg, args.seed, resume=True, status=progress)
            verify_trajectory(folder, job, args.outer_fold, modes=modes)
            completed += 1
            atomic(args.output / 'STATUS.json', dict(status='running', completed_units=completed,
                   total_units=4, phase='inner trajectory sealed', updated_at=now()))
    except Paused as error:
        atomic(args.output / 'STATUS.json', dict(status='paused', completed_units=completed,
               total_units=4, phase=str(error), updated_at=now()))
        return 75
    atomic(args.output / 'STATUS.json', dict(status='completed', completed_units=4, total_units=4, updated_at=now()))
    return 0


def nested_decode(args, docs, jobs, seeds):
    summary = {}
    bindings = {}
    outer_protocol_path = args.outer / 'PROTOCOL.json'
    outer_hash = sha256_file(outer_protocol_path)
    cfg = read(outer_protocol_path)['config']
    modes = ('best',) if cfg.get('best_only', False) else MODES
    for seed in seeds:
        summary[str(seed)] = {}
        for mode in modes:
            predictions = defaultdict(list)
            fold_metrics = defaultdict(list)
            for outer in FOLDS:
                job = jobs[outer]
                source = args.outer / f'seed{seed}/fold{outer}'
                verify_trajectory(source, job, modes=modes)
                bindings[str(source / 'SEALED.json')] = sha256_file(source / 'SEALED.json')
                allowed = inner_jobs(jobs, outer)
                inner_rows = []
                inner_root = args.inner / f'seed{seed}-outer{outer}'
                inner_protocol = read(inner_root / 'PROTOCOL.json')
                if (inner_protocol['outer_protocol_sha256'] != outer_hash
                        or inner_protocol['seed'] != seed or inner_protocol['inner_jobs'] != allowed
                        or any(inner_protocol['config'].get(k) != cfg.get(k)
                               for k in ('preprocessing', 'spectral', 'best_only'))):
                    raise ValueError('Inner protocol provenance mismatch')
                for inner in allowed:
                    folder = inner_root / f'fold{inner["fold"]}'
                    verify_trajectory(folder, inner, outer, modes=modes)
                    bindings[str(folder / 'SEALED.json')] = sha256_file(folder / 'SEALED.json')
                    inner_rows.extend(raw_rows(folder / mode / 'OOF.jsonl', inner['eval'], docs))
                inner_docs = potentials(inner_rows)
                destination = args.output / f'seed{seed}/fold{outer}/{mode}'
                fits = {}
                for name, spec in DECODERS.items():
                    weights, penalties, mixed, cap = spec
                    fits[name] = calibrate_decoder_on_oof(inner_docs, weights, penalties, split_role='validation',
                                      allowed_validation_doc_ids=job['train'], require_mixed=mixed, max_switches=cap)
                atomic(destination / 'CALIBRATION.json', fits)
                outer_rows = raw_rows(source / mode / 'OOF.jsonl', job['eval'], docs)
                outer_docs = potentials(outer_rows)
                variants = {'m3_argmax': outer_rows}
                for name, spec in DECODERS.items():
                    variants[name] = apply_decoder(outer_docs, fits[name]['best'], spec, name)
                metrics = {name: score_rows(rows) for name, rows in variants.items()}
                for name, rows in variants.items():
                    predictions[name].extend(rows)
                    fold_metrics[name].append(metrics[name])
                atomic(destination / 'METRICS.json', metrics)
            summary[str(seed)][mode] = {}
            for name, rows in predictions.items():
                write_rows(args.output / f'seed{seed}/{mode}/{name}/OOF.jsonl', rows)
                summary[str(seed)][mode][name] = dict(metrics=score_rows(rows),
                                                        fold_mean_sample_sd=fold_statistics(fold_metrics[name]))
    aggregate = {mode: {name: fold_statistics([summary[str(seed)][mode][name]['metrics'] for seed in seeds])
                  for name in ('m3_argmax', *DECODERS)} for mode in modes}
    atomic(args.output / 'NESTED_SUMMARY.json', dict(benchmark='News-5Fold', seeds=seeds, outer_folds=len(FOLDS),
           seed_metrics=summary, seed_mean_sample_sd=aggregate, decoder_grids=DECODERS,
           spectral=cfg.get('spectral', 'none'), test_accessed=False))
    seal(args.output, bindings)
    total = len(seeds) * len(FOLDS)
    atomic(args.output / 'STATUS.json', dict(status='completed', completed_units=total, total_units=total, updated_at=now()))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train-inner', 'decode'])
    for flag in ('outer', 'inner', 'output', 'model-dir', 'lease'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--outer-fold', type=int, choices=FOLDS)
    args = parser.parse_args()
    protocol = read(args.outer / 'PROTOCOL.json')
    cfg = protocol['config']
    seeds = protocol['seeds']
    if (not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Expected unique NumPy-compatible seeds in the outer protocol')
    if (protocol['benchmark'] != 'news_5fold'
            or protocol['test_accessed'] or cfg['variant'] != 'M3' or cfg['decode_mode'] != 'argmax'
            or cfg['boundary_class_weight'] != 'balanced' or cfg['lambda_b'] != .5):
        raise ValueError('Unrecognized frozen M3 outer protocol')
    docs = load_train()
    jobs = units('news_5fold', docs, load_splits())
    if args.action == 'train-inner':
        if args.seed is None or args.outer_fold is None:
            parser.error('train-inner requires a seed and an outer fold')
        if args.seed not in seeds:
            parser.error('The seed must occur in the outer protocol')
        return inner_train(args, docs, jobs, protocol)
    return nested_decode(args, docs, jobs, seeds)


if __name__ == '__main__':
    raise SystemExit(main())
