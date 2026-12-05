#!/usr/bin/env python3
"""Select the highest-scoring checkpoint after all five News folds finish."""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aigtd.data import load_train, sha256_file
from aigtd.experiment import atomic, load_splits, score_rows, units
from run_stage2c_nested import raw_rows, read, verify_trajectory


def wait_for_outer(outer, wait):
    state = outer / 'STATUS.json'
    while True:
        status = read(state) if state.is_file() else {}
        if status.get('status') == 'completed':
            return status
        if not wait or status.get('status') in ('failed', 'paused'):
            raise SystemExit(f"Outer training is {status.get('status', 'pending')}: {state}")
        time.sleep(15)


def select(outer, output, status):
    protocol = read(outer / 'PROTOCOL.json')
    if protocol['benchmark'] != 'news_5fold' or len(protocol['seeds']) != 1:
        raise ValueError('Expected one seed on the frozen News five-fold benchmark')
    if protocol['config']['decode_mode'] != 'argmax':
        raise ValueError('Selection expects the argmax validation predictions')
    seed, = protocol['seeds']
    docs = load_train()
    jobs = units('news_5fold', docs, load_splits())
    if len(jobs) != 5 or status['completed_units'] != len(jobs):
        raise ValueError('All five outer folds must be sealed')

    candidates = []
    all_rows = []
    for job in jobs:
        fold = job['fold']
        folder = outer / f'seed{seed}/fold{fold}'
        verify_trajectory(folder, job, modes=('best',))
        result = read(folder / 'RESULT.json')
        if result['seed'] != seed or job['eval'] != job['val']:
            raise ValueError(f'Unexpected validation assignment: {folder}')
        prediction_file = folder / 'best/OOF.jsonl'
        rows = raw_rows(prediction_file, job['val'], docs)
        metrics = score_rows(rows)
        if metrics != result['metrics']['best']['validation_metrics']:
            raise ValueError(f'Validation metrics differ from the saved predictions: {folder}')
        all_rows.extend(rows)
        candidates.append(dict(fold=fold, best_epoch=result['best_epoch'],
                               weights_path=str(folder / 'best.pt'),
                               predictions_path=str(prediction_file), validation_metrics=metrics))

    best = min(candidates, key=lambda candidate: (-candidate['validation_metrics']['macro_f1'],
                                                   candidate['fold']))
    weights = Path(best['weights_path'])
    expected = read(weights.parent / 'SEALED.json')['files']['best.pt']
    if sha256_file(weights) != expected:
        raise ValueError(f'Selected checkpoint differs from its seal: {weights}')
    best = dict(best, weights_sha256=expected)
    atomic(output, dict(
        seed=seed, benchmark='news_5fold', selection_metric='sentence-level validation Macro-F1',
        score_scope='model-selected held-out validation fold',
        evaluation='recomputed from the predictions produced by loading the selected best.pt',
        tie_break='smaller fold index', selected=best, folds=candidates,
        all_folds_oof_metrics=score_rows(all_rows), test_accessed=False,
    ))
    print(f"Selected seed {seed} fold {best['fold']} epoch {best['best_epoch']}: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    outer = args.outer.resolve()
    select(outer, args.output.resolve(), wait_for_outer(outer, args.wait))


if __name__ == '__main__':
    main()
