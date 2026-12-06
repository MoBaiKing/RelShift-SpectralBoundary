"""Freeze validation-only joint decoding and evaluate the locked model on the sentence holdout."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / 'relshift_bidirectional/src'))
from aigtd.data import sha256_file
from aigtd.dp_decoder import decode_document_dp
from aigtd.experiment import atomic, digest
from aigtd.metrics import compute_metrics
from split_data import MANIFEST_SHA256, read_frozen_split, train_duplicate_keys

METRICS = {
    'macro_f1': '句级 Macro-F1', 'accuracy': '句级 Accuracy', 'macro_precision': '句级 Macro-P',
    'macro_recall': '句级 Macro-R', 'transition_f1': 'Switch F1', 'doc_exact_match': '整篇全对率',
}
DEFAULT_TRAIN = PROJECT / 'AIGTD_train_sampled_5000.json'
COHORTS = {
    'all_dedup': 'Academic 与 News 测试句（去除与训练句文本重复者，主结果）',
    'news_dedup': 'News 测试子集（去除与训练句文本重复者）',
    'all': 'Academic 与 News 全部测试句（含与训练句文本重复者，仅供与 BILHAS 口径对照）',
    'news': 'News 全部测试句',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Existing frozen result has different inputs or outputs: {path}')
    else:
        atomic(path, value)


def coordinates(manifest, role):
    allowed_roles = ('train', 'val') if role == 'val' else ('train', 'val', 'test')
    targets = {tuple(key) for key in manifest['splits'][role]}
    target_docs = {doc for doc, _ in targets}
    context = {tuple(key) for r in allowed_roles for key in manifest['splits'][r] if key[0] in target_docs}
    return targets, context


def spans(keys):
    """Yield each maximal contiguous original-index run within one document."""
    for doc, indices in groupby(sorted(keys), key=lambda pair: pair[0]):
        for _, group in groupby(enumerate(indices), key=lambda item: item[1][1] - item[0]):
            yield doc, [pair for _, pair in group]


def targets_gold(docs, targets):
    mapping = {'human': 0, 'machine': 1}
    return {key: mapping[docs[key[0]]['sent_and_label'][key[1]][1]] for key in sorted(targets)}


def metrics(docs, truth, prediction):
    if not truth or truth.keys() != prediction.keys():
        raise ValueError('Expected nonempty and exactly aligned target and predicted sentences')
    true_runs, pred_runs = [], []
    grouped = defaultdict(list)
    for doc, keys in spans(truth):
        gold = [truth[k] for k in keys]
        pred = [prediction[k] for k in keys]
        true_runs.append(gold)
        pred_runs.append(pred)
        grouped[doc].extend(y == p for y, p in zip(gold, pred))
    values = compute_metrics(true_runs, pred_runs)
    complete = [correct for d, correct in grouped.items() if len(correct) == len(docs[d]['sent_and_label'])]
    edges = sum(len(group) - 1 for group in true_runs)
    return {
        **{key: values[key] for key in ('macro_f1', 'accuracy', 'macro_precision', 'macro_recall')},
        'transition_f1': values['transition_f1'] if edges else None,
        'doc_exact_match': sum(map(all, complete)) / len(complete) if complete else None,
        'complete_original_documents': len(complete), 'target_sentences': len(truth),
        'represented_documents': len(grouped), 'original_adjacent_pairs': edges,
        'true_switches': values['transition_tp'] + values['transition_fn'],
        'switch_tp': values['transition_tp'], 'switch_fp': values['transition_fp'], 'switch_fn': values['transition_fn'],
        'all_target_sentences_correct_by_doc': sum(map(all, grouped.values())) / len(grouped),
    }


def log_probs(logits):
    raw = np.asarray(logits, dtype=np.float64).reshape((-1, 2))
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite model logits')
    return raw - np.logaddexp.reduce(raw, axis=1, keepdims=True)


def prepare_potentials(rows, docs, targets, context):
    indexed = {}
    for row in rows:
        key = (row['doc_idx'], row['sent_idx'])
        if key in indexed or key not in context or row['is_target'] != (key in targets):
            raise ValueError(f'Unexpected, duplicate, or wrongly masked inference row {key}')
        if np.shape(row['node_logits']) != (2,):
            raise ValueError(f'Missing node logits for {key}')
        indexed[key] = row
    if indexed.keys() != context:
        raise ValueError('Logit rows do not cover the permitted inference context')
    potentials = []
    for doc, keys in spans(context):
        if indexed[keys[0]]['boundary_logits'] is not None:
            raise ValueError(f'Unexpected incoming boundary across a gap at {keys[0]}')
        if any(np.shape(indexed[k]['boundary_logits']) != (2,) for k in keys[1:]):
            raise ValueError(f'Missing boundary in original contiguous run starting at {keys[0]}')
        if not any(k in targets for k in keys):
            continue
        node = log_probs([indexed[k]['node_logits'] for k in keys])
        edge = log_probs([indexed[k]['boundary_logits'] for k in keys[1:]])
        whole = len(keys) > 1 and len(keys) == len(docs[doc]['sent_and_label'])
        potentials.append((keys, node, edge, whole))
    return potentials


def predict(potentials, targets, setting=None):
    result = {}
    for keys, node, edge, whole in potentials:
        if setting is None:
            path = node.argmax(axis=1).tolist()
        else:
            path, _ = decode_document_dp(node, edge, setting['lambda_dp'], setting['switch_penalty'],
                                         require_mixed=whole)
        result.update((k, y) for k, y in zip(keys, path) if k in targets)
    if result.keys() != targets:
        raise ValueError('Incomplete target coverage')
    return result


def calibrate_settings(potentials, truth, criterion=None):
    """Decode every target in `truth`; score the choice on `criterion` (default: all)."""
    keys = set(truth)
    criterion = keys if criterion is None else set(criterion)
    if not criterion or not criterion <= keys:
        raise ValueError('Calibration criterion must be a nonempty subset of the decoded targets')
    ordered = sorted(criterion)
    labels = [truth[k] for k in ordered]
    trials = []
    for weight in (0.5, 1.0):
        for penalty in (0.0, 0.5):
            setting = {'lambda_dp': weight, 'switch_penalty': penalty}
            prediction = predict(potentials, keys, setting)
            macro_f1 = compute_metrics([labels], [[prediction[k] for k in ordered]])['macro_f1']
            trials.append(dict(setting, macro_f1=macro_f1))
    best = min(trials, key=lambda trial: (-trial['macro_f1'], trial['lambda_dp'], trial['switch_penalty']))
    return {'lambda_dp': best['lambda_dp'], 'switch_penalty': best['switch_penalty']}, trials


def summaries(docs, truth, methods, duplicates):
    """Metrics per cohort; *_dedup cohorts drop targets whose text is a train sentence."""
    result = {}
    for cohort in COHORTS:
        labels = {k: y for k, y in truth.items()
                  if (cohort.startswith('all') or docs[k[0]]['domain'] == 'news')
                  and not (cohort.endswith('_dedup') and k in duplicates)}
        if not labels:
            result[cohort] = None
            continue
        result[cohort] = {
            model: metrics(docs, labels, {k: scores[k] for k in labels})
            for model, scores in methods.items()
        }
        result[cohort]['targets_sha256'] = digest([[*k, labels[k]] for k in sorted(labels)])
    return result


def binding(run):
    protocol = read(run / 'PROTOCOL.json')
    cfg = protocol['config']
    result = read(run / 'RESULT.json')
    if (result['seed'] != 42 or protocol['seed'] != 42 or result['arm'] != cfg['arm']
            or protocol['split_sha256'] != MANIFEST_SHA256
            or result['test_used_for_training_or_selection'] is not False):
        raise ValueError(f'Unexpected seed, split, or training scope: {run}')
    if (result['best_pt_sha256'] != sha256_file(run / 'best.pt')
            or result['validation_logits_sha256'] != sha256_file(run / 'validation_logits.jsonl')):
        raise ValueError(f'Trained model or validation logits changed: {run}')
    return {
        'arm': cfg['arm'], 'seed': result['seed'], 'best_epoch': result['best_epoch'],
        'shared_setup_sha256': digest({
            'config': {k: v for k, v in cfg.items() if k not in ('arm', 'lease_file')},
            'model_hashes': protocol['model_hashes'], 'source_hashes': protocol['source_hashes'],
        }),
        'best_pt_sha256': result['best_pt_sha256'], 'validation_logits_sha256': result['validation_logits_sha256'],
        'protocol_sha256': sha256_file(run / 'PROTOCOL.json'), 'split_sha256': MANIFEST_SHA256,
        'evaluator_sha256': sha256_file(__file__),
        'decoder_sha256': sha256_file(PROJECT / 'relshift_bidirectional/src/aigtd/dp_decoder.py'),
    }


def calibrate(args):
    inputs = binding(args.run)
    manifest = read_frozen_split(args.train_path, args.protocol)
    docs = read(args.train_path)
    targets, context = coordinates(manifest, 'val')
    truth = targets_gold(docs, targets)
    duplicates = train_duplicate_keys(docs, manifest, 'val')
    with (args.run / 'validation_logits.jsonl').open() as handle:
        pots = prepare_potentials(map(json.loads, handle), docs, targets, context)
    choice, trials = calibrate_settings(pots, truth, targets - duplicates)
    methods = {'M3': predict(pots, targets), 'M4': predict(pots, targets, choice)}
    validation_metrics = summaries(docs, truth, methods, duplicates)
    recorded = read(args.run / 'RESULT.json')['validation_metrics']
    for cohort, trained in (('all_dedup', recorded), ('all', recorded['full'])):
        expected = validation_metrics[cohort]['M3']
        if any(abs(expected[k] - trained[k]) > 1e-12 for k in ('macro_f1', 'accuracy')):
            raise ValueError(f'Masked validation scores disagree with the trainer: {cohort}')
    frozen = {'inputs': inputs, 'choice': choice, 'trials': trials, 'fit_role': 'val',
              'criterion': 'target-sentence macro-F1 over both domains, excluding targets whose text is a train sentence',
              'validation_targets_duplicating_train_text': len(duplicates), 'test_scored': False,
              'validation_metrics': validation_metrics}
    freeze(args.run / 'CALIBRATION.json', frozen)


def verify_calibration(run):
    calibration = read(run / 'CALIBRATION.json')
    if calibration['inputs'] != binding(run) or calibration['fit_role'] != 'val':
        raise ValueError(f'Checkpoint, evaluation code, or calibration binding changed: {run}')
    return sha256_file(run / 'CALIBRATION.json')


def infer(args, docs, targets, context):
    import torch
    from transformers import AutoTokenizer
    from train_model import build_model, configure_matmul, load_lm_features, prepare_documents, predict_rows

    protocol = read(args.run / 'PROTOCOL.json')
    cfg = dict(protocol['config'], lease_file=str(args.lease.resolve()))
    configure_matmul(cfg)
    for name, expected in protocol['model_hashes'].items():
        if expected != sha256_file(args.model_dir / name):
            raise ValueError(f'Test model or tokenizer differs from training: {name}')
    for path, expected in protocol['source_hashes'].items():
        if expected != sha256_file(path):
            raise ValueError(f'Test inference source differs from training: {path}')
    lm = load_lm_features(args.lm_features_dir / 'test.pt', 'test', context)
    device = torch.device(args.device)
    model = build_model(cfg, args.model_dir)
    model.load_state_dict(torch.load(args.run / 'best.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if (tokenizer.cls_token_id, tokenizer.pad_token_id, tokenizer.sep_token_id) != (cfg['cls_id'], cfg['pad_id'], cfg['sep_id']):
        raise ValueError('Test tokenizer has different special token IDs')
    rows = [{'doc_idx': d, 'sent_idx': s, 'text': docs[d]['sent_and_label'][s][0],
             'is_target': (d, s) in targets, 'lm': lm[d, s]} for d, s in sorted(context)]
    documents = prepare_documents(rows, tokenizer, cfg)
    with torch.inference_mode():
        return prepare_potentials(predict_rows(model, documents, cfg, device, check_lease=device.type == 'cuda'),
                                  docs, targets, context)


def score(args):
    calibration_sha = verify_calibration(args.run)
    manifest = read_frozen_split(args.train_path, args.protocol)
    output = args.run / 'TEST_METRICS.json'
    predictions = args.run / 'test_predictions.jsonl'
    if output.exists():
        old = read(output)
        if (old['calibration_sha256'] != calibration_sha or old['inputs'] != read(args.run / 'CALIBRATION.json')['inputs']
                or sha256_file(predictions) != old['predictions_sha256']):
            raise ValueError('Existing test metrics refer to different inputs or predictions')
        return
    docs = read(args.train_path)
    targets, context = coordinates(manifest, 'test')
    pots = infer(args, docs, targets, context)
    cal = read(args.run / 'CALIBRATION.json')
    methods = {'M3': predict(pots, targets), 'M4': predict(pots, targets, cal['choice'])}
    truth = targets_gold(docs, targets)
    duplicates = train_duplicate_keys(docs, manifest, 'test')
    pending = predictions.with_suffix('.jsonl.tmp')
    with pending.open('w', encoding='utf-8') as stream:
        for (d, s), label in truth.items():
            row = {'doc_idx': d, 'sent_idx': s, 'domain': docs[d]['domain'], 'label': label,
                   'text_in_train': (d, s) in duplicates, **{m: p[d, s] for m, p in methods.items()}}
            stream.write(json.dumps(row) + '\n')
    pending.replace(predictions)
    freeze(output, {'calibration_sha256': calibration_sha, 'inputs': cal['inputs'], 'choice': cal['choice'],
                    'test_features_sha256': sha256_file(args.lm_features_dir / 'test.pt'),
                    'predictions_sha256': sha256_file(predictions),
                    'test_targets_duplicating_train_text': len(duplicates),
                    'test_metrics': summaries(docs, truth, methods, duplicates)})


def report(args):
    calibration_sha = verify_calibration(args.run)
    calibration = read(args.run / 'CALIBRATION.json')
    result = read(args.run / 'TEST_METRICS.json')
    if (result['calibration_sha256'] != calibration_sha or result['inputs'] != calibration['inputs']
            or result['predictions_sha256'] != sha256_file(args.run / 'test_predictions.jsonl')):
        raise ValueError('Report requires the verified test result of this frozen run')
    runs = result['test_metrics']
    from train_model import ABLATIONS
    ablation = read(args.run / 'PROTOCOL.json')['config']['ablation']
    lines = [f'# RelShift + 冻结 Qwen2.5-1.5B 消融：{ablation}', '',
             f'去掉的部分：{ABLATIONS[ablation]}。其余设置与完整模型相同。', '',
             '固定种子 42。以 5–41 个空格分词筛选句子，按标签分层划分 45,082 / 12,881 / 6,441 句；'
             '一个模型在 Academic 与 News 的全部训练句上训练。同一文章可跨分区。', '',
             'AIGTD 存在重复文章，随机按句划分时约 27% 的验证句与测试句与某个训练句文本完全相同'
             '（不计大小写和空白），且几乎总是同一标签。选轮、解码标定和主结果只用不与训练句重复的目标句；'
             '含重复句的口径另列，仅供对照。', '',
             f"M3 为句级 argmax；M4 为联合解码，系数 λ_dp={calibration['choice']['lambda_dp']}、"
             f"切换惩罚={calibration['choice']['switch_penalty']}，由去重验证句的句级 Macro-F1 选定。"
             f"最佳轮次为第 {calibration['inputs']['best_epoch']} 轮。", '']
    for cohort, title in COHORTS.items():
        if runs[cohort] is None:
            lines.extend([f'## {title}', '', '无目标句。', ''])
            continue
        ref = runs[cohort]['M3']
        lines.extend([f'## {title}', '',
                      f"共 {ref['target_sentences']:,} 句，覆盖 {ref['represented_documents']:,} 篇原文；"
                      f"{ref['original_adjacent_pairs']:,} 对相邻原句两端都在测试集内，含 {ref['true_switches']} 个真实切换点。", '',
                      '| 模型 | ' + ' | '.join(METRICS.values()) + ' |', '|---|' + '---:|' * len(METRICS)])
        for model in ('M3', 'M4'):
            cells = ['N/A' if runs[cohort][model][k] is None else f"{100 * runs[cohort][model][k]:.2f}%" for k in METRICS]
            lines.append('| ' + ' | '.join([model, *cells]) + ' |')
        lines.append('')
    val = calibration['validation_metrics']
    lines.extend(['## 最佳检查点的验证成绩（去重验证句）', '',
                  '| 模型 | ' + ' | '.join(METRICS.values()) + ' |', '|---|' + '---:|' * len(METRICS)])
    for model in ('M3', 'M4'):
        cells = ['N/A' if val['all_dedup'][model][k] is None else f"{100 * val['all_dedup'][model][k]:.2f}%" for k in METRICS]
        lines.append('| ' + ' | '.join([model, *cells]) + ' |')
    lines.extend(['', 'Switch F1 只计两个端点均获评的原文相邻边。整篇全对率只覆盖每个原始句子都入选测试的文章，'
                  '分母为零时记为 N/A。'])
    text = '\n'.join(lines) + '\n'
    tmp = args.output.with_suffix(args.output.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest='action')
    for action in ('calibrate', 'score'):
        p = sub.add_parser(action)
        p.add_argument('--protocol', type=Path, required=True)
        p.add_argument('--run', type=Path, required=True)
        p.add_argument('--train-path', type=Path, default=DEFAULT_TRAIN)
        if action == 'score':
            p.add_argument('--model-dir', type=Path, required=True)
            p.add_argument('--lm-features-dir', type=Path, required=True)
            p.add_argument('--lease', type=Path, required=True)
            p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p = sub.add_parser('report')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'score':
        from train_model import Paused
        try:
            score(args)
        except Paused:
            return 75
    elif args.action == 'calibrate':
        calibrate(args)
    else:
        report(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
