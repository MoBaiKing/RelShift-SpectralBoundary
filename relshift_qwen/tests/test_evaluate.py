import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev


def docs(lengths):
    return [{'domain': 'news', 'sent_and_label': [['words', 'human']] * n} for n in lengths]


def rows_for(keys, targets):
    return [{'doc_idx': d, 'sent_idx': s, 'is_target': (d, s) in targets, 'node_logits': [8., -2.],
             'boundary_logits': [8., -2.] if (d, s - 1) in keys else None} for d, s in sorted(keys)]


class EvaluationTests(unittest.TestCase):
    def test_edges_and_document_denominators(self):
        articles = docs([4, 2, 1])
        gold = {(0, 0): 0, (0, 2): 1, (0, 3): 0, (1, 0): 0, (2, 0): 1}
        pred = {**gold, (0, 2): 0}
        m = ev.metrics(articles, gold, pred)
        self.assertEqual((m['original_adjacent_pairs'], m['true_switches'], m['switch_fn']), (1, 1, 1))
        self.assertEqual(m['transition_f1'], 0)
        self.assertEqual((m['complete_original_documents'], m['doc_exact_match']), (1, 1))
        self.assertAlmostEqual(m['all_target_sentences_correct_by_doc'], 2/3)
        self.assertAlmostEqual(m['macro_precision'], (3/4 + 1)/2)
        self.assertAlmostEqual(m['macro_recall'], (1 + 1/2)/2)
        self.assertAlmostEqual(m['macro_f1'], (6/7 + 2/3)/2)
        self.assertAlmostEqual(m['accuracy'], 4/5)
        m = ev.metrics(articles, {(0, 0): 0}, {(0, 0): 0})
        self.assertEqual(m['complete_original_documents'], 0)
        self.assertIsNone(m['doc_exact_match'])
        self.assertIsNone(m['transition_f1'])

    def test_scopes_and_joint_decoding_on_original_spans(self):
        articles = docs([2, 4, 1])
        keys = {(0, 0), (0, 1), (1, 0), (1, 1), (1, 3), (2, 0)}
        targets = keys - {(1, 0)}
        rows = rows_for(keys, targets)
        pots = ev.prepare_potentials(rows, articles, targets, keys)
        hard = ev.predict(pots, targets, {'lambda_dp': 0.5, 'switch_penalty': 0})
        self.assertEqual(set(hard), targets)
        self.assertEqual({hard[0, 0], hard[0, 1]}, {0, 1})  # Full original mixed article
        self.assertEqual([hard[1, 1], hard[1, 3], hard[2, 0]], [0, 0, 0])  # Fragments and singleton
        self.assertEqual(set(ev.predict(pots, targets).values()), {0})
        choice, trials = ev.calibrate_settings(pots, dict.fromkeys(targets, 0))
        self.assertEqual(len(trials), 4)
        self.assertEqual(choice, {'lambda_dp': 0.5, 'switch_penalty': 0})
        with self.assertRaisesRegex(ValueError, 'Duplicate|duplicate'):
            ev.prepare_potentials(rows + rows[:1], articles, targets, keys)
        with self.assertRaisesRegex(ValueError, 'gap'):
            bad = [dict(r, boundary_logits=[0, 1]) if (r['doc_idx'], r['sent_idx']) == (1, 3) else r for r in rows]
            ev.prepare_potentials(bad, articles, targets, keys)
        manifest = {'splits': {'train': [[0, 0], [1, 0]], 'val': [[0, 1]], 'test': [[0, 2], [1, 2]]}}
        self.assertEqual(ev.coordinates(manifest, 'val'), ({(0, 1)}, {(0, 0), (0, 1)}))
        self.assertEqual(ev.coordinates(manifest, 'test')[1], {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)})

    def test_end_to_end_single_frozen_model_on_synthetic_sentences(self):
        articles = docs([3, 3])
        articles[1]['domain'] = 'academic'
        for d, article in enumerate(articles):
            article['sent_and_label'] = [[f'example {d} {i}', label]
                                         for i, label in enumerate(('human', 'machine', 'human'))]
        assignment = {'splits': {role: [[0, i], [1, i]] for i, role in enumerate(('train', 'val', 'test'))}}

        def fake_infer(args, ds, targets, context):
            return ev.prepare_potentials(rows_for(context, targets), ds, targets, context)

        with tempfile.TemporaryDirectory() as tmp, patch.object(ev, 'read_frozen_split', return_value=assignment):
            base = Path(tmp)
            corpus = base / 'corpus.json'
            corpus.write_text(json.dumps(articles))
            features = base / 'lm'
            features.mkdir()
            (features / 'test.pt').write_bytes(b'features')
            targets, context = ev.coordinates(assignment, 'val')
            out = base / 'model'
            out.mkdir()
            (out / 'best.pt').write_bytes(b'weights')
            (out / 'PROTOCOL.json').write_text(json.dumps({'config': {'arm': 'all', 'ablation': 'none'}, 'seed': 42,
                                                           'split_sha256': ev.MANIFEST_SHA256, 'model_hashes': {}, 'source_hashes': {}}))
            val = out / 'validation_logits.jsonl'
            val.write_text(''.join(json.dumps(r) + '\n' for r in rows_for(context, targets)))
            result = {'arm': 'all', 'seed': 42, 'best_epoch': 2, 'test_used_for_training_or_selection': False,
                      'best_pt_sha256': ev.sha256_file(out / 'best.pt'), 'validation_logits_sha256': ev.sha256_file(val),
                      'validation_metrics': {'macro_f1': 0., 'accuracy': 0., 'full': {'macro_f1': 0., 'accuracy': 0.}}}
            (out / 'RESULT.json').write_text(json.dumps(result))
            ev.calibrate(SimpleNamespace(run=out, protocol=base, train_path=corpus))
            with patch.object(ev, 'infer', side_effect=fake_infer):
                ev.score(SimpleNamespace(run=out, train_path=corpus, protocol=base, lm_features_dir=features))
                ev.score(SimpleNamespace(run=out, train_path=corpus, protocol=base, lm_features_dir=features))
            report = base / 'REPORT.md'
            ev.report(SimpleNamespace(run=out, output=report))
            text = report.read_text()
            self.assertIn('N/A', text)
            self.assertIn('去重验证句', text)
            self.assertIn('第 2 轮', text)
            metrics = ev.read(out / 'TEST_METRICS.json')
            self.assertEqual(metrics['test_metrics']['all']['M3']['target_sentences'], 2)
            self.assertEqual(metrics['test_metrics']['all_dedup']['M3']['target_sentences'], 2)
            self.assertEqual(metrics['test_metrics']['news']['M4']['target_sentences'], 1)
            (out / 'best.pt').write_bytes(b'different')
            with self.assertRaisesRegex(ValueError, 'changed'):
                ev.verify_calibration(out)

    def test_duplicates_leave_dedup_cohorts_and_calibration(self):
        articles = [{'domain': 'news', 'sent_and_label': [['Same text.', 'human'], ['same   TEXT.', 'human'],
                                                         ['Other text.', 'machine']]}]
        manifest = {'splits': {'train': [[0, 0]], 'val': [[0, 1], [0, 2]], 'test': []}}
        self.assertEqual(ev.train_duplicate_keys(articles, manifest, 'val'), {(0, 1)})
        keys = {(0, 0), (0, 1), (0, 2)}
        targets = {(0, 1), (0, 2)}
        pots = ev.prepare_potentials(rows_for(keys, targets), articles, targets, keys)
        truth = {(0, 1): 0, (0, 2): 1}
        with self.assertRaises(ValueError):
            ev.calibrate_settings(pots, truth, set())
        _, trials = ev.calibrate_settings(pots, truth, {(0, 2)})
        self.assertEqual(len(trials), 4)
        for t in trials:  # each trial is scored on the criterion target (0, 2) only
            setting = {'lambda_dp': t['lambda_dp'], 'switch_penalty': t['switch_penalty']}
            pred = ev.predict(pots, targets, setting)[0, 2]
            self.assertEqual(t['macro_f1'], ev.compute_metrics([[1]], [[pred]])['macro_f1'])
        methods = {'M3': ev.predict(pots, targets)}
        result = ev.summaries(articles, truth, methods, {(0, 1)})
        self.assertEqual(result['all']['M3']['target_sentences'], 2)
        self.assertEqual(result['all_dedup']['M3']['target_sentences'], 1)
        self.assertIsNone(ev.summaries(articles, {(0, 1): 0}, {'M3': {(0, 1): 0}}, {(0, 1)})['news_dedup'])

if __name__ == '__main__':
    unittest.main()
