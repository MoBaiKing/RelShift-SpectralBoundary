"""Tiny CPU-only checks of masked sentence training and checkpoint replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import RobertaConfig, RobertaModel

import train_model as runner
from lm_fusion import LMFusion
from aigtd.relshift_model import joint_loss


def tiny(cfg):
    arch = RobertaConfig(vocab_size=36, hidden_size=8, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=16,
                         max_position_embeddings=32, type_vocab_size=1)
    cfg = dict(cfg, lm_branch=None if cfg['lm_branch'] is None else dict(cfg['lm_branch'], fusion_width=4))
    model = runner.legacy.make_model(RobertaModel(arch, add_pooling_layer=False), cfg)
    return runner.attach_lm_fusion(model, cfg)


def document(doc_idx, indices):
    return [dict(doc_idx=doc_idx, sent_idx=i, label=int(i in (1, 3, 4, 7)),
                 chunks=[[0, 4+i, 2]], is_target=(i in (1, 4)),
                 lm=[float((i * 7 + k) % 5) for k in range(len(runner.FEATURE_NAMES))]) for i in indices]


class VisibleTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = runner.config('all', 'cpu', None, 'none')
        self.cfg.update(max_length=16, max_epochs=3, patience=1, lr=0.001,
                        checkpoint_every_steps=50)
        runner.STOP.update(requested=False, reason=None)

    def test_visible_nodes_share_mean_and_edges_stop_at_gaps(self):
        model = tiny(self.cfg).eval()
        doc = document(0, [0, 1, 3, 4, 7])
        with torch.no_grad():
            model.spectral_boundary_weight.normal_()
            output = runner.forward_visible(model, doc)
            expected = model([doc])[0]
            torch.testing.assert_close(output['node_logits'], expected['node_logits'])
            self.assertEqual(output['edge_right'], [1, 3])
            visible = list(runner.predict_rows(model, [doc], self.cfg, torch.device('cpu')))
            self.assertEqual([r['sent_idx'] for r in visible if r['boundary_logits'] is not None], [1, 4])
            h = model.encode_document(doc)
            z = expected['z']
            for edge, right in zip(output['boundary_logits'], [1, 3]):
                left = right - 1
                a, b = z[left], z[right]
                baseline = model.boundary(torch.cat((a, b, (a-b).abs(), a*b)))
                bands = model.directional_details(h[left:right+1])
                diff = torch.cat([(band[1] - band[0]).abs() for band in bands])
                torch.testing.assert_close(edge, baseline + model.spectral_boundary_weight @ diff)
        unlabeled = [{k: v for k, v in row.items() if k != 'label'} for row in doc]
        self.assertEqual(visible, list(runner.predict_rows(model, [unlabeled], self.cfg, torch.device('cpu'))))
        singleton_runs = runner.forward_visible(model, document(0, [0, 3, 7]))
        self.assertEqual(singleton_runs['boundary_logits'].shape, (0, 2))

    def test_lm_fusion_starts_as_identity_then_uses_centered_features(self):
        model = tiny(self.cfg).eval()
        doc = document(0, [0, 1, 2, 3])
        with torch.no_grad():
            base = model([doc])[0]['node_logits']
            torch.testing.assert_close(runner.forward_visible(model, doc)['node_logits'], base, rtol=0., atol=0.)
            model.lm_fusion.mlp[-1].weight.normal_()
            changed = runner.forward_visible(model, doc)['node_logits']
            self.assertFalse(torch.allclose(changed, base))
            shifted = [dict(row, lm=[v + 3. for v in row['lm']]) for row in doc]
            # A per-document constant shift changes x but not x - mean(x): only the raw half moves.
            self.assertFalse(torch.allclose(runner.forward_visible(model, shifted)['node_logits'], changed))
        with self.assertRaises(ValueError):
            runner.config('news', 'cpu', None)

    def test_each_ablation_removes_exactly_its_component_and_trains(self):
        full = tiny(self.cfg)
        full_keys = set(full.state_dict())
        removed = {'no_qwen': 'lm_fusion.', 'no_spectral': 'spectral_boundary_weight',
                   'no_supcon': 'contrast.', 'no_relative_residual': 'gate.'}
        doc = document(0, [0, 1, 2, 3, 5, 6])
        weights = torch.ones(2)
        base = runner.config('all', 'cpu', None, 'none')
        for name in runner.ABLATIONS:
            cfg = runner.config('all', 'cpu', None, name)
            self.assertEqual({k for k in cfg if cfg[k] != base.get(k)} - {'ablation'},
                             {'none': set(), 'no_qwen': {'lm_branch'}, 'no_lm_centering': {'lm_branch'},
                              'no_spectral': {'spectral'}, 'no_supcon': {'lambda_cl'},
                              'no_relative_residual': {'use_relative_residual'}}[name])
            cfg.update(max_length=16)
            torch.manual_seed(0)
            model = tiny(cfg)
            keys = set(model.state_dict())
            if name in removed:
                gone = {k for k in full_keys - keys}
                self.assertTrue(gone and all(k.startswith(removed[name]) or
                                             (name == 'no_relative_residual' and k.startswith('proj_r.'))
                                             for k in gone), (name, gone))
            elif name == 'none':
                self.assertEqual(keys, full_keys)
            loss = runner.document_loss(model, doc, cfg, weights)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
        centred = tiny(self.cfg).lm_fusion.mlp[0].in_features
        plain = tiny(runner.config('all', 'cpu', None, 'no_lm_centering')).lm_fusion.mlp[0].in_features
        self.assertEqual((centred, plain), (2 * len(runner.FEATURE_NAMES), len(runner.FEATURE_NAMES)))

    def test_contiguous_matches_original_loss(self):
        model = tiny(self.cfg).eval()
        doc = document(0, [0, 1, 2, 3, 4])
        weights = runner.boundary_weights([doc], 'cpu')
        targets = [[row['label'] for row in doc]]
        expected, _ = joint_loss(model([doc]), targets, lambda_cl=.1, lambda_b=.5,
                                 temperature=.1, boundary_weights=weights)
        measured = runner.document_loss(model, doc, self.cfg, weights)
        torch.testing.assert_close(measured, expected, atol=0., rtol=0.)
        measured.backward()
        self.assertTrue(torch.isfinite(model.encoder.embeddings.word_embeddings.weight.grad).all())

    def test_paused_training_resumes_bit_exactly_and_val_export_is_masked(self):
        train = [document(0, [0, 1, 3, 4]), document(1, [0, 1, 2, 3, 4]), document(2, [2, 3])]
        val = [document(0, [0, 1, 3, 4, 6])]
        gold = {(0, 1): 1, (0, 4): 1}
        def run(folder, resume, status=lambda *args, **kwargs: None):
            return runner.train_trajectory(lambda: tiny(self.cfg), train, val, gold, {(0, 4)}, folder,
                                           self.cfg, 42, resume, status)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            full = root / 'full'
            other = root / 'resume'
            full.mkdir()
            other.mkdir()
            first = run(full, False)
            def stop_after_one(phase, **fields):
                if phase == 'training' and fields.get('updates_completed') == 1:
                    runner.STOP.update(requested=True, reason='unit test')
            with self.assertRaises(runner.Paused):
                run(other, False, stop_after_one)
            self.assertTrue((other/'resume.pt').exists())
            runner.STOP.update(requested=False, reason=None)
            resumed = run(other, True)
            self.assertEqual(first['validation_metrics'], resumed['validation_metrics'])
            self.assertEqual(first['best_epoch'], resumed['best_epoch'])
            self.assertEqual(first['epochs_completed'], resumed['epochs_completed'])
            self.assertFalse((other/'resume.pt').exists())
            for name, value in torch.load(full/'best.pt', weights_only=True).items():
                torch.testing.assert_close(value, torch.load(other/'best.pt', weights_only=True)[name], rtol=0., atol=0.)
            output = (full/'validation_logits.jsonl').read_bytes()
            self.assertEqual(output, (other/'validation_logits.jsonl').read_bytes())
            rows = [json.loads(line) for line in output.splitlines()]
            self.assertEqual({(r['doc_idx'], r['sent_idx']) for r in rows if r['is_target']}, set(gold))
            self.assertTrue(all('label' not in r for r in rows))
            self.assertEqual(first['validation_metrics']['total_sents'], 1)
            self.assertEqual(first['validation_metrics']['full']['total_sents'], 2)
            history = json.loads((full/'HISTORY.json').read_text())
            self.assertTrue(all('full_macro_f1' in row and 'full' not in row for row in history))

    def test_optimizer_skips_decay_on_vectors(self):
        model = tiny(self.cfg)
        decay, plain = runner.optimizer_groups(model, 0.01)
        self.assertEqual((decay['weight_decay'], plain['weight_decay']), (0.01, 0.))
        self.assertTrue(all(p.ndim >= 2 for p in decay['params']))
        self.assertTrue(all(p.ndim == 1 for p in plain['params']))
        self.assertEqual(len(decay['params']) + len(plain['params']),
                         sum(1 for p in model.parameters() if p.requires_grad))
        self.assertTrue(any(p is model.spectral_boundary_weight for p in decay['params']))

    def test_selection_targets_must_be_subset(self):
        model = tiny(self.cfg).eval()
        val = [document(0, [0, 1, 3, 4, 6])]
        gold = {(0, 1): 1, (0, 4): 1}
        with self.assertRaises(ValueError):
            runner.evaluate_validation(model, val, gold, set(), self.cfg, torch.device('cpu'))
        with self.assertRaises(ValueError):
            runner.evaluate_validation(model, val, gold, {(0, 9)}, self.cfg, torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
