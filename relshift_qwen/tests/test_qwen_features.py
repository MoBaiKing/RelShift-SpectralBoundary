"""CPU checks of Qwen feature alignment with a tiny random Qwen2 model."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import qwen_features as qf


class QwenFeatureTests(unittest.TestCase):
    def test_views_match_trainer_and_evaluator_context(self):
        manifest = {'splits': {'train': [[0, 0], [1, 0], [2, 1]], 'val': [[0, 1]], 'test': [[0, 2], [1, 2]]}}
        self.assertEqual(qf.view_keys(manifest, 'train'), {(0, 0), (1, 0), (2, 1)})
        self.assertEqual(qf.view_keys(manifest, 'val'), {(0, 0), (0, 1)})
        self.assertEqual(qf.view_keys(manifest, 'test'), {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)})

    def test_statistics_align_each_sentence_with_its_own_tokens(self):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
        model = Qwen2ForCausalLM(cfg).eval()
        ids = [0, 5, 6, 7, 8, 9]
        spans = [(1, 3), (3, 6)]
        stats = qf.score_document(model, ids, spans, 'cpu', chunk=2)
        # Chunk 3 leaves a final chunk of 2 targets; an off-by-one would raise or misalign here.
        for chunk in (3, 4, 512):
            for a, b in zip(stats, qf.score_document(model, ids, spans, 'cpu', chunk=chunk)):
                torch.testing.assert_close(a, b)
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0].float(), -1)
        for (s, e), got in zip(spans, stats):
            nll = torch.stack([-logp[t - 1, ids[t]] for t in range(s, e)])
            entropy = torch.stack([-(logp[t - 1].exp() * logp[t - 1]).sum() for t in range(s, e)])
            rank = torch.stack([(logp[t - 1] > logp[t - 1, ids[t]]).sum() for t in range(s, e)])
            torch.testing.assert_close(got, qf.sentence_statistics(nll, entropy, rank))
            self.assertAlmostEqual(got[0].item(), nll.mean().item(), places=5)
            self.assertAlmostEqual(got[-1].item(), torch.log(torch.tensor(float(e - s))).item(), places=5)
        self.assertEqual(len(qf.FEATURE_NAMES), len(stats[0]))


if __name__ == '__main__':
    unittest.main()
