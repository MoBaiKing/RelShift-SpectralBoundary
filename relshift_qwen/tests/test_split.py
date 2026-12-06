import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from split_data import build_split, load_split, read_frozen_split, train_duplicate_keys


SOURCE = PACKAGE.parent / 'AIGTD_train_sampled_5000.json'


@unittest.skipUnless(SOURCE.exists(), 'needs AIGTD_train_sampled_5000.json in the repository root')
class SentenceSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.directory = Path(cls.temp.name)
        cls.manifest = build_split(SOURCE, cls.directory)
        cls.docs = json.loads(SOURCE.read_text())

    def test_train_text_duplicates_are_counted(self):
        val = train_duplicate_keys(self.docs, self.manifest, 'val')
        test = train_duplicate_keys(self.docs, self.manifest, 'test')
        self.assertEqual((len(val), len(test)), (3497, 1763))
        with self.assertRaises(ValueError):
            train_duplicate_keys(self.docs, self.manifest, 'train')

    def test_filter_disjointness_and_proportions(self):
        expected = {
            (d, i) for d, doc in enumerate(self.docs)
            for i, (s, _) in enumerate(doc['sent_and_label']) if 5 <= len(s.split()) <= 41
        }
        roles = self.manifest['splits']
        groups = {role: {tuple(pair) for pair in pairs} for role, pairs in roles.items()}
        self.assertEqual({role: len(pairs) for role, pairs in groups.items()},
                         {'train': 45082, 'val': 12881, 'test': 6441})
        self.assertEqual(set.union(*groups.values()), expected)
        self.assertEqual(sum(map(len, groups.values())), len(expected))
        self.assertEqual(self.manifest['statistics']['by_role']['test']['sentence_label_counts'],
                         {'human': 2130, 'machine': 4311})
        self.assertEqual(self.manifest['statistics']['by_role']['test']['sentence_domain_counts'],
                         {'academic': 6018, 'news': 423})

    def test_original_test_edges_and_document_coverage(self):
        rows = {tuple(pair) for pair in self.manifest['splits']['test']}
        n_edges = n_switches = n_complete = 0
        for d, doc in enumerate(self.docs):
            original = doc['sent_and_label']
            membership = [(d, i) in rows for i in range(len(original))]
            n_complete += all(membership)
            for i in range(1, len(original)):
                if membership[i - 1] and membership[i]:
                    n_edges += 1
                    n_switches += original[i][1] != original[i - 1][1]
        self.assertEqual((n_edges, n_switches, n_complete), (572, 88, 0))
        test = self.manifest['statistics']['by_role']['test']
        self.assertEqual((test['original_adjacent_pairs'], test['original_adjacent_switches'],
                          test['complete_original_documents']), (n_edges, n_switches, n_complete))

    def test_round_trip_and_reference_reader(self):
        self.assertEqual(load_split(SOURCE, self.directory), self.manifest)
        self.assertEqual(build_split(SOURCE, self.directory), self.manifest)
        with patch('split_data.compute_manifest', side_effect=AssertionError('Reread source labels')):
            self.assertEqual(read_frozen_split(SOURCE, self.directory), self.manifest)

    def test_rejects_reassigned_sentences_and_other_source_files(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            manifest = json.loads((self.directory / 'manifest.json').read_text())
            manifest['splits']['test'][0], manifest['splits']['val'][0] = (
                manifest['splits']['val'][0], manifest['splits']['test'][0])
            (root / 'manifest.json').write_text(json.dumps(manifest))
            for reader in (load_split, read_frozen_split, build_split):
                with self.assertRaises(ValueError):
                    reader(SOURCE, root)
            other = root / 'other.json'
            other.write_text('[]')
            with self.assertRaises(ValueError):
                build_split(other, root)


if __name__ == '__main__':
    unittest.main()
