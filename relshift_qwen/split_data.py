"""Freeze the BILHAS-style sentence split of the labeled AIGTD course file."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import sklearn
from sklearn.model_selection import train_test_split


SOURCE_SHA256 = 'd1582a6ea75ce1000403be376a1cbd69ee34df9e2efcdf1c4849beadd9b8495a'
MANIFEST_SHA256 = 'e991f5d2a86fb9104f7e53d566979a8a0dfbb32fa9286b7735679a4eeb583590'
SEED = 42
SIZES = {'train': 45082, 'val': 12881, 'test': 6441}


def corpus_statistics(docs, splits):
    by_role = {}
    doc_sets = {}
    for role, addresses in splits.items():
        index_set = {tuple(pair) for pair in addresses}
        doc_sets[role] = {doc_idx for doc_idx, _ in addresses}
        labels, domains, edges = Counter(), Counter(), Counter()
        for doc_idx, sent_idx in addresses:
            doc = docs[doc_idx]
            sentences = doc['sent_and_label']
            label = sentences[sent_idx][1]
            labels[label] += 1
            domains[doc['domain']] += 1
            if (doc_idx, sent_idx - 1) in index_set:
                same_label = sentences[sent_idx - 1][1] == label
                edges['same' if same_label else 'switch'] += 1
        whole_docs = sum(
            all((d, i) in index_set for i in range(len(docs[d]['sent_and_label'])))
            for d in doc_sets[role]
        )
        by_role[role] = {
            'sentences': len(addresses),
            'sentence_label_counts': dict(sorted(labels.items())),
            'sentence_domain_counts': dict(sorted(domains.items())),
            'represented_original_documents': len(doc_sets[role]),
            'complete_original_documents': whole_docs,
            'original_adjacent_pairs': sum(edges.values()),
            'original_adjacent_switches': edges['switch'],
        }
    overlap = {
        f'{first}_and_{second}': len(doc_sets[first] & doc_sets[second])
        for first, second in combinations(splits, 2)
    }
    overlap['all_three'] = len(set.intersection(*doc_sets.values()))
    return {'by_role': by_role, 'overlapping_original_documents': overlap}


def compute_manifest(train_path):
    raw = Path(train_path).read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('Input differs from the frozen labeled AIGTD 5,000-document corpus')
    docs = json.loads(raw)
    addresses, labels = [], []
    original_sentences = 0
    for doc_idx, doc in enumerate(docs):
        original_sentences += len(doc['sent_and_label'])
        for sent_idx, (sentence, label) in enumerate(doc['sent_and_label']):
            if 5 <= len(sentence.split()) <= 41:
                addresses.append([doc_idx, sent_idx])
                labels.append(label)
    if len(addresses) != sum(SIZES.values()):
        raise ValueError('Unexpected filtered corpus size')
    train_val, test = train_test_split(
        range(len(addresses)), test_size=SIZES['test'], random_state=SEED, stratify=labels
    )
    train, val = train_test_split(
        train_val, test_size=SIZES['val'], random_state=SEED,
        stratify=[labels[i] for i in train_val],
    )
    splits = {
        role: [addresses[i] for i in sorted(indices)]
        for role, indices in (('train', train), ('val', val), ('test', test))
    }
    return {
        'schema_version': 1,
        'source': {'file': 'AIGTD_train_sampled_5000.json', 'sha256': SOURCE_SHA256,
                   'documents': len(docs), 'sentences': original_sentences},
        'filter': {'unit': 'len(original_sentence.split())', 'min_inclusive': 5,
                   'max_inclusive': 41, 'retained_sentences': len(addresses),
                   'excluded_sentences': original_sentences - len(addresses)},
        'assignment': {
            'unit': 'original sentence', 'coordinates': ['doc_idx', 'sent_idx'],
            'index_base': 0, 'sample_order': 'source row then original sentence position',
            'stratify': 'human/machine label', 'seed': SEED,
            'strategy': 'sklearn train_test_split twice: test first, then val from the returned train_val order',
            'sklearn_version': sklearn.__version__, 'sizes': SIZES,
        },
        'statistics': corpus_statistics(docs, splits),
        'splits': splits,
    }


def verify_manifest(stored, expected):
    # The runtime version is provenance. Recomputing every coordinate also verifies
    # compatibility when the reader has a different scikit-learn version.
    recorded_version = stored.get('assignment', {}).get('sklearn_version')
    if not isinstance(recorded_version, str) or not recorded_version:
        raise ValueError('Missing split generator version')
    expected['assignment']['sklearn_version'] = recorded_version
    if stored != expected:
        raise ValueError('Saved sentence split differs from deterministic recomputation')
    return stored


def load_split(train_path, output_dir):
    """Verify the frozen file and return its manifest (including split coordinates)."""
    stored = json.loads((Path(output_dir) / 'manifest.json').read_text(encoding='utf-8'))
    return verify_manifest(stored, compute_manifest(train_path))


def read_frozen_split(train_path, output_dir):
    """Verify the archived bytes and read the split without parsing any source labels."""
    raw = (Path(output_dir) / 'manifest.json').read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Sentence split file differs from the frozen manifest')
    if sha256(Path(train_path).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Input differs from the frozen labeled AIGTD 5,000-document corpus')
    return json.loads(raw)


def build_split(train_path, output_dir):
    """Create the manifest atomically, validating an existing manifest on reuse."""
    manifest = compute_manifest(train_path)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'manifest.json'
    if path.exists():
        return verify_manifest(json.loads(path.read_text(encoding='utf-8')), manifest)
    with NamedTemporaryFile('w', dir=directory, encoding='utf-8', delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            json.dump(manifest, handle, ensure_ascii=False, separators=(',', ':'))
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        # Concurrent creators can only install the first complete manifest.
        try:
            os.link(temp_path, path)
        except FileExistsError:
            return verify_manifest(json.loads(path.read_text(encoding='utf-8')), manifest)
    finally:
        temp_path.unlink(missing_ok=True)
    return manifest


def normalize_text(text):
    """Case- and whitespace-insensitive sentence identity used for leakage checks."""
    return ' '.join(text.lower().split())


def train_duplicate_keys(docs, manifest, role):
    """Coordinates of `role` whose normalized text also occurs as a train sentence.

    AIGTD repeats documents under shared IDs, so a random sentence split puts the
    same sentence (almost always with the same label) on both sides. Those targets
    measure memorization; selection and the clean metrics exclude them.
    """
    if role == 'train':
        raise ValueError('Duplicates are defined for held-out roles only')
    seen = {normalize_text(docs[d]['sent_and_label'][i][0]) for d, i in manifest['splits']['train']}
    return {(d, i) for d, i in manifest['splits'][role]
            if normalize_text(docs[d]['sent_and_label'][i][0]) in seen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    manifest = build_split(args.train_path, args.output_dir)
    print(json.dumps(manifest['statistics'], indent=2))


if __name__ == '__main__':
    main()
