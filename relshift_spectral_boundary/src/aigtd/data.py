"""Read-only training loader. No test dataset access from this module."""
from pathlib import Path
import hashlib
import json
import re
import os

TRAIN_NAME = 'AIGTD_train_sampled_5000.json'
LOCAL_TRAIN = Path(__file__).resolve().parents[3] / TRAIN_NAME
DEFAULT_TRAIN = Path(os.environ.get('AIGTD_TRAIN_PATH', LOCAL_TRAIN))
TRAIN_SHA256 = 'd1582a6ea75ce1000403be376a1cbd69ee34df9e2efcdf1c4849beadd9b8495a'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_sha256(path, expected=TRAIN_SHA256):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch: {path}: {actual} != {expected}')
    return actual


def normalize_sentence(text):
    return ' '.join(text.lower().split())


def word_count(text):
    """Whitespace-separated words; punctuation is retained for normalization."""
    return len(text.split())


def load_train(path=None):
    path = Path(path if path is not None else os.environ.get('AIGTD_TRAIN_PATH', DEFAULT_TRAIN))
    if path.name != TRAIN_NAME or path.resolve().name != TRAIN_NAME:
        raise ValueError('This loader accepts the named training file only')
    verify_sha256(path)
    with path.open(encoding='utf-8') as f:
        raw = json.load(f)
    docs = []
    for idx, item in enumerate(raw):
        sentences, labels = [], []
        for sentence, label in item['sent_and_label']:
            if not isinstance(sentence, str) or label not in ('human', 'machine'):
                raise ValueError(f'Invalid sentence/label at doc {idx}')
            sentences.append(sentence)
            labels.append({'human': 0, 'machine': 1}[label])
        if not sentences or item['domain'] not in ('academic', 'news'):
            raise ValueError(f'Invalid document {idx}')
        runs = [y for i, y in enumerate(labels) if i == 0 or labels[i-1] != y]
        docs.append(dict(doc_idx=idx, id=item['id'], domain=item['domain'],
                         sentences=sentences, labels=labels,
                         run_pattern=''.join('HM'[y] for y in runs),
                         transition_count=len(runs)-1))
    if len(docs) != 5000:
        raise ValueError('Expected exactly 5000 training documents')
    return docs
