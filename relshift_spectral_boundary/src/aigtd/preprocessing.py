"""Deterministic sentence preprocessing for AIGTD, with no corpus fitting."""

import re
import unicodedata


PREPROCESSING_MODES = ('raw', 'canonical', 'delexicalized')

_LAYOUT = str.maketrans({'\u00ad': None, '\ufeff': None, '\u200b': ' '})
_EMAIL = re.compile(r"(?<![\w.+%-])[\w.+%-]+@(?:[\w-]+\.)+[a-z]{2,}(?![\w-])", re.I)
_URL = re.compile(r"""(?<![\w@])(?:https?://|www\.)[^\s<>"'“”‘’]+""", re.I)
_DECIMAL_DIGIT = re.compile(r'\d')
_OPENING = {')': '(', ']': '[', '}': '{'}


def _replace_url(match):
    address = match.group()
    unmatched = {
        closing: max(0, address.count(closing) - address.count(opening))
        for closing, opening in _OPENING.items()
    }
    end = len(address)
    while end:
        last = address[end - 1]
        if last not in '.,!?:;' and not unmatched.get(last):
            break
        if last in unmatched:
            unmatched[last] -= 1
        end -= 1
    return 'URL' + address[end:]


def preprocess_sentence(text, mode='raw'):
    """Normalize layout, optionally replacing address and digit identities."""
    if mode == 'raw':
        return text
    if mode not in PREPROCESSING_MODES:
        raise ValueError(f'Unknown preprocessing mode: {mode}')

    cleaned = ' '.join(unicodedata.normalize('NFC', text).translate(_LAYOUT).split())
    if mode == 'delexicalized':
        cleaned = _URL.sub(_replace_url, cleaned)
        cleaned = _EMAIL.sub('EMAIL', cleaned)
        cleaned = _DECIMAL_DIGIT.sub('0', cleaned)
    return cleaned or text


def preprocess_rows(rows, mode='raw'):
    """Apply a text view to (doc_idx, sent_idx, text, label, doc_size) rows."""
    if mode not in PREPROCESSING_MODES:
        raise ValueError(f'Unknown preprocessing mode: {mode}')
    if mode == 'raw':
        return rows, {'mode': mode, 'changed_sentences': 0}

    processed = []
    changed = 0
    for doc, sent, text, label, size in rows:
        view = preprocess_sentence(text, mode)
        changed += view != text
        processed.append((doc, sent, view, label, size))
    return processed, {'mode': mode, 'changed_sentences': changed}
