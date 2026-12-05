"""Parameter-free frequency details aligned to the BERT sentence sequence."""

import math

import torch


SPECTRAL_MODES = ('none', 'dct', 'wavelet', 'dct_wavelet')


def dct_detail(sentences):
    """Project onto the upper half of the orthonormal DCT-II frequencies."""
    length = len(sentences)
    positions = torch.arange(length, dtype=sentences.dtype, device=sentences.device) + 0.5
    frequencies = torch.arange((length + 1) // 2, length, dtype=sentences.dtype,
                               device=sentences.device)
    basis = math.sqrt(2 / length) * torch.cos((math.pi / length) * frequencies[:, None] * positions)
    return basis.T @ (basis @ sentences)


def haar_detail(sentences):
    """Average the reconstructed Haar detail from the two pair alignments."""
    # A pair contributes half its difference to each end with opposite signs.
    # Averaging the two alignments gives one quarter of each adjacent difference.
    differences = (sentences[:-1] - sentences[1:]) / 4
    zero = torch.zeros_like(sentences[:1])
    return torch.cat((differences, zero)) - torch.cat((zero, differences))


def spectral_detail(sentences, mode):
    if mode not in SPECTRAL_MODES:
        raise ValueError(f'Unknown spectral mode: {mode}')
    if mode == 'none' or len(sentences) < 2:
        return torch.zeros_like(sentences)

    stable = sentences.float() if sentences.dtype in (torch.float16, torch.bfloat16) else sentences
    with torch.autocast(sentences.device.type, enabled=False):
        if mode == 'dct':
            detail = dct_detail(stable)
        elif mode == 'wavelet':
            detail = haar_detail(stable)
        else:
            detail = (dct_detail(stable) + haar_detail(stable)) / 2
    return detail.to(sentences.dtype)
