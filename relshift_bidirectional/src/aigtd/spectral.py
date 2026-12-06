"""Parameter-free frequency details aligned to the BERT sentence sequence."""

import math

import torch


BIDIRECTIONAL_MODE = 'bidirectional_dct_wavelet'
BIDIRECTIONAL_WINDOW = 8
BIDIRECTIONAL_BANDS = ('dct_left', 'dct_right', 'haar_left', 'haar_right')
SPECTRAL_MODES = ('none', 'dct', 'wavelet', 'dct_wavelet', BIDIRECTIONAL_MODE)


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
    if mode not in ('none', 'dct', 'wavelet', 'dct_wavelet'):
        raise ValueError(f'Expected a whole-document spectral mode, got {mode}')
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


class BidirectionalSpectralDetails(torch.nn.Module):
    """Four sentence-aligned details in the order given by BIDIRECTIONAL_BANDS.

    For each sentence, evaluate the last reconstructed sample of the high DCT-II
    modes (4..7) and the finest Haar detail in an eight-sentence trailing window.
    Reversing the document and reapplying the causal filters gives the leading
    window. Missing sentences repeat the nearest document endpoint.
    """

    def __init__(self):
        super().__init__()
        width = BIDIRECTIONAL_WINDOW
        positions = torch.arange(width, dtype=torch.float64) + 0.5
        frequencies = torch.arange(width // 2, width, dtype=torch.float64)
        basis = math.sqrt(2 / width) * torch.cos((math.pi / width) * frequencies[:, None] * positions)
        endpoint_filter = basis[:, -1] @ basis
        # A zero-DC filter can be applied to increments with suffix-sum weights.
        # In this form replicated padding has exactly zero contribution.
        increment_filter = endpoint_filter[1:].flip(0).cumsum(0).flip(0)
        self.register_buffer('dct_increment_filter', increment_filter, persistent=False)

    def _trailing_details(self, increments):
        width = BIDIRECTIONAL_WINDOW - 1
        padding = increments.new_zeros(width, increments.shape[1])
        windows = torch.cat((padding, increments)).unfold(0, width, 1)
        dct = windows @ self.dct_increment_filter.to(increments.dtype)
        haar = torch.cat((padding[:1], increments * 0.5))
        return dct, haar

    def forward(self, sentences):
        if sentences.ndim != 2 or len(sentences) == 0:
            raise ValueError('Expected a nonempty [sentences, hidden] document')
        with torch.autocast(sentences.device.type, enabled=False):
            stable = sentences.float() if sentences.dtype in (torch.float16, torch.bfloat16) else sentences
            increments = stable[1:] - stable[:-1]
            dct_left, haar_left = self._trailing_details(increments)
            dct_reversed, haar_reversed = self._trailing_details(-increments.flip(0))
            bands = (dct_left, dct_reversed.flip(0), haar_left, haar_reversed.flip(0))
            return tuple(band.to(sentences.dtype) for band in bands)
