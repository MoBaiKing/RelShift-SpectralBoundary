"""Gated fusion of frozen-LM likelihood statistics into RelShift sentence states."""
import torch
from torch import nn


class LMFusion(nn.Module):
    """z' = z + g * p, p = MLP([x; x - mean_doc(x)]), g = sigmoid(W[z; p]).

    x are the K Qwen statistics standardized with train-only mean/std buffers. The
    document-centred copy mirrors RelShift's relative residual: it says how unusual a
    sentence's likelihood profile is within its own document. The last MLP layer is
    zero-initialized, so training starts exactly from the encoder-only model.
    """

    def __init__(self, num_features, hidden_size, width=256, centered=True):
        super().__init__()
        self.centered = centered  # ablation: False drops the document-centred half
        self.register_buffer('mean', torch.zeros(num_features))
        self.register_buffer('std', torch.ones(num_features))
        self.mlp = nn.Sequential(nn.Linear((2 if centered else 1) * num_features, width), nn.GELU(), nn.Linear(width, hidden_size))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gate = nn.Linear(2 * hidden_size, hidden_size)

    @torch.no_grad()
    def set_statistics(self, features):
        if features.ndim != 2 or features.shape[1] != len(self.mean) or len(features) < 2:
            raise ValueError('Expected [sentences, K] training features')
        self.mean.copy_(features.mean(0))
        self.std.copy_(features.std(0).clamp_min(1e-6))

    def forward(self, z, features):
        if features.shape != (len(z), len(self.mean)):
            raise ValueError('One feature row per visible sentence required')
        x = (features.to(z.dtype) - self.mean) / self.std
        p = self.mlp(torch.cat((x, x - x.mean(0, keepdim=True)), -1) if self.centered else x)
        g = torch.sigmoid(self.gate(torch.cat((z, p), -1)))
        return z + g * p
