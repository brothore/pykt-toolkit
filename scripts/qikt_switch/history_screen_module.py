"""Causal history features shared by the DKT and AKT screening arms."""
import torch
from torch import nn
from torch.nn import functional as F

MODES = {'local_history', 'past_timing'}


class HistoryCorrection(nn.Module):
    def __init__(self, backbone, num_concepts, mode, scale):
        super().__init__()
        if mode not in MODES or not 0 < scale <= 1:
            raise ValueError('Invalid history correction configuration')
        self.backbone = backbone
        self.mode = mode
        self.scale = scale
        # Preserve the backbone's initialization and dropout RNG sequence.
        with torch.random.fork_rng(devices=[]):
            self.concept = nn.Embedding(num_concepts, 8)
            self.head = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def features(self, responses, gaps):
        if self.mode == 'past_timing':
            return torch.stack([gaps[k].float().clamp_min(0).log1p() / 4
                                for k in ('rgaps', 'sgaps', 'pcounts')], dim=-1)
        # A row ending at history index i predicts target i+1.
        history = F.pad(responses.float(), (7, 0)).unfold(1, 8, 1)
        count = (torch.arange(responses.size(1), device=responses.device) + 1).clamp(max=8)
        valid_pairs = torch.arange(7, device=responses.device) >= (8 - count[:, None])
        flips = ((history[..., 1:] != history[..., :-1]) & valid_pairs).sum(-1)
        return torch.stack((history.sum(-1) / count, flips / (count - 1).clamp_min(1),
                            (count.float() / 8).expand_as(responses)), dim=-1)

    def correct(self, prediction, responses, concepts, gaps):
        probability = prediction[:, 1:]
        features = self.features(responses, gaps)
        inputs = torch.cat((features, self.concept(concepts), probability.unsqueeze(-1)), dim=-1)
        shift = self.scale * self.head(inputs).squeeze(-1).tanh()
        # Equivalent to adding a logit residual, with exact identity at zero.
        numerator = probability * shift.exp()
        corrected = numerator / (numerator + (1 - probability))
        return torch.cat((prediction[:, :1], corrected), 1)
