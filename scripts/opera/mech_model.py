"""Additive logits for fixed item attributes, prior responses and local transfer."""

import torch
from torch import nn
from model import Opera

ARMS = ("item", "history", "both", "repeat", "local", "sham")


class Mechanism(Opera):
    def __init__(self, questions, name, h, drop, fusion, variant):
        super().__init__(questions, name, h, drop, fusion)
        if variant not in ARMS or questions.semantic is None or questions.missing.any():
            raise ValueError("requires a complete semantic table and registered arm")
        self.variant = variant
        raw = questions.semantic.weight.detach().clone()
        centered = raw - raw.mean(0)
        self.register_buffer("fixed", centered, persistent=False)
        if variant != "history":
            self.difficulty = nn.Parameter(torch.zeros(raw.size(1)))
        if variant != "item":
            self.ability = nn.Parameter(torch.tensor(0.5))
        if variant in ("repeat", "local", "sham"):
            self.repeat = nn.Parameter(torch.zeros(2))
        if variant in ("local", "sham"):
            order = torch.arange(len(raw))
            if variant == "sham":
                g = torch.Generator().manual_seed(421)
                idx = order
                while (idx == order).any():
                    idx = torch.randperm(len(raw), generator=g)
                raw = raw[idx]
            self.register_buffer(
                "graph", nn.functional.normalize(raw, dim=1), persistent=False
            )
            self.transfer = nn.Parameter(torch.tensor(0.5))

    def forward(self, q, r):
        logits = super().forward(q, r)
        if self.variant != "history":
            logits = logits + self.fixed[q[:, 1:]] @ self.difficulty
        if self.variant == "item":
            return logits
        y = r[:, :-1].float()
        n = torch.arange(1, q.size(1), device=q.device).float()
        # Prefix is strictly before the prediction target. A weak fixed Beta(3,1) prior.
        p = (y.cumsum(1) + 3) / (n + 4)
        logits = logits + self.ability * (torch.logit(p) - 1.09861229)
        if self.variant == "history" or self.variant == "both":
            return logits
        valid = n[:, None] >= n[None, :]
        match = q[:, 1:, None] == q[:, None, :-1]
        same = (match & valid).float()
        counts = torch.stack(
            (same @ (1 - y).unsqueeze(-1), same @ y.unsqueeze(-1)), dim=-1
        ).squeeze(-2)
        logits = logits + torch.log1p(counts) @ self.repeat
        if self.variant in ("local", "sham"):
            x = self.graph[q]
            sim = x[:, 1:] @ x[:, :-1].transpose(1, 2)
            ok = valid & ~match
            weights = (sim * 20).masked_fill(~ok, -1e9).softmax(-1) * ok
            local = (weights * (y[:, None, :] - p[:, :, None])).sum(-1)
            logits = logits + self.transfer * local
        return logits
