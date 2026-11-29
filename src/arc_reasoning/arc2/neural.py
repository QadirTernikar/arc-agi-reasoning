"""Optional candidate encoder. Train and validate separately before using its scores."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .dsl import PRIMITIVES, Program
from .task import Task


def tokenize(task: Task, program: Program) -> list[int]:
    tokens: list[int] = []
    for a, b in task.demos[:4]:
        for g in (a, b):
            tokens.extend([11, len(g) + 64, len(g[0]) + 64])
            tokens.extend(cell + 1 for row in g[:12] for cell in row[:12])
    for op in program.ops:
        tokens.append(12 + sorted(PRIMITIVES).index(op.name))
        tokens.extend(arg + 120 for arg in op.args)
    return tokens


class TransformerRanker(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.tokens = nn.Embedding(160, width, padding_idx=0)
        self.positions = nn.Embedding(1300, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 2, batch_first=True), num_layers=1
        )
        self.head = nn.Linear(width, 1)

    def forward(self, tokens: Any) -> Any:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.encoder(
            self.tokens(tokens) + self.positions(positions), src_key_padding_mask=tokens == 0
        )
        pooled = hidden.masked_fill((tokens == 0).unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / (tokens != 0).sum(dim=1, keepdim=True).clamp_min(1)
        return self.head(pooled).squeeze(-1)

    def scorer(self, task: Task) -> Any:
        device = self.tokens.weight.device

        @torch.inference_mode()
        def predict(program: Program) -> float:
            return float(self(torch.tensor([tokenize(task, program)], device=device)).item())

        self.eval()
        return predict
