from __future__ import annotations

import math

import torch
import torch.nn as nn


class RetrievalAdapter(nn.Module):
    """Cross-attend query tokens to a small bank of retrieved demo tokens."""

    def __init__(self, hidden_dim, adapter_dim, num_heads, zero_init=True, dropout=0.0):
        super().__init__()
        if adapter_dim % num_heads != 0:
            raise ValueError("retrieval_adapter_dim must be divisible by retrieval_adapter_heads")

        self.hidden_dim = hidden_dim
        self.adapter_dim = adapter_dim
        self.num_heads = num_heads
        self.head_dim = adapter_dim // num_heads

        self.query_norm = nn.LayerNorm(hidden_dim)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, adapter_dim)
        self.k_proj = nn.Linear(hidden_dim, adapter_dim)
        self.v_proj = nn.Linear(hidden_dim, adapter_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(adapter_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        init_gate = 0.0 if zero_init else 1.0
        self.gate = nn.Parameter(torch.tensor(init_gate, dtype=torch.float32))

    def _reshape_heads(self, x):
        batch_size, token_num, _ = x.shape
        x = x.reshape(batch_size, token_num, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    def forward(self, query_tokens, demo_tokens):
        if demo_tokens is None or demo_tokens.numel() == 0:
            return query_tokens

        q = self._reshape_heads(self.q_proj(self.query_norm(query_tokens)))
        k = self._reshape_heads(self.k_proj(self.context_norm(demo_tokens)))
        v = self._reshape_heads(self.v_proj(self.context_norm(demo_tokens)))

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        fused = torch.matmul(attn, v)
        fused = fused.permute(0, 2, 1, 3).contiguous()
        fused = fused.reshape(query_tokens.shape[0], query_tokens.shape[1], self.adapter_dim)
        fused = self.out_proj(fused)
        return query_tokens + torch.tanh(self.gate) * fused
