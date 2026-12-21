"""Shared model architectures and checkpoint helpers for `test_model_loader*.py`."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from piper_loader import (
    ModelLoader,
    SafetensorsIndex,
    stream_blocks,
    use_block,
)
from tests._helpers import save_file


class FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None, *, opt_bias: bool = False) -> None:
        super().__init__()
        h = dim if hidden is None else hidden
        self.fc1 = nn.Linear(dim, h, bias=False)
        self.fc2 = nn.Linear(h, dim, bias=False)
        if opt_bias:
            self.extra_bias = nn.Parameter(torch.empty(dim, device="meta"), requires_grad=False)
        else:
            self.extra_bias = None
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(torch.relu(self.fc1(x)))
        if self.extra_bias is not None and self.extra_bias.device.type != "meta":
            out = out + self.extra_bias
        return out


class HybridDit(nn.Module):
    def __init__(self, dim: int = 16, n_double: int = 3, n_single: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False)
        self.double_blocks = nn.ModuleList(
            [FeedForwardBlock(dim, dim * 2) for _ in range(n_double)]
        )
        self.single_blocks = nn.ModuleList([FeedForwardBlock(dim, dim) for _ in range(n_single)])
        self.head = nn.Linear(dim, dim, bias=False)
        # Unbound buffer (e.g. precomputed RoPE table) that ModelLoader must leave untouched.
        self.register_buffer("rope_scale", torch.full((1, dim), 0.75))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
        with use_block(self.embed, loader):
            h = self.embed(x) * self.rope_scale
        for blk in stream_blocks(self.double_blocks, loader, prefetch=self.single_blocks):
            h = h + blk(h)
        for blk in stream_blocks(self.single_blocks, loader, prefetch=self.head):
            h = h + blk(h)
        with use_block(self.head, loader):
            return self.head(h)


class ThreeBlockLinear(nn.Module):
    def __init__(self, in_f: int = 64, rows: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(in_f, rows, bias=False) for _ in range(3)])


class LayerWithPle(nn.Module):
    def __init__(self, dim: int = 32, vocab: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.ple = nn.Embedding(vocab, dim)


class HybridPleModel(nn.Module):
    def __init__(self, n_layers: int = 3, dim: int = 32, vocab: int = 16) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim, bias=False)
        self.layers = nn.ModuleList([LayerWithPle(dim=dim, vocab=vocab) for _ in range(n_layers)])


def save_model_weights(
    model: nn.Module, path: Path, extra: dict[str, torch.Tensor] | None = None
) -> SafetensorsIndex:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k != "rope_scale"}
    if extra:
        sd.update(extra)
    save_file(sd, path)
    return SafetensorsIndex.open(path)
