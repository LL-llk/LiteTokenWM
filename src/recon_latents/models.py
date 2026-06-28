"""Small latent transition baselines."""

from __future__ import annotations

import torch
from torch import nn


class IdentityBaseline(nn.Module):
    """No-parameter baseline: predict future latents as the current latent."""

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor | None = None) -> torch.Tensor:
        return z_t

    def rollout(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        horizon = actions.shape[1]
        return z_t[:, None].expand(-1, horizon, -1, -1, -1)


class NoActionResidualBaseline(nn.Module):
    """Small residual transition baseline with no action input."""

    def __init__(self, channels: int = 384, hidden_dim: int = 128) -> None:
        super().__init__()
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor | None = None) -> torch.Tensor:
        delta = self.out_proj(self.act(self.in_proj(z_t)))
        return z_t + delta

    def rollout(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        current = z_t
        preds = []
        for _ in range(actions.shape[1]):
            current = self(current, None)
            preds.append(current)
        return torch.stack(preds, dim=1)


class Conv1x1FiLMResidualBaseline(nn.Module):
    """Tiny action-conditioned residual transition model for DINO patch grids."""

    def __init__(self, channels: int = 384, action_dim: int = 3, hidden_dim: int = 128) -> None:
        super().__init__()
        self.channels = channels
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.act = nn.GELU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        x = self.act(self.in_proj(z_t))
        gamma, beta = self.action_mlp(action_t).chunk(2, dim=1)
        x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        delta = self.out_proj(self.act(x))
        return z_t + delta

    def rollout(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        current = z_t
        preds = []
        for t in range(actions.shape[1]):
            current = self(current, actions[:, t])
            preds.append(current)
        return torch.stack(preds, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
