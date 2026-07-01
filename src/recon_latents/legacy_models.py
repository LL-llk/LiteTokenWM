"""Legacy latent transition models kept for checkpoint/report compatibility."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .models import ActionAffineWarpOnly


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


class NoActionWarpResidualControl(nn.Module):
    """Identity-warp residual control with lightweight 1x1 correction only."""

    def __init__(self, channels: int = 384, hidden_dim: int = 96, num_groups: int = 8) -> None:
        super().__init__()
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_dim)
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def correction(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.act(self.norm(self.in_proj(z_t))))

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor | None = None) -> torch.Tensor:
        return z_t + self.alpha * self.correction(z_t)

    def rollout(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        current = z_t
        preds = []
        for _ in range(actions.shape[1]):
            current = self(current, None)
            preds.append(current)
        return torch.stack(preds, dim=1)


class ActionAffineWarpResidual(nn.Module):
    """Action-induced affine warp plus lightweight action-FiLM residual correction."""

    def __init__(
        self,
        channels: int = 384,
        action_dim: int = 2,
        hidden_dim: int = 96,
        num_groups: int = 8,
        warp_hidden_dim: int = 64,
        rotation_bound: float = 0.35,
        log_scale_bound: float = 0.10,
        translation_bound: float = 0.35,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.warp = ActionAffineWarpOnly(
            action_dim=action_dim,
            hidden_dim=warp_hidden_dim,
            rotation_bound=rotation_bound,
            log_scale_bound=log_scale_bound,
            translation_bound=translation_bound,
        )
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def rotation_bound(self) -> float:
        return self.warp.rotation_bound

    @property
    def log_scale_bound(self) -> float:
        return self.warp.log_scale_bound

    @property
    def translation_bound(self) -> float:
        return self.warp.translation_bound

    def correction(self, z_warp: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.in_proj(z_warp))
        gamma, beta = self.film_mlp(action_t).chunk(2, dim=1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.out_proj(self.act(h))

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        z_warp, _, _ = self.warp.warp(z_t, action_t)
        return z_warp + self.alpha * self.correction(z_warp, action_t)

    def forward_with_diagnostics(self, z_t: torch.Tensor, action_t: torch.Tensor) -> dict[str, torch.Tensor]:
        z_warp, params, theta = self.warp.warp(z_t, action_t)
        correction = self.correction(z_warp, action_t)
        pred = z_warp + self.alpha * correction
        return {"pred": pred, "z_warp": z_warp, "params": params, "theta": theta, "correction": correction}

    def rollout(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        current = z_t
        preds = []
        for t in range(actions.shape[1]):
            current = self(current, actions[:, t])
            preds.append(current)
        return torch.stack(preds, dim=1)
