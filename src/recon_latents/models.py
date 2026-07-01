"""Small latent transition baselines."""

from __future__ import annotations

import torch
import torch.nn.functional as F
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


class ActionAffineWarpOnly(nn.Module):
    """Action-conditioned SIM(2)-style affine warp without residual correction.

    PyTorch affine_grid theta maps output coordinates to input coordinates, so
    physical signs are intentionally learned from data rather than hard-coded.
    """

    def __init__(
        self,
        action_dim: int = 2,
        hidden_dim: int = 64,
        rotation_bound: float = 0.35,
        log_scale_bound: float = 0.10,
        translation_bound: float = 0.35,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.rotation_bound = rotation_bound
        self.log_scale_bound = log_scale_bound
        self.translation_bound = translation_bound
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )
        nn.init.zeros_(self.action_mlp[-1].weight)
        nn.init.zeros_(self.action_mlp[-1].bias)

    def warp_params(self, action_t: torch.Tensor) -> torch.Tensor:
        raw = self.action_mlp(action_t)
        bounded = torch.tanh(raw)
        bounds = torch.tensor(
            [self.rotation_bound, self.log_scale_bound, self.translation_bound, self.translation_bound],
            device=action_t.device,
            dtype=action_t.dtype,
        )
        return bounded * bounds

    def theta_from_params(self, params: torch.Tensor) -> torch.Tensor:
        rotation, log_scale, tx, ty = params.unbind(dim=1)
        scale = torch.exp(log_scale)
        cos_r = torch.cos(rotation) * scale
        sin_r = torch.sin(rotation) * scale
        theta = torch.zeros(params.shape[0], 2, 3, device=params.device, dtype=params.dtype)
        theta[:, 0, 0] = cos_r
        theta[:, 0, 1] = -sin_r
        theta[:, 1, 0] = sin_r
        theta[:, 1, 1] = cos_r
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        return theta

    def warp(self, z_t: torch.Tensor, action_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        params = self.warp_params(action_t)
        theta = self.theta_from_params(params)
        grid = F.affine_grid(theta, size=z_t.shape, align_corners=False)
        z_warp = F.grid_sample(z_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return z_warp, params, theta

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        z_warp, _, _ = self.warp(z_t, action_t)
        return z_warp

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


class ActionAffineWarpResidualActionCondV1A0Split(nn.Module):
    """AWR-WM A0 split conditioning: 3D warp action, 9D FiLM action features."""

    def __init__(
        self,
        channels: int = 384,
        warp_action_dim: int = 3,
        film_action_dim: int = 9,
        hidden_dim: int = 96,
        num_groups: int = 8,
        warp_hidden_dim: int = 64,
        rotation_bound: float = 0.35,
        log_scale_bound: float = 0.10,
        translation_bound: float = 0.35,
    ) -> None:
        super().__init__()
        if warp_action_dim != 3:
            raise ValueError(f"A0-split expects warp_action_dim=3, got {warp_action_dim}")
        if film_action_dim < warp_action_dim:
            raise ValueError("film_action_dim must include the leading warp action features")
        self.channels = channels
        self.warp_action_dim = warp_action_dim
        self.film_action_dim = film_action_dim
        self.hidden_dim = hidden_dim
        self.warp = ActionAffineWarpOnly(
            action_dim=warp_action_dim,
            hidden_dim=warp_hidden_dim,
            rotation_bound=rotation_bound,
            log_scale_bound=log_scale_bound,
            translation_bound=translation_bound,
        )
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(film_action_dim, hidden_dim),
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

    def split_actions(self, action_features_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if action_features_t.ndim != 2:
            raise ValueError(f"expected per-step action features [B, A], got {tuple(action_features_t.shape)}")
        if action_features_t.shape[1] != self.film_action_dim:
            raise ValueError(f"expected film_action_dim={self.film_action_dim}, got {action_features_t.shape[1]}")
        return action_features_t[:, : self.warp_action_dim], action_features_t

    def correction(self, z_warp: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.in_proj(z_warp))
        gamma, beta = self.film_mlp(film_features_t).chunk(2, dim=1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.out_proj(self.act(h))

    def forward(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> torch.Tensor:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, _, _ = self.warp.warp(z_t, warp_action_t)
        return z_warp + self.alpha * self.correction(z_warp, film_features_t)

    def forward_with_diagnostics(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> dict[str, torch.Tensor]:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, params, theta = self.warp.warp(z_t, warp_action_t)
        correction = self.correction(z_warp, film_features_t)
        pred = z_warp + self.alpha * correction
        return {"pred": pred, "z_warp": z_warp, "params": params, "theta": theta, "correction": correction}

    def rollout(self, z_t: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        if action_features.ndim != 3:
            raise ValueError(f"expected action features [B, H, A], got {tuple(action_features.shape)}")
        current = z_t
        preds = []
        for t in range(action_features.shape[1]):
            current = self(current, action_features[:, t])
            preds.append(current)
        return torch.stack(preds, dim=1)


class ActionCondV1SpatialResidualBlock(nn.Module):
    """Small depthwise-separable FiLM residual block for A3_small."""

    def __init__(self, hidden_dim: int = 96, film_action_dim: int = 9, num_groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_dim)
        self.depthwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.pointwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(film_action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.act = nn.SiLU()
        self.block_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)

    def forward(self, h: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        residual = h
        x = self.depthwise(self.norm1(h))
        x = self.pointwise(self.act(x))
        x = self.norm2(x)
        gamma, beta = self.film_mlp(film_features_t).chunk(2, dim=1)
        x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return residual + self.block_scale * self.act(x)


class ActionAffineWarpResidualActionCondV1A3Small(nn.Module):
    """A0 split conditioning with a deeper lightweight spatial residual branch."""

    def __init__(
        self,
        channels: int = 384,
        warp_action_dim: int = 3,
        film_action_dim: int = 9,
        hidden_dim: int = 96,
        residual_depth: int = 2,
        num_groups: int = 8,
        warp_hidden_dim: int = 64,
        rotation_bound: float = 0.35,
        log_scale_bound: float = 0.10,
        translation_bound: float = 0.35,
    ) -> None:
        super().__init__()
        if warp_action_dim != 3:
            raise ValueError(f"A3-small expects warp_action_dim=3, got {warp_action_dim}")
        if film_action_dim < warp_action_dim:
            raise ValueError("film_action_dim must include the leading warp action features")
        self.channels = channels
        self.warp_action_dim = warp_action_dim
        self.film_action_dim = film_action_dim
        self.hidden_dim = hidden_dim
        self.residual_depth = residual_depth
        self.warp = ActionAffineWarpOnly(
            action_dim=warp_action_dim,
            hidden_dim=warp_hidden_dim,
            rotation_bound=rotation_bound,
            log_scale_bound=log_scale_bound,
            translation_bound=translation_bound,
        )
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ActionCondV1SpatialResidualBlock(
                    hidden_dim=hidden_dim,
                    film_action_dim=film_action_dim,
                    num_groups=num_groups,
                )
                for _ in range(residual_depth)
            ]
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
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

    def split_actions(self, action_features_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if action_features_t.ndim != 2:
            raise ValueError(f"expected per-step action features [B, A], got {tuple(action_features_t.shape)}")
        if action_features_t.shape[1] != self.film_action_dim:
            raise ValueError(f"expected film_action_dim={self.film_action_dim}, got {action_features_t.shape[1]}")
        return action_features_t[:, : self.warp_action_dim], action_features_t

    def correction(self, z_warp: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z_warp)
        for block in self.blocks:
            h = block(h, film_features_t)
        return self.out_proj(self.act(h))

    def forward(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> torch.Tensor:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, _, _ = self.warp.warp(z_t, warp_action_t)
        return z_warp + self.alpha * self.correction(z_warp, film_features_t)

    def forward_with_diagnostics(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> dict[str, torch.Tensor]:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, params, theta = self.warp.warp(z_t, warp_action_t)
        correction = self.correction(z_warp, film_features_t)
        pred = z_warp + self.alpha * correction
        return {"pred": pred, "z_warp": z_warp, "params": params, "theta": theta, "correction": correction}

    def rollout(self, z_t: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        if action_features.ndim != 3:
            raise ValueError(f"expected action features [B, H, A], got {tuple(action_features.shape)}")
        current = z_t
        preds = []
        for t in range(action_features.shape[1]):
            current = self(current, action_features[:, t])
            preds.append(current)
        return torch.stack(preds, dim=1)


class ActionCondV1TokenLiteBlock(nn.Module):
    """Depthwise + channel-MLP block with per-step ActionCond-v1 FiLM."""

    def __init__(self, dim: int = 128, film_action_dim: int = 9, num_groups: int = 8, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(film_action_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),
        )
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=dim)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_ratio * dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mlp_ratio * dim, dim, kernel_size=1),
        )
        self.act = nn.SiLU()
        self.block_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)
        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)

    def forward(self, x: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.act(self.norm1(self.depthwise(x)))
        gamma, beta = self.film_mlp(film_features_t).chunk(2, dim=1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.channel_mlp(self.norm2(h))
        return residual + self.block_scale * h


class ActionCondV1TokenLiteAdapter(nn.Module):
    """Small patch-token compatible adapter for A3 residual corrections."""

    def __init__(
        self,
        channels: int = 384,
        adapter_dim: int = 128,
        film_action_dim: int = 9,
        adapter_blocks: int = 2,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if adapter_dim % num_groups != 0:
            raise ValueError(f"adapter_dim={adapter_dim} must be divisible by num_groups={num_groups}")
        self.channels = channels
        self.adapter_dim = adapter_dim
        self.film_action_dim = film_action_dim
        self.adapter_blocks = adapter_blocks
        self.reduce = nn.Conv2d(channels, adapter_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ActionCondV1TokenLiteBlock(
                    dim=adapter_dim,
                    film_action_dim=film_action_dim,
                    num_groups=num_groups,
                )
                for _ in range(adapter_blocks)
            ]
        )
        self.expand = nn.Conv2d(adapter_dim, channels, kernel_size=1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, z_warp: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        if film_features_t.ndim != 2 or film_features_t.shape[1] != self.film_action_dim:
            raise ValueError(f"expected film features [B, {self.film_action_dim}], got {tuple(film_features_t.shape)}")
        h = self.reduce(z_warp)
        for block in self.blocks:
            h = block(h, film_features_t)
        return self.expand(h)


class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
    """A3_small plus a zero-warm-start TokenLite adapter before the absolute output."""

    def __init__(
        self,
        channels: int = 384,
        warp_action_dim: int = 3,
        film_action_dim: int = 9,
        hidden_dim: int = 96,
        residual_depth: int = 2,
        adapter_dim: int = 128,
        adapter_blocks: int = 2,
        num_groups: int = 8,
        warp_hidden_dim: int = 64,
        rotation_bound: float = 0.35,
        log_scale_bound: float = 0.10,
        translation_bound: float = 0.35,
        base_norm_blend_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        if warp_action_dim != 3:
            raise ValueError(f"A3-tokenlite expects warp_action_dim=3, got {warp_action_dim}")
        if film_action_dim < warp_action_dim:
            raise ValueError("film_action_dim must include the leading warp action features")
        self.channels = channels
        self.warp_action_dim = warp_action_dim
        self.film_action_dim = film_action_dim
        self.hidden_dim = hidden_dim
        self.residual_depth = residual_depth
        self.adapter_dim = adapter_dim
        self.adapter_blocks = adapter_blocks
        self.base_norm_blend_gamma = float(base_norm_blend_gamma)
        self.warp = ActionAffineWarpOnly(
            action_dim=warp_action_dim,
            hidden_dim=warp_hidden_dim,
            rotation_bound=rotation_bound,
            log_scale_bound=log_scale_bound,
            translation_bound=translation_bound,
        )
        self.in_proj = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ActionCondV1SpatialResidualBlock(
                    hidden_dim=hidden_dim,
                    film_action_dim=film_action_dim,
                    num_groups=num_groups,
                )
                for _ in range(residual_depth)
            ]
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.tokenlite = ActionCondV1TokenLiteAdapter(
            channels=channels,
            adapter_dim=adapter_dim,
            film_action_dim=film_action_dim,
            adapter_blocks=adapter_blocks,
            num_groups=num_groups,
        )
        self.tokenlite_scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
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

    def split_actions(self, action_features_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if action_features_t.ndim != 2:
            raise ValueError(f"expected per-step action features [B, A], got {tuple(action_features_t.shape)}")
        if action_features_t.shape[1] != self.film_action_dim:
            raise ValueError(f"expected film_action_dim={self.film_action_dim}, got {action_features_t.shape[1]}")
        return action_features_t[:, : self.warp_action_dim], action_features_t

    def base_correction(self, z_warp: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z_warp)
        for block in self.blocks:
            h = block(h, film_features_t)
        return self.out_proj(self.act(h))

    def correction(self, z_warp: torch.Tensor, film_features_t: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.base_correction(z_warp, film_features_t) + self.tokenlite_scale * self.tokenlite(
            z_warp,
            film_features_t,
        )

    def apply_base_norm_blend(self, raw: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        gamma = self.base_norm_blend_gamma
        if gamma <= 0.0:
            return raw
        raw_norm = torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp_min(1e-8)
        base_norm = torch.linalg.vector_norm(base, dim=1, keepdim=True)
        new_norm = (1.0 - gamma) * raw_norm + gamma * base_norm
        scale = torch.clamp(new_norm / raw_norm, min=0.75, max=1.50)
        return raw * scale

    def forward(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> torch.Tensor:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, _, _ = self.warp.warp(z_t, warp_action_t)
        base = z_warp + self.alpha * self.base_correction(z_warp, film_features_t)
        raw = base + self.tokenlite_scale * self.tokenlite(z_warp, film_features_t)
        return self.apply_base_norm_blend(raw, base)

    def forward_with_diagnostics(self, z_t: torch.Tensor, action_features_t: torch.Tensor) -> dict[str, torch.Tensor]:
        warp_action_t, film_features_t = self.split_actions(action_features_t)
        z_warp, params, theta = self.warp.warp(z_t, warp_action_t)
        base = self.base_correction(z_warp, film_features_t)
        adapter = self.tokenlite(z_warp, film_features_t)
        base_pred = z_warp + self.alpha * base
        raw = base_pred + self.tokenlite_scale * adapter
        pred = self.apply_base_norm_blend(raw, base_pred)
        return {
            "pred": pred,
            "raw_pred": raw,
            "base_pred": base_pred,
            "z_warp": z_warp,
            "params": params,
            "theta": theta,
            "base_correction": base,
            "tokenlite_correction": adapter,
            "correction": self.alpha * base + self.tokenlite_scale * adapter,
        }

    def rollout(self, z_t: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        if action_features.ndim != 3:
            raise ValueError(f"expected action features [B, H, A], got {tuple(action_features.shape)}")
        current = z_t
        preds = []
        for t in range(action_features.shape[1]):
            current = self(current, action_features[:, t])
            preds.append(current)
        return torch.stack(preds, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
