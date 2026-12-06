"""Convenience adapter for ``timm`` Vision Transformers and Probly sampling."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class ProblyViT:
    """Expose MC-dropout probabilities and ViT-Shapley token predictions.

    Images are RGB arrays in ``(N, H, W, 3)`` layout and ``[0, 1]`` range. ``active_patches``
    is a boolean ``(N, P)`` mask in row-major patch order. Inactive patch tokens are removed
    before the transformer blocks, following the ViT-Shapley coalition semantics.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        num_samples: int = 8,
        dropout_p: float = 0.1,
        device: str | torch.device | None = None,
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
    ) -> None:
        """Prepare a timm ViT for stochastic inference without loading weights."""
        from probly.transformation import dropout

        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_samples = num_samples
        self.model = dropout(model, p=dropout_p).to(self.device).eval()
        # timm defaults these rates to zero. Set all named ViT dropout points to the requested
        # rate; the normal module-mode toggle below activates them only during MC sampling.
        for name, module in list(self.model.named_modules()):
            if name.rsplit(".", 1)[-1] in {"attn_drop", "proj_drop", "pos_drop"} and isinstance(module, nn.Dropout):
                module.p = dropout_p
        self.mean = torch.tensor(mean, device=self.device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, -1, 1, 1)

    def _images(self, images: Any) -> torch.Tensor:
        x = torch.as_tensor(images, dtype=torch.float32, device=self.device)
        if x.ndim != 4:
            raise ValueError("images must have shape (N, H, W, C) or (N, C, H, W)")
        if x.shape[-1] in (1, 3, 4):
            x = x[..., :3].permute(0, 3, 1, 2)
        return (x - self.mean) / self.std

    @staticmethod
    def _set_dropout_training(model: nn.Module, enabled: bool) -> None:
        model.eval()
        for module in model.modules():
            if isinstance(module, nn.modules.dropout._DropoutNd):
                module.train(enabled)

    def _tokens_forward(self, x: torch.Tensor, active_patches: Any) -> torch.Tensor:
        model = self.model
        required = ("patch_embed", "_pos_embed", "blocks", "norm", "forward_head")
        if not all(hasattr(model, attr) for attr in required):
            raise TypeError("model must expose the standard timm VisionTransformer feature API")
        patch_tokens = model.patch_embed(x)
        if patch_tokens.ndim != 3:
            raise ValueError("patch_embed must return (N, P, D) tokens")
        mask = torch.as_tensor(active_patches, dtype=torch.bool, device=x.device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        batch, patches, _ = patch_tokens.shape
        if mask.shape != (batch, patches):
            raise ValueError(f"active_patches must have shape {(batch, patches)}, got {tuple(mask.shape)}")
        # Add class/register tokens and position embeddings using timm's own implementation,
        # then retain the prefix tokens and selected spatial tokens for each image.
        tokens = model._pos_embed(patch_tokens)
        prefix_count = tokens.shape[1] - patches
        compact = [
            torch.cat(
                (tokens[i : i + 1, :prefix_count], tokens[i, prefix_count:][mask[i]].unsqueeze(0)),
                dim=1,
            )
            for i in range(batch)
        ]
        # Keep inference batched when every image has the same coalition size.
        if len({item.shape[1] for item in compact}) == 1:
            tokens = torch.cat(compact, dim=0)
            for block in model.blocks:
                tokens = block(tokens)
            return model.forward_head(model.norm(tokens))
        logits = []
        for item in compact:
            for block in model.blocks:
                item = block(item)
            logits.append(model.forward_head(model.norm(item)))
        return torch.cat(logits, dim=0)

    @torch.no_grad()
    def predict_tokens(self, images: Any, active_patches: Any) -> np.ndarray:
        """Return logits after removing inactive patch tokens before transformer blocks."""
        self._set_dropout_training(self.model, False)
        return self._tokens_forward(self._images(images), active_patches).cpu().numpy()

    @torch.no_grad()
    def predict_token_samples(self, images: Any, active_patches: Any, num_samples: int | None = None) -> np.ndarray:
        """Return stochastic token-dropped logits with shape ``(N, M, C)``."""
        count = self.num_samples if num_samples is None else num_samples
        if count < 1:
            raise ValueError("num_samples must be positive")
        self._set_dropout_training(self.model, True)
        try:
            logits = torch.stack(
                [self._tokens_forward(self._images(images), active_patches) for _ in range(count)], dim=1
            )
            return logits.cpu().numpy()
        finally:
            self._set_dropout_training(self.model, False)

    @torch.no_grad()
    def predict(self, images: Any, *, num_samples: int | None = None) -> np.ndarray:
        """Return normalized probabilities with shape ``(N, M, C)``."""
        count = self.num_samples if num_samples is None else num_samples
        if count < 1:
            raise ValueError("num_samples must be positive")
        x = self._images(images)
        self._set_dropout_training(self.model, True)
        try:
            logits = torch.stack([self.model(x) for _ in range(count)], dim=1)
        finally:
            self._set_dropout_training(self.model, False)
        return logits.softmax(dim=-1).cpu().numpy()


def build_probly_vit(model: nn.Module, **kwargs: Any) -> ProblyViT:
    """Wrap an already constructed timm ViT (use ``pretrained=False`` for local tests)."""
    return ProblyViT(model, **kwargs)


__all__ = ["ProblyViT", "build_probly_vit"]
