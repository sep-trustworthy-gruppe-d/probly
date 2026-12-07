"""Convenience adapter for ``timm`` Vision Transformers and Probly sampling."""

from __future__ import annotations

import copy
import math
import tarfile
import urllib.request
from pathlib import Path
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
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_samples = num_samples
        # A zero rate means preserve the supplied model exactly. In particular, timm ViTs
        # may already have their own MC-dropout layers configured; prepending p=0 modules
        # needlessly changes RNG consumption and makes their samples disagree with direct
        # inference despite identical logits in eval mode.
        if dropout_p == 0:
            self.model = model.to(self.device).eval()
        else:
            from probly.transformation import dropout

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

    def _tokens_forward(self, x: torch.Tensor, active_patches: Any, batch_size: int = 64) -> torch.Tensor:
        """Run token-dropped inputs grouped by equal active-token count."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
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
        # Bucket by exact coalition size so every transformer call remains a dense batch.
        groups: dict[int, list[int]] = {}
        for i, count in enumerate(mask.sum(dim=1).tolist()):
            groups.setdefault(count, []).append(i)
        outputs, original_indices = [], []
        for coalition_size, indices in groups.items():
            if coalition_size == 0:
                # The empty coalition always contains only the CLS/prefix tokens. A single
                # prediction can be shared across all empty rows (also in MC-dropout mode).
                tokens = compact[indices[0]]
                for block in model.blocks:
                    tokens = block(tokens)
                prediction = model.forward_head(model.norm(tokens))
                outputs.append(prediction.expand(len(indices), -1))
                original_indices.extend(indices)
                continue
            for start in range(0, len(indices), batch_size):
                chunk_indices = indices[start : start + batch_size]
                tokens = torch.cat([compact[i] for i in chunk_indices], dim=0)
                for block in model.blocks:
                    tokens = block(tokens)
                outputs.append(model.forward_head(model.norm(tokens)))
                original_indices.extend(chunk_indices)
        # Restore coalition order after the bucketed forwards.
        joined = torch.cat(outputs, dim=0)
        order = torch.argsort(torch.as_tensor(original_indices, device=x.device))
        return joined.index_select(0, order)

    @torch.no_grad()
    def predict_tokens(self, images: Any, active_patches: Any, *, batch_size: int = 64) -> np.ndarray:
        """Return logits after removing inactive patch tokens before transformer blocks."""
        self._set_dropout_training(self.model, False)
        return self._tokens_forward(self._images(images), active_patches, batch_size).cpu().numpy()

    @torch.no_grad()
    def predict_token_samples(
        self, images: Any, active_patches: Any, num_samples: int | None = None,
        *, batch_size: int = 64, mc_chunk_size: int = 8,
    ) -> np.ndarray:
        """Return stochastic token-dropped logits with shape ``(N, M, C)``."""
        count = self.num_samples if num_samples is None else num_samples
        if count < 1:
            raise ValueError("num_samples must be positive")
        if mc_chunk_size < 1:
            raise ValueError("mc_chunk_size must be positive")
        self._set_dropout_training(self.model, True)
        try:
            x = self._images(images)
            logits = torch.stack([
                self._tokens_forward(x, active_patches, batch_size)
                for start in range(0, count, mc_chunk_size)
                for _ in range(min(mc_chunk_size, count - start))
            ], dim=1)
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
    """Wrap a timm ViT, optionally loading a fine-tuned surrogate checkpoint."""
    checkpoint_path = kwargs.pop("checkpoint_path", None)
    if checkpoint_path is not None:
        load_vit_surrogate(model, checkpoint_path)
    return ProblyViT(model, **kwargs)


def _image_loader(data_dir: str | Path | None, *, download: bool, image_size: int, batch_size: int):
    """Create an Imagenette or local ImageFolder loader with simple image augmentation."""
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    root = Path(data_dir) if data_dir is not None else Path(__file__).parent / "Pictures"
    if download:
        root.mkdir(parents=True, exist_ok=True)
        archive = root.parent / "imagenette2-160.tgz"
        if not (root / "imagenette2-160").is_dir():
            if not archive.exists():
                urllib.request.urlretrieve("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz", archive)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(root, filter="data")
        root = root / "imagenette2-160" / "train"
    transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    # Pictures may be a flat set of files; ImageFolder expects class subdirectories.
    try:
        dataset = datasets.ImageFolder(root, transform=transform)
    except (FileNotFoundError, RuntimeError):
        from PIL import Image
        from torch.utils.data import Dataset

        class FlatImages(Dataset):
            def __init__(self):
                self.paths = [p for p in root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            def __len__(self): return len(self.paths)
            def __getitem__(self, index): return transform(Image.open(self.paths[index]).convert("RGB")), 0
        dataset = FlatImages()
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)


def finetune_vit_surrogate(
    model: nn.Module,
    *,
    data_dir: str | Path | None = None,
    download: bool = False,
    epochs: int = 2,
    batch_size: int = 8,
    image_size: int = 224,
    super_grid: tuple[int, int] = (4, 4),
    learning_rate: float = 1e-5,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    max_steps: int | None = None,
) -> nn.Module:
    """Fine-tune a ViT on random patch coalitions using frozen full-image teacher logits.

    Args:
        model: Pretrained timm VisionTransformer; it is fine-tuned and returned.
        data_dir: ImageFolder root, or a flat image directory (defaults to local Pictures).
        download: Download and extract the small Imagenette2-160 training set.
        epochs: Number of training epochs.
        batch_size: Number of images per optimization step.
        image_size: Square crop size fed to the model.
        super_grid: Grid used to sample Shapley coalitions before expanding to patch tokens.
        learning_rate: AdamW learning rate.
        device: Training device, defaulting to CUDA when available.
        checkpoint_path: Checkpoint destination; defaults to the requested Tom/checkpoints path.
        max_steps: Optional step cap, useful for a one-step smoke test.

    Returns:
        The fine-tuned model.
    """
    if epochs < 1 or batch_size < 1 or min(super_grid) < 1:
        raise ValueError("epochs, batch_size, and super_grid dimensions must be positive")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    student = model.to(dev)
    teacher = copy.deepcopy(model).to(dev).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    bridge = ProblyViT(student, num_samples=1, dropout_p=0.0, device=dev)
    loader = _image_loader(data_dir, download=download, image_size=image_size, batch_size=batch_size)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate)
    patches = student.patch_embed.num_patches
    patch_grid = getattr(student.patch_embed, "grid_size", None)
    if patch_grid is None:
        side = int(math.sqrt(patches)); patch_grid = (side, side)
    ph, pw = int(patch_grid[0]), int(patch_grid[1])
    gh, gw = super_grid
    steps = 0
    student.train()
    for _ in range(epochs):
        for images, _labels in loader:
            images = images.to(dev)
            with torch.no_grad():
                teacher_logits = teacher(bridge._images(images)).softmax(dim=-1)
            n_super = gh * gw
            if n_super < 2:
                raise ValueError("super_grid must contain at least two cells")
            sizes = torch.randint(1, n_super, (len(images),), device=dev)
            masks = torch.zeros((len(images), n_super), dtype=torch.bool, device=dev)
            for i, size in enumerate(sizes.tolist()):
                masks[i, torch.randperm(n_super, device=dev)[:size]] = True
            row = torch.arange(ph, device=dev) * gh // ph
            col = torch.arange(pw, device=dev) * gw // pw
            cell_ids = (row[:, None] * gw + col[None, :]).reshape(-1)
            patch_masks = masks[:, cell_ids]
            student_logits = bridge._tokens_forward(bridge._images(images), patch_masks, batch_size)
            loss = torch.nn.functional.kl_div(
                student_logits.log_softmax(dim=-1), teacher_logits, reduction="batchmean"
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        if max_steps is not None and steps >= max_steps:
            break
    destination = Path(checkpoint_path) if checkpoint_path else Path(__file__).parent / "checkpoints" / "vit_surrogate.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.state_dict(), "model_name": getattr(model, "default_cfg", {}).get("architecture", None)}, destination)
    return student


def load_vit_surrogate(model: nn.Module, checkpoint_path: str | Path | None = None) -> nn.Module:
    """Load a fine-tuned surrogate checkpoint into an already constructed timm ViT."""
    path = Path(checkpoint_path) if checkpoint_path else Path(__file__).parent / "checkpoints" / "vit_surrogate.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved.get("model", saved))
    return model


__all__ = ["ProblyViT", "build_probly_vit", "finetune_vit_surrogate", "load_vit_surrogate"]
