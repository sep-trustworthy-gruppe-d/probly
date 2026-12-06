"""Fast CPU coverage for the optional timm ViT bridge."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from pathlib import Path

pytest.importorskip("timm")

import timm

from vit_probly_bridge import build_probly_vit


def test_synthetic_timm_vit_sampling_and_token_drop():
    model = timm.create_model(
        "vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8,
        embed_dim=32, depth=1, num_heads=2, num_classes=3,
        drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
    )
    predictor = build_probly_vit(model, num_samples=2, dropout_p=0.2, device="cpu")
    images = np.random.default_rng(0).random((1, 32, 32, 3), dtype=np.float32)
    samples = predictor.predict(images)
    assert samples.shape == (1, 2, 3)
    np.testing.assert_allclose(samples.sum(axis=-1), 1.0, atol=1e-6)
    logits = predictor.predict_tokens(images, np.array([[1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]]))
    assert logits.shape == (1, 3)

    try:
        shapiq_experiments = Path(__file__).resolve().parents[3].parent / "shapiq" / "experiments" / "group-d_experiments"
        if shapiq_experiments.is_dir():
            import sys

            sys.path.insert(0, str(shapiq_experiments))
        from Tom import ProblyImageExplainer, ProblyModelWrapper
    except ImportError:
        pytest.skip("neighboring shapiq experiment package is not importable")
    wrapper = ProblyModelWrapper(predictor, num_samples=2)
    assert wrapper.predict_samples(images).shape == (1, 2, 3)
    explainer = ProblyImageExplainer(
        images[0], wrapper, notion="target_probability", segmentation="patches",
        grid=(4, 4), max_order=1, approximator="exact",
    )
    assert np.isfinite(explainer.game(np.ones((1, 16), dtype=bool))).all()
