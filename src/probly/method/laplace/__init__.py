"""Laplace approximation method."""

from __future__ import annotations

from probly.lazy_types import LAPLACE_BASE
from probly.representer._representer import representer
from probly.representer.sampler import fixed_rng


@fixed_rng.delayed_register(LAPLACE_BASE)
@representer.delayed_register(LAPLACE_BASE)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


__all__ = ["LaplaceRepresenter"]
