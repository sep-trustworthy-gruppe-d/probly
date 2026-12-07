"""Sampling preparation for torch."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.nn

from probly.layers.torch import DropConnectLinear, SharedMaskDropout

from ._common import CLEANUP_FUNCS, batch_independent, copy_predictor, fixed_rng, sampling_preparation_traverser

if TYPE_CHECKING:
    from collections.abc import Iterator

    from flextype.isinstance import LazyType

    from pytraverse import State


def _enforce_train_mode(obj: torch.nn.Module, state: State) -> tuple[torch.nn.Module, State]:
    if not obj.training:
        obj.train()
        state[CLEANUP_FUNCS].add(lambda: obj.train(False))
        return obj, state
    return obj, state


def register_forced_train_mode(cls: LazyType) -> None:
    """Register a class to be forced into train mode during sampling.

    This enables Monte Carlo sampling techniques like MC Dropout :cite:`galDropoutBayesian2016`
    or DropConnect :cite:`mobinyDropConnectEffective2021`.
    """
    sampling_preparation_traverser.register(cls, _enforce_train_mode)


register_forced_train_mode(
    torch.nn.Dropout
    | torch.nn.Dropout1d
    | torch.nn.Dropout2d
    | torch.nn.Dropout3d
    | torch.nn.AlphaDropout
    | torch.nn.FeatureAlphaDropout
    | DropConnectLinear
    | SharedMaskDropout,
)


@fixed_rng.register(torch.nn.Module)
@contextmanager
def torch_fixed_rng(predictor: torch.nn.Module, seed: int) -> Iterator[None]:
    """Seed torch on the CPU and the devices of the module, and restore the random state afterwards."""
    devices = sorted({p.device for p in predictor.parameters() if p.device.type != "cpu"}, key=str)
    device_type = devices[0].type if devices else "cuda"
    with torch.random.fork_rng(devices=devices, device_type=device_type):
        torch.manual_seed(seed)
        yield


class _TorchSharedChannelDropout(torch.nn.Module):
    """Channel dropout (as ``Dropout1d/2d/3d``) with one channel mask shared by the batch."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        shape = (x.shape[1],) + (1,) * (x.ndim - 2)  # (batch, channels, ...)
        keep = torch.rand(shape, dtype=x.dtype, device=x.device) >= self.p
        return x * keep / (1 - self.p)


register_forced_train_mode(_TorchSharedChannelDropout)

_CHANNEL_DROPOUT = (torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d)


@batch_independent.register(torch.nn.Module)
def torch_batch_independent(predictor: torch.nn.Module, *, copy: bool = False) -> torch.nn.Module:
    """Share the dropout masks across the batch and put the module into evaluation mode.

    ``torch.nn.Dropout`` becomes a :class:`SharedMaskDropout`, ``Dropout1d/2d/3d`` a channel dropout
    with one channel mask for the whole batch, both with the same ``p``. Evaluation mode fixes
    batch normalization; sampling switches the dropout layers on again. A module without such
    dropout layers that is already in evaluation mode is returned as it is.
    """
    per_input = (torch.nn.Dropout, *_CHANNEL_DROPOUT)
    modules = list(predictor.modules())
    if not any(m.training or type(m) in per_input for m in modules):
        return predictor
    if copy:
        predictor = copy_predictor(predictor)
    for parent in list(predictor.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is torch.nn.Dropout:
                setattr(parent, name, SharedMaskDropout(child.p))
            elif isinstance(child, _CHANNEL_DROPOUT):
                setattr(parent, name, _TorchSharedChannelDropout(child.p))
    return predictor.eval()
