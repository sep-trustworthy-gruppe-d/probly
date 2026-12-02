"""Turn a model into a representer of its uncertainty."""

from __future__ import annotations

import contextlib
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from flextype import RegistrationError, copy_explicit_registry_classes

from probly.predictor import (
    IterablePredictor,
    RandomPredictor,
    RandomRepresentationPredictor,
    RepresentationPredictor,
)
from probly.representer._representer import Representer, representer
from probly.representer.sampler import SeededRepresenter, share_dropout_masks

if TYPE_CHECKING:
    from collections.abc import Callable


def uncertainty_representer(
    model: Any,  # noqa: ANN401
    method: str | Callable[..., Any] | None = "dropout",
    num_samples: int = 8,
    seed: int | None = 0,
    **method_kwargs: Any,  # noqa: ANN401
) -> Representer:
    """Turn a model into a representer of its uncertainty, e.g. for explanations.

    The model is transformed with a probly method (e.g. MC dropout or an ensemble) and wrapped in the
    representer that fits it: a sampler for random models, one prediction per member for ensembles,
    and the registered representer of other probly models such as a fitted Laplace approximation.
    Calling the representer on an input returns a ``Sample`` of the predictions, from which
    ``probly.quantification`` or explanation libraries such as ``shapiq`` compute the uncertainty.

    By default the representer is deterministic: every call draws the same random models (see
    :class:`~probly.representer.SeededRepresenter`) and every dropout layer, including those the model
    brings itself (e.g. in the classifier of VGG16), shares one mask across the batch. The same input
    then always has the same uncertainty, no matter which other inputs share its batch.

    Example:
        >>> rep = uncertainty_representer(vit, method="dropout", p=0.1, num_samples=8)
        >>> sample = rep(pixel_values)  # the logits of 8 random models
        >>> rep = uncertainty_representer(la, method=None, num_samples=20, pred_type="nn")  # Laplace

    Args:
        model: The model, e.g. any torch module or transformers model, or a probly predictor or
            representer with ``method=None``.
        method: The probly transformation, by name (``"dropout"``, ``"dropconnect"``,
            ``"ensemble"``, ...) or as a function. ``None`` keeps a model that is already a probly
            predictor (e.g. a fitted ``laplace.Laplace``) or representer.
        num_samples: The number of predictions of a random model per input. Ensembles predict once
            per member instead.
        seed: The seed of the random draws of every call (torch backend). ``None`` draws new random
            models for every call and keeps the model's own dropout layers as they are.
        **method_kwargs: Passed to the transformation, e.g. ``p=0.1`` for dropout or
            ``num_members=5`` for ensembles; dropout defaults to ``shared_mask=True``. With
            ``method=None`` they are passed to the representer, e.g. ``pred_type="nn"`` for Laplace.

    Returns:
        The representer of the model.

    Raises:
        ValueError: If ``method`` names no probly transformation.
    """
    from probly import transformation  # noqa: PLC0415 - transformations import the representers

    if method is not None:
        transform = getattr(transformation, method, None) if isinstance(method, str) else method
        if not callable(transform):
            msg = f"Unknown probly transformation: {method!r}."
            raise ValueError(msg)
        if transform is transformation.dropout:
            method_kwargs.setdefault("shared_mask", True)
        model = transform(model, **method_kwargs)
        method_kwargs = {}

    if isinstance(model, Representer):
        rep = model
    elif isinstance(model, IterablePredictor):
        rep = representer(model)  # one prediction per member; members may be random (Bayesian)
    elif isinstance(model, RepresentationPredictor) and not _is_random(model):
        return representer(model)  # deterministic: a model that predicts a distribution
    else:
        if seed is not None and _is_random(model):
            model = share_dropout_masks(model if method is not None else _copy(model))
        rep = representer(model, num_samples=num_samples, **method_kwargs)
    return rep if seed is None else SeededRepresenter(rep, seed=seed)


def _copy[T](model: T) -> T:
    """Copy a probly predictor with its registered predictor types (layers are replaced in place)."""
    copy = deepcopy(model)
    with contextlib.suppress(RegistrationError):
        copy_explicit_registry_classes(model, copy)
    return copy


def _is_random(model: object) -> bool:
    """Whether every prediction of the model is random (e.g. MC dropout or a Bayesian network)."""
    return isinstance(model, RandomPredictor | RandomRepresentationPredictor)
