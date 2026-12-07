"""Turn a model into a representer of its uncertainty."""

from __future__ import annotations

from copy import copy as shallow_copy
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any
import warnings

from probly.predictor import (
    IterablePredictor,
    RandomPredictor,
    RandomRepresentationPredictor,
    RepresentationPredictor,
)
from probly.representer._representer import Representer, representer
from probly.representer.sampler import Sampler, SeededRepresenter, batch_independent, fixed_rng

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
    :class:`~probly.representer.SeededRepresenter`), and the prediction of an input does not depend
    on the other inputs of its batch (see :func:`~probly.representer.sampler.batch_independent`):
    every dropout layer, including those the model brings itself (e.g. in the classifier of VGG16),
    shares one mask across the batch, and batch normalization runs in evaluation mode. The same input
    then always has the same uncertainty. The model passed in is never changed.

    Example:
        >>> rep = uncertainty_representer(vit, method="dropout", p=0.1, num_samples=8)
        >>> sample = rep(pixel_values)  # the logits of 8 random models
        >>> rep = uncertainty_representer(la, method=None, num_samples=20, pred_type="nn")  # Laplace

    Args:
        model: The model, e.g. any torch module or transformers model, or a probly predictor or
            representer with ``method=None``.
        method: The probly transformation, by name in any case (``"dropout"``, ``"dropconnect"``,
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
        ValueError: If ``method`` names no probly transformation (the message lists them) or
            ``num_samples`` is below 1.
        TypeError: If a model that is no probly model gets ``method=None``, or a representer gets
            further arguments.

    Warns:
        UserWarning: If ``seed`` is given for a random model whose backend cannot be seeded (only
            torch can); its representer then draws new random models for every call.
    """
    if num_samples < 1:
        msg = f"num_samples must be at least 1, got {num_samples}."
        raise ValueError(msg)
    model, method_kwargs = _prepare(model, method, seed, method_kwargs)

    if isinstance(model, Representer):
        rep = model
    elif isinstance(model, IterablePredictor):
        rep = representer(model)  # one prediction per member; members may be random (Bayesian)
    elif isinstance(model, RepresentationPredictor) and not _is_random(model):
        return representer(model)  # deterministic: a model that predicts a distribution
    else:
        rep = representer(model, num_samples=num_samples, **method_kwargs)
    return rep if seed is None else _seeded(rep, seed)


def _prepare(
    model: Any,  # noqa: ANN401
    method: str | Callable[..., Any] | None,
    seed: int | None,
    method_kwargs: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Transform and check the model; with a seed, make (a copy of) it batch independent.

    Returns the model and the arguments left for its representer.
    """
    if method is not None:
        model, method_kwargs = _transform(model, method, method_kwargs), {}
    elif isinstance(model, Representer):
        if method_kwargs:
            msg = f"A representer takes no further arguments, got {sorted(method_kwargs)}."
            raise TypeError(msg)
    elif not _has_representer(model):
        msg = (
            f"A {type(model).__name__} is no probly model, so it needs a method, e.g. "
            "method='dropout'. method=None is for a model that is already one, e.g. a fitted "
            "laplace.Laplace or a transformed model."
        )
        raise TypeError(msg)

    if seed is not None:  # the user's model stays as it is: a copy is changed, if anything
        if isinstance(model, Representer):
            model = _with_batch_independent_predictor(model)
        else:
            model = batch_independent(model, copy=method is None)
    return model, method_kwargs


def _seeded(rep: Representer, seed: int) -> Representer:
    """Fix the random draws of a representer, if its backend can be seeded."""
    if _supports_seed(rep.predictor):
        return SeededRepresenter(rep, seed=seed)
    if isinstance(rep, Sampler):
        warnings.warn(
            f"The random draws of a {type(rep.predictor).__name__} cannot be fixed by a seed, so "
            "every call draws new random models. Pass seed=None to silence this warning.",
            stacklevel=3,
        )
    return rep


def _transform(model: Any, method: str | Callable[..., Any], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
    """Apply a probly transformation, given by name (any case) or as a function."""
    from probly import transformation  # noqa: PLC0415 - transformations import the representers

    if isinstance(method, str):
        available = sorted(
            name for name in dir(transformation) if not name.startswith("_") and callable(getattr(transformation, name))
        )
        name = method.lower()
        if name not in available:
            close = get_close_matches(name, available, n=3)
            hint = f" Did you mean {', '.join(map(repr, close))}?" if close else ""
            msg = f"Unknown probly transformation: {method!r}.{hint} Available: {', '.join(available)}."
            raise ValueError(msg)
        method = getattr(transformation, name)
    if not callable(method):
        msg = f"method must be the name of a probly transformation or a function, got {method!r}."
        raise TypeError(msg)
    if method is transformation.dropout:
        kwargs.setdefault("shared_mask", True)
    return method(model, **kwargs)


def _has_representer(model: object) -> bool:
    """Whether probly can represent the model (a probly predictor such as a transformed model)."""
    return representer.dispatch(type(model), registry_meta_lookup=model) is not representer.dispatch(object)


def _supports_seed(predictor: object) -> bool:
    """Whether the random draws of the predictor's backend can be fixed (e.g. torch)."""
    if isinstance(predictor, list | tuple):
        return bool(predictor) and _supports_seed(predictor[0])
    return fixed_rng.dispatch(type(predictor)) is not fixed_rng.dispatch(object)


def _with_batch_independent_predictor(rep: Representer) -> Representer:
    """Return the representer with a batch independent predictor: a copy, if it must change."""
    if isinstance(rep, SeededRepresenter):
        inner = _with_batch_independent_predictor(rep.representer)
        if inner is rep.representer:
            return rep
        copy = shallow_copy(rep)
        copy.representer, copy.predictor = inner, inner.predictor
        return copy
    predictor = batch_independent(rep.predictor, copy=True)
    if predictor is rep.predictor:
        return rep
    copy = shallow_copy(rep)
    copy.predictor = predictor
    return copy


def _is_random(model: object) -> bool:
    """Whether every prediction of the model is random (e.g. MC dropout or a Bayesian network)."""
    return isinstance(model, RandomPredictor | RandomRepresentationPredictor)
