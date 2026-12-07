"""Model sampling and sample representer implementation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import contextlib
from copy import copy as shallow_copy, deepcopy
from typing import Any, Literal, cast, override

from flextype import RegistrationError, copy_explicit_registry_classes, flexdispatch

from probly.predictor import IterablePredictor, Predictor, RandomPredictor, RandomRepresentationPredictor, predict
from probly.representation import Representation
from probly.representation.sample import Sample, SampleFactory, create_sample
from probly.representer._representer import Representer, representer
from probly.traverse_nn import nn_compose
from probly.traverse_nn._common import FLATTEN_SEQUENTIAL
from pytraverse import CLONE, GlobalVariable, flexdispatch_traverser, function_traverser, traverse_with_state

type SamplingStrategy = Literal["sequential"]


sampling_preparation_traverser = flexdispatch_traverser[object](name="sampling_preparation_traverser")

CLEANUP_FUNCS = GlobalVariable[set[Callable[[], Any]]](name="CLEANUP_FUNCS")


@flexdispatch
def fixed_rng(predictor: object, seed: int) -> contextlib.AbstractContextManager[None]:
    """Return a context in which the random draws of a predictor are fixed by a seed.

    The global random state is restored when the context exits.

    Args:
        predictor: The predictor whose backend is seeded.
        seed: The seed of the random draws inside the context.

    Returns:
        The context manager.
    """
    msg = f"No seeded sampling registered for type {type(predictor)}"
    raise NotImplementedError(msg)


def get_sampling_predictor[**In, Out](
    predictor: Predictor[In, Out],
) -> tuple[Predictor[In, Out], Callable[[], None]]:
    """Get the predictor to be used for sampling."""
    sampling_predictor, state = traverse_with_state(
        predictor,
        nn_compose(sampling_preparation_traverser, function_traverser),
        init={CLONE: False, CLEANUP_FUNCS: set(), FLATTEN_SEQUENTIAL: False},
    )

    if sampling_predictor is not predictor:
        with contextlib.suppress(RegistrationError):
            copy_explicit_registry_classes(predictor, sampling_predictor)

    del predictor

    cleanup_funcs = state[CLEANUP_FUNCS]

    def cleanup() -> None:
        for func in cleanup_funcs:
            func()

    return sampling_predictor, cleanup


@IterablePredictor.register_factory
def sampler_factory[**In, Out](
    predictor: Predictor[In, Out],
    num_samples: int = 1,
    strategy: SamplingStrategy = "sequential",
) -> Callable[In, list[Out]]:
    """Sample multiple predictions from the predictor."""

    def sampler(*args: In.args, **kwargs: In.kwargs) -> list[Out]:
        sampling_predictor, cleanup = get_sampling_predictor(predictor)
        try:
            if strategy == "sequential":
                return [predict(sampling_predictor, *args, **kwargs) for _ in range(num_samples)]
        finally:
            cleanup()

        msg = f"Unknown sampling strategy: {strategy}"
        raise ValueError(msg)

    return sampler


@representer.register(IterablePredictor)
class IterableSampler[**In, Out, S: Sample](Representer[Any, In, Out, S]):
    """A sampler that creates representations from ensemble predictions."""

    sample_factory: SampleFactory[Out, S]
    sample_axis: int

    def __init__(
        self,
        predictor: IterablePredictor[In, Out],
        sample_factory: SampleFactory[Out, S] = create_sample,  # ty:ignore[invalid-parameter-default]
        sample_axis: int = -1,
    ) -> None:
        """Initialize the ensemble sampler.

        Args:
            predictor: The ensemble predictor.
            sample_factory: Factory to create the sample.
            sample_axis: The axis along which samples are organized.
        """
        super().__init__(predictor)
        self.sample_factory = sample_factory
        self.sample_axis = sample_axis

    def _predict(self, *args: In.args, **kwargs: In.kwargs) -> Iterable[Out]:
        """Predict multiple outputs from the ensemble predictor."""
        return predict(self.predictor, *args, **kwargs)

    def _create_sample(self, predictions: Iterable[Out]) -> S:
        """Create a sample from the ensemble predictions."""
        return self.sample_factory(predictions, sample_axis=self.sample_axis)

    @override
    def represent(self, *args: In.args, **kwargs: In.kwargs) -> S:
        """Sample from the ensemble predictor for a given input."""
        return self._create_sample(
            self._predict(*args, **kwargs),
        )


@representer.register(RandomPredictor | RandomRepresentationPredictor)
class Sampler[**In, Out, S: Sample](IterableSampler[In, Out, S]):
    """A representation predictor that creates representations from finite samples."""

    sampling_strategy: SamplingStrategy
    num_samples: int

    def __init__(
        self,
        predictor: RandomPredictor[In, Out],
        num_samples: int,
        sampling_strategy: SamplingStrategy = "sequential",
        sample_factory: SampleFactory[Out, S] = create_sample,  # ty:ignore[invalid-parameter-default]
        sample_axis: int = -1,
    ) -> None:
        """Initialize the sampler.

        Args:
            predictor: The predictor to be used for sampling.
            num_samples: The number of samples to draw.
            sampling_strategy: How the samples should be computed.
            sample_factory: Factory to create the sample.
            sample_axis: The axis along which samples are organized.
        """
        super().__init__(predictor, sample_factory, sample_axis)
        self.num_samples = num_samples
        self.sampling_strategy = sampling_strategy

    @override
    def _predict(self, *args: In.args, **kwargs: In.kwargs) -> Iterable[Out]:
        """Sample from the predictor for a given input."""
        return sampler_factory(
            self.predictor,
            num_samples=self.num_samples,
            strategy=self.sampling_strategy,
        )(*args, **kwargs)


def copy_predictor[T](predictor: T) -> T:
    """Copy a predictor together with the predictor types registered for it and its parts.

    probly registers predictor types for single objects, also for the parts of a predictor (e.g. the
    Dirichlet model inside a conformal predictor). A plain ``deepcopy`` loses them; here every copied
    object gets the registrations of its original.
    """
    memo: dict[int, Any] = {}
    copy = deepcopy(predictor, memo)
    originals = {id(original): original for original in memo.get(id(memo), [])}
    originals[id(predictor)] = predictor
    for key, copied in memo.items():
        original = originals.get(key)
        if original is not None and copied is not original:
            with contextlib.suppress(RegistrationError, TypeError):
                copy_explicit_registry_classes(original, copied)
    return copy


@flexdispatch
def batch_independent[T](predictor: T, *, copy: bool = False) -> T:
    """Make the predictions of a predictor independent of the other inputs of their batch.

    Two things let a prediction depend on its batch: dropout that draws one mask per input
    (models often bring such layers, e.g. the classifier of VGG16, and sampling switches them on),
    and batch normalization in training mode. Dropout layers are replaced by ones that share their
    mask across the batch, and the predictor is put into evaluation mode; sampling still switches
    the random layers on. A predictor that needs no change is returned as it is.

    Args:
        predictor: The predictor. Backends without an implementation are returned unchanged.
        copy: Whether to change a copy instead of the predictor itself. The copy is only made if
            something must change, because a copy can lose state that is bound to the original,
            e.g. predictor types registered for objects inside it.

    Returns:
        The batch independent predictor: the predictor itself, or a changed copy.
    """
    del copy  # without an implementation for the backend, nothing changes and nothing is copied
    return predictor


@batch_independent.register(list | tuple)
def _sequence_batch_independent[T: list | tuple](predictor: T, *, copy: bool = False) -> T:
    """Make every member of an ensemble given as a list batch independent."""
    members = [batch_independent(member, copy=copy) for member in predictor]
    if all(new is old for new, old in zip(members, predictor, strict=True)):
        return predictor
    result = shallow_copy(predictor) if copy else predictor
    if isinstance(result, tuple):
        return cast("T", type(result)(members))
    cast("list[Any]", result)[:] = members
    if result is not predictor:
        with contextlib.suppress(RegistrationError):
            copy_explicit_registry_classes(predictor, result)
    return result


@fixed_rng.register(list | tuple)
def _sequence_fixed_rng(predictor: list | tuple, seed: int) -> contextlib.AbstractContextManager[None]:
    """Seed the backend of the members of an ensemble given as a list (that of the first member)."""
    return fixed_rng(predictor[0], seed)


class SeededRepresenter[**In, R: Representation](Representer[Any, In, Any, R]):
    """Wrap a representer so that every call draws the same random numbers.

    Every call runs with the same seed, so a random representer (MC dropout, Laplace, ...) sees the
    same random models each time: repeated calls are reproducible, and inputs that are passed
    separately are compared under the same random models, which explanation methods such as Shapley
    values need. Combine it with random draws that do not depend on the batch (e.g.
    ``dropout(model, shared_mask=True)`` or Laplace with ``pred_type="nn"``) so that a prediction
    does not depend on the other inputs of its batch either. The global random state is left
    untouched.
    """

    representer: Representer[Any, In, Any, R]
    seed: int

    def __init__(self, representer: Representer[Any, In, Any, R], seed: int = 0) -> None:
        """Initialize the seeded representer.

        Args:
            representer: The representer to wrap.
            seed: The seed of the random draws of every call.
        """
        super().__init__(representer.predictor)
        self.representer = representer
        self.seed = seed

    @override
    def represent(self, *args: In.args, **kwargs: In.kwargs) -> R:
        """Build the representation of the wrapped representer with fixed random draws."""
        with fixed_rng(self.predictor, self.seed):
            return self.representer.represent(*args, **kwargs)
