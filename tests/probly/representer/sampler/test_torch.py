"""Tests for the seeded representer and uncertainty_representer with torch models."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from probly.representer import (  # noqa: E402
    IterableSampler,
    Representer,
    Sampler,
    SeededRepresenter,
    uncertainty_representer,
)


def make_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))


def samples(rep: Representer, x: torch.Tensor) -> torch.Tensor:
    """The predictions with the sample axis first: (num_samples, batch, outputs)."""
    with torch.no_grad():
        predictions = rep(x).samples
    return getattr(predictions, "probabilities", predictions)  # distributions: their probabilities


def test_seeded_dropout_is_reproducible_and_independent_of_the_batch() -> None:
    rep = uncertainty_representer(make_model(), method="dropout", p=0.5, num_samples=4, seed=1)
    assert isinstance(rep, SeededRepresenter)
    x = torch.randn(5, 4)
    first = samples(rep, x)
    assert first.shape == (4, 5, 3)
    assert torch.equal(first, samples(rep, x))
    # the same input gets the same predictions alone and inside a batch
    assert torch.allclose(samples(rep, x[2:3])[:, 0], first[:, 2])
    # the samples differ from each other: the model is random
    assert not torch.allclose(first[0], first[1])


def test_seeded_representer_keeps_the_global_random_state() -> None:
    rep = uncertainty_representer(make_model(), p=0.5, num_samples=2, seed=0)
    x = torch.randn(2, 4)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    samples(rep, x)
    assert torch.equal(torch.rand(3), expected)


def test_without_seed_the_samples_change() -> None:
    rep = uncertainty_representer(make_model(), p=0.5, num_samples=4, seed=None)
    assert isinstance(rep, Sampler)
    x = torch.randn(5, 4)
    assert not torch.equal(samples(rep, x), samples(rep, x))


def test_ensemble_predicts_once_per_member() -> None:
    rep = uncertainty_representer(make_model(), method="ensemble", num_members=3)
    assert isinstance(rep, SeededRepresenter)
    assert isinstance(rep.representer, IterableSampler)
    assert samples(rep, torch.randn(2, 4)).shape == (3, 2, 3)


def test_transformation_as_function_and_already_transformed_model() -> None:
    from probly.transformation import dropout  # noqa: PLC0415

    model = dropout(make_model(), p=0.5, shared_mask=True)
    x = torch.randn(2, 4)
    by_function = uncertainty_representer(make_model(), method=dropout, p=0.5, num_samples=2)
    already_done = uncertainty_representer(model, method=None, num_samples=2)
    assert torch.equal(samples(by_function, x), samples(already_done, x))


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="Unknown probly transformation"):
        uncertainty_representer(make_model(), method="no_such_method")
    with pytest.raises(TypeError, match="needs a method"):  # a plain torch model is no probly model
        uncertainty_representer(make_model(), method=None)
    with pytest.raises(ValueError, match="Did you mean 'ensemble'"):
        uncertainty_representer(make_model(), method="deep_ensemble")
    with pytest.raises(ValueError, match="num_samples"):
        uncertainty_representer(make_model(), num_samples=0)
    rep = uncertainty_representer(make_model(), num_samples=2, seed=None)
    with pytest.raises(TypeError, match="no further arguments"):
        uncertainty_representer(rep, method=None, p=0.5)


def test_own_dropout_layers_share_their_mask() -> None:
    """Models such as VGG16 bring dropout layers; they must not depend on the batch either."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 32), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(32, 3)
    ).eval()
    rep = uncertainty_representer(model, method="dropout", p=0.2, num_samples=3, seed=0)
    x = torch.randn(6, 4)
    together = samples(rep, x)
    for i in range(len(x)):
        assert torch.allclose(samples(rep, x[i : i + 1])[:, 0], together[:, i])
    assert type(model[2]) is torch.nn.Dropout  # the user's model is unchanged


def test_channel_dropout_shares_its_mask() -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3), torch.nn.Dropout2d(0.5), torch.nn.Flatten(), torch.nn.LazyLinear(3)
    )
    x = torch.randn(4, 3, 6, 6)
    model(x)  # initialize the lazy layer
    rep = uncertainty_representer(model.eval(), method="dropout", p=0.1, num_samples=3, seed=0)
    together = samples(rep, x)
    for i in range(len(x)):
        assert torch.allclose(samples(rep, x[i : i + 1])[:, 0], together[:, i], atol=1e-6)


def test_wrapping_an_existing_representer() -> None:
    from probly.representer import representer  # noqa: PLC0415
    from probly.transformation import dropout  # noqa: PLC0415

    inner = representer(dropout(make_model(), p=0.5, shared_mask=True), num_samples=3)
    rep = uncertainty_representer(inner, method=None, seed=2)
    assert isinstance(rep, SeededRepresenter)
    assert isinstance(rep.representer, Sampler)
    assert rep.predictor is not inner.predictor  # a copy: the user's representer is unchanged
    x = torch.randn(4, 4)
    assert torch.equal(samples(rep, x), samples(rep, x))


def test_random_ensemble_members_are_seeded() -> None:
    """The members of a Bayesian ensemble are random; the seed fixes them for every call."""
    rep = uncertainty_representer(
        make_model(), method="bayesian_ensemble", num_members=2, predictor_type="logit_classifier"
    )
    assert isinstance(rep, SeededRepresenter)
    x = torch.randn(3, 4)
    assert torch.equal(samples(rep, x), samples(rep, x))


def test_model_that_predicts_a_distribution_needs_no_samples() -> None:
    """An evidential model predicts a Dirichlet distribution in one deterministic pass."""
    rep = uncertainty_representer(make_model(), method="dirichlet_exp_activation", num_samples=5)
    assert not isinstance(rep, SeededRepresenter | Sampler)
    with torch.no_grad():
        assert type(rep(torch.randn(3, 4))).__name__ == "TorchDirichletDistribution"


def test_method_names_ignore_case() -> None:
    rep = uncertainty_representer(make_model(), method="Dropout", p=0.5, num_samples=2)
    assert isinstance(rep, SeededRepresenter)


def test_existing_representer_becomes_batch_independent() -> None:
    """A representer built without shared masks, e.g. by hand, still gets them."""
    from probly.representer import representer  # noqa: PLC0415
    from probly.transformation import dropout  # noqa: PLC0415

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Dropout(0.5), torch.nn.Linear(32, 3))
    inner = representer(dropout(model.eval(), p=0.3), num_samples=3)  # standard dropout masks
    rep = uncertainty_representer(inner, method=None)
    x = torch.randn(5, 4)
    together = samples(rep, x)
    for i in range(len(x)):
        assert torch.allclose(samples(rep, x[i : i + 1])[:, 0], together[:, i], atol=1e-6)


def test_model_in_training_mode_is_used_in_evaluation_mode() -> None:
    """Batch normalization in training mode would make a prediction depend on its batch."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.BatchNorm1d(16), torch.nn.Linear(16, 3))
    model.train()
    rep = uncertainty_representer(model, p=0.2, num_samples=3)
    x = torch.randn(6, 4)
    together = samples(rep, x)
    assert torch.allclose(samples(rep, x[2:4]), together[:, 2:4], atol=1e-5)
    assert model.training  # the model passed in is unchanged


def test_backend_without_seeding_warns() -> None:
    """A random model of a backend that cannot be seeded works, with a warning instead of a crash."""
    import numpy as np  # noqa: PLC0415

    from probly.predictor import RandomPredictor  # noqa: PLC0415
    from probly.representer import Sampler  # noqa: PLC0415

    class NumpyNoise:
        """A random model outside of torch."""

        def __call__(self, x: np.ndarray) -> np.ndarray:
            return x + np.random.default_rng().normal(size=x.shape)

    RandomPredictor.register(NumpyNoise)
    with pytest.warns(UserWarning, match="cannot be fixed by a seed"):
        rep = uncertainty_representer(NumpyNoise(), method=None, num_samples=3)
    assert isinstance(rep, Sampler)
    assert rep(np.zeros((2, 4))).samples.shape == (3, 2, 4)


def test_copy_keeps_the_registrations_of_all_parts() -> None:
    """A model whose parts are registered (e.g. a Dirichlet model inside) works after a copy."""
    from probly.representer.sampler import copy_predictor  # noqa: PLC0415
    from probly.transformation import dirichlet_exp_activation, ensemble  # noqa: PLC0415

    model = ensemble(dirichlet_exp_activation(make_model()), num_members=2)  # registered members
    copy = copy_predictor(model)
    x = torch.randn(2, 4)
    with torch.no_grad():
        assert (
            type(uncertainty_representer(copy, method=None)(x).samples).__name__
            == type(uncertainty_representer(model, method=None)(x).samples).__name__
        )
