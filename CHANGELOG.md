# Changelog
This changelog is updated with every release of `probly`.

## Development

- Added `uncertainty_representer(model, method, num_samples, seed)`: turns any model into a representer of its uncertainty in one call. It applies a transformation by name (any case; unknown names list the available ones and suggest close matches) or as a function, and picks the fitting representer: a sampler for random models, one prediction per member for ensembles, a direct representer for models that predict a distribution, and the registered one of other probly models (`method=None`, e.g. a fitted Laplace approximation, a calibrated conformal predictor, or an existing representer). By default it is deterministic: `SeededRepresenter` fixes the random draws of every call, and `batch_independent` makes a prediction independent of the other inputs of its batch (dropout layers, including the model's own, share one mask across the batch, and batch normalization runs in evaluation mode). The model passed in is never changed: what must change is changed on a copy, made by `copy_predictor`, which keeps the predictor types registered for every part. Backends that cannot be seeded (only torch can) work with a warning. `fixed_rng` seeds torch modules, lists of models and Laplace approximations.
- Moved array-like protocols, backend function wrappers, and protected-axis infrastructure to `ndlike>=0.2.4`. Sample elementwise arithmetic now preserves sample axes and weights across NumPy, Torch, and JAX, and multi-output NumPy ufuncs preserve metadata per output. Reductions over the sample axis remove the sample wrapper regardless of `keepdims`.
- Added possiblity to create ensemble of torch models without resetting the weights of each model.
- Refactored Efficient Credal Prediction calibration into the library via `flexdispatch`. Added a optimized PyTorch bisection solver (`compute_efficient_credal_prediction_bounds`) that reduces calibration time from days to minutes, while preserving the legacy SciPy implementation as a fallback for NumPy arrays.

## 0.1.0 (2024-03-14)
Initial pre-release of `probly` without functionalities.
