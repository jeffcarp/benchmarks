import pytest

import keras_benchmarks.workloads.inference as inference


def test_make_inference_step_rejects_invalid_compile_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        inference.make_inference_step(object(), "jax", "invalid")


def test_make_inference_step_rejects_compiled_numpy() -> None:
    with pytest.raises(ValueError, match="not supported"):
        inference.make_inference_step(object(), "numpy", "compiled")
