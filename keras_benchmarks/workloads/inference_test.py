import sys
import time
import types

import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import inference


def test_make_inference_step_rejects_invalid_compile_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        backend_utils.make_inference_step(object(), "jax", "invalid")


def test_make_inference_step_rejects_compiled_numpy() -> None:
    with pytest.raises(ValueError, match="not supported"):
        backend_utils.make_inference_step(object(), "numpy", "compiled")


def test_run_inference_rejects_invalid_steps_per_repeat() -> None:
    with pytest.raises(ValueError, match="steps_per_repeat"):
        inference.run_inference(steps_per_repeat=0)


def _fake_run(monkeypatch, step_seconds: float) -> dict[str, int]:
    """Fake Keras and the backend, each step advancing the clock."""
    counts = {"steps": 0, "launched": 0}
    clock = 100.0

    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.0.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "numpy",
        set_dtype_policy=lambda _policy: None,
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="float32"),
    )
    fake_keras.random = types.SimpleNamespace(
        normal=lambda shape, dtype="float32": ("x", shape, dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        inference,
        "build_model",
        lambda _name: (object(), (4,), "forward_pass"),
    )

    def fake_step(_x: object) -> str:
        nonlocal clock
        counts["steps"] += 1
        clock += step_seconds
        return "out"

    monkeypatch.setattr(
        backend_utils,
        "make_inference_step",
        lambda _model, _backend, _mode: fake_step,
    )
    monkeypatch.setattr(backend_utils, "sync_backend", lambda *_args: None)

    def fake_launch(_backend: str, _out: object) -> None:
        counts["launched"] += 1

    monkeypatch.setattr(backend_utils, "launch_backend", fake_launch)
    monkeypatch.setattr(
        backend_utils,
        "get_hardware_metadata",
        lambda _backend: {
            "accelerator": "CPU",
            "device_name": "CPU",
            "num_chips": 1,
            "topology": "1x1",
        },
    )
    monkeypatch.setattr(
        backend_utils, "get_device_peak_memory_gb", lambda _backend: None
    )
    monkeypatch.setattr(backend_utils, "get_host_peak_memory_gb", lambda: 0.5)
    monkeypatch.setattr(time, "perf_counter", lambda: clock)
    return counts


def test_run_inference_averages_multiple_steps_per_repeat(monkeypatch) -> None:
    counts = _fake_run(monkeypatch, step_seconds=0.002)

    result = inference.run_inference(
        model_name="mlp",
        compile_mode="eager",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=2,
        steps_per_repeat=4,
    )
    # One warmup step, then two repeats of four, with no calibration.
    assert counts["steps"] == 9
    # Every timed step is launched.
    assert counts["launched"] == 8
    assert result.num_warmup_runs == 1
    assert result.num_repeats == 2
    assert result.steps_per_repeat == 4
    assert len(result.ms_per_step_runs) == 2
    assert result.ms_per_step_runs == [2.0, 2.0]
    assert result.ms_per_step == 2.0


def test_run_inference_calibrates_steps_per_repeat(monkeypatch) -> None:
    counts = _fake_run(monkeypatch, step_seconds=0.03)

    result = inference.run_inference(
        model_name="mlp",
        compile_mode="eager",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=2,
        min_repeat_ms=200.0,
    )
    # 1, 2 and 4 steps take 30, 60 and 120 ms, 8 steps take 240 ms.
    assert result.steps_per_repeat == 8
    assert counts["steps"] == 1 + (1 + 2 + 4 + 8) + 2 * 8
    assert result.ms_per_step_runs == [30.0, 30.0]


@pytest.mark.parametrize("min_repeat_ms", ["0", "-1", "inf", "1e309", "nan"])
def test_run_inference_rejects_invalid_min_repeat_ms(min_repeat_ms) -> None:
    args = inference.build_arg_parser().parse_args(
        ["--min-repeat-ms", min_repeat_ms]
    )
    with pytest.raises(ValueError, match="min_repeat_ms"):
        inference.run_inference(min_repeat_ms=args.min_repeat_ms)


def test_run_inference_default_compile_mode_resolves_per_backend(
    monkeypatch,
) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.0.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "numpy",
        set_dtype_policy=lambda _policy: None,
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="float32"),
    )
    fake_keras.random = types.SimpleNamespace(
        normal=lambda shape, dtype="float32": ("x", shape, dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        inference,
        "build_model",
        lambda _name: (lambda x, training=False: x, (4,), "forward_pass"),
    )
    monkeypatch.setattr(backend_utils, "sync_backend", lambda *_args: None)
    monkeypatch.setattr(
        backend_utils,
        "get_hardware_metadata",
        lambda _backend: {
            "accelerator": "CPU",
            "device_name": "CPU",
            "num_chips": 1,
            "topology": "1x1",
        },
    )
    monkeypatch.setattr(
        backend_utils, "get_device_peak_memory_gb", lambda _backend: None
    )
    monkeypatch.setattr(backend_utils, "get_host_peak_memory_gb", lambda: 0.5)

    result = inference.run_inference(
        model_name="mlp",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=1,
        steps_per_repeat=1,
    )
    assert result.compile_mode == "eager"
    assert result.compile_time_s is None
    assert result.source == "community"
