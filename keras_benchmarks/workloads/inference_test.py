import contextlib
import importlib.util
import os
import subprocess
import sys
import time
import types

import numpy as np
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
        normal=lambda shape, dtype="float32", seed=None: ("x", shape, dtype)
    )
    fake_keras.ops = types.SimpleNamespace(cast=lambda x, _dtype: x)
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
        normal=lambda shape, dtype="float32", seed=None: ("x", shape, dtype)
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


def _fake_distribution(
    mesh_shape: tuple[int, ...], events: list[str]
) -> object:
    @contextlib.contextmanager
    def scope():
        events.append("enter scope")
        try:
            yield
        finally:
            events.append("exit scope")

    return types.SimpleNamespace(
        device_mesh=types.SimpleNamespace(
            shape=mesh_shape, axis_names=["batch", "model"][: len(mesh_shape)]
        ),
        batch_dim_name="batch",
        scope=scope,
    )


def _fake_distributed_run(
    monkeypatch,
    mesh_shape: tuple[int, ...],
    accelerator: str = "GPU",
    num_chips: int = 4,
) -> list[str]:
    """Fake a run under a distribution and log the order of its steps."""
    _fake_run(monkeypatch, step_seconds=0.002)
    events: list[str] = []
    dist = _fake_distribution(mesh_shape, events)

    def fake_make_distribution(backend, distribution, num_devices):
        events.append(f"make {backend} {distribution} {num_devices}")
        return dist

    def fake_build_model(_name):
        events.append("build_model")
        return object(), (4,), "forward_pass"

    def fake_distribute_input(_backend, distribution, x):
        assert distribution is dist
        # The global batch is still on the host here.
        assert isinstance(x, np.ndarray)
        assert (x.shape[1:], x.dtype) == ((4,), "float32")
        events.append("distribute_input")
        return x

    make_step = backend_utils.make_inference_step

    def fake_make_step(*args):
        events.append("make_step")
        step = make_step(*args)

        def step_in_scope(x):
            in_scope = events.count("enter scope") > events.count("exit scope")
            assert in_scope, "a step ran outside the distribution scope"
            return step(x)

        return step_in_scope

    monkeypatch.setattr(
        backend_utils, "make_distribution", fake_make_distribution
    )
    monkeypatch.setattr(inference, "build_model", fake_build_model)
    monkeypatch.setattr(
        backend_utils, "distribute_input", fake_distribute_input
    )
    monkeypatch.setattr(backend_utils, "make_inference_step", fake_make_step)
    monkeypatch.setattr(
        backend_utils,
        "get_distribution_metadata",
        lambda _backend, _dist: {
            "accelerator": accelerator,
            "device_name": f"Fake {accelerator}",
            "num_chips": num_chips,
            "topology": f"1x{num_chips}",
        },
    )
    monkeypatch.setattr(
        backend_utils,
        "get_distribution_peak_memory_gb",
        lambda _backend, _dist: 1.5,
    )
    return events


def test_run_inference_builds_and_times_in_the_distribution_scope(
    monkeypatch, capsys
) -> None:
    events = _fake_distributed_run(monkeypatch, mesh_shape=(4,))

    result = inference.run_inference(
        model_name="mlp",
        compile_mode="eager",
        batch_size=8,
        num_repeats=1,
        steps_per_repeat=1,
        distribution="data_parallel",
        num_devices=4,
    )
    assert events == [
        "make numpy data_parallel 4",
        "enter scope",
        "build_model",
        "distribute_input",
        "make_step",
        "exit scope",
    ]
    assert result.distribution == "data_parallel"
    assert result.batch_size == 8
    assert (result.num_chips, result.topology) == (4, "1x4")
    assert (result.accelerator, result.device_name) == ("GPU", "Fake GPU")
    assert result.device_peak_memory_gb == 1.5
    assert "warning" not in capsys.readouterr().err


def test_run_inference_leaves_the_scope_when_the_build_fails(
    monkeypatch,
) -> None:
    events = _fake_distributed_run(monkeypatch, mesh_shape=(4,))

    def failing_build_model(_name):
        events.append("build_model")
        raise RuntimeError("build failed")

    monkeypatch.setattr(inference, "build_model", failing_build_model)
    with pytest.raises(RuntimeError, match="build failed"):
        inference.run_inference(batch_size=8, distribution="data_parallel")
    assert events[-2:] == ["build_model", "exit scope"]


def test_run_inference_warns_on_cpu_devices(monkeypatch, capsys) -> None:
    _fake_distributed_run(monkeypatch, mesh_shape=(4,), accelerator="CPU")

    result = inference.run_inference(
        batch_size=8,
        num_repeats=1,
        steps_per_repeat=1,
        distribution="data_parallel",
    )
    assert result.accelerator == "CPU"
    assert "Do not submit this result" in capsys.readouterr().err


@pytest.mark.parametrize(("num_devices", "warns"), [(None, True), (1, False)])
def test_run_inference_warns_when_one_device_is_found(
    monkeypatch, capsys, num_devices, warns
) -> None:
    _fake_distributed_run(monkeypatch, mesh_shape=(1,), num_chips=1)

    inference.run_inference(
        batch_size=8,
        num_repeats=1,
        steps_per_repeat=1,
        distribution="data_parallel",
        num_devices=num_devices,
    )
    # Asking for one device on purpose is not a setup mistake.
    assert ("only one device is visible" in capsys.readouterr().err) == warns


@pytest.mark.parametrize(("mesh_shape", "batch_size"), [((4,), 6), ((3, 2), 4)])
def test_run_inference_rejects_batch_that_does_not_split(
    monkeypatch, mesh_shape, batch_size
) -> None:
    events = _fake_distributed_run(monkeypatch, mesh_shape=mesh_shape)

    with pytest.raises(
        backend_utils.RunConfigError, match=f"{mesh_shape[0]} devices"
    ):
        inference.run_inference(
            batch_size=batch_size, distribution="data_parallel"
        )
    # Nothing is set up or built for a batch that does not split.
    assert events == ["make numpy data_parallel None"]


def test_run_inference_rejects_num_devices_without_distribution() -> None:
    with pytest.raises(
        backend_utils.RunConfigError, match="num_devices needs a distribution"
    ):
        inference.run_inference(num_devices=2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0, "distribution": "data_parallel"},
        {"num_warmup_runs": 0},
        {"num_repeats": 0},
        {"steps_per_repeat": 0},
        {"min_repeat_ms": 0.0},
        {"num_devices": 2},
    ],
)
def test_main_reports_invalid_arguments_in_one_line(
    kwargs, capsys, tmp_path
) -> None:
    flags = []
    for name, value in kwargs.items():
        flags += [f"--{name.replace('_', '-')}", str(value)]
    assert inference.main([*flags, "--results-dir", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_run_inference_reports_an_invalid_precision(monkeypatch) -> None:
    _fake_run(monkeypatch, step_seconds=0.002)

    def reject(policy):
        raise ValueError(f"Cannot convert '{policy}' to a DTypePolicy.")

    monkeypatch.setattr(sys.modules["keras"].config, "set_dtype_policy", reject)
    with pytest.raises(backend_utils.RunConfigError, match="float33"):
        inference.run_inference(precision="float33")


@pytest.mark.parametrize("build_fails", [False, True])
def test_run_inference_restores_the_dtype_policy(
    monkeypatch, build_fails
) -> None:
    _fake_run(monkeypatch, step_seconds=0.01)
    config = sys.modules["keras"].config
    previous = types.SimpleNamespace(compute_dtype="float32")
    active = {"policy": previous}
    monkeypatch.setattr(config, "dtype_policy", lambda: active["policy"])

    def set_dtype_policy(policy: object) -> None:
        if isinstance(policy, str):
            policy = types.SimpleNamespace(compute_dtype=policy)
        active["policy"] = policy

    monkeypatch.setattr(config, "set_dtype_policy", set_dtype_policy)
    built_with: list[str] = []
    error = ValueError("build failed")

    def build_model(_name: str) -> tuple[object, tuple[int, ...], str]:
        built_with.append(active["policy"].compute_dtype)
        if build_fails:
            raise error
        return object(), (4,), "forward_pass"

    monkeypatch.setattr(inference, "build_model", build_model)

    if build_fails:
        with pytest.raises(ValueError) as exc_info:
            inference.run_inference(precision="bfloat16", steps_per_repeat=1)
        assert exc_info.value is error
    else:
        inference.run_inference(precision="bfloat16", steps_per_repeat=1)
    assert built_with == ["bfloat16"]
    assert active["policy"] is previous


def test_run_inference_checks_distribution_support_before_the_precision(
    monkeypatch,
) -> None:
    # Keras 3.0 has no `set_dtype_policy`, and no `DeviceMesh.backend_mesh`.
    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.0.4"
    fake_keras.config = types.SimpleNamespace(backend=lambda: "jax")
    fake_keras.distribution = types.SimpleNamespace(
        DeviceMesh=type("DeviceMesh", (), {})
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    with pytest.raises(
        backend_utils.RunConfigError, match="keras 3.10 or newer.*3.0.4"
    ):
        inference.run_inference(distribution="data_parallel")


def test_run_inference_without_distribution_leaves_it_unset(
    monkeypatch,
) -> None:
    _fake_run(monkeypatch, step_seconds=0.002)
    monkeypatch.setattr(
        backend_utils,
        "make_distribution",
        lambda *_args: pytest.fail("no distribution was asked for"),
    )

    result = inference.run_inference(num_repeats=1, steps_per_repeat=1)
    assert result.distribution is None
    assert "distribution" not in result.to_dict()
    assert (result.num_chips, result.topology) == (1, "1x1")


def test_main_reports_run_config_errors_in_one_line(
    monkeypatch, capsys, tmp_path
) -> None:
    def fail(**_kwargs):
        raise backend_utils.RunConfigError("batch_size does not split.")

    monkeypatch.setattr(inference, "run_inference", fail)
    exit_code = inference.main(["--results-dir", str(tmp_path)])
    assert exit_code == 2
    assert capsys.readouterr().err == "error: batch_size does not split.\n"
    assert list(tmp_path.iterdir()) == []


def test_main_keeps_the_traceback_of_other_errors(monkeypatch) -> None:
    def fail(**_kwargs):
        raise RuntimeError("a bug in the harness")

    monkeypatch.setattr(inference, "run_inference", fail)
    with pytest.raises(RuntimeError, match="a bug in the harness"):
        inference.main([])


@pytest.mark.parametrize("num_devices", ["0", "-1"])
def test_parser_rejects_num_devices_below_one(num_devices, capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        inference.build_arg_parser().parse_args(["--num-devices", num_devices])
    assert exc_info.value.code == 2
    assert "must be >= 1" in capsys.readouterr().err


_SAME_PROCESS_SCRIPT = """
import keras
import numpy as np

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import inference

calls = []
active = []
make_step = backend_utils.make_inference_step


def recording_make_step(model, backend, compile_mode):
    step = make_step(model, backend, compile_mode)

    def recording_step(x):
        y = step(x)
        calls.append((x, y))
        active.append(keras.distribution.distribution())
        return y

    return recording_step


backend_utils.make_inference_step = recording_make_step
distribute_input = backend_utils.distribute_input


def host_only_distribute_input(backend, distribution, x):
    # A backend tensor here would sit whole on the default device.
    assert isinstance(x, np.ndarray), type(x)
    return distribute_input(backend, distribution, x)


backend_utils.distribute_input = host_only_distribute_input


def shards(array):
    return sorted((s.device.id, s.data.shape) for s in array.addressable_shards)


def run(compile_mode, **kwargs):
    calls.clear()
    active.clear()
    # No fixed steps, so calibration runs too.
    result = inference.run_inference(
        compile_mode=compile_mode,
        batch_size=4,
        num_repeats=2,
        min_repeat_ms=1,
        **kwargs,
    )
    assert keras.distribution.distribution() is None
    # Warmup, calibration and every timed repeat run in the scope.
    assert len(active) > 3
    assert all((d is not None) == ("distribution" in kwargs) for d in active)
    x, y = calls[-1]
    if "distribution" in kwargs:
        first, second = (np.asarray(s.data) for s in x.addressable_shards)
        assert not np.array_equal(first, second)
    return result, shards(x), shards(y)


for mode in ("compiled", "eager"):
    single = ([(0, (4, 1024))], [(0, (4, 1000))])
    # Two of the four devices, each with half the global batch.
    result, *placement = run(
        mode, distribution="data_parallel", num_devices=2
    )
    assert result.topology == "1x2"
    assert placement == [
        [(0, (2, 1024)), (1, (2, 1024))],
        [(0, (2, 1000)), (1, (2, 1000))],
    ], placement
    # A later run in the same process is back on one device.
    result, *placement = run(mode)
    assert (result.topology, placement) == ("1x1", list(single)), placement

# The cast to the policy's dtype keeps the batch on its devices.
for dtype in ("float16", "bfloat16"):
    _, x_shards, _ = run(
        "compiled",
        distribution="data_parallel",
        num_devices=2,
        precision=f"mixed_{dtype}",
    )
    assert calls[-1][0].dtype == dtype
    assert x_shards == [(0, (2, 1024)), (1, (2, 1024))], x_shards


def failing_build_model(_name):
    raise RuntimeError("build failed")


inference.build_model = failing_build_model
try:
    inference.run_inference(distribution="data_parallel")
except RuntimeError:
    pass
assert keras.distribution.distribution() is None
"""


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_run_inference_places_and_restores_on_virtual_jax_devices() -> None:
    xla_flags = os.environ.get("XLA_FLAGS", "")
    env = {
        **os.environ,
        "KERAS_BACKEND": "jax",
        "JAX_PLATFORMS": "cpu",
        "JAX_NUM_CPU_DEVICES": "4",
        "XLA_FLAGS": (
            f"{xla_flags} --xla_force_host_platform_device_count=4".strip()
        ),
    }
    # A fresh process, as JAX fixes its device count when it starts.
    subprocess.run(
        [sys.executable, "-c", _SAME_PROCESS_SCRIPT], env=env, check=True
    )


def test_run_inference_preset_validation() -> None:
    with pytest.raises(backend_utils.RunConfigError, match="Cannot specify"):
        inference.run_inference(
            model_name="mlp", preset="gemma4_2b", compile_mode="eager"
        )
    with pytest.raises(backend_utils.RunConfigError, match="distribution"):
        inference.run_inference(
            preset="gemma4_2b",
            compile_mode="eager",
            distribution="data_parallel",
        )
    with pytest.raises(backend_utils.RunConfigError, match="compile_mode"):
        inference.run_inference(preset="gemma4_2b")
    with pytest.raises(backend_utils.RunConfigError, match="steps_per_repeat"):
        inference.run_inference(
            preset="gemma4_2b", compile_mode="eager", steps_per_repeat=2
        )
    with pytest.raises(backend_utils.RunConfigError, match="prompt_len"):
        inference.run_inference(
            preset="gemma4_2b", compile_mode="eager", prompt_len=0
        )
    with pytest.raises(backend_utils.RunConfigError, match="decode_len"):
        inference.run_inference(
            preset="gemma4_2b", compile_mode="eager", decode_len=0
        )
