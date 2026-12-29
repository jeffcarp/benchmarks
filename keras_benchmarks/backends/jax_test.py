import importlib.util
import os
import subprocess
import sys
import types

import numpy as np
import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.backends import base
from keras_benchmarks.backends import jax


def test_jax_hardware_metadata_counts_the_device_in_use(monkeypatch) -> None:
    devices = [
        types.SimpleNamespace(platform="gpu", device_kind="Fake GPU")
        for _ in range(4)
    ]
    fake_jax = types.ModuleType("jax")
    fake_jax.devices = lambda: devices
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    assert backend_utils.get_hardware_metadata("jax") == {
        "accelerator": "GPU",
        "device_name": "Fake GPU",
        "num_chips": 1,
        "topology": "1x1",
    }


def test_jax_forced_cpu_and_selected_gpu_device(monkeypatch) -> None:
    class _FakeDevice:
        def __init__(self, platform, device_kind, memory_stats):
            self.platform = platform
            self.device_kind = device_kind
            self.memory_stats = memory_stats

    gpu0 = _FakeDevice(
        platform="gpu",
        device_kind="GPU 0",
        memory_stats=lambda: (_ for _ in ()).throw(
            AssertionError("unused GPU 0 memory_stats should not be read")
        ),
    )
    gpu1 = _FakeDevice(
        platform="gpu",
        device_kind="GPU 1",
        memory_stats=lambda: {"peak_bytes_in_use": 2 * (1024**3)},
    )
    cpu0 = _FakeDevice(
        platform="cpu",
        device_kind="cpu",
        memory_stats=lambda: {"peak_bytes_in_use": 512 * (1024**2)},
    )
    active = {"device": cpu0}
    fake_jax = types.ModuleType("jax")
    fake_jax.devices = lambda backend=None: (
        [cpu0] if backend == "cpu" else [gpu0, gpu1]
    )
    fake_jax.numpy = types.SimpleNamespace(
        zeros=lambda _shape, dtype="float32": types.SimpleNamespace(
            # Older JAX exposed `.device()` as a method rather than a property.
            device=lambda: active["device"],
            devices=lambda: {active["device"]},
            dtype=dtype,
        )
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    assert jax.JaxAdapter._device() is cpu0
    assert backend_utils.get_hardware_metadata("jax")["accelerator"] == "CPU"
    assert backend_utils.get_device_peak_memory_gb("jax") is None

    active["device"] = gpu1
    assert jax.JaxAdapter._device() is gpu1
    assert backend_utils.get_hardware_metadata("jax") == {
        "accelerator": "GPU",
        "device_name": "GPU 1",
        "num_chips": 1,
        "topology": "1x1",
    }
    assert backend_utils.get_device_peak_memory_gb("jax") == 2.0

    # Fallback when `jax.numpy` is absent and `jax_default_device` is set.
    delattr(fake_jax, "numpy")
    fake_jax.config = types.SimpleNamespace(jax_default_device="cpu")
    assert backend_utils.get_hardware_metadata("jax")["accelerator"] == "CPU"
    assert backend_utils.get_device_peak_memory_gb("jax") is None

    fake_jax.config.jax_default_device = gpu1
    assert backend_utils.get_hardware_metadata("jax")["device_name"] == "GPU 1"
    assert backend_utils.get_device_peak_memory_gb("jax") == 2.0


def test_jax_compiled_step_uses_stateless_call(monkeypatch) -> None:
    jit_calls: list[tuple[object, ...]] = []
    stateless_calls: list[tuple[object, object, object, bool]] = []

    fake_jax = types.ModuleType("jax")

    def fake_jit(fn):
        def wrapped(*args):
            jit_calls.append(args)
            return fn(*args)

        return wrapped

    fake_jax.jit = fake_jit
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    class FakeModel:
        trainable_variables = [types.SimpleNamespace(value="w1")]
        non_trainable_variables = [types.SimpleNamespace(value="s1")]

        def stateless_call(self, t_vars, nt_vars, x, training=False):
            stateless_calls.append((t_vars, nt_vars, x, training))
            return "y_out", nt_vars

    step = backend_utils.make_inference_step(FakeModel(), "jax", "compiled")
    assert step("x_in") == "y_out"
    assert jit_calls == [(["w1"], ["s1"], "x_in")]
    assert stateless_calls == [(["w1"], ["s1"], "x_in", False)]


def test_make_step_jax_compiled_passes_state_mapping_and_donates(
    monkeypatch,
) -> None:
    active_mappings: list[list[tuple[object, object]]] = []
    seen_inside_fn: list[list[tuple[object, object]] | None] = []
    current_mapping: list[list[tuple[object, object]] | None] = [None]

    class _FakeStatelessScope:
        def __init__(self, state_mapping=None):
            self.state_mapping = state_mapping

        def __enter__(self):
            current_mapping[0] = self.state_mapping
            active_mappings.append(self.state_mapping)
            return self

        def __exit__(self, *_args):
            current_mapping[0] = None
            return None

    fake_keras = types.ModuleType("keras")
    fake_keras.StatelessScope = _FakeStatelessScope
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    jit_kwargs_seen: list[dict[str, object]] = []
    fake_jax = types.ModuleType("jax")

    def fake_jit(fn, **kwargs):
        jit_kwargs_seen.append(kwargs)
        return fn

    fake_jax.jit = fake_jit
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    t_var = types.SimpleNamespace(value="w_val")
    nt_var = types.SimpleNamespace(value="s_val")

    class FakeModel:
        trainable_variables = [t_var]
        non_trainable_variables = [nt_var]

    def fn(x, cache):
        seen_inside_fn.append(current_mapping[0])
        return ("out", x, cache)

    step = backend_utils.make_step(
        FakeModel(), fn, "jax", "compiled", donate_argnums=(1,)
    )
    assert jit_kwargs_seen == [{"donate_argnums": (3,)}]
    assert step("x_in", "c_in") == ("out", "x_in", "c_in")
    expected_mapping = [(t_var, "w_val"), (nt_var, "s_val")]
    assert active_mappings == [expected_mapping]
    assert seen_inside_fn == [expected_mapping]
    assert current_mapping[0] is None

    plain_step = backend_utils.make_step(FakeModel(), fn, "jax", "compiled")
    assert jit_kwargs_seen == [{"donate_argnums": (3,)}, {}]
    assert plain_step("x2", "c2") == ("out", "x2", "c2")


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_make_step_jax_compiled_matches_eager_on_real_model() -> None:
    import keras

    if keras.config.backend() != "jax":
        pytest.skip("requires KERAS_BACKEND=jax")

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(4,)),
            keras.layers.Dense(4, use_bias=True),
            keras.layers.BatchNormalization(),
        ]
    )
    x = keras.ops.convert_to_tensor(
        np.arange(8, dtype=np.float32).reshape(2, 4)
    )
    buf = keras.ops.zeros((2, 4), dtype="float32")

    def fn(inp, state):
        out = model(inp, training=False)
        return out, state + out

    eager = backend_utils.make_step(model, fn, "jax", "eager")
    compiled = backend_utils.make_step(
        model, fn, "jax", "compiled", donate_argnums=(1,)
    )
    eager_y, eager_buf = eager(x, buf)
    comp_y, comp_buf = compiled(x, keras.ops.zeros((2, 4), dtype="float32"))
    np.testing.assert_allclose(np.asarray(comp_y), np.asarray(eager_y))
    np.testing.assert_allclose(np.asarray(comp_buf), np.asarray(eager_buf))


class _FakeJaxDevice:
    def __init__(self, platform, peak_bytes=None) -> None:
        self.platform = platform
        self.device_kind = f"Fake {platform.upper()}"
        self._peak_bytes = peak_bytes

    def memory_stats(self) -> dict[str, int] | None:
        if self._peak_bytes is None:
            return None
        return {"peak_bytes_in_use": self._peak_bytes}


def _fake_jax_distribution(
    devices: list[_FakeJaxDevice], mesh_shape: tuple[int, ...]
) -> object:
    names = [f"{d.platform}:{i}" for i, d in enumerate(devices)]
    return types.SimpleNamespace(
        device_mesh=types.SimpleNamespace(
            shape=mesh_shape,
            devices=np.array(names).reshape(mesh_shape),
            backend_mesh=types.SimpleNamespace(
                devices=np.array(devices, dtype=object).reshape(mesh_shape)
            ),
        )
    )


@pytest.mark.parametrize(
    ("mesh_shape", "topology"), [((4,), "1x4"), ((2, 2), "2x2")]
)
def test_jax_distribution_metadata_comes_from_the_mesh(
    monkeypatch, mesh_shape, topology
) -> None:
    # Eight devices are visible but the mesh holds four.
    visible = [_FakeJaxDevice("gpu") for _ in range(8)]
    fake_jax = types.ModuleType("jax")
    fake_jax.devices = lambda: visible
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    dist = _fake_jax_distribution(visible[:4], mesh_shape)

    assert backend_utils.get_distribution_metadata("jax", dist) == {
        "accelerator": "GPU",
        "device_name": "Fake GPU",
        "num_chips": 4,
        "topology": topology,
    }


def test_jax_distribution_metadata_on_cpu(monkeypatch) -> None:
    monkeypatch.setattr(base, "get_cpu_name", lambda: "AMD EPYC")
    dist = _fake_jax_distribution([_FakeJaxDevice("cpu")] * 2, (2,))

    assert backend_utils.get_distribution_metadata("jax", dist) == {
        "accelerator": "CPU",
        "device_name": "AMD EPYC",
        "num_chips": 2,
        "topology": "1x2",
    }


def test_jax_distribution_peak_memory_is_the_max_over_devices() -> None:
    devices = [_FakeJaxDevice("gpu", 1024**3 * gb) for gb in (1, 3, 2, 1)]
    dist = _fake_jax_distribution(devices, (4,))
    assert backend_utils.get_distribution_peak_memory_gb("jax", dist) == 3.0

    cpu_dist = _fake_jax_distribution(
        [_FakeJaxDevice("cpu", 1024**3)] * 2, (2,)
    )
    assert (
        backend_utils.get_distribution_peak_memory_gb("jax", cpu_dist) is None
    )


def test_jax_distribution_peak_memory_is_none_without_stats_on_a_device() -> (
    None
):
    devices = [_FakeJaxDevice("gpu", 1024**3 * 3), _FakeJaxDevice("gpu")]
    dist = _fake_jax_distribution(devices, (2,))
    assert backend_utils.get_distribution_peak_memory_gb("jax", dist) is None


def test_jax_distribution_rejects_mixed_device_kinds() -> None:
    a100 = _FakeJaxDevice("gpu")
    a100.device_kind = "NVIDIA A100"
    h100 = _FakeJaxDevice("gpu")
    h100.device_kind = "NVIDIA H100"
    dist = _fake_jax_distribution([a100, h100], (2,))

    with pytest.raises(
        backend_utils.RunConfigError, match="NVIDIA A100, NVIDIA H100"
    ):
        backend_utils.get_distribution_metadata("jax", dist)


_DATA_PARALLEL_SCRIPT = """
import keras
import numpy as np
import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import inference

with pytest.raises(backend_utils.RunConfigError, match="lists 4 devices"):
    backend_utils.make_distribution("jax", "data_parallel", 5)
all_devices = backend_utils.make_distribution("jax", "data_parallel")
assert all_devices.device_mesh.shape == (4,)


def ids(devices):
    return sorted(device.id for device in devices)


dist = backend_utils.make_distribution("jax", "data_parallel", 2)
# The first two devices, checked apart from the mesh under test.
assert ids(dist.device_mesh.backend_mesh.devices.flat) == [0, 1]
keras.distribution.set_distribution(dist)
model, input_shape, _ = inference.build_model("mlp")
for variable in model.trainable_variables:
    assert variable.value.sharding.is_fully_replicated
    assert ids(variable.value.sharding.device_set) == [0, 1]

host = np.asarray(keras.random.normal((4, *input_shape)))
x = keras.ops.convert_to_tensor(host)
x = backend_utils.distribute_input("jax", dist, x)
halves = sorted(x.addressable_shards, key=lambda s: s.device.id)
np.testing.assert_array_equal(
    np.concatenate([np.asarray(s.data) for s in halves]), host
)
for mode in ("compiled", "eager"):
    y = backend_utils.make_inference_step(model, "jax", mode)(x)
    # Each device computes its own half of the batch.
    shards = sorted((s.device.id, s.data.shape) for s in y.addressable_shards)
    assert shards == [(0, (2, 1000)), (1, (2, 1000))], shards
"""


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_jax_data_parallel_runs_on_every_mesh_device() -> None:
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
        [sys.executable, "-c", _DATA_PARALLEL_SCRIPT],
        env=env,
        check=True,
    )
