import platform
import subprocess
import sys
import types

import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks import backends
from keras_benchmarks.backends import base


def test_backend_version_helpers(monkeypatch) -> None:
    versions = {"paddlepaddle": "3.0.0", "keras-mlx": "0.1.0"}
    monkeypatch.setattr(
        base,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )
    monkeypatch.setitem(sys.modules, "jax", None)
    assert backend_utils.get_backend_version("paddle") == "3.0.0"
    assert backend_utils.get_backend_version("jax") == "unknown"
    assert backend_utils.get_backend_plugin_version("mlx") == "0.1.0"
    assert backend_utils.get_backend_plugin_version("jax") is None


def test_backend_version_alternate_distributions_and_module_fallbacks(
    monkeypatch,
) -> None:
    versions = {
        "paddlepaddle-gpu": "3.0.1",
        "openvino-nightly": "2026.6.0.dev1",
        "tf-nightly": "2.21.0.dev2",
    }
    monkeypatch.setattr(
        base,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )
    assert backend_utils.get_backend_version("paddle") == "3.0.1"
    assert backend_utils.get_backend_version("openvino") == "2026.6.0.dev1"
    assert backend_utils.get_backend_version("tensorflow") == "2.21.0.dev2"

    versions.clear()
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.15.0+cu128"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert backend_utils.get_backend_version("torch") == "2.15.0+cu128"

    # Top-level `mlx` has no `__version__`; `mlx.core` carries it.
    mlx_pkg = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")
    mlx_core.__version__ = "0.32.5"
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
    assert backend_utils.get_backend_version("mlx") == "0.32.5"


def test_macos_chip_name_via_sysctl(monkeypatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **_kwargs: (
            "Apple M4\n"
            if cmd == ["sysctl", "-n", "machdep.cpu.brand_string"]
            else ""
        ),
    )
    assert base.get_cpu_name() == "Apple M4"
    hw = backend_utils.get_hardware_metadata("numpy")
    assert hw["accelerator"] == "CPU"
    assert hw["device_name"] == "Apple M4"


def test_backend_adapter_dispatch(monkeypatch) -> None:
    synced_outputs: list[object] = []

    class CustomAdapter(base.BackendAdapter):
        name = "custom_be"
        distribution_name = "custom-dist"
        plugin_name = "keras-custom"

        def get_hardware_metadata(self) -> dict[str, object]:
            return {
                "accelerator": "NPU",
                "device_name": "Custom NPU",
                "num_chips": 2,
                "topology": "2x1",
            }

        def sync(self, output: object = None) -> None:
            synced_outputs.append(output)

        def get_device_peak_memory_gb(self) -> float:
            return 3.25

    monkeypatch.setitem(backends._ADAPTERS, "custom_be", CustomAdapter())
    versions = {"custom-dist": "1.2.3", "keras-custom": "0.4.0"}
    monkeypatch.setattr(
        base,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )

    assert backend_utils.get_backend_version("custom_be") == "1.2.3"
    assert backend_utils.get_backend_plugin_version("custom_be") == "0.4.0"
    assert backend_utils.get_hardware_metadata("custom_be")["accelerator"] == (
        "NPU"
    )
    backend_utils.sync_backend("custom_be", "out_tensor")
    assert synced_outputs == ["out_tensor"]
    assert backend_utils.get_device_peak_memory_gb("custom_be") == 3.25
    fallback = backends.get_adapter("unknown_be")
    assert type(fallback) is base.BackendAdapter
    assert fallback.name == "unknown_be"


def test_supports_compile() -> None:
    for backend in ("jax", "tensorflow", "torch", "mlx", "openvino"):
        assert backend_utils.supports_compile(backend) is True
    for backend in ("numpy", "paddle", "unknown_be"):
        assert backend_utils.supports_compile(backend) is False


def test_make_inference_step_rejects_invalid_and_unsupported() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        backend_utils.make_inference_step(object(), "jax", "invalid")

    for backend in ("numpy", "paddle"):
        with pytest.raises(ValueError, match="not supported"):
            backend_utils.make_inference_step(object(), backend, "compiled")


@pytest.mark.parametrize(
    ("mesh_shape", "expected"),
    [((1,), "1x1"), ((4,), "1x4"), ((2, 4), "2x4"), ((2, 2, 2), "2x2x2")],
)
def test_format_topology(mesh_shape, expected) -> None:
    assert backend_utils.format_topology(mesh_shape) == expected


@pytest.mark.parametrize(
    "backend", ["tensorflow", "torch", "mlx", "openvino", "paddle", "numpy"]
)
def test_distribution_not_supported_yet_for_other_backends(backend) -> None:
    message = f"not supported yet for backend '{backend}'"
    with pytest.raises(backend_utils.RunConfigError, match=message):
        backend_utils.check_distribution(backend, "data_parallel")
    with pytest.raises(backend_utils.RunConfigError, match=message):
        backend_utils.make_distribution(backend, "data_parallel", 2)


def test_check_distribution_rejects_unknown_names() -> None:
    backend_utils.check_distribution("jax", "data_parallel")
    with pytest.raises(ValueError, match="Unsupported distribution"):
        backend_utils.check_distribution("jax", "model_parallel")


def test_make_distribution_needs_keras_3_10(monkeypatch) -> None:
    # Keras 3.9 has no `DeviceMesh.backend_mesh`.
    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.9.2"
    fake_keras.distribution = types.SimpleNamespace(
        DeviceMesh=type("DeviceMesh", (), {}),
        list_devices=lambda: pytest.fail("checked after the version"),
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    with pytest.raises(
        backend_utils.RunConfigError, match="keras 3.10 or newer.*3.9.2"
    ):
        backend_utils.make_distribution("jax", "data_parallel")


def test_make_distribution_reports_a_device_listing_failure(
    monkeypatch,
) -> None:
    def list_devices():
        raise RuntimeError("Unable to initialize backend 'tpu'")

    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.10.0"
    fake_keras.distribution = types.SimpleNamespace(
        DeviceMesh=type("DeviceMesh", (), {"backend_mesh": None}),
        list_devices=list_devices,
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    with pytest.raises(
        backend_utils.RunConfigError, match="Unable to initialize backend 'tpu'"
    ):
        backend_utils.make_distribution("jax", "data_parallel")


def test_supports_causal_lm_compile() -> None:
    for backend in ("jax", "tensorflow", "torch", "mlx"):
        assert backend_utils.supports_causal_lm_compile(backend) is True
    for backend in ("numpy", "openvino", "paddle", "unknown_be"):
        assert backend_utils.supports_causal_lm_compile(backend) is False


def test_make_causal_lm_steps_rejects_invalid_and_unsupported() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        backend_utils.make_causal_lm_steps(object(), "jax", "invalid")

    for backend in ("numpy", "openvino", "paddle"):
        with pytest.raises(ValueError, match="not supported"):
            backend_utils.make_causal_lm_steps(object(), backend, "compiled")


def test_make_causal_lm_steps_default_eager(monkeypatch) -> None:
    class _FakeLogits:
        def __init__(self, value: object) -> None:
            self.value = value

        def __getitem__(self, key: object) -> tuple[str, object, object]:
            return ("slice", self.value, key)

    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        argmax=lambda x, axis=-1: ("argmax", x, axis),
        cast=lambda x, dtype: ("cast", x, dtype),
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    class FakeLM:
        def call_with_cache(self, token_ids, cache, idx):
            return _FakeLogits(token_ids), "h", ("cache", idx)

    prefill, decode = backend_utils.make_causal_lm_steps(
        FakeLM(), "numpy", "eager"
    )
    tok, cache = prefill("prompt", "empty")
    assert tok[0] == "cast"
    assert cache == ("cache", 0)
    tok2, cache2 = decode(tok, cache, 3)
    assert tok2[0] == "cast"
    assert cache2 == ("cache", 3)
