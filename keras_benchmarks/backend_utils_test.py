import platform
import subprocess
import sys
import types

import pytest

import keras_benchmarks.backend_utils as backend_utils


def _install_fake_mlx(
    monkeypatch,
    *,
    is_gpu: bool,
    device_info: dict[str, str] | None = None,
    peak_memory_bytes: int | None = None,
) -> None:
    gpu_token = object()
    cpu_token = object()
    mlx_pkg = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")
    mlx_core.gpu = gpu_token
    mlx_core.cpu = cpu_token
    mlx_core.default_device = lambda: types.SimpleNamespace(
        type=gpu_token if is_gpu else cpu_token
    )
    if device_info is not None:
        mlx_core.device_info = lambda: device_info
    if peak_memory_bytes is not None:
        mlx_core.get_peak_memory = lambda: peak_memory_bytes
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)


def test_host_metadata_helpers() -> None:
    assert backend_utils.get_host_ram_gb() > 0.0
    assert len(backend_utils.get_host_os()) > 0
    assert backend_utils.get_package_version("pytest") is not None


def test_backend_version_helpers(monkeypatch) -> None:
    versions = {"paddlepaddle": "3.0.0", "keras-mlx": "0.1.0"}
    monkeypatch.setattr(
        backend_utils,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )
    assert backend_utils.get_backend_version("paddle") == "3.0.0"
    assert backend_utils.get_backend_version("jax") == "unknown"
    assert backend_utils.get_backend_plugin_version("mlx") == "0.1.0"
    assert backend_utils.get_backend_plugin_version("jax") is None


def test_hardware_metadata_cpu_fields() -> None:
    hw = backend_utils.get_hardware_metadata("numpy")
    assert hw["accelerator"] == "CPU"
    assert hw["num_chips"] == 1
    assert hw["topology"] == "1x1"
    assert isinstance(hw["device_name"], str)


def test_device_peak_memory_returns_none_for_cpu_backend() -> None:
    assert backend_utils.get_device_peak_memory_gb("numpy") is None


def test_host_peak_memory_positive() -> None:
    host_gb = backend_utils.get_host_peak_memory_gb()
    assert host_gb is not None
    assert host_gb > 0.0


def test_benchmarks_version_clean_and_dirty(monkeypatch) -> None:
    calls: list[list[str]] = []
    status_output = ""

    def fake_check_output(cmd, **_kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["git", "rev-parse"]:
            return "abc1234\n"
        if cmd[:2] == ["git", "status"]:
            return status_output
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert backend_utils.get_benchmarks_version() == "abc1234"
    assert [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ] in calls

    calls.clear()
    status_output = " M keras_benchmarks/backend_utils.py\n"
    assert backend_utils.get_benchmarks_version() == "abc1234-dirty"
    assert [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ] in calls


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
    assert backend_utils._get_cpu_name() == "Apple M4"
    hw = backend_utils.get_hardware_metadata("numpy")
    assert hw["accelerator"] == "CPU"
    assert hw["device_name"] == "Apple M4"


def test_torch_mps_on_darwin_uses_chip_name(monkeypatch) -> None:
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
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.mps = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    hw = backend_utils.get_hardware_metadata("torch")
    assert hw == {
        "accelerator": "Apple Silicon",
        "device_name": "Apple M4",
        "num_chips": 1,
        "topology": "1x1",
    }


def test_tensorflow_gpu_hardware_metadata_and_fallback(monkeypatch) -> None:
    gpu = types.SimpleNamespace(name="/physical_device:GPU:0")
    experimental = types.SimpleNamespace(
        get_device_details=lambda _dev: {
            "device_name": "NVIDIA GeForce RTX 5070 Ti"
        }
    )
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: [gpu] if kind == "GPU" else [],
        experimental=experimental,
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    hw = backend_utils.get_hardware_metadata("tensorflow")
    assert hw == {
        "accelerator": "GPU",
        "device_name": "NVIDIA GeForce RTX 5070 Ti",
        "num_chips": 1,
        "topology": "1x1",
    }

    experimental.get_device_details = lambda _dev: {}
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["device_name"]
        == "/physical_device:GPU:0"
    )

    def raise_details(_dev):
        raise RuntimeError("not supported")

    experimental.get_device_details = raise_details
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["device_name"]
        == "/physical_device:GPU:0"
    )


def test_tensorflow_sync_uses_numpy_not_async_wait(monkeypatch) -> None:
    async_wait_called = False
    numpy_calls = 0

    def fail_async_wait() -> None:
        nonlocal async_wait_called
        async_wait_called = True
        raise AssertionError("async_wait should not be called")

    class FakeTensor:
        def numpy(self):
            nonlocal numpy_calls
            numpy_calls += 1
            return [1.0]

    fake_tf = types.ModuleType("tensorflow")
    fake_tf.experimental = types.SimpleNamespace(async_wait=fail_async_wait)
    fake_tf.nest = types.SimpleNamespace(
        map_structure=lambda fn, structure: (
            [fn(x) for x in structure]
            if isinstance(structure, list)
            else fn(structure)
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    backend_utils.sync_backend("tensorflow", [FakeTensor(), FakeTensor()])
    assert not async_wait_called
    assert numpy_calls == 2


def test_tensorflow_gpu_peak_memory_gb(monkeypatch) -> None:
    peak_bytes = int(1.57 * (1024**3))
    gpu = types.SimpleNamespace(name="/physical_device:GPU:0")
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: [gpu] if kind == "GPU" else [],
        experimental=types.SimpleNamespace(
            get_memory_info=lambda dev: (
                {"peak": peak_bytes} if dev == "GPU:0" else {}
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    assert backend_utils.get_device_peak_memory_gb("tensorflow") == round(
        peak_bytes / (1024**3), 4
    )


def test_mlx_hardware_metadata_darwin_gpu(monkeypatch) -> None:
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
    _install_fake_mlx(monkeypatch, is_gpu=True)

    assert backend_utils.get_hardware_metadata("mlx") == {
        "accelerator": "Apple Silicon",
        "device_name": "Apple M4",
        "num_chips": 1,
        "topology": "1x1",
    }


def test_mlx_hardware_metadata_linux_gpu(monkeypatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    _install_fake_mlx(
        monkeypatch,
        is_gpu=True,
        device_info={"device_name": "NVIDIA GeForce RTX 5070 Ti"},
    )

    assert backend_utils.get_hardware_metadata("mlx") == {
        "accelerator": "GPU",
        "device_name": "NVIDIA GeForce RTX 5070 Ti",
        "num_chips": 1,
        "topology": "1x1",
    }


def test_mlx_hardware_metadata_linux_cpu_fallback(monkeypatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(backend_utils, "_get_cpu_name", lambda: "AMD EPYC")
    _install_fake_mlx(monkeypatch, is_gpu=False)

    assert backend_utils.get_hardware_metadata("mlx") == {
        "accelerator": "CPU",
        "device_name": "AMD EPYC",
        "num_chips": 1,
        "topology": "1x1",
    }


def test_mlx_peak_memory_gpu_vs_cpu(monkeypatch) -> None:
    peak_bytes = int(1.51 * 1024**3)
    _install_fake_mlx(monkeypatch, is_gpu=True, peak_memory_bytes=peak_bytes)
    assert backend_utils.get_device_peak_memory_gb("mlx") == round(
        peak_bytes / (1024**3), 4
    )

    _install_fake_mlx(monkeypatch, is_gpu=False, peak_memory_bytes=peak_bytes)
    assert backend_utils.get_device_peak_memory_gb("mlx") is None


def test_missing_resource_module_returns_none(monkeypatch) -> None:
    assert not hasattr(backend_utils, "resource")
    monkeypatch.setitem(sys.modules, "resource", None)
    assert backend_utils.get_host_peak_memory_gb() is None


def test_backend_adapter_registry_dispatch(monkeypatch) -> None:
    monkeypatch.setattr(
        backend_utils,
        "_BACKEND_ADAPTERS",
        dict(backend_utils._BACKEND_ADAPTERS),
    )
    synced_outputs: list[object] = []

    class CustomAdapter(backend_utils.BackendAdapter):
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

    versions = {"custom-dist": "1.2.3", "keras-custom": "0.4.0"}
    monkeypatch.setattr(
        backend_utils,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )

    backend_utils.register_backend_adapter(CustomAdapter())
    assert backend_utils.get_backend_version("custom_be") == "1.2.3"
    assert backend_utils.get_backend_plugin_version("custom_be") == "0.4.0"
    assert backend_utils.get_hardware_metadata("custom_be")["accelerator"] == (
        "NPU"
    )
    backend_utils.sync_backend("custom_be", "out_tensor")
    assert synced_outputs == ["out_tensor"]
    assert backend_utils.get_device_peak_memory_gb("custom_be") == 3.25


def test_supports_compile() -> None:
    for backend in ("jax", "tensorflow", "torch", "mlx"):
        assert backend_utils.supports_compile(backend) is True
    for backend in ("numpy", "openvino", "paddle", "unknown_be"):
        assert backend_utils.supports_compile(backend) is False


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


def test_mlx_compiled_step_uses_mx_compile(monkeypatch) -> None:
    compile_calls = 0
    mlx_pkg = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")

    def fake_compile(fn):
        nonlocal compile_calls
        compile_calls += 1
        return fn

    mlx_core.compile = fake_compile
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

    class FakeModel:
        def __call__(self, x, training=False):
            return ("mlx_out", x, training)

    step = backend_utils.make_inference_step(FakeModel(), "mlx", "compiled")
    assert compile_calls == 1
    assert step("x_in") == ("mlx_out", "x_in", False)


def test_torch_inference_steps_use_no_grad(monkeypatch) -> None:
    no_grad_depth = 0
    compile_calls = 0

    class FakeNoGrad:
        def __enter__(self):
            nonlocal no_grad_depth
            no_grad_depth += 1

        def __exit__(self, *_args):
            nonlocal no_grad_depth
            no_grad_depth -= 1

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = FakeNoGrad

    def fake_compile(model):
        nonlocal compile_calls
        compile_calls += 1

        def compiled_fn(x, training=False):
            assert no_grad_depth > 0
            return ("compiled", x, training)

        return compiled_fn

    fake_torch.compile = fake_compile
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeModel:
        def __call__(self, x, training=False):
            assert no_grad_depth > 0
            return ("eager", x, training)

    model = FakeModel()
    eager_step = backend_utils.make_inference_step(model, "torch", "eager")
    assert eager_step("x_eager") == ("eager", "x_eager", False)
    assert compile_calls == 0
    assert no_grad_depth == 0

    compiled_step = backend_utils.make_inference_step(
        model, "torch", "compiled"
    )
    assert compile_calls == 1
    assert compiled_step("x_comp") == ("compiled", "x_comp", False)
    assert no_grad_depth == 0


def test_tensorflow_compiled_step_uses_tf_function_without_xla(
    monkeypatch,
) -> None:
    tf_function_kwargs: list[dict[str, object]] = []
    fake_tf = types.ModuleType("tensorflow")

    def fake_tf_function(fn, **kwargs):
        tf_function_kwargs.append(kwargs)
        return fn

    fake_tf.function = fake_tf_function
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    class FakeModel:
        def __call__(self, x, training=False):
            return ("tf_out", x, training)

    step = backend_utils.make_inference_step(
        FakeModel(), "tensorflow", "compiled"
    )
    assert tf_function_kwargs == [{"jit_compile": False}]
    assert step("x_in") == ("tf_out", "x_in", False)


def test_make_inference_step_rejects_invalid_and_unsupported() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        backend_utils.make_inference_step(object(), "jax", "invalid")

    for backend in ("numpy", "openvino", "paddle"):
        with pytest.raises(ValueError, match="not supported"):
            backend_utils.make_inference_step(object(), backend, "compiled")
