import importlib.util
import os
import platform
import subprocess
import sys
import types

import numpy as np
import pytest

import keras_benchmarks
import keras_benchmarks.backend_utils as backend_utils


def _install_fake_mlx(
    monkeypatch,
    *,
    is_gpu: bool,
    device_info: dict[str, str] | None = None,
    peak_memory_bytes: int | None = None,
) -> list[object]:
    launched: list[object] = []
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
    mlx_core.async_eval = launched.append
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
    return launched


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
        backend_utils,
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


def _write_pyproject(root, name: str) -> None:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\n', encoding="utf-8"
    )


def test_benchmarks_version_clean_and_dirty(monkeypatch, tmp_path) -> None:
    _write_pyproject(tmp_path, "keras-benchmarks")
    calls: list[list[str]] = []
    status_output = ""

    def fake_check_output(cmd, **_kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        if cmd[:2] == ["git", "rev-parse"]:
            return "abc1234\n"
        if cmd[:2] == ["git", "status"]:
            return status_output
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    source = tmp_path / "keras_benchmarks" / "backend_utils.py"
    monkeypatch.setattr(backend_utils, "__file__", str(source))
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


@pytest.mark.parametrize("pyproject_name", ["other-project", None])
def test_benchmarks_version_ignores_git_of_another_project(
    monkeypatch, tmp_path, pyproject_name
) -> None:
    if pyproject_name is not None:
        _write_pyproject(tmp_path, pyproject_name)

    def fake_check_output(cmd, **_kwargs):
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: None)
    assert (
        backend_utils.get_benchmarks_version() == keras_benchmarks.__version__
    )


def test_benchmarks_version_ignores_git_for_an_installed_copy(
    monkeypatch, tmp_path
) -> None:
    _write_pyproject(tmp_path, "keras-benchmarks")
    # A wheel in a virtualenv inside a checkout of this project.
    installed = tmp_path / ".venv" / "keras_benchmarks" / "backend_utils.py"

    def fake_check_output(cmd, **_kwargs):
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(backend_utils, "__file__", str(installed))
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"


def test_benchmarks_version_without_git(monkeypatch) -> None:
    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "check_output", no_git)
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"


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


class _FakeTensor:
    def __init__(self, device: object) -> None:
        self.device = device


def _torch_device(type_: str, index: int | None = None) -> object:
    return types.SimpleNamespace(type=type_, index=index)


def _install_fake_torch(
    monkeypatch,
    keras_device: str = "cpu",
    *,
    keras_backend: str = "torch",
    cuda: bool = False,
    mps: bool = False,
) -> list[tuple]:
    calls: list[tuple] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.device = _torch_device
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda,
        current_device=lambda: 0,
        device_count=lambda: 2,
        get_device_name=lambda index: f"GPU {index}",
        synchronize=lambda d=None: calls.append(("cuda.synchronize", d)),
        max_memory_allocated=lambda d=None: (
            calls.append(("cuda.max_memory_allocated", d)) or 1024**3
        ),
    )
    fake_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: mps)
    )
    fake_torch.mps = types.SimpleNamespace(
        synchronize=lambda: calls.append(("mps.synchronize",)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    type_, _, index = keras_device.partition(":")
    resolved = _torch_device(type_, int(index) if index else None)
    fake_keras = types.ModuleType("keras")
    fake_keras.config = types.SimpleNamespace(backend=lambda: keras_backend)
    fake_keras.ops = types.SimpleNamespace(
        zeros=lambda _shape: _FakeTensor(resolved)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    return calls


def test_torch_mps_on_darwin_reports_gpu(monkeypatch) -> None:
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
    calls = _install_fake_torch(monkeypatch, "mps", mps=True)

    assert backend_utils.get_hardware_metadata("torch") == {
        "accelerator": "GPU",
        "device_name": "Apple M4",
        "num_chips": 1,
        "topology": "1x1",
    }
    backend_utils.sync_backend("torch")
    assert calls == [("mps.synchronize",)]


def test_torch_forced_cpu_reports_cpu(monkeypatch) -> None:
    # MPS is there, but Keras was told to use the CPU.
    calls = _install_fake_torch(monkeypatch, "cpu", mps=True)

    assert backend_utils.get_hardware_metadata("torch")["accelerator"] == "CPU"
    backend_utils.sync_backend("torch")
    assert backend_utils.get_device_peak_memory_gb("torch") is None
    assert calls == []


def test_torch_forced_cuda_index_uses_that_gpu(monkeypatch) -> None:
    calls = _install_fake_torch(monkeypatch, "cuda:1", cuda=True)

    hw = backend_utils.get_hardware_metadata("torch")
    assert hw["accelerator"] == "GPU"
    assert hw["device_name"] == "GPU 1"
    # The fake box has two GPUs but the run uses one.
    assert (hw["num_chips"], hw["topology"]) == (1, "1x1")
    backend_utils.sync_backend("torch")
    assert backend_utils.get_device_peak_memory_gb("torch") == 1.0
    assert [(name, d.type, d.index) for name, d in calls] == [
        ("cuda.synchronize", "cuda", 1),
        ("cuda.max_memory_allocated", "cuda", 1),
    ]


def test_torch_sync_uses_the_output_device(monkeypatch) -> None:
    calls = _install_fake_torch(monkeypatch, "cpu", cuda=True)

    backend_utils.sync_backend("torch", _FakeTensor(_torch_device("cuda", 1)))
    assert [(name, d.type, d.index) for name, d in calls] == [
        ("cuda.synchronize", "cuda", 1),
    ]


def test_torch_device_follows_each_call(monkeypatch) -> None:
    _install_fake_torch(monkeypatch, "cpu", cuda=True)
    assert backend_utils.get_hardware_metadata("torch")["accelerator"] == "CPU"
    _install_fake_torch(monkeypatch, "cuda:0", cuda=True)
    assert backend_utils.get_hardware_metadata("torch")["accelerator"] == "GPU"


def test_torch_under_another_keras_backend(monkeypatch) -> None:
    calls = _install_fake_torch(
        monkeypatch, "cpu", keras_backend="numpy", cuda=True
    )

    assert backend_utils.get_hardware_metadata("torch")["accelerator"] == "GPU"
    backend_utils.sync_backend("torch")
    assert [(name, d.type) for name, d in calls] == [
        ("cuda.synchronize", "cuda")
    ]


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


def test_tensorflow_hardware_metadata_counts_the_device_in_use(
    monkeypatch,
) -> None:
    gpus = [
        types.SimpleNamespace(name=f"/physical_device:GPU:{i}") for i in (0, 1)
    ]
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: gpus if kind == "GPU" else [],
        experimental=types.SimpleNamespace(
            get_device_details=lambda _dev: {"device_name": "Fake GPU"}
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    hw = backend_utils.get_hardware_metadata("tensorflow")
    assert (hw["num_chips"], hw["topology"]) == (1, "1x1")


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

    assert backend_utils.JaxAdapter._device() is cpu0
    assert backend_utils.get_hardware_metadata("jax")["accelerator"] == "CPU"
    assert backend_utils.get_device_peak_memory_gb("jax") is None

    active["device"] = gpu1
    assert backend_utils.JaxAdapter._device() is gpu1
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


def test_tensorflow_version_falls_back_to_other_distributions(
    monkeypatch,
) -> None:
    versions = {"tensorflow-cpu": "2.19.0"}
    monkeypatch.setattr(
        backend_utils, "get_package_version", lambda pkg: versions.get(pkg)
    )
    assert backend_utils.get_backend_version("tensorflow") == "2.19.0"

    versions.clear()
    versions["tensorflow-macos"] = "2.16.2"
    assert backend_utils.get_backend_version("tensorflow") == "2.16.2"

    versions.clear()
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.__version__ = "2.20.0"
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert backend_utils.get_backend_version("tensorflow") == "2.20.0"

    monkeypatch.setitem(sys.modules, "tensorflow", None)
    assert backend_utils.get_backend_version("tensorflow") == "unknown"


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


def test_tensorflow_forced_cpu_and_selected_gpu_device(monkeypatch) -> None:
    gpus = [
        types.SimpleNamespace(name=f"/physical_device:GPU:{i}") for i in (0, 1)
    ]
    state = {
        "logical_gpus": [
            types.SimpleNamespace(name=f"/device:GPU:{i}") for i in (0, 1)
        ],
        "placed_device": "/job:localhost/replica:0/task:0/device:CPU:0",
    }
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.zeros = lambda _shape, dtype="float32": types.SimpleNamespace(
        device=state["placed_device"], dtype=dtype
    )
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: gpus if kind == "GPU" else [],
        get_visible_devices=lambda kind: gpus if kind == "GPU" else [],
        list_logical_devices=lambda kind: (
            state["logical_gpus"] if kind == "GPU" else []
        ),
        experimental=types.SimpleNamespace(
            get_device_details=lambda dev: {
                "device_name": f"Card {dev.name.rsplit(':', 1)[-1]}"
            },
            get_memory_info=lambda dev: (
                {"peak": 3 * (1024**3)}
                if dev == "GPU:1"
                else (_ for _ in ()).throw(
                    AssertionError(f"unexpected memory query on {dev}")
                )
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    # Physical GPUs exist, but placement is forced onto CPU.
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["accelerator"]
        == "CPU"
    )
    assert backend_utils.get_device_peak_memory_gb("tensorflow") is None

    # Placement targets GPU:1 specifically.
    state["placed_device"] = "/job:localhost/replica:0/task:0/device:GPU:1"
    assert backend_utils.get_hardware_metadata("tensorflow") == {
        "accelerator": "GPU",
        "device_name": "Card 1",
        "num_chips": 1,
        "topology": "1x1",
    }
    assert backend_utils.get_device_peak_memory_gb("tensorflow") == 3.0

    # GPUs hidden via `set_visible_devices([], "GPU")`.
    state["logical_gpus"] = []
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["accelerator"]
        == "CPU"
    )
    assert backend_utils.get_device_peak_memory_gb("tensorflow") is None


def test_tensorflow_split_logical_gpus_map_to_physical_gpu(
    monkeypatch,
) -> None:
    gpus = [
        types.SimpleNamespace(name=f"/physical_device:GPU:{i}") for i in (0, 1)
    ]
    state = {
        "placed_device": "/job:localhost/replica:0/task:0/device:GPU:2",
    }
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.zeros = lambda _shape, dtype="float32": types.SimpleNamespace(
        device=state["placed_device"], dtype=dtype
    )
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: gpus if kind == "GPU" else [],
        get_visible_devices=lambda kind: gpus if kind == "GPU" else [],
        list_logical_devices=lambda kind: (
            [types.SimpleNamespace(name=f"/device:GPU:{i}") for i in range(4)]
            if kind == "GPU"
            else []
        ),
        get_logical_device_configuration=lambda _dev: [object(), object()],
        experimental=types.SimpleNamespace(
            get_device_details=lambda dev: {
                "device_name": f"Card {dev.name.rsplit(':', 1)[-1]}"
            },
            get_memory_info=lambda dev: (
                {"peak": 4 * (1024**3)}
                if dev == "GPU:2"
                else (_ for _ in ()).throw(
                    AssertionError(f"unexpected memory query on {dev}")
                )
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    assert backend_utils.get_hardware_metadata("tensorflow") == {
        "accelerator": "GPU",
        "device_name": "Card 1",
        "num_chips": 1,
        "topology": "1x1",
    }
    assert backend_utils.get_device_peak_memory_gb("tensorflow") == 4.0

    # Out-of-range logical GPU index does not guess GPU:0.
    state["placed_device"] = "/job:localhost/replica:0/task:0/device:GPU:4"
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["accelerator"]
        == "CPU"
    )
    assert backend_utils.get_device_peak_memory_gb("tensorflow") is None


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
        "accelerator": "GPU",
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


def test_mlx_launch_starts_each_output(monkeypatch) -> None:
    launched = _install_fake_mlx(monkeypatch, is_gpu=True)
    backend_utils.launch_backend("mlx", "out0")
    backend_utils.launch_backend("mlx", "out1")
    assert launched == ["out0", "out1"]
    # Eager backends compute each step as it is called.
    backend_utils.launch_backend("numpy", "out")


def _broken_keras(error: Exception) -> types.ModuleType:
    def backend() -> str:
        raise error

    keras = types.ModuleType("keras")
    keras.config = types.SimpleNamespace(backend=backend)
    return keras


@pytest.mark.parametrize(
    "keras",
    [
        # Importing keras fails, as it does when its backend is not installed.
        None,
        # A jaxlib that does not match jax fails while Keras loads it.
        _broken_keras(RuntimeError("jaxlib version mismatch")),
    ],
)
def test_torch_without_a_loadable_keras_backend(monkeypatch, keras) -> None:
    calls = _install_fake_torch(monkeypatch, "cpu", cuda=True)
    monkeypatch.setitem(sys.modules, "keras", keras)

    backend_utils.sync_backend("torch")
    assert backend_utils.get_hardware_metadata("torch")["accelerator"] == "GPU"
    assert [(name, d.type, d.index) for name, d in calls] == [
        ("cuda.synchronize", "cuda", 0),
    ]


def test_torch_output_device_does_not_load_keras(monkeypatch) -> None:
    calls = _install_fake_torch(monkeypatch, "cpu", cuda=True)
    monkeypatch.setitem(
        sys.modules, "keras", _broken_keras(AssertionError("keras was loaded"))
    )

    backend_utils.sync_backend("torch", _FakeTensor(_torch_device("cuda", 1)))
    assert [(name, d.type, d.index) for name, d in calls] == [
        ("cuda.synchronize", "cuda", 1),
    ]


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
    monkeypatch.setattr(backend_utils, "_get_cpu_name", lambda: "AMD EPYC")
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

    cpu_dist = _fake_jax_distribution([_FakeJaxDevice("cpu")] * 2, (2,))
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
