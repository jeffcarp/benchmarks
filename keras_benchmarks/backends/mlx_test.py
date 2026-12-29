import platform
import subprocess
import sys
import types

from keras_benchmarks import backend_utils
from keras_benchmarks.backends import base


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
    monkeypatch.setattr(base, "get_cpu_name", lambda: "AMD EPYC")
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


def test_mlx_launch_starts_each_output(monkeypatch) -> None:
    launched = _install_fake_mlx(monkeypatch, is_gpu=True)
    backend_utils.launch_backend("mlx", "out0")
    backend_utils.launch_backend("mlx", "out1")
    assert launched == ["out0", "out1"]
    # Eager backends compute each step as it is called.
    backend_utils.launch_backend("numpy", "out")


def test_make_step_mlx_compiled(monkeypatch) -> None:
    mlx_compiles = 0
    mlx_pkg = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")

    def fake_mx_compile(fn):
        nonlocal mlx_compiles
        mlx_compiles += 1
        return fn

    mlx_core.compile = fake_mx_compile
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

    step = backend_utils.make_step(
        object(),
        lambda a, b: ("mlx", a, b),
        "mlx",
        "compiled",
        donate_argnums=(1,),
    )
    assert mlx_compiles == 1
    assert step("p", "c") == ("mlx", "p", "c")
