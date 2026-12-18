import platform
import subprocess
import sys
import types

import pytest

from keras_benchmarks import backend_utils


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


def _broken_keras(error: Exception) -> types.ModuleType:
    def backend() -> str:
        raise error

    keras = types.ModuleType("keras")
    keras.config = types.SimpleNamespace(backend=backend)
    return keras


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


def test_torch_mps_peak_memory(monkeypatch) -> None:
    _install_fake_torch(monkeypatch, "mps", mps=True)
    peak_bytes = int(2.5 * (1024**3))
    sys.modules["torch"].mps.driver_allocated_memory = lambda: peak_bytes

    assert backend_utils.get_device_peak_memory_gb("torch") == 2.5


@pytest.mark.parametrize(
    "output",
    [
        (_FakeTensor(_torch_device("mps")), "cache"),
        ["meta", _FakeTensor(_torch_device("mps"))],
        {"logits": (None, _FakeTensor(_torch_device("mps")))},
    ],
)
def test_torch_sync_walks_nested_outputs(monkeypatch, output) -> None:
    calls = _install_fake_torch(monkeypatch, "cpu", mps=True)

    backend_utils.sync_backend("torch", output)
    assert calls == [("mps.synchronize",)]


def test_torch_sync_ignores_non_tensor_containers(monkeypatch) -> None:
    calls = _install_fake_torch(monkeypatch, "cpu", mps=True)

    backend_utils.sync_backend("torch", ({}, ["not-a-tensor"]))
    assert calls == []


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


def test_make_causal_lm_steps_torch_eager_and_compiled(monkeypatch) -> None:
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

    no_grad_depth = 0
    torch_compiles = 0

    class FakeNoGrad:
        def __enter__(self):
            nonlocal no_grad_depth
            no_grad_depth += 1

        def __exit__(self, *_args):
            nonlocal no_grad_depth
            no_grad_depth -= 1

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = FakeNoGrad

    def fake_torch_compile(fn):
        nonlocal torch_compiles
        torch_compiles += 1

        def wrapped(*args):
            assert no_grad_depth > 0
            return fn(*args)

        return wrapped

    fake_torch.compile = fake_torch_compile
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeLM:
        def call_with_cache(self, token_ids, cache, idx):
            assert no_grad_depth > 0
            return _FakeLogits(token_ids), "h", ("cache", idx)

    prefill_e, decode_e = backend_utils.make_causal_lm_steps(
        FakeLM(), "torch", "eager"
    )
    assert torch_compiles == 0
    assert prefill_e("p", "c")[1] == ("cache", 0)
    assert decode_e("t", "c", 1)[1] == ("cache", 1)
    assert no_grad_depth == 0

    prefill_c, decode_c = backend_utils.make_causal_lm_steps(
        FakeLM(), "torch", "compiled"
    )
    assert torch_compiles == 2
    assert prefill_c("p", "c")[1] == ("cache", 0)
    assert decode_c("t", "c", 2)[1] == ("cache", 2)
    assert no_grad_depth == 0
