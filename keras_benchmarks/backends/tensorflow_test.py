import sys
import types

from keras_benchmarks import backend_utils
from keras_benchmarks.backends import base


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


def test_tensorflow_version_falls_back_to_other_distributions(
    monkeypatch,
) -> None:
    versions = {"tensorflow-cpu": "2.19.0"}
    monkeypatch.setattr(
        base, "get_package_version", lambda pkg: versions.get(pkg)
    )
    assert backend_utils.get_backend_version("tensorflow") == "2.19.0"

    versions.clear()
    versions["tensorflow-macos"] = "2.16.2"
    assert backend_utils.get_backend_version("tensorflow") == "2.16.2"

    versions.clear()
    versions["tensorflow-tpu"] = "2.19.1"
    assert backend_utils.get_backend_version("tensorflow") == "2.19.1"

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


def test_tensorflow_tpu_metadata_peak_memory_and_xla(monkeypatch) -> None:
    peak_bytes = int(2.5 * (1024**3))
    tpu = types.SimpleNamespace(name="/physical_device:TPU:0")
    tf_function_kwargs: list[dict[str, object]] = []
    state = {
        "logical_tpus": [types.SimpleNamespace(name="/device:TPU:0")],
        "placed_device": "/job:localhost/replica:0/task:0/device:TPU:0",
    }

    def fake_tf_function(fn, **kwargs):
        tf_function_kwargs.append(kwargs)
        return fn

    fake_tf = types.ModuleType("tensorflow")
    fake_tf.function = fake_tf_function
    fake_tf.zeros = lambda _shape, dtype="float32": types.SimpleNamespace(
        device=state["placed_device"], dtype=dtype
    )
    fake_tf.config = types.SimpleNamespace(
        list_physical_devices=lambda kind: [tpu] if kind == "TPU" else [],
        get_visible_devices=lambda kind: [tpu] if kind == "TPU" else [],
        list_logical_devices=lambda kind: (
            state["logical_tpus"] if kind == "TPU" else []
        ),
        experimental=types.SimpleNamespace(
            get_device_details=lambda _dev: {"device_name": "TPU v5 lite"},
            get_memory_info=lambda dev: (
                {"peak": peak_bytes} if dev == "TPU:0" else {}
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    assert backend_utils.get_hardware_metadata("tensorflow") == {
        "accelerator": "TPU",
        "device_name": "TPU v5 lite",
        "num_chips": 1,
        "topology": "1x1",
    }
    assert backend_utils.get_device_peak_memory_gb("tensorflow") == round(
        peak_bytes / (1024**3), 4
    )

    class FakeModel:
        def __call__(self, x, training=False):
            return ("tf_tpu_out", x, training)

    step = backend_utils.make_inference_step(
        FakeModel(), "tensorflow", "compiled"
    )
    assert tf_function_kwargs == [{"jit_compile": True}]
    assert step("x_in") == ("tf_tpu_out", "x_in", False)

    # Physical TPU exists, but placement is still on CPU.
    state["placed_device"] = "/job:localhost/replica:0/task:0/device:CPU:0"
    assert (
        backend_utils.get_hardware_metadata("tensorflow")["accelerator"]
        == "CPU"
    )
    assert backend_utils.get_device_peak_memory_gb("tensorflow") is None
    backend_utils.make_inference_step(FakeModel(), "tensorflow", "compiled")
    assert tf_function_kwargs[-1] == {"jit_compile": False}
