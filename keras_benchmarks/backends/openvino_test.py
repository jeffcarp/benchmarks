import importlib.util
import json
import sys
import types

import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks import run
from keras_benchmarks.backends import base


def _install_fake_openvino(
    monkeypatch, *, device: str, full_name: str = ""
) -> None:
    fake_ov = types.ModuleType("openvino")
    fake_ov.Core = lambda: types.SimpleNamespace(
        get_property=lambda dev, prop: (
            full_name if (dev, prop) == (device, "FULL_DEVICE_NAME") else ""
        )
    )
    ov_pkg = types.ModuleType("keras_openvino")
    ov_src = types.ModuleType("keras_openvino.src")
    ov_utils = types.ModuleType("keras_openvino.src.utils")
    ov_utils.get_device = lambda: device
    monkeypatch.setitem(sys.modules, "openvino", fake_ov)
    monkeypatch.setitem(sys.modules, "keras_openvino", ov_pkg)
    monkeypatch.setitem(sys.modules, "keras_openvino.src", ov_src)
    monkeypatch.setitem(sys.modules, "keras_openvino.src.utils", ov_utils)


@pytest.mark.parametrize(
    ("device", "full_name", "expected_accel", "expected_name"),
    [
        ("CPU", "Intel Xeon 8480+", "CPU", "Intel Xeon 8480+"),
        ("GPU.0", "Intel Arc A770", "GPU", "Intel Arc A770"),
        ("NPU", "Intel AI Boost", "NPU", "Intel AI Boost"),
        ("CPU", "", "CPU", "Fallback CPU"),
        ("NPU.0", "", "NPU", "NPU"),
    ],
)
def test_openvino_hardware_metadata(
    monkeypatch, device, full_name, expected_accel, expected_name
) -> None:
    monkeypatch.setattr(base, "get_cpu_name", lambda: "Fallback CPU")
    _install_fake_openvino(monkeypatch, device=device, full_name=full_name)

    assert backend_utils.get_hardware_metadata("openvino") == {
        "accelerator": expected_accel,
        "device_name": expected_name,
        "num_chips": 1,
        "topology": "1x1",
    }


def test_openvino_compiled_step_uses_predict_step() -> None:
    class FakeModel:
        def predict_step(self, data):
            return ("ov_compiled", data)

    step = backend_utils.make_inference_step(
        FakeModel(), "openvino", "compiled"
    )
    assert step("x_in") == ("ov_compiled", ("x_in",))


def test_openvino_launch_and_sync_materialize_once(monkeypatch) -> None:
    eval_calls = 0

    class FakeOutput:
        def __init__(self, node_type: str) -> None:
            self._node_type = node_type

        def get_node(self):
            return types.SimpleNamespace(get_type_name=lambda: self._node_type)

        def get_element_type(self):
            return "f32"

    class FakeOVTensor:
        def __init__(self, node_type: str = "Add") -> None:
            self.output = FakeOutput(node_type)

    def fake_convert_to_numpy(tensor):
        nonlocal eval_calls
        eval_calls += 1
        return ("np_val", tensor)

    ov_pkg = types.ModuleType("keras_openvino")
    ov_src = types.ModuleType("keras_openvino.src")
    ov_ops = types.ModuleType("keras_openvino.src.ops")
    ov_core = types.ModuleType("keras_openvino.src.ops.core")
    ov_core.OpenVINOKerasTensor = FakeOVTensor
    ov_core.convert_to_numpy = fake_convert_to_numpy
    ov_core.make_constant = lambda _arr, _dtype: FakeOutput("Constant")
    monkeypatch.setitem(sys.modules, "keras_openvino", ov_pkg)
    monkeypatch.setitem(sys.modules, "keras_openvino.src", ov_src)
    monkeypatch.setitem(sys.modules, "keras_openvino.src.ops", ov_ops)
    monkeypatch.setitem(sys.modules, "keras_openvino.src.ops.core", ov_core)

    backend_utils.sync_backend("openvino")
    backend_utils.sync_backend("openvino", "already_numpy")
    assert eval_calls == 0

    tensor = FakeOVTensor()
    nested = {"logits": (tensor, "already_numpy")}
    backend_utils.launch_backend("openvino", nested)
    assert eval_calls == 1
    # Already backed by a Constant node, so the trailing sync does not rerun.
    backend_utils.sync_backend("openvino", nested)
    assert eval_calls == 1


@pytest.mark.skipif(
    importlib.util.find_spec("keras_openvino") is None,
    reason="needs keras-openvino",
)
def test_openvino_end_to_end_compiled_and_eager(tmp_path) -> None:
    for mode in ("compiled", "eager"):
        exit_code = run.main(
            [
                "--backend",
                "openvino",
                "--model",
                "mlp",
                "--compile-mode",
                mode,
                "--batch-size",
                "4",
                "--num-repeats",
                "1",
                "--steps-per-repeat",
                "2",
                "--results-dir",
                str(tmp_path / mode),
            ]
        )
        assert exit_code == 0

    (compiled_file,) = (tmp_path / "compiled").rglob("*.json")
    (eager_file,) = (tmp_path / "eager").rglob("*.json")
    compiled = json.loads(compiled_file.read_text(encoding="utf-8"))
    eager = json.loads(eager_file.read_text(encoding="utf-8"))
    assert compiled["compile_mode"] == "compiled"
    assert compiled["compile_time_s"] > 0.0
    assert compiled["backend_plugin_version"] is not None
    assert eager["compile_mode"] == "eager"
    assert "compile_time_s" not in eager
