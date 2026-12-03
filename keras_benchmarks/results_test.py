import json

import pytest

from keras_benchmarks.results import BenchmarkResult
from keras_benchmarks.results import format_result_filename
from keras_benchmarks.results import format_result_month
from keras_benchmarks.results import write_result


def _make_sample_result(**overrides: object) -> BenchmarkResult:
    fields: dict[str, object] = {
        "run_id": "abc12345",
        "date": "2026-11-21T23:00:00+00:00",
        "workload": "inference",
        "keras_version": "3.15.1",
        "benchmarks_version": "169c6ae",
        "python_version": "3.12.0",
        "backend": "jax",
        "backend_version": "0.12.1",
        "compile_mode": "compiled",
        "accelerator": "CPU",
        "device_name": "Intel Xeon",
        "num_chips": 1,
        "topology": "1x1",
        "host_ram_gb": 8.0,
        "host_os": "Ubuntu 24.04",
        "model": "mlp",
        "task": "forward_pass",
        "precision": "float32",
        "batch_size": 32,
        "num_warmup_runs": 1,
        "num_repeats": 5,
        "ms_per_step": 1.25,
        "ms_per_step_runs": [1.3, 1.25, 1.2, 1.25, 1.28],
        "compile_time_s": 0.45,
        "device_peak_memory_gb": 0.25,
        "host_peak_memory_gb": 0.65,
        "source": "internal",
    }
    fields.update(overrides)
    return BenchmarkResult(**fields)


def test_format_result_filename() -> None:
    result = _make_sample_result()
    assert format_result_filename(result) == (
        "inference-jax-CPU-1x1-mlp-compiled-float32-abc12345.json"
    )


def test_format_result_filename_replaces_hyphens() -> None:
    result = _make_sample_result(workload="fine-tuning", model="resnet-50")
    filename = format_result_filename(result)
    assert filename == (
        "fine_tuning-jax-CPU-1x1-resnet_50-compiled-float32-abc12345.json"
    )
    assert len(filename.removesuffix(".json").split("-")) == 8


def test_format_result_month() -> None:
    assert format_result_month("2026-11-21T23:00:00Z") == "2026-11"


def test_schema_and_python_version_in_output() -> None:
    result = _make_sample_result()
    assert result.schema_version == 1
    payload = result.to_dict()
    assert payload["schema_version"] == 1
    assert payload["python_version"] == "3.12.0"
    loaded = json.loads(result.to_json())
    assert loaded["schema_version"] == 1
    assert loaded["python_version"] == "3.12.0"


def test_to_dict_omits_none_optional_fields() -> None:
    result = _make_sample_result(
        compile_time_s=None,
        device_peak_memory_gb=None,
        host_peak_memory_gb=None,
    )
    payload = result.to_dict()
    assert "compile_time_s" not in payload
    assert "device_peak_memory_gb" not in payload
    assert "host_peak_memory_gb" not in payload
    assert "ttft_ms" not in payload
    assert "keras_hub_version" not in payload
    assert payload["run_id"] == "abc12345"


@pytest.mark.parametrize(
    "overrides",
    [
        {"ms_per_step": float("nan")},
        {"ms_per_step_runs": [1.0, float("inf")]},
    ],
)
def test_to_json_rejects_non_finite_floats(
    overrides: dict[str, object],
) -> None:
    result = _make_sample_result(**overrides)
    with pytest.raises(ValueError):
        result.to_json()


def test_write_result_creates_month_subdir(tmp_path) -> None:
    result = _make_sample_result()
    path = write_result(result, results_dir=tmp_path)
    assert path.parent.name == "2026-11"
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["ms_per_step"] == 1.25
    assert loaded["ms_per_step_runs"] == [1.3, 1.25, 1.2, 1.25, 1.28]
    assert loaded["host_peak_memory_gb"] == 0.65
    assert result.to_dict()["host_peak_memory_gb"] == 0.65
