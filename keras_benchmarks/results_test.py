import json

import pytest

from keras_benchmarks import validate_results
from keras_benchmarks.results import SCHEMA_VERSION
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


def test_validate_result_accepts_optional_fields(tmp_path) -> None:
    result = _make_sample_result()
    payload = result.to_dict()
    payload["steps_per_repeat"] = None
    payload["host_ram_gb"] = 8
    path = write_result(result, results_dir=tmp_path)
    path.write_text(json.dumps(payload), encoding="utf-8")
    validate_results.validate_result_file(path, tmp_path)


@pytest.mark.parametrize("steps_per_repeat", [None, 256])
def test_validate_result_uses_utc_month_and_sanitized_filename(
    tmp_path, steps_per_repeat
) -> None:
    result = _make_sample_result(
        date="2026-12-01T00:30:00+01:00",
        accelerator="Apple Silicon",
        model="resnet-50",
        steps_per_repeat=steps_per_repeat,
    )
    path = write_result(result, results_dir=tmp_path)
    assert path.parent.name == "2026-11"
    assert "Apple_Silicon-1x1-resnet_50-" in path.name
    validate_results.validate_result_file(path, tmp_path)


@pytest.mark.parametrize("field", ["backend", "schema_version"])
def test_validate_result_rejects_missing_required_fields(
    tmp_path, field
) -> None:
    result = _make_sample_result()
    path = write_result(result, results_dir=tmp_path)
    payload = result.to_dict()
    del payload[field]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=f"missing required fields: {field}"):
        validate_results.validate_result_file(path, tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("extra_field", 1, "unknown fields: extra_field"),
        ("backend", 3, "field 'backend' must have type str"),
        ("num_repeats", True, "field 'num_repeats' must have type int"),
        ("steps_per_repeat", "256", "field 'steps_per_repeat' must have type"),
        (
            "ms_per_step",
            float("nan"),
            "field 'ms_per_step' must have type float",
        ),
        ("ms_per_step_runs", "1.2", "field 'ms_per_step_runs' must have type"),
        (
            "ms_per_step_runs",
            [1.2, True],
            "field 'ms_per_step_runs' must have type",
        ),
        (
            "ms_per_step_runs",
            [1.2, float("inf")],
            "field 'ms_per_step_runs' must have type",
        ),
        ("schema_version", SCHEMA_VERSION + 1, "schema_version must be"),
        ("date", "2026-11-21", "must include a timezone offset"),
        ("date", "invalid date", "must be an ISO 8601 timestamp"),
    ],
)
def test_validate_result_rejects_invalid_fields(
    tmp_path, field, value, message
) -> None:
    result = _make_sample_result()
    path = write_result(result, results_dir=tmp_path)
    payload = result.to_dict()
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_results.validate_result_file(path, tmp_path)


@pytest.mark.parametrize(
    ("directory", "filename"),
    [
        ("2026-11", "wrong-name.json"),
        ("2026-12", None),
        ("2026-11/nested", None),
        (".", None),
    ],
)
def test_validate_result_rejects_mismatched_path(
    tmp_path, directory, filename
) -> None:
    path = write_result(_make_sample_result(), results_dir=tmp_path)
    wrong_path = tmp_path / directory / (filename or path.name)
    wrong_path.parent.mkdir(parents=True, exist_ok=True)
    path.rename(wrong_path)

    with pytest.raises(ValueError, match="expected path") as error:
        validate_results.validate_result_file(wrong_path, tmp_path)
    assert str(path) in str(error.value)


def test_validator_cli_reports_each_invalid_file(tmp_path, capsys) -> None:
    valid_path = write_result(_make_sample_result(), results_dir=tmp_path)
    broken = valid_path.with_name("broken.json")
    broken.write_text("{", encoding="utf-8")
    wrong_object = valid_path.with_name("wrong-object.json")
    wrong_object.write_text("[]", encoding="utf-8")

    assert validate_results.main(["--results-dir", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert f"{broken}:" in errors
    assert f"{wrong_object}: expected a JSON object" in errors


@pytest.mark.parametrize("has_results", [False, True])
def test_validator_cli_accepts_valid_results(
    tmp_path, capsys, has_results
) -> None:
    results_dir = tmp_path / "results"
    if has_results:
        write_result(_make_sample_result(), results_dir=results_dir)

    assert validate_results.main(["--results-dir", str(results_dir)]) == 0
    assert (
        f"Validated {int(has_results)} benchmark result"
        in capsys.readouterr().out
    )


def test_distribution_is_written_only_when_set() -> None:
    assert "distribution" not in _make_sample_result().to_dict()

    result = _make_sample_result(
        num_chips=4, topology="1x4", distribution="data_parallel"
    )
    payload = result.to_dict()
    assert payload["distribution"] == "data_parallel"
    assert payload["schema_version"] == 1
    keys = list(payload)
    assert keys[keys.index("topology") + 1] == "distribution"
    assert format_result_filename(result) == (
        "inference-jax-CPU-1x4-mlp-compiled-float32-abc12345.json"
    )
