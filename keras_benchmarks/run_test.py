import argparse
import json
import platform
import subprocess

import pytest

from keras_benchmarks import run
from keras_benchmarks.workloads import inference


def _shared_parser_options(
    parser: argparse.ArgumentParser,
) -> dict[tuple[str, ...], tuple[object, ...]]:
    excluded = {("-h", "--help"), ("--workload",), ("--backend",)}
    options: dict[tuple[str, ...], tuple[object, ...]] = {}
    for action in parser._actions:
        flags = tuple(action.option_strings)
        if flags in excluded:
            continue
        choices = tuple(action.choices) if action.choices is not None else None
        options[flags] = (
            action.dest,
            action.default,
            action.type,
            choices,
            action.help,
        )
    return options


def test_run_end_to_end_jax_and_numpy(tmp_path) -> None:
    exit_code = run.main(
        [
            "--workload",
            "inference",
            "--backend",
            "jax,numpy",
            "--model",
            "mlp",
            "--batch-size",
            "4",
            "--num-warmup-runs",
            "1",
            "--num-repeats",
            "2",
            "--steps-per-repeat",
            "2",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0

    result_files = sorted(tmp_path.rglob("*.json"))
    assert len(result_files) == 2

    records = [json.loads(p.read_text(encoding="utf-8")) for p in result_files]
    by_backend = {r["backend"]: r for r in records}
    assert set(by_backend) == {"jax", "numpy"}
    assert by_backend["jax"]["compile_mode"] == "compiled"
    assert by_backend["jax"]["compile_time_s"] >= 0.0
    assert by_backend["numpy"]["compile_mode"] == "eager"
    assert "compile_time_s" not in by_backend["numpy"]
    for record in records:
        assert record["schema_version"] == 1
        assert record["python_version"] == platform.python_version()
        assert record["workload"] == "inference"
        assert record["model"] == "mlp"
        assert record["batch_size"] == 4
        assert record["num_warmup_runs"] == 1
        assert record["num_repeats"] == 2
        assert len(record["ms_per_step_runs"]) == 2
        assert record["ms_per_step"] > 0.0
        assert record["host_peak_memory_gb"] > 0.0


def test_run_parser_validates_model_and_matches_inference() -> None:
    with pytest.raises(SystemExit):
        run.build_arg_parser().parse_args(["--model", "nonexistent"])

    run_options = _shared_parser_options(run.build_arg_parser())
    inference_options = _shared_parser_options(inference.build_arg_parser())
    assert run_options == inference_options


def test_run_default_compile_mode_picks_per_backend(
    monkeypatch,
) -> None:
    calls: list[tuple[str, str, str, int]] = []

    def fake_run_subprocess(
        *,
        workload: str,
        backend: str,
        compile_mode: str,
        steps_per_repeat: int,
        **_kwargs: object,
    ) -> None:
        calls.append((workload, backend, compile_mode, steps_per_repeat))

    monkeypatch.setattr(run, "run_benchmark_subprocess", fake_run_subprocess)
    exit_code = run.main(["--backend", "jax,numpy,openvino,paddle"])
    assert exit_code == 0
    assert calls == [
        ("inference", "jax", "compiled", 10),
        ("inference", "numpy", "eager", 10),
        ("inference", "openvino", "eager", 10),
        ("inference", "paddle", "eager", 10),
    ]


def test_run_rejects_explicit_compiled_for_non_compilable_backends(
    monkeypatch,
    capsys,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_run_subprocess(
        *,
        backend: str,
        compile_mode: str,
        **_kwargs: object,
    ) -> None:
        calls.append((backend, compile_mode))

    monkeypatch.setattr(run, "run_benchmark_subprocess", fake_run_subprocess)
    exit_code = run.main(
        [
            "--backend",
            "jax,numpy,openvino,paddle",
            "--compile-mode",
            "compiled",
        ]
    )
    assert exit_code == 1
    assert calls == [("jax", "compiled")]
    stderr = capsys.readouterr().err
    for backend in ("numpy", "openvino", "paddle"):
        assert f"'{backend}'" in stderr


def test_run_continues_after_backend_failure(monkeypatch) -> None:
    attempted: list[str] = []

    def fake_run_subprocess(
        *,
        backend: str,
        **_kwargs: object,
    ) -> None:
        attempted.append(backend)
        if backend == "jax":
            raise subprocess.CalledProcessError(1, ["cmd"])

    monkeypatch.setattr(run, "run_benchmark_subprocess", fake_run_subprocess)
    exit_code = run.main(["--backend", "jax,numpy"])
    assert attempted == ["jax", "numpy"]
    assert exit_code == 1
