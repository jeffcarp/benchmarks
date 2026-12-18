import argparse
import importlib.util
import json
import os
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
        assert record["source"] == "community"


def test_run_parser_validates_model_and_matches_inference() -> None:
    with pytest.raises(SystemExit):
        run.build_arg_parser().parse_args(["--model", "nonexistent"])

    parsed = run.build_arg_parser().parse_args([])
    assert parsed.source == "community"

    run_options = _shared_parser_options(run.build_arg_parser())
    inference_options = _shared_parser_options(inference.build_arg_parser())
    assert run_options == inference_options


def test_run_default_compile_mode_picks_per_backend(
    monkeypatch,
) -> None:
    calls: list[tuple[str, str, str, int | None]] = []

    def fake_run_subprocess(
        *,
        workload: str,
        backend: str,
        compile_mode: str,
        steps_per_repeat: int | None,
        **_kwargs: object,
    ) -> None:
        calls.append((workload, backend, compile_mode, steps_per_repeat))

    monkeypatch.setattr(run, "run_benchmark_subprocess", fake_run_subprocess)
    exit_code = run.main(["--backend", "jax,numpy,openvino,paddle"])
    assert exit_code == 0
    assert calls == [
        ("inference", "jax", "compiled", None),
        ("inference", "numpy", "eager", None),
        ("inference", "openvino", "compiled", None),
        ("inference", "paddle", "eager", None),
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
    assert calls == [("jax", "compiled"), ("openvino", "compiled")]
    stderr = capsys.readouterr().err
    for backend in ("numpy", "paddle"):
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


def test_run_rejects_unknown_backend_before_running_any(
    monkeypatch, capsys
) -> None:
    attempted: list[str] = []
    monkeypatch.setattr(
        run,
        "run_benchmark_subprocess",
        lambda *, backend, **_kwargs: attempted.append(backend),
    )
    with pytest.raises(SystemExit) as exc_info:
        run.main(["--backend", "jax,jxa,numpy"])
    assert exc_info.value.code == 2
    assert attempted == []
    stderr = capsys.readouterr().err
    assert "'jxa'" in stderr
    assert ", ".join(run.SUPPORTED_BACKENDS) in stderr


@pytest.mark.parametrize(
    ("steps_per_repeat", "expected"),
    [(None, None), (7, ["--steps-per-repeat", "7"])],
)
def test_run_passes_steps_per_repeat_only_when_set(
    monkeypatch, steps_per_repeat, expected
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: commands.append(cmd)
    )
    run.run_benchmark_subprocess(
        workload="inference",
        backend="numpy",
        model="mlp",
        compile_mode="eager",
        precision="float32",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=1,
        source="internal",
        results_dir="results",
        steps_per_repeat=steps_per_repeat,
        min_repeat_ms=50.0,
    )
    (cmd,) = commands
    assert cmd[cmd.index("--min-repeat-ms") + 1] == "50.0"
    if expected is None:
        assert "--steps-per-repeat" not in cmd
    else:
        index = cmd.index("--steps-per-repeat")
        assert cmd[index : index + 2] == expected


@pytest.mark.parametrize(
    ("distribution", "num_devices", "expected"),
    [
        (None, None, []),
        ("data_parallel", None, ["--distribution", "data_parallel"]),
        (
            "data_parallel",
            2,
            ["--distribution", "data_parallel", "--num-devices", "2"],
        ),
    ],
)
def test_run_passes_distribution_args_only_when_set(
    monkeypatch, distribution, num_devices, expected
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: commands.append(cmd)
    )
    run.run_benchmark_subprocess(
        workload="inference",
        backend="jax",
        model="mlp",
        compile_mode="compiled",
        precision="float32",
        batch_size=4,
        num_warmup_runs=1,
        num_repeats=1,
        source="internal",
        results_dir="results",
        distribution=distribution,
        num_devices=num_devices,
    )
    (cmd,) = commands
    assert cmd[cmd.index("--results-dir") + 2 :] == expected


def test_run_forwards_distribution_and_skips_unsupported_backends(
    monkeypatch, capsys
) -> None:
    calls: list[tuple[str, str | None, int | None]] = []

    def fake_run_subprocess(
        *,
        backend: str,
        distribution: str | None,
        num_devices: int | None,
        **_kwargs: object,
    ) -> None:
        calls.append((backend, distribution, num_devices))

    monkeypatch.setattr(run, "run_benchmark_subprocess", fake_run_subprocess)
    exit_code = run.main(
        [
            "--backend",
            "jax,numpy,torch",
            "--distribution",
            "data_parallel",
            "--num-devices",
            "2",
        ]
    )
    assert exit_code == 1
    assert calls == [("jax", "data_parallel", 2)]
    stderr = capsys.readouterr().err
    for backend in ("numpy", "torch"):
        assert f"not supported yet for backend '{backend}'" in stderr
    assert "Traceback" not in stderr


def test_run_rejects_num_devices_without_distribution(
    monkeypatch, capsys
) -> None:
    attempted: list[str] = []
    monkeypatch.setattr(
        run,
        "run_benchmark_subprocess",
        lambda *, backend, **_kwargs: attempted.append(backend),
    )
    with pytest.raises(SystemExit) as exc_info:
        run.main(["--backend", "jax", "--num-devices", "2"])
    assert exc_info.value.code == 2
    assert attempted == []
    assert "--num-devices needs --distribution" in capsys.readouterr().err


def _use_four_virtual_cpus(monkeypatch) -> None:
    """Give the JAX subprocesses four CPU devices, whatever the host has."""
    xla_flags = os.environ.get("XLA_FLAGS", "")
    monkeypatch.setenv(
        "XLA_FLAGS",
        f"{xla_flags} --xla_force_host_platform_device_count=4".strip(),
    )
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_NUM_CPU_DEVICES", "4")


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_run_data_parallel_on_virtual_jax_devices(
    monkeypatch, tmp_path, capfd
) -> None:
    # Four virtual CPU devices, of which the run uses two.
    _use_four_virtual_cpus(monkeypatch)
    common_args = [
        "--backend",
        "jax",
        "--model",
        "mlp",
        "--batch-size",
        "4",
        "--num-repeats",
        "1",
        "--steps-per-repeat",
        "1",
    ]
    exit_code = run.main(
        [
            *common_args,
            "--distribution",
            "data_parallel",
            "--num-devices",
            "2",
            "--results-dir",
            str(tmp_path / "distributed"),
        ]
    )
    assert exit_code == 0
    assert "Do not submit this result" in capfd.readouterr().err
    exit_code = run.main(
        [*common_args, "--results-dir", str(tmp_path / "single")]
    )
    assert exit_code == 0
    assert "warning" not in capfd.readouterr().err

    (distributed_file,) = (tmp_path / "distributed").rglob("*.json")
    (single_file,) = (tmp_path / "single").rglob("*.json")
    assert "-CPU-1x2-mlp-" in distributed_file.name
    assert "-CPU-1x1-mlp-" in single_file.name
    distributed = json.loads(distributed_file.read_text(encoding="utf-8"))
    single = json.loads(single_file.read_text(encoding="utf-8"))
    assert distributed["distribution"] == "data_parallel"
    assert (distributed["num_chips"], distributed["topology"]) == (2, "1x2")
    assert distributed["batch_size"] == 4
    # Visible devices do not count without a distribution.
    assert "distribution" not in single
    assert (single["num_chips"], single["topology"]) == (1, "1x1")
    assert distributed["device_name"] == single["device_name"]


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--num-devices", "5"], "lists 4 devices"),
        (["--num-devices", "3", "--batch-size", "4"], "batch_size"),
    ],
)
def test_run_reports_device_errors_without_a_traceback(
    monkeypatch, tmp_path, capfd, args, message
) -> None:
    _use_four_virtual_cpus(monkeypatch)
    exit_code = run.main(
        [
            "--backend",
            "jax",
            "--distribution",
            "data_parallel",
            *args,
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 1
    err = capfd.readouterr().err
    assert "Traceback" not in err
    assert "error: " in err and message in err
    assert "Benchmark failed for backend 'jax' (exit code 2)." in err
    assert list(tmp_path.iterdir()) == []


def test_run_passes_preset_args_to_subprocess(monkeypatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: commands.append(cmd)
    )
    exit_code = run.main(
        [
            "--backend",
            "numpy",
            "--preset",
            "gemma4_2b",
            "--compile-mode",
            "eager",
            "--prompt-len",
            "64",
            "--decode-len",
            "32",
            "--batch-size",
            "2",
        ]
    )
    assert exit_code == 0
    (cmd,) = commands
    assert "--model" not in cmd
    assert cmd[cmd.index("--preset") + 1] == "gemma4_2b"
    assert cmd[cmd.index("--compile-mode") + 1] == "eager"
    assert cmd[cmd.index("--prompt-len") + 1] == "64"
    assert cmd[cmd.index("--decode-len") + 1] == "32"
    assert cmd[cmd.index("--batch-size") + 1] == "2"


def test_run_rejects_model_and_preset_together(monkeypatch) -> None:
    attempted: list[str] = []
    monkeypatch.setattr(
        run,
        "run_benchmark_subprocess",
        lambda *, backend, **_kwargs: attempted.append(backend),
    )
    with pytest.raises(SystemExit) as exc_info:
        run.main(["--backend", "numpy", "--model", "mlp", "--preset", "gemma"])
    assert exc_info.value.code == 2
    assert attempted == []


def test_run_rejects_distribution_and_preset_together(monkeypatch) -> None:
    attempted: list[str] = []
    monkeypatch.setattr(
        run,
        "run_benchmark_subprocess",
        lambda *, backend, **_kwargs: attempted.append(backend),
    )
    with pytest.raises(SystemExit) as exc_info:
        run.main(
            [
                "--backend",
                "jax",
                "--preset",
                "gemma4_2b",
                "--distribution",
                "data_parallel",
            ]
        )
    assert exc_info.value.code == 2
    assert attempted == []


def test_run_preset_requires_explicit_compile_mode_and_checks_support(
    monkeypatch, capsys
) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        run,
        "run_benchmark_subprocess",
        lambda *, backend, compile_mode, **_kwargs: calls.append(
            (backend, compile_mode)
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        run.main(["--backend", "jax", "--preset", "gemma3_1b"])
    assert exc_info.value.code == 2
    assert "--compile-mode is required" in capsys.readouterr().err
    assert calls == []

    exit_code = run.main(
        [
            "--backend",
            "jax,openvino,numpy",
            "--preset",
            "gemma3_1b",
            "--compile-mode",
            "eager",
        ]
    )
    assert exit_code == 0
    assert calls == [
        ("jax", "eager"),
        ("openvino", "eager"),
        ("numpy", "eager"),
    ]

    calls.clear()
    exit_code = run.main(
        [
            "--backend",
            "jax,openvino",
            "--preset",
            "gemma3_1b",
            "--compile-mode",
            "compiled",
        ]
    )
    assert exit_code == 1
    assert calls == [("jax", "compiled")]
    assert "'openvino'" in capsys.readouterr().err
