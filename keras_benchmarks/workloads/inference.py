from __future__ import annotations

import argparse
import platform
import statistics
import time
import uuid
from datetime import datetime
from datetime import timezone
from typing import TYPE_CHECKING

from keras_benchmarks import backend_utils
from keras_benchmarks import results

if TYPE_CHECKING:
    import keras

SUPPORTED_MODELS = ("mlp", "resnet50")


def build_model(model_name: str) -> tuple[keras.Model, tuple[int, ...], str]:
    import keras

    if model_name == "mlp":
        model = keras.Sequential(
            [
                keras.layers.Input(shape=(1024,)),
                keras.layers.Dense(1024, activation="relu"),
                keras.layers.Dense(1024, activation="relu"),
                keras.layers.Dense(1000),
            ],
            name="mlp",
        )
        return model, (1024,), "forward_pass"

    if model_name == "resnet50":
        model = keras.applications.ResNet50(
            weights=None,
            input_shape=(224, 224, 3),
            classes=1000,
        )
        return model, (224, 224, 3), "image_classification"

    raise ValueError(
        f"Unsupported model '{model_name}'. "
        f"Choose from: {', '.join(SUPPORTED_MODELS)}."
    )


def run_inference(
    model_name: str = "mlp",
    compile_mode: str | None = None,
    precision: str = "float32",
    batch_size: int = 32,
    num_warmup_runs: int = 1,
    num_repeats: int = 5,
    steps_per_repeat: int = 10,
    source: str = "internal",
) -> results.BenchmarkResult:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if num_warmup_runs < 1:
        raise ValueError("num_warmup_runs must be >= 1.")
    if num_repeats < 1:
        raise ValueError("num_repeats must be >= 1.")
    if steps_per_repeat < 1:
        raise ValueError("steps_per_repeat must be >= 1.")

    import keras

    backend = keras.config.backend()
    if compile_mode is None:
        compile_mode = (
            "compiled" if backend_utils.supports_compile(backend) else "eager"
        )
    keras.config.set_dtype_policy(precision)
    input_dtype = keras.config.dtype_policy().compute_dtype

    model, input_shape, task = build_model(model_name)
    x = keras.random.normal((batch_size, *input_shape), dtype=input_dtype)
    backend_utils.sync_backend(backend, x)

    step_fn = backend_utils.make_inference_step(model, backend, compile_mode)

    compile_time_s: float | None = None
    if compile_mode == "compiled":
        compile_start = time.perf_counter()
        first_out = step_fn(x)
        backend_utils.sync_backend(backend, first_out)
        compile_time_s = round(time.perf_counter() - compile_start, 6)

    for _ in range(num_warmup_runs):
        out = step_fn(x)
        backend_utils.sync_backend(backend, out)

    ms_per_step_runs: list[float] = []
    for _ in range(num_repeats):
        backend_utils.sync_backend(backend)
        step_start = time.perf_counter()
        out = None
        for _ in range(steps_per_repeat):
            out = step_fn(x)
        backend_utils.sync_backend(backend, out)
        elapsed_ms = (time.perf_counter() - step_start) * 1000.0
        ms_per_step_runs.append(round(elapsed_ms / steps_per_repeat, 4))

    ms_per_step = round(statistics.median(ms_per_step_runs), 4)
    hw = backend_utils.get_hardware_metadata(backend)

    return results.BenchmarkResult(
        run_id=uuid.uuid4().hex[:8],
        date=datetime.now(timezone.utc).isoformat(),
        workload="inference",
        keras_version=keras.__version__,
        keras_hub_version=backend_utils.get_package_version("keras-hub"),
        benchmarks_version=backend_utils.get_benchmarks_version(),
        python_version=platform.python_version(),
        backend=backend,
        backend_plugin_version=backend_utils.get_backend_plugin_version(
            backend
        ),
        backend_version=backend_utils.get_backend_version(backend),
        compile_mode=compile_mode,
        accelerator=str(hw["accelerator"]),
        device_name=str(hw["device_name"]),
        num_chips=int(hw["num_chips"]),
        topology=str(hw["topology"]),
        host_ram_gb=backend_utils.get_host_ram_gb(),
        host_os=backend_utils.get_host_os(),
        model=model_name,
        task=task,
        precision=precision,
        batch_size=batch_size,
        num_warmup_runs=num_warmup_runs,
        num_repeats=num_repeats,
        ms_per_step=ms_per_step,
        ms_per_step_runs=ms_per_step_runs,
        compile_time_s=compile_time_s,
        device_peak_memory_gb=backend_utils.get_device_peak_memory_gb(backend),
        host_peak_memory_gb=backend_utils.get_host_peak_memory_gb(),
        source=source,
    )


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="mlp",
        choices=SUPPORTED_MODELS,
        help="Model architecture to benchmark (default: mlp).",
    )
    parser.add_argument(
        "--compile-mode",
        default=None,
        choices=("eager", "compiled"),
        help=(
            "Execution mode (default: compiled if supported by the backend, "
            "else eager)."
        ),
    )
    parser.add_argument(
        "--precision",
        default="float32",
        help="Keras dtype policy name (default: float32).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32).",
    )
    parser.add_argument(
        "--num-warmup-runs",
        type=int,
        default=1,
        help="Number of untimed warmup passes (default: 1).",
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=5,
        help="Number of timed repeats (default: 5).",
    )
    parser.add_argument(
        "--steps-per-repeat",
        type=int,
        default=10,
        help="Number of timed steps per repeat (default: 10).",
    )
    parser.add_argument(
        "--source",
        default="internal",
        choices=("internal", "partner", "community"),
        help="Submission source label (default: internal).",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to write per-run JSON files (default: results).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Keras inference benchmark workload."
    )
    add_inference_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_inference(
        model_name=args.model,
        compile_mode=args.compile_mode,
        precision=args.precision,
        batch_size=args.batch_size,
        num_warmup_runs=args.num_warmup_runs,
        num_repeats=args.num_repeats,
        steps_per_repeat=args.steps_per_repeat,
        source=args.source,
    )
    output_path = results.write_result(result, results_dir=args.results_dir)
    print(f"Wrote benchmark result to {output_path}")
    print(result.to_json(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
