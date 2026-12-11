from __future__ import annotations

import argparse
import math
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


def _time_repeat(step_fn, x, backend: str, steps: int) -> float:
    """Return the milliseconds `steps` back-to-back steps take."""
    backend_utils.sync_backend(backend)
    start = time.perf_counter()
    out = None
    for _ in range(steps):
        out = step_fn(x)
        backend_utils.launch_backend(backend, out)
    backend_utils.sync_backend(backend, out)
    return (time.perf_counter() - start) * 1000.0


def _calibrate_steps_per_repeat(
    step_fn, x, backend: str, min_repeat_ms: float
) -> int:
    """Double the step count until one repeat takes `min_repeat_ms`."""
    steps = 1
    while _time_repeat(step_fn, x, backend, steps) < min_repeat_ms:
        steps *= 2
    return steps


def run_inference(
    model_name: str = "mlp",
    compile_mode: str | None = None,
    precision: str = "float32",
    batch_size: int = 32,
    num_warmup_runs: int = 1,
    num_repeats: int = 5,
    steps_per_repeat: int | None = None,
    source: str = "community",
    min_repeat_ms: float = 200.0,
) -> results.BenchmarkResult:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if num_warmup_runs < 1:
        raise ValueError("num_warmup_runs must be >= 1.")
    if num_repeats < 1:
        raise ValueError("num_repeats must be >= 1.")
    if steps_per_repeat is not None and steps_per_repeat < 1:
        raise ValueError("steps_per_repeat must be >= 1.")
    if not 0 < min_repeat_ms < math.inf:
        raise ValueError("min_repeat_ms must be finite and > 0.")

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
        del first_out

    for _ in range(num_warmup_runs):
        out = step_fn(x)
        backend_utils.sync_backend(backend, out)
    # Held outputs would count in the peak memory of the timed steps.
    del out

    if steps_per_repeat is None:
        steps_per_repeat = _calibrate_steps_per_repeat(
            step_fn, x, backend, min_repeat_ms
        )

    ms_per_step_runs: list[float] = []
    for _ in range(num_repeats):
        elapsed_ms = _time_repeat(step_fn, x, backend, steps_per_repeat)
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
        steps_per_repeat=steps_per_repeat,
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
        default=None,
        help=(
            "Number of timed steps per repeat (default: the smallest power "
            "of 2 that takes --min-repeat-ms)."
        ),
    )
    parser.add_argument(
        "--min-repeat-ms",
        type=float,
        default=200.0,
        help=(
            "Shortest repeat, in milliseconds, when --steps-per-repeat is "
            "not set (default: 200)."
        ),
    )
    parser.add_argument(
        "--source",
        default="community",
        choices=("community", "partner", "internal"),
        help="Submission source label (default: community).",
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
        min_repeat_ms=args.min_repeat_ms,
        source=args.source,
    )
    output_path = results.write_result(result, results_dir=args.results_dir)
    print(f"Wrote benchmark result to {output_path}")
    print(result.to_json(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
