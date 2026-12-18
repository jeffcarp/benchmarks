from __future__ import annotations

import argparse
import contextlib
import math
import platform
import statistics
import sys
import time
import uuid
from datetime import datetime
from datetime import timezone
from typing import TYPE_CHECKING

import numpy as np

from keras_benchmarks import backend_utils
from keras_benchmarks import results
from keras_benchmarks.workloads import causal_lm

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


def _check_batch_splits(batch_size: int, distribution: object) -> None:
    """Raise if the global batch does not split evenly over the batch axis."""
    mesh = distribution.device_mesh
    num_shards = mesh.shape[mesh.axis_names.index(distribution.batch_dim_name)]
    if batch_size % num_shards:
        raise backend_utils.RunConfigError(
            f"batch_size is the global batch and must divide evenly by the "
            f"{num_shards} devices on the batch axis. "
            f"Received: batch_size={batch_size}"
        )


def run_inference(
    model_name: str | None = None,
    compile_mode: str | None = None,
    precision: str = "float32",
    batch_size: int | None = None,
    num_warmup_runs: int = 1,
    num_repeats: int = 5,
    steps_per_repeat: int | None = None,
    source: str = "community",
    min_repeat_ms: float = 200.0,
    distribution: str | None = None,
    num_devices: int | None = None,
    preset: str | None = None,
    prompt_len: int = 128,
    decode_len: int = 128,
) -> results.BenchmarkResult:
    if preset is not None and model_name is not None:
        raise backend_utils.RunConfigError(
            "Cannot specify both model_name and preset."
        )
    if num_devices is not None and distribution is None:
        raise backend_utils.RunConfigError(
            "num_devices needs a distribution. "
            f"Received: num_devices={num_devices}"
        )
    if preset is not None and distribution is not None:
        raise backend_utils.RunConfigError(
            "distribution is not supported yet with preset."
        )
    if batch_size is None:
        batch_size = 1 if preset is not None else 32
    if batch_size < 1:
        raise backend_utils.RunConfigError(
            f"batch_size must be >= 1. Received: batch_size={batch_size}"
        )
    if num_warmup_runs < 1:
        raise backend_utils.RunConfigError(
            "num_warmup_runs must be >= 1. "
            f"Received: num_warmup_runs={num_warmup_runs}"
        )
    if num_repeats < 1:
        raise backend_utils.RunConfigError(
            f"num_repeats must be >= 1. Received: num_repeats={num_repeats}"
        )
    if preset is not None:
        if compile_mode is None:
            raise backend_utils.RunConfigError(
                "compile_mode must be explicitly set to 'compiled' or 'eager' "
                "when preset is specified."
            )
        if steps_per_repeat is not None:
            raise backend_utils.RunConfigError(
                "steps_per_repeat cannot be used with preset; "
                "use decode_len instead."
            )
        return causal_lm.run_preset_inference(
            preset=preset,
            compile_mode=compile_mode,
            precision=precision,
            batch_size=batch_size,
            num_warmup_runs=num_warmup_runs,
            num_repeats=num_repeats,
            prompt_len=prompt_len,
            decode_len=decode_len,
            source=source,
        )

    if model_name is None:
        model_name = "mlp"
    if steps_per_repeat is not None and steps_per_repeat < 1:
        raise backend_utils.RunConfigError(
            "steps_per_repeat must be >= 1. "
            f"Received: steps_per_repeat={steps_per_repeat}"
        )
    if not 0 < min_repeat_ms < math.inf:
        raise backend_utils.RunConfigError(
            "min_repeat_ms must be finite and > 0. "
            f"Received: min_repeat_ms={min_repeat_ms}"
        )

    import keras

    backend = keras.config.backend()
    if compile_mode is None:
        compile_mode = (
            "compiled" if backend_utils.supports_compile(backend) else "eager"
        )
    dist = None
    scope = contextlib.nullcontext()
    if distribution is not None:
        dist = backend_utils.make_distribution(
            backend, distribution, num_devices
        )
        _check_batch_splits(batch_size, dist)
        hw = backend_utils.get_distribution_metadata(backend, dist)
        if hw["accelerator"] == "CPU" and int(hw["num_chips"]) > 1:
            print(
                "warning: distributed runs on CPU devices are for testing the "
                "harness. Do not submit this result.",
                file=sys.stderr,
            )
        elif num_devices is None and int(hw["num_chips"]) == 1:
            print(
                "warning: only one device is visible, so the batch is not "
                "split. See the README to expose more devices.",
                file=sys.stderr,
            )
        # Variables built in the scope follow the distribution, which is
        # unset again on exit.
        scope = dist.scope()

    # Old Keras 3 releases have no `config.dtype_policy`, so a distributed run
    # must hit the version error first.
    with backend_utils.dtype_policy_scope(precision), scope:
        input_dtype = keras.config.dtype_policy().compute_dtype
        model, input_shape, task = build_model(model_name)
        if dist is None:
            # An int seed keeps Keras from creating its global seed generator
            # here, whose state would stay on this run's devices.
            x = keras.random.normal(
                (batch_size, *input_shape), dtype=input_dtype, seed=0
            )
        else:
            # Built on the host, so no device ever holds the global batch.
            x = np.random.default_rng(0).standard_normal(
                (batch_size, *input_shape), dtype="float32"
            )
            x = backend_utils.distribute_input(backend, dist, x)
            x = keras.ops.cast(x, input_dtype)
        backend_utils.sync_backend(backend, x)

        step_fn = backend_utils.make_inference_step(
            model, backend, compile_mode
        )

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
    if dist is None:
        hw = backend_utils.get_hardware_metadata(backend)
        device_peak_memory_gb = backend_utils.get_device_peak_memory_gb(backend)
    else:
        device_peak_memory_gb = backend_utils.get_distribution_peak_memory_gb(
            backend, dist
        )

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
        distribution=distribution,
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
        device_peak_memory_gb=device_peak_memory_gb,
        host_peak_memory_gb=backend_utils.get_host_peak_memory_gb(),
        source=source,
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1. Received: {value}")
    return number


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        choices=SUPPORTED_MODELS,
        help=(
            "Model architecture to benchmark "
            "(default: mlp, unless --preset is set)."
        ),
    )
    parser.add_argument(
        "--preset",
        default=None,
        help=(
            "Built-in KerasHub CausalLM preset name (e.g., gemma3_1b, "
            "qwen3_0.6b_en) to benchmark with load_weights=False."
        ),
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=128,
        help="Prompt length in tokens for --preset benchmarks (default: 128).",
    )
    parser.add_argument(
        "--decode-len",
        type=int,
        default=128,
        help="Tokens to decode for --preset benchmarks (default: 128).",
    )
    parser.add_argument(
        "--compile-mode",
        default=None,
        choices=("eager", "compiled"),
        help=(
            "Execution mode (required with --preset; for --model defaults to "
            "compiled if supported by the backend, else eager)."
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
        default=None,
        help=(
            "Global batch size, split across devices with --distribution "
            "(default: 32 for --model, 1 for --preset)."
        ),
    )
    parser.add_argument(
        "--distribution",
        default=None,
        choices=backend_utils.SUPPORTED_DISTRIBUTIONS,
        help=(
            "keras.distribution strategy to run across devices (default: "
            "none, a single device)."
        ),
    )
    parser.add_argument(
        "--num-devices",
        type=_positive_int,
        default=None,
        help=(
            "Number of devices for --distribution (default: every device "
            "the backend lists)."
        ),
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
    if args.preset is not None and args.model is not None:
        parser.error("Cannot specify both --model and --preset.")
    if args.preset is not None and args.distribution is not None:
        parser.error("--distribution is not supported yet with --preset.")
    if args.preset is not None and args.compile_mode is None:
        parser.error("--compile-mode is required with --preset.")
    try:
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
            distribution=args.distribution,
            num_devices=args.num_devices,
            preset=args.preset,
            prompt_len=args.prompt_len,
            decode_len=args.decode_len,
        )
    except backend_utils.RunConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    output_path = results.write_result(result, results_dir=args.results_dir)
    print(f"Wrote benchmark result to {output_path}")
    print(result.to_json(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
