from __future__ import annotations

import argparse
import math
import platform
import statistics
import time
import uuid
from datetime import datetime
from datetime import timezone
from pathlib import Path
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


def _derive_model_name(preset: str) -> str:
    cleaned = preset.strip().rstrip("/")
    if not cleaned:
        return "unknown"
    if "://" in cleaned:
        parts = [p for p in cleaned.split("://", 1)[1].split("/") if p]
        if len(parts) >= 2 and parts[-1].isdigit():
            return parts[-2]
        return parts[-1] if parts else cleaned
    if "/" in cleaned or "\\" in cleaned:
        return Path(cleaned).name or cleaned
    return cleaned


def _resolve_causal_lm_class(keras_hub: object, preset: str) -> type:
    base_cls = keras_hub.models.CausalLM
    is_assistant = preset.endswith("_assistant")
    seen: set[type] = set()
    matches: list[type] = []
    stack = list(base_cls.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        presets = getattr(cls, "presets", None) or {}
        if preset not in presets:
            continue
        if not is_assistant and cls.__name__.endswith("AssistantCausalLM"):
            continue
        if hasattr(cls, "call_with_cache"):
            matches.append(cls)
    if len(matches) == 1:
        return matches[0]
    return base_cls


def load_preset_model(preset: str, precision: str) -> object:
    try:
        import keras_hub
    except ImportError as exc:
        raise ImportError(
            "Benchmarking --preset requires keras-hub. "
            "Install it with `uv pip install keras-hub`."
        ) from exc

    task_cls = _resolve_causal_lm_class(keras_hub, preset)
    return task_cls.from_preset(
        preset,
        load_weights=False,
        preprocessor=None,
        dtype=precision,
    )


def _uses_tuple_kv_cache(model: object) -> bool:
    return any(cls.__name__ == "Gemma3CausalLM" for cls in type(model).__mro__)


def allocate_empty_cache(
    model: object,
    batch_size: int,
    max_length: int,
) -> object:
    import keras

    backbone = model.backbone
    num_layers = int(backbone.num_layers)
    num_query_heads = getattr(backbone, "num_query_heads", None) or getattr(
        backbone, "num_heads"
    )
    num_kv_heads = int(
        getattr(backbone, "num_key_value_heads", None) or num_query_heads
    )
    head_dim = getattr(backbone, "head_dim", None)
    if head_dim is None:
        head_dim = int(backbone.hidden_dim) // int(num_query_heads)
    else:
        head_dim = int(head_dim)
    global_head_dim = getattr(backbone, "global_head_dim", None)
    if global_head_dim:
        head_dim = max(head_dim, int(global_head_dim))

    compute_dtype = (
        getattr(model, "compute_dtype", None)
        or keras.config.dtype_policy().compute_dtype
    )
    if _uses_tuple_kv_cache(model):
        layer_shape = (batch_size, max_length, num_kv_heads, head_dim)
        return tuple(
            (
                keras.ops.zeros(layer_shape, dtype=compute_dtype),
                keras.ops.zeros(layer_shape, dtype=compute_dtype),
            )
            for _ in range(num_layers)
        )
    shape = (
        batch_size,
        num_layers,
        2,
        max_length,
        num_kv_heads,
        head_dim,
    )
    return keras.ops.zeros(shape, dtype=compute_dtype)


def build_prompt_ids(model: object, batch_size: int, prompt_len: int) -> object:
    import numpy as np

    import keras

    backbone = getattr(model, "backbone", None)
    vocab_size = (
        getattr(backbone, "vocabulary_size", None)
        or getattr(backbone, "vocab_size", None)
        or 32000
    )
    max_token = max(2, int(vocab_size))
    rng = np.random.default_rng(0)
    tokens = rng.integers(
        1, max_token, size=(batch_size, prompt_len), dtype=np.int32
    )
    return keras.ops.convert_to_tensor(tokens, dtype="int32")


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


def _run_preset_inference(
    preset: str,
    compile_mode: str | None,
    precision: str,
    batch_size: int,
    num_warmup_runs: int,
    num_repeats: int,
    prompt_len: int,
    decode_len: int,
    source: str,
) -> results.BenchmarkResult:
    if prompt_len < 1:
        raise ValueError("prompt_len must be >= 1.")
    if decode_len < 1:
        raise ValueError("decode_len must be >= 1.")

    import keras

    backend = keras.config.backend()
    if compile_mode is None:
        compile_mode = (
            "compiled" if backend_utils.supports_compile(backend) else "eager"
        )
    keras.config.set_dtype_policy(precision)

    model = load_preset_model(preset, precision)
    max_length = prompt_len + decode_len
    prompt_ids = build_prompt_ids(model, batch_size, prompt_len)
    backend_utils.sync_backend(backend, prompt_ids)

    prefill_fn, decode_fn = backend_utils.make_causal_lm_steps(
        model, backend, compile_mode
    )
    decode_steps = decode_len - 1
    decode_positions = [
        keras.ops.convert_to_tensor(prompt_len + i, dtype="int32")
        for i in range(decode_steps)
    ]
    if decode_positions:
        backend_utils.sync_backend(backend, decode_positions)

    compile_time_s: float | None = None
    if compile_mode == "compiled":
        empty_cache = allocate_empty_cache(model, batch_size, max_length)
        backend_utils.sync_backend(backend, empty_cache)
        compile_start = time.perf_counter()
        first_tok, cache = prefill_fn(prompt_ids, empty_cache)
        backend_utils.sync_backend(backend, (first_tok, cache))
        if decode_steps > 0:
            next_tok, cache = decode_fn(first_tok, cache, decode_positions[0])
            backend_utils.sync_backend(backend, (next_tok, cache))
            del next_tok
        compile_time_s = round(time.perf_counter() - compile_start, 6)
        del first_tok, cache, empty_cache

    warmup_decode_steps = min(decode_steps, 2)
    for _ in range(num_warmup_runs):
        empty_cache = allocate_empty_cache(model, batch_size, max_length)
        backend_utils.sync_backend(backend, empty_cache)
        tok, cache = prefill_fn(prompt_ids, empty_cache)
        backend_utils.sync_backend(backend, (tok, cache))
        for pos in decode_positions[:warmup_decode_steps]:
            tok, cache = decode_fn(tok, cache, pos)
            backend_utils.launch_backend(backend, (tok, cache))
        if warmup_decode_steps > 0:
            backend_utils.sync_backend(backend, (tok, cache))
        del tok, cache, empty_cache

    ttft_ms_runs: list[float] = []
    ms_per_step_runs: list[float] = []
    for _ in range(num_repeats):
        empty_cache = allocate_empty_cache(model, batch_size, max_length)
        backend_utils.sync_backend(backend, empty_cache)

        prefill_start = time.perf_counter()
        tok, cache = prefill_fn(prompt_ids, empty_cache)
        backend_utils.sync_backend(backend, (tok, cache))
        ttft_ms_run = (time.perf_counter() - prefill_start) * 1000.0
        ttft_ms_runs.append(ttft_ms_run)

        if decode_steps > 0:
            decode_start = time.perf_counter()
            for pos in decode_positions:
                tok, cache = decode_fn(tok, cache, pos)
                backend_utils.launch_backend(backend, (tok, cache))
            backend_utils.sync_backend(backend, (tok, cache))
            decode_elapsed_ms = (time.perf_counter() - decode_start) * 1000.0
            ms_per_step_runs.append(round(decode_elapsed_ms / decode_steps, 4))
        else:
            ms_per_step_runs.append(round(ttft_ms_run, 4))
        del tok, cache, empty_cache

    ttft_ms = round(statistics.median(ttft_ms_runs), 4)
    ms_per_step = round(statistics.median(ms_per_step_runs), 4)
    tokens_per_sec = (
        round((batch_size * 1000.0) / ms_per_step, 4)
        if ms_per_step > 0
        else None
    )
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
        model=_derive_model_name(preset),
        preset=preset,
        task="text_generation",
        precision=precision,
        batch_size=batch_size,
        prompt_len=prompt_len,
        decode_len=decode_len,
        num_warmup_runs=num_warmup_runs,
        num_repeats=num_repeats,
        steps_per_repeat=max(decode_steps, 1),
        ms_per_step=ms_per_step,
        ms_per_step_runs=ms_per_step_runs,
        ttft_ms=ttft_ms,
        tokens_per_sec=tokens_per_sec,
        compile_time_s=compile_time_s,
        device_peak_memory_gb=backend_utils.get_device_peak_memory_gb(backend),
        host_peak_memory_gb=backend_utils.get_host_peak_memory_gb(),
        source=source,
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
    preset: str | None = None,
    prompt_len: int = 128,
    decode_len: int = 128,
) -> results.BenchmarkResult:
    if preset is not None and model_name is not None:
        raise ValueError("Cannot specify both model_name and preset.")
    if batch_size is None:
        batch_size = 1 if preset is not None else 32
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if num_warmup_runs < 1:
        raise ValueError("num_warmup_runs must be >= 1.")
    if num_repeats < 1:
        raise ValueError("num_repeats must be >= 1.")
    if preset is not None:
        if steps_per_repeat is not None:
            raise ValueError(
                "steps_per_repeat cannot be used with preset; "
                "use decode_len instead."
            )
        return _run_preset_inference(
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
            "KerasHub CausalLM preset name, URI, or local path to benchmark "
            "with load_weights=False."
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
        default=None,
        help="Batch size (default: 32 for --model, 1 for --preset).",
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
        preset=args.preset,
        prompt_len=args.prompt_len,
        decode_len=args.decode_len,
    )
    output_path = results.write_result(result, results_dir=args.results_dir)
    print(f"Wrote benchmark result to {output_path}")
    print(result.to_json(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
