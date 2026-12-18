"""KerasHub CausalLM preset loading, KV-cache helpers, and inference runner."""

import platform
import statistics
import time
import uuid
from datetime import datetime
from datetime import timezone
from pathlib import Path

from keras_benchmarks import backend_utils
from keras_benchmarks import results


def derive_model_name(preset: str) -> str:
    """Derive a compact model identifier from a KerasHub preset string."""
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


def resolve_causal_lm_class(keras_hub: object, preset: str) -> type:
    """Resolve the concrete CausalLM class for `preset`, avoiding assistants."""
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
    """Instantiate a KerasHub CausalLM architecture without loading weights."""
    try:
        import keras_hub
    except ImportError as exc:
        raise ImportError(
            "Benchmarking --preset requires keras-hub. "
            "Install it with `uv pip install keras-hub`."
        ) from exc

    task_cls = resolve_causal_lm_class(keras_hub, preset)
    return task_cls.from_preset(
        preset,
        load_weights=False,
        preprocessor=None,
        dtype=precision,
    )


def uses_tuple_kv_cache(model: object) -> bool:
    """Return True if `model.call_with_cache` expects per-layer (k, v) pairs."""
    return any(cls.__name__ == "Gemma3CausalLM" for cls in type(model).__mro__)


def allocate_empty_cache(
    model: object,
    batch_size: int,
    max_length: int,
) -> object:
    """Allocate a zero-initialized KV cache matching `model.call_with_cache`."""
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
    if uses_tuple_kv_cache(model):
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
    """Build deterministic synthetic prompt token IDs within model vocab."""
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


def run_preset_inference(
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
    """Benchmark KV-cached prefill and decode for a KerasHub CausalLM preset."""
    if prompt_len < 1:
        raise backend_utils.RunConfigError(
            f"prompt_len must be >= 1. Received: prompt_len={prompt_len}"
        )
    if decode_len < 1:
        raise backend_utils.RunConfigError(
            f"decode_len must be >= 1. Received: decode_len={decode_len}"
        )

    import keras

    backend = keras.config.backend()
    if compile_mode is None:
        compile_mode = (
            "compiled" if backend_utils.supports_compile(backend) else "eager"
        )
    try:
        keras.config.set_dtype_policy(precision)
    except ValueError as exc:
        raise backend_utils.RunConfigError(str(exc)) from exc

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
        model=derive_model_name(preset),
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
