"""KerasHub CausalLM preset loading, KV-cache helpers, and inference runner."""

import datetime
import inspect
import platform
import statistics
import time
import unittest.mock
import uuid
from collections.abc import Callable

import numpy as np

from keras_benchmarks import backend_utils
from keras_benchmarks import results

# Vision/audio-only CausalLM classes whose KV caches either include visual
# tokens or bypass call_with_cache() inside _build_cache().
_UNSUPPORTED_MULTIMODAL_CLASSES = frozenset(
    {
        "BLIP2CausalLM",
        "PARSeqCausalLM",
        "PaliGemmaCausalLM",
        "Qwen2VLCausalLM",
        "Qwen2_5VLCausalLM",
        "Qwen3ASRCausalLM",
        "Qwen3VLCausalLM",
        "SmolVLM2CausalLM",
    }
)


class _CacheCaptured(Exception):
    def __init__(self, cache: object) -> None:
        self.cache = cache


def _check_supported_causal_lm_class(cls: type) -> None:
    for base in cls.__mro__:
        if base.__name__ in _UNSUPPORTED_MULTIMODAL_CLASSES:
            raise ValueError(
                f"{cls.__name__} is a multimodal/vision model and is not "
                "supported yet for text-only CausalLM benchmarking."
            )


def resolve_causal_lm_class(keras_hub: object, preset: str) -> type:
    """Resolve the concrete CausalLM class for a built-in KerasHub preset."""
    cleaned = preset.strip()
    if not cleaned or "://" in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(
            f"Unsupported preset '{preset}'. Only canonical built-in KerasHub "
            "preset names (e.g., 'gemma3_1b', 'qwen3_0.6b_en') are supported "
            "(URIs and local paths are not supported yet)."
        )
    if cleaned.endswith("_assistant"):
        raise ValueError(
            f"Assistant preset '{cleaned}' cannot be benchmarked standalone."
        )

    base_cls = keras_hub.models.CausalLM
    seen: set[type] = set()
    matches: list[type] = []
    stack = list(base_cls.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if cls.__name__.endswith("AssistantCausalLM"):
            continue
        if not hasattr(cls, "call_with_cache"):
            continue
        if cleaned in (getattr(cls, "presets", None) or {}):
            matches.append(cls)

    leaf_matches = [
        cls
        for cls in matches
        if not any(
            other is not cls and issubclass(other, cls) for other in matches
        )
    ]
    if len(leaf_matches) != 1:
        raise ValueError(
            f"Unknown built-in KerasHub CausalLM preset '{cleaned}'."
        )

    _check_supported_causal_lm_class(leaf_matches[0])
    return leaf_matches[0]


def load_preset_model(preset: str, precision: str) -> object:
    """Instantiate a KerasHub CausalLM architecture without loading weights."""
    # Lazy import: keras-hub is an optional dependency.
    try:
        import keras_hub
    except ImportError as exc:
        raise ImportError(
            "Benchmarking --preset requires keras-hub. "
            "Install it with `uv pip install keras-hub`."
        ) from exc

    cleaned = preset.strip()
    task_cls = resolve_causal_lm_class(keras_hub, cleaned)
    return task_cls.from_preset(
        cleaned,
        load_weights=False,
        preprocessor=None,
        dtype=precision,
    )


def allocate_empty_cache(
    model: object,
    batch_size: int,
    max_length: int,
) -> object:
    """Allocate a zero-initialized KV cache matching `model.call_with_cache`."""
    # TODO: Replace with a public cache-allocation method on CausalLM once
    # KerasHub exposes cache allocation without running a forward pass.
    # Lazy import: importing keras initializes KERAS_BACKEND.
    import keras

    _check_supported_causal_lm_class(type(model))
    build_cache = getattr(model, "_build_cache", None)
    if build_cache is None:
        raise ValueError(
            f"{type(model).__name__} does not define _build_cache()."
        )
    call_with_cache = getattr(model, "call_with_cache", None)
    if call_with_cache is None:
        raise ValueError(
            f"{type(model).__name__} does not define call_with_cache()."
        )

    positional_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    required_cwc_args = [
        param
        for param in inspect.signature(call_with_cache).parameters.values()
        if param.default is inspect.Parameter.empty
        and param.kind in positional_kinds
    ]
    if len(required_cwc_args) > 3:
        raise ValueError(
            f"{type(model).__name__}.call_with_cache() requires extra inputs "
            "and is not supported yet for text-only CausalLM benchmarking."
        )

    def _capture_cache(_self, *args, **kwargs):
        if "cache" in kwargs:
            raise _CacheCaptured(kwargs["cache"])
        if len(args) >= 2:
            raise _CacheCaptured(args[1])
        raise ValueError(
            f"Unexpected call_with_cache arguments on {type(model).__name__}."
        )

    params = list(inspect.signature(build_cache).parameters.values())
    dummy_tokens = keras.ops.zeros((batch_size, max_length), dtype="int32")
    call_args: list[object] = [dummy_tokens]
    for param in params[1:]:
        if (
            param.default is inspect.Parameter.empty
            and param.kind in positional_kinds
        ):
            call_args.append(None)

    try:
        with unittest.mock.patch.object(
            type(model), "call_with_cache", _capture_cache
        ):
            build_cache(*call_args)
    except _CacheCaptured as captured:
        return captured.cache
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"{type(model).__name__} is not supported for text-only CausalLM "
            f"KV-cache allocation: {exc}"
        ) from exc

    raise ValueError(
        f"Could not capture empty cache from "
        f"{type(model).__name__}._build_cache()."
    )


def build_prompt_ids(model: object, batch_size: int, prompt_len: int) -> object:
    """Build deterministic synthetic prompt token IDs within model vocab."""
    # Lazy import: importing keras initializes KERAS_BACKEND.
    import keras

    backbone = getattr(model, "backbone", None)
    vocab_size = getattr(backbone, "vocabulary_size", None)
    if vocab_size is None:
        vocab_size = getattr(backbone, "vocab_size", None)
    if vocab_size is None or int(vocab_size) < 2:
        raise ValueError(
            f"Could not determine a valid vocabulary size for "
            f"{type(model).__name__} (got {vocab_size!r})."
        )
    max_token = int(vocab_size)
    rng = np.random.default_rng(0)
    tokens = rng.integers(
        1, max_token, size=(batch_size, prompt_len), dtype=np.int32
    )
    return keras.ops.convert_to_tensor(tokens, dtype="int32")


def make_causal_lm_steps(
    model: object,
    backend: str,
    compile_mode: str,
) -> tuple[
    Callable[[object, object], tuple[object, object]],
    Callable[[object, object, object], tuple[object, object]],
]:
    """Build `(prefill_step, decode_step)` for a KerasHub CausalLM.

    On backends that support buffer donation (such as JAX in compiled mode),
    the input `cache` buffer may be donated; callers must use the returned
    `next_cache` and not reuse the input `cache`.
    """
    # Lazy import: importing keras initializes KERAS_BACKEND.
    import keras

    ops = keras.ops

    def _raw_prefill(
        prompt_ids: object, cache: object
    ) -> tuple[object, object]:
        logits, _, next_cache = model.call_with_cache(
            prompt_ids, cache, cache_update_index=0
        )
        next_token = ops.cast(ops.argmax(logits[:, -1:, :], axis=-1), "int32")
        return next_token, next_cache

    def _raw_decode(
        token_ids: object,
        cache: object,
        cache_update_index: object,
    ) -> tuple[object, object]:
        logits, _, next_cache = model.call_with_cache(
            token_ids, cache, cache_update_index=cache_update_index
        )
        next_token = ops.cast(ops.argmax(logits[:, -1:, :], axis=-1), "int32")
        return next_token, next_cache

    prefill_step = backend_utils.make_step(
        model, _raw_prefill, backend, compile_mode, donate_argnums=(1,)
    )
    compiled_decode = backend_utils.make_step(
        model, _raw_decode, backend, compile_mode, donate_argnums=(1,)
    )

    def _decode_step(
        token_ids: object,
        cache: object,
        cache_update_index: object,
    ) -> tuple[object, object]:
        # Convert to an int32 tensor so compiled steps (notably tf.function)
        # do not retrace when callers pass Python or NumPy ints.
        cache_update_index = ops.convert_to_tensor(
            cache_update_index, dtype="int32"
        )
        return compiled_decode(token_ids, cache, cache_update_index)

    return prefill_step, _decode_step


def run_preset_inference(
    preset: str,
    compile_mode: str,
    precision: str,
    batch_size: int,
    num_warmup_runs: int,
    num_repeats: int,
    prompt_len: int,
    decode_len: int,
    source: str,
) -> results.BenchmarkResult:
    """Benchmark KV-cached prefill and decode for a KerasHub CausalLM preset."""
    if compile_mode not in ("eager", "compiled"):
        raise backend_utils.RunConfigError(
            "compile_mode must be explicitly set to 'compiled' or 'eager'. "
            f"Received: compile_mode={compile_mode!r}"
        )
    if prompt_len < 1:
        raise backend_utils.RunConfigError(
            f"prompt_len must be >= 1. Received: prompt_len={prompt_len}"
        )
    if decode_len < 1:
        raise backend_utils.RunConfigError(
            f"decode_len must be >= 1. Received: decode_len={decode_len}"
        )

    # Lazy import: importing keras initializes KERAS_BACKEND.
    import keras

    preset_name = preset.strip()
    backend = keras.config.backend()
    if compile_mode == "compiled" and not backend_utils.supports_step_compile(
        backend
    ):
        raise backend_utils.RunConfigError(
            f"compile_mode='compiled' is not supported for CausalLM on "
            f"backend '{backend}'."
        )

    with backend_utils.dtype_policy_scope(precision):
        model = load_preset_model(preset_name, precision)
        max_length = prompt_len + decode_len
        prompt_ids = build_prompt_ids(model, batch_size, prompt_len)
        backend_utils.sync_backend(backend, prompt_ids)

        prefill_fn, decode_fn = make_causal_lm_steps(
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
                next_tok, cache = decode_fn(
                    first_tok, cache, decode_positions[0]
                )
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
                decode_ms = (time.perf_counter() - decode_start) * 1000.0
                ms_per_step_runs.append(round(decode_ms / decode_steps, 4))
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
        date=datetime.datetime.now(datetime.timezone.utc).isoformat(),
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
        model=preset_name,
        preset=preset_name,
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
