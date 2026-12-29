"""KerasHub CausalLM preset loading and KV-cache helpers."""

import inspect
import unittest.mock
from collections.abc import Callable

import numpy as np

from keras_benchmarks import backend_utils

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
        # Convert scalar ints to an int32 tensor so compiled steps (notably
        # tf.function) do not retrace on every decode step.
        if type(cache_update_index) is int or isinstance(
            cache_update_index, np.integer
        ):
            cache_update_index = ops.convert_to_tensor(
                cache_update_index, dtype="int32"
            )
        return compiled_decode(token_ids, cache, cache_update_index)

    return prefill_step, _decode_step
