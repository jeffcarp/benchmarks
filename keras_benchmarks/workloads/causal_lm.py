"""KerasHub CausalLM preset loading and KV-cache helpers."""

import inspect
import pathlib
import unittest.mock

import numpy as np


class _CacheCaptured(Exception):
    def __init__(self, cache: object) -> None:
        self.cache = cache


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
        return pathlib.Path(cleaned).name or cleaned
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
    # Lazy import: keras-hub is an optional dependency.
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

    build_cache = getattr(model, "_build_cache", None)
    if build_cache is None:
        raise ValueError(
            f"{type(model).__name__} does not define _build_cache()."
        )

    def _capture_cache(_self, *args, **kwargs):
        if "cache" in kwargs:
            raise _CacheCaptured(kwargs["cache"])
        if len(args) >= 2:
            raise _CacheCaptured(args[1])
        raise ValueError(
            f"Unexpected call_with_cache arguments on {type(model).__name__}."
        )

    positional_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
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

    raise ValueError(
        f"Could not capture empty cache from "
        f"{type(model).__name__}._build_cache()."
    )


def build_prompt_ids(model: object, batch_size: int, prompt_len: int) -> object:
    """Build deterministic synthetic prompt token IDs within model vocab."""
    # Lazy import: importing keras initializes KERAS_BACKEND.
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
