"""KerasHub CausalLM preset loading and KV-cache helpers."""

from pathlib import Path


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
