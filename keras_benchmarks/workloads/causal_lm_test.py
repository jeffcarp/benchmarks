import sys
import types

import pytest

from keras_benchmarks.workloads import causal_lm


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("gemma3_270m", "gemma3_270m"),
        ("kaggle://keras/gemma4/keras/gemma4_2b/2", "gemma4_2b"),
        ("hf://google/gemma-4-E2B", "gemma-4-E2B"),
        ("/tmp/presets/custom_gemma/", "custom_gemma"),
        ("   ", "unknown"),
    ],
)
def test_derive_model_name(preset: str, expected: str) -> None:
    assert causal_lm.derive_model_name(preset) == expected


def test_resolve_causal_lm_class_skips_assistant() -> None:
    class CausalLM:
        presets = {}

    class Gemma4CausalLM(CausalLM):
        presets = {"gemma4_2b": {}}

        def call_with_cache(self):
            return None

    class Gemma4AssistantCausalLM(CausalLM):
        presets = {"gemma4_2b": {}, "gemma4_2b_assistant": {}}

        def call_with_cache(self):
            return None

    fake_hub = types.SimpleNamespace(
        models=types.SimpleNamespace(CausalLM=CausalLM)
    )
    assert (
        causal_lm.resolve_causal_lm_class(fake_hub, "gemma4_2b")
        is Gemma4CausalLM
    )
    assert (
        causal_lm.resolve_causal_lm_class(fake_hub, "gemma4_2b_assistant")
        is Gemma4AssistantCausalLM
    )
    assert causal_lm.resolve_causal_lm_class(fake_hub, "unknown") is CausalLM


def test_load_preset_model_requires_keras_hub(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "keras_hub", None)
    with pytest.raises(ImportError, match="keras-hub"):
        causal_lm.load_preset_model("gemma3_1b", "bfloat16")


def test_load_preset_model_dispatches_without_weights(monkeypatch) -> None:
    seen = {}

    class CausalLM:
        presets = {}

        @classmethod
        def from_preset(cls, preset, **kwargs):
            seen["cls"] = cls
            seen["preset"] = preset
            seen["kwargs"] = kwargs
            return "model"

    class Qwen3CausalLM(CausalLM):
        presets = {"qwen3_0.6b_en": {}}

        def call_with_cache(self):
            return None

    fake_hub = types.ModuleType("keras_hub")
    fake_hub.models = types.SimpleNamespace(CausalLM=CausalLM)
    monkeypatch.setitem(sys.modules, "keras_hub", fake_hub)

    assert causal_lm.load_preset_model("qwen3_0.6b_en", "bfloat16") == "model"
    assert seen == {
        "cls": Qwen3CausalLM,
        "preset": "qwen3_0.6b_en",
        "kwargs": {
            "load_weights": False,
            "preprocessor": None,
            "dtype": "bfloat16",
        },
    }


def test_allocate_empty_cache_stacked_tuple_and_num_heads(monkeypatch) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        zeros=lambda shape, dtype="float32": ("zeros", tuple(shape), dtype)
    )
    fake_keras.config = types.SimpleNamespace(
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="bfloat16")
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    class Gemma4CausalLM:
        compute_dtype = "bfloat16"
        backbone = types.SimpleNamespace(
            num_layers=4,
            num_query_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            global_head_dim=128,
        )

    stacked = causal_lm.allocate_empty_cache(Gemma4CausalLM(), 2, 32)
    assert stacked == ("zeros", (2, 4, 2, 32, 2, 128), "bfloat16")

    class Gemma3CausalLM:
        compute_dtype = "float32"
        backbone = types.SimpleNamespace(
            num_layers=3,
            num_query_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )

    tuple_cache = causal_lm.allocate_empty_cache(Gemma3CausalLM(), 1, 16)
    assert isinstance(tuple_cache, tuple)
    assert len(tuple_cache) == 3
    assert tuple_cache[0] == (
        ("zeros", (1, 16, 2, 32), "float32"),
        ("zeros", (1, 16, 2, 32), "float32"),
    )

    class GPT2CausalLM:
        compute_dtype = "float32"
        backbone = types.SimpleNamespace(
            num_layers=6,
            num_heads=12,
            hidden_dim=768,
        )

    gpt2_cache = causal_lm.allocate_empty_cache(GPT2CausalLM(), 2, 64)
    assert gpt2_cache == ("zeros", (2, 6, 2, 64, 12, 64), "float32")


def test_build_prompt_ids_shape_and_range(monkeypatch) -> None:
    captured = {}
    fake_keras = types.ModuleType("keras")

    def fake_convert(arr, dtype=None):
        captured["arr"] = arr
        captured["dtype"] = dtype
        return arr

    fake_keras.ops = types.SimpleNamespace(convert_to_tensor=fake_convert)
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    model = types.SimpleNamespace(
        backbone=types.SimpleNamespace(vocabulary_size=128)
    )
    out = causal_lm.build_prompt_ids(model, batch_size=3, prompt_len=16)
    assert out.shape == (3, 16)
    assert captured["dtype"] == "int32"
    assert int(out.min()) >= 1
    assert int(out.max()) < 128
