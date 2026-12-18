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


def test_allocate_empty_cache_captures_without_running_forward(
    monkeypatch,
) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        zeros=lambda shape, dtype="float32": ("zeros", tuple(shape), dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    class PositionalCacheLM:
        def call_with_cache(self, *_args, **_kwargs):
            raise AssertionError("call_with_cache should not execute")

        def _build_cache(self, token_ids):
            _, shape, _ = token_ids
            cache = ("stacked", shape)
            return self.call_with_cache(token_ids, cache, 0)

    class KeywordMultimodalCacheLM:
        def call_with_cache(self, *_args, **_kwargs):
            raise AssertionError("call_with_cache should not execute")

        def _build_cache(
            self,
            token_ids,
            img_embeddings,
            padding_mask,
            audio_embeddings=None,
        ):
            assert img_embeddings is None
            assert padding_mask is None
            assert audio_embeddings is None
            _, shape, _ = token_ids
            cache = (("k", shape), ("v", shape))
            return self.call_with_cache(
                token_ids=token_ids, cache=cache, cache_update_index=0
            )

    pos_model = PositionalCacheLM()
    assert causal_lm.allocate_empty_cache(pos_model, 2, 32) == (
        "stacked",
        (2, 32),
    )
    # Original call_with_cache is restored after capture.
    with pytest.raises(AssertionError, match="should not execute"):
        pos_model.call_with_cache()

    kw_model = KeywordMultimodalCacheLM()
    assert causal_lm.allocate_empty_cache(kw_model, 1, 16) == (
        ("k", (1, 16)),
        ("v", (1, 16)),
    )
    with pytest.raises(AssertionError, match="should not execute"):
        kw_model.call_with_cache()


def test_allocate_empty_cache_rejects_unsupported_model(monkeypatch) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        zeros=lambda shape, dtype="float32": ("zeros", tuple(shape), dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    with pytest.raises(ValueError, match="_build_cache"):
        causal_lm.allocate_empty_cache(object(), 1, 8)

    class NoCallLM:
        def call_with_cache(self, *_args, **_kwargs):
            return None

        def _build_cache(self, _token_ids):
            return None, None

    with pytest.raises(ValueError, match="Could not capture empty cache"):
        causal_lm.allocate_empty_cache(NoCallLM(), 1, 8)


def test_allocate_empty_cache_with_real_keras_hub_models() -> None:
    keras_hub = pytest.importorskip("keras_hub")

    gemma3_backbone = keras_hub.models.Gemma3Backbone(
        vocabulary_size=64,
        image_size=None,
        num_layers=2,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=32,
        intermediate_dim=64,
        head_dim=16,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window_size=16,
        dtype="float32",
    )
    gemma3 = keras_hub.models.Gemma3CausalLM(
        backbone=gemma3_backbone, preprocessor=None
    )
    gemma3_cache = causal_lm.allocate_empty_cache(gemma3, 2, 10)
    assert isinstance(gemma3_cache, tuple)
    assert len(gemma3_cache) == 2
    assert tuple(gemma3_cache[0][0].shape) == (2, 10, 1, 16)
    assert tuple(gemma3_cache[0][1].shape) == (2, 10, 1, 16)

    qwen3_backbone = keras_hub.models.Qwen3Backbone(
        vocabulary_size=64,
        num_layers=2,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=32,
        intermediate_dim=64,
        head_dim=16,
        dtype="float32",
    )
    qwen3 = keras_hub.models.Qwen3CausalLM(
        backbone=qwen3_backbone, preprocessor=None
    )
    qwen3_cache = causal_lm.allocate_empty_cache(qwen3, 2, 10)
    assert tuple(qwen3_cache.shape) == (2, 2, 2, 10, 1, 16)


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
