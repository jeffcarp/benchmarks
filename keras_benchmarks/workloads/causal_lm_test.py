import sys
import time
import types

import numpy as np
import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import causal_lm
from keras_benchmarks.workloads import inference


def test_resolve_causal_lm_class_skips_and_rejects_assistants() -> None:
    class CausalLM:
        presets = {}

    class Gemma4AssistantCausalLM(CausalLM):
        presets = {"gemma4_2b": {}, "gemma4_2b_assistant": {}}

        def call_with_cache(self):
            return None

    class Gemma4CausalLM(CausalLM):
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
    with pytest.raises(ValueError, match="Assistant preset"):
        causal_lm.resolve_causal_lm_class(fake_hub, "gemma4_2b_assistant")
    with pytest.raises(ValueError, match="Unknown built-in"):
        causal_lm.resolve_causal_lm_class(fake_hub, "unknown")


def test_resolve_causal_lm_class_prefers_most_specific_subclass() -> None:
    class CausalLM:
        presets = {}

    class MistralCausalLM(CausalLM):
        presets = {"mistral_small_3": {}}

        def call_with_cache(self):
            return None

    class Mistral3CausalLM(MistralCausalLM):
        presets = {"mistral_small_3": {}}

    fake_hub = types.SimpleNamespace(
        models=types.SimpleNamespace(CausalLM=CausalLM)
    )
    assert (
        causal_lm.resolve_causal_lm_class(fake_hub, "mistral_small_3")
        is Mistral3CausalLM
    )


@pytest.mark.parametrize(
    "preset",
    [
        "",
        "   ",
        "kaggle://keras/gemma4/keras/gemma4_2b/2",
        "hf://google/gemma-4-E2B",
        "/tmp/presets/custom_gemma",
        "presets\\custom_gemma",
    ],
)
def test_resolve_causal_lm_class_rejects_uris_paths_and_blank(
    preset: str,
) -> None:
    fake_hub = types.SimpleNamespace(
        models=types.SimpleNamespace(CausalLM=type("CausalLM", (), {}))
    )
    with pytest.raises(ValueError, match="built-in KerasHub"):
        causal_lm.resolve_causal_lm_class(fake_hub, preset)


def test_resolve_and_allocate_reject_unsupported_vision_models(
    monkeypatch,
) -> None:
    class CausalLM:
        presets = {}

    class Qwen3VLCausalLM(CausalLM):
        presets = {"qwen3_vl_2b": {}}

        def call_with_cache(self, token_ids, cache, cache_update_index):
            return None

    class PaliGemmaCausalLM(CausalLM):
        presets = {"paligemma_3b_mix_224": {}}

        def call_with_cache(self, token_ids, cache, cache_update_index):
            return None

    class BLIP2CausalLM(CausalLM):
        presets = {"blip2_opt_2.7b": {}}

        def call_with_cache(self, token_ids, cache, cache_update_index):
            return None

    fake_hub = types.SimpleNamespace(
        models=types.SimpleNamespace(CausalLM=CausalLM)
    )
    for preset in ("qwen3_vl_2b", "paligemma_3b_mix_224", "blip2_opt_2.7b"):
        with pytest.raises(ValueError, match="multimodal/vision"):
            causal_lm.resolve_causal_lm_class(fake_hub, preset)

    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        zeros=lambda shape, dtype="float32": ("zeros", tuple(shape), dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    for cls in (Qwen3VLCausalLM, PaliGemmaCausalLM, BLIP2CausalLM):
        with pytest.raises(ValueError, match="multimodal/vision"):
            causal_lm.allocate_empty_cache(cls(), 1, 8)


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

    class ExtraRequiredArgLM:
        def call_with_cache(
            self, token_ids, cache, cache_update_index, img_embeddings
        ):
            return None

        def _build_cache(self, _token_ids):
            return None, None

    with pytest.raises(ValueError, match="requires extra inputs"):
        causal_lm.allocate_empty_cache(ExtraRequiredArgLM(), 1, 8)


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

    alt_model = types.SimpleNamespace(
        backbone=types.SimpleNamespace(vocab_size=32)
    )
    alt_out = causal_lm.build_prompt_ids(alt_model, batch_size=2, prompt_len=8)
    assert alt_out.shape == (2, 8)
    assert int(alt_out.max()) < 32


@pytest.mark.parametrize(
    "model",
    [
        types.SimpleNamespace(backbone=None),
        types.SimpleNamespace(backbone=types.SimpleNamespace()),
        types.SimpleNamespace(
            backbone=types.SimpleNamespace(vocabulary_size=1)
        ),
    ],
)
def test_build_prompt_ids_rejects_missing_or_invalid_vocab_size(
    monkeypatch, model
) -> None:
    monkeypatch.setitem(sys.modules, "keras", types.ModuleType("keras"))
    with pytest.raises(ValueError, match="vocabulary size"):
        causal_lm.build_prompt_ids(model, batch_size=1, prompt_len=4)


def test_make_causal_lm_steps_uses_keyword_index_and_converts_ints(
    monkeypatch,
) -> None:
    class _FakeLogits:
        def __init__(self, value: object) -> None:
            self.value = value

        def __getitem__(self, key: object) -> tuple[str, object, object]:
            return ("slice", self.value, key)

    converted: list[tuple[object, object]] = []

    def fake_convert(val, dtype=None):
        converted.append((val, dtype))
        return ("tensor", val, dtype)

    fake_keras = types.ModuleType("keras")
    fake_keras.ops = types.SimpleNamespace(
        argmax=lambda x, axis=-1: ("argmax", x, axis),
        cast=lambda x, dtype: ("cast", x, dtype),
        convert_to_tensor=fake_convert,
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    make_step_calls: list[tuple[str, str, tuple[int, ...]]] = []

    def fake_make_step(model, fn, backend, compile_mode, *, donate_argnums=()):
        del model
        make_step_calls.append((backend, compile_mode, donate_argnums))
        return fn

    monkeypatch.setattr(backend_utils, "make_step", fake_make_step)

    seen_calls: list[tuple[object, object, object]] = []

    class FakeLM:
        def call_with_cache(self, token_ids, cache, *, cache_update_index):
            seen_calls.append((token_ids, cache, cache_update_index))
            return _FakeLogits(token_ids), "h", ("cache", cache_update_index)

    prefill, decode = causal_lm.make_causal_lm_steps(
        FakeLM(), "tensorflow", "compiled"
    )
    assert make_step_calls == [
        ("tensorflow", "compiled", (1,)),
        ("tensorflow", "compiled", (1,)),
    ]

    tok, cache = prefill("prompt", "empty")
    assert tok[0] == "cast"
    assert cache == ("cache", 0)
    assert converted == []

    # Always convert cache_update_index to an int32 tensor before decode.
    _, cache2 = decode(tok, cache, 5)
    assert cache2 == ("cache", ("tensor", 5, "int32"))
    _, cache3 = decode(tok, cache2, np.int64(6))
    assert cache3 == ("cache", ("tensor", np.int64(6), "int32"))
    _, cache4 = decode(tok, cache3, "preconverted_tensor")
    assert cache4 == ("cache", ("tensor", "preconverted_tensor", "int32"))
    assert converted == [
        (5, "int32"),
        (np.int64(6), "int32"),
        ("preconverted_tensor", "int32"),
    ]

    # Models without a `cache_update_index` param (e.g. RWKV7) fail cleanly.
    class FakeRWKV7:
        def call_with_cache(self, token_ids, cache, compute_head=True):
            return None, None, cache

    rwkv_prefill, _ = causal_lm.make_causal_lm_steps(
        FakeRWKV7(), "numpy", "eager"
    )
    with pytest.raises(TypeError, match="cache_update_index"):
        rwkv_prefill("prompt", "empty")


def test_make_causal_lm_steps_compiled_matches_eager_on_real_model() -> None:
    keras_hub = pytest.importorskip("keras_hub")
    import keras

    if keras.config.backend() != "jax":
        pytest.skip("requires KERAS_BACKEND=jax")

    backbone = keras_hub.models.Gemma3Backbone(
        vocabulary_size=64,
        image_size=None,
        num_layers=1,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=16,
        intermediate_dim=32,
        head_dim=8,
        layer_types=["sliding_attention"],
        sliding_window_size=8,
        dtype="float32",
    )
    model = keras_hub.models.Gemma3CausalLM(
        backbone=backbone, preprocessor=None
    )
    model.compile(sampler="greedy")
    prompt = causal_lm.build_prompt_ids(model, batch_size=1, prompt_len=4)

    def _run(mode: str) -> list[int]:
        prefill, decode = causal_lm.make_causal_lm_steps(model, "jax", mode)
        cache = causal_lm.allocate_empty_cache(model, 1, 8)
        tok, cache = prefill(prompt, cache)
        out = [int(np.asarray(tok)[0, 0])]
        for pos in (4, 5):
            tok, cache = decode(tok, cache, pos)
            out.append(int(np.asarray(tok)[0, 0]))
        return out

    padded_prompt = keras.ops.pad(prompt, [[0, 0], [0, 3]])
    padding_mask = keras.ops.convert_to_tensor(
        [[True, True, True, True, False, False, False]]
    )
    generated = model.generate(
        {"token_ids": padded_prompt, "padding_mask": padding_mask},
        stop_token_ids=None,
    )
    expected = [int(x) for x in np.asarray(generated["token_ids"])[0, 4:]]
    assert _run("compiled") == _run("eager") == expected


def test_run_preset_inference_records_llm_metrics(monkeypatch) -> None:
    counts = {"prefill": 0, "decode": 0, "launched": 0}
    clock = 50.0
    previous_policy = types.SimpleNamespace(compute_dtype="float32")
    active_policy = {"policy": previous_policy}

    def set_policy(policy: object) -> None:
        if isinstance(policy, str):
            policy = types.SimpleNamespace(compute_dtype=policy)
        active_policy["policy"] = policy

    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.16.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "jax",
        set_dtype_policy=set_policy,
        dtype_policy=lambda: active_policy["policy"],
    )
    fake_keras.ops = types.SimpleNamespace(
        convert_to_tensor=lambda x, dtype="int32": ("tensor", x, dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        causal_lm, "load_preset_model", lambda _preset, _prec: object()
    )
    monkeypatch.setattr(
        causal_lm,
        "build_prompt_ids",
        lambda _model, batch_size, prompt_len: (
            "prompt",
            batch_size,
            prompt_len,
        ),
    )
    monkeypatch.setattr(
        causal_lm,
        "allocate_empty_cache",
        lambda _model, batch_size, max_len: ("cache", batch_size, max_len),
    )

    def fake_prefill(_p, _c):
        nonlocal clock
        counts["prefill"] += 1
        clock += 0.025
        return "tok0", "cache0"

    def fake_decode(_t, _c, pos):
        nonlocal clock
        counts["decode"] += 1
        clock += 0.010
        return ("tok", pos), ("cache", pos)

    monkeypatch.setattr(
        causal_lm,
        "make_causal_lm_steps",
        lambda _model, _backend, _mode: (fake_prefill, fake_decode),
    )
    monkeypatch.setattr(backend_utils, "sync_backend", lambda *_args: None)

    def fake_launch(_backend, _out):
        counts["launched"] += 1

    monkeypatch.setattr(backend_utils, "launch_backend", fake_launch)
    monkeypatch.setattr(
        backend_utils,
        "get_package_version",
        lambda pkg: "0.34.1" if pkg == "keras-hub" else None,
    )
    monkeypatch.setattr(
        backend_utils,
        "get_hardware_metadata",
        lambda _backend: {
            "accelerator": "CPU",
            "device_name": "Apple M3 Pro",
            "num_chips": 1,
            "topology": "1x1",
        },
    )
    monkeypatch.setattr(
        backend_utils, "get_device_peak_memory_gb", lambda _backend: None
    )
    monkeypatch.setattr(backend_utils, "get_host_peak_memory_gb", lambda: 1.2)
    monkeypatch.setattr(time, "perf_counter", lambda: clock)

    result = inference.run_inference(
        preset="gemma4_2b",
        compile_mode="compiled",
        precision="bfloat16",
        batch_size=2,
        prompt_len=16,
        decode_len=5,
        num_warmup_runs=1,
        num_repeats=2,
    )
    # 1 compile + 1 warmup + 2 repeats = 4 prefills.
    assert counts["prefill"] == 4
    # 1 compile + 2 warmup + 2 * 4 timed = 11 decodes.
    assert counts["decode"] == 11
    # 2 warmup + 2 * 4 timed = 10 launches.
    assert counts["launched"] == 10
    assert result.model == "gemma4_2b"
    assert result.preset == "gemma4_2b"
    assert result.task == "text_generation"
    assert result.keras_hub_version == "0.34.1"
    assert result.batch_size == 2
    assert result.prompt_len == 16
    assert result.decode_len == 5
    assert result.steps_per_repeat == 4
    assert result.ttft_ms == 25.0
    assert result.ms_per_step == 10.0
    assert result.ms_per_step_runs == [10.0, 10.0]
    assert result.tokens_per_sec == 200.0
    assert result.compile_time_s == 0.035
    assert active_policy["policy"] is previous_policy


def test_run_preset_inference_restores_dtype_policy_on_error(
    monkeypatch,
) -> None:
    previous_policy = types.SimpleNamespace(compute_dtype="float32")
    active_policy = {"policy": previous_policy}

    def set_policy(policy: object) -> None:
        if isinstance(policy, str):
            policy = types.SimpleNamespace(compute_dtype=policy)
        active_policy["policy"] = policy

    fake_keras = types.ModuleType("keras")
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "jax",
        set_dtype_policy=set_policy,
        dtype_policy=lambda: active_policy["policy"],
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)

    def fail_load(_preset: str, _precision: str) -> object:
        assert active_policy["policy"].compute_dtype == "bfloat16"
        raise RuntimeError("load failed")

    monkeypatch.setattr(causal_lm, "load_preset_model", fail_load)
    with pytest.raises(RuntimeError, match="load failed"):
        causal_lm.run_preset_inference(
            preset="gemma4_2b",
            compile_mode="eager",
            precision="bfloat16",
            batch_size=1,
            num_warmup_runs=1,
            num_repeats=1,
            prompt_len=4,
            decode_len=4,
            source="community",
        )
    assert active_policy["policy"] is previous_policy


def test_run_preset_inference_rejects_invalid_or_unsupported_compile_mode(
    monkeypatch,
) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.config = types.SimpleNamespace(backend=lambda: "openvino")
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        causal_lm,
        "load_preset_model",
        lambda *_args: pytest.fail("should fail before loading model"),
    )

    with pytest.raises(backend_utils.RunConfigError, match="compile_mode"):
        causal_lm.run_preset_inference(
            preset="gemma3_1b",
            compile_mode="invalid",
            precision="float32",
            batch_size=1,
            num_warmup_runs=1,
            num_repeats=1,
            prompt_len=4,
            decode_len=4,
            source="community",
        )
    with pytest.raises(backend_utils.RunConfigError, match="openvino"):
        causal_lm.run_preset_inference(
            preset="gemma3_1b",
            compile_mode="compiled",
            precision="float32",
            batch_size=1,
            num_warmup_runs=1,
            num_repeats=1,
            prompt_len=4,
            decode_len=4,
            source="community",
        )


def test_preset_runner_matches_generate_step_tokens() -> None:
    keras_hub = pytest.importorskip("keras_hub")
    import keras

    with backend_utils.dtype_policy_scope("float32"):
        backbone = keras_hub.models.Gemma3Backbone(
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
        model = keras_hub.models.Gemma3CausalLM(
            backbone=backbone, preprocessor=None
        )
        model.compile(sampler="greedy")

        prompt_len = 4
        decode_len = 6
        max_len = prompt_len + decode_len
        prompt_np = np.array([[1, 2, 3, 4]], dtype=np.int32)
        padded_np = np.pad(prompt_np, ((0, 0), (0, decode_len)))
        mask_np = np.array(
            [[True] * prompt_len + [False] * decode_len], dtype=bool
        )

        gen_out = model.generate_step(
            {
                "token_ids": keras.ops.convert_to_tensor(padded_np),
                "padding_mask": keras.ops.convert_to_tensor(mask_np),
            },
            stop_token_ids=None,
        )
        expected_tokens = np.asarray(gen_out["token_ids"])[
            0, prompt_len:
        ].tolist()

        backend = keras.config.backend()
        prefill_fn, decode_fn = causal_lm.make_causal_lm_steps(
            model, backend, "eager"
        )
        empty_cache = causal_lm.allocate_empty_cache(model, 1, max_len)
        tok, cache = prefill_fn(
            keras.ops.convert_to_tensor(prompt_np), empty_cache
        )
        generated = [int(np.asarray(tok)[0, 0])]
        for step in range(decode_len - 1):
            pos = keras.ops.convert_to_tensor(prompt_len + step, dtype="int32")
            tok, cache = decode_fn(tok, cache, pos)
            generated.append(int(np.asarray(tok)[0, 0]))

    assert generated == expected_tokens
