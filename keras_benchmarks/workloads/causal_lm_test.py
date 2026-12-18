import sys
import time
import types

import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import causal_lm
from keras_benchmarks.workloads import inference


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


def test_run_preset_inference_records_llm_metrics(monkeypatch) -> None:
    counts = {"prefill": 0, "decode": 0, "launched": 0}
    clock = 50.0

    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.16.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "jax",
        set_dtype_policy=lambda _policy: None,
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="bfloat16"),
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
        backend_utils,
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


def test_preset_runner_matches_generate_step_tokens() -> None:
    keras_hub = pytest.importorskip("keras_hub")
    import numpy as np

    import keras

    keras.config.set_dtype_policy("float32")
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
    mask_np = np.array([[True] * prompt_len + [False] * decode_len], dtype=bool)

    gen_out = model.generate_step(
        {
            "token_ids": keras.ops.convert_to_tensor(padded_np),
            "padding_mask": keras.ops.convert_to_tensor(mask_np),
        },
        stop_token_ids=None,
    )
    expected_tokens = np.asarray(gen_out["token_ids"])[0, prompt_len:].tolist()

    backend = keras.config.backend()
    prefill_fn, decode_fn = backend_utils.make_causal_lm_steps(
        model, backend, "eager"
    )
    empty_cache = causal_lm.allocate_empty_cache(model, 1, max_len)
    tok, cache = prefill_fn(keras.ops.convert_to_tensor(prompt_np), empty_cache)
    generated = [int(np.asarray(tok)[0, 0])]
    for step in range(decode_len - 1):
        pos = keras.ops.convert_to_tensor(prompt_len + step, dtype="int32")
        tok, cache = decode_fn(tok, cache, pos)
        generated.append(int(np.asarray(tok)[0, 0]))

    assert generated == expected_tokens
