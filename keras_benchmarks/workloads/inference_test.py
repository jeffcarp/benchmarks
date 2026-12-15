import sys
import time
import types

import pytest

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import inference


def test_make_inference_step_rejects_invalid_compile_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        backend_utils.make_inference_step(object(), "jax", "invalid")


def test_make_inference_step_rejects_compiled_numpy() -> None:
    with pytest.raises(ValueError, match="not supported"):
        backend_utils.make_inference_step(object(), "numpy", "compiled")


def test_run_inference_rejects_invalid_steps_per_repeat() -> None:
    with pytest.raises(ValueError, match="steps_per_repeat"):
        inference.run_inference(steps_per_repeat=0)


def _fake_run(monkeypatch, step_seconds: float) -> dict[str, int]:
    """Fake Keras and the backend, each step advancing the clock."""
    counts = {"steps": 0, "launched": 0}
    clock = 100.0

    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.0.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "numpy",
        set_dtype_policy=lambda _policy: None,
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="float32"),
    )
    fake_keras.random = types.SimpleNamespace(
        normal=lambda shape, dtype="float32": ("x", shape, dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        inference,
        "build_model",
        lambda _name: (object(), (4,), "forward_pass"),
    )

    def fake_step(_x: object) -> str:
        nonlocal clock
        counts["steps"] += 1
        clock += step_seconds
        return "out"

    monkeypatch.setattr(
        backend_utils,
        "make_inference_step",
        lambda _model, _backend, _mode: fake_step,
    )
    monkeypatch.setattr(backend_utils, "sync_backend", lambda *_args: None)

    def fake_launch(_backend: str, _out: object) -> None:
        counts["launched"] += 1

    monkeypatch.setattr(backend_utils, "launch_backend", fake_launch)
    monkeypatch.setattr(
        backend_utils,
        "get_hardware_metadata",
        lambda _backend: {
            "accelerator": "CPU",
            "device_name": "CPU",
            "num_chips": 1,
            "topology": "1x1",
        },
    )
    monkeypatch.setattr(
        backend_utils, "get_device_peak_memory_gb", lambda _backend: None
    )
    monkeypatch.setattr(backend_utils, "get_host_peak_memory_gb", lambda: 0.5)
    monkeypatch.setattr(time, "perf_counter", lambda: clock)
    return counts


def test_run_inference_averages_multiple_steps_per_repeat(monkeypatch) -> None:
    counts = _fake_run(monkeypatch, step_seconds=0.002)

    result = inference.run_inference(
        model_name="mlp",
        compile_mode="eager",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=2,
        steps_per_repeat=4,
    )
    # One warmup step, then two repeats of four, with no calibration.
    assert counts["steps"] == 9
    # Every timed step is launched.
    assert counts["launched"] == 8
    assert result.num_warmup_runs == 1
    assert result.num_repeats == 2
    assert result.steps_per_repeat == 4
    assert len(result.ms_per_step_runs) == 2
    assert result.ms_per_step_runs == [2.0, 2.0]
    assert result.ms_per_step == 2.0


def test_run_inference_calibrates_steps_per_repeat(monkeypatch) -> None:
    counts = _fake_run(monkeypatch, step_seconds=0.03)

    result = inference.run_inference(
        model_name="mlp",
        compile_mode="eager",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=2,
        min_repeat_ms=200.0,
    )
    # 1, 2 and 4 steps take 30, 60 and 120 ms, 8 steps take 240 ms.
    assert result.steps_per_repeat == 8
    assert counts["steps"] == 1 + (1 + 2 + 4 + 8) + 2 * 8
    assert result.ms_per_step_runs == [30.0, 30.0]


@pytest.mark.parametrize("min_repeat_ms", ["0", "-1", "inf", "1e309", "nan"])
def test_run_inference_rejects_invalid_min_repeat_ms(min_repeat_ms) -> None:
    args = inference.build_arg_parser().parse_args(
        ["--min-repeat-ms", min_repeat_ms]
    )
    with pytest.raises(ValueError, match="min_repeat_ms"):
        inference.run_inference(min_repeat_ms=args.min_repeat_ms)


def test_run_inference_default_compile_mode_resolves_per_backend(
    monkeypatch,
) -> None:
    fake_keras = types.ModuleType("keras")
    fake_keras.__version__ = "3.0.0"
    fake_keras.config = types.SimpleNamespace(
        backend=lambda: "numpy",
        set_dtype_policy=lambda _policy: None,
        dtype_policy=lambda: types.SimpleNamespace(compute_dtype="float32"),
    )
    fake_keras.random = types.SimpleNamespace(
        normal=lambda shape, dtype="float32": ("x", shape, dtype)
    )
    monkeypatch.setitem(sys.modules, "keras", fake_keras)
    monkeypatch.setattr(
        inference,
        "build_model",
        lambda _name: (lambda x, training=False: x, (4,), "forward_pass"),
    )
    monkeypatch.setattr(backend_utils, "sync_backend", lambda *_args: None)
    monkeypatch.setattr(
        backend_utils,
        "get_hardware_metadata",
        lambda _backend: {
            "accelerator": "CPU",
            "device_name": "CPU",
            "num_chips": 1,
            "topology": "1x1",
        },
    )
    monkeypatch.setattr(
        backend_utils, "get_device_peak_memory_gb", lambda _backend: None
    )
    monkeypatch.setattr(backend_utils, "get_host_peak_memory_gb", lambda: 0.5)

    result = inference.run_inference(
        model_name="mlp",
        batch_size=2,
        num_warmup_runs=1,
        num_repeats=1,
        steps_per_repeat=1,
    )
    assert result.compile_mode == "eager"
    assert result.compile_time_s is None
    assert result.source == "community"


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("gemma3_270m", "gemma3_270m"),
        ("kaggle://keras/gemma4/keras/gemma4_2b/2", "gemma4_2b"),
        ("hf://google/gemma-4-E2B", "gemma-4-E2B"),
        ("/tmp/presets/custom_gemma/", "custom_gemma"),
    ],
)
def test_derive_model_name(preset: str, expected: str) -> None:
    assert inference._derive_model_name(preset) == expected


def test_allocate_empty_cache_stacked_and_tuple(monkeypatch) -> None:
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

    stacked = inference.allocate_empty_cache(Gemma4CausalLM(), 2, 32)
    assert stacked == ("zeros", (2, 4, 2, 32, 2, 128), "bfloat16")

    class Gemma3CausalLM:
        compute_dtype = "float32"
        backbone = types.SimpleNamespace(
            num_layers=3,
            num_query_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )

    tuple_cache = inference.allocate_empty_cache(Gemma3CausalLM(), 1, 16)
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

    gpt2_cache = inference.allocate_empty_cache(GPT2CausalLM(), 2, 64)
    assert gpt2_cache == ("zeros", (2, 6, 2, 64, 12, 64), "float32")


def test_run_inference_preset_records_llm_metrics(monkeypatch) -> None:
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
        inference, "load_preset_model", lambda _preset, _prec: object()
    )
    monkeypatch.setattr(
        inference,
        "build_prompt_ids",
        lambda _model, batch_size, prompt_len: (
            "prompt",
            batch_size,
            prompt_len,
        ),
    )
    monkeypatch.setattr(
        inference,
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


def test_run_inference_preset_validation() -> None:
    with pytest.raises(ValueError, match="Cannot specify both"):
        inference.run_inference(model_name="mlp", preset="gemma4_2b")
    with pytest.raises(ValueError, match="steps_per_repeat"):
        inference.run_inference(preset="gemma4_2b", steps_per_repeat=2)
    with pytest.raises(ValueError, match="prompt_len"):
        inference.run_inference(preset="gemma4_2b", prompt_len=0)
    with pytest.raises(ValueError, match="decode_len"):
        inference.run_inference(preset="gemma4_2b", decode_len=0)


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
    empty_cache = inference.allocate_empty_cache(model, 1, max_len)
    tok, cache = prefill_fn(keras.ops.convert_to_tensor(prompt_np), empty_cache)
    generated = [int(np.asarray(tok)[0, 0])]
    for step in range(decode_len - 1):
        pos = keras.ops.convert_to_tensor(prompt_len + step, dtype="int32")
        tok, cache = decode_fn(tok, cache, pos)
        generated.append(int(np.asarray(tok)[0, 0]))

    assert generated == expected_tokens
