# Keras Benchmarks

Public, multi-backend end-to-end and layer benchmarks for [Keras](https://keras.io/).

> [!NOTE]
> This repository is currently being bootstrapped. See the design RFC at [keras-team/keras#24216](https://github.com/keras-team/keras/issues/24216) for details and discussion.

## Goals

1. **Demonstrate multi-backend Keras:** Run identical workloads across backends (`JAX`, `TensorFlow`, `PyTorch`, `MLX`, `OpenVINO`, `Paddle`, `NumPy`).
2. **Measure and improve Keras performance:** Track throughput (`ms_per_step`), time-to-first-token (TTFT), compile time, and peak device memory, and compare against non-Keras baselines.
3. **Improve end-to-end coverage:** Exercise real-world workflows (inference, fine-tuning, quantization, etc.) across accelerators (`TPU`, `GPU`, `CPU`, `Intel NPU`, `AMD ROCm`). Apple silicon GPU runs are reported as `GPU`.

## Quickstart

Create a virtual environment with [`uv`](https://docs.astral.sh/uv/) and install the package along with your target Keras backend (for example, `jax`, `tensorflow`, `torch`, or `keras-mlx`):

```bash
uv venv
uv pip install -e . jax
```

Run the MVP inference benchmark in a fresh per-config subprocess:

```bash
uv run --no-sync keras-benchmarks \
  --workload inference \
  --backend jax \
  --model mlp \
  --compile-mode compiled
```

`--source` labels who produced the result: `community` (default), `partner`, or `internal`.

Or run across multiple backends sequentially (each in its own subprocess):

```bash
uv run --no-sync keras-benchmarks --backend jax,numpy --model mlp
```

To benchmark a KerasHub `CausalLM` preset (prefill TTFT + autoregressive decode throughput, with `load_weights=False`), install `keras-hub` and pass `--preset`:

```bash
uv run --no-sync keras-benchmarks \
  --workload inference \
  --backend mlx \
  --preset gemma3_1b \
  --precision bfloat16 \
  --prompt-len 64 \
  --decode-len 64
```

`ms_per_step` is the time for a run of back-to-back steps divided by the step count, with the device synced at the end. It measures throughput per step, not the latency of a single step.

Per-run JSON results are written to `results/<YYYY-MM>/` using the filename format:

```text
results/<YYYY-MM>/{workload}-{backend}-{accelerator}-{topology}-{model}-{compile_mode}-{precision}-{run_id}.json
```

See [Submitting Benchmark Results](CONTRIBUTING.md#submitting-benchmark-results) for a step-by-step guide on running benchmarks and opening a PR.
