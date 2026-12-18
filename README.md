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
  --compile-mode compiled \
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

## Multi-device runs

Pass `--distribution data_parallel` to replicate the model on several devices with `keras.distribution.DataParallel` and split each batch across them. `--batch-size` is the global batch and must divide evenly by the device count. `--num-devices` uses the first N devices (the default is all of them):

```bash
uv run --no-sync keras-benchmarks \
  --backend jax \
  --model resnet50 \
  --distribution data_parallel \
  --num-devices 4 \
  --batch-size 128 \
  --source community
```

`num_chips` and `topology` in the result come from the device mesh, so this run reports `4` and `1x4`. Only the JAX backend supports `--distribution` so far, and it needs Keras 3.10 or newer.

To try it on a machine without several accelerators, give JAX four virtual CPU devices:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  uv run --no-sync keras-benchmarks --backend jax --model mlp \
  --distribution data_parallel --results-dir /tmp/keras-benchmarks
```

If `JAX_NUM_CPU_DEVICES` is set, newer JAX releases use it in place of the XLA flag. Virtual devices share one CPU, so these results are only for testing the harness. The run prints a warning, and the result should not be submitted.

Device peak memory is the highest peak of any device in the mesh. JAX cannot reset it, so calling `run_inference()` several times in one Python process can report the peak of an earlier run. Each CLI run starts a fresh process and is not affected.
