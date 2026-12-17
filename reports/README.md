# Keras on Apple Silicon (M3 Pro, 36 GB): `keras-mlx` Multi-Backend Benchmarks

Local Apple Silicon benchmark comparison of **`keras-mlx`** against PyTorch (`mps` & `cpu`), JAX (`cpu`), TensorFlow (`cpu`), and NumPy (`cpu`) across KerasHub CausalLM inference (`gemma3_1b`, `qwen3_0.6b_en`, `gemma4_2b`) and classic vision/dense workloads (`resnet50`, `mlp`).

## Environment & Methodology
- **Hardware / OS**: Apple M3 Pro, 36 GB unified RAM, macOS 27.2.1
- **Stack**: Python 3.13.7 · `keras==3.16.0` · `keras-mlx==3.16.0` · `mlx==0.32.5` · `keras-hub==0.34.1` · `torch==2.15.0` · `jax==0.12.1` · `tensorflow==2.22.0` · `numpy==2.5.5`
- **LLM harness**: Lower-level KerasHub `call_with_cache` prefill + autoregressive decode runner on this branch (`load_weights=False`, `preprocessor=None`, `prompt_len=64`, `decode_len=64` for `gemma3_1b`/`qwen3_0.6b_en` and `decode_len=32` for `gemma4_2b`, 1 warmup + median of 3 repeats).
- **Unified memory accounting**: Metal GPU peak (`mx.get_peak_memory()` / `torch.mps.driver_allocated_memory()`) + host RSS peak (`ru_maxrss`).
- **Compiled Torch MPS (`*`) note**: Out of the box in Keras 3.16, `torch.compile` breaks/stalls on KerasHub LLMs (and KerasHub's `CausalLM.make_generate_function()` runs Torch in eager mode). To enable a true **compiled-vs-compiled** comparison on MPS (`torch.compile(..., backend="inductor", fullgraph=True)` with exact token parity verified against eager), we applied 3 surgical upstream TorchDynamo fixes to `keras.src.backend.torch.ops.core`:
  1. `full_from_python_number()`: replace `np.signbit(value)` with `math.copysign(1.0, value) < 0` (fixes Dynamo data-dependent branching graph breaks on every `0.0` literal).
  2. `convert_to_tensor()`: set `torch._dynamo.config.numpy_default_float = "float32"` and convert Dynamo `NumpyNdarrayVariable` (from `1 / np.sqrt(head_dim)` in `Gemma3Attention`) via `torch.as_tensor(x).to(dtype=dt, device=...)` without reading `.dtype`.
  3. `slice()`: when `shape` is static ints, use `torch.index_select` for dynamic `start_indices` dims instead of passing tensor `shape[dim]` to `torch.narrow()` (fixes `PendingUnbackedSymbolNotFound` in Gemma 3's sliding-window mask).

---

## 1. Gemma 3 1B (`gemma3_1b`, 1.0B params, `bfloat16`)

### Throughput vs. Latency (TPOT & TTFT) Pareto Frontier
![Gemma 3 1B Inference Pareto Frontier](gemma3_1b_pareto_frontier.png)

### Cold-Start Compile Time & Unified Memory Pareto Frontier
![Gemma 3 1B Compile Time & Memory Pareto Frontier](gemma3_1b_devex_pareto.png)

| Batch | Keras-MLX (GPU compiled) | Torch MPS (GPU compiled\*) | Torch MPS (GPU eager) | MLX vs. Compiled Torch MPS |
|---:|---|---|---|---|
| **1** | **49.5 tok/s** · 20.2 ms · **35.9 ms** TTFT · **1.68s** compile · **2.59 GB** | 44.9 tok/s · 22.3 ms · 56.3 ms TTFT · 116.8s compile · 4.80 GB | 9.6 tok/s · 104.5 ms · 109.2 ms TTFT · 3.57 GB | **+10% tok/s · 1.57× lower TTFT · 69× faster compile · 46% less RAM** |
| **2** | 75.0 tok/s · 26.7 ms · **64.2 ms** TTFT · **0.25s** compile · **2.66 GB** | **82.7 tok/s** · **24.2 ms** · 74.6 ms TTFT · 115.2s compile · 4.83 GB | 18.6 tok/s · 107.2 ms · 132.2 ms TTFT · 3.58 GB | Torch +10% tok/s · **MLX 1.16× lower TTFT · 465× faster compile** |
| **4** | 154.2 tok/s · 25.9 ms · **110.5 ms** TTFT · **0.24s** compile · **2.83 GB** | **157.3 tok/s** · **25.4 ms** · 121.2 ms TTFT · 142.4s compile · 5.04 GB | 37.5 tok/s · 106.6 ms · 187.1 ms TTFT · 3.60 GB | Effectively tied (~2%) · **MLX 587× faster compile · 44% less RAM** |
| **8** | **304.6 tok/s** · **26.3 ms** · **208.4 ms** TTFT · **0.35s** compile · **3.20 GB** | 300.7 tok/s · 26.6 ms · 211.7 ms TTFT · 140.8s compile · 5.11 GB | 72.8 tok/s · 110.0 ms · 291.2 ms TTFT · 3.63 GB | Effectively tied (+1.3%) · **MLX 406× faster compile · 37% less RAM** |
| **16** | **550.0 tok/s** · **29.1 ms** · 402.0 ms TTFT · **0.54s** compile · **3.74 GB** | 398.2 tok/s · 40.2 ms · **394.9 ms** TTFT · 142.1s compile · 5.20 GB | 128.7 tok/s · 124.3 ms · 523.4 ms TTFT · 3.73 GB | **MLX +38% peak tok/s · 261× faster compile · 28% less RAM** |

---

## 2. Qwen 3 0.6B (`qwen3_0.6b_en`, 596M params) — All 6 Backends
![Qwen 3 0.6B All-Backends Pareto Frontier](qwen3_0.6b_pareto_frontier.png)

- `bs=1` (`bf16`): `keras-mlx` compiled **74.1 tok/s** (`13.5 ms/tok`, `25.5 ms` TTFT, `0.21s` compile, `1.85 GB`) vs. Torch MPS compiled\* **69.7 tok/s** (`14.4 ms/tok`, `38.0 ms` TTFT, `125.1s` compile, `4.36 GB`) — **+6% tok/s, 1.49× lower TTFT, 592× faster compile, 58% less RAM**.
- `bs=4 / 8 / 16`: `keras-mlx` compiled **191.4 / 307.7 / 436.1 tok/s** vs. Torch MPS compiled\* **171.7 / 279.2 / 345.0 tok/s** (**+10% to +26% faster** across every batch size, scaling to **541.8 tok/s** at `bs=32`).

---

## 3. Classic Models (`resnet50`, `mlp`) & Interactive LLM Summary
![Apple M3 Pro Developer Experience Summary](mac_devex_summary.png)

- **ResNet50 (`float32`, `bs=32`)**: `keras-mlx` compiled **94.4 ms/step (`1.06s` compile)** beats Torch MPS compiled **103.6 ms/step (`14.93s` compile — 14× slower cold start)**, Torch MPS eager **373.4 ms**, and all CPU backends (**498–1304 ms**).
- **MLP (`float32`, `bs=32`)**: `keras-mlx` compiled **0.142 ms/step (`0.50s` compile)** beats Torch MPS compiled **0.236 ms/step (`1.75s` compile)** and all CPU backends (**0.40–0.77 ms**).

---

## 4. Larger Gemma GPU Scaling: Gemma 4 E2B (`gemma4_2b`, 5.0B total / 2.3B effective params)
![Gemma 4 E2B Inference Pareto Frontier](gemma4_2b_pareto_frontier.png)

---

## Actionable Engineering Notes
- **MLX `bs=1 → bs=2` latency step on Gemma 3 1B**: MLX jumps from `20.2 ms/tok` (`bs=1`) to `26.7 ms/tok` (`bs=2`) while compiled Torch MPS only moves `22.3 → 24.2 ms/tok` — worth profiling!
- **KerasHub `make_generate_function` hook**: `keras-mlx 3.16.0` doesn't yet implement KerasHub's pluggable-backend generate hook, so `model.generate()` runs eager (`23.6 tok/s` on Gemma 3 1B) while `mx.compile` around `call_with_cache` unlocks `49.5 tok/s` (**2.1×**).
- **Fused SDPA on Apple Silicon**: KerasHub's `running_on_gpu()` / `fused_attention_op_available()` currently check only CUDA/JAX, so both `keras-mlx` and Torch MPS run the manual `einsum` attention fallback on Mac — enabling `mx.fast.scaled_dot_product_attention` is a clean upside for longer contexts.
