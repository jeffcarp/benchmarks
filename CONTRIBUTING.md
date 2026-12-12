# Contributing to Keras Benchmarks

Thank you for contributing benchmark runs and improvements to `keras-benchmarks`!

## Submitting Benchmark Results

Follow these steps to clone the repository, run a benchmark on your hardware, and open a pull request with your result file:

1. **Fork and clone the repository:**
   Fork [`keras-team/benchmarks`](https://github.com/keras-team/benchmarks) on GitHub, clone your fork locally, and add `upstream` so you can stay up to date:

   ```bash
   git clone https://github.com/<your-username>/benchmarks.git
   cd benchmarks
   git remote add upstream https://github.com/keras-team/benchmarks.git
   git checkout -b bench/<backend>-<model>
   ```

2. **Set up your Python environment:**
   Create a virtual environment and install the package with [`uv`](https://docs.astral.sh/uv/) (Python 3.11+ required):

   ```bash
   uv venv
   uv pip install -e .
   ```

   Install your target Keras backend into the virtual environment (for example, `jax`, `tensorflow`, `torch`, or `keras-mlx`):

   ```bash
   uv pip install jax
   ```

   For the MLX backend on Apple silicon, install Keras with its `mlx` extra (this pulls in `keras-mlx`):

   ```bash
   uv pip install "keras[mlx]"
   ```

3. **Run the benchmark:**
   Run the benchmark CLI (`--source` defaults to `community`). Each config runs
   in a fresh subprocess and writes a single JSON file under `results/<YYYY-MM>/`:

   ```bash
   uv run --no-sync keras-benchmarks \
     --workload inference \
     --backend jax \
     --model mlp \
     --compile-mode compiled
   ```

   To benchmark several devices, add `--distribution data_parallel` (JAX only for now). See [Multi-device runs](README.md#multi-device-runs).

4. **Verify your results:**
   Inspect the generated JSON file in `results/<YYYY-MM>/` to confirm hardware metadata and timings look accurate.

5. **Commit and open a pull request:**
   Stage your newly generated result file(s) (check `git status` first if you have extra local test runs), commit, push to your fork, and open a PR against `keras-team/benchmarks`:

   ```bash
   git add results/
   git commit -m "Add <backend> <model> inference benchmark results"
   git push -u origin bench/<backend>-<model>
   ```

   In your PR description, briefly summarize your hardware (`device_name`, device count, OS), backend version, and any relevant environment details.

## Development

If you are submitting code changes (new workloads, harness updates, or tests), install the `dev` extra and run the linter and tests before opening a PR:

```bash
uv pip install -e ".[dev]"
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync pytest
```
