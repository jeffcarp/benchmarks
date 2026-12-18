import argparse
import os
import subprocess
import sys

from keras_benchmarks import backend_utils
from keras_benchmarks.workloads import inference

SUPPORTED_BACKENDS = (
    "jax",
    "tensorflow",
    "torch",
    "mlx",
    "openvino",
    "paddle",
    "numpy",
)
SUPPORTED_WORKLOADS = ("inference",)


def run_benchmark_subprocess(
    workload: str,
    backend: str,
    model: str | None,
    compile_mode: str,
    precision: str,
    batch_size: int | None,
    num_warmup_runs: int,
    num_repeats: int,
    source: str,
    results_dir: str,
    steps_per_repeat: int | None = None,
    min_repeat_ms: float = 200.0,
    distribution: str | None = None,
    num_devices: int | None = None,
    preset: str | None = None,
    prompt_len: int | None = None,
    decode_len: int | None = None,
) -> None:
    if workload not in SUPPORTED_WORKLOADS:
        raise ValueError(
            f"Unsupported workload '{workload}'. "
            f"Choose from: {', '.join(SUPPORTED_WORKLOADS)}."
        )
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend '{backend}'. "
            f"Choose from: {', '.join(SUPPORTED_BACKENDS)}."
        )
    if preset is not None and model is not None:
        raise ValueError("Cannot specify both model and preset.")
    if preset is not None and distribution is not None:
        raise ValueError("distribution is not supported yet with preset.")

    env = os.environ.copy()
    env["KERAS_BACKEND"] = backend

    cmd = [
        sys.executable,
        "-m",
        f"keras_benchmarks.workloads.{workload}",
    ]
    if preset is not None:
        cmd += ["--preset", preset]
        if prompt_len is not None:
            cmd += ["--prompt-len", str(prompt_len)]
        if decode_len is not None:
            cmd += ["--decode-len", str(decode_len)]
    else:
        cmd += ["--model", model or "mlp"]
    cmd += [
        "--compile-mode",
        compile_mode,
        "--precision",
        precision,
    ]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    cmd += [
        "--num-warmup-runs",
        str(num_warmup_runs),
        "--num-repeats",
        str(num_repeats),
        "--min-repeat-ms",
        str(min_repeat_ms),
        "--source",
        source,
        "--results-dir",
        results_dir,
    ]
    if steps_per_repeat is not None:
        cmd += ["--steps-per-repeat", str(steps_per_repeat)]
    if distribution is not None:
        cmd += ["--distribution", distribution]
    if num_devices is not None:
        cmd += ["--num-devices", str(num_devices)]
    subprocess.run(cmd, env=env, check=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Keras benchmarks in fresh per-config subprocesses."
    )
    parser.add_argument(
        "--workload",
        default="inference",
        choices=SUPPORTED_WORKLOADS,
        help="Benchmark workload module to run (default: inference).",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("KERAS_BACKEND", "jax"),
        help=(
            "Keras backend or comma-separated list of backends "
            "(default: $KERAS_BACKEND or jax)."
        ),
    )
    inference.add_inference_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    if not backends:
        parser.error("At least one backend must be specified.")
    unsupported = [b for b in backends if b not in SUPPORTED_BACKENDS]
    if unsupported:
        parser.error(
            f"Unsupported backend '{unsupported[0]}'. "
            f"Choose from: {', '.join(SUPPORTED_BACKENDS)}."
        )
    if args.num_devices is not None and args.distribution is None:
        parser.error("--num-devices needs --distribution.")
    if args.preset is not None and args.model is not None:
        parser.error("Cannot specify both --model and --preset.")
    if args.preset is not None and args.distribution is not None:
        parser.error("--distribution is not supported yet with --preset.")
    if args.preset is not None and args.compile_mode is None:
        parser.error("--compile-mode is required with --preset.")

    failed_backends: list[str] = []
    for backend in backends:
        can_compile = (
            backend_utils.supports_step_compile(backend)
            if args.preset is not None
            else backend_utils.supports_compile(backend)
        )
        compile_mode = args.compile_mode
        if compile_mode is None:
            compile_mode = "compiled" if can_compile else "eager"
        elif compile_mode == "compiled" and not can_compile:
            target = (
                f"CausalLM on backend '{backend}'"
                if args.preset is not None
                else f"backend '{backend}'"
            )
            print(
                f"compile_mode='compiled' is not supported for {target}.",
                file=sys.stderr,
            )
            failed_backends.append(backend)
            continue
        if args.distribution is not None:
            try:
                backend_utils.check_distribution(backend, args.distribution)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                failed_backends.append(backend)
                continue
        try:
            run_benchmark_subprocess(
                workload=args.workload,
                backend=backend,
                model=args.model,
                compile_mode=compile_mode,
                precision=args.precision,
                batch_size=args.batch_size,
                num_warmup_runs=args.num_warmup_runs,
                num_repeats=args.num_repeats,
                steps_per_repeat=args.steps_per_repeat,
                min_repeat_ms=args.min_repeat_ms,
                source=args.source,
                results_dir=args.results_dir,
                distribution=args.distribution,
                num_devices=args.num_devices,
                preset=args.preset,
                prompt_len=args.prompt_len,
                decode_len=args.decode_len,
            )
        except subprocess.CalledProcessError as exc:
            print(
                f"Benchmark failed for backend '{backend}' "
                f"(exit code {exc.returncode}).",
                file=sys.stderr,
            )
            failed_backends.append(backend)
    return 1 if failed_backends else 0


if __name__ == "__main__":
    raise SystemExit(main())
