import contextlib
import os
import pathlib
import platform
import subprocess
import sys
import tomllib
from collections.abc import Callable
from collections.abc import Iterator

import keras_benchmarks
from keras_benchmarks import backends
from keras_benchmarks.backends import base

SUPPORTED_DISTRIBUTIONS = base.SUPPORTED_DISTRIBUTIONS
RunConfigError = base.RunConfigError
format_topology = base.format_topology
get_package_version = base.get_package_version


def _is_this_project(root: pathlib.Path) -> bool:
    try:
        with (root / "pyproject.toml").open("rb") as f:
            return tomllib.load(f).get("project", {}).get("name") == (
                "keras-benchmarks"
            )
    except (OSError, ValueError):
        return False


def get_benchmarks_version() -> str:
    package_dir = pathlib.Path(__file__).resolve().parent
    try:
        # An installed copy can sit inside a git checkout, of this project
        # or another, so only trust git for the checkout's own source.
        toplevel = pathlib.Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=package_dir,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        if package_dir == toplevel / "keras_benchmarks" and _is_this_project(
            toplevel
        ):
            output = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=package_dir,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            sha = output.strip()
            if sha:
                try:
                    dirty_output = subprocess.check_output(
                        [
                            "git",
                            "status",
                            "--porcelain",
                            "--untracked-files=no",
                        ],
                        cwd=package_dir,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )
                    if dirty_output.strip():
                        return f"{sha}-dirty"
                except (OSError, subprocess.SubprocessError):
                    pass
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return (
        get_package_version("keras-benchmarks") or keras_benchmarks.__version__
    )


def get_host_ram_gb() -> float:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return round((page_size * phys_pages) / (1024**3), 2)
    except (AttributeError, OSError, ValueError):
        pass
    return 0.0


def get_host_os() -> str:
    system = platform.system()
    if system == "Darwin":
        mac_ver = platform.mac_ver()[0]
        return f"macOS {mac_ver}" if mac_ver else "macOS"
    if system == "Linux":
        os_release = pathlib.Path("/etc/os-release")
        if os_release.exists():
            for line in os_release.read_text(encoding="utf-8").splitlines():
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    return f"{system} {platform.release()}".strip()


def get_host_peak_memory_gb() -> float | None:
    # Lazily import resource because it is unavailable on Windows.
    try:
        import resource
    except ImportError:
        return None

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(max_rss / (1024**3), 4)
    return round((max_rss * 1024) / (1024**3), 4)


@contextlib.contextmanager
def dtype_policy_scope(precision: str) -> Iterator[None]:
    """Set the global Keras dtype policy and restore it on exit."""
    # Lazy import: importing keras initializes KERAS_BACKEND.
    import keras

    previous = keras.config.dtype_policy()
    try:
        keras.config.set_dtype_policy(precision)
    except ValueError as exc:
        raise RunConfigError(str(exc)) from exc
    try:
        yield
    finally:
        keras.config.set_dtype_policy(previous)


def get_backend_version(backend: str) -> str:
    return backends.get_adapter(backend).get_backend_version()


def get_backend_plugin_version(backend: str) -> str | None:
    return backends.get_adapter(backend).get_plugin_version()


def get_hardware_metadata(backend: str) -> dict[str, object]:
    metadata_dict = backends.get_adapter(backend).get_hardware_metadata()
    if metadata_dict is not None:
        return metadata_dict

    return {
        "accelerator": "CPU",
        "device_name": base.get_cpu_name(),
        "num_chips": 1,
        "topology": "1x1",
    }


def sync_backend(backend: str, output: object = None) -> None:
    backends.get_adapter(backend).sync(output)


def launch_backend(backend: str, output: object) -> None:
    backends.get_adapter(backend).launch(output)


def get_device_peak_memory_gb(backend: str) -> float | None:
    return backends.get_adapter(backend).get_device_peak_memory_gb()


def supports_compile(backend: str) -> bool:
    return backends.get_adapter(backend).supports_compile


def supports_step_compile(backend: str) -> bool:
    return backends.get_adapter(backend).supports_step_compile


def make_inference_step(
    model: object,
    backend: str,
    compile_mode: str,
) -> Callable[[object], object]:
    return backends.get_adapter(backend).make_inference_step(
        model, compile_mode
    )


def make_step(
    model: object,
    fn: Callable[..., object],
    backend: str,
    compile_mode: str,
    *,
    donate_argnums: tuple[int, ...] = (),
) -> Callable[..., object]:
    return backends.get_adapter(backend).make_step(
        model, fn, compile_mode, donate_argnums=donate_argnums
    )


def check_distribution(backend: str, distribution: str) -> None:
    backends.get_adapter(backend).check_distribution(distribution)


def make_distribution(
    backend: str, distribution: str, num_devices: int | None = None
) -> object:
    return backends.get_adapter(backend).make_distribution(
        distribution, num_devices
    )


def distribute_input(backend: str, distribution: object, x: object) -> object:
    return backends.get_adapter(backend).distribute_input(distribution, x)


def get_distribution_metadata(
    backend: str, distribution: object
) -> dict[str, object]:
    return backends.get_adapter(backend).get_distribution_metadata(distribution)


def get_distribution_peak_memory_gb(
    backend: str, distribution: object
) -> float | None:
    return backends.get_adapter(backend).get_distribution_peak_memory_gb(
        distribution
    )
