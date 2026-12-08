import os
import platform
import subprocess
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path


def get_package_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def get_benchmarks_version() -> str:
    repo_root = Path(__file__).resolve().parent.parent
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        sha = output.strip()
        if sha:
            try:
                dirty_output = subprocess.check_output(
                    ["git", "status", "--porcelain", "--untracked-files=no"],
                    cwd=repo_root,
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
    return get_package_version("keras-benchmarks") or "0.0.1"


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
        os_release = Path("/etc/os-release")
        if os_release.exists():
            for line in os_release.read_text(encoding="utf-8").splitlines():
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    return f"{system} {platform.release()}".strip()


def _get_cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            brand = output.strip()
            if brand:
                return brand
        except (OSError, subprocess.SubprocessError):
            pass

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "CPU"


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


class BackendAdapter:
    """Base adapter for backend-specific metadata, sync, and memory."""

    # Canonical Keras backend name (e.g., "jax", "mlx").
    name: str = ""
    # Official PyPI package name for the backend framework.
    distribution_name: str | None = None
    # PyPI package name for Keras pluggable backends (e.g., "keras-mlx").
    plugin_name: str | None = None
    # Whether the backend supports compiled execution mode.
    supports_compile: bool = False

    def __init__(
        self,
        name: str | None = None,
        distribution_name: str | None = None,
        plugin_name: str | None = None,
    ) -> None:
        if name is not None:
            self.name = name
        if distribution_name is not None:
            self.distribution_name = distribution_name
        elif self.distribution_name is None and self.name:
            self.distribution_name = self.name
        if plugin_name is not None:
            self.plugin_name = plugin_name

    def get_backend_version(self) -> str:
        dist_name = self.distribution_name or self.name
        return get_package_version(dist_name) or "unknown"

    def get_plugin_version(self) -> str | None:
        if self.plugin_name is None:
            return None
        return get_package_version(self.plugin_name)

    def get_hardware_metadata(self) -> dict[str, object] | None:
        return None

    def sync(self, output: object = None) -> None:
        return None

    def get_device_peak_memory_gb(self) -> float | None:
        return None

    def make_eager_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        return lambda x: model(x, training=False)

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        raise ValueError(
            f"compile_mode='compiled' is not supported for backend "
            f"'{self.name}'."
        )

    def make_inference_step(
        self, model: object, compile_mode: str
    ) -> Callable[[object], object]:
        if compile_mode not in ("eager", "compiled"):
            raise ValueError(
                f"Unsupported compile_mode '{compile_mode}'. "
                "Expected 'eager' or 'compiled'."
            )
        if compile_mode == "eager":
            return self.make_eager_inference_step(model)
        return self.make_compiled_inference_step(model)


class JaxAdapter(BackendAdapter):
    """Backend adapter for JAX."""

    name = "jax"
    distribution_name = "jax"
    supports_compile = True

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import jax

            devices = jax.devices()
            if devices:
                plat = devices[0].platform
                kind = getattr(devices[0], "device_kind", plat)
                if plat == "tpu":
                    return {
                        "accelerator": "TPU",
                        "device_name": str(kind),
                        "num_chips": len(devices),
                        "topology": f"{len(devices)}x1",
                    }
                if plat == "gpu":
                    return {
                        "accelerator": "GPU",
                        "device_name": str(kind),
                        "num_chips": len(devices),
                        "topology": f"{len(devices)}x1",
                    }
        except Exception:
            pass
        return None

    def sync(self, output: object = None) -> None:
        import jax

        if output is not None:
            jax.block_until_ready(output)

    def get_device_peak_memory_gb(self) -> float | None:
        try:
            import jax

            stats = jax.devices()[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                return round(stats["peak_bytes_in_use"] / (1024**3), 4)
        except Exception:
            pass
        return None

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        import jax

        trainable_vars = [v.value for v in model.trainable_variables]
        non_trainable_vars = [v.value for v in model.non_trainable_variables]

        @jax.jit
        def _jax_step(trainable_vars, non_trainable_vars, x):
            y, _ = model.stateless_call(
                trainable_vars,
                non_trainable_vars,
                x,
                training=False,
            )
            return y

        return lambda x: _jax_step(trainable_vars, non_trainable_vars, x)


class TensorFlowAdapter(BackendAdapter):
    """Backend adapter for TensorFlow."""

    name = "tensorflow"
    distribution_name = "tensorflow"
    supports_compile = True

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import tensorflow as tf

            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                device_name = gpus[0].name
                try:
                    details = tf.config.experimental.get_device_details(gpus[0])
                    if isinstance(details, dict):
                        device_name = details.get("device_name") or device_name
                except Exception:
                    pass
                return {
                    "accelerator": "GPU",
                    "device_name": str(device_name),
                    "num_chips": len(gpus),
                    "topology": f"{len(gpus)}x1",
                }
        except Exception:
            pass
        return None

    def sync(self, output: object = None) -> None:
        if output is not None:
            import tensorflow as tf

            tf.nest.map_structure(
                lambda x: x.numpy() if hasattr(x, "numpy") else x,
                output,
            )

    def get_device_peak_memory_gb(self) -> float | None:
        try:
            import tensorflow as tf

            if tf.config.list_physical_devices("GPU"):
                info = tf.config.experimental.get_memory_info("GPU:0")
                peak = info.get("peak") if isinstance(info, dict) else None
                if peak is not None:
                    return round(peak / (1024**3), 4)
        except Exception:
            pass
        return None

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        import tensorflow as tf

        return tf.function(
            lambda x: model(x, training=False),
            jit_compile=False,
        )


class TorchAdapter(BackendAdapter):
    """Backend adapter for PyTorch."""

    name = "torch"
    distribution_name = "torch"
    supports_compile = True

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import torch

            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                return {
                    "accelerator": "GPU",
                    "device_name": torch.cuda.get_device_name(0),
                    "num_chips": count,
                    "topology": f"{count}x1",
                }
            if hasattr(torch, "mps") and torch.mps.is_available():
                return {
                    "accelerator": "Apple Silicon",
                    "device_name": _get_cpu_name(),
                    "num_chips": 1,
                    "topology": "1x1",
                }
        except Exception:
            pass
        return None

    def sync(self, output: object = None) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.synchronize()

    def get_device_peak_memory_gb(self) -> float | None:
        try:
            import torch

            if torch.cuda.is_available():
                peak_bytes = torch.cuda.max_memory_allocated()
                return round(peak_bytes / (1024**3), 4)
        except Exception:
            pass
        return None

    def make_eager_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        import torch

        def _torch_eager(x: object) -> object:
            with torch.no_grad():
                return model(x, training=False)

        return _torch_eager

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        import torch

        compiled_model = torch.compile(model)

        def _torch_compiled(x: object) -> object:
            with torch.no_grad():
                return compiled_model(x, training=False)

        return _torch_compiled


class MlxAdapter(BackendAdapter):
    """Backend adapter for MLX."""

    name = "mlx"
    distribution_name = "mlx"
    plugin_name = "keras-mlx"
    supports_compile = True

    @staticmethod
    def _is_gpu_device(mx: object) -> bool:
        gpu_type = getattr(
            mx,
            "gpu",
            getattr(getattr(mx, "DeviceType", None), "gpu", None),
        )
        default_device = mx.default_device()
        return gpu_type is not None and default_device.type == gpu_type

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import mlx.core as mx

            if not self._is_gpu_device(mx):
                return None

            if platform.system() == "Darwin":
                return {
                    "accelerator": "Apple Silicon",
                    "device_name": _get_cpu_name(),
                    "num_chips": 1,
                    "topology": "1x1",
                }

            device_name = "GPU"
            if hasattr(mx, "device_info"):
                info = mx.device_info()
                if isinstance(info, dict):
                    device_name = str(
                        info.get("device_name")
                        or info.get("architecture")
                        or "GPU"
                    )
            return {
                "accelerator": "GPU",
                "device_name": device_name,
                "num_chips": 1,
                "topology": "1x1",
            }
        except Exception:
            return None

    def sync(self, output: object = None) -> None:
        import mlx.core as mx

        if output is not None:
            mx.eval(output)
        else:
            mx.synchronize()

    def get_device_peak_memory_gb(self) -> float | None:
        try:
            import mlx.core as mx

            if not self._is_gpu_device(mx):
                return None
            if hasattr(mx, "get_peak_memory"):
                return round(mx.get_peak_memory() / (1024**3), 4)
            if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
                return round(mx.metal.get_peak_memory() / (1024**3), 4)
        except Exception:
            pass
        return None

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        import mlx.core as mx

        return mx.compile(lambda x: model(x, training=False))


_BACKEND_ADAPTERS: dict[str, BackendAdapter] = {}


def register_backend_adapter(adapter: BackendAdapter) -> None:
    if not adapter.name:
        raise ValueError("BackendAdapter.name must be non-empty.")
    _BACKEND_ADAPTERS[adapter.name] = adapter


def get_backend_adapter(backend: str) -> BackendAdapter:
    return _BACKEND_ADAPTERS.get(backend) or BackendAdapter(name=backend)


for _adapter in (
    JaxAdapter(),
    TensorFlowAdapter(),
    TorchAdapter(),
    MlxAdapter(),
    BackendAdapter(name="openvino", plugin_name="keras-openvino"),
    BackendAdapter(
        name="paddle",
        distribution_name="paddlepaddle",
        plugin_name="keras-paddle",
    ),
    BackendAdapter(name="numpy"),
):
    register_backend_adapter(_adapter)


def get_backend_version(backend: str) -> str:
    return get_backend_adapter(backend).get_backend_version()


def get_backend_plugin_version(backend: str) -> str | None:
    return get_backend_adapter(backend).get_plugin_version()


def get_hardware_metadata(backend: str) -> dict[str, object]:
    metadata_dict = get_backend_adapter(backend).get_hardware_metadata()
    if metadata_dict is not None:
        return metadata_dict

    return {
        "accelerator": "CPU",
        "device_name": _get_cpu_name(),
        "num_chips": 1,
        "topology": "1x1",
    }


def sync_backend(backend: str, output: object = None) -> None:
    get_backend_adapter(backend).sync(output)


def get_device_peak_memory_gb(backend: str) -> float | None:
    return get_backend_adapter(backend).get_device_peak_memory_gb()


def supports_compile(backend: str) -> bool:
    return get_backend_adapter(backend).supports_compile


def make_inference_step(
    model: object,
    backend: str,
    compile_mode: str,
) -> Callable[[object], object]:
    return get_backend_adapter(backend).make_inference_step(model, compile_mode)
