import os
import platform
import subprocess
import sys
import tomllib
from collections.abc import Callable
from importlib import import_module
from importlib import metadata
from pathlib import Path

from keras_benchmarks import __version__

# `keras.distribution` strategies the harness knows how to set up.
SUPPORTED_DISTRIBUTIONS = ("data_parallel",)


class RunConfigError(ValueError):
    """A run setting the backend or its devices cannot meet."""


def get_package_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _is_this_project(root: Path) -> bool:
    try:
        with (root / "pyproject.toml").open("rb") as f:
            return tomllib.load(f).get("project", {}).get("name") == (
                "keras-benchmarks"
            )
    except (OSError, ValueError):
        return False


def get_benchmarks_version() -> str:
    package_dir = Path(__file__).resolve().parent
    try:
        # An installed copy can sit inside a git checkout, of this project
        # or another, so only trust git for the checkout's own source.
        toplevel = Path(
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
    return get_package_version("keras-benchmarks") or __version__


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


def format_topology(mesh_shape: tuple[int, ...]) -> str:
    """Join a device mesh shape with "x", padded to at least two axes."""
    dims = (1,) * (2 - len(mesh_shape)) + tuple(mesh_shape)
    return "x".join(str(d) for d in dims)


class BackendAdapter:
    """Base adapter for backend-specific metadata, sync, and memory."""

    # Canonical Keras backend name (e.g., "jax", "mlx").
    name: str = ""
    # Official PyPI package name for the backend framework.
    distribution_name: str | None = None
    # Other PyPI distribution names providing the same backend.
    alternate_distribution_names: tuple[str, ...] = ()
    # Importable module exposing `__version__` when package metadata is absent.
    module_name: str | None = None
    # PyPI package name for Keras pluggable backends (e.g., "keras-mlx").
    plugin_name: str | None = None
    # Whether the backend supports compiled execution mode.
    supports_compile: bool = False
    # Names from SUPPORTED_DISTRIBUTIONS the backend can run.
    supported_distributions: tuple[str, ...] = ()

    def __init__(
        self,
        name: str | None = None,
        distribution_name: str | None = None,
        alternate_distribution_names: tuple[str, ...] | None = None,
        module_name: str | None = None,
        plugin_name: str | None = None,
    ) -> None:
        if name is not None:
            self.name = name
        if distribution_name is not None:
            self.distribution_name = distribution_name
        elif self.distribution_name is None and self.name:
            self.distribution_name = self.name
        if alternate_distribution_names is not None:
            self.alternate_distribution_names = alternate_distribution_names
        if module_name is not None:
            self.module_name = module_name
        elif self.module_name is None and self.name:
            self.module_name = self.name
        if plugin_name is not None:
            self.plugin_name = plugin_name

    def get_backend_version(self) -> str:
        dist_names = (
            (self.distribution_name, *self.alternate_distribution_names)
            if self.distribution_name
            else self.alternate_distribution_names
        )
        for dist_name in dist_names:
            version = get_package_version(dist_name)
            if version:
                return version
        if self.module_name:
            try:
                module = import_module(self.module_name)
                version = getattr(module, "__version__", None)
                if version:
                    return str(version)
            except Exception:
                pass
        return "unknown"

    def get_plugin_version(self) -> str | None:
        if self.plugin_name is None:
            return None
        return get_package_version(self.plugin_name)

    def get_hardware_metadata(self) -> dict[str, object] | None:
        return None

    def sync(self, output: object = None) -> None:
        return None

    def launch(self, output: object) -> None:
        """Start computing `output` on backends that only run on demand."""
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

    def check_distribution(self, distribution: str) -> None:
        if distribution not in SUPPORTED_DISTRIBUTIONS:
            raise RunConfigError(
                f"Unsupported distribution '{distribution}'. "
                f"Choose from: {', '.join(SUPPORTED_DISTRIBUTIONS)}."
            )
        if distribution not in self.supported_distributions:
            raise RunConfigError(
                f"distribution='{distribution}' is not supported yet for "
                f"backend '{self.name}'."
            )

    def make_distribution(
        self, distribution: str, num_devices: int | None = None
    ) -> object:
        """Return the `keras.distribution` to set before building the model.

        Uses the first `num_devices` devices from
        `keras.distribution.list_devices()`, or all of them when it is None.
        """
        self.check_distribution(distribution)
        import keras

        # Keras 3.10 is the first release with `DeviceMesh.backend_mesh`.
        if not hasattr(keras.distribution.DeviceMesh, "backend_mesh"):
            raise RunConfigError(
                f"distribution='{distribution}' needs keras 3.10 or newer. "
                f"Found keras {keras.__version__}."
            )
        try:
            devices = keras.distribution.list_devices()
        except Exception as exc:
            raise RunConfigError(
                f"Backend '{self.name}' could not list its devices. "
                f"Received: {exc}"
            ) from exc
        if num_devices is None:
            num_devices = len(devices)
        if not 1 <= num_devices <= len(devices):
            raise RunConfigError(
                f"Backend '{self.name}' lists {len(devices)} devices. "
                f"Received: num_devices={num_devices}"
            )
        return keras.distribution.DataParallel(devices=devices[:num_devices])

    def distribute_input(self, distribution: object, x: object) -> object:
        """Place the global batch `x` with the distribution's data layout."""
        import keras

        layout = distribution.get_data_layout(x.shape)
        return keras.distribution.distribute_tensor(x, layout)

    def get_distribution_metadata(
        self, distribution: object
    ) -> dict[str, object]:
        """Describe the devices in the distribution's device mesh."""
        mesh = distribution.device_mesh
        # Keras names devices "<type>:<id>", for example "gpu:0".
        accelerator = str(mesh.devices.flat[0]).split(":")[0].upper()
        return {
            "accelerator": accelerator,
            "device_name": (
                _get_cpu_name() if accelerator == "CPU" else accelerator
            ),
            "num_chips": int(mesh.devices.size),
            "topology": format_topology(mesh.shape),
        }

    def get_distribution_peak_memory_gb(
        self, distribution: object
    ) -> float | None:
        return None


class JaxAdapter(BackendAdapter):
    """Backend adapter for JAX."""

    name = "jax"
    distribution_name = "jax"
    supports_compile = True
    supported_distributions = SUPPORTED_DISTRIBUTIONS

    @staticmethod
    def _device() -> object | None:
        import jax

        jnp = getattr(jax, "numpy", None)
        if jnp is not None:
            devices = jnp.zeros((), dtype="float32").devices()
            return next(iter(devices), None)
        default_dev = getattr(
            getattr(jax, "config", None), "jax_default_device", None
        )
        if isinstance(default_dev, str):
            devices = jax.devices(default_dev)
            return devices[0] if devices else None
        if default_dev is not None:
            return default_dev
        devices = jax.devices()
        return devices[0] if devices else None

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            device = self._device()
            if device is not None:
                plat = device.platform
                kind = getattr(device, "device_kind", plat)
                # The workload runs on the active device only.
                if plat == "tpu":
                    return {
                        "accelerator": "TPU",
                        "device_name": str(kind),
                        "num_chips": 1,
                        "topology": "1x1",
                    }
                if plat == "gpu":
                    return {
                        "accelerator": "GPU",
                        "device_name": str(kind),
                        "num_chips": 1,
                        "topology": "1x1",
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
            device = self._device()
            if device is not None and getattr(device, "platform", None) in (
                "gpu",
                "tpu",
            ):
                stats = device.memory_stats()
                if stats and "peak_bytes_in_use" in stats:
                    return round(stats["peak_bytes_in_use"] / (1024**3), 4)
        except Exception:
            pass
        return None

    @staticmethod
    def _device_kind(distribution: object) -> str:
        devices = distribution.device_mesh.backend_mesh.devices.flat
        kinds = sorted(
            {str(getattr(d, "device_kind", d.platform)) for d in devices}
        )
        if len(kinds) > 1:
            raise RunConfigError(
                "The mesh mixes device kinds. Run on one kind, for example "
                "with --num-devices or CUDA_VISIBLE_DEVICES. Received: "
                f"{', '.join(kinds)}"
            )
        return kinds[0]

    def make_distribution(
        self, distribution: str, num_devices: int | None = None
    ) -> object:
        dist = super().make_distribution(distribution, num_devices)
        self._device_kind(dist)
        return dist

    def get_distribution_metadata(
        self, distribution: object
    ) -> dict[str, object]:
        metadata = super().get_distribution_metadata(distribution)
        device_kind = self._device_kind(distribution)
        if metadata["accelerator"] in ("GPU", "TPU"):
            metadata["device_name"] = device_kind
        return metadata

    def get_distribution_peak_memory_gb(
        self, distribution: object
    ) -> float | None:
        """Return the highest peak of any device in the mesh, not the sum.

        That is what one device needs, the same as a single-device run reports.
        Returns None if any device has no stats. JAX cannot reset the peak, so
        it can come from an earlier run in the same process.
        """
        peaks = []
        try:
            for device in distribution.device_mesh.backend_mesh.devices.flat:
                stats = device.memory_stats()
                if not stats or "peak_bytes_in_use" not in stats:
                    return None
                peaks.append(stats["peak_bytes_in_use"])
        except Exception:
            return None
        return round(max(peaks) / (1024**3), 4)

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
    # Other PyPI names that provide the `tensorflow` module.
    alternate_distribution_names = (
        "tensorflow-cpu",
        "tensorflow-macos",
        "tf-nightly",
    )

    @staticmethod
    def _active_gpu(tf: object) -> tuple[object, str] | None:
        if hasattr(tf.config, "list_logical_devices"):
            if not tf.config.list_logical_devices("GPU"):
                return None
        if hasattr(tf.config, "get_visible_devices"):
            gpus = tf.config.get_visible_devices("GPU")
        else:
            gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            return None

        index = 0
        if hasattr(tf, "zeros"):
            placed = str(tf.zeros((), dtype="float32").device).upper()
            _, sep, tail = placed.rpartition("DEVICE:")
            if not sep:
                return None
            dev_type, _, raw_idx = tail.partition(":")
            if dev_type != "GPU" or not raw_idx.isdigit():
                return None
            index = int(raw_idx)

        get_logical_cfg = getattr(
            tf.config, "get_logical_device_configuration", None
        )
        logical_start = 0
        for gpu in gpus:
            configs = get_logical_cfg(gpu) if get_logical_cfg else None
            num_logical = len(configs) if configs else 1
            if index < logical_start + num_logical:
                return gpu, f"GPU:{index}"
            logical_start += num_logical
        return None

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import tensorflow as tf

            active = self._active_gpu(tf)
            if active is not None:
                gpu, _ = active
                device_name = gpu.name
                try:
                    details = tf.config.experimental.get_device_details(gpu)
                    if isinstance(details, dict):
                        device_name = details.get("device_name") or device_name
                except Exception:
                    pass
                return {
                    "accelerator": "GPU",
                    "device_name": str(device_name),
                    "num_chips": 1,
                    "topology": "1x1",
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

            active = self._active_gpu(tf)
            if active is not None:
                _, logical_name = active
                info = tf.config.experimental.get_memory_info(logical_name)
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

    @staticmethod
    def _device(output: object = None) -> object:
        import torch

        if isinstance(output, torch.Tensor):
            return output.device
        try:
            import keras

            on_torch = keras.config.backend() == "torch"
        except (ImportError, RuntimeError, ValueError):
            # Keras could not load its configured backend.
            on_torch = False
        if on_torch:
            # Where Keras puts new tensors, after KERAS_TORCH_DEVICE and any
            # `keras.device()` scope.
            return keras.ops.zeros(()).device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import torch

            device = self._device()
            if device.type == "cuda":
                index = device.index
                if index is None:
                    index = torch.cuda.current_device()
                return {
                    "accelerator": "GPU",
                    "device_name": torch.cuda.get_device_name(index),
                    "num_chips": 1,
                    "topology": "1x1",
                }
            if device.type == "mps":
                return {
                    "accelerator": "GPU",
                    "device_name": _get_cpu_name(),
                    "num_chips": 1,
                    "topology": "1x1",
                }
        except Exception:
            pass
        return None

    def sync(self, output: object = None) -> None:
        import torch

        device = self._device(output)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def get_device_peak_memory_gb(self) -> float | None:
        try:
            import torch

            device = self._device()
            if device.type == "cuda":
                peak_bytes = torch.cuda.max_memory_allocated(device)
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
    module_name = "mlx.core"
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
                    "accelerator": "GPU",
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

    def launch(self, output: object) -> None:
        import mlx.core as mx

        # MLX is lazy, so a step output dropped unevaluated never runs.
        mx.async_eval(output)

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
    BackendAdapter(
        name="openvino",
        alternate_distribution_names=("openvino-nightly",),
        plugin_name="keras-openvino",
    ),
    BackendAdapter(
        name="paddle",
        distribution_name="paddlepaddle",
        alternate_distribution_names=("paddlepaddle-gpu",),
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


def launch_backend(backend: str, output: object) -> None:
    get_backend_adapter(backend).launch(output)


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


def check_distribution(backend: str, distribution: str) -> None:
    get_backend_adapter(backend).check_distribution(distribution)


def make_distribution(
    backend: str, distribution: str, num_devices: int | None = None
) -> object:
    return get_backend_adapter(backend).make_distribution(
        distribution, num_devices
    )


def distribute_input(backend: str, distribution: object, x: object) -> object:
    return get_backend_adapter(backend).distribute_input(distribution, x)


def get_distribution_metadata(
    backend: str, distribution: object
) -> dict[str, object]:
    return get_backend_adapter(backend).get_distribution_metadata(distribution)


def get_distribution_peak_memory_gb(
    backend: str, distribution: object
) -> float | None:
    return get_backend_adapter(backend).get_distribution_peak_memory_gb(
        distribution
    )
