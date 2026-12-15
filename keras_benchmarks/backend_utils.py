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


def _make_raw_causal_lm_steps(
    model: object,
) -> tuple[
    Callable[[object, object], object],
    Callable[[object, object, object], object],
]:
    import keras

    ops = keras.ops

    def _prefill(prompt_ids: object, cache: object) -> tuple[object, object]:
        logits, _, next_cache = model.call_with_cache(prompt_ids, cache, 0)
        next_token = ops.cast(ops.argmax(logits[:, -1:, :], axis=-1), "int32")
        return next_token, next_cache

    def _decode(
        token_ids: object,
        cache: object,
        cache_update_index: object,
    ) -> tuple[object, object]:
        logits, _, next_cache = model.call_with_cache(
            token_ids, cache, cache_update_index
        )
        next_token = ops.cast(ops.argmax(logits[:, -1:, :], axis=-1), "int32")
        return next_token, next_cache

    return _prefill, _decode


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

    def make_eager_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        return _make_raw_causal_lm_steps(model)

    def make_compiled_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        raise ValueError(
            f"compile_mode='compiled' is not supported for backend "
            f"'{self.name}'."
        )

    def make_causal_lm_steps(
        self, model: object, compile_mode: str
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        if compile_mode not in ("eager", "compiled"):
            raise ValueError(
                f"Unsupported compile_mode '{compile_mode}'. "
                "Expected 'eager' or 'compiled'."
            )
        if compile_mode == "eager":
            return self.make_eager_causal_lm_steps(model)
        return self.make_compiled_causal_lm_steps(model)


class JaxAdapter(BackendAdapter):
    """Backend adapter for JAX."""

    name = "jax"
    distribution_name = "jax"
    supports_compile = True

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

    def make_compiled_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        import jax

        import keras

        trainable_vars = [v.value for v in model.trainable_variables]
        non_trainable_vars = [v.value for v in model.non_trainable_variables]
        raw_prefill, raw_decode = _make_raw_causal_lm_steps(model)

        def _state_mapping(
            t_vars: list[object], nt_vars: list[object]
        ) -> list[tuple[object, object]]:
            return list(zip(model.trainable_variables, t_vars)) + list(
                zip(model.non_trainable_variables, nt_vars)
            )

        @jax.jit
        def _jax_prefill(t_vars, nt_vars, prompt_ids, cache):
            with keras.StatelessScope(
                state_mapping=_state_mapping(t_vars, nt_vars)
            ):
                return raw_prefill(prompt_ids, cache)

        @jax.jit
        def _jax_decode(t_vars, nt_vars, token_ids, cache, cache_update_index):
            with keras.StatelessScope(
                state_mapping=_state_mapping(t_vars, nt_vars)
            ):
                return raw_decode(token_ids, cache, cache_update_index)

        return (
            lambda prompt_ids, cache: _jax_prefill(
                trainable_vars, non_trainable_vars, prompt_ids, cache
            ),
            lambda token_ids, cache, cache_update_index: _jax_decode(
                trainable_vars,
                non_trainable_vars,
                token_ids,
                cache,
                cache_update_index,
            ),
        )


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

    def make_compiled_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        import tensorflow as tf

        raw_prefill, raw_decode = _make_raw_causal_lm_steps(model)
        return (
            tf.function(raw_prefill, jit_compile=False),
            tf.function(raw_decode, jit_compile=False),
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
        if (
            isinstance(output, (tuple, list))
            and output
            and isinstance(output[0], torch.Tensor)
        ):
            return output[0].device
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
            if device.type == "mps" and hasattr(
                torch.mps, "driver_allocated_memory"
            ):
                peak_bytes = torch.mps.driver_allocated_memory()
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

    def make_eager_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        import torch

        raw_prefill, raw_decode = _make_raw_causal_lm_steps(model)

        def _prefill(prompt_ids: object, cache: object) -> object:
            with torch.no_grad():
                return raw_prefill(prompt_ids, cache)

        def _decode(
            token_ids: object, cache: object, cache_update_index: object
        ) -> object:
            with torch.no_grad():
                return raw_decode(token_ids, cache, cache_update_index)

        return _prefill, _decode

    def make_compiled_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        import torch

        raw_prefill, raw_decode = _make_raw_causal_lm_steps(model)
        compiled_prefill = torch.compile(raw_prefill)
        compiled_decode = torch.compile(raw_decode)

        def _prefill(prompt_ids: object, cache: object) -> object:
            with torch.no_grad():
                return compiled_prefill(prompt_ids, cache)

        def _decode(
            token_ids: object, cache: object, cache_update_index: object
        ) -> object:
            with torch.no_grad():
                return compiled_decode(token_ids, cache, cache_update_index)

        return _prefill, _decode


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

    def make_compiled_causal_lm_steps(
        self, model: object
    ) -> tuple[
        Callable[[object, object], object],
        Callable[[object, object, object], object],
    ]:
        import mlx.core as mx

        raw_prefill, raw_decode = _make_raw_causal_lm_steps(model)
        return mx.compile(raw_prefill), mx.compile(raw_decode)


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


def make_causal_lm_steps(
    model: object,
    backend: str,
    compile_mode: str,
) -> tuple[
    Callable[[object, object], object],
    Callable[[object, object, object], object],
]:
    return get_backend_adapter(backend).make_causal_lm_steps(
        model, compile_mode
    )
