import importlib
import importlib.metadata
import pathlib
import platform
import subprocess
from collections.abc import Callable

# `keras.distribution` strategies the harness knows how to set up.
SUPPORTED_DISTRIBUTIONS = ("data_parallel",)


class RunConfigError(ValueError):
    """A run setting the backend or its devices cannot meet."""


def get_package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_cpu_name() -> str:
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

    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "CPU"


def format_topology(mesh_shape: tuple[int, ...]) -> str:
    """Join a device mesh shape with "x", padded to at least two axes."""
    dims = (1,) * (2 - len(mesh_shape)) + tuple(mesh_shape)
    return "x".join(str(d) for d in dims)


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
    # Whether the backend supports compiled execution for CausalLM steps.
    supports_causal_lm_compile: bool = False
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
                module = importlib.import_module(self.module_name)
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
            f"compile_mode='compiled' is not supported for CausalLM on "
            f"backend '{self.name}'."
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
                get_cpu_name() if accelerator == "CPU" else accelerator
            ),
            "num_chips": int(mesh.devices.size),
            "topology": format_topology(mesh.shape),
        }

    def get_distribution_peak_memory_gb(
        self, distribution: object
    ) -> float | None:
        return None
