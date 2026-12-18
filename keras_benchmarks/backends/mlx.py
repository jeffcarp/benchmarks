import platform
from collections.abc import Callable

from keras_benchmarks.backends import base


class MlxAdapter(base.BackendAdapter):
    """Backend adapter for MLX."""

    name = "mlx"
    distribution_name = "mlx"
    module_name = "mlx.core"
    plugin_name = "keras-mlx"
    supports_compile = True
    supports_causal_lm_compile = True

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
                    "device_name": base.get_cpu_name(),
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

        raw_prefill, raw_decode = base._make_raw_causal_lm_steps(model)
        return mx.compile(raw_prefill), mx.compile(raw_decode)
