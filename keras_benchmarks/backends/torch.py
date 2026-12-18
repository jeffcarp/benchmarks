from collections.abc import Callable

from keras_benchmarks.backends import base


def _first_tensor_device(output: object, tensor_type: type) -> object | None:
    if isinstance(output, tensor_type):
        return output.device
    if isinstance(output, (tuple, list)):
        items = output
    elif isinstance(output, dict):
        items = output.values()
    else:
        return None
    for item in items:
        device = _first_tensor_device(item, tensor_type)
        if device is not None:
            return device
    return None


class TorchAdapter(base.BackendAdapter):
    """Backend adapter for PyTorch."""

    name = "torch"
    distribution_name = "torch"
    supports_compile = True
    supports_causal_lm_compile = True

    @staticmethod
    def _device(output: object = None) -> object:
        import torch

        device = _first_tensor_device(output, torch.Tensor)
        if device is not None:
            return device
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
                    "device_name": base.get_cpu_name(),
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
                # Reports current MPS pool size, so do not call empty_cache()
                # before reading it.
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

        raw_prefill, raw_decode = base._make_raw_causal_lm_steps(model)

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

        raw_prefill, raw_decode = base._make_raw_causal_lm_steps(model)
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
