from collections.abc import Callable

from keras_benchmarks.backends import base


class TensorFlowAdapter(base.BackendAdapter):
    """Backend adapter for TensorFlow."""

    name = "tensorflow"
    distribution_name = "tensorflow"
    supports_compile = True
    supports_causal_lm_compile = True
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

        raw_prefill, raw_decode = base._make_raw_causal_lm_steps(model)
        return (
            tf.function(raw_prefill, jit_compile=False),
            tf.function(raw_decode, jit_compile=False),
        )
