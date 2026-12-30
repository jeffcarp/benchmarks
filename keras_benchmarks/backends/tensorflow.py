from collections.abc import Callable

from keras_benchmarks.backends import base


class TensorFlowAdapter(base.BackendAdapter):
    """Backend adapter for TensorFlow."""

    name = "tensorflow"
    distribution_name = "tensorflow"
    supports_compile = True
    # Other PyPI names that provide the `tensorflow` module.
    alternate_distribution_names = (
        "tensorflow-cpu",
        "tensorflow-macos",
        "tensorflow-tpu",
        "tf-nightly",
    )

    @staticmethod
    def _active_device(
        tf: object, device_type: str
    ) -> tuple[object, str] | None:
        if hasattr(tf.config, "list_logical_devices"):
            if not tf.config.list_logical_devices(device_type):
                return None
        if hasattr(tf.config, "get_visible_devices"):
            devices = tf.config.get_visible_devices(device_type)
        else:
            devices = tf.config.list_physical_devices(device_type)
        if not devices:
            return None

        index = 0
        if hasattr(tf, "zeros"):
            placed = str(tf.zeros((), dtype="float32").device).upper()
            _, sep, tail = placed.rpartition("DEVICE:")
            if not sep:
                return None
            dev_type, _, raw_idx = tail.partition(":")
            if dev_type != device_type or not raw_idx.isdigit():
                return None
            index = int(raw_idx)

        get_logical_cfg = getattr(
            tf.config, "get_logical_device_configuration", None
        )
        logical_start = 0
        for device in devices:
            configs = get_logical_cfg(device) if get_logical_cfg else None
            num_logical = len(configs) if configs else 1
            if index < logical_start + num_logical:
                return device, f"{device_type}:{index}"
            logical_start += num_logical
        return None

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import tensorflow as tf

            for device_type in ("TPU", "GPU"):
                active = self._active_device(tf, device_type)
                if active is None:
                    continue
                device, _ = active
                device_name = device.name
                try:
                    details = tf.config.experimental.get_device_details(device)
                    if isinstance(details, dict):
                        device_name = details.get("device_name") or device_name
                except Exception:
                    pass
                return {
                    "accelerator": device_type,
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

            for device_type in ("TPU", "GPU"):
                active = self._active_device(tf, device_type)
                if active is None:
                    continue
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

        jit_compile = False
        try:
            jit_compile = self._active_device(tf, "TPU") is not None
        except Exception:
            pass
        return tf.function(
            lambda x: model(x, training=False),
            jit_compile=jit_compile,
        )
