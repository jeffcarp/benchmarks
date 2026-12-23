from collections.abc import Callable

from keras_benchmarks.backends import base


class OpenVINOAdapter(base.BackendAdapter):
    """Backend adapter for OpenVINO."""

    name = "openvino"
    distribution_name = "openvino"
    alternate_distribution_names = ("openvino-nightly",)
    plugin_name = "keras-openvino"
    supports_compile = True

    def get_hardware_metadata(self) -> dict[str, object] | None:
        try:
            import openvino as ov

            device = "CPU"
            try:
                from keras_openvino.src.utils import get_device

                device = str(get_device())
            except Exception:
                pass

            kind = device.split(".", 1)[0].split(":", 1)[0].upper()
            accelerator = kind if kind in ("CPU", "GPU", "NPU") else "CPU"
            device_name = ""
            try:
                device_name = str(
                    ov.Core().get_property(device, "FULL_DEVICE_NAME")
                ).strip()
            except Exception:
                pass
            if not device_name:
                device_name = (
                    base.get_cpu_name() if accelerator == "CPU" else accelerator
                )
            return {
                "accelerator": accelerator,
                "device_name": device_name,
                "num_chips": 1,
                "topology": "1x1",
            }
        except Exception:
            return None

    def sync(self, output: object = None) -> None:
        if output is None:
            return
        if isinstance(output, dict):
            for item in output.values():
                self.sync(item)
            return
        if isinstance(output, (tuple, list)):
            for item in output:
                self.sync(item)
            return
        if not hasattr(output, "output"):
            return

        from keras_openvino.src.ops.core import OpenVINOKerasTensor
        from keras_openvino.src.ops.core import convert_to_numpy
        from keras_openvino.src.ops.core import make_constant

        if isinstance(output, OpenVINOKerasTensor) and (
            output.output.get_node().get_type_name() != "Constant"
        ):
            output.output = make_constant(
                convert_to_numpy(output), output.output.get_element_type()
            )

    def launch(self, output: object) -> None:
        # Symbolic OpenVINOKerasTensor outputs only run when materialized.
        self.sync(output)

    def make_compiled_inference_step(
        self, model: object
    ) -> Callable[[object], object]:
        predict_step = model.predict_step
        return lambda x: predict_step((x,))
