from keras_benchmarks.backends import base
from keras_benchmarks.backends import jax
from keras_benchmarks.backends import mlx
from keras_benchmarks.backends import tensorflow
from keras_benchmarks.backends import torch

_ADAPTERS: dict[str, base.BackendAdapter] = {
    "jax": jax.JaxAdapter(),
    "tensorflow": tensorflow.TensorFlowAdapter(),
    "torch": torch.TorchAdapter(),
    "mlx": mlx.MlxAdapter(),
    "openvino": base.BackendAdapter(
        name="openvino",
        alternate_distribution_names=("openvino-nightly",),
        plugin_name="keras-openvino",
    ),
    "paddle": base.BackendAdapter(
        name="paddle",
        distribution_name="paddlepaddle",
        alternate_distribution_names=("paddlepaddle-gpu",),
        plugin_name="keras-paddle",
    ),
    "numpy": base.BackendAdapter(name="numpy"),
}


def get_adapter(backend: str) -> base.BackendAdapter:
    return _ADAPTERS.get(backend) or base.BackendAdapter(name=backend)
