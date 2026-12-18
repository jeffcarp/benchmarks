from collections.abc import Callable

from keras_benchmarks.backends import base


class JaxAdapter(base.BackendAdapter):
    """Backend adapter for JAX."""

    name = "jax"
    distribution_name = "jax"
    supports_compile = True
    supports_causal_lm_compile = True
    supported_distributions = base.SUPPORTED_DISTRIBUTIONS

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
            raise base.RunConfigError(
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
                if getattr(device, "platform", None) not in ("gpu", "tpu"):
                    return None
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
        raw_prefill, raw_decode = base._make_raw_causal_lm_steps(model)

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
