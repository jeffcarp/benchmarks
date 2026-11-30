import keras_benchmarks.backend_utils as backend_utils


def test_host_metadata_helpers() -> None:
    assert backend_utils.get_host_ram_gb() > 0.0
    assert len(backend_utils.get_host_os()) > 0
    assert backend_utils.get_package_version("pytest") is not None


def test_backend_version_helpers(monkeypatch) -> None:
    versions = {"paddlepaddle": "3.0.0", "keras-mlx": "0.1.0"}
    monkeypatch.setattr(
        backend_utils,
        "get_package_version",
        lambda pkg: versions.get(pkg),
    )
    assert backend_utils.get_backend_version("paddle") == "3.0.0"
    assert backend_utils.get_backend_version("jax") == "unknown"
    assert backend_utils.get_backend_plugin_version("mlx") == "0.1.0"
    assert backend_utils.get_backend_plugin_version("jax") is None


def test_hardware_metadata_cpu_fields() -> None:
    hw = backend_utils.get_hardware_metadata("numpy")
    assert hw["accelerator"] == "CPU"
    assert hw["num_chips"] == 1
    assert hw["topology"] == "1x1"
    assert isinstance(hw["device_name"], str)


def test_device_peak_memory_positive() -> None:
    assert backend_utils.get_device_peak_memory_gb("numpy") > 0.0
