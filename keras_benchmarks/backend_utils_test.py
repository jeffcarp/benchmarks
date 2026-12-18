import subprocess
import sys

import pytest

import keras_benchmarks
from keras_benchmarks import backend_utils


def test_host_metadata_helpers() -> None:
    assert backend_utils.get_host_ram_gb() > 0.0
    assert len(backend_utils.get_host_os()) > 0
    assert backend_utils.get_package_version("pytest") is not None


def test_hardware_metadata_cpu_fields() -> None:
    hw = backend_utils.get_hardware_metadata("numpy")
    assert hw["accelerator"] == "CPU"
    assert hw["num_chips"] == 1
    assert hw["topology"] == "1x1"
    assert isinstance(hw["device_name"], str)


def test_device_peak_memory_returns_none_for_cpu_backend() -> None:
    assert backend_utils.get_device_peak_memory_gb("numpy") is None


def test_host_peak_memory_positive() -> None:
    host_gb = backend_utils.get_host_peak_memory_gb()
    assert host_gb is not None
    assert host_gb > 0.0


def _write_pyproject(root, name: str) -> None:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\n', encoding="utf-8"
    )


def test_benchmarks_version_clean_and_dirty(monkeypatch, tmp_path) -> None:
    _write_pyproject(tmp_path, "keras-benchmarks")
    calls: list[list[str]] = []
    status_output = ""

    def fake_check_output(cmd, **_kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        if cmd[:2] == ["git", "rev-parse"]:
            return "abc1234\n"
        if cmd[:2] == ["git", "status"]:
            return status_output
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    source = tmp_path / "keras_benchmarks" / "backend_utils.py"
    monkeypatch.setattr(backend_utils, "__file__", str(source))
    assert backend_utils.get_benchmarks_version() == "abc1234"
    assert [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ] in calls

    calls.clear()
    status_output = " M keras_benchmarks/backend_utils.py\n"
    assert backend_utils.get_benchmarks_version() == "abc1234-dirty"
    assert [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ] in calls


@pytest.mark.parametrize("pyproject_name", ["other-project", None])
def test_benchmarks_version_ignores_git_of_another_project(
    monkeypatch, tmp_path, pyproject_name
) -> None:
    if pyproject_name is not None:
        _write_pyproject(tmp_path, pyproject_name)

    def fake_check_output(cmd, **_kwargs):
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: None)
    assert (
        backend_utils.get_benchmarks_version() == keras_benchmarks.__version__
    )


def test_benchmarks_version_ignores_git_for_an_installed_copy(
    monkeypatch, tmp_path
) -> None:
    _write_pyproject(tmp_path, "keras-benchmarks")
    # A wheel in a virtualenv inside a checkout of this project.
    installed = tmp_path / ".venv" / "keras_benchmarks" / "backend_utils.py"

    def fake_check_output(cmd, **_kwargs):
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return f"{tmp_path}\n"
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(backend_utils, "__file__", str(installed))
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"


def test_benchmarks_version_without_git(monkeypatch) -> None:
    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "check_output", no_git)
    monkeypatch.setattr(backend_utils, "get_package_version", lambda _: "1.2.3")
    assert backend_utils.get_benchmarks_version() == "1.2.3"


def test_missing_resource_module_returns_none(monkeypatch) -> None:
    assert not hasattr(backend_utils, "resource")
    monkeypatch.setitem(sys.modules, "resource", None)
    assert backend_utils.get_host_peak_memory_gb() is None
