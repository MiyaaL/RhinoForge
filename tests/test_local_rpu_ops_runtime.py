"""Repository runtime selection, without importing Torch or using an RPU."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
ASSET = "rhinoOpLib_rhinoforge_v1.0.0.ref"
HEADERS = (
    "rhino_launch_def.h", "rhino_launch_features.h", "rhino_launch_program.h",
    "rhino_launch_kernel.h", "rhino_launch_buffer.h", "rhino_launch_queue.h", "version.h",
)
RUNTIME_KEYS = (
    "RPU_OPS_ROOT", "RPU_KERNEL_LIB_PATH", "RHINO_LAUNCH_LIB_DIR", "RPU_OPS_LIBRARY",
    "RPU_SOURCE_OPS", "RPU_QWEN35_LANG_SOURCE_OPS", "PYTHONPATH", "TMPDIR",
    "MPLCONFIGDIR", "TORCH_PROFILE_DIR", "HW_PERF_DIR", "FLOW_NOISE",
)
OBSERVED_KEYS = (
    "RPU_OPS_ROOT", "RPU_KERNEL_LIB_PATH", "RHINO_LAUNCH_LIB_DIR",
    "RPU_OPS_LIBRARY", "RPU_SOURCE_OPS", "RPU_QWEN35_LANG_SOURCE_OPS",
    "PYTHONPATH", "TMPDIR", "MPLCONFIGDIR", "LD_LIBRARY_PATH",
)


def make_runtime(root):
    runtime = root / "runtime"
    launch = runtime / "launch"
    (launch / "lib").mkdir(parents=True)
    (launch / "include").mkdir()
    (runtime / ASSET).touch()
    (runtime / f"{ASSET}.kernels").touch()
    (runtime / "RELEASE.txt").write_text("launch_version=1.2.0\n")
    (launch / "lib/librhino_launch.so").touch()
    for header in HEADERS:
        (launch / "include" / header).touch()
    return runtime


@pytest.fixture
def wrapper_env(tmp_path):
    framework = tmp_path / "RhinoForge"
    framework.mkdir()
    wrapper = framework / "run_wall_qwen35_openloop.sh"
    shutil.copyfile(ROOT / wrapper.name, wrapper)
    runtime = make_runtime(tmp_path / "rpu_ops")
    env_sh = tmp_path / "env.sh"
    env_sh.write_text(f"export CONDA_PREFIX={shlex.quote(str(tmp_path))}\n")
    fake_python = tmp_path / "python"
    fake_python.write_text(
        '#!/bin/bash\nif [[ "$1" == -c ]]; then printf "/mnt/miyaa/tmp/torch/lib\\n"; else\n'
        + "\n".join(f'printf "TEST_{k}=%s\\n" "${{{k}-<unset>}}"'
                    for k in OBSERVED_KEYS)
        + "\nfi\n"
    )
    fake_python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in RUNTIME_KEYS}
    env.update(ENV_SH=str(env_sh), PYTHON_BIN=str(fake_python),
               DATASET_DIR=str(tmp_path), CHECKPOINT_PATH=str(tmp_path),
               WALL_QWEN35_OPT="1", LD_LIBRARY_PATH="/old/launch/lib",
               TMPDIR="/mnt/miyaa/tmp",
               MPLCONFIGDIR="/mnt/miyaa/tmp/rhinoforge-matplotlib-test")
    return wrapper, runtime, env_sh, env


def run_wrapper(wrapper, env, *, sudo=False):
    return subprocess.run(
        ["bash", str(wrapper), "--check", "--sudo" if sudo else "--no-sudo"],
        env=env, capture_output=True, text=True,
    )


def test_wrapper_sets_private_umask_before_creating_outputs():
    source = (ROOT / "run_wall_qwen35_openloop.sh").read_text()
    assert source.index("umask 077") < source.index("OUTPUT_DIR=")
    assert source.index("umask 077") < source.index("LOG_FILE=")


def test_wrapper_defaults_to_sibling_repository(wrapper_env):
    wrapper, runtime, _, env = wrapper_env
    result = run_wrapper(wrapper, env)
    assert result.returncode == 0, result.stderr
    assert f"TEST_RPU_KERNEL_LIB_PATH={runtime / ASSET}" in result.stdout
    assert f"TEST_RHINO_LAUNCH_LIB_DIR={runtime / 'launch/lib'}" in result.stdout
    assert f"TEST_RPU_OPS_ROOT={runtime.parent}" in result.stdout
    assert f"TEST_LD_LIBRARY_PATH={runtime / 'launch/lib'}:" in result.stdout
    assert "TEST_RPU_SOURCE_OPS=1" in result.stdout
    assert "operator reference:" in result.stdout and "Rhino Launch:" in result.stdout


def test_wrapper_wall_opt_disabled_keeps_default_source_kernels(wrapper_env):
    wrapper, _, env_sh, env = wrapper_env
    env["WALL_QWEN35_OPT"] = "0"
    env_sh.write_text(env_sh.read_text() + "export RPU_SOURCE_OPS=vision\n")

    result = run_wrapper(wrapper, env)

    assert result.returncode == 0, result.stderr
    assert "TEST_RPU_SOURCE_OPS=1" in result.stdout
    assert "TEST_RPU_SOURCE_OPS=vision" not in result.stdout


@pytest.mark.parametrize("from_caller", [False, True])
def test_runtime_paths_resolve_after_env_with_caller_priority(wrapper_env, tmp_path, from_caller):
    wrapper, _, env_sh, env = wrapper_env
    env_runtime = make_runtime(tmp_path / "environment ops")
    caller_runtime = make_runtime(tmp_path / "caller ops")
    settings = {
        "RPU_OPS_ROOT": str(env_runtime.parent),
        "RPU_KERNEL_LIB_PATH": str(env_runtime / ASSET),
        "RHINO_LAUNCH_LIB_DIR": str(env_runtime / "launch/lib"),
    }
    env_sh.write_text(env_sh.read_text() + "".join(
        f"export {key}={shlex.quote(value)}\n" for key, value in settings.items()
    ))
    selected = caller_runtime if from_caller else env_runtime
    if from_caller:
        env.update(RPU_OPS_ROOT=str(selected.parent),
                   RPU_KERNEL_LIB_PATH=str(selected / ASSET),
                   RHINO_LAUNCH_LIB_DIR=str(selected / "launch/lib"))
    result = run_wrapper(wrapper, env)
    assert result.returncode == 0, result.stderr
    assert f"TEST_RPU_OPS_ROOT={selected.parent}" in result.stdout
    assert f"TEST_RPU_KERNEL_LIB_PATH={selected / ASSET}" in result.stdout
    assert f"TEST_RHINO_LAUNCH_LIB_DIR={selected / 'launch/lib'}" in result.stdout


def test_root_override_alone_selects_both_runtime_assets(wrapper_env, tmp_path):
    wrapper, _, env_sh, env = wrapper_env
    runtime = make_runtime(tmp_path / "custom ops")
    env_sh.write_text(env_sh.read_text() +
                      f"export RPU_OPS_ROOT={shlex.quote(str(runtime.parent))}\n")
    result = run_wrapper(wrapper, env)
    assert result.returncode == 0, result.stderr
    assert f"TEST_RPU_KERNEL_LIB_PATH={runtime / ASSET}" in result.stdout
    assert f"TEST_RHINO_LAUNCH_LIB_DIR={runtime / 'launch/lib'}" in result.stdout


@pytest.mark.parametrize("sudo", [False, True])
def test_caller_library_path_precedes_conda_and_preserves_env_paths(
        wrapper_env, tmp_path, sudo):
    wrapper, runtime, env_sh, env = wrapper_env
    caller_ops = "/custom/ops/lib"
    caller_fallback = "/caller/fallback/lib"
    env_added = "/environment/added/lib"
    env["LD_LIBRARY_PATH"] = f"{caller_ops}:{caller_fallback}"
    env_sh.write_text(
        env_sh.read_text()
        + f'export LD_LIBRARY_PATH={env_added}:$CONDA_PREFIX/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n'
    )
    if sudo:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake_sudo = bin_dir / "sudo"
        fake_sudo.write_text('#!/bin/bash\nexec /usr/bin/env -i "$@"\n')
        fake_sudo.chmod(0o755)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"

    result = run_wrapper(wrapper, env, sudo=sudo)

    assert result.returncode == 0, result.stderr
    marker = "TEST_LD_LIBRARY_PATH="
    line = next(line for line in result.stdout.splitlines() if line.startswith(marker))
    paths = line.removeprefix(marker).split(":")
    assert paths[0] == str(runtime / "launch/lib")
    assert paths.index(caller_ops) < paths.index(str(tmp_path / "lib"))
    assert caller_fallback in paths
    assert env_added in paths
    assert len(paths) == len(set(paths))


@pytest.mark.parametrize("sudo", [False, True])
@pytest.mark.parametrize("selector", ["0", "1"])
@pytest.mark.parametrize("wall_opt", ["0", "1"])
def test_caller_source_selector_overrides_environment_script(
        wrapper_env, tmp_path, sudo, selector, wall_opt):
    wrapper, _, env_sh, env = wrapper_env
    env["RPU_SOURCE_OPS"] = selector
    env["WALL_QWEN35_OPT"] = wall_opt
    env_sh.write_text(env_sh.read_text() + "export RPU_SOURCE_OPS=rmsnorm\n")
    if sudo:
        bin_dir = tmp_path / "selector-bin"
        bin_dir.mkdir()
        fake_sudo = bin_dir / "sudo"
        fake_sudo.write_text('#!/bin/bash\nexec /usr/bin/env -i "$@"\n')
        fake_sudo.chmod(0o755)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"

    result = run_wrapper(wrapper, env, sudo=sudo)

    assert result.returncode == 0, result.stderr
    assert f"TEST_RPU_SOURCE_OPS={selector}" in result.stdout


@pytest.mark.parametrize("selector", ["", "vision", "action", "true", "2", "1,vision"])
def test_wrapper_rejects_non_binary_source_switch(wrapper_env, selector):
    wrapper, _, _, env = wrapper_env
    env["RPU_SOURCE_OPS"] = selector

    result = run_wrapper(wrapper, env)

    assert result.returncode == 2
    assert "RPU_SOURCE_OPS must be 0 or 1" in result.stderr
    assert "TEST_" not in result.stdout


@pytest.mark.parametrize("sudo", [False, True])
def test_caller_pythonpath_precedes_environment_entries_without_duplicates(
        wrapper_env, tmp_path, sudo):
    wrapper, _, env_sh, env = wrapper_env
    caller = "/caller/artifact/package"
    environment = "/environment/package"
    env["PYTHONPATH"] = caller
    env_sh.write_text(
        env_sh.read_text()
        + f"export PYTHONPATH={environment}:$PYTHONPATH\n"
    )
    if sudo:
        bin_dir = tmp_path / "pythonpath-bin"
        bin_dir.mkdir()
        fake_sudo = bin_dir / "sudo"
        fake_sudo.write_text('#!/bin/bash\nexec /usr/bin/env -i "$@"\n')
        fake_sudo.chmod(0o755)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"

    result = run_wrapper(wrapper, env, sudo=sudo)

    assert result.returncode == 0, result.stderr
    marker = "TEST_PYTHONPATH="
    value = next(
        line.removeprefix(marker)
        for line in result.stdout.splitlines()
        if line.startswith(marker)
    )
    paths = value.split(":")
    assert paths[0] == caller
    assert paths.index(caller) < paths.index(environment)
    assert len(paths) == len(set(paths))


@pytest.mark.parametrize("missing,message", [
    (ASSET, "operator reference is missing"),
    (f"{ASSET}.kernels", "operator reference manifest is missing"),
    ("launch/lib/librhino_launch.so", "Rhino Launch shared library is missing"),
])
def test_missing_runtime_fails_before_python_without_legacy_fallback(wrapper_env, missing, message):
    wrapper, runtime, _, env = wrapper_env
    (runtime / missing).unlink()
    result = run_wrapper(wrapper, env)
    assert result.returncode == 2
    assert message in result.stderr
    assert "TEST_" not in result.stdout


@pytest.mark.parametrize("selectors", [False, True])
def test_sudo_explicitly_forwards_source_selection_and_pythonpath(wrapper_env, tmp_path, selectors):
    wrapper, runtime, env_sh, env = wrapper_env
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Emulate sudo's environment reset; never invoke real privilege escalation.
    sudo = bin_dir / "sudo"
    sudo.write_text('#!/bin/bash\nexec /usr/bin/env -i "$@"\n')
    sudo.chmod(0o755)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    if selectors:
        env_sh.write_text(env_sh.read_text() +
                          "export RPU_SOURCE_OPS=rmsnorm\n"
                          "export RPU_OPS_LIBRARY=/local/sdk/librpu_ops.so.6\n"
                          "export PYTHONPATH='/local/framework code'\n")
    result = run_wrapper(wrapper, env, sudo=True)
    assert result.returncode == 0, result.stderr
    assert f"TEST_RPU_KERNEL_LIB_PATH={runtime / ASSET}" in result.stdout
    assert f"TEST_LD_LIBRARY_PATH={runtime / 'launch/lib'}:" in result.stdout
    # ENV_SH cannot replace the runner's default with a diagnostic selector.
    assert "TEST_RPU_SOURCE_OPS=1" in result.stdout
    assert f"TEST_PYTHONPATH={'/local/framework code' if selectors else '<unset>'}" in result.stdout
    assert f"TEST_RPU_OPS_LIBRARY={'/local/sdk/librpu_ops.so.6' if selectors else '<unset>'}" in result.stdout


def configure_launch(tmp_path, launch=None, *, extra_args=()):
    if shutil.which("cmake") is None:
        pytest.skip("CMake is unavailable")
    source = tmp_path / "cmake_source"
    source.mkdir(exist_ok=True)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\nproject(LaunchContract NONE)\n"
        f'include("{ROOT / "cmake/RhinoLaunch.cmake"}")\n'
        "get_target_property(location rhino_launch::rhino_launch IMPORTED_LOCATION)\n"
        'message(STATUS "SELECTED_LAUNCH=${location}")\n'
    )
    args = ["cmake", "-S", str(source), "-B", str(tmp_path / "build")]
    if launch is not None:
        args.append(f"-DRHINO_LAUNCH_DIR={launch}")
    return subprocess.run([*args, *extra_args], capture_output=True, text=True)


def make_launch_package(root):
    package = root / "lib/cmake/rhino_launch"
    package.mkdir(parents=True)
    library = root / "lib/librhino_launch.so"
    library.touch()
    (package / "rhino_launchConfig.cmake").write_text(
        'if(NOT rhino_launch_FIND_VERSION STREQUAL "1.2.0" OR NOT rhino_launch_FIND_VERSION_EXACT)\n'
        '  message(FATAL_ERROR "Missing exact Launch 1.2.0 requirement")\nendif()\n'
        'add_library(rhino_launch::rhino_launch SHARED IMPORTED)\n'
        f'set_target_properties(rhino_launch::rhino_launch PROPERTIES IMPORTED_LOCATION "{library}")\n'
    )
    (package / "rhino_launchConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "1.2.0")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n'
        'set(PACKAGE_VERSION_EXACT TRUE)\n'
    )
    return package, library


def test_cmake_imports_exact_repository_library(tmp_path):
    runtime = make_runtime(tmp_path / "rpu_ops")
    result = configure_launch(tmp_path, runtime / "launch")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={runtime / 'launch/lib/librhino_launch.so'}" in result.stdout


def test_cmake_defaults_to_sibling_repository_runtime(tmp_path):
    runtime = make_runtime(tmp_path / "rpu_ops")
    package, _ = make_launch_package(tmp_path / "installed")
    result = configure_launch(tmp_path, extra_args=(
        f"-DCMAKE_PREFIX_PATH={package.parents[2]}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={runtime / 'launch/lib/librhino_launch.so'}" in result.stdout


def test_explicit_cmake_root_precedes_sibling_and_package(tmp_path):
    make_runtime(tmp_path / "rpu_ops")
    explicit = make_runtime(tmp_path / "selected_ops")
    package, _ = make_launch_package(tmp_path / "installed")
    sdk, _ = make_source_sdk(tmp_path / "python_sdk")
    make_launch_package(tmp_path / "python_sdk")
    result = configure_launch(tmp_path, explicit / "launch", extra_args=(
        f"-Drhino_launch_DIR={package}", f"-Drpu_ops_DIR={sdk}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={explicit / 'launch/lib/librhino_launch.so'}" in result.stdout


def test_explicit_cmake_package_precedes_sibling_repository(tmp_path):
    make_runtime(tmp_path / "rpu_ops")
    package, library = make_launch_package(tmp_path / "installed")
    sdk, _ = make_source_sdk(tmp_path / "python_sdk")
    make_launch_package(tmp_path / "python_sdk")
    result = configure_launch(tmp_path, extra_args=(
        f"-Drhino_launch_DIR={package}", f"-Drpu_ops_DIR={sdk}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={library}" in result.stdout


def test_cmake_uses_python_sdk_launch_before_sibling_runtime(tmp_path):
    make_runtime(tmp_path / "rpu_ops")
    sdk_root = tmp_path / "site-packages/rpu_ops/_sdk"
    sdk, _ = make_source_sdk(sdk_root)
    _, library = make_launch_package(sdk_root)
    result = configure_launch(tmp_path, extra_args=(f"-Drpu_ops_DIR={sdk}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={library}" in result.stdout


def test_incompatible_explicit_launch_package_does_not_fall_back(tmp_path):
    selected, _ = make_launch_package(tmp_path / "selected")
    (selected / "rhino_launchConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "0.9.0")\n'
        'set(PACKAGE_VERSION_COMPATIBLE FALSE)\n'
        'set(PACKAGE_VERSION_EXACT FALSE)\n'
    )
    other, _ = make_launch_package(tmp_path / "other")
    result = configure_launch(tmp_path, extra_args=(
        f"-Drhino_launch_DIR={selected}",
        f"-DCMAKE_PREFIX_PATH={other.parents[2]}",
    ))
    assert result.returncode != 0
    assert "SELECTED_LAUNCH=" not in result.stdout


@pytest.mark.parametrize("change", ["release", "version", "duplicate", "header", "library"])
def test_explicit_cmake_runtime_never_uses_another_install(tmp_path, change):
    runtime = make_runtime(tmp_path / "rpu_ops")
    other = make_runtime(tmp_path / "other_ops")
    if change == "release":
        (runtime / "RELEASE.txt").unlink()
    elif change == "version":
        (runtime / "RELEASE.txt").write_text("launch_version=1.1.0\n")
    elif change == "duplicate":
        (runtime / "RELEASE.txt").write_text("launch_version=1.2.0\nlaunch_version=1.2.0\n")
    elif change == "header":
        (runtime / "launch/include/rhino_launch_queue.h").unlink()
    else:
        (runtime / "launch/lib/librhino_launch.so").unlink()
    result = configure_launch(tmp_path, runtime / "launch", extra_args=(
        f"-DCMAKE_PREFIX_PATH={other / 'launch'}",))
    assert result.returncode != 0


def test_cmake_reconfigure_does_not_reuse_cached_library(tmp_path):
    first = make_runtime(tmp_path / "first")
    second = make_runtime(tmp_path / "second")
    assert configure_launch(tmp_path, first / "launch").returncode == 0
    result = configure_launch(tmp_path, second / "launch")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={second / 'launch/lib/librhino_launch.so'}" in result.stdout


def test_no_explicit_cmake_root_preserves_exact_package_lookup(tmp_path):
    package, library = make_launch_package(tmp_path / "installed")
    result = configure_launch(tmp_path, extra_args=(
        f"-DCMAKE_PREFIX_PATH={package.parents[2]}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_LAUNCH={library}" in result.stdout


@pytest.mark.parametrize("missing", [
    "RELEASE.txt", "launch/include/rhino_launch_queue.h", "launch/lib/librhino_launch.so",
])
def test_invalid_sibling_runtime_does_not_fall_back_to_installed_package(tmp_path, missing):
    runtime = make_runtime(tmp_path / "rpu_ops")
    (runtime / missing).unlink()
    package, library = make_launch_package(tmp_path / "installed")
    result = configure_launch(tmp_path, extra_args=(
        f"-DCMAKE_PREFIX_PATH={package.parents[2]}",))
    assert result.returncode != 0
    assert f"SELECTED_LAUNCH={library}" not in result.stdout


def make_source_sdk(root):
    package = root / "lib/cmake/rpu_ops"
    package.mkdir(parents=True)
    library = root / "lib/librpu_ops.so"
    library.touch()
    (package / "rpu_opsConfig.cmake").write_text(
        'add_library(rpu_ops::rpu_ops SHARED IMPORTED)\n'
        f'set_target_properties(rpu_ops::rpu_ops PROPERTIES IMPORTED_LOCATION "{library}")\n'
    )
    (package / "rpu_opsConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "0.2.0")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n'
    )
    return package, library


def configure_source_sdk(tmp_path, installed_sdk=None, *, extra_args=()):
    if shutil.which("cmake") is None:
        pytest.skip("CMake is unavailable")
    source = tmp_path / "source"
    source.mkdir()
    fake_python = tmp_path / "python"
    fake_python.write_text(
        '#!/bin/sh\n'
        + f"printf '%s\\n' {shlex.quote(str(installed_sdk) if installed_sdk else '')}\n"
    )
    fake_python.chmod(0o755)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\nproject(SourceSdkContract NONE)\n"
        # Ignore packages inferred from the developer shell's PATH after CMake
        # has selected its build tool during project().
        "set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)\n"
        f'set(Python3_EXECUTABLE "{fake_python}")\n'
        f'include("{ROOT / "cmake/RpuOps.cmake"}")\n'
        'if(TARGET rpu_ops::rpu_ops)\n'
        '  get_target_property(location rpu_ops::rpu_ops IMPORTED_LOCATION)\n'
        '  message(STATUS "SELECTED_SOURCE_SDK=${location}")\n'
        'else()\n  message(STATUS "SOURCE_SDK_UNAVAILABLE")\nendif()\n'
    )
    env = {k: v for k, v in os.environ.items()
           if k not in {"rpu_ops_DIR", "rpu_ops_ROOT", "RPU_OPS_ROOT", "CMAKE_PREFIX_PATH"}}
    return subprocess.run(
        ["cmake", "-S", str(source), "-B", str(tmp_path / "build"), *extra_args],
        env=env, capture_output=True, text=True,
    )


def test_installed_python_source_sdk_precedes_old_cmake_prefix(tmp_path):
    installed, library = make_source_sdk(tmp_path / "site-packages/rpu_ops/_sdk")
    old, _ = make_source_sdk(tmp_path / "old_sdk")
    result = configure_source_sdk(tmp_path, installed, extra_args=(
        f"-DCMAKE_PREFIX_PATH={old.parents[2]}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_SOURCE_SDK={library}" in result.stdout


def test_explicit_source_sdk_precedes_python_install_and_old_prefix(tmp_path):
    installed, _ = make_source_sdk(tmp_path / "site-packages/rpu_ops/_sdk")
    explicit, library = make_source_sdk(tmp_path / "selected_sdk")
    old, _ = make_source_sdk(tmp_path / "old_sdk")
    result = configure_source_sdk(tmp_path, installed, extra_args=(
        f"-Drpu_ops_DIR={explicit}", f"-DCMAKE_PREFIX_PATH={old.parents[2]}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_SOURCE_SDK={library}" in result.stdout


def test_uninstalled_source_sdk_preserves_package_lookup(tmp_path):
    package, library = make_source_sdk(tmp_path / "installed_sdk")
    result = configure_source_sdk(tmp_path, extra_args=(
        f"-DCMAKE_PREFIX_PATH={package.parents[2]}",))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED_SOURCE_SDK={library}" in result.stdout


def test_missing_source_sdk_remains_optional(tmp_path):
    result = configure_source_sdk(tmp_path, extra_args=(
        "-DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF",
        "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
        "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
    ))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SOURCE_SDK_UNAVAILABLE" in result.stdout
