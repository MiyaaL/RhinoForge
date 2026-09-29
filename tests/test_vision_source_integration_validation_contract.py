import importlib.util
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tests/vision_source_integration_validation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_vision_source_integration_validation_contract", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v2_contract_versions_the_changed_numerical_gate():
    validation = _load_module()
    assert validation.GOLD_SCHEMA.endswith("-v2")
    assert validation.RECEIPT_SCHEMA.endswith("-v2")
    assert validation.EVIDENCE_VERSION.endswith("-v2")
    assert "max_relative_strict_upper" not in validation.THRESHOLDS
    assert validation.THRESHOLDS["relative_l2_max"] == pytest.approx(
        math.sqrt(2.0 * (1.0 - validation.THRESHOLDS["row_cosine_mean_min"]))
    )


def test_near_zero_elementwise_relative_extreme_is_diagnostic_only():
    torch = pytest.importorskip("torch")
    validation = _load_module()
    candidate = torch.tensor([[0.01, 1.0]], dtype=torch.float16)
    reference = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    result = validation.metrics(candidate, reference)

    assert result["legacy_global_max_relative"]["value"] > 1000
    assert result["legacy_global_max_relative"]["gate_eligible"] is False
    assert result["relative_l2_passed"]
    assert result["row_cosine_passed"]
    assert result["passed"]


def test_relative_l2_gate_rejects_scale_error_that_cosine_cannot_see():
    torch = pytest.importorskip("torch")
    validation = _load_module()
    reference = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float32)
    candidate = reference * 1.05

    result = validation.metrics(candidate, reference)

    assert result["row_cosine_passed"]
    assert result["row_cosine_mean"] == pytest.approx(1.0)
    assert result["relative_l2"] == pytest.approx(0.05)
    assert not result["relative_l2_passed"]
    assert not result["passed"]


def test_near_zero_reference_rows_use_the_absolute_gate():
    torch = pytest.importorskip("torch")
    validation = _load_module()
    reference = torch.zeros((1, 4), dtype=torch.float32)

    accepted = validation.metrics(
        torch.full_like(reference, 5e-7), reference
    )
    rejected = validation.metrics(
        torch.full_like(reference, 2e-6), reference
    )

    assert accepted["relative_l2"] is None
    assert not accepted["relative_l2_gate_applicable"]
    assert accepted["zero_row_absolute_passed"]
    assert accepted["passed"]
    assert not rejected["zero_row_absolute_passed"]
    assert not rejected["passed"]


@pytest.mark.parametrize("command", ["validate", "layers", "timing"])
def test_board_commands_require_exact_vision_selector(command):
    validation = _load_module()
    assert validation.require_canonical_selector(command, "vision") == "vision"
    for selector in ("", "vision,rmsnorm", "rmsnorm", "vision,"):
        with pytest.raises(RuntimeError, match="exactly RPU_SOURCE_OPS=vision"):
            validation.require_canonical_selector(command, selector)


def test_gold_requires_empty_reference_selector():
    validation = _load_module()
    assert validation.require_canonical_selector("gold", "") == ""
    with pytest.raises(RuntimeError, match="RPU_SOURCE_OPS=<empty>"):
        validation.require_canonical_selector("gold", "vision")


def test_graph_gate_requires_every_source_vision_kernel():
    validation = _load_module()
    observed, missing, unknown = validation.source_kernel_coverage(
        validation.SOURCE_KERNELS
    )
    assert set(observed) == validation.SOURCE_KERNELS
    assert missing == []
    assert unknown == []

    selected = set(validation.SOURCE_KERNELS)
    omitted = selected.pop()
    selected.add("reference_fallback")
    observed, missing, unknown = validation.source_kernel_coverage(selected)
    assert missing == [omitted]
    assert unknown == ["reference_fallback"]


def test_source_identity_filters_untracked_user_artifacts_only():
    validation = _load_module()
    assert validation.source_untracked_path("tests/new_vision_gate.py")
    assert validation.source_untracked_path("top_level_config.toml")
    assert validation.source_untracked_path("runtime/operator.ref")
    assert not validation.source_untracked_path("wallx_thor_huixi.pptx")
    assert not validation.source_untracked_path("capture.npy")


def test_owned_checkpoint_tensor_breaks_safetensors_mapping_alias(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    validation = _load_module()
    path = tmp_path / "weights.safetensors"
    expected = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    save_file({"weight": expected}, path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        mapped = handle.get_tensor("weight")
        owned = validation.owned_cpu_tensor(mapped, torch.float32)
        assert owned.data_ptr() != mapped.data_ptr()
        owned.copy_(owned.half().float())
        owned.add_(1)

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        assert torch.equal(handle.get_tensor("weight"), expected)


@pytest.mark.parametrize("abi_version", [6, 10])
def test_source_ops_runtime_identity_binds_library_manifest_and_sources(tmp_path, abi_version):
    validation = _load_module()
    root = tmp_path / "rpu_ops"
    source = root / "kernels/gemm/vision/vision_qkv.rc"
    source.parent.mkdir(parents=True)
    source.write_text("exact source\n")
    prefix = tmp_path / "install"
    library = prefix / "lib/librpu_ops.so.0.2.0"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"exact library")
    share = prefix / "share/rpu_ops"
    share.mkdir(parents=True)
    build = {
        "schema": "rpu-ops-build-v1",
        "abi_version": abi_version,
        "sources": {
            "gemm/vision/vision_qkv.rc": {
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "bytes": source.stat().st_size,
            }
        },
    }
    (share / "build.json").write_text(json.dumps(build))
    (share / "catalog.json").write_text(json.dumps({"abi_version": abi_version, "kernels": []}))
    loaded = {
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": abi_version,
        "soname": f"librpu_ops.so.{abi_version}",
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "path": str(library),
    }
    backend = SimpleNamespace(
        _cpp_ext=SimpleNamespace(_source_ops_loaded_identity=loaded)
    )

    identity = validation.source_ops_runtime_identity(root, backend)

    assert identity["loader_identity"]["sha256"] == loaded["sha256"]
    assert identity["source_count"] == 1
    source.write_text("different source\n")
    with pytest.raises(RuntimeError, match="source identity mismatch"):
        validation.source_ops_runtime_identity(root, backend)


@pytest.mark.parametrize("abi_version", [6.0, 10.0, True, "6", 7])
def test_source_ops_runtime_identity_rejects_invalid_abi_type_or_version(tmp_path, abi_version):
    validation = _load_module()
    backend = SimpleNamespace(_cpp_ext=SimpleNamespace(_source_ops_loaded_identity={
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": abi_version,
        "soname": f"librpu_ops.so.{abi_version}",
        "sha256": "0" * 64,
        "path": str(tmp_path / "unopened-library.so"),
    }))
    with pytest.raises(RuntimeError, match="Vision ABI 6 or 10"):
        validation.source_ops_runtime_identity(tmp_path, backend)


def test_source_ops_runtime_identity_rejects_manifest_path_escape(tmp_path):
    validation = _load_module()
    root = tmp_path / "rpu_ops"
    kernels = root / "kernels"
    kernels.mkdir(parents=True)
    escaped = root / "CMakeLists.txt"
    escaped.write_text("outside the kernel source tree\n")
    prefix = tmp_path / "install"
    library = prefix / "lib/librpu_ops.so.0.2.0"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"exact library")
    share = prefix / "share/rpu_ops"
    share.mkdir(parents=True)
    build = {
        "schema": "rpu-ops-build-v1",
        "abi_version": 6,
        "sources": {
            "../CMakeLists.txt": {
                "sha256": hashlib.sha256(escaped.read_bytes()).hexdigest(),
            }
        },
    }
    (share / "build.json").write_text(json.dumps(build))
    (share / "catalog.json").write_text('{"abi_version": 6, "kernels": []}\n')
    loaded = {
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": 6,
        "soname": "librpu_ops.so.6",
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "path": str(library),
    }
    backend = SimpleNamespace(
        _cpp_ext=SimpleNamespace(_source_ops_loaded_identity=loaded)
    )

    with pytest.raises(RuntimeError, match="source identity mismatch"):
        validation.source_ops_runtime_identity(root, backend)
