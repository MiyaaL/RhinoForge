import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tests/lang_source_integration_validation.py"
GENERATOR_PATH = ROOT / "scripts/generate_rhinoforge_build_identity.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_lang_source_integration_validation_contract", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "_rhinoforge_build_identity_generator", GENERATOR_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bucket_contract_defaults_to_full_envelope_and_requires_core_pair():
    validation = _load_module()
    assert validation.parse_buckets("64,128,192,256,320,384") == (
        64, 128, 192, 256, 320, 384
    )
    assert validation.parse_buckets("320,384") == (320, 384)
    for value in ("", "384,320", "320,320,384", "64,384", "320,400"):
        with pytest.raises(ValueError):
            validation.parse_buckets(value)

    assert validation.case_logical_length(320, "a") == 299
    assert validation.case_logical_length(320, "b") == 313
    assert validation.case_logical_length(384, "a") == 321
    assert validation.case_logical_length(384, "b") == 383
    assert validation.case_logical_length(256, "a") == 256


def test_process_selectors_are_strict_and_all_excludes_compact_qkv():
    validation = _load_module()
    selected = validation.require_canonical_selector("candidate", "lang", "all")
    assert selected == validation.DEFAULT_ALL_OPS
    assert "qkv" in selected
    assert "compact_qkv" not in selected
    assert validation.require_canonical_selector("gold", "", "") == ()
    assert validation.require_canonical_selector("gold", "0", "") == ()
    # The production switch and the component token select the full set.
    for source in ("1", "lang"):
        for language in ("", "all"):
            assert validation.require_canonical_selector(
                "candidate", source, language
            ) == validation.DEFAULT_ALL_OPS
    assert validation.require_canonical_selector(
        "candidate", "1", "rmsnorm,slice"
    ) == ("rmsnorm", "slice")

    for source, language in (
        ("", "all"), ("0", ""), ("vision,lang", "all"),
        ("lang", "qkv,qkv"), ("lang", "qkv,compact_qkv"),
        ("lang", "all,o"), ("lang", "resident_attention"),
    ):
        with pytest.raises(RuntimeError):
            validation.require_canonical_selector(
                "candidate", source, language
            )
    for source, language in (("lang", "qkv"), ("1", ""), ("", "all")):
        with pytest.raises(RuntimeError):
            validation.require_canonical_selector("gold", source, language)


def test_campaign_temp_and_graph_budget_fail_closed(tmp_path):
    validation = _load_module()
    assert validation.require_campaign_tmp("/mnt/nvme/miyaa/work/tmp") == Path(
        "/mnt/nvme/miyaa/work/tmp"
    )
    with pytest.raises(RuntimeError, match="TMPDIR"):
        validation.require_campaign_tmp(str(tmp_path))

    exact = dict(validation.REQUIRED_GRAPH_ENV)
    assert validation.require_graph_environment(exact) == exact
    exact["LKN_KD_BUF_MB"] = "8"
    with pytest.raises(RuntimeError, match="Graph/SDK budget"):
        validation.require_graph_environment(exact)


def test_fp32_metric_rejects_scale_drift_and_handles_near_zero_rows():
    torch = pytest.importorskip("torch")
    validation = _load_module()
    reference = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float32)
    scaled = validation.metrics(reference * 1.05, reference)
    assert scaled["row_cosine_passed"]
    assert scaled["row_cosine_mean"] == pytest.approx(1.0)
    assert scaled["relative_l2"] == pytest.approx(0.05)
    assert not scaled["passed"]
    assert validation.THRESHOLDS["relative_l2_max"] == pytest.approx(
        math.sqrt(2.0 * (1.0 - validation.ROW_COSINE_MEAN_MIN))
    )

    zero = torch.zeros((1, 4), dtype=torch.float32)
    assert validation.metrics(torch.full_like(zero, 5.0e-7), zero)["passed"]
    assert not validation.metrics(
        torch.full_like(zero, 2.0e-6), zero
    )["passed"]


def test_graph_state_matches_wrapper_to_native_signature_without_cross_type_eq():
    validation = _load_module()

    class StrictNativeSignature:
        def __init__(self):
            self.op_id = 17
            self.flags = 2
            self.branch_key = 3
            self.segment_key = 4
            self.shapes = [64, 2048]
            self.dyn_dims = [24, 64, 64, 3]
            self.dtypes = [5]

        def __eq__(self, other):
            if not isinstance(other, StrictNativeSignature):
                raise TypeError("native GraphSignature requires its native peer")
            return self.__dict__ == other.__dict__

    entry = SimpleNamespace(
        signature=StrictNativeSignature(), replay_count=0, recapture_count=0,
        kernel_count=1, segment_count=1, data_node_count=1,
        local_spm_slot_count=0, non_replayable_reason="",
    )
    cache = SimpleNamespace(
        snapshot=lambda: [entry], size=lambda: 1, max_entries=lambda: 6,
        cache_invariant_ok=lambda: True,
    )
    wrapper = SimpleNamespace(_impl=StrictNativeSignature())
    state = validation.graph_state(
        cache, wrapper, expected_size=1, expected_replays=0,
    )
    assert state["passed"]
    assert state["current"]["replay_count"] == 0


def test_dump_plan_accepts_wrapper_and_snapshot_native_signatures(tmp_path):
    validation = _load_module()
    native_signature = object()
    graph = SimpleNamespace(
        dump_replay_plan=lambda: "kind=Kernel grid=1 kernel=test_kernel\n"
    )
    seen = []
    native_cache = SimpleNamespace(
        lookup=lambda signature: seen.append(signature) or graph
    )
    cache = SimpleNamespace(_impl=native_cache)

    for name, signature in (
        ("wrapper", SimpleNamespace(_impl=native_signature)),
        ("native", native_signature),
    ):
        _plan, kernels = validation.dump_plan(
            cache, signature, tmp_path / f"{name}.plan.txt"
        )
        assert kernels == Counter({"test_kernel": 1})
    assert seen == [native_signature, native_signature]


def test_plan_parser_and_conv_coverage_require_exact_prefill_and_decode_counts():
    validation = _load_module()
    plan = "\n".join(
        ["kind=Kernel grid=1 kernel=causal_depthwise_conv1d_prefill_f16"] * 54
        + ["kind=Kernel grid=1 kernel=unrelated_reference"]
    )
    prefill = validation.parse_plan_kernels(plan)
    assert prefill["causal_depthwise_conv1d_prefill_f16"] == 54

    missing = validation.source_coverage(("conv",), 320, prefill, {})
    assert not missing["passed"]
    complete = validation.source_coverage(
        ("conv",), 320, prefill,
        {"causal_depthwise_conv1d_step_f16": 54},
    )
    assert complete["passed"]
    too_many = validation.source_coverage(
        ("conv",), 320,
        {"causal_depthwise_conv1d_prefill_f16": 55},
        {"causal_depthwise_conv1d_step_f16": 54},
    )
    assert not too_many["passed"]


def test_exact_source_counts_encode_full_gdn_mlp_topology():
    validation = _load_module()
    m320 = validation.source_kernel_exact_counts(320)
    assert m320["rmsnorm"]["prefill"] == {"rmsnorm_f16": 61, "rmsnorm_gdn_f16": 18}
    assert m320["rmsnorm"]["decode"] == {"rmsnorm_f16": 79}
    assert m320["qkv"]["prefill"] == {"lang_qkv": 6}
    assert m320["qkv_zba"]["prefill"] == {"lang_qkv_zba": 18}
    assert m320["gateup"]["prefill"] == {"lang_gateup": 24}
    assert m320["o"]["prefill"] == {"lang_o": 24}
    assert m320["down"]["prefill"] == {"lang_down": 24}
    assert m320["allreduce"]["prefill"] == {"all_reduce_residual": 48}
    assert m320["fill"]["prefill"] == {"fill_f16": 144}
    assert m320["rope"]["prefill"] == {"rope_f16": 12}
    assert m320["silu"]["prefill"] == {"silu_mul_fp16": 42}
    assert m320["unary"]["prefill"] == {"lang_unary_f16": 222}
    assert m320["unary"]["decode"] == {"lang_unary_f16": 174}
    # Audited release M320 totals: Nx1 342+90, 1xC 54+36, Bx1xC 18.
    assert m320["bcast"]["prefill"] == {
        "lang_bcast_rows_f16": 396,
        "lang_bcast_tiles_f16": 144,
    }
    assert m320["slice"]["prefill"] == {"lang_slice_last_f16": 216}
    assert m320["transpose"]["prefill"] == {
        "lang_transpose_nbc_c128_f16": 360,
        "lang_transpose_nbc_c1_f16": 180,
    }
    assert m320["bmm"]["prefill"] == {
        "bmm_fp16_spm_128x128x64_colcol": 90,
        "bmm_fp16_spm_64x64x128_rowrow": 108,
        "bmm_fp16_spm_64x128x64_rowcol": 126,
        "bmm_fp16_spm_64x128x128_rowcol": 180,
    }
    m384 = validation.source_kernel_exact_counts(384)
    assert m384["unary"]["prefill"] == {"lang_unary_f16": 240}
    assert m384["bcast"]["prefill"] == {
        "lang_bcast_rows_f16": 450,
        "lang_bcast_tiles_f16": 162,
    }
    assert m384["bcast"]["decode"] == {"lang_bcast_rows_f16": 162}
    assert m384["l2norm"]["prefill"] == {"lang_l2norm_f16": 36}
    assert m384["l2norm"]["decode"] == {"lang_l2norm_f16": 36}
    assert m384["slice"]["prefill"] == {"lang_slice_last_f16": 252}
    assert m384["transpose"]["prefill"] == {
        "lang_transpose_nbc_c128_f16": 432,
        "lang_transpose_nbc_c1_f16": 216,
    }
    assert m384["bmm"]["prefill"] == {
        "bmm_fp16_spm_128x128x64_colcol": 108,
        "bmm_fp16_spm_64x64x128_rowrow": 126,
        "bmm_fp16_spm_64x128x64_rowcol": 144,
        "bmm_fp16_spm_64x128x128_rowcol": 216,
    }


def _selected_counts(validation, selected, bucket):
    prefill = Counter()
    decode = Counter()
    exact = validation.source_kernel_exact_counts(bucket)
    for op in selected:
        if op in {"cache", "resident_attention"}:
            continue
        prefill.update(exact[op].get("prefill", {}))
        decode.update(exact[op].get("decode", {}))
    if "binary" in selected:
        prefill["lang_binary_add_f16"] = 1
        decode["lang_binary_mul_f16"] = 1
    if "resident_attention" in selected:
        prefill.update({
            "kcache_insert_d256_f16": 6,
            "vcache_insert_staged_d256_f16": 6,
            "causal_sdpa_prefix_spm_d256_f16": 6,
        })
    elif "cache" in selected:
        prefill.update({
            "kcache_insert_d256_f16": 6,
            "vcache_insert_d256_f16": 6,
        })
    return prefill, decode


def test_cache_and_resident_coverage_are_bucket_exact():
    validation = _load_module()
    selected = ("cache", "resident_attention")
    # Every physical bucket requires the complete resident source chain.
    for bucket in validation.ALL_BUCKETS:
        counts, decode = _selected_counts(validation, selected, bucket)
        bucket_report = validation.source_coverage(
            selected, bucket, counts, decode)
        assert bucket_report["passed"]
        assert bucket_report["operators"]["cache"]["eligible"]
    assert not validation.source_coverage(selected, 320, {}, {})["passed"]
    partial = validation.source_coverage(
        selected, 320, {"kcache_insert_d256_f16": 6}, {}
    )
    assert not partial["passed"]
    counts, decode = _selected_counts(validation, selected, 320)
    for release in ("llama_insert_vcache_multiwarp_v16",
                    "llm_fp16_32b_prefill_flash_attn_univ_dp"):
        residual = validation.source_coverage(
            selected, 320, {**counts, release: 6}, decode)
        assert not residual["passed"]
        assert not residual["attention_route"]["passed"]

    resident_counts, resident_decode = _selected_counts(
        validation, selected, 384
    )
    resident = validation.source_coverage(
        selected, 384, resident_counts, resident_decode
    )
    assert resident["passed"]
    assert resident["operators"]["resident_attention"]["eligible"]
    assert resident["operators"]["cache"]["passed"]

    cache_counts, cache_decode = _selected_counts(
        validation, ("cache",), 384
    )
    assert "causal_sdpa_d256_f16" not in cache_counts
    cache_only = validation.source_coverage(
        ("cache",), 384, cache_counts, cache_decode
    )
    assert cache_only["passed"]
    assert "ordinary SDPA" in cache_only["operators"]["cache"]["decision"]
    assert "reference" in cache_only["operators"]["cache"]["decision"]
    assert cache_only["ordinary_sdpa_route"][
        "source_kernel_cache_override_disabled"
    ]

    bad_resident = resident_counts.copy()
    bad_resident[validation.ORDINARY_SDPA_KERNEL] = 1
    assert not validation.source_coverage(
        selected, 384, bad_resident, resident_decode
    )["passed"]
    assert not validation.source_coverage(
        ("cache",), 384, cache_counts, cache_decode,
        ordinary_override_disabled=False,
    )["passed"]


def test_all_selector_requires_exact_counts_and_unselected_zero():
    validation = _load_module()
    selected = validation.DEFAULT_ALL_OPS
    prefill, decode = _selected_counts(validation, selected, 384)
    assert validation.source_coverage(selected, 384, prefill, decode)["passed"]
    prefill["bmm_fp16_spm"] = 1
    assert not validation.source_coverage(selected, 384, prefill, decode)["passed"]


def test_ordinary_sdpa_source_override_is_absent():
    validation = _load_module()
    assert validation.ordinary_sdpa_source_override_disabled()
    assert not validation.ordinary_sdpa_source_override_disabled(
        'std::make_pair("causal_sdpa_d256_f16", true)'
    )


def test_artifacts_must_be_strict_campaign_subdirectories():
    validation = _load_module()
    validation.ensure_campaign_artifact_path(Path("/mnt/nvme/miyaa/work/tmp/evidence"))
    for path in (
        Path("/mnt/nvme/miyaa/work/tmp"), ROOT / "evidence",
        Path("/mnt/nvme/miyaa/not-campaign"),
    ):
        with pytest.raises(ValueError, match="strict subdirectories"):
            validation.ensure_campaign_artifact_path(path)


def test_candidate_artifact_paths_require_existing_disjoint_gold(tmp_path):
    validation = _load_module()
    assert Path("/mnt/nvme/miyaa/work/tmp") in (tmp_path, *tmp_path.parents)
    gold = tmp_path / "gold"
    output = tmp_path / "candidate"
    gold.mkdir()
    validation.validate_campaign_artifact_paths("candidate", output, gold)

    with pytest.raises(ValueError, match="must already exist"):
        validation.validate_campaign_artifact_paths(
            "candidate", output, tmp_path / "missing-gold"
        )
    for nested_output, nested_gold in (
        (gold, gold),
        (gold / "candidate", gold),
        (tmp_path, gold),
    ):
        with pytest.raises(ValueError, match="distinct, non-nested"):
            validation.validate_campaign_artifact_paths(
                "candidate", nested_output, nested_gold
            )


def test_source_identity_disables_optional_git_locks(tmp_path, monkeypatch):
    validation = _load_module()
    calls = []

    def check_output(command, **kwargs):
        calls.append((command, kwargs))
        return "" if kwargs.get("text") else b""

    monkeypatch.setattr(validation.subprocess, "check_output", check_output)
    identity = validation.source_identity(tmp_path)
    assert identity["root"] == str(tmp_path.resolve())
    assert len(calls) == 4
    assert all(
        kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0"
        for _command, kwargs in calls
    )
    root = str(tmp_path.resolve())
    assert all(
        command[:5] == [
            "git", "-c", f"safe.directory={root}", "-C", root,
        ]
        for command, _kwargs in calls
    )


def _fake_build_identity(tmp_path, validation):
    source_root = tmp_path / "source"
    source_package = source_root / "python/rpu_backend"
    package_root = tmp_path / "package/rpu_backend"
    source_package.mkdir(parents=True)
    package_root.mkdir(parents=True)
    sources = {
        "__init__.py": "from .feature import VALUE\n",
        "feature.py": "VALUE = 7\n",
    }
    for name, contents in sources.items():
        (source_package / name).write_text(contents, encoding="utf-8")
        (package_root / name).write_text(contents, encoding="utf-8")
    native = package_root / "rpu_backend.so"
    native.write_bytes(b"audited-native-extension")
    source = {
        "root": str(source_root),
        "head": "1" * 40,
        "workspace_sha256": "2" * 64,
        "file_count": 17,
        "status": [],
    }
    manifest = {
        "schema": validation.RHINOFORGE_BUILD_IDENTITY_SCHEMA,
        "rhinoforge_source": {
            name: source[name]
            for name in ("head", "workspace_sha256", "file_count", "status")
        },
        "native_extension": {
            "relative_path": native.relative_to(package_root).as_posix(),
            "sha256": validation.sha256(native),
        },
        "python_sources": validation.python_source_identity(source_package),
    }
    manifest_path = package_root / validation.RHINOFORGE_BUILD_IDENTITY_NAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    backend = SimpleNamespace(
        __file__=str(package_root / "__init__.py"),
        _cpp_ext=SimpleNamespace(__file__=str(native)),
    )
    return source_root, package_root, native, source, manifest_path, backend


def test_packaged_build_identity_binds_source_python_and_native(
    tmp_path, monkeypatch,
):
    validation = _load_module()
    source_root, package_root, native, source, manifest_path, backend = (
        _fake_build_identity(tmp_path, validation)
    )
    monkeypatch.setenv("PYTHONPATH", str(package_root.parent))
    identity = validation.imported_package_identity(
        backend, source_root=source_root, rhinoforge_source=source,
    )
    assert identity["build_identity"]["rhinoforge_source"]["head"] == "1" * 40
    assert identity["build_identity"]["native_extension"]["sha256"] == (
        validation.sha256(native)
    )

    original_native = native.read_bytes()
    native.write_bytes(b"stale-native-extension")
    with pytest.raises(RuntimeError, match="native extension differs"):
        validation.imported_package_identity(
            backend, source_root=source_root, rhinoforge_source=source,
        )
    native.write_bytes(original_native)

    feature = package_root / "feature.py"
    feature.write_text("VALUE = 8\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Python sources differ"):
        validation.imported_package_identity(
            backend, source_root=source_root, rhinoforge_source=source,
        )

    feature.write_text("VALUE = 7\n", encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["rhinoforge_source"]["workspace_sha256"] = "3" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="reviewed RhinoForge worktree"):
        validation.imported_package_identity(
            backend, source_root=source_root, rhinoforge_source=source,
        )


def test_packaged_build_identity_is_required_and_strict(tmp_path, monkeypatch):
    validation = _load_module()
    source_root, package_root, _native, source, manifest_path, backend = (
        _fake_build_identity(tmp_path, validation)
    )
    monkeypatch.setenv("PYTHONPATH", str(package_root.parent))
    source["status"] = [" M src/core/rpu_kernel_cache.inc"]
    with pytest.raises(RuntimeError, match="must be clean"):
        validation.validate_rhinoforge_build_identity(
            package_root, package_root / "rpu_backend.so", source_root, source,
        )
    source["status"] = []
    manifest_path.unlink()
    with pytest.raises(RuntimeError, match="lacks a valid"):
        validation.imported_package_identity(
            backend, source_root=source_root, rhinoforge_source=source,
        )


def test_build_identity_generator_matches_verifier_algorithms(tmp_path, monkeypatch):
    validation = _load_module()
    generator = _load_generator()
    assert generator.SCHEMA == validation.RHINOFORGE_BUILD_IDENTITY_SCHEMA
    assert generator.MANIFEST_NAME == validation.RHINOFORGE_BUILD_IDENTITY_NAME
    package = tmp_path / "rpu_backend"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert generator.python_source_identity(package) == (
        validation.python_source_identity(package)
    )

    calls = []

    def check_output(command, **kwargs):
        calls.append((command, kwargs))
        return "" if kwargs.get("text") else b""

    monkeypatch.setattr(generator.subprocess, "check_output", check_output)
    generator.source_identity(tmp_path)
    root = str(tmp_path.resolve())
    assert len(calls) == 4
    assert all(
        command[:5] == [
            "git", "-c", f"safe.directory={root}", "-C", root,
        ]
        and kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0"
        for command, kwargs in calls
    )


def test_build_identity_generator_binds_assembled_package(tmp_path, monkeypatch):
    generator = _load_generator()
    source_root = tmp_path / "source"
    source_package = source_root / "python/rpu_backend"
    package = tmp_path / "package/rpu_backend"
    source_package.mkdir(parents=True)
    package.mkdir(parents=True)
    for root in (source_package, package):
        (root / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    native = package / "rpu_backend.so"
    native.write_bytes(b"native")
    clean_source = {
        "root": str(source_root), "head": "1" * 40,
        "workspace_sha256": "2" * 64, "file_count": 5, "status": [],
    }
    monkeypatch.setattr(generator, "source_identity", lambda _root: clean_source)
    manifest = generator.make_manifest(source_root, package, native)
    assert manifest["native_extension"]["sha256"] == generator.sha256(native)
    assert manifest["python_sources"] == generator.python_source_identity(
        source_package
    )

    (package / "__init__.py").write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Python sources differ"):
        generator.make_manifest(source_root, package, native)


def _maps_line(path: Path, *, inode: int | None = None,
               offset: str = "00000000", device: str | None = None) -> str:
    metadata = path.resolve().stat()
    device = device or f"{os.major(metadata.st_dev):x}:{os.minor(metadata.st_dev):x}"
    # /proc/self/maps preserves the loader's pathname spelling. Keep a symlink
    # alias in the synthetic row while deriving inode/device from its target.
    escaped = str(path.absolute()).replace(" ", r"\040")
    return (
        f"1000-2000 r-xp {offset} {device} "
        f"{metadata.st_ino if inode is None else inode} {escaped}"
    )


def test_mapped_rhino_launch_requires_one_live_expected_inode(tmp_path):
    validation = _load_module()
    launch_root = tmp_path / "launch dir"
    launch_root.mkdir()
    target = launch_root / "librhino_launch.so.1.0.0"
    target.write_bytes(b"launch-library-v1")
    (launch_root / "librhino_launch.so.1").symlink_to(target.name)
    (launch_root / "librhino_launch.so").symlink_to("librhino_launch.so.1")
    maps = "\n".join([
        _maps_line(target), _maps_line(target, offset="00001000"),
        "3000-4000 r-xp 00000000 00:00 1 /lib/libfoo.so.1",
    ])
    identity = validation.mapped_rhino_launch_identity(
        launch_root, maps_text=maps,
    )
    assert identity["path"] == str(target.resolve())
    assert identity["inode"] == target.stat().st_ino
    assert identity["mapping_count"] == 2
    assert identity["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert identity["maps_device"] == {
        "major": os.major(target.stat().st_dev),
        "minor": os.minor(target.stat().st_dev),
    }
    assert identity["stat_device"] == identity["maps_device"]

    with pytest.raises(RuntimeError, match="exactly one"):
        validation.mapped_rhino_launch_identity(launch_root, maps_text="")
    with pytest.raises(RuntimeError, match="stable inode"):
        validation.mapped_rhino_launch_identity(
            launch_root, maps_text=_maps_line(target, inode=0),
        )
    with pytest.raises(RuntimeError, match="path/inode differs"):
        validation.mapped_rhino_launch_identity(
            launch_root,
            maps_text=_maps_line(target, inode=target.stat().st_ino + 1),
        )
    with pytest.raises(RuntimeError, match="stable device identity"):
        validation.mapped_rhino_launch_identity(
            launch_root, maps_text=_maps_line(target, device="00:00"),
        )
    with pytest.raises(RuntimeError, match="inconsistent device identities"):
        validation.mapped_rhino_launch_identity(
            launch_root,
            maps_text="\n".join((
                _maps_line(target, device="08:2a"),
                _maps_line(target, offset="00001000", device="08:2b"),
            )),
        )
    with pytest.raises(RuntimeError, match="deleted after load"):
        validation.mapped_rhino_launch_identity(
            launch_root, maps_text=_maps_line(target) + " (deleted)",
        )

    alias = launch_root / "librhino_launch.so.1"
    with pytest.raises(RuntimeError, match="exactly one"):
        validation.mapped_rhino_launch_identity(
            launch_root,
            maps_text="\n".join((_maps_line(target), _maps_line(alias))),
        )

    old_maps = _maps_line(target)
    replacement = launch_root / "replacement"
    replacement.write_bytes(b"launch-library-v2")
    replacement.replace(target)
    with pytest.raises(RuntimeError, match="path/inode differs"):
        validation.mapped_rhino_launch_identity(
            launch_root, maps_text=old_maps,
        )


def test_mapped_rhino_launch_accepts_mount_view_device_mismatch(
    tmp_path, monkeypatch,
):
    validation = _load_module()
    launch_root = tmp_path / "launch"
    launch_root.mkdir()
    target = launch_root / "librhino_launch.so.1.0.0"
    target.write_bytes(b"launch-library")
    (launch_root / "librhino_launch.so").symlink_to(target.name)
    maps = "\n".join(
        _maps_line(target, offset=f"{offset:08x}", device="08:2a")
        for offset in range(0, 0x4000, 0x1000)
    )

    # Reproduce the board's NFS/mount view: /proc reports backing device 08:2a
    # while stat(2) reports the process namespace's mount device 00:18.
    monkeypatch.setattr(validation.os, "major", lambda _device: 0)
    monkeypatch.setattr(validation.os, "minor", lambda _device: 24)
    identity = validation.mapped_rhino_launch_identity(
        launch_root, maps_text=maps,
    )

    assert identity["path"] == str(target.resolve())
    assert identity["inode"] == target.stat().st_ino
    assert identity["mapping_count"] == 4
    assert identity["maps_device"] == {"major": 8, "minor": 42}
    assert identity["stat_device"] == {"major": 0, "minor": 24}


def test_candidate_wrapper_tears_down_on_failure_and_records_sidecar(
    tmp_path, monkeypatch,
):
    validation = _load_module()
    state = object()
    teardown = {"attempted": True, "passed": True}

    def fail(*args):
        args[-1]["state"] = state
        raise ValueError("injected validation failure")

    monkeypatch.setattr(validation, "_validate_candidate_body", fail)
    monkeypatch.setattr(
        validation, "teardown_candidate",
        lambda actual: teardown if actual is state else None,
    )
    with pytest.raises(ValueError, match="injected validation failure"):
        validation.validate_candidate(
            None, tmp_path, None, None, None, (), (),
        )
    assert validation.json.loads(
        (tmp_path / "teardown.json").read_text(encoding="utf-8")
    ) == teardown


def test_teardown_failure_overrides_a_validation_failure(tmp_path, monkeypatch):
    validation = _load_module()

    def fail(*args):
        args[-1]["state"] = object()
        raise ValueError("primary")

    monkeypatch.setattr(validation, "_validate_candidate_body", fail)
    monkeypatch.setattr(
        validation, "teardown_candidate",
        lambda _state: {"attempted": True, "passed": False, "errors": ["leak"]},
    )
    with pytest.raises(RuntimeError, match="teardown also failed") as raised:
        validation.validate_candidate(
            None, tmp_path, None, None, None, (), (),
        )
    assert isinstance(raised.value.__cause__, ValueError)


def test_validation_harness_is_valid_python_ast():
    ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))


def test_wall_cache_capacity_contract_requires_780_and_49_blocks():
    validation = _load_module()

    class Tensor:
        def __init__(self, shape):
            self.shape = shape

    layer_types = [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(24)
    ]
    tensors = [Tensor((0,)) for _ in range(24)]
    for index in (3, 7, 11, 15, 19, 23):
        tensors[index] = Tensor((1, 57, 1, 16, 8, 16, 16))
    cache = SimpleNamespace(
        max_seq_len=780, allocated_max_seq_len=912,
        k_caches=tensors, v_caches=list(tensors),
    )
    state = SimpleNamespace(max_seq_len=780)
    assert validation.validate_wall_cache_capacity(
        state, cache, layer_types
    )["passed"]
    cache.k_caches[3] = Tensor((1, 48, 1, 16, 8, 16, 16))
    with pytest.raises(RuntimeError, match="capacity contract"):
        validation.validate_wall_cache_capacity(state, cache, layer_types)


def test_contract_names_fp32_as_truth_and_reference_as_nonnumeric():
    validation = _load_module()
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert validation.GOLD_SCHEMA.endswith("-v1")
    assert validation.RECEIPT_SCHEMA.endswith("-v1")
    assert "CPU FP32 anchor is the only numerical truth" in source
    assert "release operators are never numerical truth" in source
    assert "first_failing_layer" in source
    assert "dump_replay_plan" in source
    assert '"boot_id": boot_id()' in source
    assert '"board_used": args.command == "candidate"' in source
    assert validation.boot_id()
    assert "a1_build_ascending" in source
    assert "b_replay_descending" in source
    assert "a2_replay_ascending" in source
    assert "teardown_candidate(state)" in source


def test_binary_source_coverage_requires_complete_two_stage_replacement():
    validation = _load_module()
    names = validation.CATALOG_KERNELS["binary"]
    prefill = {names[0]: 1}
    decode = {names[2]: 1}
    good = validation.source_coverage(("binary",), 384, prefill, decode)
    assert good["passed"] and good["binary_route"]["passed"]
    missing = validation.source_coverage(
        ("binary",), 384, {**prefill, "binary_sameshape": 1}, decode
    )
    assert not missing["passed"]
    absent = validation.source_coverage(("binary",), 384, prefill, {})
    assert not absent["passed"]
    unselected = validation.source_coverage((), 384, prefill, {})
    assert not unselected["passed"]


def test_scalar_source_coverage_requires_exact_two_stage_replacement():
    validation = _load_module()
    name = validation.CATALOG_KERNELS["scalar"][0]
    prefill = {name: 36}
    decode = {name: 36}
    good = validation.source_coverage(("scalar",), 384, prefill, decode)
    assert good["passed"] and good["scalar_route"]["passed"]
    missing = validation.source_coverage(
        ("scalar",), 384, {**prefill, "binary_scalar": 1}, decode
    )
    assert not missing["passed"]
    absent = validation.source_coverage(("scalar",), 384, prefill, {})
    assert not absent["passed"]
    unselected = validation.source_coverage((), 384, prefill, decode)
    assert not unselected["passed"]


def test_unary_source_coverage_replaces_both_release_programs():
    validation = _load_module()
    name = validation.CATALOG_KERNELS["unary"][0]
    prefill = {name: 240}
    decode = {name: 174}
    good = validation.source_coverage(("unary",), 384, prefill, decode)
    assert good["passed"] and good["unary_route"]["passed"]
    residual = validation.source_coverage(
        ("unary",), 384, {**prefill, "unary_softplus": 1}, decode
    )
    assert not residual["passed"]
    absent = validation.source_coverage(("unary",), 384, prefill, {})
    assert not absent["passed"]


def test_bcast_and_l2norm_coverage_require_zero_release_programs():
    validation = _load_module()
    counts = validation.source_kernel_exact_counts(384)
    prefill = {**counts["bcast"]["prefill"], **counts["l2norm"]["prefill"]}
    decode = {**counts["bcast"]["decode"], **counts["l2norm"]["decode"]}
    selected = ("bcast", "l2norm")
    good = validation.source_coverage(selected, 384, prefill, decode)
    assert good["passed"]
    assert good["bcast_route"]["passed"] and good["l2norm_route"]["passed"]
    for release in ("binary_Nx1_NxC_tileC", "binary_1xC_NxC_v16_batch",
                    "binary_Bx1xC_BxNxC_tileN_bopa"):
        residual = validation.source_coverage(
            selected, 384, {**prefill, release: 1}, decode)
        assert not residual["passed"] and not residual["bcast_route"]["passed"]
    residual = validation.source_coverage(
        selected, 384, prefill, {**decode, "l2norm": 1})
    assert not residual["passed"] and not residual["l2norm_route"]["passed"]
    unselected = validation.source_coverage((), 384, prefill, decode)
    assert not unselected["passed"]
