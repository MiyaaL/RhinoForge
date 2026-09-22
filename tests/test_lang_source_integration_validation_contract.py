import importlib.util
import math
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tests/lang_source_integration_validation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_lang_source_integration_validation_contract", MODULE_PATH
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


def test_process_selectors_are_strict_and_all_excludes_compact_qkv():
    validation = _load_module()
    selected = validation.require_canonical_selector("candidate", "lang", "all")
    assert selected == validation.DEFAULT_ALL_OPS
    assert "qkv" in selected
    assert "compact_qkv" not in selected
    assert validation.require_canonical_selector("gold", "", "") == ()

    for source, language in (
        ("", "all"), ("vision,lang", "all"), ("lang", ""),
        ("lang", "qkv,qkv"), ("lang", "qkv,compact_qkv"),
        ("lang", "all,o"), ("lang", "resident_attention"),
    ):
        with pytest.raises(RuntimeError):
            validation.require_canonical_selector(
                "candidate", source, language
            )
    with pytest.raises(RuntimeError):
        validation.require_canonical_selector("gold", "lang", "qkv")


def test_campaign_temp_and_graph_budget_fail_closed(tmp_path):
    validation = _load_module()
    assert validation.require_campaign_tmp("/mnt/miyaa/tmp") == Path(
        "/mnt/miyaa/tmp"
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


def test_plan_parser_and_conv_coverage_require_prefill_and_decode():
    validation = _load_module()
    plan = "\n".join((
        "kind=Kernel grid=1 kernel=causal_depthwise_conv1d_prefill_f16",
        "kind=Kernel grid=1 kernel=causal_depthwise_conv1d_prefill_f16",
        "kind=Kernel grid=1 kernel=unrelated_reference",
    ))
    prefill = validation.parse_plan_kernels(plan)
    assert prefill["causal_depthwise_conv1d_prefill_f16"] == 2

    missing = validation.source_coverage(("conv",), 320, prefill, {})
    assert not missing["passed"]
    complete = validation.source_coverage(
        ("conv",), 320, prefill,
        {"causal_depthwise_conv1d_step_f16": 1},
    )
    assert complete["passed"]


def test_cache_and_resident_coverage_are_bucket_exact():
    validation = _load_module()
    selected = ("cache", "resident_attention")
    fallback = validation.source_coverage(selected, 320, {}, {})
    assert fallback["passed"]
    assert not fallback["operators"]["cache"]["eligible"]
    assert "fallback" in fallback["operators"]["cache"]["decision"]

    out_of_envelope = validation.source_coverage(
        selected, 320, {"kcache_insert_d256_f16": 1}, {}
    )
    assert not out_of_envelope["passed"]

    resident_counts = {
        name: 1 for name in validation.CATALOG_KERNELS["resident_attention"]
    }
    resident = validation.source_coverage(selected, 384, resident_counts, {})
    assert resident["passed"]
    assert resident["operators"]["resident_attention"]["eligible"]
    assert resident["operators"]["cache"]["passed"]

    cache_counts = {
        name: 1 for name in validation.CATALOG_KERNELS["cache"]
    }
    assert "causal_sdpa_d256_f16" not in cache_counts
    cache_only = validation.source_coverage(("cache",), 384, cache_counts, {})
    assert cache_only["passed"]
    assert "ordinary SDPA remains" in cache_only["operators"]["cache"]["decision"]


def test_artifacts_cannot_be_written_inside_source_tree():
    validation = _load_module()
    with pytest.raises(ValueError, match="outside"):
        validation.ensure_external_output(ROOT / "evidence")
    validation.ensure_external_output(Path("/mnt/miyaa/tmp/evidence"))


def test_contract_names_fp32_as_truth_and_reference_as_nonnumeric():
    validation = _load_module()
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert validation.GOLD_SCHEMA.endswith("-v1")
    assert validation.RECEIPT_SCHEMA.endswith("-v1")
    assert "CPU FP32 anchor is the only numerical truth" in source
    assert "release operators are never numerical truth" in source
    assert "first_failing_layer" in source
    assert "dump_replay_plan" in source
