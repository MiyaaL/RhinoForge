from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "source_allreduce_graph_smoke.cpp"
RUNNER = ROOT / "tests" / "source_ops_graph_smoke.py"
CMAKE = ROOT / "src" / "CMakeLists.txt"


def test_source_allreduce_graph_hook_is_wired_and_bounded():
    source = SOURCE.read_text()
    cmake = CMAKE.read_text()
    assert "source_allreduce_graph_smoke.cpp" in cmake
    assert 'rpu_test_source_allreduce_graph' in source
    assert "constexpr unsigned kOccurrences = 48" in source
    assert "constexpr std::array<unsigned, 6> kRows{64, 128, 192, 256, 320, 384}" in source
    assert "SPM_ALLOC.alloc_temporary(maximum_layout.bytes)" in source
    assert "RpuGraphCache cache(kRows.size(), true)" in source
    assert "RpuGraphCache cache(1, true)" in source
    assert "rpu_ops::comm::global_spm_base" in source
    assert "rpu_ops::comm::core_stride_bytes" in source


def test_source_allreduce_graph_models_wall_global_aba_schedule():
    source = SOURCE.read_text()
    assert "six ascending BUILDs; six descending B REPLAYs" in source
    assert "for (std::size_t reverse = kRows.size(); reverse > 0; --reverse)" in source
    assert "execute_bucket(cache, arm.buckets, reverse - 1, 1" in source
    assert "execute_bucket(cache, arm.buckets, i, 2" in source
    assert "effective_input_hash" in source
    assert "A/B/A effective input hash failure" in source
    assert "cache.size() == kRows.size()" in source
    assert "post_global_single_entry_uninstrumented" in source
    assert "production_global_uninstrumented" in source
    assert "global_instrumented_owner_receipt" in source
    assert "instrumented_diagnostic_only_not_original_topology_evidence" in source
    assert "run_all_arms(producer)" in source


def test_source_allreduce_graph_has_full_oracle_and_plan_evidence():
    source = SOURCE.read_text()
    for contract in (
        "outputs differ across cores",
        "mutated input",
        "mutated residual",
        "guard mutation",
        "CPU FP32/tree oracle mismatch",
        "receipt_owner_hashes_fnv1a64",
        'kernel=all_reduce_residual',
        "entry->recapture_count == 0",
        "entry->replay_count == phase",
        "entry->segment_count == 1",
        "cache.cache_invariant_ok()",
    ):
        assert contract in source
    assert "occurrence, false" in source
    assert "capture_call_intent_zero_based_sync_epochs" in source
    assert "50U - occurrence" in source
    assert "capture_call_intent_global_counter_ids" in source
    assert "rpu_launch_spm_copy_ddr_dma" in source
    assert "kOccurrences * cores * kProbeElements" in source
    assert "fixed_dma_plan_count" in source
    assert "entry->data_node_count" in source
    assert "instrumented ? kOccurrences * cores : 0" in source


def test_runner_exposes_allreduce_report_and_optional_producer():
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--allreduce" in completed.stdout
    assert "--producer-before-allreduce" in completed.stdout
    assert "--report" in completed.stdout
    runner = RUNNER.read_text()
    assert "rpu_test_source_allreduce_graph" in runner
    assert "ctypes.c_char_p" in runner
    assert "args.report.unlink(missing_ok=True)" in runner
    assert "secrets.token_hex(16)" in runner
    assert "rhinoforge_source_allreduce_graph_smoke_v2" in runner
    assert 'report.get("run_nonce") != run_nonce' in runner
    assert "ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p" in runner
