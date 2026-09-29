#!/usr/bin/env python3
"""Private, bounded Wall language fusion smoke. Run under the canonical board lease.

This is an equality/lifecycle/SPM gate, not an independent model accuracy gate.
Use a fresh process and the same admitted package/operator assets for fusion=0/1.
Artifacts contain checkpoint-derived activations and remain outside the repo.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 384
HIDDEN = 2048


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verifier():
    path = ROOT / "tests/lang_source_integration_validation.py"
    spec = importlib.util.spec_from_file_location("wall_lang_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run(args):
    # Keep runtime imports after CLI parsing; --help and py_compile are board-free.
    import torch
    import rpu_backend as backend
    from rpu_backend.adapters.wall_qwen35.checkpoint import preflight_wall_qwen35_checkpoint
    from rpu_backend.adapters.wall_qwen35.preprocessing import MAX_SEQ_LENGTH
    from rpu_backend.adapters.wall_qwen35.runtime import _configure_prefill_chunks
    from rpu_backend.adapters.qwen3_5 import Qwen3_5Cache
    from rpu_backend.adapters.qwen3_5.text import (
        install_qwen3_5_text_for_rpu, run_qwen3_5_text,
    )

    v = verifier()
    if os.environ.get("RPU_SOURCE_OPS") != "1":
        raise RuntimeError("Run with the campaign's explicit RPU_SOURCE_OPS=1 selection")
    if os.environ.get("RPU_QWEN35_LANG_FUSION") not in ("0", "1"):
        raise RuntimeError("Set RPU_QWEN35_LANG_FUSION explicitly to 0 or 1")
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        raise RuntimeError("Sensitive smoke artifacts must remain outside the repository")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(output, 0o700)
    report = {
        "schema": "wall-qwen35-model384-smoke-v1",
        "role": "same-dtype fusion equality, maximum-bucket SPM, state and Graph lifecycle; no model FP32 gold",
        "physical_rows": BUCKET, "logical_rows": {"a": 382, "b": 383},
        "script_sha256": digest(__file__),
        "canonical_verifier_sha256": digest(v.__file__),
        "backend_path": str(Path(backend.__file__).resolve()),
        "environment": {name: os.environ.get(name) for name in (
            "RPU_SOURCE_OPS", "RPU_QWEN35_LANG_SOURCE_OPS", "RPU_QWEN35_LANG_FUSION",
            "RPU_OPS_LIBRARY", "RPU_KERNEL_LIB_PATH", "RHINO_LAUNCH_LIB_DIR",
        )},
        "graphs": [], "artifacts": {}, "passed": False,
    }
    state = None
    retained = []
    artifact_hashes = {}

    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    def save(name, tensors):
        hashes = {}
        for key, value in tensors.items():
            require(value.device.type == "cpu", f"{name}/{key}: snapshot is not CPU")
            require(bool(torch.isfinite(value).all()), f"{name}/{key}: non-finite snapshot")
            hashes[key] = {"shape": list(value.shape), "dtype": str(value.dtype),
                           "sha256": v.tensor_hash(value)}
        torch.save(tensors, output / (name + ".pt"))
        os.chmod(output / (name + ".pt"), 0o600)
        report["artifacts"][name] = hashes
        artifact_hashes[name] = hashes

    def snapshot_cache():
        tensors = {}
        for kind, values in (("recurrent", cache.recurrent_states), ("conv", cache.conv_states)):
            for index, value in enumerate(values):
                if value is not None and value.numel():
                    tensors[f"{kind}_L{index}"] = value.detach().cpu().clone()
        require(sum(key.startswith("recurrent_") for key in tensors) == 18,
                "Expected 18 live GDN recurrent states")
        require(sum(key.startswith("conv_") for key in tensors) == 18,
                "Expected 18 live convolution states")
        return tensors

    def capture(name, value, rows):
        cpu, contract = v._cpu_output(value, (1, rows, HIDDEN))
        require(contract["passed"], f"{name}: output shape/dtype/storage/finite contract")
        tensors = snapshot_cache()
        tensors["output"] = cpu
        save(name, tensors)
        retained.append((name, value, cpu.clone()))

    def equal_artifacts(left, right):
        require(artifact_hashes[left] == artifact_hashes[right],
                f"Exact repeated-input/state comparison failed: {left} vs {right}")

    try:
        # Public exact-checkpoint admission happens before full weight loading.
        admitted = preflight_wall_qwen35_checkpoint(args.checkpoint)
        report["checkpoint"] = v.checkpoint_identity(admitted)
        require(MAX_SEQ_LENGTH == v.WALL_MAX_SEQ_LENGTH == 780, "Wall profile maximum changed")
        text_model, top_config, parameters = v.load_language_model(args.checkpoint, admitted)
        cases = v.make_fixtures(text_model, (BUCKET,))
        report["language_parameter_manifest"] = parameters
        save("fixtures", {f"{case}_{key}": value for case, row in cases.items()
                          for key, value in row.items()})
        # Mirror install_candidate, retaining the already loaded clean CPU model.
        # make_fixtures has released embed_tokens; weights transform exactly once.
        install_qwen3_5_text_for_rpu(text_model, top_config, max_seq_len=MAX_SEQ_LENGTH,
                                   _cpu_stage_weights=True)
        state = text_model._rpu_qwen3_5
        _configure_prefill_chunks(state, optimized=True)
        state.prefill_graph_cache = backend.graph.GraphCache(max_entries=1, require_single_segment=True)
        state.prefill_graph_sig = None
        state.prefill_bucket_sizes = (BUCKET,)
        state.prefill_graph_op_id = "rpu_wall_qwen35_lang_e2e"
        state.prefill_rope_cache = None
        cache = Qwen3_5Cache.from_config(top_config.text_config, max_seq_len=MAX_SEQ_LENGTH)
        report["cache_capacity"] = v.validate_wall_cache_capacity(state, cache, top_config.text_config.layer_types)
        prefix_slot = torch.zeros((1, BUCKET, HIDDEN), dtype=torch.float16, device="rpu")
        decode_slot = torch.zeros((1, 1, HIDDEN), dtype=torch.float16, device="rpu")
        prefill_signature = None
        debug_signature = None
        decode_call = 0

        def prefill(label, case, index, debug=False):
            nonlocal prefill_signature, debug_signature
            logical = report["logical_rows"][case]
            print(f"model384 {label}: valid={logical} debug={int(debug)}", flush=True)
            cache.reset()
            require(int(cache.position) == 0, "Fresh cache position is not zero")
            require(v._prepare_prefix_slot(prefix_slot, cases[case]["prefix"], logical), "Prefix staging failed")
            value = run_qwen3_5_text(text_model, prefix_slot, cache, valid_input_len=logical)
            require(int(cache.position) == logical, "Prefill advanced cache by padded length")
            require(v._prefix_slot_matches(prefix_slot, cases[case]["prefix"], logical), "Prefill mutated input")
            active_cache = state.prefill_debug_graph_cache if debug else state.prefill_graph_cache
            signature = state.prefill_debug_graph_sig if debug else state.prefill_graph_sig
            prior = debug_signature if debug else prefill_signature
            require(prior is None or signature == prior, "Mutable valid length changed Graph signature")
            if debug:
                debug_signature = signature
            else:
                prefill_signature = signature
            graph = v.graph_state(active_cache, signature, expected_size=1, expected_replays=index)
            require(graph["passed"], f"{label}: Graph BUILD/REPLAY/invariant gate failed")
            graph.update(label=label, debug=debug, position=int(cache.position))
            report["graphs"].append(graph)
            plan = getattr(text_model, "_rpu_last_execution_plan", {})
            require(plan.get("stage") == "prefill" and plan.get("execution_len") == BUCKET
                    and plan.get("bucket_len") == BUCKET and plan.get("chunk_size") == BUCKET
                    and plan.get("logical_len") == logical,
                    f"{label}: exact whole-384 execution plan was not honored: {plan}")
            report.setdefault("execution_plans", {})[label] = dict(plan)
            capture(label + "_prefill", value, logical)
            if debug:
                tensors = v.debug_layers(BUCKET, logical)
                require(torch.equal(tensors["final"], retained[-1][2]), "Debug final differs from returned output")
                save(label + "_debug", tensors)
                del tensors
                gc.collect()

        def decode_pair(label, case):
            nonlocal decode_call
            logical = report["logical_rows"][case]
            for step in range(2):
                source = cases[case]["decode"][:, step:step + 1]
                decode_slot.copy_(source)
                value = run_qwen3_5_text(text_model, decode_slot, cache)
                require(torch.equal(decode_slot.cpu(), source), "Decode mutated input")
                require(int(cache.position) == logical + step + 1, "Decode cache position mismatch")
                entries = list(state.graph_cache.snapshot())
                require(len(entries) == 1, "Decode GraphCache must retain one signature")
                graph = v.graph_state(state.graph_cache, entries[0].signature,
                                      expected_size=1, expected_replays=decode_call)
                require(graph["passed"], f"{label}: decode Graph lifecycle gate failed")
                graph.update(label=f"{label}_decode{step + 1}", position=int(cache.position))
                report["graphs"].append(graph)
                capture(f"{label}_decode{step + 1}", value, 1)
                decode_call += 1

        with torch.inference_mode():
            torch.rpu.set_debug_export(False)
            torch.rpu.clear_debug_tensors()
            for index, (label, case) in enumerate((("a1", "a"), ("b", "b"), ("a2", "a"))):
                prefill(label, case, index)
                decode_pair(label, case)
            for stage in ("prefill", "decode1", "decode2"):
                equal_artifacts("a1_" + stage, "a2_" + stage)
            require(artifact_hashes["a1_decode1"]["output"]["sha256"] !=
                    artifact_hashes["b_decode1"]["output"]["sha256"], "Changed input did not change decoded output")
            _, production_kernels = v.dump_plan(state.prefill_graph_cache, prefill_signature,
                                                output / "production-prefill.replay-plan.txt")
            report["production_prefill_kernels"] = dict(production_kernels)

            torch.rpu.set_debug_export(True)
            for index, (label, case, production) in enumerate((
                ("debug_a1", "a", "a1"), ("debug_b", "b", "b"), ("debug_a2", "a", "a2"),
            )):
                torch.rpu.clear_debug_tensors()
                prefill(label, case, index, debug=True)
                equal_artifacts(label + "_prefill", production + "_prefill")
            equal_artifacts("debug_a1_debug", "debug_a2_debug")
            _, debug_kernels = v.dump_plan(state.prefill_debug_graph_cache, debug_signature,
                                           output / "debug-prefill.replay-plan.txt")
            report["debug_prefill_kernels"] = dict(debug_kernels)

            # Toggle back and prove the original production graph still replays.
            torch.rpu.set_debug_export(False)
            torch.rpu.clear_debug_tensors()
            prefill("off_again_a", "a", 3)
            decode_pair("off_again_a", "a")
            for stage in ("prefill", "decode1", "decode2"):
                equal_artifacts("a1_" + stage, "off_again_a_" + stage)
            decode_entries = list(state.graph_cache.snapshot())
            _, decode_kernels = v.dump_plan(state.graph_cache, decode_entries[0].signature,
                                            output / "decode.replay-plan.txt")
            report["decode_kernels"] = dict(decode_kernels)
            for name, value, original in retained:
                require(torch.equal(value.detach().cpu(), original), f"Retained RPU output storage changed: {name}")
            report["retained_output_storage_passed"] = True
            report["a_b_a_exact_passed"] = True
            report["debug_on_off_exact_passed"] = True
            report["numeric_gate"] = "Not evaluated against a model FP32 anchor; compare this receipt with fusion=0/1"
            report["passed"] = True
    except BaseException as error:
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if state is not None:
            report["teardown"] = v.teardown_candidate(state)
            report["passed"] = report["passed"] and report["teardown"]["passed"]
        write_json(output / "receipt.json", report)
    require(report["passed"], "Smoke teardown failed")
    print(json.dumps({"passed": True, "receipt": str(output / "receipt.json")}), flush=True)


def compare(args):
    import torch
    left = json.loads((args.baseline / "receipt.json").read_text())
    right = json.loads((args.candidate / "receipt.json").read_text())
    report = {"schema": "wall-qwen35-model384-equality-v1", "baseline": str(args.baseline),
              "candidate": str(args.candidate), "same_dtype_exact": True, "artifacts": {}}
    if not left["passed"] or not right["passed"]:
        raise RuntimeError("Both smoke receipts must pass before cross-run comparison")
    if left["checkpoint"] != right["checkpoint"]:
        raise RuntimeError("Checkpoint identities differ")
    if left["language_parameter_manifest"] != right["language_parameter_manifest"]:
        raise RuntimeError("Language parameter identities differ")
    if set(left["artifacts"]) != set(right["artifacts"]):
        raise RuntimeError("Artifact coverage differs")
    for name in sorted(left["artifacts"]):
        lvalues = torch.load(args.baseline / (name + ".pt"), map_location="cpu", weights_only=True)
        rvalues = torch.load(args.candidate / (name + ".pt"), map_location="cpu", weights_only=True)
        if set(lvalues) != set(rvalues):
            raise RuntimeError(f"{name}: tensor keys differ")
        rows = {}
        for key, lhs in lvalues.items():
            rhs = rvalues[key]
            shape_dtype = lhs.shape == rhs.shape and lhs.dtype == rhs.dtype
            exact = shape_dtype and torch.equal(lhs, rhs)
            rows[key] = {"exact": exact, "shape_dtype_equal": shape_dtype,
                         "max_abs": float((lhs.float() - rhs.float()).abs().max()) if shape_dtype else None}
            report["same_dtype_exact"] &= exact
        report["artifacts"][name] = rows
        del lvalues, rvalues
        gc.collect()
    report["passed"] = report["same_dtype_exact"]
    write_json(args.output, report)
    print(json.dumps({"passed": report["passed"], "receipt": str(args.output)}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    smoke = commands.add_parser("run")
    smoke.add_argument("--checkpoint", type=Path, default=Path("/mnt/nvme/miyaa/work/ckpt/0_200000"))
    smoke.add_argument("--output", type=Path, required=True)
    equality = commands.add_parser("compare")
    equality.add_argument("--baseline", type=Path, required=True)
    equality.add_argument("--candidate", type=Path, required=True)
    equality.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "compare":
        return compare(args)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
