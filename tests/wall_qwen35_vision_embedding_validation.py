#!/usr/bin/env python3
"""Validate deferred Wall embedding inside the retained source Vision Graph.

Run in a fresh process under the canonical board lease, with RPU_SOURCE_OPS=vision
and the same SDK/native build and Graph budgets as Vision component validation.
The frozen canonical Vision gold is read-only. Only a pointer-free JSON receipt
is written; synthetic vocabulary, inputs and activations remain in process.
This is an exact same-dtype/lifecycle gate, not full-policy task-quality evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
VOCAB_ROWS, HIDDEN, BUCKET = 256277, 2048, 320


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical_verifier():
    path = ROOT / "tests/vision_source_integration_validation.py"
    spec = importlib.util.spec_from_file_location("wall_vision_canonical", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aligned_upload(cpu):
    import torch
    size = cpu.element_size()
    owner = torch.empty(cpu.numel() + 256 // size, dtype=cpu.dtype, device="rpu")
    offset = (-owner.data_ptr() % 256) // size
    result = owner.narrow(0, offset, cpu.numel()).view(cpu.shape)
    require(result.data_ptr() % 256 == 0, "256-byte alignment failed")
    result.copy_(cpu)
    return result


def bit_equal(left, right):
    import torch
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.contiguous().view(torch.uint8),
                            right.contiguous().view(torch.uint8)))


def graph_state(tower, expected_replays, expected_kernels, verifier):
    cache = tower._rpu_vision_graph_cache
    entries = list(cache.snapshot())
    require(len(entries) == 1, "Vision must retain exactly one Graph entry")
    entry = entries[0]
    plan = cache.lookup(tower._rpu_vision_graph_sig).dump_replay_plan()
    kernels = Counter(re.findall(r"\bkind=Kernel\s+[^\n]*?\bkernel=(\S+)", plan))
    state = {
        "size": int(cache.size()), "invariant_ok": bool(cache.cache_invariant_ok()),
        "builds": 1 + int(entry.recapture_count), "replays": int(entry.replay_count),
        "recaptures": int(entry.recapture_count), "segments": int(entry.segment_count),
        "replayable": not bool(entry.non_replayable_reason),
        "kernel_counts": dict(kernels), "kernel_set_sha256": verifier.json_hash(sorted(kernels)),
    }
    require(state["size"] == 1 and state["invariant_ok"] and state["builds"] == 1
            and state["replays"] == expected_replays and state["recaptures"] == 0
            and state["segments"] == 1 and state["replayable"],
            "Vision Graph BUILD/REPLAY lifecycle failed")
    require(set(kernels) == expected_kernels and kernels["gather_embedding_f16"] == 1,
            "Deferred Vision Graph must contain exactly one source gather and the canonical Vision programs")
    return state


def compact_identity(identity):
    return {
        "sources": {name: {key: identity[name][key] for key in ("head", "workspace_sha256")}
                    for name in ("rhinoforge", "rpu_ops")},
        "loaded_rpu_ops": identity["loaded_rpu_ops"],
        "native_files": identity["runtime_files"],
        "environment": identity["runtime_environment"],
        "torch": identity["torch"], "backend_path": identity["rpu_backend_path"],
    }


def validate(args, verifier, manifest, fixtures, report):
    import torch
    tower = None
    retained = []
    try:
        report["stage"] = "install"
        tower = verifier.install_candidate(args, manifest)
        require(tower._rpu_vision_source, "Deferred embedding requires source Vision")
        torch.rpu.set_debug_export(False)
        a, b = fixtures["real_a"], fixtures["real_b"]
        require(torch.equal(a["grid"], b["grid"])
                and tuple(a["grid"].shape) == (3, 3)
                and int(a["grid"].prod(-1).sum()) == 392,
                "This verifier requires the canonical three-image 392-row real fixtures")
        require(not bit_equal(a["pixels_fp16"], b["pixels_fp16"]),
                "A/B fixtures must have different pixel contents")
        counts = (a["grid"].prod(-1) // 4).tolist()
        pixel = aligned_upload(a["pixels_fp16"])
        pixel_pointer = pixel.data_ptr()
        reference = {}
        report["reference"] = {}
        report["stage"] = "nonembedding_vision_reference"
        for name, case in (("real_a", a), ("real_b", b)):
            pixel.copy_(case["pixels_fp16"])
            result = tower(pixel, grid_thw=case["grid"])
            require(verifier.output_contract(result, 392), "Reference Vision output contract failed")
            cpu = verifier.cpu_copy(result)
            require(verifier.comparisons_pass(verifier.compare_outputs(args.gold, name, cpu)),
                    "Nonembedding Vision differs from the frozen canonical gold")
            reference[name] = cpu["pooler_output"].half().contiguous()
            report["reference"][name] = {"canonical_gold_passed": True,
                                        "pooler_sha256": verifier.tensor_hash(reference[name])}
        del result, cpu
        tower._rpu_vision_graph_cache.clear()
        tower._rpu_vision_graph_key = tower._rpu_vision_graph_sig = None

        report["stage"] = "synthetic_vocabulary_upload"
        selected_ids = torch.tensor([0, 1, 7, 42, 65535, 131071, VOCAB_ROWS - 1], dtype=torch.int32)
        columns = (torch.arange(HIDDEN) % 32 - 16).float() / 32
        patterns = torch.stack([(columns + index / 8).half() for index in range(len(selected_ids))])
        cpu_vocab = torch.zeros((VOCAB_ROWS, HIDDEN), dtype=torch.float16)
        cpu_vocab.index_copy_(0, selected_ids.long(), patterns)
        vocab = aligned_upload(cpu_vocab)
        del cpu_vocab
        gc.collect()
        ids = aligned_upload(torch.full((BUCKET,), -1, dtype=torch.int32))
        ids_pointer, vocab_pointer = ids.data_ptr(), vocab.data_ptr()
        report["synthetic_vocabulary"] = {
            "shape": [VOCAB_ROWS, HIDDEN], "dtype": "torch.float16",
            "selected_ids": selected_ids.tolist(), "all_other_rows_zero": True,
            "selected_rows_sha256": verifier.tensor_hash(patterns),
        }
        signature = None
        snapshots = []
        report["cases"] = []
        for turn, (label, case_name, valid, variant) in enumerate((
                ("a1", "real_a", 318, 0), ("b", "real_b", 319, 3),
                ("a2", "real_a", 318, 0))):
            report["stage"] = label
            case = fixtures[case_name]
            pattern_indices = (torch.arange(valid) + variant) % len(selected_ids)
            ids_cpu = torch.full((BUCKET,), -1, dtype=torch.int32)
            ids_cpu[:valid] = selected_ids[pattern_indices]
            require(bool((ids_cpu[:valid] >= 0).all()) and bool((ids_cpu[:valid] < VOCAB_ROWS).all()),
                    "Synthetic token IDs exceed the exact vocabulary")
            ids.copy_(ids_cpu)
            pixel.copy_(case["pixels_fp16"])
            # Shift every image run for B to exercise each mutable destination offset.
            starts = [5 + variant, 64 + variant, 128 + variant]
            expected = torch.zeros((1, BUCKET, HIDDEN), dtype=torch.float16)
            expected[0, :valid] = patterns[pattern_indices]
            image_mask = torch.zeros(BUCKET, dtype=torch.bool)
            offset = 0
            for start, count in zip(starts, counts):
                require(start + count <= valid and not bool(image_mask[start:start + count].any()),
                        "Image spans overlap or extend into padding")
                image_mask[start:start + count] = True
                expected[0, start:start + count] = reference[case_name][offset:offset + count]
                offset += count
            target = aligned_upload(torch.full((1, BUCKET, HIDDEN), -777.0, dtype=torch.float16))
            require(all(target.data_ptr() != old.data_ptr() for old, _ in retained),
                    "Destination storage was reused while an earlier output is retained")
            result = tower(pixel, grid_thw=case["grid"], _rpu_embedding=(vocab, ids),
                           _rpu_embedding_valid_rows=valid, _rpu_fusion_target=target,
                           _rpu_fusion_run_starts=starts)
            require(result.last_hidden_state is None and result.pooler_output is None,
                    "Direct fusion must publish only to the supplied target")
            if signature is None:
                signature = tower._rpu_vision_graph_sig
            require(tower._rpu_vision_graph_sig is signature, "Logical length or IDs changed the Graph signature")
            state = graph_state(tower, turn, verifier.SOURCE_KERNELS | {"gather_embedding_f16"}, verifier)
            actual = target.cpu().clone()
            require(bool(torch.isfinite(actual).all()) and bit_equal(actual, expected),
                    "Deferred embedding/text/image output differs bitwise from the independent composition")
            require(bool(actual[:, valid:].view(torch.uint16).eq(0).all()),
                    "Padding must be bitwise positive zero")
            require(bit_equal(ids.cpu(), ids_cpu) and bit_equal(pixel.cpu(), case["pixels_fp16"]),
                    "Vision mutated IDs or pixels")
            require(ids.data_ptr() == ids_pointer and vocab.data_ptr() == vocab_pointer
                    and pixel.data_ptr() == pixel_pointer, "Stable input storage moved")
            for old, snapshot in retained:
                require(bit_equal(old.cpu(), snapshot), "A later replay changed a retained output")
            retained.append((target, actual.clone()))
            snapshots.append(actual)
            report["cases"].append({
                "label": label, "valid_rows": valid, "physical_rows": BUCKET,
                "image_row_starts": starts, "graph": state,
                "ids_sha256": verifier.tensor_hash(ids_cpu), "output_sha256": verifier.tensor_hash(actual),
                "bitwise_composition_passed": True, "positive_zero_padding_passed": True,
                "immutable_inputs_passed": True, "fresh_destination_passed": True,
                "retained_outputs_passed": True,
            })
            print(json.dumps({"case": label, "passed": True, "replays": state["replays"]}), flush=True)
        require(bit_equal(snapshots[0], snapshots[2]), "A/B/A did not reproduce A bitwise")
        require(not bit_equal(snapshots[0], snapshots[1]), "Changed IDs and pixels did not change B")
        for row, expected in zip(selected_ids.tolist(), patterns):
            require(bit_equal(vocab[row:row + 1].cpu()[0], expected), "Vocabulary read modified a selected row")
        report["a_b_a_passed"] = True
    finally:
        if tower is not None:
            cache = tower._rpu_vision_graph_cache
            cache.clear()
            require(cache.size() == 0 and cache.cache_invariant_ok(), "Vision cache teardown failed")
            for old, snapshot in retained:
                require(bit_equal(old.cpu(), snapshot), "Cache teardown changed a retained output")
            tower._rpu_vision_handle_finalizer()
            report["teardown_passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="defaults to the checkpoint recorded in canonical gold")
    parser.add_argument("--rpu-ops-root", type=Path, default=ROOT.parent / "rpu_ops")
    parser.add_argument("--output", type=Path, required=True, help="fresh JSON file outside the repository")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    for name in ("gold", "checkpoint", "rpu_ops_root", "output"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.threads < 1 or args.output.exists() or args.output == ROOT or ROOT in args.output.parents:
        parser.error("positive threads and a fresh external output file are required")
    verifier = canonical_verifier()
    verifier.require_canonical_selector("validate")
    os.umask(0o077)
    os.environ["QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED"] = "1"
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = {"schema": "rhinoforge-wall-vision-embedding-validation-v1", "passed": False,
              "scope": "same-dtype deferred embedding and Vision Graph lifecycle; no task-quality claim",
              "verifier_sha256": verifier.sha256(__file__),
              "canonical_verifier_sha256": verifier.sha256(verifier.__file__), "stage": "gold"}
    try:
        import torch
        torch.set_num_threads(args.threads)
        manifest, fixtures = verifier.check_gold(args.gold)
        args.checkpoint = args.checkpoint or Path(manifest["checkpoint"]).resolve()
        report["gold_sha256"] = verifier.sha256(args.gold / "gold.json")
        before = compact_identity(verifier.execution_identity(args))
        report["execution_identity"] = before
        with torch.inference_mode():
            validate(args, verifier, manifest, fixtures, report)
        require(compact_identity(verifier.execution_identity(args)) == before,
                "Source or native identity changed during validation")
        require(verifier.sha256(args.gold / "gold.json") == report["gold_sha256"], "Frozen gold changed")
        verifier.check_gold(args.gold)
        report.update(passed=True, stage="complete", workspace_unchanged=True)
    except BaseException as error:
        report["failure_type"] = type(error).__name__
        print(f"Validation failed during {report['stage']}: {error}", file=sys.stderr)
    finally:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"passed": report["passed"], "receipt": str(args.output)}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
