#!/usr/bin/env python3
"""Board smoke for the RhinoForge action-prefix dispatcher/source launch."""

from __future__ import annotations

import argparse
import gc
import json
import os

import torch


FULL_LAYERS = 6
PREFIX = 299


def _source(kind: int, layer: int) -> torch.Tensor:
    shape = (1, 19, 1, 16, 8, 16, 16)
    values = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.int32)
    values = ((values + 97 * layer + 31 * kind) % 2048 - 1024).half()
    return values.reshape(shape)


def _run_case(source_k_cpu, source_v_cpu, source_k, source_v, bucket: int):
    shape = (1, 22, 1, 16, 8, 16, 16)
    destination_k = [
        torch.full(shape, -3.5, dtype=torch.float16).to("rpu")
        for _ in range(FULL_LAYERS)
    ]
    destination_v = [
        torch.full(shape, -3.5, dtype=torch.float16).to("rpu")
        for _ in range(FULL_LAYERS)
    ]
    torch.ops.rpu.qwen3_5_copy_physical_prefix(
        source_k, source_v, destination_k, destination_v, PREFIX, bucket
    )
    checked = 0
    for layer in range(FULL_LAYERS):
        expected_k = torch.full(shape, -3.5, dtype=torch.float16)
        expected_v = torch.full(shape, -3.5, dtype=torch.float16)
        expected_k[:, :19].copy_(source_k_cpu[layer])
        expected_v[:, :19].copy_(source_v_cpu[layer])
        if bucket != PREFIX:
            block, tail = divmod(PREFIX, 16)
            expected_k[:, block : block + 1, :, :, :, tail:, :].zero_()
            expected_v[:, block : block + 1, :, :, :, :, tail:].zero_()
            block += 1
            expected_k[:, block : bucket // 16].zero_()
            expected_v[:, block : bucket // 16].zero_()
        actual_k = destination_k[layer].cpu()
        actual_v = destination_v[layer].cpu()
        if not torch.equal(actual_k, expected_k):
            raise RuntimeError(f"K mismatch at layer {layer}, bucket {bucket}")
        if not torch.equal(actual_v, expected_v):
            raise RuntimeError(f"V mismatch at layer {layer}, bucket {bucket}")
        checked += actual_k.numel() + actual_v.numel()
    return checked, destination_k, destination_v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    if os.environ.get("RPU_SOURCE_OPS") != "action_prefix":
        raise RuntimeError("smoke requires RPU_SOURCE_OPS=action_prefix")
    import rpu_backend

    extension = rpu_backend._cpp_ext
    if not rpu_backend._cpp_loaded:
        raise RuntimeError("packaged RhinoForge extension was not loaded")
    if not extension._source_action_prefix_enabled():
        raise RuntimeError("native action-prefix selection is disabled")

    source_k_cpu = [_source(0, layer) for layer in range(FULL_LAYERS)]
    source_v_cpu = [_source(1, layer) for layer in range(FULL_LAYERS)]
    source_k = [value.to("rpu") for value in source_k_cpu]
    source_v = [value.to("rpu") for value in source_v_cpu]
    checked = 0
    keepalive = []
    for bucket in (PREFIX, 320):
        count, destination_k, destination_v = _run_case(
            source_k_cpu, source_v_cpu, source_k, source_v, bucket
        )
        checked += count
        keepalive.extend(destination_k)
        keepalive.extend(destination_v)
    for layer in range(FULL_LAYERS):
        if not torch.equal(source_k[layer].cpu(), source_k_cpu[layer]):
            raise RuntimeError(f"source K mutated at layer {layer}")
        if not torch.equal(source_v[layer].cpu(), source_v_cpu[layer]):
            raise RuntimeError(f"source V mutated at layer {layer}")

    print(
        json.dumps(
            {
                "passed": True,
                "selection": "action_prefix",
                "cases": [[PREFIX, PREFIX], [PREFIX, 320]],
                "checked_fp16": checked,
            },
            sort_keys=True,
        )
    )
    del keepalive, destination_k, destination_v, source_k, source_v
    gc.collect()
    extension.shutdown()


if __name__ == "__main__":
    main()
