"""Run an optional native Graph test hook under an externally held board lease.

Build with RPU_BUILD_SOURCE_OPS_GRAPH_TEST=ON and set the source selector and
matching RPU kernel library before Python starts. Use the Python/Torch used to
build the extension. The AllReduce hook writes a structured JSON report and
covers all H2048 buckets in one six-entry Graph cache.
"""
import argparse
import ctypes
import json
from pathlib import Path
import secrets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--rmsnorm", action="store_true", help="Run the eight-core RMSNorm lifecycle hook")
    parser.add_argument(
        "--embedding-guard", action="store_true",
        help="Verify gather_embedding_padded rejects active Graph before side effects",
    )
    parser.add_argument("--causal-cache", action="store_true", help="Run the D256/M384 K/V cache lifecycle hook")
    parser.add_argument(
        "--allreduce", action="store_true",
        help="Run six-bucket H2048 source AllReduce 48-occurrence Graph isolation",
    )
    parser.add_argument(
        "--producer-before-allreduce", action="store_true",
        help="Add a source fill producer immediately before every AllReduce occurrence",
    )
    parser.add_argument(
        "--report", type=Path,
        help="AllReduce JSON report path (required with --allreduce)",
    )
    args = parser.parse_args()
    if sum((args.rmsnorm, args.embedding_guard, args.causal_cache, args.allreduce)) > 1:
        parser.error("select at most one hook")
    if args.producer_before_allreduce and not args.allreduce:
        parser.error("--producer-before-allreduce requires --allreduce")
    if args.allreduce != (args.report is not None):
        parser.error("--allreduce requires --report, and --report is AllReduce-only")
    import torch  # Load the extension's Torch dependencies before dlopen.

    native = ctypes.CDLL(str(args.native.resolve(strict=True)), mode=ctypes.RTLD_GLOBAL)
    if args.rmsnorm:
        hook = native.rpu_test_source_rmsnorm_graph
    elif args.embedding_guard:
        hook = native.rpu_test_embedding_graph_guard
    elif args.causal_cache:
        hook = native.rpu_test_source_causal_cache_graph
    elif args.allreduce:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.unlink(missing_ok=True)
        run_nonce = secrets.token_hex(16)
        hook = native.rpu_test_source_allreduce_graph
        hook.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
        hook.restype = ctypes.c_int
        status = hook(
            str(args.report.resolve()).encode(),
            int(args.producer_before_allreduce),
            run_nonce.encode(),
        )
        if status != 0:
            return status
        try:
            report = json.loads(args.report.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"AllReduce hook returned success without a valid fresh report: {error}"
            ) from error
        expected_producer = bool(args.producer_before_allreduce)
        if (
            report.get("schema") != "rhinoforge_source_allreduce_graph_smoke_v2"
            or report.get("run_nonce") != run_nonce
            or report.get("passed") is not True
            or report.get("producer_before_allreduce") is not expected_producer
            or report.get("arm_count") != 3
        ):
            raise RuntimeError(
                "AllReduce hook report failed schema/nonce/pass/producer/arm validation"
            )
        return 0
    else:
        hook = native.rpu_test_source_ops_graph
    hook.argtypes = []
    hook.restype = ctypes.c_int
    return hook()


if __name__ == "__main__":
    raise SystemExit(main())
