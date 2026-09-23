"""Run an optional native Graph test hook under an externally held board lease.

Build with RPU_BUILD_SOURCE_OPS_GRAPH_TEST=ON and set the source selector and
matching RPU kernel library before Python starts. Use the Python/Torch used to
build the extension. The AllReduce hook writes a structured JSON report and
covers all H2048 buckets in one six-entry Graph cache.
"""
import argparse
import ctypes
from pathlib import Path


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
        hook = native.rpu_test_source_allreduce_graph
        hook.argtypes = [ctypes.c_char_p, ctypes.c_int]
        hook.restype = ctypes.c_int
        return hook(
            str(args.report.resolve()).encode(),
            int(args.producer_before_allreduce),
        )
    else:
        hook = native.rpu_test_source_ops_graph
    hook.argtypes = []
    hook.restype = ctypes.c_int
    return hook()


if __name__ == "__main__":
    raise SystemExit(main())
