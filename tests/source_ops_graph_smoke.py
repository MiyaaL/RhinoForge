"""Run the optional native Graph test hook under an externally held board lease.

Build with RPU_BUILD_SOURCE_OPS_GRAPH_TEST=ON. Run in separate processes with
RPU_SOURCE_OPS unset, gelu, layernorm, and gelu,layernorm, and set the matching
RPU_KERNEL_LIB_PATH before Python starts. Use the Python/Torch used to build it.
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
    parser.add_argument(
        "--action-prefix", action="store_true",
        help="Run the Action Prefix partial-fast-replay A/B/A lifecycle hook",
    )
    args = parser.parse_args()
    if sum((args.rmsnorm, args.embedding_guard, args.action_prefix)) > 1:
        parser.error("board hook selectors are mutually exclusive")
    import torch  # Load the extension's Torch dependencies before dlopen.

    if args.action_prefix:
        # This hook specifically guards the partial-skip register-sync case.
        # Set it before the first Graph BUILD so an old
        # op_stream_fully_skipped_ implementation cannot pass accidentally.
        import os
        os.environ["RPU_FASTREPLAY_SKIP_SYNC"] = "1"
        # The Action Prefix hook allocates PrivateUse1 tensors directly.  Load
        # the Python package first so it renames and registers the backend;
        # ctypes-only loading is sufficient for the older hooks, but leaves
        # PrivateUse1 unnamed and allocation fails before the test reaches the
        # retained Graph.
        import rpu_backend

        if not rpu_backend._cpp_loaded:
            raise RuntimeError("rpu_backend native extension was not loaded")

    native = ctypes.CDLL(str(args.native.resolve(strict=True)), mode=ctypes.RTLD_GLOBAL)
    if args.rmsnorm:
        hook = native.rpu_test_source_rmsnorm_graph
    elif args.embedding_guard:
        hook = native.rpu_test_embedding_graph_guard
    elif args.action_prefix:
        hook = native.rpu_test_action_prefix_graph
    else:
        hook = native.rpu_test_source_ops_graph
    hook.argtypes = []
    hook.restype = ctypes.c_int
    return hook()


if __name__ == "__main__":
    raise SystemExit(main())
