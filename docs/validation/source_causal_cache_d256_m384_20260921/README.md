# Source D256/M384 K/V cache Graph receipt

This receipt covers the exact source K/V cache insert profile used by the Wall
Qwen3.5 prefill candidate: FP16, `rows=384`, `position=0`, eight KV heads,
`head_dim=256`, and TP8. It validates the RhinoForge wrapper and retained Graph,
not only the standalone `rpu_ops` kernel.

## Result

- One cold BUILD retained one segment with two kernels.
- Twenty subsequent calls used REPLAY with one cache entry and zero recaptures.
- Every invocation checked the complete K and V physical cache payload bit for
  bit against the independent `rpu_ops::causal_attention::cache_insert` oracle.
- The unwritten cache tail, both DDR allocation guards, all eight core-local
  SPM inputs, and every SPM guard remained unchanged.
- The second invocation supplied changed K/V values at the same SPM addresses;
  invocations 3 through 21 restored input A and reproduced output A exactly.
- TensorImpl, StorageImpl, host pointer, RPU device address, SPM allocator
  generation, and SPM addresses stayed fixed for the full BUILD/REPLAY lifetime.
- The boot ID was unchanged and the original post-run kernel-log window was
  empty.

The promotion health rerun is preserved under
[`board-health-rerun-20260921`](board-health-rerun-20260921/capture-manifest.json).
Its capture manifest records the exact payload and `dmesg` argv, both exit
codes, raw boot IDs before and after the payload, the conservatively padded
whole-second kernel-log window, unfiltered and driver-filtered kernel logs, and
SHA-256 for every captured artifact. The payload and `dmesg` both exited zero,
the boot ID remained `74da0af6-6bb1-4546-a9ec-952282fdac65`, and the only
driver-filtered line was the normal `rpu_open` line at process startup; there
were no fault markers. The rerun reproduced BUILD=1, REPLAY=20, one cache
entry, zero recaptures, a true cache invariant, and full A/B/A bit-exactness.

Both board leases record `exit_code=0`. See `result.json` for immutable source,
runtime, binary, asset, lease, test, and promotion-health evidence identities.
The linked SDK was built from
the language integration candidate before its ABI-4 SONAME metadata merge; the
host header/library ABI reported by the test is still ABI 4. Final packaging
must use the ABI-4 CMake/SONAME state already present on `rpu_ops/main`.

This receipt does not claim that Attention staging has been removed. The cache
insert kernels write the required physical DDR layout; an Attention performance
claim still requires a complete Graph path that consumes a retained SPM cache
without hiding its staging cost.
