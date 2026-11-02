# Operator precision profiles and build-time program selection

## Problem

A caller asks for a quantized weight format that the installed `rpu_ops` library
cannot execute. Two failure modes are possible: a launch that fails late, after
weights have already been transformed, or a silent fallback that records
quantized-profile evidence for a run that actually used FP16. This page fixes
the contract that avoids both.

## Invariants

- FP16 is the served profile. Every admitted model table in
  [model support](../../docs/model_support.md) describes FP16 execution; the
  MXINT8 W8A16 weight paths are candidate profiles with no release claim.
- `rpu_ops` compiles its MXINT8 programs only when built with
  `-DRPU_OPS_BUILD_MXINT8=ON` (or `build_library.py --include-mxint8`). The
  default build embeds 99 of the 128 catalog entries and records the other 29
  names in `build.json` under `excluded_kernels`.
- Kernel presence is a runtime question, not a build receipt question:
  `rpu_ops::has_kernel(name)` answers from the embedded table, so an excluded
  program is absent rather than broken. `kernel_count()` therefore enumerates
  the compiled subset of the `rpu_ops::abi` name table.
- Adapters resolve precision before any weight transformation. When the
  requested precision needs programs the library does not carry, they warn and
  resolve to `fp16`; `RPU_WALL_QWEN35_MXINT8_STRICT=1` turns that fallback back
  into an error for validation runs.
- Recorded run metadata carries the resolved precision, with the requested
  value kept alongside it, so an artifact cannot claim a profile it did not run.
- The same sources must be bit-identical in FP16 regardless of the vendor
  compiler that built the library. Any MXINT8 discrepancy is triaged as
  [P6](../../docs/pitfalls.md#p6--mxint8-w8a16-sites-under-hxcc-110) before a
  kernel edit is considered.

## Failure symptoms

| Symptom | Reading |
|---|---|
| `unknown rpu_ops kernel` from `load_program` | The program is not in this build; probe `has_kernel` first |
| MXINT8 site returns plausible but wrong values | Compiler defect in the quantized programs, not a layout bug |
| Run metadata says `mxint8` but device time matches the FP16 anchor | Fallback happened; check the warning and `requested_precision` |

## Sources

- [Runtime configuration](../../docs/runtime_config.md): precision variables,
  the strict switch, and lifecycle.
- [Porting pitfalls](../../docs/pitfalls.md): P6 and the triage order.
- `rpu_ops/scripts/build_library.py`: catalog validation, exclusion, and the
  `excluded_kernels` receipt field.
- `rpu_ops/include/rpu_ops/library.hpp`: `kernel_count()`, `kernel_name()`, and
  `has_kernel()` contract.
