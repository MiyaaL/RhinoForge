# Wall Qwen3.5 language prefill conv/GDR fusion

The controlled Wall FP16 source path can replace the linear-attention mixer
between `lang_qkv_zba` and `lang_o` with two device programs:
`lang_conv_silu_prefill_f16` and `lang_gdr_prefill_f16`.
The source implementation belongs to the sibling `rpu_ops/kernels/fusion`
repository. RhinoForge owns the validated tensor ABI, SPM layout, mutable
parameters, Graph lifetime and cache DMA.

Set the process-cold `RPU_QWEN35_LANG_FUSION=1` with `RPU_SOURCE_OPS=1`
(or the complete `lang` source selector). `0` retains the unfused comparator.
The Wall open-loop runner enables this by default with its source path;
direct backend use requires the explicit setting.
A narrowed language operator selection is rejected. Both the source SDK and
RhinoForge native extension must be rebuilt; missing fusion programs fail
before model execution. This diagnostic path does not change the model's
numeric-blocked/support status.

The exact profile is batch 1, hidden 2048, TP8, 16 Q/K/V heads, Dk=Dv=128,
convolution width 4, physical rows 64..384 in multiples of 64, and logical
valid rows 1..physical rows. Conv reads immutable projected Q/K/V and old
history, performs convolution and SiLU, zeros its padded outputs, and writes
a separate four-slot cache with the last three real unactivated inputs.
GDR retains the 64-token chunk algorithm and FP16 rounding boundaries,
including Q/K normalization, beta/g, decay/triangular transforms, recurrent
state, and RMSNorm **before** multiplication by SiLU(z).

Initial prefill synthesizes zero state inside the programs. Subsequent chunks
read the existing mutable state-cache DMA. Logical length is rebound on every
Graph traversal, including two requests sharing one physical bucket;
`RPU_WALL_OSS_FAST_REPLAY=1` is rejected because it skips that rebinding.
Scratch has no lifetime across replay. The fusion uses separate live operands instead
of reusing the unfused algorithm's internal phase aliases; its SPM layout is
part of the layout hash. Debug mode retains raw and normalized GDR outputs.
For the pinned hxcc build, the generated program reads the debug scalar from
register 27 while argument metadata lists 32. The public host ABI initializes
both registers; pointer parameters remain at 28/30. The maximum-bucket
integration verifier compares these taps against the unfused path as well
as checking their A/B/A repeatability.

## Theoretical limits

Use decimal units and count a multiply-add as two FLOPs. The supplied
140 GB/s is a DDR bandwidth ceiling; 100 TFLOP/s is a full-chip FP16 matrix
ceiling. Neither specifies SPM, vector, SFU or dependent recurrence throughput.
For the supplied trace's physical length 320:

| Component | Work/traffic | Optimistic division by supplied peak |
|---|---:|---:|
| Width-4 Q/K/V conv, 320 real rows | 15.729 MFLOP | 0.157 microseconds |
| Unique conv weights from DDR | 49,152 bytes | 0.351 microseconds |
| Dense chunk64 GDR matrix products | 922.747 MFLOP | 9.227 microseconds |

Conv work is `2 * valid_rows * 4 * 6144`. The GDR matrix count is
`2 * 16 * rows * (5 * 64 * 128 + 3 * 128^2)`. These exclude vector/SFU,
normalization, scan and triangular-solve overhead. They are optimistic,
algorithm-specific bounds, not attainable latency predictions.

Q/K/V/Z, intermediate matrices, state and output reside in SPM at this
boundary. Dividing their bytes by DDR bandwidth would be incorrect. GDR can
have no compulsory DDR transfer inside this kernel interval; state-cache DMA
is outside it. A physical lower bound needs measured SPM and vector/SFU
throughput, warp occupancy, recurrence dependencies and launch floors as well.
The segmented conv implementation may fetch the same weights for multiple
segments; unique weight traffic assumes perfect reuse. The eight-segment
implementation issues eight weight reads, corresponding to 393,216 bytes
and 2.809 microseconds at 140 GB/s if none is served by a cache.

The input trace has 18 such mixers, 174 Compute calls per mixer and mean
394.958 microseconds between the projection boundaries. The sum is 7.109 ms
of a 38.162 ms prefill trace; eliminating it entirely would give at most a
1.229x whole-prefill speedup on that trace. Projection, full attention, MLP,
AllReduce and cache DMA remain part of the complete model.

## Reference and validation

The existing source conv, norm, scan, BMM and triangular implementations provide
the same-dtype comparator. An independent CPU FP32 token recurrence checks
mathematical outputs/state separately. Primary FLA source provides a mature
chunk formulation and block triangular-solve design:
[FLA chunk Gated Delta Rule](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py).
Its register-pressure caveats also motivate measuring the fused schedule.
No opaque reference reverse engineering was needed for this implementation.

Standalone Launch batch replay is distinct from RhinoForge GraphCache replay.
Required validation includes same-dtype output/state parity, FP32 anchor,
immutable inputs, real-token carry, invalid-tail isolation, changed-input
replays, finite consumed outputs, native two-program census, and one Graph
BUILD followed by stable REPLAY at fixed cache size. Hardware traces and
exported activations stay outside the repository. Final performance evidence
must state whether profiling was enabled and must not substitute host enqueue
time for native Compute duration.

The final local source candidate uses 1,185,792 bytes of GDR scratch per core.
Eight GDR validation cases span all six physical buckets, initial and continued
state, and short logical tails: 25,970,688 same-dtype values compared with
zero bit mismatches, guard changes or immutable-input changes. The independent
FP32 recurrence's maximum output/state absolute errors are 0.005511/0.000304,
within the frozen 0.02 absolute gates. This synthetic operator anchor does
not certify the checkpoint's model accuracy or task quality.
Conv also passes device comparisons across all six buckets, including one-
and two-token tails: zero same-dtype mismatches, exact history/padding, and
unchanged input/history/weights. Its maximum FP32-anchor absolute error is
0.002930 within the separately frozen mixed absolute/relative threshold.

For physical 320, logical 308, standalone native Conv is 15.424 microseconds;
the final GDR's three separate profiled runs are 96.972, 96.465 and 96.797
microseconds. Their component sum is 112.221 microseconds. Unprofiled GDR
host enqueue-and-wait medians are 214.965, 205.119 and 207.004 microseconds
(five warmups, forty samples each); these include host overhead and must not
be compared directly with native Compute durations. The matrix-only GDR
bound remains about 10.5 times below measured native time: this work does
not establish proximity to the hardware limit.

## Final installed-model validation (2026-09-29)

The installed source library and native backend pass the recorded two-request
Wall run with common input noise. All three saved prediction arrays are
exactly equal to the unfused baseline (maximum absolute difference 0).
The 384-row A382/B383/A382 prefill sequence, eight decode calls, debug A/B/A
and debug-off restoration pass; cross-run comparison covers 19 artifacts
and 588 tensors, including all carried state and raw/normalized GDR taps.
Prefill/debug/decode caches each keep one entry and one segment, with no
recapture and true invariants; prefill replay grows to 3, debug to 2 and
decode to 7. Outputs retained across later calls remain unchanged.

The final native replay trace contains 18 linear mixers, each with exactly
one conv and one GDR program in that order. No other Compute program occurs
between `lang_qkv_zba` and `lang_o`.

| Native trace measurement | Supplied trace | Final trace |
|---|---:|---:|
| Compute calls per linear mixer | 174 | 2 |
| Mean projection-to-projection mixer interval | 394.958 us | 111.598 us |
| Sum across 18 mixers | 7.109 ms | 2.009 ms |
| Complete prefill trace | 38.162 ms | 33.066 ms |
| Complete prefill Compute calls | 3439 | 307 |

Final model Conv/GDR mean native times are 15.053/96.538 us. The mixer
comparison is 3.54x relative to the supplied historical trace, not a paired
statistical latency estimate; that input trace does not encode logical length.
The new replay is the recorded request with 310 valid rows in physical 320.
Profiling overhead makes these runs unsuitable for request wall-time claims.
Full attention, projection, MLP, AllReduce and cache DMA remain outside this
two-program mixer interval.

Private evidence is retained under
`/mnt/nvme/miyaa/work/prof/qwen35_linear_fusion_20260929_final/`:
`final-trace-census.json`, `model384-parity.json`,
`wall-prediction-parity.json` and `candidate-final-hw/`.
Earlier failed SPM/debug checks and the interrupted disk-full run remain in
the local diagnostic history; they are not counted as passing receipts.

## Maximum-bucket model equality check

[`tests/lang_fusion_integration_validation.py`](../tests/lang_fusion_integration_validation.py)
is a standalone CLI for the exact admitted Wall checkpoint. It reuses the
source integration verifier's checkpoint loader and validation helpers without
requiring a new CPU golden. It installs one clean model per process, runs the
whole 384-row bucket with logical lengths 382, 383, then 382, and performs two
decode steps after each fresh prefill. A separate debug-export A/B/A cycle and
a final debug-off prefill/decode pair check both debug paths. SPM admission,
whole-bucket execution, immutable inputs, retained outputs, all 18 recurrent
and convolution states, Graph BUILD/REPLAY, and cache teardown remain gated.

Run each device command in a fresh process under the canonical board lease,
with the same reviewed Python/native build, source operator library, Launch
library and complete reference asset. Keep the campaign's Graph/batch capacity
settings. Output directories must be new and outside this repository; they
contain sensitive activations and state. With that environment already set:

```bash
RPU_SOURCE_OPS=1 RPU_QWEN35_LANG_FUSION=0 \
  python tests/lang_fusion_integration_validation.py run \
  --checkpoint /path/to/admitted-wall-checkpoint \
  --output /tmp/wall-lang-fusion0

RPU_SOURCE_OPS=1 RPU_QWEN35_LANG_FUSION=1 \
  python tests/lang_fusion_integration_validation.py run \
  --checkpoint /path/to/admitted-wall-checkpoint \
  --output /tmp/wall-lang-fusion1

python tests/lang_fusion_integration_validation.py compare \
  --baseline /tmp/wall-lang-fusion0 --candidate /tmp/wall-lang-fusion1 \
  --output /tmp/wall-lang-fusion-parity.json
```

The comparison runs on CPU and requires exact same-dtype equality of the
saved outputs, recurrent/conv states and debug tensors. It checks both run
receipts and checkpoint/parameter identities before comparing. This bounded
model equality and lifecycle check complements the independent FP32 operator
anchor and existing model accuracy gates; it does not establish full-policy
task quality or change the profile's support status.

## Native two-program trace census

Use the standalone, board-free verifier on one complete native language
prefill replay trace:

```bash
python tests/lang_fusion_trace_validation.py \
  --trace /path/outside/repository/prefill-replay.json \
  --output /tmp/wall-lang-fusion-trace-census.json
```

It requires exactly 18 `lang_qkv_zba` to next `lang_o` intervals, each with
only `lang_conv_silu_prefill_f16` followed by `lang_gdr_prefill_f16`.
Unpaired events, unresolved program names, missing boundaries and unexpected
Compute entries fail. The private receipt records the trace hash, frequency,
full trace duration and native cycle-derived operator durations. This census
proves the two-program topology of that profiled replay; accuracy, Graph
lifecycle and unprofiled timing require their separate gates.
