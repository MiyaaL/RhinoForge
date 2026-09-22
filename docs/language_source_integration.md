# Wall Qwen3.5 language source integration validation

This page describes the local component gate for the source-built Wall
Qwen3.5 language operators. It is an integration gate for the exact Wall text
backbone. It does not add a public support claim for the full policy.

## Exact profile

The verifier admits only the checkpoint accepted by
`preflight_wall_qwen35_checkpoint`:

- 24 decoder layers, hidden width 2048 and MLP width 6144;
- full attention every fourth layer, eight query heads, two logical KV heads
  replicated to eight physical KV heads, and head dimension 256;
- GDN key/value head dimension 128 and convolution width four;
- FP16 RPU inputs and weights with ACC32 where the selected kernel defines it;
- physical prefix buckets 64, 128, 192, 256, 320 and 384;
- retained one-segment prefill Graphs and a retained decode Graph.

M320 and M384 are mandatory. M384 is the only admitted source cache/resident
attention envelope. At M320 the receipt must explicitly show the established
reference cache/attention fallback and must not show an M384 source cache
program. Other selected language operators remain source-routed at M320.

## Numerical truth

`tests/lang_source_integration_validation.py gold` uses the exact checkpoint
stream loader. The loader first materializes CPU FP16 weights. The verifier
generates deterministic A/B embedded inputs from those FP16 weights, removes
the unrelated Vision, Action and vocabulary owners, and promotes the already
rounded language weights and inputs to FP32. Hugging Face eager CPU execution
then produces the independent anchor.

The release operator library is not an accuracy reference. It may be used by a
separate performance campaign after correctness passes.

Every final prefill output, the following decode output, and all 24 debug layer
outputs must satisfy the fixed relative-L2 and row-cosine gates in the gold
manifest. The last decoder layer is saved both before and after final norm so
the native `L23_decoder_output` and `L23_final_norm_output` probes have exact
counterparts.

## Runtime and Graph gates

The candidate process requires exactly:

```text
RPU_SOURCE_OPS=lang
RPU_QWEN35_LANG_SOURCE_OPS=<non-empty strict selector>
TMPDIR=/mnt/miyaa/tmp
```

`all` selects ordinary QKV and excludes compact QKV. Compact QKV must run in a
separate fresh process because it has a different intermediate layout and is
the final, higher-risk board case.

For each bucket the candidate runs prefix plus one decode token in A/B/A order
with stable RPU input and cache storage. The receipt requires exact A replay,
different B output, immutable inputs, finite FP16 outputs, one BUILD followed
by stable REPLAY, zero recaptures, one physical segment, and
`cache_invariant_ok()`. Debug export uses its separate diagnostic GraphCache.

The verifier saves the raw prefill and decode replay plans. It parses their
kernel names and requires every selected exact source route. The convolution
selector must appear in both the prefill and decode plans. At M384, `cache`
requires source K/V insert while ordinary SDPA remains on the reference route.
`resident_attention` requires the resident K/staged-V/SPM-SDPA chain.

## Reproduce

Generate gold in a board-free process. The default bucket list covers the full
envelope; `--buckets 320,384` is the minimum diagnostic scope.

```bash
TMPDIR=/mnt/miyaa/tmp \
PYTHONPATH=/path/to/exact/RhinoForge/worktree/python \
RPU_SOURCE_OPS= RPU_QWEN35_LANG_SOURCE_OPS= \
python tests/lang_source_integration_validation.py gold \
  --checkpoint /mnt/nvme/miyaa/work/ckpt/0_200000 \
  --output /mnt/miyaa/tmp/wall-lang-gold
```

Run the candidate in a fresh process through the board lease. The installed
RhinoForge package and `librpu_ops` must come from the reviewed worktrees, and
`--rpu-ops-root` must name the exact source tree recorded by the installed
`build.json`.

```bash
TMPDIR=/mnt/miyaa/tmp \
RPU_SOURCE_OPS=lang RPU_QWEN35_LANG_SOURCE_OPS=all \
RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768 \
RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8 \
RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64 \
LKN_MAX_BATCH_ENTRIES=65536 LKN_KD_BUF_MB=16 LKN_INSTR_BUF_MB=128 \
python tests/lang_source_integration_validation.py candidate \
  --checkpoint /mnt/nvme/miyaa/work/ckpt/0_200000 \
  --gold /mnt/miyaa/tmp/wall-lang-gold \
  --rpu-ops-root /path/to/exact/rpu_ops/worktree \
  --output /mnt/miyaa/tmp/wall-lang-candidate
```

The output directory is private and must be outside the repository. It contains
`receipt.json`, incremental `partial.json`, one raw prefill replay plan per
bucket, and the decode replay plan. Gold also contains checkpoint-derived
activation tensors. Do not commit or publish those tensors.

## Decision boundary

A passing receipt covers the language component from embedded hidden input
through the 24-layer prefill and one decode step. Vision preprocessing and
encoding, embedding gather, language head, Action, complete policy quality,
latency against the release library, and compact-QKV stability remain separate
gates. Record each unrun gate as pending.
