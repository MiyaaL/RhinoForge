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
- logical A/B lengths 299/313 inside M320 and 321/383 inside M384; the
  remaining physical rows are explicitly zeroed before every call;
- Wall logical cache horizon 780, with every full-attention K/V allocation
  retaining at least 49 physical 16-row blocks;
- retained one-segment prefill Graphs and a retained decode Graph.

M320 and M384 are mandatory. Every physical bucket M64..M384 is a source
cache/resident attention envelope: the initial prefill writes one complete
bucket at position zero, and the resident SDPA restricts the M384 warp cover
`{w,15-w,16+w}` to the bucket's `M/16` query groups.

## Numerical truth

`tests/lang_source_integration_validation.py gold` uses the exact checkpoint
stream loader. The loader first materializes CPU FP16 weights. The verifier
generates deterministic A/B embedded inputs from those FP16 weights, removes
the unrelated Vision, Action and vocabulary owners, and promotes the already
rounded language weights and inputs to FP32. Hugging Face eager CPU execution
then produces the independent anchor.

The release operator library is not an accuracy reference. It may be used by a
separate performance campaign after correctness passes.

Every final prefill output, both following decode outputs, and all 24 debug
layer outputs must satisfy the fixed relative-L2 and row-cosine gates in the
gold manifest. The last decoder layer is saved both before and after final norm
so the native `L23_decoder_output` and `L23_final_norm_output` probes have exact
counterparts. Gold and candidate cache positions advance by logical rows, then
by one for each decode token.

## Runtime and Graph gates

The candidate process requires:

```text
RPU_SOURCE_OPS=1          # production switch; `lang` isolates the component
TMPDIR=/mnt/nvme/miyaa/work/tmp
```

Leave `RPU_QWEN35_LANG_SOURCE_OPS` unset for the complete admitted set. A
strict per-operator list only narrows the selection for a diagnostic run.

`slice` selects the two exact GDN last-axis layouts; `transpose` selects the
exact GDN C128 and C1 N/B layouts. `binary` selects the local-SPM FP16
ADD/SUB/MUL/MAX path only while building the language Graph; the validator
requires source binary nodes in Prefill and Decode and zero remaining release
`binary_sameshape` nodes. `scalar` selects the GDN FP16 multiply-by-scalar
path for the exact -1 and 1/sqrt(128) constants, requiring 36 source nodes and
zero release `binary_scalar` nodes in each stage. `unary` selects the TP8 FP16
SIGMOID/EXP/SILU/SOFTPLUS local-SPM candidate; the verifier requires
`132+18N` Prefill nodes for `N=M/64`, 174 Decode nodes, and zero release
`unary`/`unary_softplus` nodes. A fresh-boot M320/M384 E2E receipt passed
hard, FP32-anchor, Graph and source coverage gates. `bcast` selects the Nx1,
1xC and Bx1xC ADD/SUB/MUL broadcasts: `18(7+3N)` Prefill and 162 Decode
row-per-thread nodes plus `18(3+N)` Prefill 4096-element tile nodes, with zero
release `binary_Nx1_NxC*`, `binary_1xC_NxC*` and `binary_Bx1xC_BxNxC*` nodes.
`l2norm` selects the C128 L2 normalization, 36 nodes per stage, with zero
release `l2norm` nodes. The `rmsnorm` selection also routes exact Decode rows 1/2 with
C128/C256/C2048; two fresh-process M320/M384 E2E receipts passed hard,
FP32-anchor, Graph and source coverage gates. Other shape
profiles retain the release path. `all` selects
ordinary QKV and excludes compact QKV. Compact QKV must run in a
separate fresh process because it has a different intermediate layout and is
the final, higher-risk board case.

Production uses a global three-phase schedule: A1 builds every bucket in
ascending order, B replays every old signature in descending order, then A2
replays them again in ascending order. Each prefix is followed by two decode
tokens. All RPU output objects remain live until all three phases finish; only
then does the verifier copy them to CPU. This exposes stale input bindings and
shared output storage. For every replay, cache size remains fixed, only the
target replay counter increments, recapture stays zero, the Graph remains one
segment, and `cache_invariant_ok()` remains true.

Debug export uses its separate diagnostic GraphCache and runs A/B/A per bucket.
The second A must be bit exact with the first A at every one of the 24 layer
exports, before final norm, after final norm, and at the returned output.

The verifier saves the raw prefill and decode replay plans. It requires exact
source kernel counts, and requires every unselected source kernel to occur zero
times. For one complete Wall prefill Graph the fixed counts are:

| Source route | Exact count |
|---|---:|
| RMSNorm | 79 |
| full-attention QKV or compact QKV+expand | 6 per selected program |
| GDN QKV-ZBA | 18 |
| GateUp | 24 |
| O projection | 24 |
| Down projection | 24 |
| prefill convolution | 54 |
| scan / triangular inverse | 18 each |
| all-reduce | 48 |
| fill | 144 |
| RoPE | 12 |
| SiLU-mul | 42 |
| GDN last-axis slice | `18(2+2N)` |
| GDN `[B,N,C] -> [N,B,C]` transpose, C128 / C1 | `72N` / `36N` |

For `N=M/64`, the four fixed BMM counts are respectively `18N`,
`18(1+N)`, `18(2+N)`, and `36N`; generic BMM must be zero. Decode permits only
54 source step-convolution launches when `conv` is selected; all other source
programs must be zero.

In every bucket, `cache` requires six source K inserts and six ordinary V inserts;
staged V and resident SDPA must be zero. Ordinary SDPA remains on the release
route: the source KernelCache override is a static hard failure. The resident
selector instead requires six K inserts, six staged V inserts, and six resident
SDPA launches, while ordinary V and ordinary SDPA are zero. Once `cache` is
selected, release `llama_insert_kcache*`/`llama_insert_vcache*` Prefill nodes
must be absent, and resident attention also forbids the release Prefill SDPA.

Before a PASS receipt is written, the verifier clears the debug, prefill, and
decode GraphCaches, checks their empty invariants, and invokes the model handle
finalizer. The receipt also binds the imported Python package tree, native
extension, source-operator library and manifests, release kernel asset and its
`.kernels` manifest, executable, runtime paths, environment, and Linux boot ID.
Imports from `site-packages` or outside an explicit `PYTHONPATH` root fail.
The packaged `rpu_backend/rhinoforge_build_identity.json` must bind the native
extension hash, every packaged Python source hash, and the final clean
RhinoForge Git HEAD/workspace hash. The verifier compares the packaged Python
tree file by file with `python/rpu_backend` in the reviewed worktree. It also
reads `/proc/self/maps`: exactly one live `librhino_launch.so*` identity may be
mapped. Its canonical path and inode must match the live regular file resolved
from `RHINO_LAUNCH_LIB_DIR/librhino_launch.so`. Every mapping segment must
report the same valid, nonzero device pair. The receipt records both that maps
device and the device returned by `stat(2)`; it does not require the two device
pairs to be equal because NFS and mount namespace views can report the backing
mapping device differently from `st_dev` for the same resolved path and inode.

## Reproduce

Generate gold in a board-free process. The default bucket list covers the full
envelope; `--buckets 320,384` is the minimum diagnostic scope.

```bash
TMPDIR=/mnt/nvme/miyaa/work/tmp \
PYTHONPATH=/path/to/exact/RhinoForge/worktree/python \
RPU_SOURCE_OPS= RPU_QWEN35_LANG_SOURCE_OPS= \
python tests/lang_source_integration_validation.py gold \
  --checkpoint /mnt/nvme/miyaa/work/ckpt/0_200000 \
  --output /mnt/nvme/miyaa/work/tmp/wall-lang-gold
```

After the final commit, perform a clean native rebuild and assemble the package
outside the source tree. Generate the deterministic package identity only after
copying the rebuilt extension and exact `python/rpu_backend` tree into the
package. The generator rejects a dirty source worktree, a native extension
outside the package, and any packaged Python source mismatch.

```bash
python scripts/generate_rhinoforge_build_identity.py \
  --source-root /path/to/final/RhinoForge/worktree \
  --package-dir /mnt/nvme/miyaa/work/tmp/lang-artifact/package/rpu_backend \
  --native-extension \
    /mnt/nvme/miyaa/work/tmp/lang-artifact/package/rpu_backend/rpu_backend.so
```

Run the candidate in a fresh process through the board lease. If the local
Python environment has an editable RhinoForge installation, its
`ScikitBuildRedirectingFinder` takes priority over `PYTHONPATH`. Remove that
finder in the process bootstrap before importing `rpu_backend` and verify
`importlib.util.find_spec("rpu_backend").origin` resolves inside the reviewed
package. A stale editable extension will fail the build-identity check.
The package,
`librpu_ops`, Rhino Launch, and operator asset must use explicit paths.
`--rpu-ops-root` must name the exact source tree recorded by the installed
`build.json`; another checkout with the same branch name is insufficient.

```bash
TMPDIR=/mnt/nvme/miyaa/work/tmp \
MPLCONFIGDIR=/mnt/nvme/miyaa/work/tmp/wall-lang-mplconfig \
PYTHONPATH=/path/to/reviewed/artifact/package \
LD_LIBRARY_PATH=/path/to/micromamba/env/lib:/path/to/rhino/launch/lib:/path/to/rpu_ops/install/lib \
RPU_KERNEL_LIB_PATH=/path/to/release/kernel.ref \
RPU_OPS_LIBRARY=/path/to/rpu_ops/install/lib/librpu_ops.so.10 \
RHINO_LAUNCH_LIB_DIR=/path/to/rhino/launch/lib \
RPU_SOURCE_OPS=1 \
RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768 \
RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8 \
RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64 \
LKN_MAX_BATCH_ENTRIES=65536 LKN_KD_BUF_MB=16 LKN_INSTR_BUF_MB=128 \
python tests/lang_source_integration_validation.py candidate \
  --checkpoint /mnt/nvme/miyaa/work/ckpt/0_200000 \
  --gold /mnt/nvme/miyaa/work/tmp/wall-lang-gold \
  --rpu-ops-root /path/to/exact/rpu_ops/worktree \
  --output /mnt/nvme/miyaa/work/tmp/wall-lang-candidate
```

Both `--gold` and `--output` must resolve to strict subdirectories of
`/mnt/nvme/miyaa/work/tmp` and remain outside the source worktree. For a candidate run,
gold must already exist as a directory and the two paths must be disjoint: they
cannot be equal or ancestors of one another. The output directory is private
and contains `receipt.json`, incremental `partial.json`, `teardown.json`, one
raw prefill replay plan per bucket, and the decode replay plan. Gold also
contains checkpoint-derived activation tensors. Do not commit or publish those
tensors.

## Decision boundary

A passing receipt covers the language component from embedded hidden input
through the 24-layer prefill and two decode steps. Vision preprocessing and
encoding, embedding gather, language head, Action, complete policy quality,
latency against the release library, and compact-QKV stability remain separate
gates. Record each unrun gate as pending.
