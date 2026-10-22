# Wall Qwen3.5 SF sorting service

The repository-root `start_server_shunfeng.sh` launches and stops one local
Wall policy: the CES v1010 SF package-sorting service, the local twin of the
5090 `start_server.sh` (same checkpoint and port 43001, optional `--dump` in the
5090 alignment format). The server uses the legacy x2robot binary
WebSocket/msgpack wire through `examples/wall_qwen35_server.py`. This is a
controlled evaluation entry point; a successful start does not certify
parcel-sorting task quality.

The WRC wire adapter derives its horizon from the exactly admitted policy:
H32 returns the observation anchor plus 32 actions (33 rows), and the H16
checkpoints (`2606mid-v0929-all-direction/1_76693`, CES v1010) return the anchor
plus 16 actions (17 rows). Metadata advertises the actual response length and execution
step count. `--check` inspects dependencies, paths and stage file formats; it
reports the allowed wire envelope separately and defers checkpoint/profile
admission to startup. A successful `--check` does not admit a checkpoint.

```bash
# Check dependencies/configuration without loading weights or using the board.
bash start_server_shunfeng.sh --check

# Start in the background, waiting for Graph warmup and the HTTP listener.
bash start_server_shunfeng.sh
bash start_server_shunfeng.sh --stop

# Also record 5090-format alignment dumps (under /mnt/nvme/miyaa/work/openloop).
bash start_server_shunfeng.sh --dump

# MXINT8 W8A16 Action and vision tower GEMMs (candidate, pending board validation).
bash start_server_shunfeng.sh --prec mxint8
```

`--prec fp16|mxint8` (default `fp16`, also `PREC=`) is shared with
`run_wall_qwen35_shunfeng_openloop.sh` through `scripts/shunfeng_profile.sh`.
`mxint8` selects MXINT8 for every module that has an MXINT8 path; today that is
the Action expert's q/k/v/gate, o, gate/up and down GEMMs and the vision
tower + merger GEMMs, whose weights the device quantizes at startup from the
loaded FP16 weights (nothing on disk). The language prefill GEMMs have no
MXINT8 arm and run FP16 regardless of `--prec`.
The server reports `action_precision` in `/healthz`; a running server with a
different precision is reported, not restarted.

The launcher shares `scripts/shunfeng_profile.sh` with
`run_wall_qwen35_shunfeng_openloop.sh`: checkpoint, eight flow steps, source
operators with Language and Vision fusion, deferred Graph completion, and the
code sources. Both RhinoForge and rpu_ops main are editable installs in the
`ENV_SH` environment (default `/mnt/nvme/miyaa/work/src/runtime/env.sh`); the
installed rpu_ops prefix supplies `librpu_ops`, the Launch library and the
operator asset, and the runtime directory supplies the `server_shunfeng.py`
entry point. Set `RPU_QWEN35_VISION_FUSION=0` or
`RPU_WALL_QWEN35_DEFERRED_GRAPHS=0` before launch to select the unfused or
synchronous arm. Install the `vla` and `serving` extras in that environment if
missing.

The service always enables training-time RTC. `--rtc` enables support; each
request's `use_rtc` selects whether to use a prefix, and an ordinary first
request is valid. It requires matching Python/native code with RTC ABI 1; an
old native extension fails before loading model weights. Changing RTC or the
flow-step count requires a fresh process; the saved checkpoint is not modified.
New checkpoint identities still require separate exact admission and
validation; the H16 wire extension does not bypass those guards.

The launcher sets all six Graph/SDK budgets before Python starts because Rhino
Launch fixes its buffer-pool limits when the native extension loads. RTC uses
Graph 32768 entries / 8 MiB commands / 64 MiB instructions and the larger SDK
preset 131072 / 32 MiB / 256 MiB for the extra clean/suffix conditioning;
single-segment admission uses half of the SDK pools, an effective
65536 / 16 / 128. Without RTC the runtime selects SDK 65536 / 16 / 128
(`WALL_QWEN35_OPT=0`: Graph 8192 / 4 / 32, SDK 65536 / 8 / 64). The API checks
the native extension's load-time SDK snapshot and rejects attempts to enlarge
it after import. RTC rejects `WALL_QWEN35_OPT=0` and forces
`RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0`: that arm applies one gate to every
row, while RTC conditions the first `delay` rows with the clean tau=1
modulation. H16 keeps Action fusion: the M16 fused down program selects the
clean or step modulation per row, so every RTC delay replays bit-identically to
the unfused chain (`RPU_QWEN35_ACTION_FUSION=0`) with 745 instead of 3113
Action kernels per request; other horizons still need fusion off. Source
selection and language fusion remain unchanged.

The manager records boot ID, PID, process start ticks, and argv. Stop verifies
that identity and uses a pidfd, so stale state cannot kill a reused PID. It
waits for graceful SIGTERM; `--force` explicitly allows SIGKILL after timeout.
Logs and process state go to
`/mnt/nvme/miyaa/work/openloop/v1010_shunfeng_rpu/server_<port>/`. It does not record raw
camera observations or action requests. `/healthz` returns `ready` and `pid`
only after policy installation. By default Graphs build lazily on the first
request that selects them (about 0.5-2.6 s each). `--warmup-buckets auto` builds
every prefix bucket a request can reach (from a one-word instruction with
one-digit state bins up to the profile maximum) for every allowed RTC delay
before the listener opens, then replays the set once and fails startup unless
each cache kept its entries. `--warmup-image-sizes` (default
`1280x720,640x480,640x480`) must match the client cameras, because the Vision
signature follows the resized patch grid. CES puts the embedding in the Vision
Graph, so set `QWEN3_5_VISION_GRAPH_MAX_ENTRIES` to at least the bucket count.
`start_server_shunfeng.sh` enables both; on the X2 cameras this is buckets
384/448/512, 33 Graphs, about 15 s.
`/metadata` and the first WebSocket message describe the protocol.

## Alignment with the August 12 Qwen2.5 service

See the [current Qwen2.5/Qwen3.5 alignment table](wrc_qwen25_qwen35_alignment.md)
for the full comparison, including the RTC implementation, online noise-seed
defaults, training constraints, open-loop differences, and validation status.

| Setting | This service | Alignment decision |
|---|---|---|
| Task | `Pick a package, flip it to show the barcode, then pass it.` | Same default instruction |
| Transport | WebSocket binary msgpack, `0.0.0.0:43009` | Same client transport and default endpoint |
| Observation | Front/left/right JPEG + current dual-arm EE14 sensor state | Same physical input convention |
| Weight default | `/mnt/nvme/miyaa/work/ckpt/qwen35_2B_0_200000` | New exact checkpoint |
| Precision | FP16 action loop, FP32 host normalization/time projections | Current Qwen3.5 execution contract |
| Normalizer / robot | `x2_normal` / `10070` | Keep checkpoint admission; do not substitute old `ex_normal` |
| State/action | Relative26, first 20 dimensions active | Same geometry and active joints |
| Images | Original RGB JPEG decoded once; policy Dataset-V2 resize | Keep Qwen3.5 preprocessing, not old forced 448×252 |
| Horizon / flow steps | Checkpoint H32 or H16 / startup-selected 10 or 8 | Default remains H32 / 10; metadata reports the bound settings |
| Control frequency | Metadata 32 Hz | Client owns robot scheduling; server does not resample actions |
| RTC | Optional training-time hard prefix, delay 0..8; checkpoint gap H32=0, H16=10 | Keep checkpoint limits and free-token RoPE semantics |
| Returned actions | Absolute EE14, observation anchor + H generated rows | Same anchor convention; H32=33 rows, H16=17 rows |
| Initial noise | CPU seed 0 unless request supplies `noise_seed` | Reproducible policy default; old realized noise is unavailable |

No original August 12 request images/states were recovered. These settings
align the available conventions; they do not recreate an identical physical
observation or prove that updated weights complete the same robot task.

## Request and response

Requests are dictionaries encoded as msgpack. NumPy numeric/string arrays use
the msgpack-numpy wire representation. Msgpack extensions and structured arrays
are rejected. The deployed x2robot client pickles its instruction as a
one-element object array; the server rebuilds only that shape through a
whitelisted unpickler (NumPy array reconstruction and `str` only) and rejects
any other object payload. A string or one-element list/string array is also
accepted. As in Harrix serving, a missing or blank instruction uses the
server's `--instruction` default; a non-blank client task always wins.

```python
request = {
    "views": {
        "camera_front": front_jpeg_base64,
        "camera_left": left_jpeg_base64,
        "camera_right": right_jpeg_base64,
    },
    "state": {
        "follow1_pos": left_xyz_rpy_gripper,   # 7 finite values
        "follow2_pos": right_xyz_rpy_gripper,  # 7 finite values
    },
    "instruction": "Pick a package, flip it to show the barcode, then pass it.",
    "request_id": "frame-17",
    "noise_seed": 0,
}
```

Canonical camera aliases `face_view`, `left_wrist_view`, and
`right_wrist_view` are also accepted. Positions use the same physical units as
the checkpoint; RPY angles are radians, rotation is `Rz(yaw) Ry(pitch) Rx(roll)`,
and the relative rotation is `R_absolute @ R_sensor.T`. Grippers are absolute.
The response includes `follow1_pos`, `follow2_pos`, and `action_pred` with
H+1 rows, physical-unit flags, echoed request identifiers, and server timing.
Row zero is the current observation; the next H are generated actions.
Clients must consume `action_horizon` and `response_rows` from metadata instead
of assuming a fixed H32 response.

For RTC, the client owns history and execution progress. Shift the preceding
`action_pred` according to actual execution and send the remaining chunk,
including its leading anchor:

```python
request.update({
    "use_rtc": True,
    "rtc_mode": "training_time",
    "inference_delay": 4,
    "prev_action_chunk": shifted_absolute_ee14_chunk,
})
```

The server discards chunk row zero, converts the next rows relative to the
**current sensor state**, and clamps effective delay to the requested value,
available prefix length, and checkpoint maximum 8. When the request carries
`s_model` (the desktop H+1 wire, Harrix `legacy_fixed_shift`), the chunk must
have exactly H+1 rows and its last `s_model` rows are tail padding: only the
unshifted rows after the anchor can be pinned, and a fully shifted chunk is
served as one plain (delay 0) step. Alternatively send
`rtc_prefix_actions` as physical relative26 rows with no anchor. The response
reports the actual delay. Unsupported modes and request flow-step counts that
differ from the process's bound count (default 10, or explicit 8) are rejected
before inference. A request cannot change the process count. Prefix values are normalized without clipping and condition
every denoising step; this is not inference-time guidance.

## Validation boundary

Board-free coverage includes geometry roundtrip with non-commuting rotations,
safe wire decoding, anchor handling, RTC limits and unclamped normalization,
clean versus noisy time conditions, API propagation, native mask/DMA contracts,
and process lifecycle with a fake local service. Native host compilation is
separate from device execution.

Before claiming RTC task support, run the exact checkpoint and asset profile
against a same-dtype Harrix reference with identical observations and initial
noise. Include D0, D1, D8, changed prefix contents, changing real prefix lengths
within a bucket, and A/B/A delay/bucket transitions. Check first BUILD followed
by growing REPLAY counts, fixed cache size, and `cache_invariant_ok()`. Test the
maximum input envelope and retained output ownership. Report the fixed prefix
separately from free suffix quality, then evaluate the real parcel-sorting task.
