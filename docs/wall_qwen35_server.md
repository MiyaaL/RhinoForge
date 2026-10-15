# WRC Qwen3.5 local service

The repository-root `start_server_wrc_qwen35_2B.sh` and
`stop_server_wrc_qwen35_2B.sh` launch and stop one local Wall policy. The server
uses the legacy x2robot binary WebSocket/msgpack wire. This is a controlled
evaluation entry point; the checkpoint's existing source-only status and
numeric-blocked vision opt-in still apply. A successful start does not certify
parcel-sorting task quality.

The WRC wire adapter derives its horizon from the exactly admitted policy:
H32 returns the observation anchor plus 32 actions (33 rows), and the exact H16
`2606mid-v0929-all-direction/1_76693` checkpoint returns the anchor plus 16
actions (17 rows). Metadata advertises the actual response length and execution
step count. `--check` inspects dependencies, paths and stage file formats; it
reports the allowed wire envelope separately and defers checkpoint/profile
admission to startup. A successful `--check` does not admit a checkpoint.

```bash
# Check dependencies/configuration without loading weights or using the board.
bash start_server_wrc_qwen35_2B.sh --check
bash start_server_wrc_qwen35_2B.sh --rtc --check
bash start_server_wrc_qwen35_2B.sh --num-flow-steps 8 --check

# Start in the background, waiting for model installation and the HTTP listener.
bash start_server_wrc_qwen35_2B.sh
bash stop_server_wrc_qwen35_2B.sh

# Enable training-time RTC for this process.
bash start_server_wrc_qwen35_2B.sh --rtc
bash stop_server_wrc_qwen35_2B.sh
```

Use `--foreground` to stay attached, `--no-sudo` when device permissions are
already available, and `--checkpoint`, `--host`, `--port`, or `--instruction`
to change explicit launch settings. Both scripts accept `--state-dir`; use the
same directory for start and stop. Changing RTC requires stopping and starting
the process. `--rtc` enables support; each request's `use_rtc` selects whether
to use a prefix. An ordinary first request is valid in an RTC-enabled service.
`--num-flow-steps 8` binds an eight-step execution candidate at startup;
the default remains ten steps and the saved checkpoint is not modified.
Changing this count also requires a fresh process. An eight-step execution
does not inherit the ten-step numerical or Graph evidence. New checkpoint
identities, including CES v1010, still require separate exact admission and
validation; the H16 wire extension does not bypass those guards.

The separate `start_server_wrc_qwen35_v1010.sh` wrapper binds CES 30k, H16,
eight steps, training-time RTC and the full task instruction on port 43001.
It selects the isolated ABI-11 diagnostic package, unfused Vision and fused
Language. It waits for the board to become idle before importing the native
backend; `--check` performs host checks without waiting or using the board.
This candidate has not completed whole-policy numerical or Graph validation.

`start_server_shunfeng.sh` is the local twin of the 5090 SF sorting service
(same CES deployment and port, optional `--dump` in the 5090 format). It
defaults to fused Vision and `RPU_WALL_QWEN35_DEFERRED_GRAPHS=1`; set either
variable to `0` before launch to restore the unfused or synchronous arm.

The environment activation and runtime assets follow the existing open-loop
wrapper. Install the `vla` and `serving` extras in that environment if missing.
With `--rtc`, the service requires matching Python/native code with RTC ABI 1;
an old native extension fails before loading model weights.

The wrapper defaults to the local package at
`.local/wall-qwen35-server/python/rpu_backend`, printed at startup. It contains
links to the current Python sources, the rebuilt `rpu_backend.so`, and that
build's matching `rpu_ops_identity.json`. Set
`WALL_QWEN35_SERVER_PYTHON_ROOT` to override the parent `python` directory.
Both Python and native code are selected from this stage: the server gives it
priority for `rpu_backend` and its submodules, including when the activated
environment has an editable RhinoForge finder. Merely adding a build directory
to `PYTHONPATH` is insufficient. The installed open-loop package and environment
are not replaced. Rebuild and refresh the native library and identity sidecar
together after changing C++ code; source links do not rebuild native code.

`WALL_QWEN35_OPT=1` and `RPU_SOURCE_OPS=1` remain the launch defaults. The shell
preserves explicit `RPU_QWEN35_VISION_FUSION`, `RPU_QWEN35_LANG_FUSION`, and
`RPU_QWEN35_ACTION_FUSION` values across environment activation and forwards
them to the child; otherwise each defaults to `RPU_SOURCE_OPS`.
The shell
sets all six Graph/SDK budgets before Python starts because Rhino Launch fixes
its buffer-pool limits when the native extension loads. The optimized values
are Graph 32768 entries / 8 MiB commands / 64 MiB instructions and SDK 65536 /
16 MiB / 128 MiB; `WALL_QWEN35_OPT=0` uses 8192 / 4 / 32 and 65536 / 8 / 64.
`--rtc` uses a conservative larger preset for the extra clean/suffix
conditioning: SDK 131072 / 32 / 256. The soft Graph settings remain
32768 / 8 / 64; single-segment admission uses half of the SDK pools, giving an
effective 65536 / 16 / 128. This allocation budget has not yet been validated
for a single-segment Graph on the board. The API checks the native extension's
load-time SDK snapshot and rejects attempts to enlarge it after import.
`--rtc` rejects `WALL_QWEN35_OPT=0` and forces `RPU_QWEN35_ACTION_FUSION=0` and
`RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0`: per-token RTC time conditioning
cannot use whole-chunk fused Ada conditioning. Source selection and language
fusion remain unchanged.

The manager records boot ID, PID, process start ticks, and argv. Stop verifies
that identity and uses a pidfd, so stale state cannot kill a reused PID. It
waits for graceful SIGTERM; `--force` explicitly allows SIGKILL after timeout.
Logs and process state default to `logs/wrc_qwen35_2B/`. It does not record raw
camera observations or action requests. `/healthz` returns `ready` and `pid`
only after policy installation; lazy Graph warmup begins with real requests.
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
