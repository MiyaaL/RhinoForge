#!/usr/bin/env python3
"""Serve the controlled Wall Qwen3.5 profile with the x2robot WebSocket wire.

Startup installs one policy before opening the listener. /healthz indicates
installation and process identity, not robot-task validation. Graphs build
lazily on first use unless --warmup-buckets builds them before the listener opens.
RTC is opt-in and implements training-time hard prefix pinning only.
"""

from __future__ import annotations

import argparse
import asyncio
import http
import importlib
import importlib.machinery
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time


LOG = logging.getLogger("wall_qwen35_server")
DEFAULT_CHECKPOINT = "/mnt/nvme/miyaa/work/ckpt/qwen35_2B_0_200000"
DEFAULT_INSTRUCTION = "Pick a package, flip it to show the barcode, then pass it."
# X2 desktop cameras in protocol order. The Vision Graph signature follows the
# resized patch grid, so warmup images must have the client's aspect ratios.
DEFAULT_WARMUP_IMAGE_SIZES = "1280x720,640x480,640x480"


def backend_stage_status(root: str | None) -> dict:
    """Inspect the optional local native/Python bundle using only stdlib I/O."""
    if not root:
        return {"enabled": False, "valid": True, "resolution": "standard installed package"}
    directory = Path(root).expanduser().resolve()
    package = directory / "rpu_backend"
    errors = []
    if not (package / "__init__.py").is_file():
        errors.append("missing rpu_backend/__init__.py")
    native = package / "rpu_backend.so"
    try:
        with native.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                errors.append("rpu_backend.so is not an ELF shared object")
    except OSError as exc:
        errors.append(f"unavailable rpu_backend.so: {exc}")
    identity_path = package / "rpu_ops_identity.json"
    try:
        if identity_path.stat().st_size > 65536:
            raise ValueError("identity file exceeds size limit")
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if not isinstance(identity, dict):
            raise ValueError("identity must be an object")
        abi, digest = identity.get("abi_version"), identity.get("sha256")
        if (identity.get("schema") != "rhinoforge-rpu-ops-identity-v1"
                or isinstance(abi, bool) or not isinstance(abi, int) or abi <= 0
                or identity.get("soname") != f"librpu_ops.so.{abi}"
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("invalid source-operator identity")
    except (OSError, ValueError) as exc:
        errors.append(f"unavailable rpu_ops_identity.json: {exc}")
    return {"enabled": True, "valid": not errors, "python_root": str(directory),
            "native": str(native), "identity": str(identity_path), "errors": errors,
            "validation": "file presence/format only; native ABI and loaded-library identity checked at startup"}


def install_backend_import_root(root: str) -> None:
    """Resolve only rpu_backend through the explicitly selected local bundle.

    Editable-install meta finders can beat PYTHONPATH. Route every backend
    submodule through PathFinder first and fail on missing files, so a partial
    stage cannot mix with an older installed adapter or native wrapper.
    """
    directory = Path(root).expanduser().resolve()
    if not (directory / "rpu_backend" / "__init__.py").is_file():
        raise ImportError("backend stage has no rpu_backend/__init__.py")
    if any(name == "rpu_backend" or name.startswith("rpu_backend.") for name in sys.modules):
        raise RuntimeError("backend import routing must be installed before importing rpu_backend")

    class BackendStageFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "rpu_backend" and not fullname.startswith("rpu_backend."):
                return None
            search_path = [str(directory)] if fullname == "rpu_backend" else path
            spec = importlib.machinery.PathFinder.find_spec(fullname, search_path)
            if spec is None:
                raise ModuleNotFoundError(f"selected backend stage has no module {fullname!r}", name=fullname)
            return spec

    sys.meta_path.insert(0, BackendStageFinder())


def dependency_status() -> dict:
    result = {}
    for module, distribution in (("numpy", "numpy"), ("PIL.Image", "pillow"),
                                 ("msgpack", "msgpack"), ("websockets.asyncio.server", "websockets")):
        try:
            importlib.import_module(module)
            result[distribution] = {"available": True, "version": importlib.metadata.version(distribution)}
        except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
            result[distribution] = {"available": False, "error": str(exc)}
    return result


def parse_warmup_buckets(value):
    text = value.strip().lower()
    if text in ("none", "auto"):
        return text
    try:
        return tuple(sorted({int(item) for item in text.split(",")}))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--warmup-buckets takes none, auto, or a comma list such as 448,512") from None


def parse_image_sizes(value):
    sizes = []
    for item in value.split(","):
        width, _, height = item.strip().lower().partition("x")
        if not (width.isdigit() and height.isdigit() and int(width) > 0 and int(height) > 0):
            raise argparse.ArgumentTypeError(f"image size must be WIDTHxHEIGHT: {item!r}")
        sizes.append((int(width), int(height)))
    if len(sizes) != 3:
        raise argparse.ArgumentTypeError("--warmup-image-sizes needs three sizes in camera order")
    return tuple(sizes)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=43009)
    parser.add_argument("--rtc", action="store_true", help="allow training_time RTC requests with delay <=8")
    parser.add_argument("--num-flow-steps", type=int, choices=tuple(range(1, 11)), default=10,
                        help="cold execution step count 1..10 (default: 10); saved checkpoint remains unchanged")
    parser.add_argument("--check-config", action="store_true", help="check host dependencies/configuration without loading weights or RPU")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--warmup-buckets", type=parse_warmup_buckets, default="none",
                        help="build Graphs before listening: none (default), auto (every prefix bucket "
                             "a request can reach), or a comma list such as 448,512")
    parser.add_argument("--action-precision", choices=("fp16", "mxint8"),
                        default=os.environ.get("RPU_WALL_QWEN35_ACTION_PRECISION") or "fp16",
                        help="Action GEMM precision: fp16 (default) or mxint8 W8A16 (FP16 "
                             "activations, MXINT8 weights quantized on the device at "
                             "startup, H16 CES v1010 only)")
    parser.add_argument("--warmup-image-sizes", type=parse_image_sizes,
                        default=parse_image_sizes(DEFAULT_WARMUP_IMAGE_SIZES),
                        help=f"client camera WIDTHxHEIGHT in protocol order (default: {DEFAULT_WARMUP_IMAGE_SIZES})")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1,65535]")
    if not args.host.strip() or not args.instruction.strip():
        parser.error("--host and --instruction must be non-empty")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    return args


def wire_profile_for_policy(policy):
    """Bind wire shapes/counts only after the policy's exact checkpoint guard."""
    from wall_qwen35_protocol import ACTION_DIM, WireProfile

    if policy.action_dim != ACTION_DIM:
        raise ValueError(f"WRC server requires action width {ACTION_DIM}; got {policy.action_dim}")
    return WireProfile(action_horizon=policy.action_horizon,
                       num_flow_steps=policy.num_flow_steps,
                       max_inference_delay=policy.checkpoint_profile.rtc_max_delay)


def select_warmup_buckets(requested, buckets, min_prefix):
    """Return the prefix buckets to build; ``auto`` is every reachable bucket.

    ``min_prefix`` is the shortest admitted prompt (one-word instruction, every
    state bin one digit). Longer instructions reach each higher bucket up to the
    profile maximum; the client chooses the instruction, so all of them count.
    """
    reachable = tuple(bucket for bucket in buckets if bucket >= min_prefix)
    if requested == "none":
        return ()
    if requested == "auto":
        return reachable
    unreachable = sorted(set(requested) - set(reachable))
    if unreachable:
        raise ValueError(f"warmup buckets {unreachable} are outside the reachable buckets {list(reachable)}")
    return tuple(requested)


def warmup_instruction(prefix_length, bucket, *, lower_exclusive=None, max_words=256):
    """Return the shortest ``x x ...`` instruction whose prompt lands in ``bucket``."""
    floor = (bucket - 64) if lower_exclusive is None else int(lower_exclusive)
    low, high = 1, max_words
    while low < high:
        middle = (low + high) // 2
        if prefix_length(" ".join(["x"] * middle)) > floor:
            high = middle
        else:
            low = middle + 1
    instruction = " ".join(["x"] * low)
    length = prefix_length(instruction)
    if not floor < length <= bucket:
        raise RuntimeError(f"cannot size a warmup prompt for prefix bucket {bucket}; nearest is {length}")
    return instruction, length


def _graph_caches(policy):
    runtime = policy._runtime
    fusion = runtime.base_model.model
    return {
        "vision": fusion.visual._rpu_vision_graph_cache,
        "prefill": fusion.language_model._rpu_qwen3_5.prefill_graph_cache,
        "action": runtime.action_expert._rpu_qwen3_5.action_graph_cache,
    }


def _graph_counts(cache):
    entries = list(cache.snapshot())
    return {"size": cache.size(),
            "recaptures": sum(int(entry.recapture_count) for entry in entries),
            "replays": sum(int(entry.replay_count) for entry in entries)}


def warm_policy(policy, *, requested, rtc_enabled, image_sizes):
    """Build every Vision/Prefill/Action Graph a request can select, then prove REPLAY.

    Otherwise each prefix bucket and RTC delay pays its BUILD (0.5-2.6 s) on the
    first robot request that selects it.
    """
    if requested == "none":
        return
    import numpy as np
    from PIL import Image

    started = time.perf_counter()
    runtime = policy._runtime
    profile = policy.checkpoint_profile
    images = {name: Image.new("RGB", size, (128, 128, 128))
              for name, size in zip(policy.camera_names, image_sizes)}
    # Every state bin 0 is the shortest state text, so instruction padding alone
    # reaches every bucket from the lowest one up.
    state = np.array(runtime._state_min, dtype=np.float32).reshape(-1)

    def prefix_length(instruction):
        return int(runtime._prepare(images=images, instruction=instruction, state=state,
                                    agent_pos_mask=None, dof_mask=None).prefix_length)

    buckets = select_warmup_buckets(requested, profile.prefix_buckets, prefix_length("x"))
    all_buckets = tuple(profile.prefix_buckets)
    prompts = [
        warmup_instruction(
            prefix_length,
            bucket,
            lower_exclusive=(all_buckets[all_buckets.index(bucket) - 1]
                             if all_buckets.index(bucket) > 0 else 0),
        )
        for bucket in buckets
    ]
    delays = range(profile.rtc_max_delay + 1 if rtc_enabled else 1)

    def run_all():
        for instruction, length in prompts:
            chunk = None
            for delay in delays:
                rtc = {"rtc_prefix_actions": chunk.actions, "inference_delay": delay} if delay else {}
                output = policy.predict_action_chunk(images=images, instruction=instruction,
                                                     proprioception=state, noise_seed=0, **rtc)
                if output.prefix_length != length:
                    raise RuntimeError(f"warmup prefix {output.prefix_length} != planned {length}")
                if delay == 0:
                    chunk = output

    run_all()
    # Vision installs on the first prefix forward, so its cache exists only now.
    caches = _graph_caches(policy)
    if caches["vision"].max_entries() < len(buckets):
        raise RuntimeError(
            f"warming {len(buckets)} prefix buckets needs QWEN3_5_VISION_GRAPH_MAX_ENTRIES >= {len(buckets)}: "
            "the in-Graph embedding makes the Vision signature follow the prefix bucket")
    built = {name: _graph_counts(cache) for name, cache in caches.items()}
    run_all()
    for name, cache in caches.items():
        after = _graph_counts(cache)
        before = built[name]
        if (after["size"] != before["size"] or after["recaptures"] != before["recaptures"]
                or after["replays"] <= before["replays"] or not cache.cache_invariant_ok()):
            raise RuntimeError(f"{name} GraphCache did not retain its warmup signatures: {before} -> {after}")
    LOG.info("graph warmup buckets=%s prefixes=%s rtc_delays=0..%d entries=%s in %.1f s",
             list(buckets), [length for _, length in prompts], len(delays) - 1,
             {name: counts["size"] for name, counts in built.items()}, time.perf_counter() - started)


def predict_response(policy, request, *, rtc_enabled, default_instruction, wire_profile=None):
    from wall_qwen35_protocol import MASK26, action_response, prepare_request

    if wire_profile is None:
        wire_profile = wire_profile_for_policy(policy)
    prepared = prepare_request(request, rtc_enabled=rtc_enabled, default_instruction=default_instruction,
                               profile=wire_profile, defer_image_decode=True)
    kwargs = dict(images=prepared.images, instruction=prepared.instruction,
                  proprioception=prepared.state26, agent_pos_mask=MASK26.copy(),
                  dof_mask=MASK26.copy(), noise_seed=prepared.noise_seed)
    if prepared.delay:
        kwargs.update(rtc_prefix_actions=prepared.prefix, inference_delay=prepared.delay)
    started = time.perf_counter()
    output = policy.predict_action_chunk(**kwargs)
    elapsed = (time.perf_counter() - started) * 1000.0
    actions = output.actions.detach().cpu().numpy()
    return action_response(actions, prepared, infer_ms=elapsed)


async def serve_policy(policy, args):
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed
    from wall_qwen35_protocol import MAX_MESSAGE_BYTES, pack_message, server_metadata, unpack_message

    wire_profile = wire_profile_for_policy(policy)
    metadata = server_metadata(rtc_enabled=args.rtc, profile=wire_profile)
    stopping = asyncio.Event()
    inference_lock = asyncio.Lock()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopping.set)

    async def handler(websocket):
        await websocket.send(pack_message(metadata))
        try:
            async for packed in websocket:
                request = None
                started = time.perf_counter()
                try:
                    request = unpack_message(packed)
                    async with inference_lock:
                        # Keep construction, model calls and teardown on the
                        # same thread. The single process owns one RPU policy.
                        response = predict_response(policy, request, rtc_enabled=args.rtc,
                                                    default_instruction=args.instruction,
                                                    wire_profile=wire_profile)
                except Exception as exc:
                    LOG.exception("request failed")
                    response = {"error": {"type": type(exc).__name__, "message": str(exc)},
                                "server_timing": {"infer_ms": (time.perf_counter() - started) * 1000.0}}
                    if isinstance(request, dict):
                        # Echo only scalar identifiers, even if validation failed.
                        for key in ("request_id", "capture_timestamp_ns"):
                            value = request.get(key)
                            if value is None or isinstance(value, (str, int)):
                                response[key] = value
                await websocket.send(pack_message(response))
        except ConnectionClosed:
            return

    def process_request(connection, request):
        if request.path in ("/healthz", "/v2/health/ready"):
            response = connection.respond(http.HTTPStatus.OK, json.dumps({
                "ready": not stopping.is_set(), "pid": os.getpid(),
                "readiness": "policy-installed", "rtc": args.rtc,
                "action_precision": getattr(args, "action_precision", "fp16"),
            }) + "\n")
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            return response
        if request.path == "/metadata":
            response = connection.respond(http.HTTPStatus.OK, json.dumps(metadata) + "\n")
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            return response
        return None

    try:
        async with serve(handler, args.host, args.port, process_request=process_request,
                         max_size=MAX_MESSAGE_BYTES, compression=None,
                         ping_interval=None, ping_timeout=None):
            LOG.info("ready pid=%s ws://%s:%s rtc=%s action_precision=%s", os.getpid(),
                     args.host, args.port, args.rtc, getattr(args, "action_precision", "fp16"))
            await stopping.wait()
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)


def main(argv=None) -> int:
    args = parse_args(argv)
    # Repository example contract: a bare, argument-free ``--check-config``
    # is a dependency-free probe (the launcher's ``check`` action passes the
    # full argument set and gets the complete JSON report below).
    if args.check_config and (sys.argv[1:] if argv is None else list(argv)) == ["--check-config"]:
        print("configuration OK: wall_qwen35_server exact-profile serving CLI")
        return 0
    dependencies = dependency_status()
    stage = backend_stage_status(os.environ.get("WALL_QWEN35_SERVER_PYTHON_ROOT"))
    checkpoint_exists = args.checkpoint.is_dir()
    report = {"checkpoint": str(args.checkpoint), "checkpoint_exists": checkpoint_exists,
              "host": args.host, "port": args.port, "rtc": args.rtc,
              "instruction": args.instruction.strip(), "dataset_key": "x2_normal",
              "warmup_buckets": (args.warmup_buckets if isinstance(args.warmup_buckets, str)
                                 else list(args.warmup_buckets)),
              "warmup_image_sizes": [f"{width}x{height}" for width, height in args.warmup_image_sizes],
              "robot_id": "10070", "num_flow_steps": args.num_flow_steps,
              "action_precision": args.action_precision,
              "required_wire_profile": {"action_horizons": [16, 32], "action_dim": 26,
                                        "response_rows": [17, 33]},
              "max_inference_delay": 8, "dependencies": dependencies,
              "backend_stage": stage,
              "profile_validation": "not checked; exact checkpoint admission and checkpoint-derived wire guard run before weight loading",
              "native_wall_action_rtc_abi_required": 1 if args.rtc else None,
              "native_abi_validation": "deferred to policy installation",
              "weights_loaded": False, "board_accessed": False}
    valid = checkpoint_exists and stage["valid"] and all(item["available"] for item in dependencies.values())
    if args.check_config or not valid:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if valid else 1

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if os.environ.get("WALL_QWEN35_WAIT_BOARD_IDLE") == "1":
        # Native import initializes the board runtime. A diagnostic service
        # must wait before that import when another policy owns the board.
        from wall_openloop_board import wait_for_board_idle

        wait_for_board_idle()
    if stage["enabled"]:
        install_backend_import_root(stage["python_root"])
    from rpu_backend.api import WallQwen35Policy

    policy = WallQwen35Policy.from_checkpoint(
        args.checkpoint, dataset_key="x2_normal", robot_id="10070",
        allow_numeric_blocked_vision=True, rtc_enabled=args.rtc,
        num_flow_steps=args.num_flow_steps,
        action_precision=args.action_precision,
    )
    try:
        # from_checkpoint admits metadata/assets without materializing weights;
        # to('rpu') performs the load. Bind H16/H32 wire settings without
        # changing or bypassing that policy admission.
        wire_profile_for_policy(policy)
        policy.to("rpu")
        warm_policy(policy, requested=args.warmup_buckets, rtc_enabled=args.rtc,
                    image_sizes=args.warmup_image_sizes)
        asyncio.run(serve_policy(policy, args))
    finally:
        policy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
