"""Explicitly unsafe diagnostic for known-failing Wall preprocessing kernels.

This may fail or hang the device. Run only with the canonical board lease,
an external timeout, RPU_SOURCE_OPS=vision and --allow-known-unsafe. The normal
policy never installs this Graph. Only a pointer-free JSON receipt is exported;
generated image data stays in process. Passing this harness is not release admission.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

def reference(image, size):
    from rpu_backend.adapters.wall_qwen35.preprocessing import _pack_image_array
    height, width = size
    return _pack_image_array(image.resize((width, height), Image.Resampling.BICUBIC), np.float16)


def graph_state(processor):
    entries = list(processor.cache.snapshot())
    return dict(size=processor.cache.size(), invariant=processor.cache.cache_invariant_ok(),
                captures=sum(1 + e.recapture_count for e in entries),
                replays=sum(e.replay_count for e in entries),
                segments=[e.segment_count for e in entries])


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iters', type=int, default=40)
    parser.add_argument('--allow-known-unsafe', action='store_true',
                        help='acknowledge that these quarantined kernels may fail or hang the device')
    args = parser.parse_args()
    if not args.allow_known_unsafe:
        parser.error('known-failing device kernels require explicit --allow-known-unsafe')
    if args.iters < 1 or args.output.exists():
        parser.error('positive --iters and a fresh --output are required')
    root = Path(__file__).resolve().parents[1]
    args.output = args.output.resolve()
    if args.output == root or root in args.output.parents:
        parser.error('diagnostic receipts must remain outside the repository')
    # Parse and require acknowledgment before importing anything that can load
    # Rhino Launch or probe the board. This flag does not enable policy routing.
    os.environ['RPU_WALL_QWEN35_PREPROCESS_DIAGNOSTIC'] = '1'
    import rpu_backend  # noqa: F401
    from rpu_backend.adapters.wall_qwen35.preprocess_graph import WallImagePreprocessGraph
    from rpu_backend.adapters.wall_qwen35.preprocessing import _dataset_v2_size, _submit_image_patches
    torch.set_num_threads(8)
    rng = np.random.default_rng(8421)
    processor = None
    report = dict(passed=False, cases=[], timing={}, diagnostic_only=True,
                  known_device_failures=True, explicit_unsafe_acknowledgment=True,
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    retained = []
    source_cases = [((1080,1920),(480,640),(480,640)), ((224,224),)*3,
                    ((65,97),(17,35),(1,1)), ((1080,1920),(480,640),(480,640))]
    try:
        processor = WallImagePreprocessGraph()
        for source_shapes in source_cases:
            sizes = [_dataset_v2_size((w,h)) for h,w in source_shapes]
            images_a = [Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))
                        for h,w in source_shapes]
            images_b = [image.copy() for image in images_a]
            for image in images_b:
                image.paste((201,7,255),(0,0,image.width//2+1,image.height))
            repeated = []
            for turn, images in enumerate((images_a, images_b, images_a)):
                input_hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
                expected = np.concatenate([reference(im, size) for im,size in zip(images,sizes)])
                result = processor(images,sizes)
                actual = result.cpu().numpy()
                mismatches = int(np.count_nonzero(actual.view(np.uint16) != expected.view(np.uint16)))
                state = graph_state(processor)
                case = dict(shape=source_shapes, turn=turn, bit_mismatches=mismatches, graph=state)
                report['cases'].append(case)
                print(case, flush=True)
                require(mismatches == 0, 'Pillow same-dtype parity failed')
                require(result.dtype == torch.float16 and result.device.type == 'rpu'
                        and result.is_contiguous() and tuple(result.shape) == expected.shape
                        and np.isfinite(actual).all(), 'output contract failed')
                require(state == dict(size=1,invariant=True,captures=1,replays=turn,segments=[1]),
                        'Graph BUILD/REPLAY lifecycle failed')
                require(input_hashes == [hashlib.sha256(image.tobytes()).hexdigest() for image in images],
                        'caller images were modified')
                for old, gold in retained:
                    np.testing.assert_array_equal(old.cpu().numpy().view(np.uint16), gold.view(np.uint16))
                retained.append((result, actual.copy()))
                repeated.append(actual.copy())
            require(np.array_equal(repeated[0].view(np.uint16), repeated[2].view(np.uint16)),
                    'A/B/A repeatability failed')
            require(not np.array_equal(repeated[0].view(np.uint16), repeated[1].view(np.uint16)),
                    'changed input was not reflected in output')

        # Match the residency of the output: CPU Pillow + pack + upload versus
        # raw byte upload + synchronous RPU Graph. Warm both before alternating.
        with ThreadPoolExecutor(max_workers=6) as pool:
            def cpu():
                pixels = np.empty((sum(h*w//256 for h,w in sizes),1536), dtype=np.float16)
                for future in _submit_image_patches(images, sizes, pool, torch.float16, pixels):
                    future.result()
                return torch.from_numpy(pixels).to('rpu')
            operations = dict(cpu_pack_upload=cpu, rpu_graph=lambda: processor(images,sizes))
            for operation in operations.values():
                for _ in range(3):
                    operation()
                    torch.rpu.synchronize()
            samples = {name: [] for name in operations}
            before = graph_state(processor)
            for trial in range(args.iters):
                for name in (list(operations) if trial % 2 == 0 else list(reversed(operations))):
                    start = time.perf_counter_ns()
                    value = operations[name]()
                    torch.rpu.synchronize()
                    samples[name].append((time.perf_counter_ns()-start)/1e6)
            report['timing'] = {name: dict(samples_ms=values,
                p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values,95)))
                for name,values in samples.items()}
            after = graph_state(processor)
            require(after['captures'] == before['captures'] == 1 and after['invariant']
                    and after['size'] == 1 and after['replays'] == before['replays'] + args.iters,
                    'timed Graph lifecycle failed')
            report['graph_after_timing'] = after
            report['timing_synchronized'] = True
        report['passed'] = True
        print(report['timing'], flush=True)
    except BaseException as error:
        report['failure_type'] = type(error).__name__
        raise
    finally:
        if processor is not None:
            try:
                processor.close()
                state = graph_state(processor)
                require(state['size'] == 0 and state['invariant'], 'cache teardown failed')
                for old, gold in retained:
                    np.testing.assert_array_equal(old.cpu().numpy().view(np.uint16), gold.view(np.uint16))
                report['teardown_passed'] = True
            except BaseException as error:
                report['teardown_passed'] = report['passed'] = False
                report['teardown_failure_type'] = type(error).__name__
        os.umask(0o077)
        args.output.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with args.output.open('x') as file:
            json.dump(report,file,indent=2)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
