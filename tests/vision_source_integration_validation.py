#!/usr/bin/env python3
"""Independent, local-only Wall Vision source integration verifier.

Run ``gold`` on CPU first, then run ``validate``, ``layers`` and ``timing`` in
separate board processes under the canonical board lease. Gold and receipts
must live outside the repository. No release REF is an accuracy reference.
This verifier admits only the Vision component. Prefill, Action and full-policy
quality are outside its pass decision.

Example (source the configured environment before each command)::

    RPU_SOURCE_OPS= python tests/vision_source_integration_validation.py gold \
        --output /tmp/vision-gold
    RPU_SOURCE_OPS=vision python tests/vision_source_integration_validation.py validate \
        --gold /tmp/vision-gold --output /tmp/vision-validation
    RPU_SOURCE_OPS=vision python tests/vision_source_integration_validation.py layers \
        --gold /tmp/vision-gold --output /tmp/vision-layers
    RPU_SOURCE_OPS=vision python tests/vision_source_integration_validation.py timing \
        --gold /tmp/vision-gold --validation /tmp/vision-validation/receipt.json \
        --warmup 3 --iters 40 --output /tmp/vision-timing

The reference process must use an empty ``RPU_SOURCE_OPS`` value and every RPU
candidate command must use exactly ``RPU_SOURCE_OPS=vision``. ``timing``
requires hard semantic and retained Graph gates to pass. It measures the Vision
component, not an individual kernel or Wall action.

Synchronization is the complete ``tower(...)`` return boundary: its retained
Graph or debug one-shot scope exits through ``graph.end()``, and native BUILD,
REPLAY (including the prepared fast path) and one-shot submissions all call
``enqueu_batch(wait_finish=true)`` in ``src/graph/graph_runtime_execute.cpp``.
RhinoForge exposes no ``torch.rpu.synchronize`` API. Correctness commands also
materialize outputs on CPU; direct-fusion timing ends at the synchronous write
to the caller-owned RPU destination, without adding a host output transfer.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path('/mnt/nvme/miyaa/work/ckpt/0_200000')
DEFAULT_DATASET = Path('/mnt/nvme/miyaa/work/dataset/20260122-day-put_spoon_to_bowl@MASTER_SLAVE_MODE@2026_01_22_18_19_18')
GOLD_SCHEMA = 'rhinoforge-vision-independent-gold-v2'
RECEIPT_SCHEMA = 'rhinoforge-vision-integration-validation-v2'
EVIDENCE_VERSION = 'wall-qwen35-vision-component-v2'
ROW_COSINE_MEAN_MIN = 0.999
# A scale-sensitive budget derived from the already-established directional
# budget: equal-norm vectors at cosine 0.999 have relative L2 sqrt(2*(1-cos)).
RELATIVE_L2_MAX = math.sqrt(2.0 * (1.0 - ROW_COSINE_MEAN_MIN))
THRESHOLDS = {
    'row_cosine_mean_min': ROW_COSINE_MEAN_MIN,
    'row_cosine_min_min': 0.90,
    'relative_l2_max': RELATIVE_L2_MAX,
    'legacy_relative_denominator_floor': 1e-6,
    'near_zero_row_norm': 1e-8,
    'near_zero_row_max_abs': 1e-6,
}
SOURCE_KERNELS = {
    'layernorm_f16', 'rope_f16', 'gelu_f16', 'all_reduce_residual',
    'vision_qkv', 'vision_o', 'vision_up', 'vision_down', 'patch_embedding',
    'merger_fc1', 'merger_fc2', 'kcache_insert_f16', 'vcache_insert_f16',
    'flash_attention_varlen_f16', 'vision_add_f16', 'fill_f16', 'all_gather_f16',
}
SOURCE_UNTRACKED_ROOTS = frozenset({
    'cmake', 'docs', 'examples', 'include', 'kernels', 'knowledge', 'python',
    'runtime', 'scripts', 'src', 'tests', 'tools',
})
SOURCE_UNTRACKED_SUFFIXES = frozenset({
    '.c', '.cc', '.cmake', '.cpp', '.cxx', '.h', '.hpp', '.inc', '.json',
    '.md', '.py', '.sh', '.toml', '.txt', '.yaml', '.yml',
})
ROLES = ('last_hidden_state', 'pooler_output')
COMPONENT_STATUS = ('component-only; Vision precision/runtime gates only; '
                    'Prefill, Action and full-policy quality are out of scope')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def tensor_hash(value):
    import torch
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tensor_metadata(value):
    return {'shape': list(value.shape), 'dtype': str(value.dtype),
            'device': value.device.type, 'stride': list(value.stride()),
            'sha256': tensor_hash(value)}


def owned_cpu_tensor(value, dtype):
    """Detach a checkpoint tensor from its safetensors-backed mapping."""
    return value.to(device='cpu', dtype=dtype, copy=True).contiguous()


def source_untracked_path(name):
    """Select untracked source/config files without absorbing user artifacts."""
    path = Path(name)
    return (bool(path.parts) and path.parts[0] in SOURCE_UNTRACKED_ROOTS
            or path.suffix.lower() in SOURCE_UNTRACKED_SUFFIXES)


def source_identity(root):
    root = Path(root).resolve()
    tracked = subprocess.check_output(
        ['git', '-C', str(root), 'ls-files', '-z', '--cached']
    ).decode().split('\0')
    untracked = subprocess.check_output(
        ['git', '-C', str(root), 'ls-files', '-z', '--others', '--exclude-standard']
    ).decode().split('\0')
    paths = tracked + [name for name in untracked if source_untracked_path(name)]
    files = {}
    for name in sorted(set(filter(None, paths))):
        path = root / name
        if path.is_symlink():
            # Bind the link as a link, never traverse outside the source tree.
            files[name] = {'symlink': os.readlink(path)}
        elif path.is_file():
            files[name] = sha256(path)
        else:
            files[name] = {'missing': True}
    return {'root': str(root), 'head': subprocess.check_output(
        ['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        'workspace_sha256': json_hash(files), 'files': files}


def source_ops_runtime_identity(root, backend):
    """Bind the recorded source tree to the loader-verified rpu_ops object."""
    extension = getattr(backend, '_cpp_ext', None)
    loaded = getattr(extension, '_source_ops_loaded_identity', None)
    if not isinstance(loaded, dict):
        raise RuntimeError('source Vision requires a loader-verified rpu_ops identity')
    required = {'schema', 'abi_version', 'soname', 'sha256', 'path'}
    if set(loaded) != required:
        raise RuntimeError('loader-verified rpu_ops identity has unexpected fields')
    abi_version = loaded['abi_version']
    if (loaded['schema'] != 'rhinoforge-rpu-ops-identity-v1'
            or not isinstance(abi_version, int)
            or isinstance(abi_version, bool)
            or abi_version <= 0
            or loaded['soname'] != f'librpu_ops.so.{abi_version}'):
        raise RuntimeError(
            'loader-verified rpu_ops identity has an invalid ABI/SONAME pair')
    library = Path(loaded['path']).resolve(strict=True)
    if sha256(library) != loaded['sha256']:
        raise RuntimeError('loaded rpu_ops library changed after verified preload')

    build_path = library.parent.parent / 'share/rpu_ops/build.json'
    try:
        build = json.loads(build_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError('loaded rpu_ops install has no valid build manifest') from error
    if (build.get('schema') != 'rpu-ops-build-v1'
            or build.get('abi_version') != loaded['abi_version']
            or not isinstance(build.get('sources'), dict)
            or not build['sources']):
        raise RuntimeError('loaded rpu_ops build manifest is incompatible')
    root = Path(root).resolve(strict=True)
    kernels_root = (root / 'kernels').resolve(strict=True)
    for name, metadata in build['sources'].items():
        if (not isinstance(name, str) or not isinstance(metadata, dict)
                or not isinstance(metadata.get('sha256'), str)):
            raise RuntimeError('loaded rpu_ops build manifest has an invalid source row')
        source = (kernels_root / name).resolve(strict=True)
        if kernels_root not in source.parents or sha256(source) != metadata['sha256']:
            raise RuntimeError(f'loaded rpu_ops source identity mismatch: {name}')
    catalog_path = library.parent.parent / 'share/rpu_ops/catalog.json'
    if not catalog_path.is_file():
        raise RuntimeError('loaded rpu_ops install has no kernel catalog')
    return {
        'loader_identity': {**loaded, 'path': str(library)},
        'build_manifest_path': str(build_path.resolve()),
        'build_manifest_sha256': sha256(build_path),
        'catalog_path': str(catalog_path.resolve()),
        'catalog_sha256': sha256(catalog_path),
        'source_count': len(build['sources']),
    }


def reference_dependencies():
    import torch
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from rpu_backend.adapters.wall_qwen35 import preprocessing
    return {'torch': torch.__version__, 'transformers': transformers.__version__,
            'hf_vision_source_sha256': sha256(inspect.getsourcefile(modeling_qwen3_5)),
            'preprocessing_sha256': sha256(inspect.getsourcefile(preprocessing)),
            'openloop_sha256': sha256(ROOT / 'examples/wall_qwen35_openloop.py'),
            'attention': 'HF eager, CPU FP32 matmul/softmax, eval, inference_mode',
            'threads': torch.get_num_threads(), 'mkldnn': torch.backends.mkldnn.enabled,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}


def load_tower(checkpoint, dtype):
    """Read only visual checkpoint weights; never load the language/action model."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config.vision_config._attn_implementation = 'eager'
    with torch.device('meta'):
        tower = Qwen3_5VisionModel(config.vision_config)
    states, identities = {}, {}
    with safe_open(str(checkpoint / 'model.safetensors'), framework='pt', device='cpu') as handle:
        for name in sorted(handle.keys()):
            if name.startswith('model.visual.'):
                value = handle.get_tensor(name)
                identities[name] = tensor_metadata(value)
                # ``Tensor.to`` is an identity operation when the checkpoint
                # tensor is already FP32.  With ``assign=True`` below, keeping
                # that tensor would make the module parameter alias the
                # safetensors mapping.  The rounded-anchor pass mutates module
                # parameters, so every assigned value must own its storage.
                states[name[len('model.visual.'):]] = owned_cpu_tensor(value, dtype)
    tower.load_state_dict(states, strict=True, assign=True)
    # HF's nonpersistent frequency buffer was constructed under the meta device.
    head_dim = config.vision_config.hidden_size // config.vision_config.num_heads
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float32) / (head_dim // 2)))
    tower.rotary_pos_emb.register_buffer('inv_freq', inv_freq, persistent=False)
    if any(v.is_meta for v in (*tower.parameters(), *tower.buffers())):
        raise RuntimeError('unmaterialized Vision state')
    return tower.eval(), identities


def real_fixtures(checkpoint, dataset):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    from rpu_backend.adapters.wall_qwen35.checkpoint import (
        _build_wall_qwen35_meta_model, _load_wall_qwen35_hf_processor,
        extend_wall_qwen35_tokenizer,
    )
    from rpu_backend.adapters.wall_qwen35.preprocessing import prepare_wall_qwen35_input
    spec = importlib.util.spec_from_file_location('vision_verifier_openloop', ROOT / 'examples/wall_qwen35_openloop.py')
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    episode = runner._parse_episode(dataset, checkpoint, instruction_source='distribute', max_requests=2)
    if len(episode['segments']) < 2:
        raise ValueError('two distinct recorded requests are required')
    processor = _load_wall_qwen35_hf_processor(checkpoint)
    extend_wall_qwen35_tokenizer(processor.tokenizer, target_vocab=256277)
    processor.tokenizer.padding_side = 'right'
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = 'eager'
    config.text_config._attn_implementation = 'eager'
    model = _build_wall_qwen35_meta_model(config, Qwen3_5ForConditionalGeneration)
    normalizer = torch.load(checkpoint / 'normalizer_propri.pth', map_location='cpu', weights_only=True)
    cases, metadata = {}, {}
    for index, segment in enumerate(episode['segments'][:2]):
        frame = int(segment['start'])
        images = {name: values[frame] for name, values in episode['frames'].items()}
        prepared = prepare_wall_qwen35_input(
            processor, model, images=images,
            instruction={'task': episode['base_instruction'], 'detail': segment['caption']},
            state=runner._make_state26(episode['trajectory'][frame]),
            state_min=normalizer['min.x2_normal'], state_delta=normalizer['delta.x2_normal'],
            dataset_key='x2_normal', robot_id='10070', agent_pos_mask=runner.MASK26,
            dof_mask=runner.MASK26, pixel_dtype=torch.float32,
        )
        if prepared.image_grid_thw.tolist() != [[1, 8, 14], [1, 10, 14], [1, 10, 14]]:
            raise ValueError('recorded episode image geometry changed')
        name = 'real_' + ('a' if index == 0 else 'b')
        cases[name] = {'pixels_fp32': prepared.pixel_values.contiguous(),
                       'pixels_fp16': prepared.pixel_values.half().contiguous(),
                       'grid': prepared.image_grid_thw}
        metadata[name] = {'request_index': index, 'frame': frame,
                          'camera_rgb_sha256': {key: hashlib.sha256(image.tobytes()).hexdigest() for key, image in images.items()},
                          'prefix_length': prepared.prefix_length}
    if torch.equal(cases['real_a']['pixels_fp16'], cases['real_b']['pixels_fp16']):
        raise ValueError('recorded A and B inputs must differ')
    return cases, metadata


def cpu_reference(tower, case, rounded):
    import torch
    layers = []
    hooks = [block.register_forward_hook(
        lambda module, inputs, output: layers.append(output.detach().float().clone())
    ) for block in tower.blocks]
    try:
        with torch.inference_mode():
            pixels = case['pixels_fp16'].float() if rounded else case['pixels_fp32']
            output = tower(pixels, grid_thw=case['grid'])
        return {**{role: getattr(output, role).detach().float().clone() for role in ROLES},
                'layers': torch.stack(layers)}
    finally:
        for hook in hooks:
            hook.remove()


def make_gold(args, output):
    import torch
    from rpu_backend.adapters.wall_qwen35.checkpoint import preflight_wall_qwen35_checkpoint
    admission = preflight_wall_qwen35_checkpoint(args.checkpoint)
    checkpoint_hashes = dict(admission.file_sha256)
    cases, metadata = real_fixtures(args.checkpoint, args.dataset)
    for tag, seed in (('a', 3407), ('b', 93407)):
        generator = torch.Generator().manual_seed(seed)
        # Normalized static RGB frames obey temporal duplication and merge order.
        from PIL import Image
        from rpu_backend.adapters.wall_qwen35.preprocessing import _numpy_image_inputs
        from rpu_backend.adapters.wall_qwen35.checkpoint import _load_wall_qwen35_hf_processor
        processor = _load_wall_qwen35_hf_processor(args.checkpoint)
        images = [Image.fromarray(torch.randint(0, 256, (224, 224, 3), generator=generator, dtype=torch.uint8).numpy()) for _ in range(3)]
        packed = _numpy_image_inputs(processor.image_processor, images)
        cases['maximum_' + tag] = {'pixels_fp32': packed['pixel_values'],
                                  'pixels_fp16': packed['pixel_values'].half(),
                                  'grid': packed['image_grid_thw']}
        metadata['maximum_' + tag] = {'seed': seed, 'kind': 'synthetic RGB maximum-envelope holdout'}
    fixture_path = output / 'fixtures.pt'
    torch.save(cases, fixture_path)
    tower, weights = load_tower(args.checkpoint, torch.float32)
    manifest = {'schema': GOLD_SCHEMA, 'evidence_version': EVIDENCE_VERSION,
                'verifier_sha256': sha256(__file__), 'checkpoint': str(args.checkpoint),
                'checkpoint_file_sha256': checkpoint_hashes, 'vision_weights': weights,
                'vision_weight_tree_sha256': json_hash(weights),
                'dataset': str(args.dataset), 'fixture_metadata': metadata,
                'fixture_tensors': {name: {k: tensor_metadata(v) for k, v in case.items()} for name, case in cases.items()},
                'fixtures_sha256': sha256(fixture_path), 'dependencies': reference_dependencies(),
                'thresholds': THRESHOLDS, 'source_kernel_whitelist': sorted(SOURCE_KERNELS),
                'metric_definition': {
                    'acceptance': (
                        'finite shape match; relative_l2 <= sqrt(2*(1-0.999)); '
                        'row cosine mean >= 0.999 and minimum >= 0.90; '
                        'near-zero reference rows use max_abs <= 1e-6'
                    ),
                    'relative_l2_rationale': (
                        'scale-sensitive companion derived from the established '
                        'row-cosine mean error budget, without candidate tuning'
                    ),
                    'legacy_global_max_relative': (
                        'reported with denominator floor 1e-6 for v1 continuity; '
                        'diagnostic only because near-zero elements dominate it'
                    ),
                },
                'source_operator_selection': {'reference': [], 'source': ['vision']},
                'support_status': COMPONENT_STATUS,
                'reference_files': {}}
    for reference_name, rounded in (('checkpoint_fp32', False), ('rounded_weights_inputs_fp32', True)):
        if rounded:
            with torch.no_grad():
                for parameter in tower.parameters():
                    parameter.copy_(parameter.half().float())
        for case_name, case in cases.items():
            print(f'FP32 reference {reference_name}/{case_name}', flush=True)
            result = cpu_reference(tower, case, rounded)
            if not all(bool(torch.isfinite(value).all()) for value in result.values()):
                raise RuntimeError('independent FP32 gold is non-finite')
            path = output / f'{reference_name}-{case_name}.pt'
            torch.save(result, path)
            manifest['reference_files'][path.name] = sha256(path)
            del result
    if dict(preflight_wall_qwen35_checkpoint(args.checkpoint).file_sha256) != checkpoint_hashes:
        raise RuntimeError('checkpoint changed while generating gold')
    write_json(output / 'gold.json', manifest)
    return {'gold_sha256': sha256(output / 'gold.json'), 'gold': str(output),
            'passed': True, 'board_used': False, 'reference_count': len(manifest['reference_files'])}


def check_gold(path):
    import torch
    manifest = json.loads((path / 'gold.json').read_text())
    if manifest.get('schema') != GOLD_SCHEMA or manifest.get('evidence_version') != EVIDENCE_VERSION:
        raise RuntimeError('gold uses a different Vision validation contract version')
    if manifest['verifier_sha256'] != sha256(__file__):
        raise RuntimeError('verifier changed after gold freeze')
    if manifest['thresholds'] != THRESHOLDS or manifest['source_kernel_whitelist'] != sorted(SOURCE_KERNELS):
        raise RuntimeError('frozen acceptance contract changed')
    if manifest['dependencies'] != reference_dependencies():
        raise RuntimeError('reference dependency identity changed')
    hashes = {'fixtures.pt': manifest['fixtures_sha256'], **manifest['reference_files']}
    for name, expected in hashes.items():
        if sha256(path / name) != expected:
            raise RuntimeError(f'frozen gold changed: {name}')
    return manifest, torch.load(path / 'fixtures.pt', map_location='cpu', weights_only=True)


def metrics(candidate, reference):
    import torch
    if candidate.shape != reference.shape:
        return {'passed': False, 'shape_match': False,
                'candidate_shape': list(candidate.shape), 'reference_shape': list(reference.shape)}
    x, y = candidate.detach().cpu().float(), reference.detach().cpu().float()
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    if not finite:
        return {'passed': False, 'shape_match': True, 'finite': False,
                'candidate_nonfinite': int((~torch.isfinite(x)).sum()),
                'nonfinite_first_indices': (~torch.isfinite(x)).nonzero()[:8].tolist()}
    delta = x - y
    xr, yr = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
    nx, ny = xr.norm(dim=-1), yr.norm(dim=-1)
    active = ny > THRESHOLDS['near_zero_row_norm']
    cosine = (xr * yr).sum(-1) / (nx * ny).clamp_min(1e-30)
    values = cosine[active].clamp(-1, 1)
    nearzero = not bool((delta.reshape_as(xr)[~active].abs() > THRESHOLDS['near_zero_row_max_abs']).any())
    reference_norm = y.norm()
    relative_l2_applicable = bool(reference_norm > THRESHOLDS['near_zero_row_norm'])
    relative_l2 = (float(delta.norm() / reference_norm)
                   if relative_l2_applicable else None)
    relative_l2_passed = (relative_l2 <= THRESHOLDS['relative_l2_max']
                          if relative_l2_applicable else nearzero)
    legacy_relative = delta.abs() / y.abs().clamp_min(
        THRESHOLDS['legacy_relative_denominator_floor'])
    legacy_max_relative = float(legacy_relative.max())
    absolute = delta.abs().reshape(-1)
    result = {'shape_match': True, 'finite': True, 'max_abs': float(delta.abs().max()),
              'mean_abs': float(delta.abs().mean()),
              'absolute_error_p95': float(torch.quantile(absolute, .95)),
              'absolute_error_p99': float(torch.quantile(absolute, .99)),
              'relative_l2': relative_l2,
              'relative_l2_gate_applicable': relative_l2_applicable,
              'relative_l2_passed': relative_l2_passed,
              'zero_reference_rows': int((~active).sum()), 'zero_row_absolute_passed': nearzero,
              'row_cosine_mean': float(values.mean()) if values.numel() else None,
              'row_cosine_p01': float(torch.quantile(values, .01)) if values.numel() else None,
              'row_cosine_min': float(values.min()) if values.numel() else None,
              'max_abs_flat_index': int(delta.abs().argmax()),
              'legacy_global_max_relative': {
                  'value': legacy_max_relative,
                  'flat_index': int(legacy_relative.argmax()),
                  'denominator_floor': THRESHOLDS['legacy_relative_denominator_floor'],
                  'gate_eligible': False,
                  'decision': 'diagnostic_only; near-zero elements can dominate',
              }}
    cosine_passed = (not values.numel()
                     or (result['row_cosine_mean'] >= THRESHOLDS['row_cosine_mean_min']
                         and result['row_cosine_min'] >= THRESHOLDS['row_cosine_min_min']))
    result['row_cosine_passed'] = bool(cosine_passed)
    result['passed'] = bool(nearzero and relative_l2_passed and cosine_passed)
    return result


def compare_outputs(gold, case_name, tensors, layers=False):
    import torch
    comparisons = {}
    for reference_name in ('checkpoint_fp32', 'rounded_weights_inputs_fp32'):
        reference = torch.load(gold / f'{reference_name}-{case_name}.pt', weights_only=True, map_location='cpu')
        result = {role: metrics(value, reference[role]) for role, value in tensors.items() if role in ROLES}
        if layers:
            result['layers'] = [metrics(value, reference['layers'][index]) for index, value in enumerate(tensors['layers'])]
            result['first_failing_layer'] = next((index for index, value in enumerate(result['layers']) if not value['passed']), None)
        comparisons[reference_name] = result
    return comparisons


def comparisons_pass(comparisons):
    return all(item['passed'] for branch in comparisons.values() for role, item in branch.items() if role in ROLES)


def source_vision_selected(raw=None):
    raw = os.environ.get('RPU_SOURCE_OPS', '') if raw is None else raw
    return raw == 'vision'


def require_canonical_selector(command, raw=None):
    """Reject selector mixing before loading the native backend."""
    raw = os.environ.get('RPU_SOURCE_OPS', '') if raw is None else raw
    expected = '' if command == 'gold' else 'vision'
    if raw != expected:
        rendered = '<empty>' if expected == '' else expected
        raise RuntimeError(
            f'{command} requires exactly RPU_SOURCE_OPS={rendered}; got {raw!r}'
        )
    return raw


def source_kernel_coverage(kernels, source=True):
    names = set(kernels)
    if not source:
        return [], [], []
    return (sorted(names & SOURCE_KERNELS),
            sorted(SOURCE_KERNELS - names),
            sorted(names - SOURCE_KERNELS))


def graph_state(tower, output, label):
    cache = tower._rpu_vision_graph_cache
    entries = list(cache.snapshot())
    plan = cache.lookup(tower._rpu_vision_graph_sig).dump_replay_plan() if entries else ''
    (output / f'{label}.replay-plan.txt').write_text(plan)
    kernels = Counter(re.findall(r'\bkind=Kernel\s+[^\n]*?\bkernel=(\S+)', plan))
    source = source_vision_selected()
    observed, missing, unknown = source_kernel_coverage(kernels, source)
    result = {'size': int(cache.size()), 'invariant_ok': bool(cache.cache_invariant_ok()),
              'replays': sum(int(e.replay_count) for e in entries),
              'recaptures': sum(int(e.recapture_count) for e in entries),
              'entries': [{'replay_count': int(e.replay_count), 'recapture_count': int(e.recapture_count),
                           'kernel_count': int(e.kernel_count), 'segment_count': int(e.segment_count),
                           'non_replayable_reason': str(e.non_replayable_reason)} for e in entries],
              'kernel_counts': dict(kernels), 'source_kernels_observed': observed,
              'missing_source_kernels': missing, 'unknown_source_kernels': unknown,
              'plan_sha256': sha256(output / f'{label}.replay-plan.txt')}
    result['passed'] = (len(entries) == 1 and result['size'] == 1 and result['invariant_ok']
                        and result['recaptures'] == 0 and bool(kernels)
                        and not missing and not unknown
                        and all(e['kernel_count'] > 0 and e['segment_count'] == 1 and not e['non_replayable_reason'] for e in result['entries']))
    return result


def install_candidate(args, manifest):
    import torch
    from rpu_backend.adapters.qwen3_5.vision import install_qwen3_5_vision_for_rpu
    if args.checkpoint != Path(manifest['checkpoint']):
        raise ValueError('checkpoint differs from frozen reference')
    tower, identity = load_tower(args.checkpoint, torch.float16)
    if json_hash(identity) != manifest['vision_weight_tree_sha256']:
        raise RuntimeError('candidate checkpoint Vision weights differ from frozen gold')
    if sha256(args.checkpoint / 'config.json') != manifest['checkpoint_file_sha256']['config.json']:
        raise RuntimeError('candidate config differs from frozen gold')
    tower._wall_qwen35_packed_vision = True
    tower._wall_qwen35_vision_graph_op_id = 'rpu_wall_qwen35_vision'
    install_qwen3_5_vision_for_rpu(tower, max_seq_len=588)
    if not tower._rpu_vision_step0 or not tower._rpu_vision_has_merger or tower._rpu_vision_graph_disable:
        raise RuntimeError('verification requires source STEP0, merger and retained Graph')
    return tower


def output_tensors(result):
    return {role: getattr(result, role) for role in ROLES}


def cpu_copy(result):
    return {role: value.detach().cpu().clone() for role, value in output_tensors(result).items()}


def output_contract(result, rows):
    import torch
    values = output_tensors(result)
    return (values['last_hidden_state'].shape == (rows, 1024)
            and values['last_hidden_state'].dtype == torch.float16
            and values['last_hidden_state'].device.type == 'rpu'
            and values['pooler_output'].shape == (rows // 4, 2048)
            and values['pooler_output'].dtype == torch.float32
            and values['pooler_output'].device.type == 'cpu'
            and all(value.is_contiguous() and bool(torch.isfinite(value.cpu()).all()) for value in values.values()))


def validate(args, output, manifest, cases):
    import torch
    tower = install_candidate(args, manifest)
    report = {'groups': {}, 'hard_gates_passed': True, 'graph_gates_passed': True,
              'numeric_gates_passed': True, 'task_quality': 'not_evaluated; Vision component only'}
    for group in ('real', 'maximum'):
        a, b = cases[group + '_a'], cases[group + '_b']
        tower._rpu_vision_graph_cache.clear()
        pixel = a['pixels_fp16'].to('rpu')
        retained, snapshots, outputs, states = [], [], [], []
        mutation_ok = pointer_ok = output_ok = True
        original_pointer = pixel.data_ptr()
        for index, case in enumerate((a, b, a, a)):
            if index == 3:
                pixel = a['pixels_fp16'].clone().to('rpu')
                pointer_ok &= pixel.data_ptr() != original_pointer
            else:
                pixel.copy_(case['pixels_fp16'])
                pointer_ok &= pixel.data_ptr() == original_pointer
            before = tensor_metadata(pixel)
            grid_before = tensor_metadata(case['grid'])
            grid_pointer = case['grid'].data_ptr()
            input_pointer = pixel.data_ptr()
            result = tower(pixel, grid_thw=case['grid'])
            mutation_ok &= tensor_metadata(pixel) == before and pixel.data_ptr() == input_pointer
            mutation_ok &= tensor_metadata(case['grid']) == grid_before and case['grid'].data_ptr() == grid_pointer
            output_ok &= output_contract(result, pixel.shape[0])
            for old, snapshot in zip(retained, snapshots):
                output_ok &= all(torch.equal(getattr(old, role).cpu(), snapshot[role]) for role in ROLES)
                output_ok &= all(getattr(old, role).data_ptr() != getattr(result, role).data_ptr() for role in ROLES)
            retained.append(result)
            snapshots.append(cpu_copy(result))
            outputs.append(compare_outputs(args.gold, group + ('_b' if index == 1 else '_a'), snapshots[-1]))
            states.append(graph_state(tower, output, f'{group}-{index}'))
        repeatable = all(torch.equal(snapshots[0][role], snapshots[index][role]) for role in ROLES for index in (2, 3))
        # Change only wrist cameras: the face attention and merged rows must stay identical.
        mix = b['pixels_fp16'].clone()
        first = int(a['grid'][0].prod())
        mix[:first] = a['pixels_fp16'][:first]
        mixed = tower(mix.to('rpu'), grid_thw=a['grid'])
        isolation = all(torch.equal(getattr(mixed, role).cpu()[:first if role == 'last_hidden_state' else first // 4], snapshots[0][role][:first if role == 'last_hidden_state' else first // 4]) for role in ROLES)
        final = graph_state(tower, output, group + '-final')
        graph_ok = (all(state['passed'] for state in states) and final['passed']
                    and states[0]['replays'] == 0
                    and all(state['replays'] == index for index, state in enumerate(states))
                    and final['replays'] == 4)
        # Exercise the direct merger-to-language DMA path used by Wall itself.
        tower._rpu_vision_graph_cache.clear()
        counts = (a['grid'].prod(-1) // 4).tolist()
        starts = [3, 3 + counts[0] + 5, 3 + counts[0] + 5 + counts[1] + 7]
        mask = torch.zeros(starts[-1] + counts[-1] + 11, dtype=torch.bool)
        for start, count in zip(starts, counts):
            mask[start:start + count] = True
        targets, fused_states = [], []
        fusion_ok = True
        for index in range(2):
            target = torch.full((1, mask.numel(), 2048), -3.0, dtype=torch.float16).to('rpu')
            result = tower(a['pixels_fp16'].clone().to('rpu'), grid_thw=a['grid'],
                           _rpu_fusion_target=target, _rpu_fusion_run_starts=starts)
            value = target.cpu()
            fusion_ok &= result.last_hidden_state is None and result.pooler_output is None
            fusion_ok &= torch.equal(value[:, mask].squeeze(0).float(), snapshots[0]['pooler_output'])
            fusion_ok &= bool((value[:, ~mask] == -3).all())
            if targets:
                fusion_ok &= target.data_ptr() != targets[0][0].data_ptr()
                fusion_ok &= torch.equal(targets[0][0].cpu(), targets[0][1])
            targets.append((target, value.clone()))
            fused_states.append(graph_state(tower, output, f'{group}-fusion-{index}'))
        graph_ok &= all(state['passed'] and state['replays'] == index for index, state in enumerate(fused_states))
        output_ok &= all(torch.equal(getattr(old, role).cpu(), snapshot[role]) for old, snapshot in zip(retained, snapshots) for role in ROLES)
        hard = bool(mutation_ok and pointer_ok and output_ok and repeatable and isolation and fusion_ok)
        numerical = all(comparisons_pass(comparison) for comparison in outputs)
        report['groups'][group] = {'input_immutable': bool(mutation_ok), 'address_probes_passed': bool(pointer_ok),
                                    'retained_outputs_passed': bool(output_ok), 'exact_a_b_a_repeatability': repeatable,
                                    'camera_isolation_passed': isolation, 'direct_fusion_fresh_destination_passed': bool(fusion_ok),
                                    'comparisons': outputs, 'graph_states': states + [final],
                                    'fusion_graph_states': fused_states, 'hard_gates_passed': hard,
                                    'graph_gates_passed': bool(graph_ok), 'numeric_gates_passed': numerical}
        report['hard_gates_passed'] &= hard
        report['graph_gates_passed'] &= bool(graph_ok)
        report['numeric_gates_passed'] &= numerical
        write_json(output / 'partial.json', report)
    report['passed'] = all(report[key] for key in ('hard_gates_passed', 'graph_gates_passed', 'numeric_gates_passed'))
    return report


def layers(args, output, manifest, cases):
    import torch
    tower = install_candidate(args, manifest)
    torch.rpu.set_debug_export(True)
    report = {'cases': {}, 'passed': True, 'graph_gate': 'not_evaluated; debug uses a separate one-shot process'}
    try:
        for name, case in cases.items():
            result = tower(case['pixels_fp16'].to('rpu'), grid_thw=case['grid'])
            hidden = torch.ops.rpu.qwen3_5_vision_get_dbg_hidden(tower._rpu_vision_handle).cpu().clone()
            if hidden.shape != (24, case['pixels_fp16'].shape[0], 1024):
                raise RuntimeError(f'layer snapshot shape mismatch: {list(hidden.shape)}')
            comparison = compare_outputs(args.gold, name, {**cpu_copy(result), 'layers': hidden}, layers=True)
            report['cases'][name] = comparison
            report['passed'] &= comparisons_pass(comparison) and all(item['passed'] for branch in comparison.values() for item in branch['layers'])
            write_json(output / 'partial.json', report)
    finally:
        torch.rpu.set_debug_export(False)
    return report


def summarize_samples(samples):
    import numpy as np
    median = statistics.median(samples)
    mean = statistics.mean(samples)
    return {'count': len(samples), 'p50_ms': median, 'p95_ms': float(np.quantile(samples, .95)),
            'mad_ms': statistics.median(abs(value - median) for value in samples),
            'cv': statistics.pstdev(samples) / mean if mean else None, 'raw_ms': samples}


def timing(args, output, manifest, cases):
    import torch
    validation = json.loads(args.validation.read_text())
    if validation.get('command') != 'validate' or validation.get('gold_sha256') != sha256(args.gold / 'gold.json'):
        raise RuntimeError('timing requires this gold\'s independent validation receipt')
    if not validation.get('hard_gates_passed') or not validation.get('graph_gates_passed'):
        raise RuntimeError('timing requires passed hard semantic and retained Graph gates')
    current = execution_identity(args)
    if validation.get('execution_identity') != current:
        raise RuntimeError('candidate/runtime changed since validation; rerun validation')
    tower = install_candidate(args, manifest)
    report = {'groups': {}, 'validation_sha256': sha256(args.validation),
              'numerical_gates_passed': bool(validation.get('numeric_gates_passed')),
              'performance_status': COMPONENT_STATUS,
              'boundary': 'complete synchronous tower() return (Graph enqueu_batch wait_finish=true), direct Vision merger-to-language fusion; RPU pixels and destination allocated before timing; output rows materialized in caller-owned RPU destination',
              'warmup': args.warmup, 'passed': True}
    for group in ('real', 'maximum'):
        tower._rpu_vision_graph_cache.clear()
        case = cases[group + '_a']
        pixel = case['pixels_fp16'].to('rpu')
        counts = (case['grid'].prod(-1) // 4).tolist()
        starts = [3, 8 + counts[0], 15 + counts[0] + counts[1]]
        targets = [torch.full((1, starts[-1] + counts[-1] + 11, 2048), -3.0, dtype=torch.float16).to('rpu') for _ in range(2)]
        call_index = 0
        def sample():
            nonlocal call_index
            target = targets[call_index % 2]
            call_index += 1
            # Every previous call has returned after its synchronous Graph
            # submission. The current call includes graph.end() and completion.
            start = time.perf_counter_ns()
            result = tower(pixel, grid_thw=case['grid'], _rpu_fusion_target=target,
                           _rpu_fusion_run_starts=starts)
            return result, (time.perf_counter_ns() - start) / 1e6
        result, cold = sample()
        cold_state = graph_state(tower, output, group + '-cold')
        warm = []
        for _ in range(args.warmup):
            result, duration = sample()
            warm.append(duration)
        before = graph_state(tower, output, group + '-before')
        tower._rpu_vision_graph_cache.freeze()
        samples = []
        for _ in range(args.iters):
            result, duration = sample()
            samples.append(duration)
        after = graph_state(tower, output, group + '-after')
        gate = (cold_state['passed'] and before['passed'] and after['passed']
                and cold_state['replays'] == 0 and before['replays'] == args.warmup
                and after['replays'] - before['replays'] == args.iters
                and result.last_hidden_state is None and result.pooler_output is None
                and all(bool(torch.isfinite(target.cpu()).all()) for target in targets))
        report['groups'][group] = {'cold_build_ms': cold, 'warmup_raw_ms': warm,
                                    'steady_replay': summarize_samples(samples),
                                    'graph_cold': cold_state, 'graph_before': before,
                                    'graph_after': after, 'passed': bool(gate)}
        report['passed'] &= bool(gate)
        tower._rpu_vision_graph_cache.begin_warmup()
        write_json(output / 'partial.json', report)
    return report


def execution_identity(args):
    import torch
    import rpu_backend
    identities = {'rhinoforge': source_identity(ROOT),
                  'rpu_ops': source_identity(args.rpu_ops_root),
                  'loaded_rpu_ops': source_ops_runtime_identity(args.rpu_ops_root, rpu_backend)}
    runtime = {}
    for key in ('RPU_SOURCE_OPS', 'RPU_KERNEL_LIB_PATH', 'RHINO_LAUNCH_LIB_DIR', 'RPU_OPS_LIBRARY',
                'RPU_OPS_LIB_PATH', 'RPU_SOURCE_OPS_LIB_PATH', 'QWEN3_5_VISION_GRAPH_MAX_ENTRIES',
                'RPU_GRAPH_MAX_SEGMENT_ENTRIES', 'RPU_GRAPH_MAX_SEGMENT_COMMAND_MB',
                'RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB', 'LKN_RPU_FREQ_MHZ'):
        value = os.environ.get(key)
        if value is not None:
            runtime[key] = value
    # Hash opaque load assets only; do not inspect or duplicate their payloads.
    files = set()
    for value in runtime.values():
        path = Path(value)
        if path.is_file():
            files.add(path.resolve())
    for root in (args.rpu_ops_root / 'lib', args.rpu_ops_root / 'runtime/launch/lib'):
        if root.is_dir():
            files.update(path.resolve() for path in root.glob('*.so*') if path.is_file())
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and 'rpu_backend' in path and '.so' in Path(path).name:
            files.add(Path(path).resolve())
    # Read mapping paths only; never retain virtual/device addresses in a receipt.
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith('/'):
            decoded = re.sub(r'\\([0-7]{3})',
                             lambda match: chr(int(match.group(1), 8)),
                             fields[5]).removesuffix(' (deleted)')
            path = Path(decoded)
            if path.is_file() and '.so' in path.name and any(name in path.name for name in ('rpu_ops', 'rhino_launch', 'rpu_backend')):
                files.add(path.resolve())
    identities.update({'runtime_environment': runtime, 'runtime_files': {str(path): sha256(path) for path in sorted(files)},
                       'torch': torch.__version__, 'rpu_backend_path': str(Path(rpu_backend.__file__).resolve()),
                       'verifier_sha256': sha256(__file__)})
    return identities


def main():
    # Gold tensors and layer diagnostics contain model activations derived from
    # recorded camera frames. Keep every newly created artifact private.
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('gold', 'validate', 'layers', 'timing'))
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--rpu-ops-root', type=Path, default=ROOT.parent / 'rpu_ops')
    parser.add_argument('--gold', type=Path)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--warmup', type=int, choices=(0, 1, 3), default=3)
    parser.add_argument('--iters', type=int, default=40)
    args = parser.parse_args()
    if args.threads < 1 or args.iters < 2:
        parser.error('threads must be positive and iters must be >= 2')
    if args.command != 'gold' and not args.gold:
        parser.error('--gold is required for board commands')
    if args.command == 'timing' and not args.validation:
        parser.error('--validation is required for timing')
    for name in ('checkpoint', 'dataset', 'rpu_ops_root', 'gold', 'validation', 'output'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output == ROOT or ROOT in args.output.parents:
        parser.error('sensitive gold/receipts must be outside the source repository')
    require_canonical_selector(args.command)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(3407)
    os.environ['QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED'] = '1'
    receipt = {'schema': RECEIPT_SCHEMA, 'evidence_version': EVIDENCE_VERSION,
               'command': args.command,
               'run_id': uuid.uuid4().hex, 'pid': os.getpid(), 'argv': sys.argv,
               'source_operator_selection': {
                   'raw': os.environ.get('RPU_SOURCE_OPS', ''),
                   'tokens': ([] if args.command == 'gold' else ['vision']),
               },
               'support_status': COMPONENT_STATUS, 'thresholds': THRESHOLDS}
    started = time.monotonic()
    try:
        if args.command == 'gold':
            receipt.update(make_gold(args, args.output))
        else:
            manifest, cases = check_gold(args.gold)
            receipt['gold_sha256'] = sha256(args.gold / 'gold.json')
            # Importing the installed backend loads the native extension; it does not enqueue work.
            before = execution_identity(args)
            receipt['execution_identity'] = before
            operation = {'validate': validate, 'layers': layers, 'timing': timing}[args.command]
            with torch.inference_mode():
                receipt.update(operation(args, args.output, manifest, cases))
            after = execution_identity(args)
            receipt['workspace_unchanged'] = before == after
            receipt['passed'] &= receipt['workspace_unchanged']
            # Recheck gold after each board process, including all saved layer tensors.
            check_gold(args.gold)
    except Exception as error:
        receipt.update({'passed': False, 'error': str(error), 'exception_type': type(error).__name__})
        (args.output / 'exception.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    receipt['elapsed_seconds'] = time.monotonic() - started
    write_json(args.output / 'receipt.json', receipt)
    print(json.dumps({'passed': receipt['passed'], 'receipt': str(args.output / 'receipt.json')}, indent=2))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
