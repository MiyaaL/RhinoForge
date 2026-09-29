"""Independent Pillow parity for sampling metadata and content-keyed cache gates."""
from types import SimpleNamespace
from contextlib import contextmanager

import numpy as np
import pytest
import torch
from PIL import Image

from rpu_backend.adapters.wall_qwen35.preprocess_graph import _resample_coefficients
from rpu_backend.adapters.wall_qwen35 import preprocess_graph
from rpu_backend.adapters.qwen3_5 import vision


def integer_resize(array, height, width):
    hc = _resample_coefficients(array.shape[1], width).numpy()
    vc = _resample_coefficients(array.shape[0], height).numpy()
    mid = np.empty((array.shape[0], width, 3), np.uint8)
    for x, coeff in enumerate(hc):
        first, count = coeff[:2]
        value = (array[:, first:first+count].astype(np.int64) * coeff[None,2:2+count,None]).sum(1)
        mid[:, x] = np.clip((value + (1 << 21)) >> 22, 0, 255)
    out = np.empty((height,width,3), np.uint8)
    for y, coeff in enumerate(vc):
        first,count=coeff[:2]
        value = (mid[first:first+count].astype(np.int64) * coeff[2:2+count,None,None]).sum(0)
        out[y] = np.clip((value + (1 << 21)) >> 22, 0, 255)
    return out


@pytest.mark.parametrize('shape,size', [((1,1),(32,32)),((17,35),(64,128)),
    ((65,97),(64,96)),((128,224),(128,224)),((1080,1920),(128,224)),((480,640),(160,224))])
def test_q22_metadata_matches_independent_pillow(shape,size):
    rng=np.random.default_rng(812)
    array=rng.integers(0,256,(*shape,3),dtype=np.uint8)
    expected=np.array(Image.fromarray(array).resize((size[1],size[0]),Image.Resampling.BICUBIC))
    np.testing.assert_array_equal(integer_resize(array,*size),expected)


@pytest.mark.parametrize("source,target", [(0,32), (32,0), (4097,32), (True,32), (32,32.0)])
def test_resampling_metadata_rejects_invalid_dimensions(source, target):
    with pytest.raises(ValueError, match="integers"):
        _resample_coefficients(source, target)


@pytest.mark.parametrize("flag", [None, "", "0", "true", "yes"])
def test_preprocess_diagnostic_is_disabled_before_native_availability(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(preprocess_graph.DIAGNOSTIC_ENV, raising=False)
    else:
        monkeypatch.setenv(preprocess_graph.DIAGNOSTIC_ENV, flag)
    monkeypatch.setattr(torch.ops.rpu, "wall_qwen35_preprocess_available",
                        lambda: pytest.fail("disabled diagnostics probed native availability"), raising=False)
    with pytest.raises(RuntimeError, match="known-failing diagnostic"):
        preprocess_graph.WallImagePreprocessGraph()


@pytest.mark.parametrize("missing", ["availability", "operation", "both"])
def test_preprocess_old_native_rejects_before_cache_or_allocation(monkeypatch, missing):
    import rpu_backend
    monkeypatch.setenv(preprocess_graph.DIAGNOSTIC_ENV, "1")
    entries = {}
    if missing not in ("availability", "both"):
        entries["wall_qwen35_preprocess_available"] = lambda: True
    if missing not in ("operation", "both"):
        entries["wall_qwen35_preprocess"] = lambda *args: None
    monkeypatch.setattr(torch.ops, "rpu", SimpleNamespace(**entries))
    monkeypatch.setattr(rpu_backend.graph, "GraphCache",
                        lambda **kwargs: pytest.fail("old native created a GraphCache"))
    monkeypatch.setattr(preprocess_graph, "_aligned_empty",
                        lambda *args: pytest.fail("old native allocated device memory"))
    with pytest.raises(RuntimeError, match="rebuilt rpu_ops and RhinoForge"):
        preprocess_graph.WallImagePreprocessGraph()


@pytest.fixture
def cpu_preprocess_owner(monkeypatch):
    """Exercise ownership/control flow without native import or any device work."""
    import rpu_backend
    monkeypatch.setenv(preprocess_graph.DIAGNOSTIC_ENV, "1")
    monkeypatch.setattr(torch.ops.rpu, "wall_qwen35_preprocess_available", lambda: True, raising=False)
    monkeypatch.setattr(preprocess_graph, "_aligned_empty",
                        lambda shape, dtype: torch.empty(shape, dtype=dtype))

    class Cache:
        def __init__(self, **kwargs):
            self.captures = self.replays = self.clears = 0
            self.key = None

        def clear(self):
            self.clears += 1
            self.key = None
            self.captures = self.replays = 0

        @contextmanager
        def capture(self, signature):
            if self.key == signature:
                self.replays += 1
            else:
                self.key = signature
                self.captures += 1
            yield

    monkeypatch.setattr(rpu_backend.graph, "GraphCache", Cache)
    monkeypatch.setattr(rpu_backend.graph, "GraphSignature", lambda **kwargs: tuple(kwargs["shapes"]))

    def native(raw, intermediate, horizontal, vertical, lut, output, geometry):
        # This stub checks rebinding, not pixel math. Independent Pillow parity
        # for the coefficient math is tested separately above.
        output.fill_(int(raw[0][0]))
        for index, tensor in enumerate(raw):
            h, w = geometry[index * 4:index * 4 + 2]
            assert torch.count_nonzero(tensor[3*h*w:]) == 0

    monkeypatch.setattr(torch.ops.rpu, "wall_qwen35_preprocess", native, raising=False)
    owner = preprocess_graph.WallImagePreprocessGraph()
    yield owner
    owner.close()


def test_preprocess_owner_replays_a_b_a_with_independent_outputs(cpu_preprocess_owner):
    owner = cpu_preprocess_owner
    a = [Image.new("RGB", (32,32), (7,8,9)) for _ in range(3)]
    b = [Image.new("RGB", (32,32), (90,8,9)) for _ in range(3)]
    sizes = [(32,32)] * 3
    first = owner(a, sizes)
    first_copy = first.clone()
    second = owner(b, sizes)
    third = owner(a, sizes)
    assert (owner.cache.captures, owner.cache.replays) == (1,2)
    assert torch.equal(first, first_copy) and torch.equal(first, third)
    assert not torch.equal(first, second)
    assert len({value.data_ptr() for value in (first, second, third)}) == 3
    assert a[0].getpixel((0,0)) == (7,8,9)
    owner(a, [(32,64)] * 3)
    assert (owner.cache.captures, owner.cache.replays) == (1,0)
    assert owner.cache.clears == 2
    owner.close()
    owner.close()
    assert torch.equal(first, first_copy)
    with pytest.raises(RuntimeError, match="closed"):
        owner(a, sizes)


@pytest.mark.parametrize("sizes", [[(32.0,32)]*3, [(True,32)]*3, [(0,32)]*3,
                                  [(32,256)]*3, [(32,48)]*3, [(32,)]*3, [(32,32)]*2])
def test_preprocess_geometry_rejects_before_allocation(cpu_preprocess_owner, monkeypatch, sizes):
    monkeypatch.setattr(preprocess_graph, "_aligned_empty",
                        lambda *args: pytest.fail("invalid profile allocated device memory"))
    with pytest.raises(ValueError):
        cpu_preprocess_owner([Image.new("RGB", (32,32))]*3, sizes)
    assert cpu_preprocess_owner.cache.captures == 0


def test_preprocess_geometry_change_is_transactional(cpu_preprocess_owner, monkeypatch):
    owner = cpu_preprocess_owner
    images = [Image.new("RGB", (32,32), (7,8,9))]*3
    owner(images, [(32,32)]*3)
    old_key, old_buffers, old_signature = owner.key, owner.buffers, owner.signature
    allocate = preprocess_graph._aligned_empty
    def fail(*args):
        raise MemoryError("synthetic allocation failure")
    monkeypatch.setattr(preprocess_graph, "_aligned_empty", fail)
    with pytest.raises(MemoryError):
        owner(images, [(32,64)]*3)
    assert owner.key == old_key and owner.buffers is old_buffers and owner.signature == old_signature
    monkeypatch.setattr(preprocess_graph, "_aligned_empty", allocate)
    owner(images, [(32,32)]*3)
    assert (owner.cache.captures, owner.cache.replays) == (1,1)


def test_preprocess_diagnostic_can_be_revoked(cpu_preprocess_owner, monkeypatch):
    monkeypatch.delenv(preprocess_graph.DIAGNOSTIC_ENV)
    with pytest.raises(RuntimeError, match="known-failing diagnostic"):
        cpu_preprocess_owner([Image.new("RGB", (32,32))]*3, [(32,32)]*3)


def test_preprocess_failed_capture_does_not_retain_graph(cpu_preprocess_owner, monkeypatch):
    owner = cpu_preprocess_owner
    def reject(*args):
        raise RuntimeError("synthetic native admission failure")
    monkeypatch.setattr(torch.ops.rpu, "wall_qwen35_preprocess", reject)
    with pytest.raises(RuntimeError, match="native admission failure"):
        owner([Image.new("RGB", (32,32))]*3, [(32,32)]*3)
    assert owner.cache.key is None
    assert (owner.cache.captures, owner.cache.replays) == (0,0)


def test_token_layout_cache_invalidates_content_and_equal_area_grid():
    tower=SimpleNamespace(config=SimpleNamespace(spatial_merge_size=2))
    ids=torch.tensor([[5,9,9,3,4]])
    grid=torch.tensor([[1,2,4]])
    assert vision._cached_visual_run_starts(tower,ids,9,grid)==[1]
    cached=tower._rpu_vision_metadata_cache['token_layout']
    assert vision._cached_visual_run_starts(tower,ids.clone(),9,grid.clone())==[1]
    assert tower._rpu_vision_metadata_cache['token_layout'] is cached
    ids.copy_(torch.tensor([[5,3,9,9,4]]))
    assert vision._cached_visual_run_starts(tower,ids,9,grid)==[2]
    grid.copy_(torch.tensor([[1,4,2]]))
    assert vision._cached_visual_run_starts(tower,ids,9,grid)==[2]
    assert torch.equal(tower._rpu_vision_metadata_cache['token_layout'][1],grid)
    ids[0,3]=3
    with pytest.raises(RuntimeError,match='token count'):
        vision._cached_visual_run_starts(tower,ids,9,grid)


def test_position_cache_owns_input_and_normalizes_physical_bucket_once():
    fusion=SimpleNamespace(); metadata={}
    supplied=torch.arange(7).expand(3,1,-1).clone()
    kwargs=dict(input_ids_cpu=torch.zeros((1,7),dtype=torch.long),
        hidden=torch.empty((1,64,4)),image_grid_thw=None,attention_mask=None,
        past_key_values=None,mm_token_type_ids=None,metadata=metadata)
    first=vision._resolve_prefill_position_ids(fusion,supplied,**kwargs)
    assert first.shape==(3,64) and fusion.rope_deltas.item()==0
    assert vision._resolve_prefill_position_ids(fusion,supplied.clone(),**kwargs) is first
    supplied.add_(3)
    second=vision._resolve_prefill_position_ids(fusion,supplied,**kwargs)
    assert first[0,0]==0 and second[0,0]==3 and fusion.rope_deltas.item()==3
    from rpu_backend.adapters.qwen3_5.text import _normalize_prefill_position_ids
    assert _normalize_prefill_position_ids(second,real_len=7,padded_len=64).data_ptr()==second.data_ptr()


@pytest.mark.parametrize('mutation', ['finalizer', 'poison', 'missing_position_owner'])
def test_installation_cache_keeps_lifecycle_and_partial_state_guards(monkeypatch, mutation):
    tower = SimpleNamespace(**{name: object() for name in vision._QWEN3_5_VISION_READY_ATTRS})
    tower.blocks = [SimpleNamespace(_rpu_qwen3_5_vision_weights_converted=True)]
    tower._rpu_vision_num_layers = 1
    tower._rpu_vision_handle_finalizer = SimpleNamespace(alive=True)
    tower._rpu_vision_step0 = True
    tower._rpu_vision_step0_pos_grid = None
    tower._rpu_vision_step0_pos = None
    tower._rpu_vision_step0_pos_temporal_num_frames = 1
    tower._rpu_vision_step0_pos_camera_batch_count = 1
    tower._rpu_vision_graph_max_entries = 1
    tower._rpu_vision_graph_cache = SimpleNamespace(max_entries=lambda: 1)
    calls = []
    monkeypatch.setattr(vision, 'install_qwen3_5_vision_for_rpu', lambda model: calls.append(model))
    vision._ensure_vision_installed(tower,tower)
    vision._ensure_vision_installed(tower,tower)
    assert len(calls) == 1
    if mutation == 'finalizer':
        tower._rpu_vision_handle_finalizer.alive = False
    elif mutation == 'poison':
        tower.blocks[0]._rpu_qwen3_5_vision_conversion_started = True
    else:
        del tower._rpu_vision_step0_pos
    vision._ensure_vision_installed(tower,tower)
    assert len(calls) == 2
