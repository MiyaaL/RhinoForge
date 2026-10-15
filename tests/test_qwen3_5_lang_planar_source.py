"""Board-free packing and native-contract gates for ABI-7 language GEMMs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters.qwen3_5 import text
from rpu_backend.runtime.weights import transform_linear_weight


ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text(encoding="utf-8")
HEADER = (ROOT / "src/fused/rpu_qwen3_5_model.h").read_text(encoding="utf-8")
DISPATCH = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text(
    encoding="utf-8"
)
CMAKE = (ROOT / "src/CMakeLists.txt").read_text(encoding="utf-8")
PYTHON = (
    ROOT / "python/rpu_backend/adapters/qwen3_5/text.py"
).read_text(encoding="utf-8")


def _linear(weight):
    return SimpleNamespace(weight=torch.nn.Parameter(weight, requires_grad=False))


@pytest.mark.parametrize("selector", ("1", "lang"))
def test_language_source_selector_matches_native_before_weight_mutation(
    monkeypatch, selector,
):
    monkeypatch.setenv("RPU_SOURCE_OPS", selector)
    backend = SimpleNamespace(_cpp_ext=SimpleNamespace(
        _source_lang_enabled=lambda: True,
        _source_lang_selected=lambda name: name in {"qkv", "gateup"},
        _source_lang_planar_available=lambda: True,
    ))
    assert text._selected_planar_lang_source_ops(backend) == frozenset(
        {"qkv", "gateup"}
    )
    monkeypatch.setenv("RPU_SOURCE_OPS", "0")
    with pytest.raises(RuntimeError, match="changed after native initialization"):
        text._selected_planar_lang_source_ops(backend)


@pytest.mark.parametrize("source_selected", (False, True))
def test_wall_adapter_stages_source_weights_before_embedding_upload(
    monkeypatch, source_selected,
):
    from rpu_backend.adapters import qwen3_5
    from rpu_backend.runtime import hw_attrs

    calls = []
    embed = SimpleNamespace()
    embed.to = lambda device: calls.append(("embedding", device)) or embed
    inner = SimpleNamespace(embed_tokens=embed)
    inner.to = lambda device: calls.append(("backbone", device)) or inner
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=inner),
        config=SimpleNamespace(),
        half=lambda: calls.append(("half",)),
        get_output_embeddings=lambda: None,
    )
    adapter = object.__new__(qwen3_5.Qwen3_5Adapter)
    adapter.model = model
    adapter._rpu_is_ready = False
    adapter._handle = None
    adapter._graph_cache = None

    monkeypatch.setattr(qwen3_5, "_admit_wall_cache_only_model", lambda _: True)
    monkeypatch.setattr(qwen3_5, "_qwen3_5_text_runtime_state", lambda _: None)
    monkeypatch.setattr(qwen3_5, "_validate_text_install_options", lambda _: (512, 0, 0))
    monkeypatch.setattr(qwen3_5, "_selected_planar_lang_source_ops",
                        lambda _: frozenset({"qkv"}) if source_selected else frozenset())
    monkeypatch.setattr(qwen3_5, "_claim_live_instance", lambda _: None)
    monkeypatch.setattr(hw_attrs, "validate_preinstall", lambda _: None)
    monkeypatch.setattr(hw_attrs, "validate_postinstall", lambda _: None)
    monkeypatch.setattr(hw_attrs, "install_hw_attr_validator", lambda _: None)

    def install(backbone, config, max_seq_len, **kwargs):
        assert backbone is inner and max_seq_len == 512
        calls.append(("install", kwargs["_cpu_stage_weights"]))
        inner._rpu_qwen3_5 = SimpleNamespace(graph_cache=object())
        return 42

    monkeypatch.setattr(qwen3_5, "install_qwen3_5_text_for_rpu", install)
    assert adapter.to_rpu(max_seq_len=512) is model
    assert calls == (
        [("half",), ("install", True), ("embedding", "rpu")]
        if source_selected else
        [("half",), ("backbone", "rpu"), ("install", False)]
    )


def test_compact_selection_requires_native_feature_and_remains_qkv_exclusive(
    monkeypatch,
):
    monkeypatch.setenv("RPU_SOURCE_OPS", "lang")

    def backend(selected, *, compact_available=True):
        return SimpleNamespace(_cpp_ext=SimpleNamespace(
            _source_lang_enabled=lambda: True,
            _source_lang_selected=lambda name: name in selected,
            _source_lang_planar_available=lambda: True,
            _source_lang_compact_qkv_available=lambda: compact_available,
        ))

    assert text._selected_planar_lang_source_ops(
        backend({"compact_qkv"})
    ) == frozenset({"compact_qkv"})
    with pytest.raises(RuntimeError, match="compact QKV and expansion SDK"):
        text._selected_planar_lang_source_ops(
            backend({"compact_qkv"}, compact_available=False)
        )
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        text._selected_planar_lang_source_ops(
            backend({"qkv", "compact_qkv"})
        )


def test_corewise_packing_interleaves_semantic_parts_per_core():
    first = torch.tensor([[10.0], [11.0], [20.0], [21.0]], dtype=torch.float16)
    second = torch.tensor([[30.0], [40.0]], dtype=torch.float16)

    packed = text._assemble_corewise_source_weight(
        (first, second), (2, 1), num_cores=2
    )

    assert packed[:, 0].tolist() == [10.0, 11.0, 30.0, 20.0, 21.0, 40.0]
    assert packed.is_contiguous() and packed.dtype == torch.float16


def test_full_qkv_packing_is_q_qgate_replicated_k_v_per_core():
    hidden = 1
    qgate = torch.arange(4096, dtype=torch.float16).reshape(4096, hidden)
    key = (10000 + torch.arange(512, dtype=torch.float16)).reshape(512, hidden)
    value = (20000 + torch.arange(512, dtype=torch.float16)).reshape(512, hidden)
    layer = SimpleNamespace(self_attn=SimpleNamespace(
        q_proj=_linear(qgate), k_proj=_linear(key), v_proj=_linear(value)
    ))

    packed = text._assemble_wall_full_qkv_weight(layer).view(8, 1024, hidden)
    query, gate = text.split_q_gate(qgate, 8, 256)
    replicated_k = text._replicate_kv_heads(key, 2, 256, 4).view(8, 256, hidden)
    replicated_v = text._replicate_kv_heads(value, 2, 256, 4).view(8, 256, hidden)
    for core in range(8):
        assert torch.equal(packed[core, 0:256], query.view(8, 256, hidden)[core])
        assert torch.equal(packed[core, 256:512], gate.view(8, 256, hidden)[core])
        assert torch.equal(packed[core, 512:768], replicated_k[core])
        assert torch.equal(packed[core, 768:1024], replicated_v[core])


def test_compact_qkv_packing_maps_each_kv_head_slice_to_its_owner_core():
    hidden = 1
    qgate = (torch.arange(4096, dtype=torch.int32) % 997).to(
        torch.float16
    ).reshape(4096, hidden)
    key = (1000 + torch.arange(512, dtype=torch.int32)).to(
        torch.float16
    ).reshape(512, hidden)
    value = (-1000 + torch.arange(512, dtype=torch.int32)).to(
        torch.float16
    ).reshape(512, hidden)
    layer = SimpleNamespace(self_attn=SimpleNamespace(
        q_proj=_linear(qgate), k_proj=_linear(key), v_proj=_linear(value)
    ))

    packed = text._assemble_wall_compact_qkv_weight(layer).view(
        8, 640, hidden
    )
    query, gate = text.split_q_gate(qgate, 8, 256)
    for core in range(8):
        assert torch.equal(packed[core, :256], query.view(8, 256, hidden)[core])
        assert torch.equal(packed[core, 256:512], gate.view(8, 256, hidden)[core])
        assert torch.equal(packed[core, 512:576], key.view(8, 64, hidden)[core])
        assert torch.equal(packed[core, 576:640], value.view(8, 64, hidden)[core])

        group = range((core // 4) * 4, (core // 4 + 1) * 4)
        expanded_key = torch.cat([packed[owner, 512:576] for owner in group])
        expanded_value = torch.cat([packed[owner, 576:640] for owner in group])
        assert torch.equal(
            expanded_key, key.view(2, 256, hidden)[core // 4]
        )
        assert torch.equal(
            expanded_value, value.view(2, 256, hidden)[core // 4]
        )


def test_compact_qkv_col_swizzle_matches_abi_core_block_order():
    hidden = 16
    qgate = (torch.arange(4096 * hidden, dtype=torch.int32) % 997).to(
        torch.float16
    ).view(4096, hidden)
    key = (torch.arange(512 * hidden, dtype=torch.int32) % 509).to(
        torch.float16
    ).view(512, hidden)
    value = -(1 + torch.arange(512 * hidden, dtype=torch.int32) % 503).to(
        torch.float16
    ).view(512, hidden)
    layer = SimpleNamespace(self_attn=SimpleNamespace(
        q_proj=_linear(qgate), k_proj=_linear(key), v_proj=_linear(value)
    ))

    logical = text._assemble_wall_compact_qkv_weight(layer)
    physical = transform_linear_weight(logical, partition=1, num_cores=8)

    expected = logical.view(8, 640 // 16, 16, hidden // 16, 16).permute(
        1, 3, 0, 2, 4
    ).reshape_as(logical)
    assert torch.equal(physical, expected)


def test_expanded_qkv_row_major_layout_needs_four_last_dimension_slices():
    expanded = torch.arange(2 * 1024, dtype=torch.int32).view(2, 1024)
    planes = tuple(expanded[:, start:start + 256].contiguous()
                   for start in (0, 256, 512, 768))

    assert torch.equal(torch.cat(planes, dim=1), expanded)
    # A simple base offset is contiguous only for row 0 and would consume the
    # next semantic plane instead of row 1's same plane.
    flat_offset_q = expanded.reshape(-1)[:2 * 256].view(2, 256)
    assert not torch.equal(flat_offset_q, planes[0])


def test_qkv_zba_packing_keeps_b_a_semantics_and_zeroes_padding_lanes():
    hidden = 2
    qkv = torch.arange(6144 * hidden, dtype=torch.int32).to(torch.float16).view(
        6144, hidden
    )
    z = (torch.arange(2048 * hidden, dtype=torch.int32) % 997).to(
        torch.float16
    ).view(2048, hidden)
    b = torch.arange(16 * hidden, dtype=torch.float16).view(16, hidden)
    a = (100 + torch.arange(16 * hidden, dtype=torch.float16)).view(16, hidden)
    layer = SimpleNamespace(linear_attn=SimpleNamespace(
        in_proj_qkv=_linear(qkv), in_proj_z=_linear(z),
        in_proj_b=_linear(b), in_proj_a=_linear(a),
    ))

    packed = text._assemble_wall_gdn_qkv_zba_weight(layer).view(
        8, 1056, hidden
    )
    for core in range(8):
        assert torch.equal(
            packed[core, :256], qkv[:2048].view(8, 256, hidden)[core]
        )
        assert torch.equal(
            packed[core, 256:512], qkv[2048:4096].view(8, 256, hidden)[core]
        )
        assert torch.equal(
            packed[core, 512:768], qkv[4096:6144].view(8, 256, hidden)[core]
        )
        assert torch.equal(
            packed[core, 768:1024], z.view(8, 256, hidden)[core]
        )
        assert torch.equal(
            packed[core, 1024:1026], b.view(8, 2, hidden)[core]
        )
        assert torch.count_nonzero(packed[core, 1026:1040]) == 0
        assert torch.equal(
            packed[core, 1040:1042], a.view(8, 2, hidden)[core]
        )
        assert torch.count_nonzero(packed[core, 1042:1056]) == 0


def test_gateup_packing_places_gate_then_up_inside_each_core():
    hidden = 1
    gate = torch.arange(6144, dtype=torch.float16).view(6144, hidden)
    up = (10000 + torch.arange(6144, dtype=torch.float16)).view(6144, hidden)
    layer = SimpleNamespace(mlp=SimpleNamespace(
        gate_proj=_linear(gate), up_proj=_linear(up)
    ))

    packed = text._assemble_wall_gateup_weight(layer).view(8, 1536, hidden)
    assert torch.equal(packed[:, :768], gate.view(8, 768, hidden))
    assert torch.equal(packed[:, 768:], up.view(8, 768, hidden))


def test_native_setter_and_dispatch_are_strict_and_planar():
    assert "void set_source_lang_weights(" in HEADER
    assert (
        'm.def("qwen3_5_set_source_lang_weights(int handle, Tensor[] '
        'source_qkv_list, Tensor[] source_qkv_zba_list, Tensor[] '
        'source_gateup_list) -> ()");'
    ) in DISPATCH
    setter = CPP[
        CPP.index("void Qwen3_5Model::set_source_lang_weights("):
        CPP.index("// ── set_weights:")
    ]
    for contract in (
        "must run before first forward",
        "may only be called once",
        "8 * (want_compact_qkv ? 640 : 1024), 2048",
        "8 * 1056, 2048",
        "8 * 1536, 2048",
        "contiguous FP16 RPU tensor",
        "keep_256b_aligned_rpu_copy",
        "invalidate_model_state()",
    ):
        assert contract in setter

    attention = CPP[
        CPP.index("void Qwen3_5Model::build_full_attention("):
        CPP.index("void Qwen3_5Model::build_gdn(")
    ]
    assert "abi::Entry::LangQkv" in attention
    assert '{addr(0, "q"), addr(0, "attn_gate"), addr(0, "k"),' in attention
    gdn = CPP[
        CPP.index("void Qwen3_5Model::build_gdn("):
        CPP.index("void Qwen3_5Model::emit_mlp_and_output(")
    ]
    assert "abi::Entry::LangQkvZba" in gdn
    assert "{q_out, k_out, v_out, z_out, b_out, a_out}" in gdn
    mlp = CPP[
        CPP.index("void Qwen3_5Model::emit_mlp_and_output("):
        CPP.index("std::vector<BufferDecl> Qwen3_5Model::declare_buffers(")
    ]
    assert "abi::Entry::LangGateUp" in mlp
    assert '{addr(0, "gate"), addr(0, "up"), 0, 0, 0, 0}' in mlp


def test_prefill_only_fail_closed_and_graph_identity_contracts():
    forward = CPP[
        CPP.index("at::Tensor Qwen3_5Model::forward_impl("):
        CPP.index("void Qwen3_5Model::build_layer_subgraph(")
    ]
    assert "qwen3_5_set_source_lang_weights was not called before forward" in forward
    assert "!action_mode_ && seq_len > 1 && packed_source_selected" in forward
    profile = CPP[
        CPP.index("void Qwen3_5Model::require_source_lang_prefill_profile("):
        CPP.index("void Qwen3_5Model::set_source_lang_weights(")
    ]
    for exact in (
        "rows >= 64 && rows <= wall_max_prefix_rows() && rows % 64 == 0",
        "num_layers() == 24",
        "hidden_size() == 2048",
        "intermediate_size() == 6144",
        "num_q_heads() == 8 && num_kv_heads() == 8",
        "head_dim() == 256 && attn_tp() == 8",
        "gdn_nvh_ == 16",
        "gdn_conv_dim_ == 6144",
    ):
        assert exact in profile
    layout = CPP[
        CPP.index("int64_t Qwen3_5Model::subclass_layout_hash() const"):
        CPP.index("ModelStaticConfig Qwen3_5Model::static_config()")
    ]
    assert "lang_ops.mask" in layout


def test_adapter_prepares_before_swizzle_and_sets_before_drop():
    assert PYTHON.index("_prepare_wall_planar_lang_source_weights(", 20000) < PYTHON.index(
        "convert_linear_weights_inplace(", 20000
    )
    install = PYTHON[PYTHON.index("handle = torch.ops.rpu.qwen3_5_create()") :]
    assert install.index("qwen3_5_set_weights(") < install.index(
        "qwen3_5_set_source_lang_weights("
    ) < install.index("_drop_raw_hf_text_weights(")
    assert "source_qkv, source_qkv_zba, source_gateup" in PYTHON
    assert "_cpu_stage_weights=True" in PYTHON


def test_cmake_requires_planar_lang_gemm_feature():
    assert "RPU_OPS_HAS_LANG_PLANAR_GEMM" in CMAKE
    assert "args.dst = {" in CMAKE
    assert "RPU_HAS_SOURCE_LANG_PLANAR=1" in CMAKE
    source_bridge = (
        ROOT / "src/fused/rpu_qwen3_5_lang_packed_source.h"
    ).read_text(encoding="utf-8")
    assert "abi::version == 10" in source_bridge


def test_compact_qkv_expands_then_slices_row_major_output_to_planar_buffers():
    attention = CPP[
        CPP.index("void Qwen3_5Model::build_full_attention("):
        CPP.index("void Qwen3_5Model::build_gdn(")
    ]
    gemm = attention.index("abi::Entry::TpQkvCompactF16")
    expand = attention.index("expand_compact_qkv(")
    planar_slice = attention.index("rpu_launch_slice_spm_kernel(")
    phase3 = attention.index("// Phase 3:")
    assert gemm < expand < planar_slice < phase3
    assert "expanded_shape{seq_len, 1024}" in attention
    assert "planar_shape{seq_len, 256}" in attention
    for destination, column in (
        ("q", 0), ("attn_gate", 256), ("k", 512), ("v", 768)
    ):
        assert f'{{"{destination}", {column}}}' in attention
    assert "for (int core = 0; core < tp; ++core)" in attention
    assert 'addr(core, "compact_qkv_expanded")' in attention
    assert "{0, output.second}, /*num_cores=*/1" in attention
    assert "!action_mode_ && seq_len > 1" in attention

    bridge = (
        ROOT / "src/fused/rpu_qwen3_5_lang_packed_source.h"
    ).read_text(encoding="utf-8")
    apply = bridge.index("abi::apply(*kernel, plan)")
    counter = bridge.index("kernel->set_regs(128, std::uint32_t{0})")
    enqueue = bridge.index("queue->enqueu_kernel")
    assert apply < counter < enqueue
    assert "abi::qkv_expand_kv(" in bridge
    assert "set_warp_num" not in bridge


def test_compact_qkv_intermediates_overlap_phase_two_and_sdk_is_feature_gated():
    buffers = CPP[
        CPP.index("std::vector<BufferDecl> Qwen3_5Model::declare_buffers("):
        CPP.index("int64_t Qwen3_5Model::subclass_layout_hash() const")
    ]
    assert '"compact_qkv", A(cs * 640 * DWIDTH), 2, 2' in buffers
    assert '"compact_qkv_expanded", A(cs * 1024 * DWIDTH), 2, 2' in buffers
    assert "!action_mode_ && cs >= 64" in buffers

    setter = CPP[
        CPP.index("void Qwen3_5Model::set_source_lang_weights("):
        CPP.index("// ── set_weights:")
    ]
    assert "want_qkv && want_compact_qkv" in setter
    assert "8 * (want_compact_qkv ? 640 : 1024), 2048" in setter
    assert "RPU_HAS_SOURCE_LANG_COMPACT_QKV" in setter
    assert "RPU_OPS_HAS_LANG_COMPACT_QKV" in CMAKE
    assert "abi::qkv_expand_kv" in CMAKE
    assert "RPU_HAS_SOURCE_LANG_COMPACT_QKV=1" in CMAKE
