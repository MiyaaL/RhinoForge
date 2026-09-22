"""Board-free packing and native-contract gates for ABI-7 language GEMMs."""

from pathlib import Path
from types import SimpleNamespace

import torch

from rpu_backend.adapters.qwen3_5 import text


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
        "8 * 1024, 2048",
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
        "rows >= 64 && rows <= 384 && rows % 64 == 0",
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
    assert "configuration().lang_ops.mask" in layout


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


def test_cmake_requires_abi7_planar_lang_gemm_feature():
    assert "RPU_OPS_HAS_LANG_PLANAR_GEMM" in CMAKE
    assert "args.dst = {" in CMAKE
    assert "RPU_HAS_SOURCE_LANG_PLANAR=1" in CMAKE
    source_bridge = (
        ROOT / "src/fused/rpu_qwen3_5_lang_packed_source.h"
    ).read_text(encoding="utf-8")
    assert "abi::version == 7" in source_bridge
