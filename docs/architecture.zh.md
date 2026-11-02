# 架构

简体中文 | [English](architecture.md)

RhinoForge 是面向 Rhino Processing Unit 推理的 PyTorch `PrivateUse1` backend。
导入 `rpu_backend` 会注册设备名 `rpu`，在板卡可访问时加载 native extension，安装
`torch.rpu` namespace，并延迟注册模型 adapter。

```text
Hugging Face model 或 policy API
              |
        Python adapter
 profile guard、weight layout、
 cache 与 graph orchestration
              |
       torch.ops.rpu.*
              |
 C++ operators / FusedModelBase
 SPM plan、多核 schedule、
 graph、batch 与 DMA nodes
              |
       Rhino Launch 1.2.0
              |
             RPU
```

合并算子资产由 host launch interface 加载。对 RhinoForge 它是 opaque 的：backend
选择具名 operation 并提供公开 host ABI 参数，不解析资产格式或解释设备程序。kernel
可用性来自相邻的版本化 `.kernels` 发行 manifest，其中只包含资产字节数和
kernel 名称。

## Runtime 分层

构建时可通过 `rpu_ops_DIR` 可选链接外部 `librpu_ops.so`。完整 Wall Action 要求 ABI 10；
打包的 extension 会记录并在加载时校验 SDK 的 ABI、SONAME、文件哈希以及实际映射的
动态库身份。`RPU_SOURCE_OPS=1` 同时选择 Wall Vision、Language Prefill 和 Action 源码实现，
包括 Action Prefix copy；`0` 使用 reference。Wall open-loop shell runner 默认 `1`，
只接受 `0/1`；优化后的 packed source Vision 在 Graph 内完成 embedding，reference
路径保留 immediate gather。直接模块诊断仍兼容空值及
`gelu`、`layernorm`、`rmsnorm`、`vision`、`action`、`action_prefix`、`embedding`、
`causal_cache`、`lang` selector。完整 reference 资产及 manifest 始终必需。源码 Program 使用独立缓存名称，
并沿用框架原有 Graph 记录、持有、克隆和重放路径；库不拥有队列、张量或模型状态。
选择在进程内固定，切换实现后应使用新进程。`WALL_QWEN35_OPT` 独立控制执行规划，
不再选择 source 算子。通用导入时未设置 `RPU_SOURCE_OPS` 则不启用 source 算子。
已安装 SDK 可通过 `rpu_ops.get_prefix()` 自动发现。

`gelu`、`layernorm` 只替换符合约束的单核 FP16 SPM 调用；LayerNorm 不含 fused skip，
且输入数值须符合算子库约定。`rmsnorm` 是仅供诊断的八核候选，不支持的调用直接报错，
避免稳定性测试静默混用 reference。`vision`、`action_prefix`、`embedding` 要求具备对应
功能的 ABI 6 或 ABI 10 SDK；
其中不支持的 source profile 会在 launch 前失败。所有这些 source 路径都不扩展模型
支持范围；本地产物和 receipt 仍仅供诊断且不具备发布资格。

`RPU_SOURCE_OPS=vision` 选择有界 Wall Qwen3.5 FP16 Vision tower 的完整源码路径：
八核、hidden 1024、merger 输出 2048，单帧偶数图像网格不超过 14x14，三个图像可在
一次 packed 调用中合计处理最多 588 行。当前 retained Vision Graph 覆盖
`patch_embedding`、`all_gather_f16`、`vision_add_f16`、`layernorm_f16`、`rope_f16`、
`vision_qkv`、K/V cache insert、`flash_attention_varlen_f16`、`vision_o`、
`vision_up/down`、`gelu_f16`、`merger_fc1/fc2`、`fill_f16` 和
`all_reduce_residual`；不允许在一个已选择 source 的 Vision Graph 中混入 reference
compute。Adapter 在 weight 转换前校验不可变选择，并持有对齐后的 weight、cache、RoPE
table 和独立 merger LayerNorm output。复现方法及 release 边界见
[Vision source 验证](vision_source_integration.md)。

`RPU_SOURCE_OPS=action_prefix` 只替换 Wall Action 的请求前缀准备：ABI 6
`copy_physical_prefix_f16` 搬运六层 K/V physical cache，并将 64-row bucket 尾部写零。
在 one-Graph Wall preset 中，它是 retained Action Graph 的第一个节点；每次 REPLAY 都会
先重发 source/destination 地址和真实 prefix 长度，再跳过稳定的模型后缀，因此同地址换
内容和地址迁移都与消费者保持有序。Action denoise/decoder 仍由现有
`qwen3_5_wall_action_loop`、`qwen3_5_action_forward` 路径管理 Graph、RoPE、cache 和
FP16 Euler 流程。该 source 路径不修改 combined `.ref/.kernels`，也不具备发布资格。
`RPU_QWEN35_ACTION_FUSION` 未设置或为 `1` 时，同一 Action Graph 用
`rpu_ops/action_fusion_abi.hpp` 的三个融合程序替换对应的未融合 source 链，结果
逐位一致。模型负责它们的输入：每层一份打包的 q|k|v|gate DDR 权重（未融合投影
权重是它的视图）、打包的 q/k-norm SPM 权重、连续的 q/k/v/gate SPM plane、
X 暂存区，以及 256 字节对齐的 modulation 副本（行地址在 BUILD 时固定，调用方
表格变化时在 capture 之外刷新）。每个 down/o 融合 launch 独占一个 global counter
id（3..49，按展开后的位置固定），并在每次 launch 时清零其计数器。第 0 层的
input norm、identity gate 与 post-norm 仍走未融合路径。

`RPU_QWEN35_VISION_FUSION` 未设置或为 `1` 时，Vision Graph 使用
`rpu_ops/vision_fusion_abi.hpp` 的四个程序，结果逐位一致：q/k/v + Q/K RoPE（在 VLM
中对舍入后的行施加 RoPE，再执行唯一一次写回）；直接读取 SPM 中 `k`/`v` plane 的
varlen attention（因此 `k`/`v` 保持分配直到 attention 结束，不再写入逐图 DDR
cache）；fc1 + GELU；以及序列并行的 reduce + LayerNorm。后者只保留各 core 自己
那一份 residual 分片（attention 后为 `input_norm`，MLP 后为 `residual1`），并把
复制式 LayerNorm 输出原位写在已消费的 partial（`oproj`）或 residual（`input_norm`，
作为下一层 LN1，下一层不再单独启动 LN1）上。最后一层保留复制式 reduce 供 merger
与输出使用；残差流分片期间跳过对它的 probe。每次 reduce + LayerNorm launch 都会
清零计数器，并沿用 Vision reduce 的 global counter id 50。

source 模式下，各层 norm 与 bias 槽位以 `reverse_layer_alloc` 分配，并按同样顺序在
DDR 中一次性打包，因此 Vision preload 对八类槽位各用一次 DMA 填满所有层（行切分
bias 在 core 1..7 上直接携带 0，不再逐层 fill）。若布局与打包步长不连续，则回退到
逐层 DMA。

融合后的 Vision Graph 还把 merger fc1 与其 erf GELU 合为一个程序
（`merger_fc1_gelu`）；prefix 目标行数为 64 的倍数时，token embedding 在八个 core 上
gather（`gather_embedding_tp8_f16`，每个 core 把连续的行切片写入自己的 SPM），再用一次
八通道 mutable SPM->DDR scatter 写入文本 hidden。直接 source fusion 时（给定 fusion
target，只消费 merger 输出），tower 输出张量不会物化：最后一层跳过残差流到 DDR 的拷贝，
调用方在该模式下不得读取返回的张量。

`RPU_SOURCE_OPS=1` 在同一进程启用 Vision、Language Prefill 和完整 Action（要求 ABI 10），
包括 Action Prefix。联合开关不代表完整策略的数值、生命周期或任务质量已获准入。

关闭 source Vision 时，Wall 私有 prefill assembly 在 Graph capture 外调用
`rpu::gather_embedding_padded(vocab, ids, valid_rows, output_rows)`。它只接受准确的
FP16 `[256277,2048]` vocab、经 CPU 校验的 int32 ID，以及最多 384 行输出。默认路径用
release `llama_gather_embedding` 搬运有效行并在 SPM 写 bitwise 正零尾部；
`RPU_SOURCE_OPS=embedding` 则加载独立 ABI 6 `gather_embedding_f16`，在同一源码程序中
完成 gather 和 padding。两条路径均在同步 kernel/DMA 前后重置 temporary SPM。
源码程序和本地验证记录仅用于诊断，不能替代资产负责人准入并签名的合并 operator asset。

优化后的 packed source Vision 在 retained Graph 内拥有 embedding launch 和临时
SPM。ID 使用稳定的 bucket 存储和 `-1` padding 后缀；每次请求刷新 ID 和 mutable
输出地址。Adapter 在 weight 变换前检查 native 是否支持新增 embedding 参数。
图像预处理仍使用 CPU。独立 RPU 预处理原型已有数值错误和设备挂起记录，默认关闭；
显式独立诊断开关不会把它接入 Wall policy。

`RPU_SOURCE_OPS=1`（或诊断用 `lang` selector）同时建立进程启动时固定的 Wall Qwen3.5
language 集合。`RPU_QWEN35_LANG_SOURCE_OPS` 仅作可选的、严格解析的诊断收窄；未设置时
选择完整的已准入集合，即除独立 compact-QKV 布局外的全部算子。空、未知、重复 token、
同时启用 ordinary QKV 与 compact QKV，以及未启用 cache 却选择 resident attention，都会
fail closed。native module 提供冻结 bitmask 和按名称查询。每个 physical Prefill bucket
M64..M384 只执行源码程序：GEMM、norm、GDN 布局/逐元素/广播/scan/三角/BMM、卷积、
all-reduce、partial RoPE、K/V insert 以及 staged-V/resident-attention 链路。language
source mask 纳入 allocation identity；Action 模式和没有精确源码 profile 的 Decode 形状保持
原有路径。

### Python API 与 adapter

公共 loader 和 policy facade 位于 `rpu_backend.api`。Loader 先读模型配置，解析精确
Hugging Face architecture，再从 adapter registry 取得实现。Adapter 随后：

1. 在加载或修改权重前拒绝不支持的配置；
2. 把支持的权重转换为 RPU operation 消费的 layout；
3. 把 tensor 移到 `rpu`；
4. 创建 native model handle 与 cache；
5. 安装模型专用 forward；
6. 管理 Graph signature 和生命周期。

权重转换是不可逆原地操作。不要对同一模型实例转换两次，也不要把转换后实例移回 CPU。
主要 fused CausalLM 路径还限制每个进程只有一个 live RPU-resident model 或 policy。

Built-in adapter 来自静态 manifest，仅在选中时导入。第三方 adapter 使用同一 registry，
不能覆盖 built-in architecture。见 [API 参考](api_reference.zh.md)。

### Operation 与 CPU fallback

Native operation 为 PyTorch `PrivateUse1` dispatch key 注册实现，并在 `torch.ops.rpu`
注册模型 schema。支持的 tensor operation 会直接 launch RPU operation，或向 active
Graph 添加 node。没有 RPU 实现的 operation 可以走受控 CPU fallback；所有调用能返回
并不等于模型配置受到支持。

公开 operation 边界是 host wrapper：源码可表达 tensor shape、dtype、address、length、
core selection、同步与参数打包。设备程序源码、设备程序语义和算子资产内部不属于本仓库。

## FusedModelBase 契约

`v3::FusedModelBase` 是 fused model subsystem 的共享 C++ 框架。它把重复 decoder 或
encoder 中间量保留在每核 SPM，并统一 chunk planning、allocation、Graph construction、
DMA 和 model-state invalidation。

新的 fused subclass 实现四个方法：

- `declare_buffers(const LayoutContext&)` 返回 SPM buffer manifest 和生命周期。Planner
  可能为多个候选 chunk 调用它，因此必须 deterministic 且无 launch side effect。
- `static_config()` 声明模型级 layer/traversal 配置。
- `dynamic_config(const ChunkPlan&)` 为 resolved plan 选择执行顺序和跨层 storage 模式。
- `build_layer_subgraph(layer_idx, chunk)` 通过现有 launch wrapper 发射一个 layer/chunk
  的 operation 顺序。

Subclass 改变 bound weight 或任何影响 layout/Graph 的状态后，setter 必须以
`invalidate_model_state()` 结束。框架自有、可跨 forward 存活的 output 使用
`allocate_tracked_output`；Python 调用方可能累计的 output 必须有独立 storage。

普通 operation 需要绝对 SPM address 时使用 `addr()`、`layer_addr()`。只有 host 契约
明确需要 offset 的 operation（如 attention、KV-cache insertion）才使用 offset access。

### Planning 与 invalidation 生命周期

Fused handle 分开维护 model-state invalidation、SPM allocation identity 和 Graph
identity。Setter 绑定 weight/config 并调用 `invalidate_model_state()`。下一次允许的
forward 解析 chunk plan，评估确定性 buffer manifest，分配匹配 layout，并向
adapter-owned Graph BUILD 添加 operation。后续调用只有在 model state、allocation
identity、Graph signature 和 live DMA input 都满足同一契约时才能 REPLAY。

`invalidate_model_state()` 把模型自有 weight/preload 标为 dirty，不会自动产生新的
allocation identity。若 `declare_buffers()` 依据 `LayoutContext` 和标准模型参数之外的
subclass state（如 image grid、action horizon、expert count）决定尺寸，subclass 必须将
其加入 `subclass_layout_hash()`，否则新 shape 可能错误复用旧 SPM layout。

用 `subclass_chunk_size_cap()` 限制自动 chunk 搜索，用
`subclass_chunk_size_valid()` 表达每个自动或显式候选都要满足的约束。与
`declare_buffers()` 一样，两者必须 pure/deterministic；拒绝未证明候选优于发射不安全
Graph。

### 三阶段 chunk 执行

Packed 或多组件输入可能在 input load、Q/K/V 生成和剩余 layer compute 使用不同 chunk
边界。`FusedModelBase` 用一个三阶段 plan（`input`、`qkv`、`compute`）加 semantic spans
表达，保证每行的源 stream 边界。共享 executor 支持每阶段一个或多个 chunk；subclass
提供 plan 和 layer operation，不复制执行循环。

Physical prepare 绑定准确 plan fingerprint。Chunk boundary、semantic span、traversal
mode、layout 和 resolved attention storage 因而属于同一个 Graph identity，而非 ambient
mutable state。

Attention storage 默认 `AUTO`。只有精确配置已认证且联合 SPM layout 可容纳时，才解析为
model-certified SPM-resident K/V；否则使用 DDR-cache。显式要求 SPM 但任一条件不满足时
fail closed。

## SPM 设计

当前 runtime 面向八核、每核 8 MiB SPM，保守规划预算约 7.5 MiB/核。FP16 是主要
execution dtype，很多 operation 要求 16-element 对齐。

`BufferDecl` 表达 storage 和生命周期：

- `Temp`、`TempPerLayer` 可在声明 phase 结束后复用；
- `Persistent`、`PersistentPerLayer` 跨 Graph REPLAY 存活；
- `alias_of` 只有 producer/consumer 生命周期不重叠时才能显式复用。

Chunk planner 使用与 allocator 相同的 alias-aware first-fit plan。SPM 容量是硬
admission constraint。在可行的 16-aligned 候选中，通用 planner 先最小化 chunk 数，
再最小化最后 chunk 缺口。允许的模型专用逻辑 padding 留在 adapter；返回调用方前从
output 和 cache position 中移除。

REPLAY 后仍需的数据必须进入 manifest，必要时带 preload callback。Subsystem 边界重置
temporary SPM，并由对应 handle 在下个 subsystem 开始前释放 compute ownership。

## Graph 与 batch 执行

`GraphSignature` 标识一种允许的执行 shape 和语义模式。`GraphCache.capture(signature)`
把首次调用记录为 BUILD，后续同 signature 调用复用 retained Graph 为 REPLAY。每个
retained cache entry 拥有自己的 launch queue。生产 adapter 通常用此 scope 包裹顶层
native forward。

重复 signature 只有在下列条件全部成立时有效：

- 首次只 BUILD 一次；
- 后续 REPLAY 不再 BUILD；
- replay counter 增长而 cache size 固定；
- `cache_invariant_ok()` 保持 true。

某些变 shape 路径可定义 bounded one-shot Graph。它必须记录 non-trivial Graph、执行
一次、返回 passthrough 状态，并保持 retained-cache size 不变。这是显式模型契约例外，
不是默认 porting pattern。

Batch 把 kernel、DMA 和同步 node 组合成 launch segment。一核和八核 operation 可以共存
于一个 batch，每个 node 保留自己的 core-count 契约。Immediate 多核 launch 必须打开
broadcast mode，使所有参与 core 收到 host 参数；batch/Graph 路径统一处理。

标准 residual reduction 使用共享生成式八核 ring，wrapper 根据已验证 geometry 自动
选择 schedule；partial producer 先清 inactive shard。Linear 的 FP16/W8/W4-pgrp 路径
同样由共享 generated planner 自动选 tile，不再接受模型级 route/tile selector。见
[自动 residual reduction](../knowledge/concepts/allreduce-routing.md)和
[Linear 自动分块](../knowledge/concepts/linear-autotiling.md)。

## DMA ownership

RhinoForge 提供显式 DDR→SPM broadcast 和 SPM→DDR copy wrapper。Replay 行为属于
Graph correctness：

- fixed wrapper 在 BUILD 捕获 DDR source/destination address，只适用于跨 forward 地址
  稳定的 storage；
- mutable wrapper 在 REPLAY 前更新 live DDR address，适用于 caller input 或新分配
  output；
- immediate wrapper 在 Graph capture 外做 one-shot transfer。

Mutable DMA 只改变 replay address，不消除物理搬运。SPM 直接写最终 DDR 只去掉 host
staging，不是 zero-copy。延迟执行还必须持有 source/destination tensor 引用，见
[延迟 DMA 生命周期](../knowledge/concepts/deferred-dma-lifetime.md)。

## 源码目录

| 路径 | 职责 |
|---|---|
| `python/rpu_backend/api/` | 公开 model、cache 和 policy interface |
| `python/rpu_backend/adapters/` | 模型配置 guard 和 orchestration |
| `python/rpu_backend/graph/` | Graph signature、cache 和 capture scope |
| `python/rpu_backend/runtime/` | 共享 device、registry、weight 和 decoder helper |
| `python/rpu_backend/quant/` | 离线量化和 checkpoint loading |
| `src/core/` | Backend state、memory、launch cache 和 FusedModelBase |
| `src/graph/` | Capture、segmentation、replay 和 fallback |
| `src/ops/` | Tensor operation 的公开 host wrapper |
| `src/fused/` | 模型专用 fused subsystem |

支持行为由精确模型配置和 release asset set 定义，不由源码文件存在定义。见
[模型支持](model_support.zh.md)和[模型移植](model_porting.zh.md)。
