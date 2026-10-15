# 快递分拣：Qwen2.5 与当前 Qwen3.5 服务对齐表

更新日期：2026-10-09。

> 2026-10-15：`start_server_wrc_qwen35_2B.sh` 与 `stop_server_wrc_qwen35_2B.sh` 已删除。
> 当前分拣服务是 [`start_server_shunfeng.sh`](../start_server_shunfeng.sh)（CES v1010 30k，见
> [运行说明](wall_qwen35_server.md)）。下表保留为 2026-10-09 的历史对比。

比较基线是 2026-08-12 交付包的 WRC 服务配置，以及当前
`start_server_wrc_qwen35_2B.sh --rtc` 的默认配置（没有额外环境覆盖）。
表中的“已对齐”指接口或配置已对齐，不表示已经通过板上数值、时延或真机任务验收。
旧链路信息来自留存配置和源码；没有恢复当天下午的完整实时请求。

| 对比项 | 8/12 Qwen2.5 服务 | 当前 Qwen3.5 服务 | 对齐情况 / 应保留的差异 |
|---|---|---|---|
| 模型权重 | `qwen25_4B_wrc_sf_v728_0_15000` | `qwen35_2B_0_200000` | **必然不同**：架构和训练配置也变化，不是只换权重的严格 A/B |
| 快递分拣指令 | `Pick a package, flip it to show the barcode, then pass it.` | 同一句默认指令；请求可覆盖 | **已对齐**；比较时客户端也必须发送同一句 |
| 服务协议与地址 | WebSocket + msgpack-numpy；`0.0.0.0:43009` | 同协议、同默认地址 | **基本对齐**；新服务拒绝 object/pickle 数组，指令应使用字符串或单元素列表 |
| 三路相机 | `face_view`、`left_wrist_view`、`right_wrist_view` | 同名称、同顺序；兼容 `camera_front/left/right` | **已对齐**；仍须使用相同视角、标定与采集时刻 |
| 状态与有效维度 | 26 维槽位，前 20 维有效 | 26 维；mask=`[1]*20+[0]*6` | **已对齐** |
| 动作坐标与旋转 | 内部相对位置 / 相对 rotation6D；夹爪为绝对值 | 同约定；相对动作以本轮传感器状态为参考 | **语义已对齐**；不能仅凭 `delta_action` 标记判断对外坐标 |
| 对外动作格式 | 绝对 EE14；当前观测首行 + 20 行预测，共 21 行 | 绝对 EE14；当前观测首行 + 32 行预测，共 33 行 | **格式语义对齐，长度不同**；客户端须适配 33 行 |
| 动作频率 | 配置 32 Hz | 元数据 `action_hz=32` | **配置已对齐**；实际执行频率仍由客户端调度，服务不重采样 |
| 图像预处理 | 固定 448×252，OpenCV cubic | 原始 RGB 输入；Dataset-V2 单次 PIL BICUBIC，长边目标 224、尺寸按 32 对齐 | **不能完全对齐**；保留各自训练预处理，不强改新模型为 448×252 |
| 归一化统计 | `ex_normal` | 当前精确 profile 固定 `x2_normal` | **应保留差异**；新 checkpoint 含其他统计不等于当前 API 已支持切换 |
| 机器人标识与提示模板 | 旧 Wall 模板；服务 TOML 未显式配置新式 `robot_id` | `robot_id=10070`，Dataset-V2 模板 | **不能逐 token 对齐**；物理机器人与关节语义要一致，模板保留各自契约 |
| 状态离散化 | 512 bins | 256 bins | **应保留差异**，不能照搬旧配置 |
| 动作 horizon / 去噪步数 | H=20 / 6 步 | H=32 / 10 步 | **应保留差异**；当前 API 不允许改成 20 / 6 |
| 推理精度 | FP16 profile，使用旧版混合精度开关 | FP16 I/O 与 Euler；GEMM ACC32；时间条件与归一化在 CPU FP32 | **名义精度部分对齐**；计算、累加和舍入路径不完全相同 |
| 输入与 Graph 长度 | prefix 599–671；P672/C336；服务 `max_seq_len=2048` | prefix ≤384；64–384 分桶；`max_seq_len=780` | **不能完全对齐**；随 tokenizer、图像及架构变化，不能硬填旧长度 |
| RTC 启用方式 | 服务配置 `rtc=true` | 默认关闭；`--rtc` 开启能力，请求还需 `use_rtc=true` | **带 `--rtc` 才对齐旧模式**；普通启动不等于旧 RTC 配置 |
| RTC 算法 | `training_time` RTC | 已实现逐步硬固定前缀、前缀 τ=1、非对称注意力遮罩、前缀速度清零 | **实现已接入**；板上数值和 Graph 重放仍待验证 |
| RTC 历史动作 | 客户端持有 / 左移历史 chunk；首行为 anchor，转换时丢弃 | 相同；`prev_action_chunk` 转为相对26维，也可直接传 `rtc_prefix_actions` | **协议与几何已对齐**；实际执行进度必须由客户端提供 |
| RTC 最大延迟 | 10 | 8；服务返回实际采用的 delay | **0–8 可对齐，9–10 不可**；超过 8 的请求会被服务截到允许范围 |
| RTC RoPE gap | 旧训练配置为 10；当天运行日志未直接记录 | 0 | **应保留差异**；新模型不照搬 gap=10 |
| 初始噪声 | 未传 `noise_seed` 时逐请求随机；TOML 的 728 不是线上固定 seed | 未传时默认 seed=0；请求可显式指定 | **默认未对齐，但可显式协调 seed**；同 seed 不保证跨模型 / 不同 H 的噪声张量相同 |
| 执行实现与融合 | 旧 4.0.1rc9 交付运行时及 fused denoise | 本地新 native；OPT=1、SOURCE=1；RTC 强制 Action fusion=0 | **实现不同**；不能继承旧数值、内存或延迟验证结果 |
| 同输入复现条件 | 未恢复当时完整图片、状态和逐请求噪声 | 可接收同类实时请求；默认仅记录运行日志，不保存原始输入 | **尚不能逐请求复现 8/12**；当前配置对齐不能替代相同观测 |
| 验证与任务效果 | 有旧服务 / 推理留存证据，但没有完整成功率评测数据 | native 编译、两种启动预检、159 项无板 / 模拟服务测试通过 | **尚未证明新 ckpt 能完成真机分拣**；板上 RTC 与任务质量验收待完成 |

## 使用最大对齐的服务配置

```bash
# 无板预检，不启动模型服务。
bash start_server_shunfeng.sh --check

# 开启服务（始终支持 RTC）。
bash start_server_shunfeng.sh

# 停止该服务。
bash start_server_shunfeng.sh --stop
```

这套配置对齐任务指令、相机顺序、物理状态 / 动作语义、服务协议以及 RTC
历史动作处理，同时保留新 checkpoint 的训练约束。启用 RTC 的后续请求需发送
`use_rtc=true`、`inference_delay` 和 `prev_action_chunk`；可共同比较的延迟范围
为 0–8。第一轮没有历史动作时可以走 delay=0 的普通去噪路径。

“支持 RTC 的服务实现”与“该 checkpoint 能完成快递分拣”是两个不同的验收结果。
当前前者已有源码、编译和无板测试证据；后者还需要同观测、可控噪声下的板上
推理与真实任务验证。评估 RTC 时应分别统计固定前缀和自由后缀，不能把固定前缀
的误差降低当作模型任务能力提升。

## 当前 open-loop 脚本的边界

`run_wall_qwen35_openloop.sh` 没有自动变成上述 WRC 服务。它仍默认读取本地
“勺子放碗”记录数据，使用 `instruction.json` 的 `distribute` 标注，媒体为 20 FPS；
默认噪声 seed 为 `3407 + 请求序号`，也支持 `--flow-noise` 共用噪声文件。
它不是 8/12 实时快递分拣输入的重放，也没有新增服务脚本的 `--rtc` 入口。
不能将该离线场景的通过结果直接当作快递分拣成功。

## 证据与解释

- 旧基线：[服务 TOML](/home/hx/miyaa/work/src/rpu_backend-wall-oss-delivery-4.0.1rc9-20260812/config/executor_wrc_rtc_huixi.toml)、[旧启动脚本](/home/hx/miyaa/work/src/rpu_backend-wall-oss-delivery-4.0.1rc9-20260812/scripts/start_huixi_server.sh)、[旧服务源码](/home/hx/miyaa/work/src/rpu_backend-wall-oss-delivery-4.0.1rc9-20260812/serve.py)。TOML 的 `[input]` 中示例图片和 seed 是样例 / 预建图输入，不能视为当天快递请求的记录。
- 训练配置：[旧 checkpoint config.yml](/mnt/nvme/miyaa/work/ckpt/qwen25_4B_wrc_sf_v728_0_15000/config.yml)、[新 checkpoint config.yml](/mnt/nvme/miyaa/work/ckpt/qwen35_2B_0_200000/config.yml)。旧 RoPE gap=10 是配置证据，不是运行日志直接证明。
- 当前服务：[启动脚本](../start_server_shunfeng.sh)、[协议与几何](../examples/wall_qwen35_protocol.py)、[预处理](../python/rpu_backend/adapters/wall_qwen35/preprocessing.py)、[策略 API](../python/rpu_backend/api/wall_qwen35.py)、[运行说明](wall_qwen35_server.md)。旧模型的 `delta_action=true` 与新服务 metadata 的 `false` 位于不同语义层；实际对外响应均经过绝对 EE14 转换。
- 构建验证：[本地构建记录](../.local/wall-qwen35-server/build_receipt.json)。159 项由 147 项相关回归、11 项进程管理测试和 1 项真实 WebSocket + FakePolicy 测试组成；不包含 RPU 模型推理或机器人执行。`--check` 也不加载权重、不验证设备 Graph。
- 原离线入口：[open-loop 脚本](../run_wall_qwen35_openloop.sh)、[open-loop runner](../examples/wall_qwen35_openloop.py)。
