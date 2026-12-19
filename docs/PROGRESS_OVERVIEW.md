# HRI Eval Pipeline 进展

**给 Stephen Deng 和张昊老师** · 代码基线 `4355c27`

我们用可复跑的 MuJoCo handover 评测 LLM/VLM 如何根据视触觉决定交接朝向、跟随接收人和选择松手时机。现有结果支持进入 C3 的接口讨论。C2c-r2 两个分辨率均为 **PARTIAL**，记录到 **0 次叉头方向翻转**。全分辨率在有效输出上的平移和叉颈误差中位数约为 **1.31 mm / 1.36 mm**，但所有更新中仅 **22/52** 有有效位姿。

[项目仓库](https://github.com/DennisXu626/hri_eval_pipeline) · [上游 MuJoCo HRI benchmark](https://github.com/yutaod-crypto/mujoco-hri-pipeline)

## Milestones

| 阶段 | 已交付和验证范围 |
|---|---|
| A · Mock / Contract · `6c6a109` | `Observation → Action → StepResult` 跑通 mock 叉子交接、离线 agent 和轨迹回放。 |
| B1 · MuJoCo adapter · `b45913a` | 接入 MuJoCo 叉子交接与原生评估，导出 25 fps 视频。这里的真实场景指 MuJoCo 仿真。 |
| B2 · Live multimodal · `a166145` | 在同一仿真闭环中使用 live `gpt-4o`，细化分阶段 skill 拒绝反馈。C1 回放使用 B2 的记录命令。 |
| C1 · Strict Real-Hardware Sensor Boundary · `f7552e4` | 在仿真中验证实机可提供的观测接口。C1.1–C1.11 均 PASS，覆盖 21/21 legacy 检查、schema 检查共 37 项、73 个 encoder / torque 通道、延迟后的 10 个 pad wrench 通道、1280×960 双目和 50 mm 基线。离线请求含两张 RGB8 图像和一个白名单文本部分。 |
| C2a · Vision-only capture & evaluator · `0e2a0e5` | 建立 CAD 资产、跨物体感知 contract 和公开观测／私有 GT 评测。48 对双目、52 个 prompt updates、25 条 sequences。 |
| C2b · GPU baseline · `5a69dc6` | Job 174289 完成 FoundationStereo 和 SGBM 推理及评分。FoundationStereo 在 presentation 有 6 次叉头方向翻转。 |
| C2c-r2 · Hand 3D + dual-scale stereo · `4355c27` | RGB 双目估计手掌、手腕与 fork/cup 位姿，两种尺度见下表。本地 CPU 回归 109/109。独立 anti-leak 审批仍待完成。 |

## C2b → C2c-r2

C2b 两个 backend 来自 Job 174289。C2c-r2 两个尺度对应任务交接标注的 Job 175018。

| 指标 | C2b FoundationStereo | C2b SGBM | C2c-r2 scale=1.0 | C2c-r2 scale=0.5 |
| --- | --- | --- | --- | --- |
| 评测 verdict | FAIL | PARTIAL | PARTIAL | PARTIAL |
| Prompt updates / sequences | 52 / 25 | 52 / 25 | 52 / 25 | 52 / 25 |
| 有效位姿 / 全部更新 | 36/52 | 34/52 | 22/52 | 22/52 |
| 叉头方向翻转 | 6 | 0 | 0 | 0 |
| 完全遮挡误报有效 | 0/2 | 0/2 | 0/2 | 0/2 |
| 清晰 + 恢复的有效位姿 | 22/24 | 22/24 | 22/24 | 22/24 |
| Held-out 检测 | 8/8 | 8/8 | 8/8 | 8/8 |
| 混合物体正确数 | 6/8 | 6/8 | 6/8 | 6/8 |
| 混合场景 fork | 4/4 | 4/4 | 4/4 | 4/4 |
| 混合场景 cup | 2/4 | 2/4 | 2/4 | 2/4 |
| 可见掌心覆盖 | 0/52 | 0/52 | 52/52 | 52/52 |
| 可见手腕覆盖 | 0/18 | 0/18 | 18/18 | 18/18 |
| 平移（mm，中位数 / P95，n） | 1.9448 / 140.84, 36 | 5.5512 / 79.626, 34 | 1.307 / 2.3992, 22 | 1.6845 / 2.4269, 22 |
| 对称性校正旋转（°，中位数 / P95，n） | 4.1131 / 168.89, 36 | 5.277 / 32.127, 34 | 1.3785 / 5.1037, 22 | 1.2253 / 4.6697, 22 |
| 叉颈（mm，中位数 / P95，n） | 2.0752 / 130.98, 34 | 5.7035 / 79.646, 32 | 1.3614 / 2.5209, 20 | 1.7254 / 2.4733, 20 |
| 掌心（mm，中位数 / P95，n） | N/A / N/A, 0 | N/A / N/A, 0 | 18.896 / 24.215, 52 | 25.896 / 26.078, 52 |
| 手腕（mm，中位数 / P95，n） | N/A / N/A, 0 | N/A / N/A, 0 | 32.347 / 33.641, 18 | 33.074 / 34.605, 18 |
| 可见物体深度（mm，中位数 / P95，像素 n） | 1 / 5, 148376 | 3 / 10, 146013 | 1 / 5, 148376 | 2 / 14, 135074 |
| Stereo 阶段（ms，P50 / P95） | 2780.9 / 2796.6 | 1046.2 / 1065.5 | 2765.5 / 2810.2 | 927.24 / 945.53 |
| 总耗时（ms，P50 / P95） | 4140.1 / 4220 | 2395.5 / 2482.9 | 4888.6 / 5515.8 | 3027.5 / 3574.2 |

数值沿用报告精度。误差仅对有对应测量的样本统计，覆盖率保留缺失预测。旋转误差按资产对称性调整，方向翻转使用 evaluator 的 fork direction 判据。

- **为什么 PARTIAL 的输出更保守。** C2b FoundationStereo 在 presentation 输出了反向位姿。C2c-r2 两尺度在该阶段均为 `0/6`，完全遮挡时误报有效位姿均为 `0/2`。有 mask 也可能缺乏可靠的 6D pose，系统会 abstain。两尺度仍有 partial-occlusion IoU、手部精度、指尖、混合 cup 覆盖与 tracking latency 的缺口，报表中的 `anti_leak_verified` 也仍为 `False`。
- **约 927 ms 是半分辨率 stereo 阶段 P50。** 半分辨率端到端 P50 为 3027.5 ms。本批结果支持比较精度和延迟，闭环控制频率有待实测。
- **C3 要验证遮挡时的连续性。** 抓稳且物体可见时缓存末端到物体的相对变换，遮挡后用机器人腕部 FK 短时传播，并在滑移迹象、接触不确定或估计过期时暂停更新或松手。物体重新可见时用视觉重新确认。C2c-r2 的离线评测没有验证这条闭环路径。

## 观测和评分边界

| 边界 | 输入来源 | 处理链路与输出 |
|---|---|---|
| **Agent 可用（公开 / 硬件合法）** | 双目 RGB + 相机标定 | `C2` stereo depth / 物体 6D / 人手 3D → 输入 `C3 Agent（拟议）` |
| **Agent 可用（公开 / 硬件合法）** | 机器人编码器 + `robot-only FK` + `10-pad wrenches` | 与上述感知汇总 → `C3 Agent（拟议）` → 输出 **公开预测和动作日志** |
| **Evaluator 专用（私有真值）** | 仿真真值（物体位姿、人体状态、GT mask、GT depth）+ **公开预测和动作日志** | 离线真值比对 → 输出 **评分与对照图**（Agent 全程不可见） |

Stage A/B 的 legacy `Observation` 含仿真当前状态。C1 的 `HardwareObservation` 与 C2 的 `PerceptionState` 是 C3 拟沿用的公开边界。评测对照图右侧为 private GT，仅供事后分析。

核对依据为 C1 `C1_VALIDATION.md`、C2b 基线 `C2_EVALUATION.md`、C2c-r2 两个尺度的 `C2_EVALUATION.md` 和本地测试交接记录。
