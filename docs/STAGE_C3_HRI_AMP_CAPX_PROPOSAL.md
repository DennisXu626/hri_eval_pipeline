# Stage C3 · HRI-AMP / CaP-X Unified Eval Harness

Stephen 和张昊老师，按 Stephen 12 月 17 日的建议「简单一些的也是可以的，还是以模型评判能力为准，可以参考 CaP-X 或 Apple 的 AMP」，建议先用简单的 fork handover 测模型的观察、判断和纠错。统一接口同时考虑 humanoid 和之前讨论的 wheeled/mobile 平台。

## 参考设计

- **CaP-X**（NVIDIA、UC Berkeley、Stanford、CMU）：CaP-Gym 提供可交互环境，CaP-Bench 比较不同工具抽象和反馈设置，CaP-Agent0 用多轮视觉与执行反馈改进策略，CaP-RL 用可验证奖励做后训练。高层人工 skills 会替模型完成部分任务推理。较薄的 primitives 和多轮反馈更有利于观察模型自身的差异。[CaP-X 论文](https://proceedings.mlr.press/v306/fu26u.html) · [项目页](https://capgym.github.io/)
- **Apple AMP1**（Vladlen Koltun 团队）：单臂、双臂和移动操作共用同一套 harness，提供 RGB-D、标定、投影等空间工具以及运动和夹爪指令。AMP1 主要通过 episode 内持久的 Python kernel 行动。跨 episode memory 是 AMP1+ 的可选扩展。[Apple AMP1 论文](https://arxiv.org/html/2611.09892v1)

## 复用 C1–C2c，新增薄接口

**Layer 0 · 已有。** 硬件可获得的 stereo RGB 和标定产生 RGB-D；open-vocab 检测与已注册 CAD 支持 fork/cup 6D pose（全分辨率有效位姿平移中位数约 1.3 mm）。手部 3D 分支无需新增手部模型权重，可见掌心 52/52。复用 robot-only FK、10-pad wrenches 和 C1 验证过的公开观测边界。zero-GT 是接口约束，C2c-r2 独立 anti-leak 审批仍待完成。

| Layer 1 · 拟议原子 API | 模型可做的事 |
|---|---|
| `observe_rgbd()` · `locate_object(prompt, asset)` · `locate_human_hand()` · `get_robot_state()` | 读取标定观测、带置信度的物体／人手估计、机器人状态和带时间戳的 wrench。 |
| `move_base(x, y, yaw)` · `move_ee(arm, pose_6d, frame)` · `set_hand(arm, command)` | 请求底盘、末端和手部动作。由平台 adapter 检查运动约束。固定底座返回 unsupported，差速底盘由 adapter 执行可达路径。 |
| `wait_for_contact_or_release()` | 等待有界的传感事件或超时。松手仍由模型通过 `set_hand` 请求，由 controller 检查执行条件。 |

**Level-1 · Atomic Tool-Calling Loop。** 每轮调用原子工具，读取更新后的观测与结果，再选择下一步。**Level-2 · Sandboxed Python Code-as-Policy Loop。** 模型在每个 episode 的隔离环境中组合相同工具，接收视觉和执行反馈。两档共用场景、评分、安全约束和可比的交互预算。首版建议 Level-1，Level-2 作为可选评测档。

## HRI 要拉开的差异

1. **安全朝向。** 手柄朝向接收人，叉齿与尖端避开人体。遮挡时验证抓取后 robot-only FK 能否维持短时位姿，低置信度时重新观测。
2. **动态适应。** 接收手改变位置时，模型需要重新观测并调整交接目标。
3. **松手时机。** 根据连续的 tactile/wrench 与视觉反馈判断是否转移承重。接触只是其中一个信号。评分记录提前松手和成功接收。

## 请确认三个选择

1. 首批用 fork handover 的朝向、接收手变位、延迟接触三类难点，是否足以区分模型？
2. 首版先只跑 Level-1，还是同批加 Level-2 来比较代码执行带来的增益？
3. 移动平台先冻结 `move_base` 接口并用固定 G1 验证，还是第一轮就加 wheeled/mobile 场景？
