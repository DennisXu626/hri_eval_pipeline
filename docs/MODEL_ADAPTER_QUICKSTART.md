# 接入自己的 LLM / VLM

从 repo 根目录运行。环境已装好时，先跑 mock smoke，再替换 profile 或实现 `act()`。当前 runner 的接入路径用于 Milestone A/B 的 legacy skill benchmark。C1 strict stereo 是离线 `sensor_probe`，C3 原子工具见提案。

## 本地 smoke

准备 Python 3.11+ 和 Pillow 10+。

```powershell
python -B runner.py --env mock --agent dummy --episodes 1 --seed 0 --max-decisions 10 --output-dir outputs/adapter-smoke
```

## OpenAI-compatible endpoint

用 `--agent gpt`、`gemini`、`claude` 或 `local_vllm` 选择 `profiles.toml` 示例。将 `model` 设为 endpoint 提供的模型 ID，`base_url` 设为兼容 API 根路径（例如本地 vLLM 的 `http://127.0.0.1:8000/v1`）。`OpenAICompatibleVLMAgent` 会追加 `/chat/completions`，发送 `robot_head` PNG 和 `Observation.public_text()`，从 `choices[0].message.content` 读取 action JSON。模型须支持图像输入。纯文本 LLM 可走下节自定义路径。

在当前进程环境配置 profile 指定的 key，例如 `OPENAI_API_KEY`、`GEMINI_API_KEY` 或 `ANTHROPIC_API_KEY`。无鉴权本地服务可设 `api_key_env = ""`。兼容 endpoint 的 URL 和模型规格按实际服务配置。

```powershell
python -B runner.py --config profiles.toml --env mock --agent local_vllm --model MODEL_ID --episodes 1 --seed 0 --max-decisions 10 --output-dir outputs/adapter-smoke
```

## 自定义 adapter

在 repo 根目录保存 `my_policy.py`。以下模板可离线验证 adapter 接线，之后在 `act()` 内替换成模型调用。原生 Gemini/Claude SDK、非兼容网关或纯文本模型都可通过这个接口接入。

```python
from agents import DummyAgent
from contracts import Action, Observation


class LocalAgent:
    def __init__(self):
        self.reference = DummyAgent()

    def act(self, observation: Observation) -> Action:
        # Replace with inference on observation.rgb and observation.public_text().
        # Convert the model's action JSON with Action.from_json(reply_text).
        return self.reference.act(observation)
```

另存 `adapter.toml`。runner 通过 `module:ClassName` 导入，每个 episode 实例化一次；profile 的其余键会作为构造参数。使用 `--model` 的自定义类需要接收 `model` 参数。

```toml
[agents.collaborator]
class = "my_policy:LocalAgent"
```

```powershell
python -B runner.py --config adapter.toml --env mock --agent collaborator --episodes 1 --seed 0 --max-decisions 10 --output-dir outputs/adapter-smoke
```

`Action` 支持 `pickup`、`present_handle`、`wait`、`robot_release`、`retreat`。JSON 示例为 `{"skill":"wait"}`，可附加字符串 `say`、`cue`。runner 需要返回 `Action` 实例，非法 JSON 会以 `format_error` 结束 episode。

看 `summary.json` 的 `status`、`env_success`，再用 episode 的 `trajectory.jsonl`、`frames/`、`episode.gif` 复核。B 阶段在 README 的已准备 MuJoCo 环境中使用 `--env mujoco_fork`。严格 C1 数据结构位于 `hardware_contracts.py`，`agents.strict_vlm_payload()` 只构造离线请求，常规 agent profile 不接入该分支。
