# HRI Eval Pipeline

Milestone A runs a fork handover demo. The environment supplies a `robot_head`
PNG and current public state. An agent selects a robot skill, the environment
applies or rejects it, and the runner saves the episode.

## 快速开始 · Quickstart

Run from this folder in PowerShell. Requires Python 3.11+ and Pillow 10+.

```powershell
python runner.py --agent dummy
```

The offline policy completes seeds 0 and 1 with two and four waits,
respectively. Each wait advances simulation by 0.50 s. Release requires
at least 0.30 s of continuous shared support.

```powershell
python runner.py --agent gpt --episodes 1
```

The GPT profile reads `OPENAI_API_KEY` from the environment (with an optional
local Codex API credentials fallback in `~/AppData/Local/Codex-API/auth.json`,
read strictly in memory and never logged).
The profile contains only the credential variable's name.

## 更换模型 · Swap models

Pick an example in `profiles.toml` with `--agent gemini`, `--agent claude`,
or `--agent local_vllm`. Set `model` to the vision model your endpoint serves
and `base_url` to its OpenAI-compatible API base. For a one-off model change
pass `--model MODEL_ID`. For an authenticated endpoint, set the named
credential variable in your environment. The example variable names are
`GEMINI_API_KEY` and `ANTHROPIC_API_KEY`. Set `api_key_env = ""` for a local
server without auth. Both vLLM and SGLang can use the local profile with their
server's URL and model ID. Provider compatibility details are available in the
[Gemini](https://ai.google.dev/gemini-api/docs/openai),
[Claude](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk),
and [vLLM](https://docs.vllm.ai/en/stable/features/multimodal_inputs/) docs.

The hosted adapter sends the actual PNG in each request. Its default timeout
is 60 s, output cap is 300 tokens, and transient network drops retry up to 2 times.
Set `timeout_s`, `max_tokens`, or `max_retries` in the profile to override them.

Save a local policy as `my_policy.py` and enable the `custom_local` profile:

```python
from agents import DummyAgent
from contracts import Action, BaseAgent, Observation

class LocalAgent(BaseAgent):
    def __init__(self):
        self.reference = DummyAgent()

    def act(self, observation: Observation) -> Action:
        # Replace this line with inference on observation.rgb and public state.
        return self.reference.act(observation)
```

Run with `--agent custom_local`. The runner creates an agent per episode.
An action contains `skill` and optional string fields `say` and `cue`.

## 查看结果 · Run artifacts

Each run creates an `outputs/<run_id>/summary.json` and an episode directory
per seed. An episode contains `trajectory.jsonl`, an animated replay `episode.gif`,
and `frames/`, starting with `000_robot_head.png`. Reset, each decision, and terminal state are recorded.
Frame paths are relative to the episode directory. Decisions include the input
state, next observation when a step occurs, bounded model reply, parsed action,
status, reason, simulation times, and the environment's `info`.

`env_success` comes directly from the environment's `info.success`.
It is `null` when the environment supplies no success flag. A rejected skill
consumes a decision. Invalid model JSON ends the episode before a step.
The CLI returns 1 when any episode fails to reach `completed`.

## Milestone B (Real MuJoCo)

Run from a native Windows desktop with the prepared anatomical fork scene.
The adapter defaults to the sibling `runtime_b/nominal` and `runtime_b/reference`
directories. Override them with `HRI_MUJOCO_PREPARED_DIR` and `HRI_MUJOCO_REF_DIR`.

```powershell
Set-Location 'D:\HRI benchmark\hri_eval_pipeline'
$py = '..\runtime_b\venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:MUJOCO_GL = 'glfw'
& $py -B runner.py --env mujoco_fork --agent dummy --episodes 1 --seed 0 --max-decisions 25
# Live agent (uses the configured GPT credentials)
& $py -B runner.py --env mujoco_fork --agent gpt --model gpt-4o --episodes 1 --seed 0 --max-decisions 15
```

Each episode saves a 25 fps `handover.mp4` and clean head-camera PNGs.
On completed retreat, `native/handover_checks.json` records the fresh replay and physical verdict.

## 验证 · Tests

```powershell
python -m unittest discover -s tests -v
```
