"""Call a coding agent headlessly (agy or claude) to plan an experiment.

The agent only PLANS: it gets the user's prompt, the dataset profile, the
current config and the template list, and must answer with one JSON object:

    {"config": {...partial overrides...}, "spec_markdown": "..."}

zgpu writes the files itself after validation, so the agent needs no file or
shell permissions, cannot touch training code, and cannot change the LOCKED
`split` / `evaluation` sections (they are stripped). If the default agent fails
(missing, timeout, empty output, bad JSON) the fallback agent is tried, then
the built-in heuristic planner.

Headless flags (both also get --json-schema so the answer is schema-constrained):
  claude  verified locally with Claude Code 2.1.358:
          claude -p PROMPT --output-format json --permission-mode plan --tools "" --json-schema SCHEMA
          -> JSON object, answer in "structured_output" or "result", "is_error" on failure.
  agy     from the Antigravity CLI headless docs (not installed where this was built):
          agy -p PROMPT --output-format json --json-schema SCHEMA --print-timeout <N>s
          agy can exit 0 when a permission is soft-denied, so the JSON status is checked too.
          Known issue (antigravity-cli #76): print mode could return empty stdout
          when stdin is an open pipe, so stdin is always /dev/null and empty
          output counts as a failure.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass

from .config import LOCKED_SECTIONS

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"config": {"type": "object"}, "spec_markdown": {"type": "string"}},
    "required": ["config", "spec_markdown"],
}

AGENT_FLAGS: dict[str, list[str]] = {
    "claude": ["--output-format", "json", "--permission-mode", "plan", "--tools", ""],
    "agy": ["--output-format", "json"],
}


@dataclass
class AgentResult:
    agent: str
    ok: bool
    text: str = ""
    error: str = ""


def build_command(agent: str, prompt: str, timeout_s: int) -> list[str]:
    binary = shutil.which(os.environ.get(f"ZGPU_{agent.upper()}_BIN", agent))
    if not binary:
        raise FileNotFoundError(f"`{agent}` CLI not found on PATH")
    cmd = [binary, "-p", prompt, *AGENT_FLAGS[agent], "--json-schema", json.dumps(PLAN_SCHEMA)]
    if agent == "agy":
        cmd += ["--print-timeout", f"{int(timeout_s)}s"]
    return cmd


def _extract_text(agent: str, stdout: str) -> str:
    """Pull the answer text out of `--output-format json` output (tolerates plain text)."""
    stdout = stdout.strip()
    if not stdout:
        return ""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return stdout
    if isinstance(data, dict):
        status = str(data.get("status") or data.get("subtype") or "").lower()
        if data.get("is_error") or status.startswith("error") or status in {"failed", "denied", "cancelled"}:
            raise RuntimeError(str(data.get("result") or data.get("error") or status or "agent error"))
        if isinstance(data.get("structured_output"), dict):
            return json.dumps(data["structured_output"])
        for key in ("result", "response", "text", "output", "content"):
            if isinstance(data.get(key), str):
                return data[key]
    return stdout


def run_agent(agent: str, prompt: str, timeout_s: int = 300, cwd: str | None = None) -> AgentResult:
    try:
        cmd = build_command(agent, prompt, timeout_s)
    except FileNotFoundError as exc:
        return AgentResult(agent, False, error=str(exc))
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=timeout_s + 30, cwd=cwd)
    except subprocess.TimeoutExpired:
        return AgentResult(agent, False, error=f"timed out after {timeout_s}s")
    if r.returncode != 0:
        return AgentResult(agent, False, error=f"exit {r.returncode}: {(r.stderr or r.stdout)[-500:]}")
    try:
        text = _extract_text(agent, r.stdout)
    except RuntimeError as exc:
        return AgentResult(agent, False, error=str(exc)[:500])
    if not text.strip():
        return AgentResult(agent, False, error="empty output")
    return AgentResult(agent, True, text=text)


def parse_plan(text: str) -> dict:
    """Find the JSON plan object in the agent's answer (fenced or bare)."""
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if not candidates:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            candidates = [text[start:end + 1]]
    for c in candidates:
        try:
            plan = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(plan, dict) and ("config" in plan or "spec_markdown" in plan):
            return plan
    raise ValueError("agent answer has no JSON object with 'config' / 'spec_markdown'")


def sanitize_overrides(overrides: dict) -> tuple[dict, list[str]]:
    """Drop sections the agent may not change. Returns (clean, dropped_keys)."""
    allowed = {"project", "task", "data", "model", "training", "tuning"}
    clean, dropped = {}, []
    for key, value in (overrides or {}).items():
        if key in LOCKED_SECTIONS or key not in allowed:
            dropped.append(key)
            continue
        clean[key] = value
    # never let an agent move where state is stored or name a different dataset path
    for sub in ("drive_path",):
        if sub in clean.get("data", {}):
            clean["data"].pop(sub)
            dropped.append(f"data.{sub}")
    return clean, dropped


PLAN_INSTRUCTIONS = """You are planning a classic ML experiment for the zero-gpu-trainer repo.
Follow AGENTS.md. You only PLAN: do not run commands or edit files.
Answer with ONE JSON object and nothing else:
{{"config": {{...partial overrides of config/experiment.yaml...}}, "spec_markdown": "..."}}

Rules:
- Allowed config sections: project, task, data, model, training, tuning.
- Never include `split`, `evaluation`, `paths`, `colab`, `compute`, `ssh`, `drive` or `agent`.
- task.type in {task_types}; model.template in {templates}; model.family in {families}.
- task.primary_metric in {metrics} and must fit task.type; set task.direction to match.
- task.target must be an existing column (tabular/text). Drop id-like or leaky columns via data.drop_columns.
- spec_markdown (Vietnamese is fine) must state: hypothesis, target, primary metric, model family,
  budget (n_trials, timeout), and the data assumptions you made.

User request:
{prompt}

Dataset profile (metadata + small sample only):
{profile}

Current heuristic config (edit only what the request or data calls for):
{config}
"""


def plan_with_agents(prompt: str, profile: dict, base_cfg: dict, order: list[str],
                     timeout_s: int, cwd: str | None = None, echo=print) -> tuple[dict | None, str | None, str]:
    """Try agents in order. Returns (plan, agent_used, log)."""
    from .config import MODEL_FAMILIES, TASK_TYPES
    from .evaluate import METRICS
    from .templates import list_templates

    shown_cfg = {k: base_cfg[k] for k in ("project", "task", "data", "model", "training", "tuning")}
    full_prompt = PLAN_INSTRUCTIONS.format(
        task_types=sorted(TASK_TYPES), templates=list_templates(), families=sorted(MODEL_FAMILIES),
        metrics=sorted(METRICS), prompt=prompt,
        profile=json.dumps(profile, ensure_ascii=False, default=str)[:12000],
        config=json.dumps(shown_cfg, ensure_ascii=False, default=str),
    )
    log = []
    for agent in order:
        if agent == "none":
            break
        echo(f"[plan] asking {agent}…")
        res = run_agent(agent, full_prompt, timeout_s, cwd)
        if not res.ok:
            log.append(f"{agent}: {res.error}")
            echo(f"[plan] {agent} failed: {res.error}")
            continue
        try:
            return parse_plan(res.text), agent, "\n".join(log)
        except ValueError as exc:
            log.append(f"{agent}: {exc}")
            echo(f"[plan] {agent} answer unusable: {exc}")
    return None, None, "\n".join(log)
