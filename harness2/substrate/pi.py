# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PiSubstrate: the installed Pi coding agent as a solver substrate.

Carries the c1..c8 surface (PI_SURFACE), the one install mode (pi_agent_dir: a complete
--agent-dir staged from the editable tree), the headless `pi -p --mode json` contract, and the
Pi JSONL trajectory renderer. Secrets are only ever COPIED into the staged agent dir; this
module never reads, logs or prints auth.json or models.json.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Mapping

from .. import config
from ..core import runmark as RM
from ..core import tree as HT
from ..core.tree import SurfaceSpec
from .base import Install, Launcher, RunRequest
from .opencode import OPENCODE_SURFACE

PI_SURFACE = SurfaceSpec(
    name="pi",
    always_on=OPENCODE_SURFACE.always_on,
    always_on_max=OPENCODE_SURFACE.always_on_max,
    always_on_cap_reason=OPENCODE_SURFACE.always_on_cap_reason,
    skill_dir="skills",
    skill_name_rule="must_match",
    trigger_hint=(
        "Fix it by adding a trigger line naming `{name}` to systemprompt.md or "
        'guardrails.md, e.g. "When <the situation this skill handles>, load the '
        '`{name}` skill."'
    ),
    autotrigger_file="guardrails.md",
    trigger_line=OPENCODE_SURFACE.trigger_line,
    subagent_requires_mode=False,
    plugin_dir="extensions",
    hooks_file=None,
    stubs=(
        (
            "scripts/README.md",
            "<!-- c7: deterministic helpers, run as `python3 scripts/<name>.py`. "
            "Add one by emitting scripts/<name>.py. -->\n",
        ),
        (
            "sub_agents/README.md",
            "<!-- c5: delegated Pi agents, each in its OWN context. Add one as "
            "sub_agents/<name>/AGENT.md with frontmatter `description:`; it is staged as "
            "agents/<name>.md. -->\n",
        ),
        (
            "extensions/README.md",
            "<!-- c8: Pi extensions. Acts INSIDE the tool loop -- the only lever that can "
            "enforce something the model cannot skip. Add one as extensions/<name>.ts. -->\n",
        ),
        (
            "skills/README.md",
            "<!-- c6: reusable workflows Pi advertises by name and description and loads on "
            "demand. Add one as skills/<name>/SKILL.md with frontmatter `name:` matching the "
            "directory ([a-z0-9-]) and a `description:`. -->\n",
        ),
    ),
)


PI_INSTALL_MODE = "pi_agent_dir"

PI_THINKING = frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"})

# Pi's own Agent Skills rule; stricter than tree._NAME, which allows underscores.
PI_SKILL_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

PI_SETTINGS = {
    "defaultProjectTrust": "always",
    "defaultTools": ["read", "bash", "edit", "write"],
    "quietStartup": True,
    "compaction": {"enabled": True},
}

SECRET_FILES = ("auth.json", "models.json")

TOOL_GUIDANCE_HEADING = "## Tool guidance"
MEMORY_HEADING = "## Long-term memory"


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def compose_append_system(tree_dir: Path) -> str:
    """c1 then c4: the system prompt body, with tool guidance appended under its heading."""
    parts = [_read(Path(tree_dir) / "systemprompt.md").strip()]
    guidance = _read(Path(tree_dir) / "tool_descriptions" / "tool_guidance.md").strip()
    if guidance:
        parts.append(f"{TOOL_GUIDANCE_HEADING}\n\n{guidance}")
    body = "\n\n".join(p for p in parts if p)
    return body + "\n" if body else ""


def compose_agents_md(tree_dir: Path) -> str:
    """c2 then c3: guardrails, with long-term memory appended under its heading."""
    parts = [_read(Path(tree_dir) / "guardrails.md").strip()]
    memory = _read(Path(tree_dir) / "LongTermMEMORY.md").strip()
    if memory:
        parts.append(f"{MEMORY_HEADING}\n\n{memory}")
    body = "\n\n".join(p for p in parts if p)
    return body + "\n" if body else ""


def check_skill_names(tree: Mapping[str, str]) -> None:
    """Raise unless every skill name is valid for Pi: [a-z0-9-], max 64, matching its dir."""
    tree = dict(tree)
    bad = []
    for name in HT.skill_names(PI_SURFACE, tree):
        if len(name) > 64:
            bad.append(f"{name} (over 64 characters)")
        elif not PI_SKILL_NAME.fullmatch(name):
            bad.append(f"{name} (only lowercase letters, digits and single hyphens)")
    if bad:
        raise ValueError(
            "skill names Pi accepts are lowercase [a-z0-9-] with no leading, trailing or "
            f"consecutive hyphen, at most 64 chars; rename these skill directories: "
            f"{', '.join(bad)}"
        )


def _stage_tree(tree_dir: Path, staged: Path) -> None:
    """Write the agent-dir view of an editable tree: no source tree file is copied verbatim
    except the directories Pi loads as-is (skills, scripts, extensions, agents)."""
    staged.mkdir(parents=True, exist_ok=True)
    (staged / "APPEND_SYSTEM.md").write_text(compose_append_system(tree_dir), encoding="utf-8")
    (staged / "AGENTS.md").write_text(compose_agents_md(tree_dir), encoding="utf-8")
    (staged / "settings.json").write_text(json.dumps(PI_SETTINGS, indent=2) + "\n", encoding="utf-8")
    for name in ("skills", "scripts", "extensions"):
        src = tree_dir / name
        if src.is_dir():
            shutil.copytree(src, staged / name, dirs_exist_ok=True)
    for agent_md in sorted((tree_dir / "sub_agents").glob("*/AGENT.md")):
        (staged / "agents").mkdir(exist_ok=True)
        shutil.copy2(agent_md, staged / "agents" / f"{agent_md.parent.name}.md")


def _copy_secrets(live_agent_dir: Path, staged: Path) -> None:
    """Copy credentials and endpoint config into the staged agent dir without reading them."""
    for name in SECRET_FILES:
        src = Path(live_agent_dir) / name
        if src.is_file():
            dst = staged / name
            shutil.copyfile(src, dst)
            dst.chmod(0o600)


def display_path(path: Path) -> str:
    """A home-anchored path for messages and logs."""
    s = str(path)
    home = str(Path.home())
    return "~" + s[len(home) :] if s.startswith(home) else s


class PiSubstrate:
    """The installed Pi behind the one Substrate interface.

    `runs_root / <run_id>` holds one rollout: work/ (the run's cwd), events.jsonl (stdout,
    verbatim), pi.log (stderr), final.md, exit.json. `task_ref` is only the label the caller
    reports; the run id already carries the namespace and the task.

    With a `launcher` (a benchmark adapter's own rollout body) that function owns the run
    directories instead, as with the OpenCode and Codex substrates.
    """

    name = "pi"

    def __init__(
        self,
        *,
        runs_root: Path,
        model: str = "",
        thinking: str = "off",
        agent_dir: Path | None = None,
        pi_bin: str = "pi",
        launcher: Launcher | None = None,
    ):
        self.runs_root = Path(runs_root)
        self.model = model or config.SOLVER_MODEL_OC
        self.thinking = thinking if thinking in PI_THINKING else "off"
        env_dir = Path(config.env("PI_CODING_AGENT_DIR", "~/.pi/agent")).expanduser()
        self.live_agent_dir = Path(agent_dir) if agent_dir else env_dir
        self.pi_bin = pi_bin
        self._launcher = launcher

    def surface(self) -> SurfaceSpec:
        return PI_SURFACE

    def materialise(self, tree_dir: Path, spec, ctx: Mapping[str, str]) -> Install:
        if spec.install_mode != PI_INSTALL_MODE:
            raise ValueError(
                f"install_mode {spec.install_mode!r} is not the Pi mode; this substrate has "
                f"exactly one: {PI_INSTALL_MODE!r} (the staged --agent-dir)"
            )
        tree_dir = Path(tree_dir)
        if not HT.is_tree(PI_SURFACE, tree_dir):
            raise ValueError(f"{tree_dir} is not a Pi harness tree (no always-on file present)")
        check_skill_names(HT.read_tree(PI_SURFACE, tree_dir))
        staged = Path(tempfile.mkdtemp(prefix="adapt-pi-agent-dir-"))
        try:
            _stage_tree(tree_dir, staged)
            for key, body in ctx.items():
                if key.startswith("file:"):
                    rel = HT.normalize_rel(key[len("file:") :])
                    p = staged / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(body, encoding="utf-8")
            _copy_secrets(self.live_agent_dir, staged)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return Install(
            staging_dir=staged,
            fingerprint=RM.fingerprint(tree_dir),
            extras={
                "install_mode": PI_INSTALL_MODE,
                **{k: v for k, v in ctx.items() if not k.startswith("file:")},
            },
        )

    def argv(self, prompt: str, workspace: Path, agent_dir: Path, run_dir: Path) -> list[str]:
        """The headless rollout argv; --agent-dir is the install seam, stdout is JSONL."""
        argv = [
            shutil.which(self.pi_bin) or self.pi_bin,
            "-p",
            "--mode",
            "json",
            "--agent-dir",
            str(agent_dir),
            "--session-dir",
            str(run_dir),
        ]
        if self.model:
            argv += ["--model", self.model]
        if self.thinking != "off":
            argv += ["--thinking", self.thinking]
        argv.append(prompt)
        return argv

    def env(self) -> dict[str, str]:
        return config.scrub_env(keep=config.provider_keys(self.model))

    def execute(
        self, task_ref: str, install: Install, run_ids: list[str], timeout: int
    ) -> list[Path]:
        if self._launcher is not None:
            return self._launcher(
                RunRequest(task_ref=task_ref, run_ids=tuple(run_ids), timeout=int(timeout)),
                install,
            )
        task_input = install.extras.get("task_input", "")
        if not task_input:
            raise ValueError(
                "PiSubstrate.execute needs ctx 'task_input' (the task's input/ directory) "
                "and 'task_prompt', because it copies the input into each run's cwd"
            )
        prompt = install.extras.get("task_prompt", "")
        runs: list[Path] = []
        for run_id in run_ids:
            run_dir = self.runs_root / HT.normalize_rel(run_id)
            work = run_dir / "work"
            if not work.is_dir():
                run_dir.mkdir(parents=True, exist_ok=True)
                if Path(task_input).is_dir():
                    shutil.copytree(task_input, work)
                else:
                    work.mkdir()
            runs.append(self._run_one(prompt, work, install.staging_dir, run_dir, timeout))
        return runs

    def _run_one(
        self, prompt: str, work: Path, agent_dir: Path, run_dir: Path, timeout: int
    ) -> Path:
        """One rollout. A non-zero exit is a run result: it is recorded, not raised."""
        argv = self.argv(prompt, work, agent_dir, run_dir)
        started = time.time()
        timed_out = False
        try:
            p = subprocess.run(
                argv,
                cwd=str(work),
                env=self.env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=int(timeout),
            )
            rc, stdout, stderr = p.returncode, p.stdout or "", p.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = None
            stdout = _as_text(exc.stdout)
            stderr = _as_text(exc.stderr)
        (run_dir / "events.jsonl").write_text(stdout, encoding="utf-8")
        (run_dir / "pi.log").write_text(stderr, encoding="utf-8")
        (run_dir / "final.md").write_text(final_message_from_text(stdout), encoding="utf-8")
        (run_dir / "exit.json").write_text(
            json.dumps(
                {
                    "command": argv,
                    "exit_code": rc,
                    "timed_out": timed_out,
                    "wall_s": round(time.time() - started, 1),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return run_dir

    def read_trajectory(
        self, stream_path: Path, *, obs_trunc: int, max_chars: int, args_trunc: int = 400
    ) -> str:
        return render_events(
            Path(stream_path), obs_trunc=obs_trunc, max_chars=max_chars, args_trunc=args_trunc
        )

    def preflight(self) -> None:
        """Checks the binary, the model id and the live credentials; starts no model call."""
        if shutil.which(self.pi_bin) is None:
            raise RuntimeError(
                f"pi is not on PATH (looked for {self.pi_bin!r}): install Pi, or pass "
                f"--pi <path> to the harness2-pi binary"
            )
        if "/" not in self.model:
            raise RuntimeError(
                f"Pi rollouts need a provider-prefixed model id (provider/model), got "
                f"{self.model!r}: pass --model or set HARNESS2_SOLVER_MODEL"
            )
        live = self.live_agent_dir
        if not live.is_dir():
            raise RuntimeError(
                f"no Pi agent dir at {display_path(live)}: run 'pi' once, or pass --agent-dir"
            )
        if not (live / "auth.json").is_file():
            raise RuntimeError(
                f"no saved Pi credentials at {display_path(live / 'auth.json')}: run "
                f"'pi auth login <provider>' for the model provider"
            )


def _as_text(raw) -> str:
    if raw is None:
        return ""
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


_TRUNC_FMT = "…(+{n} chars — render truncation)"


def _clip(s, n: int) -> str:
    s = "" if s is None else str(s)
    s = s.replace("\x00", "")
    if n <= 0 or len(s) <= n:
        return s
    return s[:n] + _TRUNC_FMT.format(n=len(s) - n)


def _text_of(obj) -> str:
    """Best-effort text extraction from a message or content-block payload."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for k in ("text", "thinking", "content", "message"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return v
            if isinstance(v, (list, dict)):
                t = _text_of(v)
                if t.strip():
                    return t
        return ""
    if isinstance(obj, list):
        return "\n".join(t for t in (_text_of(x) for x in obj) if t.strip())
    return ""


def _parse_lines(raw: str) -> list[dict]:
    events: list[dict] = []
    for ln in (raw or "").replace("\x00", "").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            events.append(ev)
    return events


def _assistant_text(msg: dict) -> str:
    """Only the text blocks of an assistant message: thinking is not part of the reply."""
    content = msg.get("content")
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ).strip()
    return _text_of(content)


def _cost_of(msg: dict) -> float:
    usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
    cost = usage.get("cost") if isinstance(usage.get("cost"), dict) else {}
    total = cost.get("total")
    return float(total) if isinstance(total, (int, float)) else 0.0


def final_message_from_text(raw: str) -> str:
    """The last assistant text of a JSONL stream: message_end is authoritative, not deltas."""
    last = ""
    for ev in _parse_lines(raw):
        if ev.get("type") != "message_end":
            continue
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if msg.get("role") == "assistant":
            txt = _assistant_text(msg)
            if txt.strip():
                last = txt
    return last


def final_message(path: Path) -> str:
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return final_message_from_text(raw)


def fold_stream(raw: str) -> tuple[str, float, str]:
    """Fold a `pi -p --mode json` stream into (assistant text, cost USD, error text)."""
    events = _parse_lines(raw)
    if not events:
        return (raw or "").strip(), 0.0, ""
    texts: list[str] = []
    errors: list[str] = []
    cost = 0.0
    for ev in events:
        etype = ev.get("type")
        if etype == "message_end":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            if msg.get("role") != "assistant":
                continue
            txt = _assistant_text(msg)
            if txt.strip():
                texts.append(txt)
            cost += _cost_of(msg)
            if msg.get("stopReason") in ("error", "aborted"):
                errors.append(str(msg.get("errorMessage") or msg.get("stopReason")))
        elif etype == "auto_retry_end" and ev.get("success") is False:
            errors.append(str(ev.get("finalError") or "retry failed"))
        elif etype == "extension_error":
            errors.append(f"{ev.get('event')}: {ev.get('error')}")
        elif etype == "agent_settled" and ev.get("aborted"):
            errors.append("aborted")
    return "\n\n".join(texts), round(cost, 6), "; ".join(errors)[-300:]


def _render_result(result, obs_trunc: int, args_trunc: int) -> str:
    if not isinstance(result, dict):
        return _clip(_text_of(result), obs_trunc)
    body = _text_of(result.get("content"))
    if not body.strip():
        body = _clip(result.get("error") or result.get("message"), obs_trunc)
    return _clip(body, obs_trunc)


def render_events(path: Path, *, obs_trunc: int, max_chars: int, args_trunc: int = 400) -> str:
    """Render Pi's JSON event stream into the shared trajectory grammar.

    Streaming deltas are skipped: message_end and tool_execution_end carry the full payload,
    so a delta cannot be counted twice. User messages are skipped (the task prompt is already
    the evidence's own section).
    """
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"(failed to read trajectory: {e})"
    lines: list[str] = []
    for ev in _parse_lines(raw):
        etype = ev.get("type")
        if etype == "message_end":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    txt = block.get("text")
                    if isinstance(txt, str) and txt.strip():
                        lines.append(f"[ASSISTANT] {_clip(txt, obs_trunc)}")
                elif btype in ("thinking", "reasoning"):
                    txt = _text_of(block)
                    if txt.strip():
                        lines.append(f"[THINKING] {_clip(txt, obs_trunc)}")
            if msg.get("stopReason") in ("error", "aborted"):
                lines.append(
                    f"[ERROR] {_clip(msg.get('errorMessage') or msg.get('stopReason'), 1000)}"
                )
        elif etype == "tool_execution_start":
            args = json.dumps(ev.get("args"), default=str, ensure_ascii=False)
            lines.append(
                f"[ACTION] {ev.get('toolName') or 'tool'}({_clip(args, args_trunc)})"
            )
        elif etype == "tool_execution_end":
            tag = "OBSERVATION ERROR" if ev.get("isError") else "OBSERVATION"
            lines.append(f"[{tag}] {_render_result(ev.get('result'), obs_trunc, args_trunc)}")
        elif etype == "compaction_start":
            lines.append(f"[HARNESS] compaction started ({ev.get('reason') or 'threshold'})")
        elif etype == "auto_retry_start":
            lines.append(
                f"[HARNESS] retry {ev.get('attempt')}/{ev.get('maxAttempts')}: "
                f"{_clip(ev.get('errorMessage'), 300)}"
            )
        elif etype == "auto_retry_end" and ev.get("success") is False:
            lines.append(f"[ERROR] {_clip(ev.get('finalError') or 'retry failed', 1000)}")
        elif etype == "extension_error":
            lines.append(
                f"[ERROR] extension {ev.get('event')}: {_clip(ev.get('error'), 1000)}"
            )
        elif etype == "agent_settled" and ev.get("aborted"):
            lines.append("[HARNESS] run aborted")
    rendered = "\n".join(lines).strip()
    if not rendered:
        return "(no parseable events in trajectory)"
    if len(rendered) > max_chars:
        dropped = len(rendered) - max_chars
        rendered = rendered[:max_chars] + "\n" + _TRUNC_FMT.format(n=dropped)
    return rendered
