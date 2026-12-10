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

"""LAB Pi cell: the OpenCode runner's artifacts, with the installed Pi.

The artifact contract is run_opencode.py's -- results/<run_id>/{config.json,
transcript.jsonl, metrics.json, output/}, documents read-only under workspace/documents,
deliverables copied to output/ -- so run_eval, the adapter's trajectory reader and its
deliverable extraction are shared. What differs is the install and the loop: Pi takes its
harness as a staged --agent-dir (nothing is rendered into the workspace) and owns the loop.

Runs in the adapter's process: the per-task timeout is a SIGKILL of Pi's process group.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ..substrate.pi import PiSubstrate, _parse_lines

SESSION_NAME = "pi_session.jsonl"
VENDORED_SCRIPTS = Path(__file__).resolve().parents[2] / "third_party" / "lab_runner" / "opencode" / "scripts"
ASSIGNMENT = (
    "=== WORKSPACE ===\n{workspace}\n\n"
    "=== DOCUMENTS (read-only) ===\n{docs}\n\n"
    "=== OUTPUT DIRECTORY (deliverables go here) ===\n{out}\n\n"
    "=== ASSIGNMENT ===\n{instructions}"
)
_DOC_DIRS = ("documents", "docs", "files", "inputs")
_TIMEOUT_CODE = 124


def task_dir(lab_repo: Path, task_id: str) -> Path:
    return Path(lab_repo) / "tasks" / task_id


def documents_dir(lab_repo: Path, task_id: str) -> Path:
    """The task's document set; upstream layout first, then the variants a task may use."""
    base = task_dir(lab_repo, task_id)
    for name in _DOC_DIRS:
        d = base / name
        if d.is_dir():
            return d
    raise FileNotFoundError(f"no documents directory under {base} (looked for {_DOC_DIRS})")


def load_instructions(lab_repo: Path, task_id: str) -> str:
    p = task_dir(lab_repo, task_id) / "task.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    text = str(data.get("instructions") or "").strip()
    if not text:
        raise ValueError(f"{p} has no instructions")
    return text


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL Pi's process group: the agent and whatever its bash tool left running."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _summary(raw: str) -> dict:
    """Fold the JSONL stream into the fields transcript.jsonl and metrics.json need."""
    events = _parse_lines(raw)
    texts: list[str] = []
    calls: list[dict] = []
    pending: dict = {}
    steps = 0
    inp = out = reasoning = 0
    cost = 0.0
    error = ""
    for ev in events:
        etype = ev.get("type")
        if etype == "message_end":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            if msg.get("role") != "assistant":
                continue
            steps += 1
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            inp += int(usage.get("input") or 0)
            out += int(usage.get("output") or 0)
            reasoning += int(usage.get("reasoning") or usage.get("reasoningTokens") or 0)
            # Only the LAST turn decides: a model error that a retry recovered from is not a
            # failed rollout, and a stream that stops on one is.
            error = (
                msg.get("errorMessage") or "the model call failed"
                if msg.get("stopReason") == "error"
                else ""
            )
            money = usage.get("cost") if isinstance(usage.get("cost"), dict) else {}
            total = money.get("total")
            cost += float(total) if isinstance(total, (int, float)) else 0.0
            content = msg.get("content")
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "text":
                    txt = block.get("text")
                    if isinstance(txt, str) and txt.strip():
                        texts.append(txt)
        elif etype == "tool_execution_start":
            pending[ev.get("toolCallId") or ""] = {
                "role": "tool",
                "tool": ev.get("toolName") or "tool",
                "input": ev.get("args") or {},
                "output": "",
                "status": "completed",
            }
        elif etype == "tool_execution_end":
            rec = pending.pop(ev.get("toolCallId") or "", None) or {
                "role": "tool", "tool": ev.get("toolName") or "tool", "input": {},
                "output": "", "status": "completed",
            }
            rec["output"] = json.dumps(ev.get("result"), default=str)[:8000]
            if ev.get("isError"):
                rec["status"] = "error"
            calls.append(rec)
    calls.extend(pending.values())
    return {
        "steps": steps,
        "input_tokens": inp,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "cost": cost,
        "tool_calls": calls,
        "final_text": texts[-1] if texts else "",
        "error": error,
    }


def _doc_coverage(calls: list[dict], documents: Path) -> tuple[int, int]:
    """(documents_read, total_documents): a filename stem seen anywhere in a tool call."""
    all_docs = [p for p in Path(documents).rglob("*") if p.is_file()]
    stems = {p.stem: p.name for p in all_docs}
    seen: set[str] = set()
    for call in calls:
        blob = json.dumps(call.get("input") or {}, default=str) + str(call.get("output") or "")
        for stem, name in stems.items():
            if stem in blob:
                seen.add(name)
    return len(seen), len(all_docs)


def _write_transcript(calls: list[dict], raw: str, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for ev in _parse_lines(raw):
            if ev.get("type") != "message_end":
                continue
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                    f.write(json.dumps({"role": "assistant", "text": block["text"]}) + "\n")
        for call in calls:
            f.write(json.dumps(call) + "\n")


def runtime_scripts(lab_repo: Path, workspace: Path) -> list[str]:
    """Copy the LAB runtime scripts into the workspace, so scripts/read_doc.py resolves.

    The prompt's rule is a RELATIVE path, and a rollout's cwd is the workspace; the staged
    agent dir holds its own scripts, which that rule would never reach.
    """
    dst = Path(workspace) / "scripts"
    dst.mkdir(parents=True, exist_ok=True)
    sources = [VENDORED_SCRIPTS / "read_doc.py"]
    sources += sorted((Path(lab_repo) / "harness" / "skills").glob("*/scripts/*.py"))
    names = []
    for p in sources:
        if p.is_file():
            shutil.copy2(p, dst / p.name)
            if p.name not in names:
                names.append(p.name)
    return names


def run_one(
    *,
    task_id: str,
    run_id: str,
    results_root: Path,
    lab_repo: Path,
    substrate: PiSubstrate,
    agent_dir: Path,
    env: dict,
    timeout: int,
    skill_mode: str = "native",
) -> Path:
    """One LAB rollout on Pi; returns its run directory. Artifacts are written in place."""
    results_dir = Path(results_root) / run_id
    workspace = results_dir / "workspace"
    output_dir = workspace / "output"
    docs_dest = workspace / "documents"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if docs_dest.exists():
        shutil.rmtree(docs_dest)
    shutil.copytree(documents_dir(lab_repo, task_id), docs_dest)
    for p in docs_dest.rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    scripts = runtime_scripts(lab_repo, workspace)

    prompt = ASSIGNMENT.format(
        workspace=workspace,
        docs=docs_dest,
        out=output_dir,
        instructions=load_instructions(lab_repo, task_id),
    )
    session_path = results_dir / SESSION_NAME
    log_path = results_dir / "pi_stderr.log"
    config = {
        "runner": "pi",
        "model": substrate.model,
        "task": task_id,
        "run_id": run_id,
        "max_turns": None,
        "thinking": substrate.thinking,
        "skills": skill_mode,
        "agent_dir": str(agent_dir),
        "runtime_scripts": scripts,
        "tools_allowed": "pi-default",
        "harness_components": _inventory(agent_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (results_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    argv = substrate.argv(prompt, workspace, Path(agent_dir), results_dir / ".pi-sessions")
    t0 = time.time()
    with session_path.open("w", encoding="utf-8") as out, log_path.open("a", encoding="utf-8") as err:
        proc = subprocess.Popen(
            argv,
            cwd=str(workspace),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            rc = _TIMEOUT_CODE
        except BaseException:
            _kill_group(proc)
            raise
    _kill_group(proc)
    wall = time.time() - t0

    raw = session_path.read_text(encoding="utf-8", errors="replace")
    summary = _summary(raw)
    graded = results_dir / "output"
    graded.mkdir(parents=True, exist_ok=True)
    for src in output_dir.rglob("*"):
        if src.is_file():
            dest = graded / src.relative_to(output_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    _write_transcript(summary["tool_calls"], raw, results_dir / "transcript.jsonl")
    read, total = _doc_coverage(summary["tool_calls"], docs_dest)
    metrics = {
        "runner": "pi",
        "model": substrate.model,
        "task": task_id,
        "run_id": run_id,
        "turn_count": summary["steps"],
        "input_tokens": summary["input_tokens"],
        "output_tokens": summary["output_tokens"],
        "reasoning_tokens": summary["reasoning_tokens"],
        "total_tokens": summary["input_tokens"] + summary["output_tokens"],
        "wall_clock_seconds": round(wall, 1),
        "cost_usd": round(summary["cost"], 4),
        "finished_cleanly": rc == 0 and not summary["error"],
        "exit_code": rc,
        "tool_calls": len(summary["tool_calls"]),
        "documents_read": read,
        "total_documents": total,
        "harness_components": config["harness_components"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return results_dir


def _inventory(agent_dir: Path) -> dict:
    """What the staged agent dir actually carried, for the run artifacts."""
    d = Path(agent_dir)
    skills = sorted(p.name for p in (d / "skills").glob("*/SKILL.md"))
    scripts = sorted(p.name for p in (d / "scripts").glob("*") if p.name != "README.md")
    body = ""
    for name in ("APPEND_SYSTEM.md", "AGENTS.md"):
        p = d / name
        if p.is_file():
            body += p.read_text(encoding="utf-8", errors="replace")
    return {
        "mode": "staged",
        "always_on_chars": len(body),
        "base_skills": [],
        "harness_skills": skills,
        "subagents": [],
        "scripts": scripts,
        "plugins": sorted(p.name for p in (d / "extensions").glob("*") if p.is_file()),
        "plugin_tools": [],
    }
