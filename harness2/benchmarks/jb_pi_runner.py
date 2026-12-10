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

"""JobBench Pi launcher: the OpenCode runner's staging and artifacts, with the installed Pi.

The artifact contract is jb_opencode_runner.py's, so the adapter's trajectory, liveness and
extraction code is shared: a pristine task_folder/ and an empty output/ under
/tmp/hevo_ws/, the same PROMPT, deliverables moved to model_output/<label>/, one stdout JSONL
per attempt under model_traj/<label>/, stderr and log lines under .harness2-logs/. Pi's
harness install is the staged agent dir, so nothing is rendered into the workspace.

Runs in the adapter's process: each attempt gets the per-task timeout as a SIGKILL of Pi's
whole process group, and a non-zero exit closes the trajectory with a note of its own.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
from collections.abc import Mapping
from pathlib import Path

from ..substrate.pi import PiSubstrate
from . import jb_opencode_runner as oc

MAX_RETRIES = 2  # upstream's MAX_RETRIES: one more attempt after a rollout that delivered nothing
_TIMEOUT_CODE = 124  # the status GNU timeout reports for a time limit, as the OpenCode runner sees it
SESSION_DIR = ".pi-sessions"  # inside the workspace: Pi's session file leaves with it


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL Pi's process group: the agent and whatever its bash tool left running."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _attempt(
    substrate: PiSubstrate,
    agent_dir: Path,
    env: Mapping[str, str],
    workspace: Path,
    traj_file: Path,
    log_file: Path,
    timeout: int,
) -> int:
    """Run Pi once: its JSON event stream lands in traj_file verbatim, the rest in the log."""
    prompt = oc.PROMPT.format(
        task_folder=workspace / "task_folder",
        output_dir=workspace / "output",
        workspace=workspace,
    )
    argv = substrate.argv(prompt, workspace, agent_dir, workspace / SESSION_DIR)
    with traj_file.open("w", encoding="utf-8") as out, log_file.open("a", encoding="utf-8") as err:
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
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return _TIMEOUT_CODE
        except BaseException:  # the adapter is going down: do not leave a paid rollout running
            _kill_group(proc)
            raise
    _kill_group(proc)
    return proc.returncode


def _note_exit(traj_file: Path, log_file: Path, code: int, *, limit: str, kept: bool) -> None:
    """Close the trajectory when Pi did not exit cleanly, in Pi's own errored-turn shape: an
    assistant message with stopReason "error", which the Pi renderer shows as [ERROR]."""
    if code == 0:
        return
    message = oc._exit_message(code, limit=limit, kept=kept)
    event = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [],
            "stopReason": "error",
            "errorMessage": message,
        },
    }
    with traj_file.open("a", encoding="utf-8") as fh:
        fh.write("\n" + json.dumps(event) + "\n")
    oc._log(log_file, f"[{oc._hms()}] EXIT {code}: {message}")


def run_one(
    *,
    task_id: str,
    label: str,
    tasks_base: Path,
    substrate: PiSubstrate,
    agent_dir: Path,
    env: Mapping[str, str],
    timeout: int,
    max_retries: int = MAX_RETRIES,
) -> bool:
    """Roll one task under Pi. True only when deliverables landed in model_output/<label>/:
    a rollout that dies on auth still writes a trajectory, so False is what makes the adapter
    refuse to mark an output-less attempt complete."""
    task_parent = Path(tasks_base) / task_id
    task_dir = task_parent / "task_folder"
    task_name = task_id.replace("/", "_")
    final_output_dir = task_parent / "model_output" / label
    traj_dir = task_parent / oc.TRAJ_DIR_NAME / label
    log_file = Path(tasks_base) / ".harness2-logs" / f"hevo_{task_name}_{label}_{oc._stamp()}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not task_dir.is_dir():
        oc._log(log_file, f"[ERROR] no task_folder: {task_dir}")
        return False
    traj_dir.mkdir(parents=True, exist_ok=True)

    oc.TEMP_BASE.mkdir(parents=True, exist_ok=True)
    workspace = oc.TEMP_BASE / f"{task_name}_{label}_{os.getpid()}"
    output_dir = workspace / "output"
    shutil.rmtree(workspace, ignore_errors=True)
    oc._reset_task(task_dir, workspace)

    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            oc._reset_task(task_dir, workspace)
        traj_file = traj_dir / f"{task_name}_{label}_attempt{attempt}_{oc._stamp()}.jsonl"
        oc._log(
            log_file, f"[{oc._hms()}] run {task_id} ({label}) attempt {attempt} -> {traj_file}"
        )
        code = _attempt(substrate, agent_dir, env, workspace, traj_file, log_file, timeout)
        _note_exit(traj_file, log_file, code, limit=str(timeout), kept=oc._nonempty(output_dir))
        if oc._nonempty(output_dir):
            break

    delivered = oc._nonempty(output_dir)
    if delivered:
        final_output_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(output_dir.iterdir()):
            if not item.name.startswith("."):
                shutil.move(str(item), str(final_output_dir / item.name))
        oc._log(log_file, f"[{oc._hms()}] output -> {final_output_dir}")
    else:
        oc._log(log_file, f"[{oc._hms()}] NO OUTPUT for {task_id} ({label})")
    shutil.rmtree(workspace, ignore_errors=True)
    return delivered and oc._nonempty(final_output_dir)
