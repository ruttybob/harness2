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

"""PiLocalAdapter: a local task root solved under the Pi substrate, graded offline.

Layout: `<tasks_root>/<domain>/<task>/{prompt.md,input/,check.sh?,rubric.md?}`. `check.sh`
runs in the rollout's working copy, exit 0 means pass, and it is the whole grade: no network
judge, and its output never reaches the proposer's evidence (scoring happens after selection).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .. import config
from ..core import tree as harness_tree
from ..core.spec import BenchPrompts, BenchSpec, ChannelSpec
from ..substrate.pi import PI_SURFACE, PiSubstrate, check_skill_names

TASK_PROMPT_FALLBACK = "Do the work described by the files in the current directory, then stop."

CHECK_TIMEOUT = 120

WORK_DIR = "work"


class PiLocalAdapter:
    """Local tasks behind the BenchmarkAdapter protocol; every run gets its own working copy."""

    def __init__(
        self,
        root: Path,
        *,
        tasks_root: Path | None = None,
        harness_dir: Path | None = None,
        model: str = "",
        thinking: str = "off",
        pi_bin: str = "pi",
        agent_dir: Path | None = None,
        timeout: int = 1800,
    ):
        self.root = Path(root)
        self.tasks_root = Path(tasks_root) if tasks_root else self.root / "tasks"
        self.timeout = timeout
        channel = ChannelSpec("pi", model or config.SOLVER_MODEL_OC)
        self.substrate = PiSubstrate(
            runs_root=self.root / "runs",
            model=channel.model,
            thinking=thinking,
            pi_bin=pi_bin,
            agent_dir=agent_dir,
        )
        self.spec = BenchSpec(
            name="pi-local",
            runs_root=self.substrate.runs_root,
            install_mode="pi_agent_dir",
            prompts=BenchPrompts(work="carry a local task from its prompt.md to the files it asks for"),
            channels={"proposer": channel, "selector": channel, "solver": channel},
            allow_subagents=False,
        )
        self._base = Path(harness_dir) if harness_dir else self.root / "base_harness"

    def tasks(self, split: str = "all") -> list[str]:
        if split != "all":
            raise ValueError(f"pi-local has one split ('all'), got {split!r}")
        root = self.tasks_root
        if not root.is_dir():
            return []
        if (root / "input").is_dir():
            return [root.name]
        return sorted(
            f"{domain.name}/{task.name}"
            for domain in sorted(root.iterdir())
            if domain.is_dir()
            for task in sorted(domain.iterdir())
            if (task / "input").is_dir()
        )

    def task_dir(self, task_id: str) -> Path:
        return self.tasks_root if (self.tasks_root / "input").is_dir() else (
            self.tasks_root / harness_tree.normalize_rel(task_id)
        )

    def domain_of(self, task_id: str) -> str:
        if (self.tasks_root / "input").is_dir():
            return self.tasks_root.parent.name
        return str(task_id).split("/", 1)[0]

    def task_prompt(self, task_id: str) -> str:
        prompt = self.task_dir(task_id) / "prompt.md"
        text = prompt.read_text(encoding="utf-8", errors="replace").strip() if prompt.is_file() else ""
        return text or TASK_PROMPT_FALLBACK

    def task_files(self, task_id: str) -> Path | None:
        source = self.task_dir(task_id) / "input"
        return source if source.is_dir() else None

    def base_harness(self) -> Path:
        if not self._base.is_dir():
            harness_tree.write_tree(PI_SURFACE, {}, self._base, stubs=False)
        return self._base

    def validate_tree(self, tree: dict[str, str]) -> None:
        check_skill_names(tree)

    def execute(
        self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None
    ) -> Path:
        source = Path(harness_dir) if harness_dir else self.base_harness()
        install = self.substrate.materialise(
            source,
            self.spec,
            {
                "task_input": str(self.task_dir(task_id) / "input"),
                "task_prompt": self.task_prompt(task_id),
            },
        )
        run_dirs = self.substrate.execute(
            task_id, install, [run_id], timeout or self.timeout
        )
        return run_dirs[0]

    def delivered(self, run_dir: Path) -> bool:
        final = Path(run_dir) / "final.md"
        return final.is_file() and bool(final.read_text(encoding="utf-8", errors="replace").strip())

    def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
        stream = Path(run_dir) / "events.jsonl"
        if not stream.is_file():
            return f"(no trajectory recorded for {Path(run_dir).name})"
        return self.substrate.read_trajectory(stream, obs_trunc=obs_trunc, max_chars=10**9)

    def deliverable_files(self, run_dir: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        final = Path(run_dir) / "final.md"
        if final.is_file():
            text = final.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                out["final.md"] = text
        work = Path(run_dir) / WORK_DIR
        for name in ("answer.md", "answer.txt"):
            p = work / name
            if p.is_file():
                out[name] = p.read_text(encoding="utf-8", errors="replace")
        return out

    def deliverable_text(self, run_dir: Path) -> str:
        return "\n\n".join(self.deliverable_files(run_dir).values())

    def score(self, run_dir: Path, task_id: str) -> dict | None:
        """Run the task's own check.sh in the rollout's working copy; cached per run dir."""
        check = self.task_dir(task_id) / "check.sh"
        if not check.is_file():
            return None
        cache = Path(run_dir) / "check.json"
        if cache.is_file():
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        cwd = Path(run_dir) / WORK_DIR
        try:
            p = subprocess.run(
                ["sh", str(check)],
                cwd=cwd if cwd.is_dir() else Path(run_dir),
                env=config.scrub_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=CHECK_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        passed = p.returncode == 0
        got = {
            "n_passed": int(passed),
            "n_criteria": 1,
            "all_pass": passed,
            "exit_code": p.returncode,
            "output_tail": ((p.stdout or "") + (p.stderr or ""))[-400:],
        }
        cache.write_text(json.dumps(got, indent=2) + "\n", encoding="utf-8")
        return got
