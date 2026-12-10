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

"""The JobBench Pi cell, offline: the adapter's contract with a fake pi on PATH."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2 import config
from harness2.benchmarks import jb_opencode_runner as oc_runner
from harness2.benchmarks import jobbench
from harness2.benchmarks.jobbench import PI_BASE_HARNESS, JobBenchAdapter, make_spec
from harness2.cli import _common as C
from harness2.cli import check as check_cli
from harness2.cli import run_sweep
from harness2.core import runmark as RM
from harness2.core import tree as HT
from harness2.core.tree import write_tree
from harness2.preflight import check
from harness2.substrate.pi import PI_INSTALL_MODE, PI_SETTINGS, PI_SURFACE, PiSubstrate

ROOT = Path(__file__).resolve().parents[1]
TASK = "accounting/task1"
RUN_ID = "jb-pi-agg1/accounting__task1/base-0"
LABEL = RUN_ID.replace("/", "__")

# Stands in for "pi -p --mode json": same argv contract, writes its deliverable into
# output/, reports what it was given there, and misbehaves on FAKE_PI.
FAKE_PI = """#!@PY@
import json, os, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1] if name in args else None
agent_dir, session_dir = Path(flag("--agent-dir")), Path(flag("--session-dir"))
ws = Path.cwd()
session_dir.mkdir(parents=True, exist_ok=True)
mode = os.environ["FAKE_PI"]
if mode == "slow":
    child = subprocess.Popen(["sleep", "60"])
    Path(os.environ["FAKE_PI_PIDFILE"]).write_text(str(child.pid))
    (ws / "output" / "memo.md").write_text("draft, then stalled")
    time.sleep(30)
refused = json.dumps({"type": "message_end", "message": {
    "role": "assistant", "stopReason": "error", "errorMessage": "401 from the provider"}})
if mode == "dead" or (mode == "flaky" and not (session_dir / "tried").exists()):
    (session_dir / "tried").write_text("1")
    print(refused)
    sys.exit(1)
memo = "wrote the memo: " + (ws / "task_folder" / "TASK_INSTRUCTIONS.txt").read_text().strip()
(ws / "output" / "memo.md").write_text(memo)
(ws / "output" / "report.json").write_text(json.dumps({
    "argv": sys.argv,
    "cwd": str(ws),
    "workspace": sorted(p.name for p in ws.iterdir()),
    "session_dir": str(session_dir.resolve()),
    "env_names": sorted(os.environ),
    "path_head": os.environ["PATH"].split(":")[0],
    "agent_dir": str(agent_dir),
    "staged": sorted(p.name for p in agent_dir.iterdir()),
    "skills": sorted(p.name for p in (agent_dir / "skills").iterdir())
    if (agent_dir / "skills").is_dir() else [],
    "agents_md": (agent_dir / "AGENTS.md").read_text(),
}))
print(json.dumps({"type": "message_end", "message": {
    "role": "assistant", "stopReason": "stop",
    "content": [{"type": "text", "text": "wrote the memo"}],
    "usage": {"cost": {"total": 0.01}}}}))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class PiJobbenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        pi = bin_dir / "pi"
        pi.write_text(FAKE_PI.replace("@PY@", sys.executable))
        pi.chmod(0o755)
        self.live = self.root / "live"
        self.live.mkdir()
        (self.live / "auth.json").write_text("{}")
        repo = self.root / "jb_repo"
        folder = repo / "dataset" / "main" / TASK / "task_folder"
        folder.mkdir(parents=True)
        (folder / "TASK_INSTRUCTIONS.txt").write_text("Write memo.md.\n")
        (folder / "ledger.xlsx").write_text("not a real workbook")
        (repo / "eval").mkdir()
        (repo / "eval" / "judge.py").write_text("# stub\n")
        judge_python = self.root / "venv" / "bin" / "python"
        judge_python.parent.mkdir(parents=True)
        judge_python.write_text("#!/bin/sh\nexit 0\n")
        judge_python.chmod(0o755)
        self.store = self.root / "store"
        self.hevo_ws = self.root / "hevo_ws"
        self.hevo_ws.mkdir()
        self.pidfile = self.root / "child.pid"

        self._use(
            patch.dict(
                os.environ,
                {
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "HOME": str(self.root / "home"),
                    "PI_CODING_AGENT_DIR": str(self.live),
                    "FAKE_PI_PIDFILE": str(self.pidfile),
                    "HARNESS2_JUDGE_API_KEY": "secret-judge",
                    "GITHUB_TOKEN": "dummy-github-token",
                },
            )
        )
        self._use(patch("harness2.config.jb_repo", return_value=repo))
        self._use(patch.object(config, "JB_JUDGE_PYTHON", judge_python))
        self._use(patch.object(config, "SOLVER_MODEL_OC", "deepseek/deepseek-flash"))
        self._use(patch.object(oc_runner, "TEMP_BASE", self.hevo_ws))

    def _use(self, patcher):
        """Start a patcher and stop it at teardown."""
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def _execute(self, adapter, mode, *, harness_dir=None, timeout=60, run_id=RUN_ID):
        with patch.dict(os.environ, {"FAKE_PI": mode}):
            return adapter.execute(TASK, harness_dir, run_id, timeout=timeout)

    def _adapter(self):
        return JobBenchAdapter(substrate="pi", store_root=self.store)

    def test_pi_cell_is_a_spec_a_substrate_and_a_base_tree(self):
        spec = make_spec("pi")
        assert spec.install_mode == PI_INSTALL_MODE
        assert spec.allow_subagents is False
        adapter = self._adapter()
        assert isinstance(adapter.substrate, PiSubstrate)
        assert adapter.substrate._launcher.__func__ is JobBenchAdapter._launch_pi
        assert adapter.timeout == jobbench._DEFAULT_TIMEOUT["pi"] == 2400
        assert adapter.base_harness() == PI_BASE_HARNESS
        assert HT.is_tree(PI_SURFACE, PI_BASE_HARNESS)
        with self.assertRaisesRegex(ValueError, "'oc', 'cx' or 'pi'"):
            make_spec("nope")

    def test_base_tree_stages_a_bare_pi_agent_dir(self):
        adapter = self._adapter()
        base = adapter.base_harness()
        install = adapter.substrate.materialise(base, adapter.spec, {})
        try:
            staged = install.staging_dir
            assert (staged / "APPEND_SYSTEM.md").read_text() == ""
            assert (staged / "AGENTS.md").read_text() == ""
            assert json.loads((staged / "settings.json").read_text()) == PI_SETTINGS
        finally:
            shutil.rmtree(install.staging_dir, ignore_errors=True)
        assets = json.loads((ROOT / "dependencies/ASSETS.json").read_text())
        files = sorted(p for p in base.rglob("*") if p.is_file())
        assert len(files) == 4
        for path in files:
            key = path.relative_to(ROOT).as_posix()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == assets[key], key

    def test_rollout_keeps_the_opencode_artifact_contract(self):
        adapter = self._adapter()
        assert adapter.tasks() == [TASK]
        out = self._execute(adapter, "clean")

        assert out == self.store / TASK / "model_output" / LABEL
        assert (out / "memo.md").read_text() == "wrote the memo: Write memo.md."
        assert adapter.delivered(out) and adapter.artifacts_intact(out)
        assert "[ASSISTANT] wrote the memo" in adapter.trajectory(out, obs_trunc=10_000)
        (traj,) = (self.store / TASK / "model_traj" / LABEL).glob("*.jsonl")
        assert json.loads(traj.read_text())["type"] == "message_end"
        (log,) = (self.store / ".harness2-logs").glob("hevo_accounting_task1_*.log")
        assert "output ->" in log.read_text()
        assert list(self.hevo_ws.iterdir()) == []
        store_input = self.store / TASK / "task_folder" / "ledger.xlsx"
        assert store_input.read_text() == "not a real workbook"
        # Complete and intact: the next call adopts the rollout instead of paying again.
        assert self._execute(adapter, "dead") == out

    def test_harness_reaches_pi_through_the_agent_dir_not_the_workspace(self):
        tree = write_tree(
            PI_SURFACE,
            {
                "guardrails.md": "Never invent a source.\n",
                "skills/grep-first/SKILL.md": "# grep-first\n",
            },
            self.root / "tree",
        )
        out = self._execute(self._adapter(), "clean", harness_dir=tree, run_id=RUN_ID + "x")

        report = json.loads((out / "report.json").read_text())
        assert "Never invent a source." in report["agents_md"]
        assert "grep-first" in report["skills"]
        assert {"APPEND_SYSTEM.md", "AGENTS.md", "settings.json", "auth.json"} <= set(
            report["staged"]
        )
        assert "AGENTS.md" not in report["workspace"]
        assert not Path(report["agent_dir"]).exists()

    def test_launcher_argv_and_env(self):
        out = self._execute(self._adapter(), "clean")
        report = json.loads((out / "report.json").read_text())
        argv = report["argv"]
        assert Path(argv[0]).name == "pi"
        assert argv[1:4] == ["-p", "--mode", "json"]
        assert argv[argv.index("--agent-dir") + 1] == report["agent_dir"]
        assert argv[argv.index("--model") + 1] == "deepseek/deepseek-flash"
        # The prompt hands Pi the staged workspace it was started in (macOS resolves
        # /var to /private/var in cwd, so compare resolved paths).
        task_folder = Path(argv[-1].splitlines()[1])
        assert task_folder.name == "task_folder"
        assert task_folder.parent.resolve() == Path(report["cwd"])
        assert "OUTPUT DIRECTORY" in argv[-1]
        assert report["session_dir"] == str(Path(report["cwd"]) / ".pi-sessions")
        assert report["path_head"] == str(config.JB_JUDGE_PYTHON.parent)
        names = report["env_names"]
        assert not {"HARNESS2_JUDGE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"} & set(names)

    def test_timeout_kills_the_process_group_and_says_so(self):
        started = time.time()
        # 3 s, not 1: the fake must get to write its draft before the limit under load.
        adapter = self._adapter()
        out = self._execute(adapter, "slow", timeout=3)

        assert time.time() - started < 20
        assert (out / "memo.md").read_text() == "draft, then stalled"
        last = adapter.trajectory(out, obs_trunc=10_000).splitlines()[-1]
        assert "stopped at the 3 s time limit (exit 124)" in last
        assert "kept as the deliverable" in last
        pid = int(self.pidfile.read_text())
        for _ in range(50):
            if not _alive(pid):
                break
            time.sleep(0.1)
        assert not _alive(pid)

    def test_a_refused_attempt_is_retried_and_both_trajectories_kept(self):
        out = self._execute(self._adapter(), "flaky")
        assert (out / "memo.md").read_text() == "wrote the memo: Write memo.md."
        adapter = self._adapter()
        first, second = sorted((self.store / TASK / "model_traj" / LABEL).glob("*.jsonl"))
        note = adapter.substrate.read_trajectory(first, obs_trunc=1000, max_chars=10_000)
        assert "[ERROR] 401 from the provider" in note
        assert "exited with status 1" in note and "output directory was empty" in note
        assert "Rollout runner" not in second.read_text()

    def test_no_output_is_left_unmarked_and_rerolled(self):
        adapter = self._adapter()
        with self.assertRaisesRegex(RuntimeError, "trajectory without deliverables"):
            self._execute(adapter, "dead")
        traj_dir = self.store / TASK / "model_traj" / LABEL
        assert len(list(traj_dir.glob("*.jsonl"))) == 2
        assert RM.read_mark(traj_dir) is None
        assert not (self.store / TASK / "model_output" / LABEL).exists()
        assert (self._execute(adapter, "clean") / "memo.md").is_file()

    def test_skill_names_are_refused_before_a_rollout(self):
        bad = {"skills/my_skill/SKILL.md": "# my_skill\n"}
        with self.assertRaisesRegex(ValueError, "skill names"):
            self._adapter().validate_tree(bad)
        JobBenchAdapter(substrate="oc", store_root=self.store).validate_tree(bad)

    def test_preflight_under_pi_demands_no_opencode(self):
        with patch.object(config, "OPENCODE_DIR", self.root / "no-opencode"):
            pi_errors = check(self._adapter())
            oc_errors = check(JobBenchAdapter(substrate="oc", store_root=self.store))
        joined = "\n".join(pi_errors).lower()
        assert "opencode" not in joined and "bun" not in joined
        assert any("OpenCode dependencies missing" in e for e in oc_errors)
        self._adapter().preflight()

    def test_cli_accepts_pi_for_jb_only(self):
        assert "pi" in C.SUBSTRATES
        assert isinstance(C.make_adapter("jb", None, "pi").substrate, PiSubstrate)
        for bench in ("lab", "wb"):
            with self.assertRaisesRegex(ValueError, "jb only"):
                C.make_adapter(bench, None, "pi")
        with self.assertRaisesRegex(ValueError, "unknown substrate"):
            C.make_adapter("jb", None, "nope")
        assert "pi (the installed" in run_sweep._build_parser().format_help()

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = run_sweep.main(["--bench", "lab", "--substrate", "pi", "--dry-run"])
        assert code == 1
        assert err.getvalue().startswith("error: --substrate pi is supported by --bench jb only")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check_cli.main(["--bench", "lab", "--substrate", "pi"])
        assert code == 1
        assert out.getvalue().startswith("FAIL: --substrate pi is supported by --bench jb only")


if __name__ == "__main__":
    unittest.main()
