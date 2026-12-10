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

"""The LAB Pi cell, offline: the artifact contract with a fake pi on PATH."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2.benchmarks import lab, lab_pi_runner
from harness2.benchmarks.lab import PI_BASE_BODY, LabAdapter, lab_spec
from harness2.core import tree as HT
from harness2.substrate.pi import PI_INSTALL_MODE, PI_SURFACE, PiSubstrate

TASK = "corporate-ma/review-data-room"
RUN_ID = "lab-pi-agg1/corporate-ma__review-data-room/base-0"

FAKE_PI = """#!@PY@
import json, sys
from pathlib import Path

args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1] if name in args else None
ws = Path.cwd()
(ws / "scripts" / "read_doc.py").read_text()
(ws / "output" / "memo.md").write_text("memo from the record")
print(json.dumps({"type": "tool_execution_start", "toolCallId": "c1",
                  "toolName": "read", "args": {"path": str(ws / "documents" / "lease.pdf")}}))
print(json.dumps({"type": "tool_execution_end", "toolCallId": "c1", "isError": False,
                  "result": "the lease text"}))
print(json.dumps({"type": "message_end", "message": {
    "role": "assistant", "stopReason": "stop",
    "content": [{"type": "text", "text": "wrote memo.md"}],
    "usage": {"input": 1200, "output": 300, "cost": {"total": 0.02}}}}))
"""


class LabPiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        pi = bin_dir / "pi"
        pi.write_text(FAKE_PI.replace("@PY@", sys.executable))
        pi.chmod(0o755)
        live = self.root / "live"
        live.mkdir()
        (live / "auth.json").write_text("{}")

        repo = self.root / "lab_repo"
        task = repo / "tasks" / TASK
        (task / "documents").mkdir(parents=True)
        (task / "documents" / "lease.pdf").write_text("not a real pdf")
        (task / "task.json").write_text(
            json.dumps({"title": "Lease review", "instructions": "Write memo.md.", "criteria": {}})
        )
        (repo / "harness" / "skills" / "read-docs" / "scripts").mkdir(parents=True)
        (repo / "harness" / "skills" / "read-docs" / "scripts" / "read_doc.py").write_text("# prints text\n")
        self.repo = repo
        self.results = self.root / "results"

        self._use(patch.dict(os.environ, {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PI_CODING_AGENT_DIR": str(live),
        }))
        self._use(patch("harness2.config.lab_repo", return_value=repo))
        self._use(patch.object(lab.config, "lab_repo", return_value=repo))
        self._use(patch.object(lab.config, "SOLVER_MODEL_OC", "deepseek/deepseek-flash"))

    def _use(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def _adapter(self):
        adapter = LabAdapter(substrate="pi", timeout=60)
        adapter._results_root = self.results
        return adapter

    def test_pi_cell_is_a_spec_a_substrate_and_a_base_tree(self):
        spec = lab_spec("pi")
        assert spec.install_mode == PI_INSTALL_MODE
        assert spec.allow_subagents is False
        adapter = self._adapter()
        assert isinstance(adapter.substrate, PiSubstrate)
        base = adapter.base_harness()
        assert HT.is_tree(PI_SURFACE, base)
        assert (base / "systemprompt.md").read_text() == PI_BASE_BODY
        assert "output/" in PI_BASE_BODY and "read_doc.py" in PI_BASE_BODY
        with self.assertRaisesRegex(ValueError, "'oc', 'cx' or 'pi'"):
            lab_spec("nope")

    def test_validate_pi_holds_the_two_environment_invariants(self):
        adapter = self._adapter()
        adapter.validate_tree({"systemprompt.md": PI_BASE_BODY})
        with self.assertRaisesRegex(ValueError, "output/"):
            adapter.validate_tree({"systemprompt.md": "Read documents and write deliverables."})
        with self.assertRaisesRegex(ValueError, "read_doc.py"):
            adapter.validate_tree({"systemprompt.md": "Deliverables go to output/x.md."})

    def test_run_one_writes_the_artifacts_the_judge_reads(self):
        staged = self.root / "agent_dir"
        HT.write_tree(PI_SURFACE, {"systemprompt.md": PI_BASE_BODY}, staged, stubs=False)
        substrate = PiSubstrate(runs_root=self.results, model="deepseek/deepseek-flash")
        run_dir = lab_pi_runner.run_one(
            task_id=TASK,
            run_id=RUN_ID,
            results_root=self.results,
            lab_repo=self.repo,
            substrate=substrate,
            agent_dir=staged,
            env=substrate.env(),
            timeout=60,
        )
        assert (run_dir / "output" / "memo.md").read_text() == "memo from the record"
        assert (run_dir / "workspace" / "output" / "memo.md").is_file()
        assert (run_dir / "workspace" / "scripts" / "read_doc.py").is_file()
        assert not os.access(run_dir / "workspace" / "documents" / "lease.pdf", os.W_OK)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        assert metrics["runner"] == "pi"
        assert metrics["exit_code"] == 0 and metrics["finished_cleanly"] is True
        assert metrics["turn_count"] == 1
        assert metrics["input_tokens"] == 1200 and metrics["output_tokens"] == 300
        assert metrics["tool_calls"] == 1
        assert metrics["documents_read"] == 1 and metrics["total_documents"] == 1
        config = json.loads((run_dir / "config.json").read_text())
        assert config["runner"] == "pi" and config["runtime_scripts"] == ["read_doc.py"]
        records = [json.loads(x) for x in (run_dir / "transcript.jsonl").read_text().splitlines()]
        assert [r["role"] for r in records] == ["assistant", "tool"]
        assert records[1]["tool"] == "read"

        adapter = self._adapter()
        adapter.substrate = substrate
        text = adapter.trajectory(run_dir, obs_trunc=1000)
        assert "[ACTION] read(" in text and "[ASSISTANT] wrote memo.md" in text
        assert adapter.delivered(run_dir) is True
