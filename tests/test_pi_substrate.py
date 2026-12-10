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

"""Offline tests for the Pi substrate: tree -> agent dir, trajectory, skill names, one rollout."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness2.benchmarks.pi_local import PiLocalAdapter
from harness2.core import tree as harness_tree
from harness2.core.spec import CHANNELS, resolve_channel_model
from harness2.substrate.pi import (
    PI_SETTINGS,
    PI_SURFACE,
    PiSubstrate,
    check_skill_names,
    compose_agents_md,
    compose_append_system,
    final_message,
    fold_stream,
    render_events,
)

FIXTURE = Path(__file__).parent / "fixtures" / "pi_session.jsonl"

SPEC_MODE = SimpleNamespace(install_mode="pi_agent_dir")

SKILL = """---
name: {name}
description: Use when the work needs {name}.
---

# {name}
"""

SUBAGENT = """---
name: reader
description: Reads the sources and reports what they say.
---

Read the sources.
"""

EXTENSION = "export default function guard(pi) { return { name: 'guard' }; }\n"
SCRIPT = "print('helpers')\n"


def make_tree(d: Path) -> Path:
    files = {
        "systemprompt.md": "You are a careful worker.\n",
        "tool_descriptions/tool_guidance.md": "Run scripts with python3.\n",
        "guardrails.md": "Never invent a source.\n",
        "LongTermMEMORY.md": "The ledger has a sign convention.\n",
        "skills/grep-first/SKILL.md": SKILL.format(name="grep-first"),
        "scripts/collect.py": SCRIPT,
        "extensions/guard.ts": EXTENSION,
    }
    return harness_tree.write_tree(PI_SURFACE, files, d)


def make_substrate(tmp_path: Path, live: Path | None = None) -> PiSubstrate:
    return PiSubstrate(
        runs_root=tmp_path / "runs",
        model="deepseek/deepseek-flash",
        agent_dir=live if live else tmp_path / "live",
    )


def test_tree_maps_to_a_staged_agent_dir(tmp_path):
    src = make_tree(tmp_path / "tree")
    live = tmp_path / "live"
    live.mkdir()
    (live / "auth.json").write_text('{"providers":{}}')
    (live / "models.json").write_text('{"providers":{}}')

    install = make_substrate(tmp_path, live).materialise(src, SPEC_MODE, {})
    staged = install.staging_dir

    assert install.extras["install_mode"] == "pi_agent_dir"
    assert (staged / "APPEND_SYSTEM.md").read_text() == compose_append_system(src)
    assert (staged / "AGENTS.md").read_text() == compose_agents_md(src)
    assert json.loads((staged / "settings.json").read_text()) == PI_SETTINGS
    assert (staged / "skills" / "grep-first" / "SKILL.md").is_file()
    assert (staged / "scripts" / "collect.py").read_text() == SCRIPT
    assert (staged / "extensions" / "guard.ts").read_text() == EXTENSION
    assert (staged / "auth.json").read_text() == '{"providers":{}}'
    assert (staged / "models.json").is_file()
    assert not (staged / "systemprompt.md").exists()
    assert not (staged / "guardrails.md").exists()
    assert not (staged / "sub_agents").exists()


def test_always_on_text_is_concatenated_under_its_headings(tmp_path):
    src = make_tree(tmp_path / "tree")
    system = compose_append_system(src)
    agents = compose_agents_md(src)

    assert system.index("You are a careful worker.") < system.index("## Tool guidance")
    assert system.index("## Tool guidance") < system.index("Run scripts with python3.")
    assert agents.index("Never invent a source.") < agents.index("## Long-term memory")
    assert agents.index("## Long-term memory") < agents.index("sign convention")

    bare = harness_tree.write_tree(
        PI_SURFACE, {"systemprompt.md": "Only the prompt.\n"}, tmp_path / "bare"
    )
    assert compose_append_system(bare) == "Only the prompt.\n"
    assert compose_agents_md(bare) == ""


def test_missing_live_credentials_do_not_break_staging(tmp_path):
    src = make_tree(tmp_path / "tree")
    install = make_substrate(tmp_path).materialise(src, SPEC_MODE, {})
    staged = install.staging_dir
    assert not (staged / "auth.json").exists()
    assert not (staged / "models.json").exists()


def test_wrong_install_mode_and_non_tree_are_rejected(tmp_path):
    src = make_tree(tmp_path / "tree")
    with pytest.raises(ValueError, match="pi_agent_dir"):
        make_substrate(tmp_path).materialise(
            src, SimpleNamespace(install_mode="codex_root"), {}
        )
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="not a Pi harness tree"):
        make_substrate(tmp_path).materialise(empty, SPEC_MODE, {})


def test_skill_names_follow_pis_rule(tmp_path):
    bad = {"skills/my_skill/SKILL.md": SKILL.format(name="my_skill")}
    with pytest.raises(ValueError, match="skill names"):
        check_skill_names(bad)
    check_skill_names({"skills/grep-first/SKILL.md": SKILL.format(name="grep-first")})

    src = harness_tree.write_tree(PI_SURFACE, bad, tmp_path / "bad-tree")
    with pytest.raises(ValueError, match="skill names"):
        make_substrate(tmp_path).materialise(src, SPEC_MODE, {})


def test_trajectory_renders_the_shared_grammar():
    rendered = render_events(FIXTURE, obs_trunc=2000, max_chars=10**9, args_trunc=200)

    assert '[ACTION] bash({"command": "ls -la"})' in rendered
    assert "[OBSERVATION] . .. answer.md" in rendered
    assert "[THINKING] The task wants a listing first." in rendered
    assert rendered.count("[ASSISTANT]") == 2
    assert rendered.splitlines()[-1] == "[ASSISTANT] Done: answer.md is written."
    assert "[ERROR]" not in rendered
    assert "I will inspect the directory." in rendered

    clipped = render_events(FIXTURE, obs_trunc=8, max_chars=80, args_trunc=200)
    assert "render truncation" in clipped
    assert len(clipped) < 400


def test_fold_stream_and_final_message():
    raw = FIXTURE.read_text(encoding="utf-8")
    text, cost, err = fold_stream(raw)
    assert text == "I will inspect the directory.\n\nDone: answer.md is written."
    assert cost == pytest.approx(0.002)
    assert err == ""
    assert final_message(FIXTURE) == "Done: answer.md is written."

    broken = (
        '{"type":"extension_error","event":"tool_call","error":"boom"}\n'
        '{"type":"agent_settled","aborted":true}\n'
    )
    text, _cost, err = fold_stream(broken)
    assert text == ""
    assert "boom" in err and "aborted" in err


def test_prompt_packs_resolve_for_pi():
    from harness2.core import prompts

    st = prompts._st(PI_SURFACE)
    assert "extensions/<name>.ts" in st.surface_md
    assert "APPEND_SYSTEM.md" in st.tts_surface
    assert "extensions/<name>.ts" in st.inv


def test_pi_surface_promises_no_c5():
    """Pi reaches a sub-agent through a package, not a staged agent file (checked live 2026-12-10)."""
    from harness2.core import prompts

    st = prompts._st(PI_SURFACE)
    for text in (st.surface_md, st.tts_surface, st.inv):
        assert "sub_agents/<name>/AGENT.md" not in text
        assert "sub_agents/*/AGENT.md" not in text
    assert "refused here" in st.surface_md


def test_pi_channel_is_wired():
    assert "pi" in CHANNELS
    channel = resolve_channel_model("pi", "deepseek/deepseek-flash")
    assert (channel.kind, channel.model) == ("pi", "deepseek/deepseek-flash")
    with pytest.raises(ValueError, match="provider-prefixed"):
        resolve_channel_model("pi", "deepseek-flash")


FAKE_PI = """#!/bin/sh
printf '%s\\n' '{"type":"message_end","message":{"role":"assistant","stopReason":"stop","content":[{"type":"text","text":"wrote the answer"}],"usage":{"cost":{"total":0.01}}}}'
echo "answer body" > answer.md
exit 0
"""


def make_task(root: Path, name: str, check: str) -> Path:
    task = root / "docs" / name
    (task / "input").mkdir(parents=True)
    (task / "input" / "source.txt").write_text("material\n", encoding="utf-8")
    (task / "prompt.md").write_text("Write answer.md.\n", encoding="utf-8")
    (task / "check.sh").write_text(check, encoding="utf-8")
    return task


def make_adapter(tmp_path: Path) -> PiLocalAdapter:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    pi = bin_dir / "pi"
    pi.write_text(FAKE_PI, encoding="utf-8")
    pi.chmod(0o755)
    live = tmp_path / "live"
    live.mkdir(exist_ok=True)
    (live / "auth.json").write_text("{}", encoding="utf-8")
    return PiLocalAdapter(
        tmp_path / "root",
        tasks_root=tmp_path / "tasks",
        model="deepseek/deepseek-flash",
        pi_bin=str(pi),
        agent_dir=live,
    )


def test_one_rollout_writes_its_artifacts_and_grades(tmp_path):
    make_task(tmp_path / "tasks", "write-answer", "test -s answer.md\n")
    adapter = make_adapter(tmp_path)
    assert adapter.tasks() == ["docs/write-answer"]
    assert adapter.domain_of("docs/write-answer") == "docs"

    run_dir = adapter.execute(
        "docs/write-answer", None, "pi-local-pi-agg1/docs__write-answer/base-0"
    )

    assert run_dir.name == "base-0"
    assert (run_dir / "work" / "answer.md").read_text().strip() == "answer body"
    assert (run_dir / "work" / "source.txt").is_file()
    assert (run_dir / "final.md").read_text() == "wrote the answer"
    assert json.loads((run_dir / "exit.json").read_text())["exit_code"] == 0
    assert "[ASSISTANT] wrote the answer" in adapter.trajectory(run_dir, obs_trunc=10_000)
    assert adapter.delivered(run_dir) is True
    assert list(adapter.deliverable_files(run_dir)) == ["final.md", "answer.md"]

    grade = adapter.score(run_dir, "docs/write-answer")
    assert grade["n_passed"] == 1 and grade["all_pass"] is True
    assert adapter.score(run_dir, "docs/write-answer") == grade


def test_failing_check_is_a_zero_not_a_judge_failure(tmp_path):
    make_task(tmp_path / "tasks", "other-task", "test -s missing.md\n")
    adapter = make_adapter(tmp_path)
    run_dir = adapter.execute("docs/other-task", None, "pi-local-pi-agg1/docs__other-task/base-0")
    grade = adapter.score(run_dir, "docs/other-task")
    assert grade["n_passed"] == 0 and grade["all_pass"] is False
