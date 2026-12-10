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

"""Seed a harness from this machine's Pi, run one Propose-Probe-Compose step, print the diff.

`--from-live` copies APPEND_SYSTEM.md, AGENTS.md, agents/*.md and skills/* out of the live
agent dir; credentials never enter the editable tree, they are copied into the staged
agent dir at run time only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..benchmarks.pi_local import PiLocalAdapter
from ..core import library as LIB
from ..core import tree as harness_tree
from ..core.proposer import Proposer
from ..core.schedule import mode_token, run_domain
from ..core.spec import resolve_channel_model
from ..substrate.pi import PI_SURFACE, PI_THINKING, display_path

AGENT_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def live_tree(agent_dir: Path) -> dict[str, str]:
    """The editable c1..c8 tree this machine's Pi already loads; no credentials, no settings."""
    agent_dir = Path(agent_dir)
    out: dict[str, str] = {}
    for src, dest in (
        ("APPEND_SYSTEM.md", "systemprompt.md"),
        ("AGENTS.md", "guardrails.md"),
    ):
        p = agent_dir / src
        if p.is_file():
            out[dest] = p.read_text(encoding="utf-8", errors="replace")
    for md in sorted((agent_dir / "agents").glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="replace")
        if not AGENT_NAME.fullmatch(md.stem):
            continue
        if not re.search(r"^description:\s*\S", text[:600], re.M):
            continue
        out[f"sub_agents/{md.stem}/AGENT.md"] = text
    skills = agent_dir / "skills"
    if skills.is_dir():
        for skill in sorted(skills.iterdir()):
            if not (skill.is_dir() and (skill / "SKILL.md").is_file()):
                continue
            for p in sorted(skill.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(skills.parent).as_posix()
                    out[rel] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _seed(adapter: PiLocalAdapter, args) -> Path:
    """Write the starting editable tree: --base, --from-live, or whatever is already there."""
    harness = adapter.root / "harness"
    if args.base:
        harness_tree.write_tree(
            PI_SURFACE, harness_tree.read_tree(PI_SURFACE, args.base), harness
        )
    elif args.from_live:
        harness_tree.write_tree(PI_SURFACE, live_tree(args.agent_dir), harness)
    elif not harness.is_dir():
        harness_tree.write_tree(PI_SURFACE, {}, harness)
    return harness


def _mode_tokens(mode: str) -> tuple[str, ...]:
    return ("agg", "seq") if mode == "both" else (mode_token(mode),)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="tasks/<domain>/<task>/input/")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--mode", choices=("parallel", "sequential", "both"), default="parallel")
    parser.add_argument("--model", default=None, help="provider/model for both proposer and solver")
    parser.add_argument("--thinking", choices=sorted(PI_THINKING), default="off")
    parser.add_argument("--output", type=Path, default=Path("runs/pi"))
    parser.add_argument("--base", type=Path, help="dir holding a c1..c8 tree to start from")
    parser.add_argument(
        "--from-live",
        action="store_true",
        help="seed the tree from the live Pi agent dir, secrets excluded",
    )
    parser.add_argument("--agent-dir", type=Path, default=Path("~/.pi/agent"))
    parser.add_argument("--pi", default="pi", help="pi binary")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per rollout")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no model calls")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    args.agent_dir = args.agent_dir.expanduser()

    root = args.output.expanduser().resolve()
    adapter = PiLocalAdapter(
        root,
        tasks_root=args.tasks.expanduser().resolve(),
        model=args.model or "",
        thinking=args.thinking,
        pi_bin=args.pi,
        agent_dir=args.agent_dir,
        timeout=args.timeout,
    )
    tasks = adapter.tasks()
    if not tasks:
        parser.error(f"no tasks under {adapter.tasks_root}")
    harness = _seed(adapter, args)
    modes = _mode_tokens(args.mode)
    library_root = root / "library" / f"k{args.k}"

    print(f"harness: {harness}")
    print(f"tasks ({len(tasks)}):")
    for tid in tasks:
        print(f"  {tid}  input={adapter.task_files(tid)}")

    if args.dry_run:
        run_id = f"pi-local-pi-{modes[0]}{args.k}/{tasks[0]}/base-0"
        run_dir = adapter.substrate.runs_root / run_id
        cmd = adapter.substrate.argv(
            adapter.task_prompt(tasks[0]), run_dir / "work", Path("<staged-agent-dir>"), run_dir
        )
        print(f"modes: {', '.join(modes)}  k={args.k}")
        print(f"runs: {adapter.substrate.runs_root}")
        print(f"library: {library_root}")
        print("staged agent dir: <temp>/adapt-pi-agent-dir-* "
              "(APPEND_SYSTEM.md, AGENTS.md, settings.json, skills/, scripts/, extensions/, "
              "agents/, plus auth.json and models.json copied from "
              f"{display_path(args.agent_dir)})")
        print("pi command (first rollout):")
        print("  " + " ".join(_quote(a) for a in cmd))
        return 0

    channel = resolve_channel_model("pi", args.model)
    adapter.substrate.model = channel.model
    adapter.substrate.preflight()
    prop = Proposer(channel)

    domains: dict[str, list[str]] = {}
    for tid in tasks:
        domains.setdefault(adapter.domain_of(tid), []).append(tid)

    results = []
    for domain, ids in domains.items():
        results.append(
            run_domain(
                domain,
                ids,
                args.k,
                adapter=adapter,
                prop=prop,
                runs_root=adapter.spec.runs_root,
                library_root=library_root,
                modes=modes,
            )
        )

    seed = harness_tree.read_tree(PI_SURFACE, harness)
    diffs = {}
    for domain in domains:
        for mode in modes:
            lib = LIB.Library(root=library_root / mode, domain=domain, surface=PI_SURFACE)
            for entry in lib.entries():
                diffs[f"{mode}/{domain}/{entry}"] = harness_tree.diff_summary(
                    PI_SURFACE, seed, lib.tree_of(entry)
                )

    report = root / "pi_self.json"
    report.write_text(
        json.dumps(
            {"harness": str(harness), "tasks": tasks, "runs": results, "diffs": diffs}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    failed = sum(r["failed"] for r in results)
    print(f"rollouts: {sum(r['done'] for r in results)} tasks done, {failed} failed")
    for key, d in diffs.items():
        print(
            f"adopted {key}: +{len(d['added'])} -{len(d['removed'])} "
            f"~{len(d['modified'])} always-on {d['always_on_char_delta']:+d} chars"
        )
        for rel in d["added"]:
            print(f"  + {rel}")
        for rel in d["removed"]:
            print(f"  - {rel}")
        for rel in d["modified"]:
            print(f"  ~ {rel}")
    print(f"library (adopted harnesses): {library_root}")
    print(f"report: {report}")
    return int(failed > 0)


def _quote(arg: str) -> str:
    return "''" if not arg else (f"'{arg}'" if " " in arg else arg)


if __name__ == "__main__":
    raise SystemExit(main())
