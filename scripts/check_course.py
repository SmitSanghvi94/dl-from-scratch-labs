#!/usr/bin/env python
"""Course-wide structural checker.

Run after any curriculum or notebook edit:

    uv run python scripts/check_course.py          # full check
    uv run python scripts/check_course.py --brief  # one line per failure

Checks:
  1. Every task is present, has a valid status and its owned notebook exists.
  2. Every owned notebook is fully executed (no unexecuted code cells, no error
     outputs, right kernel), has a non-trivial size and no stub markers.
  3. Every relative markdown link resolves to a file on disk.
  4. No notebook references the removed M0 PyTorch-fundamentals module.
  5. Gap-API ownership is single-owner, referenced APIs all have owners, and no
     task references an API it owns itself.  Dependency edges resolve.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[1]
ITEMS = REPO / "tasks" / "items"
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
M0_PATTERNS = [
    re.compile(r"part0_pytorch_foundations"),
    re.compile(r"\bp0_0\d"),
    re.compile(r"\bM0\.\d"),
    re.compile(r"\bM0\b"),
    re.compile(r"Part\s+0\b"),
    re.compile(r"\bP0\.\d"),
    re.compile(r"lesson\s+0\.\d", re.IGNORECASE),
]
STUB_MARKERS = ("TODO", "FIXME", "raise NotImplementedError", "YOUR CODE HERE")


def load_tasks() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ITEMS.glob("*.json"))]


def relative_link(owner_path: str, notebook_path: str) -> str:
    from os.path import relpath

    return relpath(owner_path, start=str(Path(notebook_path).parent)).replace("\\", "/")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()

    problems: list[str] = []
    warnings: list[str] = []
    tasks = load_tasks()
    by_id = {t["id"]: t for t in tasks}

    # 1. tasks and ownership (ownership map first, then reference validation)
    owner: dict[str, str] = {}
    for task in tasks:
        for api in task.get("owned_gap_apis", []):
            if api in owner:
                problems.append(f"gap API {api!r} owned by both {owner[api]} and {task['id']}")
            owner[api] = task["id"]
    for task in tasks:
        if task.get("status") != "done":
            problems.append(f"task {task['id']}: status {task.get('status')} != done")
        for dep in task.get("depends_on", []):
            if dep not in by_id:
                problems.append(f"task {task['id']}: dangling dependency {dep}")
        for api in task.get("referenced_gap_apis", []):
            if api not in owner:
                problems.append(f"task {task['id']}: referenced API {api!r} has no owner")
            elif owner[api] == task["id"]:
                problems.append(f"task {task['id']}: references its own API {api!r}")

    if (REPO / "part0_pytorch_foundations").exists():
        problems.append("part0_pytorch_foundations/ still exists")
    if any(t.get("module") == "M0" for t in tasks):
        problems.append("an M0 task still exists")

    # 2-4. notebooks
    notebooks: list[Path] = []
    for task in tasks:
        for rel in task.get("owned_files", []):
            if not rel.endswith(".ipynb"):
                continue
            path = REPO / rel
            notebooks.append(path)
            if not path.exists():
                problems.append(f"{task['id']}: missing notebook {rel}")
                continue
            nb = nbformat.read(path, as_version=4)
            kernel = nb.metadata.get("kernelspec", {}).get("name")
            code = [c for c in nb.cells if c.cell_type == "code"]
            if kernel != "llm-reasoning-lab":
                problems.append(f"{rel}: kernel is {kernel!r}")
            if not code:
                problems.append(f"{rel}: no code cells")
            for i, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                if cell.get("execution_count") is None:
                    problems.append(f"{rel}: cell {i} is not executed")
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        problems.append(f"{rel}: cell {i} has an error output")
                if any(marker in "".join(cell.get("source", [])) for marker in STUB_MARKERS):
                    problems.append(f"{rel}: cell {i} has a stub marker")
            if path.stat().st_size < 15000:
                problems.append(f"{rel}: suspiciously small ({path.stat().st_size} bytes)")

            # Check human-readable notebook content only. Scanning raw ipynb text
            # would false-positive on random "M0" substrings inside base64 PNGs.
            text_parts = [
                "".join(cell.get("source", [])) for cell in nb.cells
            ]
            for cell in nb.cells:
                for out in cell.get("outputs", []):
                    if "text" in out:
                        text_parts.append("".join(out["text"]))
                    data = out.get("data", {})
                    if "text/plain" in data:
                        text_parts.append("".join(data["text/plain"]))
            text = "\n".join(text_parts)
            for pattern in M0_PATTERNS:
                hit = pattern.search(text)
                if hit:
                    problems.append(f"{rel}: still mentions {hit.group(0)!r}")
            for cell in nb.cells:
                if cell.cell_type != "markdown":
                    continue
                for target in LINK_RE.findall("".join(cell.get("source", []))):
                    target = target.strip()
                    if not target or target.startswith(("http://", "https://", "#", "mailto:")):
                        continue
                    target = target.split("#", 1)[0]
                    if not target:
                        continue
                    resolved = (path.parent / target).resolve()
                    if not resolved.exists():
                        problems.append(f"{rel}: broken link {target}")

    # 5. structural parity
    seen = len(notebooks)
    unique = len({p.resolve() for p in notebooks})
    if seen != unique:
        problems.append(f"duplicate notebook ownership: {seen} entries, {unique} unique")

    if args.brief:
        for line in problems:
            print(f"FAIL {line}")
        for line in warnings:
            print(f"WARN {line}")
        print(f"checked {len(tasks)} tasks, {unique} notebooks: {len(problems)} problems")
    else:
        print(f"tasks: {len(tasks)}  notebooks: {unique}")
        print(f"gap APIs: {len(owner)} owned")
        for line in problems:
            print(f"FAIL {line}")
        for line in warnings:
            print(f"WARN {line}")
        print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
