#!/usr/bin/env python
"""Cross-platform, atomically locked task queue for the multi-agent build.

Every mutation takes an exclusive ``tasks/.lock`` file, re-reads the queue, applies
one change, and writes each task JSON atomically.  That makes the queue safe when
several Author/QA/Integrator/Debugger processes run at the same time, on Windows
or POSIX, without a database.

Commands
--------
    uv run python scripts/task_ctl.py seed --from-json tasks/meta/seed_manifest.json [--reset]
    uv run python scripts/task_ctl.py add-task --from-json task.json
    uv run python scripts/task_ctl.py list [--status S] [--wave W] [--ready] [--summary] [--json]
    uv run python scripts/task_ctl.py show TASK_ID [--json]
    uv run python scripts/task_ctl.py claim --role author|qa|integrator|debugger --agent ID [--task-id ID] [--allow-same-agent] [--json]
    uv run python scripts/task_ctl.py transition TASK_ID --to STATUS --agent ID [options]
    uv run python scripts/task_ctl.py heartbeat TASK_ID --agent ID
    uv run python scripts/task_ctl.py reclaim-stale [--stale-minutes 45]
    uv run python scripts/task_ctl.py render-progress
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "tasks"
ITEMS_DIR = TASKS_DIR / "items"
META_DIR = TASKS_DIR / "meta"
REVIEWS_DIR = TASKS_DIR / "reviews"
REQUESTS_DIR = TASKS_DIR / "requests"
LOCK_PATH = TASKS_DIR / ".lock"
PROGRESS_PATH = REPO_ROOT / "PROGRESS.md"

DEFAULT_STALE_MINUTES = 45
LOCK_TIMEOUT_SEC = 30

STATUSES = (
    "queued", "in_progress", "review", "in_review", "ready_to_integrate",
    "integrating", "done", "blocked", "debugging",
)
RESTING = {"queued", "review", "ready_to_integrate", "done", "blocked"}
ACTIVE = {"in_progress", "in_review", "integrating", "debugging"}
LEGAL_TRANSITIONS = {
    "queued": {"in_progress"},
    "in_progress": {"review", "blocked"},
    "review": {"in_review"},
    "in_review": {"ready_to_integrate", "queued", "blocked"},
    "ready_to_integrate": {"integrating"},
    "integrating": {"done", "queued", "blocked"},
    "blocked": {"debugging", "queued"},
    "debugging": {"queued", "blocked"},
}
REVERT_ON_STALE = {
    "in_progress": "queued",
    "in_review": "review",
    "integrating": "ready_to_integrate",
    "debugging": "blocked",
}
STATUS_ORDER = {status: index for index, status in enumerate(STATUSES)}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def age_minutes(value: str | None) -> float | None:
    stamp = parse_utc(value)
    if stamp is None:
        return None
    return (datetime.now(UTC) - stamp).total_seconds() / 60.0


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Locking
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def queue_lock(agent: str, stale_minutes: int):
    """Acquire ``tasks/.lock`` with jittered backoff; always release it."""
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + LOCK_TIMEOUT_SEC
    acquired = False
    while not acquired:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "agent": agent, "ts": utc_now()}).encode())
            os.close(fd)
            acquired = True
        except FileExistsError:
            stale = False
            try:
                data = read_json(LOCK_PATH)
                stamp = parse_utc(data.get("ts"))
                stale = bool(stamp) and (datetime.now(UTC) - stamp).total_seconds() > (
                    stale_minutes * 60
                )
            except SystemExit:
                stale = True
            if stale:
                warn(f"removing stale lock {LOCK_PATH}")
                LOCK_PATH.unlink(missing_ok=True)
                continue
            if time.time() > deadline:
                raise SystemExit(
                    f"Could not acquire {LOCK_PATH} within {LOCK_TIMEOUT_SEC}s. "
                    "Another agent is working; retry or run reclaim-stale."
                ) from None
            time.sleep(random.uniform(0.05, 0.35))
    try:
        yield
    finally:
        LOCK_PATH.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Task I/O and defaults
# ---------------------------------------------------------------------------
def default_task(raw: dict) -> dict:
    task = {
        "id": raw["id"],
        "title": raw.get("title", raw["id"]),
        "part": raw.get("part", "course"),
        "module": raw.get("module", ""),
        "book": raw.get("book", "book1"),
        "wave": int(raw.get("wave", 1)),
        "priority": int(raw.get("priority", 50)),
        "status": "queued",
        "depends_on": list(raw.get("depends_on", [])),
        "pdf_path": raw.get("pdf_path", ""),
        "page_start": int(raw.get("page_start", 0)),
        "page_end": int(raw.get("page_end", 0)),
        "printed_pages": raw.get("printed_pages", ""),
        "source_refs": list(raw.get("source_refs", [])),
        "notebook_path": raw.get("notebook_path", ""),
        "owned_files": list(raw.get("owned_files", [])),
        "promoted_module": raw.get("promoted_module"),
        "test_file": raw.get("test_file"),
        "owned_gap_apis": list(raw.get("owned_gap_apis", [])),
        "referenced_gap_apis": list(raw.get("referenced_gap_apis", [])),
        "required_lessons": list(raw.get("required_lessons", [])),
        "requires_fast_demo": bool(raw.get("requires_fast_demo", False)),
        "needs_human": bool(raw.get("needs_human", False)),
        "claimed_by": None,
        "claimed_at": None,
        "author_history": list(raw.get("author_history", [])),
        "attempts": int(raw.get("attempts", 0)),
        "max_attempts": int(raw.get("max_attempts", 2)),
        "last_verified_cmd": raw.get("last_verified_cmd"),
        "last_duration_sec": raw.get("last_duration_sec"),
        "review_report": raw.get("review_report"),
        "request_file": raw.get("request_file"),
        "history": list(raw.get("history", [])),
        "updated_at": utc_now(),
    }
    return task


def read_items() -> dict[str, dict]:
    if not ITEMS_DIR.exists():
        return {}
    items: dict[str, dict] = {}
    for path in sorted(ITEMS_DIR.glob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict) or "id" not in payload:
            raise SystemExit(f"Task file {path} has no 'id'.")
        items[payload["id"]] = payload
    return items


def sorted_tasks(items: dict[str, dict]) -> list[dict]:
    return sorted(
        items.values(),
        key=lambda t: (int(t.get("wave", 1)), int(t.get("priority", 50)), t["id"]),
    )


def save_task(task: dict) -> None:
    task["updated_at"] = utc_now()
    write_json_atomic(ITEMS_DIR / f"{task['id']}.json", task)


def log_history(task: dict, *, agent: str, from_status: str, to_status: str, **extra) -> None:
    entry = {
        "ts": utc_now(),
        "agent": agent,
        "from": from_status,
        "to": to_status,
    }
    entry.update({key: value for key, value in extra.items() if value is not None})
    task.setdefault("history", []).append(entry)


def deps_done(task: dict, items: dict[str, dict]) -> bool:
    return all(items.get(dep, {}).get("status") == "done" for dep in task.get("depends_on", []))


def is_ready(task: dict, items: dict[str, dict]) -> bool:
    return task["status"] == "queued" and deps_done(task, items)


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------
def _norm_owned(path: str) -> str:
    return Path(str(path).replace("\\", "/")).as_posix().lower()


def _check_owned_path(path: str, where: str, errors: list[str]) -> None:
    posix = Path(str(path).replace("\\", "/"))
    if posix.is_absolute():
        errors.append(f"{where}: owned path must be relative: {path}")
        return
    parts = [part.lower() for part in posix.parts]
    if ".." in parts:
        errors.append(f"{where}: owned path may not contain '..': {path}")
    if parts and parts[0] in {"books", "artifacts"}:
        errors.append(f"{where}: owned path may not live in {parts[0]}/: {path}")
    if posix.name == "__init__.py":
        errors.append(f"{where}: package __init__.py files belong to the Integrator: {path}")


def validate_tasks(tasks: list[dict], existing: dict[str, dict] | None = None) -> list[str]:
    """Return a list of validation errors for a complete prospective queue."""
    errors: list[str] = []
    existing = existing or {}
    combined = dict(existing)
    for task in tasks:
        combined[task["id"]] = task

    seen_ids: set[str] = set()
    for task in tasks:
        task_id = task.get("id", "")
        if not id_re_ok(task_id):
            errors.append(f"invalid task id {task_id!r} (lowercase letters, digits, _)")
        if task_id in seen_ids:
            errors.append(f"duplicate task id {task_id!r}")
        seen_ids.add(task_id)

        for key in ("title", "notebook_path", "pdf_path"):
            if not task.get(key):
                errors.append(f"{task_id}: missing required field {key!r}")
        if not task.get("required_lessons"):
            errors.append(f"{task_id}: required_lessons must not be empty")
        if len(task.get("required_lessons", [])) > 6:
            warn(f"{task_id}: {len(task['required_lessons'])} lessons exceeds the 3-5 rule")

        start, end = task.get("page_start"), task.get("page_end")
        if not isinstance(start, int) or not isinstance(end, int) or start < 1 or start > end:
            errors.append(f"{task_id}: invalid page range {start}-{end}")

        try:
            wave = int(task.get("wave", 1))
            priority = int(task.get("priority", 50))
            if wave < 1:
                errors.append(f"{task_id}: wave must be >= 1")
            if priority < 0:
                errors.append(f"{task_id}: priority must be >= 0")
        except (TypeError, ValueError):
            errors.append(f"{task_id}: wave/priority must be integers")

        if task.get("part") not in {"part0", "book1", "book2", "course"}:
            errors.append(f"{task_id}: part must be part0|book1|book2|course")
        if task.get("book") not in {"book1", "book2", "dl"}:
            errors.append(f"{task_id}: book must be book1|book2|dl")

        owned = task.get("owned_files") or []
        if not owned:
            errors.append(f"{task_id}: owned_files must not be empty")
        if task.get("notebook_path") not in owned:
            errors.append(f"{task_id}: notebook_path must appear in owned_files")
        for path in owned:
            _check_owned_path(path, task_id, errors)
        for optional in ("promoted_module", "test_file"):
            value = task.get(optional)
            if value and value not in owned:
                errors.append(f"{task_id}: {optional} must appear in owned_files")

        for api in task.get("owned_gap_apis", []):
            if not str(api).strip():
                errors.append(f"{task_id}: empty owned_gap_apis entry")

    # Dependency edges: known ids, no self-reference, no cycles.
    all_ids = set(combined)
    for task in tasks:
        for dep in task.get("depends_on", []):
            if dep == task["id"]:
                errors.append(f"{task['id']}: depends on itself")
            elif dep not in all_ids:
                errors.append(f"{task['id']}: dangling depends_on {dep!r}")

    state: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> None:
        mark = state.get(node, 0)
        if mark == 2:
            return
        if mark == 1:
            cycle = " -> ".join(stack + [node])
            errors.append(f"dependency cycle: {cycle}")
            return
        state[node] = 1
        for dep in combined.get(node, {}).get("depends_on", []):
            if dep in combined:
                visit(dep, stack + [node])
        state[node] = 2

    for task_id in all_ids:
        visit(task_id, [])

    # Global file ownership must be disjoint.
    file_owner: dict[str, str] = {}
    for task in sorted(combined.values(), key=lambda t: t["id"]):
        for path in task.get("owned_files", []):
            norm = _norm_owned(path)
            if norm in file_owner and file_owner[norm] != task["id"]:
                errors.append(
                    f"file {path!r} owned by both {file_owner[norm]!r} and {task['id']!r}"
                )
            file_owner[norm] = task["id"]

    # Every gap API has exactly one owner.
    api_owner: dict[str, str] = {}
    for task in sorted(combined.values(), key=lambda t: t["id"]):
        for api in task.get("owned_gap_apis", []):
            norm = str(api).strip().lower()
            if norm in api_owner and api_owner[norm] != task["id"]:
                errors.append(
                    f"gap API {api!r} owned by both {api_owner[norm]!r} and {task['id']!r}"
                )
            api_owner[norm] = task["id"]

    return errors


def id_re_ok(task_id: str) -> bool:
    return bool(ID_RE.match(task_id or ""))


# ---------------------------------------------------------------------------
# seed / add-task
# ---------------------------------------------------------------------------
def _load_manifest_tasks(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"Seed manifest not found: {path}")
    payload = read_json(path)
    raw_tasks = payload.get("tasks") if isinstance(payload, dict) else payload
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise SystemExit("Seed manifest must be a non-empty {'tasks': [...]} list.")
    tasks = []
    for raw in raw_tasks:
        if not isinstance(raw, dict) or "id" not in raw:
            raise SystemExit("Every seed task needs an 'id'.")
        tasks.append(default_task(raw))
    return tasks


def cmd_seed(args: argparse.Namespace) -> int:
    incoming = _load_manifest_tasks(args.from_json)
    incoming_ids = {task["id"] for task in incoming}
    existing_all = read_items()
    preserved = (
        {key: value for key, value in existing_all.items() if value.get("status") == "done"}
        if args.preserve_done
        else {}
    )
    with queue_lock("orchestrator", args.stale_minutes):
        if args.reset:
            for path in ITEMS_DIR.glob("*.json"):
                path.unlink()
            existing: dict[str, dict] = {}
        else:
            existing = {
                key: value
                for key, value in existing_all.items()
                if key not in incoming_ids and key not in preserved
            }
        merged_existing = {**existing, **preserved}
        errors = validate_tasks(incoming, merged_existing)
        if errors:
            print("Seed validation FAILED:", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        ITEMS_DIR.mkdir(parents=True, exist_ok=True)
        for task in incoming:
            save_task(task)
        # Restore completed work, but refresh curriculum metadata (module, pages,
        # notebook path) from the new manifest.
        incoming_by_id = {task["id"]: task for task in incoming}
        for task_id, done_task in preserved.items():
            if task_id in incoming_by_id:
                merged = dict(incoming_by_id[task_id])
                for key in (
                    "status", "claimed_by", "claimed_at", "author_history", "attempts",
                    "max_attempts", "needs_human", "last_verified_cmd",
                    "last_duration_sec", "review_report", "request_file", "history",
                    "updated_at",
                ):
                    merged[key] = done_task.get(key, merged.get(key))
                save_task(merged)
            else:
                save_task(done_task)
    print(
        f"seeded {len(incoming)} tasks into {ITEMS_DIR}"
        + (f" (preserved {len(preserved)} done)" if preserved else "")
    )
    return 0


def cmd_add_task(args: argparse.Namespace) -> int:
    payload = read_json(args.from_json)
    if not isinstance(payload, dict) or "id" not in payload:
        raise SystemExit("add-task needs a single JSON object with an 'id'.")
    task = default_task(payload)
    with queue_lock("orchestrator", args.stale_minutes):
        items = read_items()
        if task["id"] in items:
            raise SystemExit(f"Task {task['id']} already exists.")
        errors = validate_tasks([task], items)
        if errors:
            print("Task validation FAILED:", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        save_task(task)
    print(f"added task {task['id']} (wave {task['wave']})")
    return 0


# ---------------------------------------------------------------------------
# list / show
# ---------------------------------------------------------------------------
def _summarise(items: dict[str, dict]) -> dict:
    tasks = sorted_tasks(items)
    counts = {status: 0 for status in STATUSES}
    for task in tasks:
        counts[task["status"]] = counts.get(task["status"], 0) + 1
    total = len(tasks)
    done = counts.get("done", 0)
    return {
        "total": total,
        "counts": counts,
        "done_pct": round(100.0 * done / total, 1) if total else 0.0,
        "waves": sorted({int(task.get("wave", 1)) for task in tasks}),
        "ready": sum(1 for task in tasks if is_ready(task, items)),
    }


def cmd_list(args: argparse.Namespace) -> int:
    items = read_items()
    tasks = sorted_tasks(items)
    if args.status:
        tasks = [task for task in tasks if task["status"] == args.status]
    if args.wave is not None:
        tasks = [task for task in tasks if int(task.get("wave", 1)) == args.wave]
    if args.ready:
        tasks = [task for task in tasks if is_ready(task, items)]

    summary = _summarise(items)
    if args.json:
        payload = {"summary": summary, "tasks": tasks} if not args.summary else summary
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"Tasks: {summary['total']}  done: {summary['counts']['done']} "
          f"({summary['done_pct']}%)  ready: {summary['ready']}")
    print("Status: " + ", ".join(f"{k}={v}" for k, v in summary["counts"].items() if v))
    if not args.summary:
        print()
        print(f"{'id':<34} {'wave':>4} {'prio':>4} {'status':<18} {'attempts':>8} title")
        for task in tasks:
            print(
                f"{task['id']:<34} {int(task.get('wave', 1)):>4} "
                f"{int(task.get('priority', 50)):>4} {task['status']:<18} "
                f"{task.get('attempts', 0):>3}/{task.get('max_attempts', 2):<4} "
                f"{task.get('title', '')}"
            )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    path = ITEMS_DIR / f"{args.task_id}.json"
    if not path.is_file():
        raise SystemExit(f"Unknown task {args.task_id}")
    task = read_json(path)
    if args.json:
        print(json.dumps(task, indent=2, ensure_ascii=False))
        return 0
    for key in (
        "id", "title", "part", "book", "wave", "priority", "status", "needs_human",
        "depends_on", "pdf_path", "page_start", "page_end", "printed_pages",
        "notebook_path", "owned_files", "promoted_module", "test_file",
        "owned_gap_apis", "referenced_gap_apis", "required_lessons",
        "requires_fast_demo", "claimed_by", "claimed_at", "author_history",
        "attempts", "max_attempts", "last_verified_cmd", "last_duration_sec",
        "review_report", "request_file",
    ):
        print(f"{key:<22}: {task.get(key)}")
    print(f"{'history':<22}:")
    for entry in task.get("history", []):
        print(f"  {entry}")
    return 0


# ---------------------------------------------------------------------------
# claim
# ---------------------------------------------------------------------------
def _claimable(task: dict, role: str, agent: str, items: dict, allow_same: bool) -> bool:
    if role == "author":
        return is_ready(task, items)
    if role == "qa":
        if task["status"] != "review":
            return False
        history = task.get("author_history") or []
        return allow_same or not history or history[-1] != agent
    if role == "integrator":
        return task["status"] == "ready_to_integrate"
    if role == "debugger":
        return task["status"] == "blocked" and not task.get("needs_human", False)
    return False


def _mark_claimed(task: dict, role: str, agent: str) -> None:
    from_status = task["status"]
    task["claimed_by"] = agent
    task["claimed_at"] = utc_now()
    mapping = {
        "author": ("in_progress", "claimed"),
        "qa": ("in_review", "claimed for QA"),
        "integrator": ("integrating", "claimed for integration"),
        "debugger": ("debugging", "claimed for debugging"),
    }
    new_status, note = mapping[role]
    task["status"] = new_status
    if role == "author":
        task["attempts"] = int(task.get("attempts", 0)) + 1
        task.setdefault("author_history", []).append(agent)
    log_history(task, agent=agent, from_status=from_status, to_status=new_status, note=note)


def cmd_claim(args: argparse.Namespace) -> int:
    with queue_lock(args.agent, args.stale_minutes):
        items = read_items()
        candidates = sorted_tasks(items)
        chosen = None
        if args.task_id:
            task = items.get(args.task_id)
            if task is None:
                payload = {"claimed": None, "reason": f"unknown task {args.task_id}"}
            elif not _claimable(task, args.role, args.agent, items, args.allow_same_agent):
                payload = {
                    "claimed": None,
                    "reason": f"task {args.task_id} is not claimable for role {args.role}",
                }
            else:
                chosen = task
                payload = None
        else:
            for task in candidates:
                if _claimable(task, args.role, args.agent, items, args.allow_same_agent):
                    chosen = task
                    break
            payload = None if chosen else {"claimed": None, "reason": "nothing claimable"}

        if chosen is not None:
            _mark_claimed(chosen, args.role, args.agent)
            save_task(chosen)
            payload = {"claimed": chosen}

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif payload.get("claimed"):
        task = payload["claimed"]
        print(f"claimed {task['id']} ({task['status']}) for {args.agent}")
    else:
        print(payload.get("reason", "nothing claimable"))
    return 0


# ---------------------------------------------------------------------------
# transition
# ---------------------------------------------------------------------------
def cmd_transition(args: argparse.Namespace) -> int:
    with queue_lock(args.agent, args.stale_minutes):
        items = read_items()
        task = items.get(args.task_id)
        if task is None:
            raise SystemExit(f"Unknown task {args.task_id}")
        from_status = task["status"]
        to_status = args.to

        if args.bump_max_attempts:
            task["max_attempts"] = int(task.get("max_attempts", 2)) + args.bump_max_attempts

        if to_status not in LEGAL_TRANSITIONS.get(from_status, set()):
            raise SystemExit(
                f"Illegal transition {from_status} -> {to_status} for {task['id']}. "
                f"Allowed: {sorted(LEGAL_TRANSITIONS.get(from_status, set()))}"
            )
        if not args.force and task.get("claimed_by") not in {None, args.agent}:
            raise SystemExit(
                f"{task['id']} is claimed by {task.get('claimed_by')}; "
                f"{args.agent} cannot transition it without --force."
            )

        effective = to_status
        note = args.note
        if effective == "queued" and from_status in {"in_review", "integrating"}:
            if int(task.get("attempts", 0)) >= int(task.get("max_attempts", 2)):
                effective = "blocked"
                note = (note + " | " if note else "") + "auto-blocked: attempts >= max_attempts"

        task["status"] = effective
        if effective in RESTING:
            task["claimed_by"] = None
            task["claimed_at"] = None
        if effective in {"queued", "review"}:
            task["needs_human"] = False
        if args.needs_human:
            task["needs_human"] = True
        if args.review_report:
            task["review_report"] = args.review_report
        if args.request_file:
            task["request_file"] = args.request_file
        if args.verified_cmd:
            task["last_verified_cmd"] = args.verified_cmd
        if args.duration is not None:
            task["last_duration_sec"] = args.duration

        log_history(
            task,
            agent=args.agent,
            from_status=from_status,
            to_status=effective,
            note=note,
            verified_cmd=args.verified_cmd,
            duration_sec=args.duration,
            review_report=args.review_report,
            request_file=args.request_file,
        )
        save_task(task)

    suffix = f" [{note}]" if note else ""
    print(f"{task['id']}: {from_status} -> {task['status']}{suffix}")
    return 0


# ---------------------------------------------------------------------------
# heartbeat
# ---------------------------------------------------------------------------
def cmd_heartbeat(args: argparse.Namespace) -> int:
    with queue_lock(args.agent, args.stale_minutes):
        items = read_items()
        task = items.get(args.task_id)
        if task is None:
            raise SystemExit(f"Unknown task {args.task_id}")
        if task.get("claimed_by") != args.agent:
            raise SystemExit(
                f"{task['id']} is claimed by {task.get('claimed_by')!r}, not {args.agent!r}"
            )
        task["claimed_at"] = utc_now()
        save_task(task)
    print(f"heartbeat {task['id']} @ {task['claimed_at']}")
    return 0


# ---------------------------------------------------------------------------
# reclaim-stale
# ---------------------------------------------------------------------------
def cmd_reclaim_stale(args: argparse.Namespace) -> int:
    gpu_lock = REPO_ROOT / "artifacts" / ".gpu.lock"
    if gpu_lock.exists() and age_minutes_from_mtime(gpu_lock) > args.stale_minutes:
        warn(f"removing stale GPU lock {gpu_lock}")
        gpu_lock.unlink(missing_ok=True)

    reclaimed = 0
    with queue_lock("reclaim-stale", args.stale_minutes):
        for task in read_items().values():
            if task["status"] not in ACTIVE:
                continue
            age = age_minutes(task.get("claimed_at"))
            if age is None or age <= args.stale_minutes:
                continue
            old_status = task["status"]
            task["status"] = REVERT_ON_STALE[old_status]
            task["claimed_by"] = None
            task["claimed_at"] = None
            log_history(
                task,
                agent="reclaim-stale",
                from_status=old_status,
                to_status=task["status"],
                note=f"reclaimed stale claim older than {args.stale_minutes}m",
            )
            save_task(task)
            reclaimed += 1
            print(f"reclaimed {task['id']}: {old_status} -> {task['status']}")
    print(f"reclaim-stale complete ({reclaimed} task(s) reverted)")
    return 0


def age_minutes_from_mtime(path: Path) -> float:
    try:
        return (time.time() - path.stat().st_mtime) / 60.0
    except FileNotFoundError:
        return 0.0


# ---------------------------------------------------------------------------
# render-progress
# ---------------------------------------------------------------------------
def _cell(value) -> str:
    return str(value).replace("|", "\\|")


def _fmt_duration(seconds) -> str:
    if seconds is None:
        return "-"
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return "-"
    return f"{seconds:.1f}s"


def render_progress(items: dict[str, dict]) -> str:
    tasks = sorted_tasks(items)
    summary = _summarise(items)
    counts = summary["counts"]
    modules: dict[str, list[dict]] = {}
    for task in tasks:
        key = str(task.get("module") or task.get("part") or "course")
        modules.setdefault(key, []).append(task)
    lines: list[str] = []
    lines.append("# PROGRESS")
    lines.append("")
    lines.append("> Auto-generated by `scripts/task_ctl.py render-progress` — do not edit by hand.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Total tasks | {summary['total']} |")
    lines.append(f"| Done | {counts.get('done', 0)} ({summary['done_pct']}%) |")
    lines.append(f"| Ready to author | {summary['ready']} |")
    lines.append(f"| In progress | {counts.get('in_progress', 0)} |")
    lines.append(f"| In review | {counts.get('in_review', 0)} |")
    lines.append(f"| Ready to integrate | {counts.get('ready_to_integrate', 0)} |")
    lines.append(f"| Blocked | {counts.get('blocked', 0)} |")
    lines.append(f"| Needs human | {sum(1 for t in tasks if t.get('needs_human'))} |")
    lines.append("")

    lines.append("## Status breakdown")
    lines.append("")
    lines.append("| Status | Count |")
    lines.append("| :--- | ---: |")
    for status in STATUSES:
        if counts.get(status):
            lines.append(f"| `{status}` | {counts[status]} |")
    lines.append("")

    lines.append("## Waves")
    lines.append("")
    lines.append("| Wave | Tasks | Done | In flight | Blocked |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for wave in summary["waves"]:
        wave_tasks = [t for t in tasks if int(t.get("wave", 1)) == wave]
        done = sum(1 for t in wave_tasks if t["status"] == "done")
        flight = sum(1 for t in wave_tasks if t["status"] in ACTIVE)
        blocked = sum(1 for t in wave_tasks if t["status"] == "blocked")
        lines.append(f"| {wave} | {len(wave_tasks)} | {done} | {flight} | {blocked} |")
    lines.append("")

    module_titles = {
        "M1": "M1 — Learning from Data",
        "M2": "M2 — Training Deep Networks Effectively",
        "M3": "M3 — Convolutional Vision",
        "M4": "M4 — Representation Learning",
        "M5": "M5 — Sequence Models and Attention",
        "M6": "M6 — Transformers and Modern LLM Architectures",
        "M7": "M7 — The LLM Pipeline",
        "M8": "M8 — Generative Models",
        "M9": "M9 — Reinforcement Learning and Reasoning Models",
        "M10": "M10 — Efficient Inference and Deployment",
        "M11": "M11 — Electives",
    }

    def module_key(name: str) -> tuple[int, str]:
        match = re.search(r"\d+", name)
        return (int(match.group()) if match else 99, name)

    for module in sorted(modules, key=module_key):
        module_tasks = modules[module]
        lines.append(f"## {module_titles.get(module, module)}")
        lines.append("")
        if not module_tasks:
            lines.append("_No tasks yet._")
            lines.append("")
            continue
        lines.append("| Task | Title | Wave | Status | Notebook | Attempts | Duration |")
        lines.append("| :--- | :--- | ---: | :--- | :--- | ---: | ---: |")
        for task in module_tasks:
            notebook = task.get("notebook_path") or ""
            link = f"[{Path(notebook).name}]({notebook})" if notebook else "-"
            lines.append(
                f"| `{_cell(task['id'])}` | {_cell(task.get('title', ''))} | "
                f"{int(task.get('wave', 1))} | `{task['status']}` | {link} | "
                f"{task.get('attempts', 0)}/{task.get('max_attempts', 2)} | "
                f"{_fmt_duration(task.get('last_duration_sec'))} |"
            )
        lines.append("")

    promoted = [
        (task["id"], task["promoted_module"])
        for task in tasks
        if task.get("promoted_module")
    ]
    lines.append("## Promoted library modules")
    lines.append("")
    if promoted:
        lines.append("| Task | Module |")
        lines.append("| :--- | :--- |")
        for task_id, module in promoted:
            lines.append(f"| `{task_id}` | `{module}` |")
    else:
        lines.append("_None promoted yet._")
    lines.append("")

    owned_apis = {
        str(api).strip()
        for task in tasks
        for api in task.get("owned_gap_apis", [])
        if str(api).strip()
    }
    referenced_apis = {
        str(api).strip()
        for task in tasks
        for api in task.get("referenced_gap_apis", [])
        if str(api).strip()
    }
    lines.append("## PyTorch gap-API coverage")
    lines.append("")
    lines.append(f"- Owned APIs: **{len(owned_apis)}**")
    lines.append(f"- Referenced APIs: **{len(referenced_apis)}**")
    unowned = sorted(referenced_apis - owned_apis)
    if unowned:
        lines.append(f"- Referenced but not owned: {', '.join(f'`{a}`' for a in unowned)}")
    lines.append("")

    blocked = [task for task in tasks if task["status"] == "blocked"]
    lines.append("## Blocked escalations")
    lines.append("")
    if not blocked:
        lines.append("_None._")
    else:
        for task in blocked:
            report = task.get("review_report") or f"tasks/reviews/{task['id']}.md"
            request = task.get("request_file") or f"tasks/requests/{task['id']}.md"
            human = " **[needs human]**" if task.get("needs_human") else ""
            lines.append(
                f"- `{task['id']}` — {task.get('title', '')}{human}: "
                f"[review]({report}) · [request]({request})"
            )
    lines.append("")
    return "\n".join(lines)


def cmd_render_progress(args: argparse.Namespace) -> int:
    text = render_progress(read_items())
    write_text_atomic(PROGRESS_PATH, text)
    print(f"wrote {PROGRESS_PATH}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Atomic task queue and PROGRESS.md compiler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seed", help="Validate and load a seed manifest")
    p.add_argument("--from-json", type=Path, required=True)
    p.add_argument("--reset", action="store_true", help="Delete existing task items first")
    p.add_argument(
        "--preserve-done",
        action="store_true",
        help="Keep already-done task records instead of resetting them to queued",
    )
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("add-task", help="Insert one validated task")
    p.add_argument("--from-json", type=Path, required=True)
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_add_task)

    p = sub.add_parser("list", help="List / filter tasks")
    p.add_argument("--status", choices=STATUSES, default=None)
    p.add_argument("--wave", type=int, default=None)
    p.add_argument("--ready", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="Show one task manifest")
    p.add_argument("task_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("claim", help="Atomically claim the next eligible task")
    p.add_argument("--role", choices=["author", "qa", "integrator", "debugger"], required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--task-id", default=None)
    p.add_argument("--allow-same-agent", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_claim)

    p = sub.add_parser("transition", help="Move a task through the state machine")
    p.add_argument("task_id")
    p.add_argument("--to", required=True, choices=STATUSES)
    p.add_argument("--agent", required=True)
    p.add_argument("--note", default=None)
    p.add_argument("--verified-cmd", default=None)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--review-report", default=None)
    p.add_argument("--request-file", default=None)
    p.add_argument("--needs-human", action="store_true")
    p.add_argument("--bump-max-attempts", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_transition)

    p = sub.add_parser("heartbeat", help="Refresh a claim timestamp")
    p.add_argument("task_id")
    p.add_argument("--agent", required=True)
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_heartbeat)

    p = sub.add_parser("reclaim-stale", help="Recover abandoned locks and claims")
    p.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES)
    p.set_defaults(func=cmd_reclaim_stale)

    p = sub.add_parser("render-progress", help="Compile PROGRESS.md from task items")
    p.set_defaults(func=cmd_render_progress)

    return parser


def main(argv: list[str] | None = None) -> int:
    warnings.simplefilter("default")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
