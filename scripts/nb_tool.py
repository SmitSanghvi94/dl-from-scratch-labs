#!/usr/bin/env python
"""Safe, programmatic Jupyter notebook authoring, inspection, and execution.

Agents never hand-edit ``.ipynb`` JSON and never stuff notebook source into shell
flags.  Cells are appended/replaced from small UTF-8 JSON or text files, validated
with ``nbformat``, and written atomically.

Commands
--------
    uv run python scripts/nb_tool.py init PATH [--kernel llm-reasoning-lab] [--overwrite]
    uv run python scripts/nb_tool.py append-batch PATH --from-json SPEC.json
    uv run python scripts/nb_tool.py replace-cell PATH --index I --from-file FILE [--type markdown|code]
    uv run python scripts/nb_tool.py insert-cell  PATH --index I --type markdown|code --from-file FILE
    uv run python scripts/nb_tool.py read-outputs PATH [--cell I] [--max-chars 2000]
    uv run python scripts/nb_tool.py stats        PATH [--json]
    uv run python scripts/nb_tool.py validate     PATH [--require-executed] [--kernel llm-reasoning-lab]
    uv run python scripts/nb_tool.py execute      PATH --device cpu|gpu [--timeout 60] [--no-inplace]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KERNEL = "llm-reasoning-lab"
STUB_MARKERS = (
    "TODO: write explanation",
    "# ... rest of code",
    "pass  # implement later",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def normalise_source(source: str | list[str]) -> str:
    """Return POSIX-newline text with no trailing blank lines and one final newline."""
    text = "\n".join(source) if isinstance(source, list) else source
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.rstrip("\n")
    return text + "\n" if text else ""


def is_starter_code(source: str) -> bool:
    """True for an empty exercise cell: only blank lines and comments."""
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return False
    return True


def load_notebook(path: Path):
    if not path.is_file():
        raise SystemExit(f"Notebook not found: {path}")
    try:
        return nbformat.read(path, as_version=4)
    except Exception as exc:
        raise SystemExit(f"Could not read notebook {path}: {exc}") from exc


def atomic_write_notebook(nb, path: Path) -> None:
    """Validate and swap the notebook into place atomically."""
    try:
        nbformat.validate(nb)
    except Exception as exc:
        raise SystemExit(f"Refusing to write invalid notebook: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        nbformat.write(nb, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def make_cell(cell_type: str, source: str):
    if cell_type == "markdown":
        return new_markdown_cell(normalise_source(source))
    if cell_type == "code":
        cell = new_code_cell(normalise_source(source))
        cell["execution_count"] = None
        cell["outputs"] = []
        return cell
    raise SystemExit(f"Unsupported cell type {cell_type!r}; use markdown or code.")


def read_text_file(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"Source file not found: {path}")
    return path.read_text(encoding="utf-8-sig")


def kernelspec_name(nb) -> str:
    return str(nb.metadata.get("kernelspec", {}).get("name", ""))


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    target: Path = args.path
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} already exists; pass --overwrite to reset it.")
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": f"Python ({args.kernel})",
        "language": "python",
        "name": args.kernel,
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "pygments_lexer": "ipython3",
    }
    atomic_write_notebook(nb, target)
    print(f"initialised {target} (kernel={args.kernel})")
    return 0


# ---------------------------------------------------------------------------
# append-batch
# ---------------------------------------------------------------------------
def cmd_append_batch(args: argparse.Namespace) -> int:
    target: Path = args.path
    nb = load_notebook(target)
    spec_path: Path = args.from_json
    if not spec_path.is_file():
        raise SystemExit(f"Cell spec not found: {spec_path}")
    try:
        payload = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{spec_path} is not valid JSON: {exc}") from exc
    cells = payload.get("cells") if isinstance(payload, dict) else payload
    if not isinstance(cells, list):
        raise SystemExit("Cell spec must be a JSON list, or {'cells': [...]}.")

    added = 0
    for item in cells:
        if not isinstance(item, dict):
            raise SystemExit("Each cell spec entry must be an object.")
        cell_type = item.get("cell_type") or item.get("type")
        if cell_type not in {"markdown", "code"}:
            raise SystemExit(f"Bad cell_type {cell_type!r}; expected markdown|code.")
        if "source" not in item:
            raise SystemExit("Each cell spec entry needs a 'source'.")
        cell = make_cell(cell_type, item["source"])
        if isinstance(item.get("metadata"), dict):
            cell["metadata"].update(item["metadata"])
        nb.cells.append(cell)
        added += 1

    atomic_write_notebook(nb, target)
    print(f"appended {added} cells -> {target} (total {len(nb.cells)})")
    return 0


# ---------------------------------------------------------------------------
# replace-cell / insert-cell
# ---------------------------------------------------------------------------
def _resolve_index(index: int, length: int, *, allow_end: bool) -> int:
    idx = index if index >= 0 else length + index
    upper = length if allow_end else length - 1
    if not (0 <= idx <= upper):
        raise SystemExit(f"Cell index {index} out of range for {length} cells.")
    return idx


def cmd_replace_cell(args: argparse.Namespace) -> int:
    target: Path = args.path
    nb = load_notebook(target)
    idx = _resolve_index(args.index, len(nb.cells), allow_end=False)
    old = nb.cells[idx]
    new_type = args.type or old.cell_type
    if new_type not in {"markdown", "code"}:
        raise SystemExit(f"Unsupported cell type {new_type!r}.")
    cell = make_cell(new_type, read_text_file(args.from_file))
    cell["metadata"] = dict(old.get("metadata", {}))
    nb.cells[idx] = cell
    atomic_write_notebook(nb, target)
    print(f"replaced cell {idx} ({new_type}) in {target}")
    return 0


def cmd_insert_cell(args: argparse.Namespace) -> int:
    target: Path = args.path
    nb = load_notebook(target)
    idx = _resolve_index(args.index, len(nb.cells), allow_end=True)
    nb.cells.insert(idx, make_cell(args.type, read_text_file(args.from_file)))
    atomic_write_notebook(nb, target)
    print(f"inserted {args.type} cell at {idx} in {target} (total {len(nb.cells)})")
    return 0


def cmd_delete_cell(args: argparse.Namespace) -> int:
    target: Path = args.path
    nb = load_notebook(target)
    idx = _resolve_index(args.index, len(nb.cells), allow_end=False)
    removed = nb.cells.pop(idx)
    atomic_write_notebook(nb, target)
    print(
        f"deleted {removed.cell_type} cell {idx} from {target} "
        f"(total {len(nb.cells)})"
    )
    return 0


# ---------------------------------------------------------------------------
# read-outputs
# ---------------------------------------------------------------------------
def _shorten(text: str, max_chars: int) -> str:
    text = text.rstrip("\n")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"


def cmd_read_outputs(args: argparse.Namespace) -> int:
    target: Path = args.path
    nb = load_notebook(target)
    indices = (
        [_resolve_index(args.cell, len(nb.cells), allow_end=False)]
        if args.cell is not None
        else range(len(nb.cells))
    )
    for idx in indices:
        cell = nb.cells[idx]
        if cell.cell_type != "code":
            continue
        first_line = next((ln for ln in cell.source.splitlines() if ln.strip()), "")
        print(f"\n[{idx:02d}] exec={cell.get('execution_count')} | {first_line[:100]}")
        outputs = cell.get("outputs", [])
        if not outputs:
            print("     (no outputs)")
            continue
        for out in outputs:
            kind = out.get("output_type")
            if kind == "stream":
                label = out.get("name", "stdout")
                print(f"  <{label}>\n{_shorten(out.get('text', ''), args.max_chars)}")
            elif kind in {"display_data", "execute_result"}:
                data = out.get("data", {})
                print(f"  <{kind}> keys={sorted(data)}")
                text = data.get("text/plain")
                if text:
                    print(_shorten(text, args.max_chars))
                for mime in ("image/png", "image/svg+xml"):
                    if mime in data:
                        print(f"  <{mime}: {len(str(data[mime]))} chars>")
            elif kind == "error":
                print(f"  <error> {out.get('ename')}: {out.get('evalue')}")
                trace = out.get("traceback") or []
                print(_shorten("\n".join(trace), args.max_chars))
            else:
                print(f"  <{kind}>")
    return 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
def compute_stats(nb) -> dict:
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_words = [len(c.source.split()) for c in md_cells]
    nontrivial = [w for w in md_words if w >= 10]
    executed = [c for c in code_cells if isinstance(c.get("execution_count"), int)]
    errors = sum(
        1
        for c in code_cells
        for out in c.get("outputs", [])
        if out.get("output_type") == "error"
    )
    starter = [c for c in code_cells if is_starter_code(c.source)]
    stubs = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and is_starter_code(cell.source):
            continue
        for marker in STUB_MARKERS:
            if marker in cell.source:
                stubs.append({"cell": idx, "marker": marker})
    details = sum(c.source.count("<details") for c in md_cells)
    return {
        "total_cells": len(nb.cells),
        "markdown_cells": len(md_cells),
        "code_cells": len(code_cells),
        "markdown_words": sum(md_words),
        "avg_words_nontrivial_markdown": (
            round(sum(nontrivial) / len(nontrivial), 1) if nontrivial else 0.0
        ),
        "details_blocks": details,
        "starter_code_cells": len(starter),
        "executed_code_cells": len(executed),
        "tracebacks": errors,
        "has_fast_demo": any("FAST_DEMO" in c.source for c in code_cells),
        "stub_markers": stubs,
    }


def cmd_stats(args: argparse.Namespace) -> int:
    nb = load_notebook(args.path)
    stats = compute_stats(nb)
    stats["path"] = str(args.path)
    stats["kernel"] = kernelspec_name(nb)
    if args.json:
        print(json.dumps(stats, indent=2))
        return 0
    print(f"notebook : {args.path}")
    print(f"kernel   : {stats['kernel']}")
    for key in (
        "total_cells", "markdown_cells", "code_cells", "markdown_words",
        "avg_words_nontrivial_markdown", "details_blocks", "starter_code_cells",
        "executed_code_cells", "tracebacks", "has_fast_demo",
    ):
        print(f"{key:<30}: {stats[key]}")
    print(f"{'stub_markers':<30}: {len(stats['stub_markers'])}")
    for stub in stats["stub_markers"]:
        print(f"  cell {stub['cell']}: {stub['marker']!r}")
    return 0


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------
def cmd_validate(args: argparse.Namespace) -> int:
    target: Path = args.path
    failures: list[str] = []
    try:
        nb = load_notebook(target)
        nbformat.validate(nb)
    except SystemExit as exc:
        print(f"FAIL {target}: {exc}")
        return 1
    except Exception as exc:
        print(f"FAIL {target}: invalid nbformat v4 JSON: {exc}")
        return 1

    if nb.nbformat != 4:
        failures.append(f"nbformat version is {nb.nbformat}, expected 4")
    kernel = kernelspec_name(nb)
    if kernel != args.kernel:
        failures.append(f"kernelspec is {kernel!r}, expected {args.kernel!r}")

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    errors = [
        (idx, out.get("ename", ""))
        for idx, cell in enumerate(nb.cells)
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    if errors:
        failures.append(f"{len(errors)} traceback(s) in cells {[i for i, _ in errors]}")

    if args.require_executed:
        counts = [
            c["execution_count"]
            for c in code_cells
            if isinstance(c.get("execution_count"), int)
        ]
        if counts != list(range(1, len(counts) + 1)):
            failures.append(f"execution counts are not sequential from 1: {counts}")
        missing = [
            idx
            for idx, cell in enumerate(nb.cells)
            if cell.cell_type == "code"
            and not is_starter_code(cell.source)
            and not isinstance(cell.get("execution_count"), int)
        ]
        if missing:
            failures.append(f"unexecuted non-starter code cells: {missing}")

    if failures:
        print(f"FAIL {target}")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"PASS {target} (kernel={kernel}, code={len(code_cells)}, cells={len(nb.cells)})")
    return 0


# ---------------------------------------------------------------------------
# execute
# ---------------------------------------------------------------------------
def _matplotlib_backend() -> str:
    import importlib.util

    if importlib.util.find_spec("matplotlib_inline") is not None:
        return "module://matplotlib_inline.backend_inline"
    return "Agg"


class GpuLock:
    """Cross-platform exclusive lock file for GPU-using notebook runs."""

    def __init__(self, path: Path, stale_seconds: int = 7200) -> None:
        self.path = path
        self.stale_seconds = stale_seconds
        self.acquired = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + 600
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, json.dumps({"pid": os.getpid(), "ts": time.time()}).encode())
                os.close(fd)
                self.acquired = True
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > self.stale_seconds:
                    self.path.unlink(missing_ok=True)
                    continue
                if time.time() > deadline:
                    raise SystemExit(f"Timed out waiting for GPU lock {self.path}") from None
                time.sleep(1.0)

    def __exit__(self, *exc_info) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)


def cmd_execute(args: argparse.Namespace) -> int:
    target: Path = args.path
    if not target.is_file():
        raise SystemExit(f"Notebook not found: {target}")
    target = target.resolve()

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MPLBACKEND"] = _matplotlib_backend()
    env["PYTHONIOENCODING"] = "utf-8"
    if args.device == "cpu":
        env["LLM_LAB_DEVICE"] = "cpu"
    else:
        env.pop("LLM_LAB_DEVICE", None)

    kernel = (
        kernelspec_name(nbformat.read(target, as_version=4))
        or DEFAULT_KERNEL
    )
    command = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        f"--ExecutePreprocessor.timeout={args.timeout}",
        f"--ExecutePreprocessor.kernel_name={kernel}",
        "--ExecutePreprocessor.allow_errors=False",
    ]
    command += ["--inplace"] if not args.no_inplace else ["--stdout"]

    started = time.perf_counter()
    timeout = args.timeout + 90
    context = GpuLock(REPO_ROOT / "artifacts" / ".gpu.lock") if args.device == "gpu" else None

    try:
        if context is not None:
            context.__enter__()
        try:
            proc = subprocess.run(
                command + [str(target)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        finally:
            if context is not None:
                context.__exit__(None, None, None)
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - started
        print(f"TIMEOUT after {elapsed:.1f}s (limit {timeout}s): {target}")
        return 1

    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        print(f"FAILED in {elapsed:.1f}s: {target}")
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        for line in tail[-25:]:
            print(f"  {line}")
        return proc.returncode
    print(f"EXECUTED {target} in {elapsed:.1f}s "
          f"(device={args.device}, timeout/cell={args.timeout}s)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="nbformat-backed notebook authoring/QA CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="Create an empty notebook with kernel metadata")
    p.add_argument("path", type=Path)
    p.add_argument("--kernel", default=DEFAULT_KERNEL)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("append-batch", help="Append cells from a JSON spec")
    p.add_argument("path", type=Path)
    p.add_argument("--from-json", type=Path, required=True)
    p.set_defaults(func=cmd_append_batch)

    p = sub.add_parser("replace-cell", help="Replace one cell's source")
    p.add_argument("path", type=Path)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--from-file", type=Path, required=True)
    p.add_argument("--type", choices=["markdown", "code"], default=None)
    p.set_defaults(func=cmd_replace_cell)

    p = sub.add_parser("insert-cell", help="Insert one cell at an index")
    p.add_argument("path", type=Path)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--type", choices=["markdown", "code"], required=True)
    p.add_argument("--from-file", type=Path, required=True)
    p.set_defaults(func=cmd_insert_cell)

    p = sub.add_parser("delete-cell", help="Delete one cell by index")
    p.add_argument("path", type=Path)
    p.add_argument("--index", type=int, required=True)
    p.set_defaults(func=cmd_delete_cell)

    p = sub.add_parser("read-outputs", help="Show executed outputs per code cell")
    p.add_argument("path", type=Path)
    p.add_argument("--cell", type=int, default=None)
    p.add_argument("--max-chars", type=int, default=2000)
    p.set_defaults(func=cmd_read_outputs)

    p = sub.add_parser("stats", help="Teaching-depth and hygiene statistics")
    p.add_argument("path", type=Path)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("validate", help="Schema, kernel, traceback, execution checks")
    p.add_argument("path", type=Path)
    p.add_argument("--require-executed", action="store_true")
    p.add_argument("--kernel", default=DEFAULT_KERNEL)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("execute", help="Execute a notebook top-to-bottom")
    p.add_argument("path", type=Path)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--timeout", type=int, default=60, help="Per-cell timeout (seconds)")
    p.add_argument("--no-inplace", action="store_true",
                   help="Execute without writing outputs back to the notebook")
    p.set_defaults(func=cmd_execute)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
