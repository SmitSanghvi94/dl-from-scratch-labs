#!/usr/bin/env python3
"""
Static Hygiene & Reproducibility Auditor for Jupyter Notebooks (.ipynb).
Uses Python standard library only (Python 3.8+).

Usage:
    python audit_notebook.py path/to/notebook.ipynb
    python audit_notebook.py path/to/folder_of_notebooks/
"""

import ast
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


PREPROCESSOR_PATTERN = re.compile(
    r"\b(StandardScaler|MinMaxScaler|RobustScaler|MaxAbsScaler|Normalizer|"
    r"SimpleImputer|KNNImputer|IterativeImputer|OneHotEncoder|OrdinalEncoder|"
    r"TargetEncoder|TfidfVectorizer|CountVectorizer|PCA|TruncatedSVD|SMOTE)\b"
)
SPLIT_CALL_PATTERN = re.compile(r"\btrain_test_split\s*\(")
TEST_FIT_PATTERN = re.compile(
    r"\.fit(?:_transform)?\s*\([^)]*\b(?:X_test|x_test|test_df|df_test|test_data|X_val|x_val|val_df)\b"
)
SEED_PATTERN = re.compile(
    r"(random_state\s*=|np\.random\.seed|np\.random\.default_rng|"
    r"random\.seed|torch\.manual_seed|torch\.cuda\.manual_seed|"
    r"set_seed\s*\(|tf\.random\.set_seed|keras\.utils\.set_random_seed)"
)
STARTER_CELL_PATTERN = re.compile(r"^\s*#\s*Your code here\b", re.MULTILINE | re.IGNORECASE)
STOCHASTIC_PATTERN = re.compile(
    r"\b(train_test_split|KFold|StratifiedKFold|RandomForest|GradientBoosting|"
    r"SGDClassifier|SGDRegressor|MLPClassifier|MLPRegressor|KMeans|TSNE|UMAP|"
    r"np\.random\.|random\.|torch\.nn|tf\.keras|DataLoader)\b"
)
ABS_PATH_PATTERN = re.compile(
    r"""['"]((?:/Users/|/home/|[A-Za-z]:\\Users\\)[^'"]+)['"]"""
)
SECRET_PATTERN = re.compile(
    r"""(?i)\b(api_key|openai_api_key|anthropic_api_key|hf_token|secret_key|password)\s*=\s*['"][A-Za-z0-9_\-]{12,}['"]"""
)


def cell_source_text(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def strip_magic_lines(code: str) -> str:
    """Comment out IPython magics/shell escapes so Python's AST parser can inspect the cell."""
    cleaned = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!", "?")):
            cleaned.append(f"# {line}")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def audit_notebook(nb_path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (severity, location, message) findings."""
    findings: List[Tuple[str, str, str]] = []

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [("CRITICAL", "File", f"Could not parse JSON: {exc}")]

    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]

    if not code_cells:
        findings.append(("INFO", "Notebook", "No code cells found."))
        return findings

    exec_counts: List[Tuple[int, int]] = []
    unexecuted_cells: List[int] = []
    starter_cells: List[int] = []
    has_any_seed = False
    uses_stochastic = False
    first_split_cell = None
    pre_split_fit_cells: List[int] = []
    total_output_bytes = 0

    for idx, cell in enumerate(code_cells, start=1):
        code = cell_source_text(cell)
        if not code.strip():
            continue

        loc = f"Code Cell #{idx}"
        ec = cell.get("execution_count")
        if ec is None:
            if STARTER_CELL_PATTERN.search(code):
                starter_cells.append(idx)
            else:
                unexecuted_cells.append(idx)
        elif isinstance(ec, int):
            exec_counts.append((idx, ec))

        if SEED_PATTERN.search(code):
            has_any_seed = True
        if STOCHASTIC_PATTERN.search(code):
            uses_stochastic = True

        # Detect train_test_split(...) calls vs preprocessor .fit/.fit_transform(...)
        split_match = SPLIT_CALL_PATTERN.search(code)
        fit_match = re.search(r"\.fit(?:_transform)?\s*\(", code)
        fit_pos = fit_match.start() if fit_match else -1
        has_preproc = bool(PREPROCESSOR_PATTERN.search(code)) and "Pipeline" not in code

        if split_match and first_split_cell is None:
            first_split_cell = idx
            if has_preproc and fit_pos != -1 and fit_pos < split_match.start():
                pre_split_fit_cells.append(idx)
        elif first_split_cell is None and has_preproc and fit_pos != -1:
            pre_split_fit_cells.append(idx)

        # Direct fit / fit_transform on test/val data
        if TEST_FIT_PATTERN.search(code):
            findings.append((
                "CRITICAL",
                loc,
                "Possible data leakage: `.fit()` or `.fit_transform()` called on a test/validation variable. Use `.transform()` only.",
            ))

        # Hardcoded secrets
        if SECRET_PATTERN.search(code):
            findings.append((
                "CRITICAL",
                loc,
                "Possible hardcoded API key or secret detected. Load credentials from environment variables instead.",
            ))

        # Hardcoded local absolute paths
        path_match = ABS_PATH_PATTERN.search(code)
        if path_match:
            findings.append((
                "WARNING",
                loc,
                f"Hardcoded machine-specific path `{path_match.group(1)}`. Use relative paths or `pathlib.Path`.",
            ))

        # AST-based checks (star imports)
        try:
            tree = ast.parse(strip_magic_lines(code))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if any(alias.name == "*" for alias in node.names):
                        findings.append((
                            "WARNING",
                            loc,
                            f"Wildcard import `from {node.module or ''} import *` pollutes notebook namespace.",
                        ))
        except SyntaxError:
            pass

        # Output size check
        outputs = cell.get("outputs", [])
        out_size = len(json.dumps(outputs).encode("utf-8"))
        total_output_bytes += out_size
        if out_size > 150_000:
            findings.append((
                "INFO",
                loc,
                f"Large saved cell output ({out_size // 1024} KB). Review whether it can be simplified. "
                "This course commits executed notebooks, so do not strip required outputs.",
            ))

    # Execution order check
    if exec_counts:
        prev_idx, prev_ec = exec_counts[0]
        out_of_order = []
        for idx, ec in exec_counts[1:]:
            if ec <= prev_ec:
                out_of_order.append((idx, ec, prev_idx, prev_ec))
            prev_idx, prev_ec = idx, ec
        if out_of_order:
            details = ", ".join(
                f"Cell #{idx} [In {ec}] after Cell #{p_idx} [In {p_ec}]"
                for idx, ec, p_idx, p_ec in out_of_order[:4]
            )
            findings.append((
                "WARNING",
                "Execution Order",
                f"Non-monotonic execution counts detected ({details}). Run 'Kernel -> Restart & Run All' to verify hidden state.",
            ))

    if unexecuted_cells and exec_counts:
        sample = ", ".join(f"#{i}" for i in unexecuted_cells[:6])
        suffix = "..." if len(unexecuted_cells) > 6 else ""
        findings.append((
            "INFO",
            "Execution State",
            f"{len(unexecuted_cells)} non-empty code cell(s) have no execution count ({sample}{suffix}).",
        ))

    if starter_cells:
        sample = ", ".join(f"#{i}" for i in starter_cells[:6])
        suffix = "..." if len(starter_cells) > 6 else ""
        findings.append((
            "INFO",
            "Starter Cells",
            f"{len(starter_cells)} intentional `# Your code here` starter cell(s) left unexecuted for the learner "
            f"({sample}{suffix}).",
        ))

    # Pre-split preprocessing leakage check
    if first_split_cell is not None and pre_split_fit_cells:
        cells_str = ", ".join(f"#{i}" for i in pre_split_fit_cells)
        findings.append((
            "CRITICAL",
            f"Code Cell(s) {cells_str}",
            f"Preprocessor `.fit_transform()` appears before `train_test_split` (Cell #{first_split_cell}). Fit preprocessors on training data only (or inside a `Pipeline`).",
        ))

    # Reproducibility seed check
    if uses_stochastic and not has_any_seed:
        findings.append((
            "WARNING",
            "Reproducibility",
            "Stochastic ML operations detected, but no random seed (`random_state`, `np.random.seed`, `torch.manual_seed`, etc.) was found.",
        ))

    if total_output_bytes > 500_000:
        findings.append((
            "INFO",
            "Git Hygiene",
            f"Total saved outputs are {total_output_bytes // 1024} KB. Review large outputs; "
            "this course requires executed outputs, so do not strip them automatically.",
        ))

    return findings


def print_report(nb_path: Path, findings: List[Tuple[str, str, str]]) -> int:
    print(f"\n=== Notebook Audit: {nb_path} ===")
    if not findings:
        print("PASS: No hygiene or reproducibility issues detected.")
        return 0

    order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    findings.sort(key=lambda x: order.get(x[0], 99))

    counts: Dict[str, int] = {"CRITICAL": 0, "WARNING": 0, "INFO": 0}
    for sev, loc, msg in findings:
        counts[sev] = counts.get(sev, 0) + 1
        print(f"[{sev}] ({loc}) {msg}")

    if counts["CRITICAL"] > 0:
        verdict = "NEEDS FIXES"
        code = 2
    elif counts["WARNING"] > 0:
        verdict = "PASS WITH WARNINGS"
        code = 1
    else:
        verdict = "PASS"
        code = 0

    print(
        f"\nVerdict: {verdict} "
        f"(Critical: {counts['CRITICAL']}, Warnings: {counts['WARNING']}, Info: {counts['INFO']})"
    )
    return code


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print("Usage: python audit_notebook.py <notebook.ipynb | directory>")
        return 1

    target = Path(argv[1])
    if not target.exists():
        print(f"Error: Path not found: {target}")
        return 1

    notebooks = (
        sorted(target.rglob("*.ipynb"))
        if target.is_dir()
        else [target]
    )
    notebooks = [p for p in notebooks if ".ipynb_checkpoints" not in p.parts]

    if not notebooks:
        print(f"No .ipynb files found under {target}")
        return 1

    worst_exit = 0
    for nb_path in notebooks:
        findings = audit_notebook(nb_path)
        worst_exit = max(worst_exit, print_report(nb_path, findings))
    return worst_exit


if __name__ == "__main__":
    sys.exit(main(sys.argv))
