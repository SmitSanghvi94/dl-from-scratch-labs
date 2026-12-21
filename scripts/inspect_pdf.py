#!/usr/bin/env python
"""Bounded PDF inspection for the two source books in ``books/``.

The PDFs are copyrighted reference material.  No agent should ever extract a whole
book into its context; every read goes through one of these narrow subcommands.

Usage
-----
    uv run python scripts/inspect_pdf.py info   "books/<file>.pdf" [--json]
    uv run python scripts/inspect_pdf.py toc    "books/<file>.pdf" [--max-pages 30] [--json]
    uv run python scripts/inspect_pdf.py pages  "books/<file>.pdf" --start 273 --end 279 [--out FILE]
    uv run python scripts/inspect_pdf.py search "books/<file>.pdf" --query "kv cache" [--start 1] [--end 40]
    uv run python scripts/inspect_pdf.py scan-apis "books/<file>.pdf" \
        --ranges-json artifacts/tmp/book1_ranges.json --out artifacts/tmp/book1_apis.json

Page numbers are always **1-indexed physical PDF pages**, inclusive on both ends.
``pages`` refuses ranges wider than 35 pages unless ``--force`` is supplied, and
``search`` reports physical page numbers so a Scout can map printed pages to PDF
pages reliably.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_PAGES_WITHOUT_FORCE = 35

# Friendly aliases let agents avoid Windows' 260-character path limit.  Long paths
# are opened with the ``\\?\`` extended-length prefix, which bypasses MAX_PATH.
BOOK_ALIASES = {
    "b1": "Build a Large Language Model",
    "book1": "Build a Large Language Model",
    "llm": "Build a Large Language Model",
    "b2": "Build a Reasoning Model",
    "book2": "Build a Reasoning Model",
    "reasoning": "Build a Reasoning Model",
    "dl": "Deep Learning Crash Course",
    "dlc": "Deep Learning Crash Course",
    "dlcc": "Deep Learning Crash Course",
    "crash": "Deep Learning Crash Course",
}
MAX_SAFE_PATH = 240


# ---------------------------------------------------------------------------
# API vocabulary: (name, category).  Patterns are derived from the names so the
# scan stays literal and low-noise.  Keep this list append-only: it doubles as the
# gap-analysis checklist that CURRICULUM.md is generated from.
# ---------------------------------------------------------------------------
API_CATALOG: list[tuple[str, str]] = [
    # --- torch core / factories / math -------------------------------------
    *[
        (name, "torch-core")
        for name in (
            "torch.tensor", "torch.arange", "torch.empty", "torch.zeros", "torch.ones",
            "torch.full", "torch.rand", "torch.randn", "torch.randint", "torch.linspace",
            "torch.eye", "torch.from_numpy", "torch.as_tensor", "torch.manual_seed",
            "torch.normal", "torch.inf", "torch.pi", "torch.isnan", "torch.isfinite",
            "torch.set_printoptions", "torch.compile", "torch.no_grad",
            "torch.inference_mode", "torch.save", "torch.load", "torch.tril", "torch.triu",
            "torch.stack", "torch.cat", "torch.split", "torch.chunk", "torch.roll",
            "torch.sort", "torch.topk", "torch.cumsum", "torch.bincount", "torch.gather",
            "torch.where", "torch.nonzero", "torch.multinomial", "torch.argmax",
            "torch.argmin", "torch.dot", "torch.matmul", "torch.clamp", "torch.abs",
            "torch.exp", "torch.log", "torch.sqrt", "torch.pow", "torch.tanh", "torch.cos",
            "torch.sin", "torch.polar", "torch.bool", "torch.long", "torch.float",
            "torch.bfloat16", "torch.device", "torch.dtype", "torch.Tensor",
        )
    ],
    # --- tensor methods -----------------------------------------------------
    *[
        (name, "tensor-method")
        for name in (
            ".view", ".reshape", ".transpose", ".permute", ".contiguous", ".flatten",
            ".unsqueeze", ".squeeze", ".masked_fill", ".masked_fill_", ".repeat_interleave",
            ".clamp", ".gather", ".topk", ".sort", ".cumsum", ".multinomial", ".bincount",
            ".where", ".nonzero", ".triu", ".tril", ".stack", ".cat", ".mean", ".var",
            ".sum", ".abs", ".exp", ".log", ".sqrt", ".pow", ".tanh", ".dot", ".matmul",
            ".bool", ".long", ".float", ".bfloat16", ".to", ".cpu", ".cuda", ".mps",
            ".xpu", ".eval", ".train", ".zero_grad", ".step", ".backward", ".detach",
            ".item", ".tolist", ".numel", ".requires_grad", ".clone", ".softmax",
            ".log_softmax", ".max", ".min", ".argmax", ".repeat", ".expand", ".narrow",
            ".copy_", ".fill_", ".tie_weights", ".state_dict", ".load_state_dict",
            ".parameters", ".named_parameters", ".named_children", ".register_buffer",
            ".apply", ".grad", ".shape", ".dtype", ".device", ".T",
        )
    ],
    # --- nn / functional / data / optim ------------------------------------
    *[
        (name, "nn-core")
        for name in (
            "nn.Module", "nn.Sequential", "nn.Linear", "nn.ReLU", "nn.GELU", "nn.SiLU",
            "nn.Embedding", "nn.Dropout", "nn.LayerNorm", "nn.MSELoss",
            "nn.CrossEntropyLoss", "nn.Parameter", "nn.ModuleList", "nn.ModuleDict",
            "nn.Identity", "nn.init", "nn.functional", "F.cross_entropy", "F.log_softmax",
            "F.softmax", "F.silu", "F.gelu", "F.rms_norm", "F.scaled_dot_product_attention",
            "kaiming_uniform_", "clip_grad_norm_", "optimizer.param_groups", "param_groups",
        )
    ],
    *[
        (name, "data-optim")
        for name in (
            "Dataset", "DataLoader", "TensorDataset", "collate_fn", "functools.partial",
            "DistributedDataParallel", "DistributedSampler", "mp.spawn",
            "init_process_group", "destroy_process_group", "ignore_index", "num_workers",
            "drop_last", "pin_memory", "batch_size", "map_location", "torch.optim.SGD",
            "torch.optim.AdamW", "AdamW", "lr_scheduler", "weight_decay",
        )
    ],
    # --- ecosystem ----------------------------------------------------------
    *[
        (name, "ecosystem")
        for name in (
            "tiktoken", "safetensors", "huggingface_hub", "hf_hub_download",
            "from_pretrained", "tokenizers", "sympy", "pandas", "matplotlib", "psutil",
            "datasets", "chainlit", "tqdm",
        )
    ],
    # --- concepts that orient the gap matrix (not strictly APIs) -----------
    *[
        (name, "concept")
        for name in (
            "RMSNorm", "rms_norm", "RoPE", "rotary", "SwiGLU", "GQA", "grouped-query",
            "QK-Norm", "qk_norm", "KV cache", "kv_cache", "GRPO", "log_softmax",
            "advantage", "entropy", "KL divergence", "kl_div", "reward", "rollout",
            "distillation", "verifier", "self-consistency", "top-p", "top_k",
        )
    ],
]


def _compile_catalog() -> dict[str, tuple[str, re.Pattern[str]]]:
    compiled: dict[str, tuple[str, re.Pattern[str]]] = {}
    for name, category in API_CATALOG:
        if name.startswith("."):
            pattern = r"\." + re.escape(name[1:]) + r"\b"
        else:
            pattern = r"\b" + re.escape(name) + r"\b"
        compiled[f"{category}:{name}"] = (category, re.compile(pattern))
    return compiled


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------
def _accessible(path_str: str) -> Path:
    """Return an absolute Path, adding the Windows extended-length prefix if needed."""
    absolute = str(Path(path_str).expanduser().absolute())
    if len(absolute) >= MAX_SAFE_PATH and not absolute.startswith("\\\\?\\"):
        absolute = "\\\\?\\" + absolute
    return Path(absolute)


def _books_entries() -> list[os.DirEntry]:
    try:
        return list(os.scandir(REPO_ROOT / "books"))
    except FileNotFoundError:
        return []


def _resolve_in_books(fragment: str) -> Path | None:
    """Match an exact filename first, then a unique case-insensitive substring."""
    entries = _books_entries()
    lowered = fragment.lower()
    exact = [entry for entry in entries if entry.name.lower() == lowered]
    if len(exact) == 1:
        return _accessible(exact[0].path)
    matches = [entry for entry in entries if lowered in entry.name.lower()]
    if len(matches) == 1:
        return _accessible(matches[0].path)
    return None


def resolve_pdf(path_arg: str | Path) -> Path:
    """Resolve a PDF path, a ``books/`` filename, or a short alias (b1/b2/dl)."""
    text = str(path_arg).strip()
    if text.lower() in BOOK_ALIASES:
        found = _resolve_in_books(BOOK_ALIASES[text.lower()])
        if found is not None:
            return found
        raise SystemExit(
            f"PDF for alias {text!r} not found in {REPO_ROOT / 'books'}. "
            f"Known aliases: {sorted(BOOK_ALIASES)}"
        )

    candidate = Path(text).expanduser()
    for path in (candidate, REPO_ROOT / "books" / candidate.name):
        try:
            if path.is_file():
                return _accessible(str(path))
        except OSError:
            pass

    found = _resolve_in_books(candidate.name)
    if found is not None:
        return found
    raise SystemExit(
        f"PDF not found: {text}  (looked in {candidate} and {REPO_ROOT / 'books'})"
    )


def open_reader(path: Path):
    from pypdf import PdfReader

    try:
        return PdfReader(str(path))
    except Exception as exc:  # pragma: no cover - corrupt/missing file
        raise SystemExit(f"Could not open PDF {path}: {exc}") from exc


def page_text(reader, index: int) -> str:
    """Extract text for a 0-based page index, tolerating malformed pages."""
    try:
        return reader.pages[index].extract_text() or ""
    except Exception as exc:  # pragma: no cover - defensive
        return f"<<<extraction error on page {index + 1}: {exc}>>>"


def total_pages(reader) -> int:
    return len(reader.pages)


def flatten_outline(reader) -> list[dict]:
    """Flatten PDF bookmarks into ``[{level,title,page}]`` with 1-indexed pages."""
    rows: list[dict] = []

    def visit(items, level: int) -> None:
        for item in items:
            if isinstance(item, list):
                visit(item, level + 1)
                continue
            try:
                title = str(item.title).strip()
                page = reader.get_destination_page_number(item) + 1
            except Exception:
                continue
            rows.append({"level": level, "title": title, "page": page})

    try:
        visit(reader.outline, 0)
    except Exception:
        return []
    return rows


def rel_path(path: Path) -> str:
    raw = str(path)
    if raw.startswith("\\\\?\\"):
        raw = raw[4:]
    candidate = Path(raw)
    try:
        return candidate.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return candidate.as_posix()


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------
def cmd_info(args: argparse.Namespace) -> int:
    path = resolve_pdf(args.pdf)
    reader = open_reader(path)
    meta = reader.metadata or {}
    outline = flatten_outline(reader)
    payload = {
        "filename": path.name,
        "path": str(path),
        "relative_path": rel_path(path),
        "total_pages": total_pages(reader),
        "metadata": {
            key[1:].lower(): str(meta.get(key, ""))
            for key in ("/Title", "/Author", "/Creator", "/Producer", "/CreationDate")
            if meta.get(key)
        },
        "bookmarks": outline,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("=" * 78)
    print(f"FILE        : {payload['relative_path']}")
    print(f"PAGES       : {payload['total_pages']}")
    print(f"BOOKMARKS   : {len(outline)}")
    for key, value in payload["metadata"].items():
        print(f"{key.upper():<12}: {value}")
    if outline:
        print("\n--- bookmarks (1-indexed physical pages) ---")
        for row in outline[:200]:
            print(f"{'  ' * row['level']}{row['title']}  ....  p.{row['page']}")
        if len(outline) > 200:
            print(f"... {len(outline) - 200} more bookmark entries (use --json)")
    print("=" * 78)
    return 0


# ---------------------------------------------------------------------------
# toc
# ---------------------------------------------------------------------------
def estimate_offset(reader, limit: int = 30) -> dict:
    """Estimate physical_page - printed_page by reading printed folios.

    Many PDFs print the folio as the first or last standalone line of a page.
    Returned samples let a Scout verify the offset on real chapter starts instead
    of trusting a single line.
    """
    samples: list[dict] = []
    for index in range(min(limit, total_pages(reader))):
        lines = [ln.strip() for ln in page_text(reader, index).splitlines() if ln.strip()]
        for line in (lines[:1] + lines[-2:]):
            match = re.fullmatch(r"(\d{1,4})", line)
            if not match:
                continue
            printed = int(match.group(1))
            if 1 <= printed <= 2000:
                samples.append(
                    {
                        "physical_page": index + 1,
                        "printed_page": printed,
                        "offset": index + 1 - printed,
                    }
                )
                break
    if not samples:
        return {"estimate": None, "samples": [], "note": "no printed folios detected"}
    counts = Counter(sample["offset"] for sample in samples)
    best, hits = counts.most_common(1)[0]
    return {
        "estimate": best,
        "confidence": f"{hits}/{len(samples)} sampled pages",
        "samples": samples,
        "note": "physical = printed + offset; front matter and appendices may differ",
    }


def cmd_toc(args: argparse.Namespace) -> int:
    path = resolve_pdf(args.pdf)
    reader = open_reader(path)
    n_pages = total_pages(reader)
    limit = max(1, min(args.max_pages, n_pages))
    pages = [
        {"page": index + 1, "text": page_text(reader, index)}
        for index in range(limit)
    ]
    offset = estimate_offset(reader, limit)
    outline = flatten_outline(reader)
    payload = {
        "filename": path.name,
        "relative_path": rel_path(path),
        "total_pages": n_pages,
        "max_pages": limit,
        "offset_estimate": offset,
        "bookmark_outline": outline,
        "pages": pages,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("=" * 78)
    print(f"TABLE OF CONTENTS -> {payload['relative_path']}  ({n_pages} pages)")
    print("=" * 78)
    print("--- printed-to-physical page offset ---")
    print(f"estimate: {offset['estimate']}  ({offset.get('confidence', 'n/a')})")
    print(offset["note"])
    if outline:
        print("\n--- PDF bookmark outline ---")
        for row in outline[:250]:
            print(f"{'  ' * row['level']}{row['title']}  ....  p.{row['page']}")
    else:
        print("\n--- no PDF bookmarks; showing front-matter text ---")
    print(f"\n--- front matter (physical pages 1-{limit}) ---")
    for page in pages:
        print(f"\n=== PDF PAGE {page['page']} ===")
        print(page["text"].strip())
    return 0


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def cmd_pages(args: argparse.Namespace) -> int:
    path = resolve_pdf(args.pdf)
    reader = open_reader(path)
    n_pages = total_pages(reader)
    start, end = args.start, args.end
    if start < 1 or end > n_pages or start > end:
        raise SystemExit(f"Invalid range {start}-{end}: book has 1..{n_pages} pages.")
    width = end - start + 1
    if width > MAX_PAGES_WITHOUT_FORCE and not args.force:
        raise SystemExit(
            f"Refusing to extract {width} pages (limit {MAX_PAGES_WITHOUT_FORCE}). "
            "Narrow the range or pass --force."
        )
    chunks = []
    for page_no in range(start, end + 1):
        chunks.append(f"=== PDF PAGE {page_no} ===")
        chunks.append(page_text(reader, page_no - 1).strip())
        chunks.append("")
    text = "\n".join(chunks)
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {width} pages ({start}-{end}) -> {out}")
    else:
        print(text)
    return 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def cmd_search(args: argparse.Namespace) -> int:
    path = resolve_pdf(args.pdf)
    reader = open_reader(path)
    n_pages = total_pages(reader)
    start = max(1, args.start)
    end = min(args.end or n_pages, n_pages)
    try:
        regex = re.compile(args.query, re.IGNORECASE)
    except re.error as exc:
        raise SystemExit(f"Bad --query regex {args.query!r}: {exc}") from exc

    hits: list[dict] = []
    for page_no in range(start, end + 1):
        text = page_text(reader, page_no - 1)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                snippet = " ".join(line.split())
                if len(snippet) > 220:
                    snippet = snippet[:217] + "..."
                hits.append({"page": page_no, "line": line_no, "snippet": snippet})
                if len(hits) >= args.max_hits:
                    break
        if len(hits) >= args.max_hits:
            break

    payload = {
        "filename": path.name,
        "query": args.query,
        "scanned": {"start": start, "end": end},
        "total_hits": len(hits),
        "truncated": len(hits) >= args.max_hits,
        "hits": hits,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    for hit in hits:
        print(f"p.{hit['page']:<5} L{hit['line']:<4} {hit['snippet']}")
    print(f"\n{len(hits)} hit(s) for {args.query!r} in pages {start}-{end} "
          f"of {path.name}")
    return 0


# ---------------------------------------------------------------------------
# scan-apis
# ---------------------------------------------------------------------------
def _normalise_ranges(raw) -> dict[str, tuple[int, int]]:
    """Accept {id:[s,e]}, {"sections":{...}} or [{id,page_start,page_end}]."""
    if isinstance(raw, dict) and isinstance(raw.get("sections"), dict):
        raw = raw["sections"]
    result: dict[str, tuple[int, int]] = {}
    if isinstance(raw, dict):
        for section_id, value in raw.items():
            if isinstance(value, dict):
                start = value.get("page_start")
                end = value.get("page_end")
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                start, end = value
            else:
                raise SystemExit(f"Bad range for section {section_id!r}: {value!r}")
            if start is None or end is None:
                raise SystemExit(f"Section {section_id!r} needs page_start/page_end.")
            result[str(section_id)] = (int(start), int(end))
    elif isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict) or "id" not in entry:
                raise SystemExit("List ranges need {id, page_start, page_end} objects.")
            result[str(entry["id"])] = (int(entry["page_start"]), int(entry["page_end"]))
    else:
        raise SystemExit("--ranges-json must hold a mapping of section -> [start, end].")
    for section_id, (start, end) in result.items():
        if start < 1 or start > end:
            raise SystemExit(f"Section {section_id!r} has invalid range {start}-{end}.")
    return result


def cmd_scan_apis(args: argparse.Namespace) -> int:
    path = resolve_pdf(args.pdf)
    ranges_file = Path(args.ranges_json).expanduser()
    if not ranges_file.is_file():
        raise SystemExit(f"Ranges JSON not found: {ranges_file}")
    try:
        ranges = _normalise_ranges(json.loads(ranges_file.read_text(encoding="utf-8-sig")))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Ranges JSON is not valid JSON: {exc}") from exc

    reader = open_reader(path)
    n_pages = total_pages(reader)
    compiled = _compile_catalog()
    text_cache: dict[int, str] = {}
    sections: dict[str, dict] = {}
    first_appearance: dict[str, dict] = {}

    for section_id, (start, end) in ranges.items():
        start = max(1, start)
        end = min(end, n_pages)
        hits: dict[str, dict] = {}
        for page_no in range(start, end + 1):
            if page_no not in text_cache:
                text_cache[page_no] = page_text(reader, page_no - 1)
            text = text_cache[page_no]
            if not text:
                continue
            for key, (category, regex) in compiled.items():
                name = key.split(":", 1)[1]
                matches = len(regex.findall(text))
                if not matches:
                    continue
                entry = hits.setdefault(
                    name, {"category": category, "count": 0, "pages": []}
                )
                entry["count"] += matches
                if not entry["pages"] or entry["pages"][-1] != page_no:
                    entry["pages"].append(page_no)
        sections[section_id] = {
            "page_start": start,
            "page_end": end,
            "api_count": len(hits),
            "hits": dict(sorted(hits.items(), key=lambda item: item[0].lower())),
        }
        for name, entry in hits.items():
            current = first_appearance.get(name)
            if current is None or entry["pages"][0] < current["page"]:
                first_appearance[name] = {
                    "section": section_id,
                    "page": entry["pages"][0],
                    "category": entry["category"],
                }

    payload = {
        "filename": path.name,
        "relative_path": rel_path(path),
        "total_pages": n_pages,
        "ranges": {key: list(value) for key, value in ranges.items()},
        "sections": sections,
        "first_appearance_by_api": dict(
            sorted(first_appearance.items(), key=lambda item: item[1]["page"])
        ),
        "apis_detected": len(first_appearance),
    }

    print("=" * 78)
    print(f"API SCAN -> {payload['relative_path']}  ({n_pages} pages)")
    print(f"{payload['apis_detected']} unique API tokens across {len(sections)} sections")
    print("=" * 78)
    for section_id, data in sections.items():
        print(f"\n## {section_id}  (pages {data['page_start']}-{data['page_end']}, "
              f"{data['api_count']} tokens)")
        for name, entry in data["hits"].items():
            preview = ", ".join(str(page) for page in entry["pages"][:8])
            if len(entry["pages"]) > 8:
                preview += ", ..."
            print(f"  p.{entry['pages'][0]:<5} {name:<32} x{entry['count']:<4} [{preview}]")
    print("\n## first appearance by API")
    for name, entry in payload["first_appearance_by_api"].items():
        print(f"  p.{entry['page']:<5} {name:<32} {entry['section']}")

    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved structured scan -> {out}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bounded PDF inspector for books/*.pdf",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="Page count, metadata, bookmarks")
    p.add_argument("pdf")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("toc", help="Front matter + outline + offset estimate")
    p.add_argument("pdf")
    p.add_argument("--max-pages", type=int, default=30)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_toc)

    p = sub.add_parser("pages", help="Extract an exact 1-indexed page range")
    p.add_argument("pdf")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--force", action="store_true",
                   help=f"Allow ranges wider than {MAX_PAGES_WITHOUT_FORCE} pages")
    p.set_defaults(func=cmd_pages)

    p = sub.add_parser("search", help="Regex search lines, reporting physical pages")
    p.add_argument("pdf")
    p.add_argument("--query", required=True)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--max-hits", type=int, default=50)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("scan-apis", help="Scan section ranges for PyTorch/library APIs")
    p.add_argument("pdf")
    p.add_argument("--ranges-json", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_scan_apis)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
