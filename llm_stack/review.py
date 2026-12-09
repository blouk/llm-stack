"""Dynamic parallel multi-GPU chunked code review with AST outlines and ground-truth synthesis."""

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from .core import (
    RUN_DIR,
    RequestCancelled,
    ensure_dirs,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_get_json,
    http_is_up,
    http_post_json,
    is_enabled,
    load_config,
    normalize_model_name,
    router_url,
)
from .nodes import _resolve_target_meta, ensure_router_running

# --- DYNAMIC MULTI-MACHINE PARALLEL CODE REVIEW ---

REVIEW_LENSES = [
    (
        "Bugs & edge cases",
        "logic bugs, edge cases, error handling, resource or process leaks",
    ),
    (
        "Security & architecture",
        "security vulnerabilities, input validation, networking, concurrency/race conditions, and design quality",
    ),
    (
        "Performance & reliability",
        "bottlenecks, timeouts, streaming/memory behavior, and fault resilience",
    ),
    (
        "Maintainability & portability",
        "readability, Linux/WSL portability, configuration handling, and technical debt",
    ),
]


def _model_review_score(model_name, role_name="", deep=False):
    text = f"{role_name} {model_name}".lower()
    m = re.search(r"(\d+(?:\.\d+)?)b\b", text)
    if m:
        size = float(m.group(1))
    elif "glm-4" in text or "glm4" in text:
        size = 30.0
    else:
        size = 7.0
    if not deep:
        # Favor models that stay fast in VRAM (7B-9B sweet spot); penalize slow CPU-offload 14B+ unless --deep
        if size > 10.0:
            score = 6.0 - (size - 10.0) * 0.2
        else:
            score = size
    else:
        score = size
    if "coder" in text or "code" in text:
        score += 3.0
    if "16k" in text:
        score += 1.0
    if deep and "architect" in text:
        score += 2.0
    if "uncensored" in text:
        score -= 2.0
    if "embed" in text:
        score -= 100.0
    return score


def _probe_online_backends(cfg):
    backends = cfg.get("backends", {})
    online = {}

    def _probe(name, binfo):
        tags = http_get_json(f"{binfo['url']}/api/tags", timeout=2.0)
        return name, tags

    enabled_items = [(n, b) for n, b in backends.items() if is_enabled(b)]
    if not enabled_items:
        return online

    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(_probe, n, b) for n, b in enabled_items]
        for fut in as_completed(futs):
            name, tags = fut.result()
            if tags is not None:
                online[name] = [m["name"] for m in tags.get("models", [])]
            else:
                print(f"[skip] Node '{name}' offline (ignored)")
    return online


def _discover_reviewers(cfg, explicit_roles=None, deep=False):
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    online = _probe_online_backends(cfg)
    reviewers = []

    if explicit_roles:
        for req in explicit_roles:
            if req in roles:
                rinfo = roles[req]
                bname = rinfo["backend"]
                model = rinfo["model"]
                ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": ctx})
                else:
                    print(f"[skip] Role '{req}' skipped (node '{bname}' offline or disabled)")
            elif "/" in req:
                bname, model = req.split("/", 1)
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": 8192})
                else:
                    print(f"[skip] Target '{req}' skipped (node '{bname}' offline or disabled)")
            else:
                print(f"[skip] Unknown role '{req}'")
        return reviewers

    # Auto-pick the best reviewer on every live machine
    for bname, binfo in backends.items():
        if bname not in online:
            continue
        installed = online[bname]
        if not installed:
            print(f"[skip] Node '{bname}' online but has no installed models")
            continue
        installed_norm = {normalize_model_name(m) for m in installed}

        # 1. Explicit per-node review_role override if configured
        pref_role = binfo.get("review_role")
        if pref_role and pref_role in roles and roles[pref_role]["backend"] == bname:
            rinfo = roles[pref_role]
            if rinfo.get("model") in installed or normalize_model_name(rinfo.get("model", "")) in installed_norm:
                ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
                reviewers.append(
                    {"node": bname, "target": pref_role, "model": rinfo["model"], "ctx": ctx}
                )
                continue

        # 2. Best role configured for this machine whose model is installed
        auto_targets = set(((cfg.get("pools") or {}).get("auto") or {}).get("targets") or [])
        node_roles = [
            (rname, rinfo)
            for rname, rinfo in roles.items()
            if rinfo.get("backend") == bname
            and (
                rinfo.get("model") in installed
                or normalize_model_name(rinfo.get("model", "")) in installed_norm
            )
        ]
        if node_roles:
            def _role_rank(item):
                rname, rinfo = item
                score = _model_review_score(rinfo["model"], rname, deep=deep)
                # Prefer auto-configured / Zero-Swap resident roles on ties (e.g. lou-coder over legacy lou-7b)
                if rname in auto_targets:
                    score += 0.2
                elif rinfo.get("tier"):
                    score += 0.1
                return score

            best_rname, best_rinfo = max(node_roles, key=_role_rank)
            ctx = int(best_rinfo.get("options", {}).get("num_ctx", 8192))
            reviewers.append(
                {"node": bname, "target": best_rname, "model": best_rinfo["model"], "ctx": ctx}
            )
            continue

        # 3. Fallback: best installed model directly via <node>/<model>
        best_model = max(installed, key=lambda m: _model_review_score(m, deep=deep))
        reviewers.append(
            {"node": bname, "target": f"{bname}/{best_model}", "model": best_model, "ctx": 8192}
        )

    return reviewers


REVIEW_IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    "run",
    "logs",
}

REVIEW_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".bin", ".o", ".a",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".wav", ".avi",
    ".sqlite", ".db", ".gguf", ".safetensors", ".pt", ".pth",
}

REVIEW_CODE_EXTS = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".go", ".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".java", ".kt", ".kts", ".cs", ".rb", ".php", ".swift", ".scala",
    ".lua", ".sql", ".sh", ".bash", ".zsh", ".fish", ".ps1",
    ".html", ".css", ".scss", ".sass", ".less", ".vue", ".svelte",
}

REVIEW_DOC_EXTS = {
    ".md", ".markdown", ".rst", ".txt", ".adoc", ".org",
}


def _review_file_priority(rel, full):
    """Order directory files so source code is prioritized before config and docs."""
    base = os.path.basename(rel)
    base_lower = base.lower()
    _, ext = os.path.splitext(base_lower)
    if base.startswith(".") or ext in REVIEW_DOC_EXTS or base_lower.startswith("license"):
        return 2
    if ext in REVIEW_CODE_EXTS or (not ext and os.access(full, os.X_OK)):
        return 0
    return 1


def _is_binary_file(path):
    _, ext = os.path.splitext(path.lower())
    if ext in REVIEW_BINARY_EXTS:
        return True
    try:
        with open(path, "rb") as f:
            sample = f.read(4096)
        return b"\x00" in sample
    except OSError:
        return True


def _iter_directory_files(dirpath, exts=None):
    norm_exts = None
    if exts:
        norm_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}

    abs_dir = os.path.abspath(dirpath)
    rel_paths = None

    # Prefer git ls-files inside a git repository to automatically respect .gitignore
    try:
        probe = subprocess.run(
            ["git", "-C", abs_dir, "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip() == "true":
            ls_proc = subprocess.run(
                ["git", "-C", abs_dir, "ls-files", "--cached", "--others", "--exclude-standard"],
                capture_output=True,
                text=True,
            )
            if ls_proc.returncode == 0:
                rel_paths = [p for p in ls_proc.stdout.splitlines() if p.strip()]
    except FileNotFoundError:
        rel_paths = None

    if rel_paths is None:
        rel_paths = []
        for root, dirs, files in os.walk(abs_dir):
            dirs[:] = sorted(
                d for d in dirs if d not in REVIEW_IGNORE_DIRS and not d.startswith(".")
            )
            for fname in sorted(files):
                full = os.path.join(root, fname)
                rel_paths.append(os.path.relpath(full, abs_dir))

    results = []
    for rel in sorted(set(rel_paths)):
        full = os.path.join(abs_dir, rel)
        if not os.path.isfile(full):
            continue
        if norm_exts is not None:
            _, ext = os.path.splitext(rel.lower())
            if ext not in norm_exts:
                continue
        if _is_binary_file(full):
            continue
        results.append((rel, full))
    results.sort(key=lambda item: (_review_file_priority(item[0], item[1]), item[0]))
    return results


REVIEW_BOUNDARY_RE = re.compile(
    r"^(?:\s*\d+\s*\|\s*)?"
    r"(?:def |async def |class |function |export |func |fn |struct |impl |interface |type |public |private |protected |## |diff --git )"
)
LINE_NUM_PREFIX_RE = re.compile(r"^\s*(\d+)\s*\|\s?")
FINDING_LINE_RE = re.compile(
    r"(?:\*\*([^*]+?)\*\*|([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+))\s*\(\s*Lines?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*\)",
    re.IGNORECASE,
)


def _strip_line_numbers(numbered_text):
    """Strip '  12 | ' prefixes added for review prompts back to raw source."""
    return "\n".join(LINE_NUM_PREFIX_RE.sub("", line, count=1) for line in numbered_text.splitlines())


def _extract_file_outline(name, numbered_text, max_chars=900):
    """Build a compact symbol/line outline (AST for Python, regex fallback otherwise)."""
    if not numbered_text or name in ("git diff", "stdin"):
        return ""

    entries = []
    if name.lower().endswith((".py", ".pyi")):
        raw = _strip_line_numbers(numbered_text)
        try:
            tree = ast.parse(raw)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    entries.append(f"{prefix} {node.name} (L{node.lineno}-{end_ln})")
                elif isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    methods = [
                        f"{m.name}(L{m.lineno})"
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if methods:
                        m_str = ", ".join(methods[:12])
                        if len(methods) > 12:
                            m_str += f", +{len(methods) - 12} more"
                        entries.append(f"class {node.name} (L{node.lineno}-{end_ln}): {m_str}")
                    else:
                        entries.append(f"class {node.name} (L{node.lineno}-{end_ln})")
        except SyntaxError:
            entries = []

    if not entries:
        for idx, line in enumerate(numbered_text.splitlines(), 1):
            if REVIEW_BOUNDARY_RE.match(line):
                m = LINE_NUM_PREFIX_RE.match(line)
                ln = int(m.group(1)) if m else idx
                clean = LINE_NUM_PREFIX_RE.sub("", line, count=1).strip()
                if len(clean) > 72:
                    clean = clean[:69] + "..."
                entries.append(f"L{ln}: {clean}")

    if not entries:
        return ""

    out = []
    used = 0
    for idx, entry in enumerate(entries):
        if used + len(entry) + 2 > max_chars:
            rem = len(entries) - idx
            if rem > 0:
                out.append(f"... (+{rem} more)")
            break
        out.append(entry)
        used += len(entry) + 2
    return "; ".join(out)


def _build_ground_truth_context(items, findings_blocks, max_chars=4500):
    """Build file outlines + exact verbatim excerpts around cited line numbers for synthesis verification."""
    by_name = {}
    by_base = {}
    base_counts = {}
    for name, numbered_text in items:
        lines = numbered_text.splitlines()
        by_name[name] = (numbered_text, lines)
        base = os.path.basename(name)
        base_counts[base] = base_counts.get(base, 0) + 1
        by_base[base] = name

    def _resolve_name(raw_name):
        cand = raw_name.strip().strip("`")
        if cand in by_name:
            return cand
        norm = cand.lstrip("./")
        if norm in by_name:
            return norm
        base = os.path.basename(cand)
        if base_counts.get(base) == 1 and base in by_base:
            return by_base[base]
        return None

    sections = []
    used = 0

    # 1. Compact file outlines for all reviewed files
    outline_lines = []
    for name, (numbered_text, lines) in by_name.items():
        outline = _extract_file_outline(name, numbered_text, max_chars=700)
        if outline:
            outline_lines.append(f"- {name} ({len(lines)} lines): {outline}")
        else:
            outline_lines.append(f"- {name} ({len(lines)} lines)")
    if outline_lines:
        outline_blk = "=== FILE OUTLINES ===\n" + "\n".join(outline_lines)
        sections.append(outline_blk)
        used += len(outline_blk) + 2

    # 2. Extract cited (file, line) ranges from raw findings
    cited_windows = {}
    invalid_notes = []
    seen_invalid = set()
    all_raw = "\n".join(findings_blocks)
    for m in FINDING_LINE_RE.finditer(all_raw):
        fname_raw = m.group(1) or m.group(2) or ""
        resolved = _resolve_name(fname_raw)
        if not resolved:
            continue
        start_ln = int(m.group(3))
        end_ln = int(m.group(4)) if m.group(4) else start_ln
        total_lines = len(by_name[resolved][1])
        if start_ln < 1 or start_ln > total_lines:
            key = (resolved, start_ln)
            if key not in seen_invalid:
                seen_invalid.add(key)
                invalid_notes.append(
                    f"- INVALID LINE CITATION: {resolved} has only {total_lines} lines (line {start_ln} does not exist)."
                )
            continue
        win_start = max(1, start_ln - 3)
        win_end = min(total_lines, max(start_ln, end_ln) + 3)
        cited_windows.setdefault(resolved, []).append((win_start, win_end))

    if invalid_notes:
        inv_blk = "=== INVALID CITATIONS ===\n" + "\n".join(invalid_notes[:12])
        sections.append(inv_blk)
        used += len(inv_blk) + 2

    # 3. Merge overlapping line windows per file and include verbatim ground-truth code
    for fname, windows in cited_windows.items():
        windows.sort()
        merged_wins = []
        for ws, we in windows:
            if merged_wins and ws <= merged_wins[-1][1] + 2:
                merged_wins[-1] = (merged_wins[-1][0], max(merged_wins[-1][1], we))
            else:
                merged_wins.append((ws, we))

        _, file_lines = by_name[fname]
        for ws, we in merged_wins:
            excerpt = "\n".join(file_lines[ws - 1 : we])
            blk = f"=== VERBATIM EXCERPT: {fname} (lines {ws}-{we}) ===\n{excerpt}"
            if used + len(blk) + 2 > max_chars:
                break
            sections.append(blk)
            used += len(blk) + 2

    return "\n\n".join(sections)


def _compute_chunk_budget(reviewers, explicit_chunk_size=None, explicit_max_chars=None, no_chunk=False):
    """Compute a safe per-chunk character budget based on active reviewers' num_ctx."""
    if explicit_chunk_size is not None:
        return max(2000, explicit_chunk_size)
    if explicit_max_chars is not None:
        return max(2000, explicit_max_chars)
    if no_chunk:
        return 28000
    min_ctx = min((r.get("ctx", 8192) for r in reviewers), default=8192)
    usable_tokens = max(2048, min_ctx - 2500)
    # ~3.0 chars/token for line-numbered code; cap at 24k chars to keep local 7B-14B models sharp
    return max(8000, min(24000, int(usable_tokens * 3.0)))


def _split_large_item(name, numbered_text, max_chars, overlap_lines=10):
    """Split an oversized numbered file/diff into overlapping line-aligned chunks with a symbol outline."""
    lines = numbered_text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return [{
            "label": name,
            "files": [name],
            "text": f"=== FILE: {name} ===\n",
            "partial_file": False,
        }]

    outline = _extract_file_outline(name, numbered_text, max_chars=min(900, max(250, max_chars // 12)))
    outline_prefix = f"[File outline — all symbols in {name}: {outline}]\n" if outline else ""

    header_reserve = (
        len(f"=== FILE: {name} (lines {total_lines}-{total_lines} of {total_lines}) ===\n")
        + len(outline_prefix)
        + 16
    )
    body_budget = max(1000, max_chars - header_reserve)

    slices = []
    start = 0
    while start < total_lines:
        used = 0
        end = start
        while end < total_lines:
            line_len = len(lines[end]) + 1
            if end > start and used + line_len > body_budget:
                break
            used += line_len
            end += 1

        # Prefer cutting right before a top-level function/class/diff boundary in the last 30%
        if end < total_lines:
            min_cut = start + max(1, int((end - start) * 0.7))
            for cand in range(end - 1, min_cut - 1, -1):
                if REVIEW_BOUNDARY_RE.match(lines[cand]):
                    end = cand
                    break

        slice_lines = list(lines[start:end])
        if len(slice_lines) == 1 and len(slice_lines[0]) > body_budget:
            slice_lines[0] = slice_lines[0][:body_budget] + " ... [LINE TRUNCATED]"

        m_start = LINE_NUM_PREFIX_RE.match(slice_lines[0])
        m_end = LINE_NUM_PREFIX_RE.match(slice_lines[-1])
        start_no = int(m_start.group(1)) if m_start else (start + 1)
        end_no = int(m_end.group(1)) if m_end else end

        body = "\n".join(slice_lines)
        slices.append({
            "label": f"{name} (lines {start_no}-{end_no})",
            "files": [name],
            "text": (
                f"=== FILE: {name} (lines {start_no}-{end_no} of {total_lines}) ===\n"
                f"{outline_prefix}{body}"
            ),
            "partial_file": True,
            "line_range": (start_no, end_no),
        })

        if end >= total_lines:
            break
        next_start = end - overlap_lines
        start = next_start if next_start > start else end

    return slices


def _run_static_analysis(items):
    """Run lightweight local static checks (stdlib + optional ruff/bandit/shellcheck) on reviewed files."""
    by_file = {}
    py_paths = []
    sh_paths = []

    for name, numbered_text in items:
        if name in ("git diff", "stdin") or name.startswith("git "):
            continue
        raw = _strip_line_numbers(numbered_text)
        lower = name.lower()
        first_line = raw.splitlines()[0] if raw.splitlines() else ""
        full_path = os.path.abspath(name) if os.path.isfile(name) else None

        if lower.endswith(".py"):
            try:
                ast.parse(raw, filename=name)
            except SyntaxError as exc:
                by_file.setdefault(name, []).append(
                    f"- **{name}** (Line {exc.lineno or 1}): [CRITICAL] Python SyntaxError: {exc.msg}"
                )
            if full_path:
                py_paths.append((name, full_path))
        elif lower.endswith(".json"):
            try:
                json.loads(raw)
            except json.JSONDecodeError as exc:
                by_file.setdefault(name, []).append(
                    f"- **{name}** (Line {exc.lineno}): [CRITICAL] Invalid JSON: {exc.msg}"
                )
        elif lower.endswith((".sh", ".bash")) or bool(
            re.match(r"^#!.*\b(?:ba|da|a)?sh\b", first_line)
        ):
            if full_path:
                sh_paths.append((name, full_path))
                if shutil.which("bash"):
                    try:
                        proc = subprocess.run(["bash", "-n", full_path], capture_output=True, text=True, timeout=10)
                        if proc.returncode != 0:
                            msg = (proc.stderr or proc.stdout).strip().splitlines()[:3]
                            for line in msg:
                                by_file.setdefault(name, []).append(
                                    f"- **{name}** (Line 1): [CRITICAL] Shell syntax error: {line}"
                                )
                    except Exception:
                        pass

    if py_paths and shutil.which("ruff"):
        path_to_label = {fp: lbl for lbl, fp in py_paths}
        try:
            proc = subprocess.run(
                ["ruff", "check", "--output-format=concise", "--no-fix"] + [fp for _, fp in py_paths],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in proc.stdout.splitlines():
                m = re.match(r"^(.+?):(\d+):\d+:\s*([A-Z]+\d+)\s+(.+)$", line.strip())
                if m:
                    fp, ln, code, desc = m.groups()
                    lbl = path_to_label.get(os.path.abspath(fp), fp)
                    sev = "CRITICAL" if code.startswith(("E9", "F82", "F81")) else "IMPORTANT"
                    by_file.setdefault(lbl, []).append(f"- **{lbl}** (Line {ln}): [{sev}] [ruff {code}] {desc}")
        except Exception:
            pass

    if sh_paths and shutil.which("shellcheck"):
        path_to_label = {fp: lbl for lbl, fp in sh_paths}
        try:
            proc = subprocess.run(
                ["shellcheck", "-f", "gcc"] + [fp for _, fp in sh_paths],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in proc.stdout.splitlines():
                m = re.match(r"^(.+?):(\d+):\d+:\s*(error|warning|note):\s*(.+)$", line.strip())
                if m:
                    fp, ln, level, desc = m.groups()
                    if level == "note":
                        continue
                    lbl = path_to_label.get(os.path.abspath(fp), fp)
                    sev = "CRITICAL" if level == "error" else "IMPORTANT"
                    by_file.setdefault(lbl, []).append(f"- **{lbl}** (Line {ln}): [{sev}] [shellcheck] {desc}")
        except Exception:
            pass

    return by_file


def _run_git(args):
    """Run a git command safely; return CompletedProcess or None if git is unavailable."""
    try:
        return subprocess.run(["git"] + list(args), capture_output=True, text=True)
    except FileNotFoundError:
        return None


def _get_uncommitted_diff():
    """Return (label, diff_text) covering both staged and unstaged changes, or None."""
    head_chk = _run_git(["rev-parse", "--verify", "--quiet", "HEAD"])
    if head_chk is not None and head_chk.returncode == 0:
        proc = _run_git(["diff", "HEAD"])
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            # Distinguish staged-only vs working-tree/combined for clarity
            unstaged = _run_git(["diff"])
            has_unstaged = bool(unstaged and unstaged.returncode == 0 and unstaged.stdout.strip())
            label = "git diff" if has_unstaged else "git diff (staged)"
            return label, proc.stdout.strip()
        return None

    # Fallback for unborn repos without HEAD commit yet
    parts = []
    for cmd_args in (["diff"], ["diff", "--cached"]):
        proc = _run_git(cmd_args)
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            parts.append(proc.stdout.strip())
    if parts:
        return "git diff", "\n".join(parts)
    return None


def _try_resolve_git_target(target):
    """If target is a git range, branch, or commit ref, return (label, patch_text); else None."""
    if ".." in target:
        proc = _run_git(["diff", target])
        if proc is not None and proc.returncode == 0:
            return f"git diff {target}", proc.stdout.strip()
        return None

    # Check if target is a local or origin branch name
    is_branch = False
    for ref_prefix in (f"refs/heads/{target}", f"refs/remotes/origin/{target}"):
        chk = _run_git(["show-ref", "--verify", "--quiet", ref_prefix])
        if chk is not None and chk.returncode == 0:
            is_branch = True
            break

    if is_branch:
        proc = _run_git(["diff", f"{target}...HEAD"])
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            return f"git diff {target}...HEAD", proc.stdout.strip()
        # Branch points at HEAD (e.g. `llm-stack review main` while on main): fall back to latest commit
        show = _run_git(["show", "--patch", "--format=", target])
        if show is not None and show.returncode == 0 and show.stdout.strip():
            return f"git commit {target}", show.stdout.strip()
        return None

    # Check if target is a commit/tag ref (e.g. HEAD~1, 0926d8f)
    rev_chk = _run_git(["rev-parse", "--verify", "--quiet", f"{target}^{{commit}}"])
    if rev_chk is not None and rev_chk.returncode == 0:
        show = _run_git(["show", "--patch", "--format=", target])
        if show is not None and show.returncode == 0 and show.stdout.strip():
            return f"git commit {target}", show.stdout.strip()
    return None


def _auto_detect_git_review():
    """Zero-arg default for `llm-stack review`: uncommitted diff -> branch diff -> HEAD commit."""
    probe = _run_git(["rev-parse", "--is-inside-work-tree"])
    if probe is None or probe.returncode != 0 or probe.stdout.strip() != "true":
        return None

    # 1. Working tree and/or staged changes
    uncommitted = _get_uncommitted_diff()
    if uncommitted is not None:
        label, diff_txt = uncommitted
        print(f"[auto] Reviewing uncommitted changes ({label})")
        return label, diff_txt

    # 2. Feature branch diff against main/master
    br_proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    cur_branch = br_proc.stdout.strip() if br_proc else ""
    for base in ("main", "master"):
        if cur_branch and cur_branch != base:
            chk = _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{base}"])
            if chk is not None and chk.returncode == 0:
                proc = _run_git(["diff", f"{base}...HEAD"])
                if proc is not None and proc.returncode == 0 and proc.stdout.strip():
                    print(f"[auto] Reviewing branch diff ({base}...HEAD)")
                    return f"git diff {base}...HEAD", proc.stdout.strip()

    # 3. Latest commit patch
    show = _run_git(["show", "--patch", "--format=", "HEAD"])
    if show is not None and show.returncode == 0 and show.stdout.strip():
        print("[auto] Clean working tree; reviewing latest commit (HEAD)")
        return "git commit HEAD", show.stdout.strip()
    return None


def _collect_review_items(args):
    """Collect prioritized (label, numbered_text) items from auto-git, flags, git refs, stdin, files, and dirs."""
    items = []
    if args.diff:
        uncommitted = _get_uncommitted_diff()
        if uncommitted is None:
            print("Error: no changes found in git diff (working tree or staged).")
            sys.exit(1)
        items.append(uncommitted)

    if getattr(args, "branch", None):
        ref = args.branch
        proc = _run_git(["diff", f"{ref}...HEAD"])
        if proc is None:
            print("Error: git is not installed.")
            sys.exit(1)
        if proc.returncode != 0:
            print(f"Error: git diff {ref}...HEAD failed: {proc.stderr.strip()}")
            sys.exit(1)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            print(f"Error: no diff found between '{ref}' and HEAD.")
            sys.exit(1)
        items.append((f"git diff {ref}...HEAD", diff_txt))

    if getattr(args, "commit", None):
        rev = args.commit
        proc = _run_git(["show", "--patch", "--format=", rev])
        if proc is None:
            print("Error: git is not installed.")
            sys.exit(1)
        if proc.returncode != 0:
            print(f"Error: git show {rev} failed: {proc.stderr.strip()}")
            sys.exit(1)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            print(f"Error: commit '{rev}' has an empty patch.")
            sys.exit(1)
        items.append((f"git commit {rev}", diff_txt))

    seen_paths = set()
    for target in args.files:
        if target == "-":
            items.append(("stdin", sys.stdin.read()))
        elif os.path.isdir(target):
            dir_files = _iter_directory_files(target, exts=args.ext)
            if not dir_files:
                print(f"[skip] No reviewable text files found in directory '{target}'.")
                continue
            for rel, full in dir_files:
                if full in seen_paths:
                    continue
                seen_paths.add(full)
                with open(full, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                numbered = "\n".join(
                    f"{idx:4d} | {line}" for idx, line in enumerate(content.splitlines(), 1)
                )
                label = rel if target in (".", "./") else os.path.join(target.rstrip("/"), rel)
                items.append((label, numbered))
        elif os.path.isfile(target):
            full = os.path.abspath(target)
            if full in seen_paths:
                continue
            if _is_binary_file(full):
                print(f"[skip] Binary file ignored: '{target}'")
                continue
            seen_paths.add(full)
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            numbered = "\n".join(
                f"{idx:4d} | {line}" for idx, line in enumerate(content.splitlines(), 1)
            )
            items.append((target, numbered))
        else:
            git_hit = _try_resolve_git_target(target)
            if git_hit is not None:
                lbl, patch_txt = git_hit
                if not patch_txt:
                    print(f"Error: git target '{target}' produced an empty diff.")
                    sys.exit(1)
                print(f"[auto] Resolved '{target}' as {lbl}")
                items.append((lbl, patch_txt))
            else:
                print(f"Error: path or git ref not found '{target}'.")
                sys.exit(1)

    if not items:
        auto_hit = _auto_detect_git_review()
        if auto_hit is not None:
            items.append(auto_hit)
        else:
            print("Usage: llm-stack review [file|dir|branch|commit|-] [--fast|--deep]")
            sys.exit(1)

    return items


def _build_review_chunks(items, chunk_chars, no_chunk=False, max_chunks=24):
    """Pack and/or split collected items into review chunks fitting chunk_chars."""
    if no_chunk:
        included_parts = []
        included_files = []
        skipped_files = []
        used = 0

        for name, txt in items:
            block = f"=== FILE: {name} ===\n{txt}"
            if used + len(block) <= chunk_chars:
                included_parts.append(block)
                included_files.append(name)
                used += len(block) + 2
            else:
                skipped_files.append(name)

        if not included_parts and items:
            first_name, first_txt = items[0]
            first_block = f"=== FILE: {first_name} ===\n{first_txt}"
            included_parts.append(first_block[:chunk_chars] + "\n... [TRUNCATED]")
            included_files.append(first_name)
            skipped_files = [lbl for lbl in skipped_files if lbl != first_name]
            print(
                f"[info] Large input ({len(first_block)} chars), truncated to {chunk_chars} chars (--no-chunk)."
            )

        if skipped_files:
            print(
                f"[info] Context budget ({chunk_chars} chars) reached (--no-chunk): skipped {len(skipped_files)} file(s): "
                f"{', '.join(skipped_files[:8])}{'...' if len(skipped_files) > 8 else ''}"
            )
            print("       Omit --no-chunk to enable automatic parallel chunking, or use --ext / --max-chars.")

        label = ", ".join(included_files) if len(included_files) <= 3 else (
            f"{included_files[0]}, {included_files[1]} (+{len(included_files) - 2} more)"
        )
        single = {
            "label": label,
            "files": included_files,
            "text": "\n\n".join(included_parts),
            "partial_file": False,
        }
        return [single], included_files, skipped_files, 0

    chunks = []
    cur_parts = []
    cur_files = []
    cur_used = 0

    def _flush():
        nonlocal cur_parts, cur_files, cur_used
        if not cur_parts:
            return
        if len(cur_files) <= 3:
            lbl = ", ".join(cur_files)
        else:
            lbl = f"{cur_files[0]}, {cur_files[1]} (+{len(cur_files) - 2} more)"
        chunks.append({
            "label": lbl,
            "files": list(cur_files),
            "text": "\n\n".join(cur_parts),
            "partial_file": False,
        })
        cur_parts = []
        cur_files = []
        cur_used = 0

    for name, txt in items:
        block = f"=== FILE: {name} ===\n{txt}"
        if len(block) > chunk_chars:
            chunks.extend(_split_large_item(name, txt, chunk_chars))
        else:
            if cur_parts and cur_used + len(block) > chunk_chars:
                _flush()
            cur_parts.append(block)
            cur_files.append(name)
            cur_used += len(block) + 2

    _flush()

    omitted_chunk_count = 0
    if max_chunks and max_chunks > 0 and len(chunks) > max_chunks:
        omitted_chunk_count = len(chunks) - max_chunks
        chunks = chunks[:max_chunks]

    included_files = []
    seen_inc = set()
    for ch in chunks:
        for fname in ch["files"]:
            if fname not in seen_inc:
                seen_inc.add(fname)
                included_files.append(fname)

    skipped_files = [name for name, _ in items if name not in seen_inc]
    return chunks, included_files, skipped_files, omitted_chunk_count


def _synthesize_findings(cfg, synth_rev, findings_blocks, omitted_rule, ground_truth="", stream_final=True):
    """Merge review findings into one deduplicated, ground-truth-verified severity-ranked report."""
    synth_ctx = synth_rev.get("ctx", 8192)
    synth_budget = max(8000, int(max(2048, synth_ctx - 3000) * 3.0))
    gt_rule = (
        "- A GROUND-TRUTH VERIFICATION section (actual file outlines and verbatim code excerpts around cited lines) is provided.\n"
        "- Cross-check EVERY claim against the ground truth: IMMEDIATELY DISCARD any finding that contradicts the actual code or file outline "
        "(e.g. claiming a method/function is missing when it exists in the outline, misquoting what a line does, or citing an out-of-range line).\n"
        if ground_truth
        else ""
    )
    synth_sys = (
        "You are a skeptical lead developer performing final verification on draft code reviews. "
        "Merge ONLY verified, concrete issues into one concise, deduplicated summary grouped under "
        "#### CRITICAL, #### IMPORTANT, and #### SUGGESTIONS.\n"
        "Rules:\n"
        f"{omitted_rule}"
        f"{gt_rule}"
        "- Discard false positives, speculative claims, unrequested HTTP methods (e.g. missing HEAD/PUT/DELETE), "
        "generic logging-vs-print/stderr nitpicks, broad-except nitpicks without a concrete failure mode, "
        "style/comment/docstring requests, and invalid syntax suggestions (such as comments in JSON).\n"
        "- Prefix every kept bullet with the exact filename and line number: `- **<filename>** (Line N): ...`.\n"
        "- Prefer an empty section or stating 'No concrete bugs were found.' over keeping any weak or unverified claim."
    )

    gt_block = f"\n\n{ground_truth}" if ground_truth else ""
    findings_budget = max(4000, synth_budget - len(gt_block))
    merged = "\n\n".join(findings_blocks)
    if len(merged) > findings_budget and len(findings_blocks) > 1:
        # Intermediate batch compaction when many chunks produced large raw reviews
        batches = []
        cur = []
        cur_len = 0
        for blk in findings_blocks:
            if cur and cur_len + len(blk) > findings_budget:
                batches.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            cur.append(blk)
            cur_len += len(blk) + 2
        if cur:
            batches.append("\n\n".join(cur))

        if len(batches) > 1:
            rurl = router_url(cfg)
            compacted = []
            for b_idx, batch_txt in enumerate(batches, 1):
                print(
                    f"  [synth] Compacting batch {b_idx}/{len(batches)} on {synth_rev['node']} ({synth_rev['target']})...",
                    flush=True,
                )
                payload = {
                    "model": synth_rev["target"],
                    "messages": [
                        {"role": "system", "content": synth_sys},
                        {"role": "user", "content": f"{batch_txt}{gt_block}"},
                    ],
                    "options": {"temperature": 0.1},
                    "stream": False,
                    "think": False,
                }
                body, _, _ = http_post_json(f"{rurl}/api/chat", payload, timeout=300.0)
                content = ((body.get("message") or {}).get("content") or "").strip()
                if content:
                    compacted.append(f"### Compacted batch {b_idx}\n{content}")
            if compacted:
                merged = "\n\n".join(compacted)
                # Run one extra reduction pass if compacted batches still exceed the synthesis budget
                if len(merged) > findings_budget and len(compacted) > 1:
                    print(
                        f"  [synth] Running final compaction pass on {synth_rev['node']} ({synth_rev['target']})...",
                        flush=True,
                    )
                    payload = {
                        "model": synth_rev["target"],
                        "messages": [
                            {"role": "system", "content": synth_sys},
                            {"role": "user", "content": merged[:findings_budget]},
                        ],
                        "options": {"temperature": 0.1},
                        "stream": False,
                        "think": False,
                    }
                    body, _, _ = http_post_json(f"{rurl}/api/chat", payload, timeout=300.0)
                    reduced = ((body.get("message") or {}).get("content") or "").strip()
                    if reduced:
                        merged = reduced

    # Hard-cap merged findings so final synthesis never silently overflows the synthesizer's num_ctx
    if len(merged) > findings_budget:
        cut = merged.rfind("\n", 0, findings_budget)
        if cut < findings_budget // 2:
            cut = findings_budget
        merged = merged[:cut].rstrip() + "\n\n... [ADDITIONAL FINDINGS TRUNCATED TO FIT SYNTHESIS CONTEXT]"

    user_content = (
        f"=== DRAFT REVIEWS TO VERIFY & MERGE ===\n{merged}\n\n"
        f"=== GROUND-TRUTH VERIFICATION CONTEXT ===\n{ground_truth}"
        if ground_truth
        else merged
    )

    if not stream_final:
        rurl = router_url(cfg)
        payload = {
            "model": synth_rev["target"],
            "messages": [
                {"role": "system", "content": synth_sys},
                {"role": "user", "content": user_content},
            ],
            "options": {"temperature": 0.1},
            "stream": False,
            "think": False,
        }
        body, _, _ = http_post_json(f"{rurl}/api/chat", payload, timeout=300.0)
        return ((body.get("message") or {}).get("content") or "").strip()

    from .chat import stream_chat

    return stream_chat(
        cfg,
        synth_rev["target"],
        [
            {"role": "system", "content": synth_sys},
            {"role": "user", "content": user_content},
        ],
        think=False,
    )


_BANNED_PRINT_LOGGING_RE = re.compile(
    r"(?:using\s+`?print(?:\(\))?`?.*logging\s+module|replace\s+`?print\b.*logging\.(?:error|warning|info|debug))",
    re.IGNORECASE | re.DOTALL,
)
_BULLET_LINE_REF_RE = re.compile(
    r"^\s*(?:[-*]|\d+\.)\s+(?:\*\*([^*]+)\*\*|`([^`]+)`)\s*\(\s*Lines?\s+(\d+)(?:\s*[-–]\s*(\d+))?",
    re.IGNORECASE,
)
_STATIC_LINE_RE = re.compile(r"\(Lines?\s+(\d+)\)", re.IGNORECASE)
_DIFF_PLUS_PATH_RE = re.compile(r"^\+\+\+\s+(?:\"b/(.+?)\"|b/(.+?))\s*$", re.MULTILINE)
_DIFF_GIT_PATH_RE = re.compile(r"^diff --git (?:\"a/.+?\"|a/.+?) (?:\"b/(.+?)\"|b/(.+?))$", re.MULTILINE)


def _extract_diff_files(items):
    """Extract existing file paths touched by git diff/commit items (works from repo subdirectories and with spaces)."""
    git_root = None
    root_proc = _run_git(["rev-parse", "--show-toplevel"])
    if root_proc is not None and root_proc.returncode == 0 and root_proc.stdout.strip():
        git_root = root_proc.stdout.strip()

    paths = []
    seen = set()

    def _maybe_add(raw_cand):
        cand = (raw_cand or "").strip().strip('"')
        if not cand or cand == "/dev/null":
            return
        resolved = None
        if os.path.isfile(cand):
            resolved = cand
        elif git_root:
            full = os.path.join(git_root, cand)
            if os.path.isfile(full):
                try:
                    resolved = os.path.relpath(full, os.getcwd())
                except ValueError:
                    resolved = full
        if resolved and resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)

    for label, txt in items:
        if not label.startswith("git "):
            continue
        found_plus = False
        for m in _DIFF_PLUS_PATH_RE.finditer(txt):
            found_plus = True
            _maybe_add(m.group(1) or m.group(2))
        if not found_plus:
            for m in _DIFF_GIT_PATH_RE.finditer(txt):
                _maybe_add(m.group(1) or m.group(2))
    return paths


def _filter_static_for_chunk(static_lines, line_range):
    """Keep only static diagnostics matching a partial chunk's (start_no, end_no) range."""
    if not line_range:
        return static_lines[:10]
    start_no, end_no = line_range
    matched = []
    for line in static_lines:
        m = _STATIC_LINE_RE.search(line)
        if not m:
            if start_no == 1:
                matched.append(line)
            continue
        ln = int(m.group(1))
        if start_no <= ln <= end_no:
            matched.append(line)
    return matched[:10]


def _filter_review_noise(report, items):
    """Deterministically drop review bullets that violate explicit rules (out-of-range lines, print-vs-logging nitpicks)."""
    if not report or not report.strip():
        return report
    line_counts = {}
    base_counts = {}
    base_line_counts = {}
    for name, numbered in items:
        count = len(numbered.splitlines())
        line_counts[name] = count
        base = os.path.basename(name)
        base_counts[base] = base_counts.get(base, 0) + 1
        base_line_counts[base] = count

    raw_lines = report.splitlines()
    kept_lines = []
    saw_bullet = False
    kept_bullet = False
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        is_bullet = bool(re.match(r"^\s*(?:[-*]|\d+\.)\s+", line))
        if is_bullet:
            saw_bullet = True
            # Collect the full bullet block (including indented continuation lines)
            block = [line]
            j = i + 1
            while j < len(raw_lines):
                nxt = raw_lines[j]
                is_top_bullet = bool(re.match(r"^(?:[-*]|\d+\.)\s+", nxt))
                if nxt.strip() and nxt.startswith((" ", "\t")) and not is_top_bullet:
                    block.append(nxt)
                    j += 1
                else:
                    break
            block_text = "\n".join(block)
            drop = bool(_BANNED_PRINT_LOGGING_RE.search(block_text))
            if not drop:
                m_ref = _BULLET_LINE_REF_RE.match(line)
                if m_ref:
                    fname = (m_ref.group(1) or m_ref.group(2) or "").strip()
                    start_ln = int(m_ref.group(3))
                    end_ln = int(m_ref.group(4)) if m_ref.group(4) else start_ln
                    max_ln = line_counts.get(fname)
                    if max_ln is None:
                        base = os.path.basename(fname)
                        if base_counts.get(base) == 1:
                            max_ln = base_line_counts.get(base)
                    if max_ln is not None and (start_ln < 1 or start_ln > max_ln or end_ln > max_ln):
                        drop = True
            if not drop:
                kept_bullet = True
                kept_lines.extend(block)
            i = j
            continue
        kept_lines.append(line)
        i += 1

    if saw_bullet and not kept_bullet:
        return "No concrete bugs were found."

    # Prune headings left completely empty after dropping bullets
    pruned = []
    for idx, line in enumerate(kept_lines):
        if re.match(r"^#{1,6}\s+", line.strip()):
            has_body = False
            for nxt in kept_lines[idx + 1 :]:
                s = nxt.strip()
                if not s:
                    continue
                if re.match(r"^#{1,6}\s+", s):
                    break
                has_body = True
                break
            if not has_body:
                continue
        pruned.append(line)

    # Collapse consecutive blank lines created by removals
    compact = []
    prev_blank = False
    for line in pruned:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        compact.append(line)
        prev_blank = is_blank
    return "\n".join(compact).strip()


def _post_json_cancellable(url, payload, timeout, cancel_event=None):
    """Call http_post_json, passing cancel_event when supported by the callable (mock-safe)."""
    if cancel_event is not None:
        try:
            params = inspect.signature(http_post_json).parameters
            if "cancel_event" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                return http_post_json(url, payload, timeout=timeout, cancel_event=cancel_event)
        except (TypeError, ValueError):
            pass
    return http_post_json(url, payload, timeout=timeout)


def cmd_review(args):
    items = _collect_review_items(args)

    if args.list_files:
        preview_budget = args.chunk_size or args.max_chars or (28000 if args.no_chunk else 18000)
        chunks, _, skipped_files, omitted_chunks = _build_review_chunks(
            items, preview_budget, no_chunk=args.no_chunk, max_chunks=args.max_chunks
        )
        total_chars = sum(len(txt) for _, txt in items)
        print(f"Matched {len(items)} target(s) ({total_chars} chars total):")
        for name, txt in items:
            print(f"  - {name} ({len(txt)} chars)")
        mode_str = "single-shot (--no-chunk)" if args.no_chunk else f"{len(chunks)} chunk(s) @ ~{preview_budget} chars/chunk"
        print(f"\nReview plan: {mode_str}")
        if not args.no_chunk:
            for idx, ch in enumerate(chunks, 1):
                print(f"  [{idx}/{len(chunks)}] {ch['label']} ({len(ch['text'])} chars)")
            if omitted_chunks:
                print(f"  [cap] {omitted_chunks} additional chunk(s) omitted by --max-chunks {args.max_chunks} (use --max-chunks 0 for unlimited)")
        if skipped_files:
            print(f"  [skipped] {', '.join(skipped_files)}")
        return

    cfg = load_config()
    rurl = router_url(cfg)
    if not http_is_up(f"{rurl}/stats") and not http_is_up(f"{rurl}/health"):
        if not ensure_router_running(cfg):
            print(f"Error: router is not running at {rurl}. Run 'llm-stack start'.")
            sys.exit(1)

    reviewers = _discover_reviewers(cfg, args.roles, deep=args.deep)
    if not reviewers:
        print("Error: no reachable machine available for review.")
        sys.exit(1)

    orch_mode = get_orchestration_mode(cfg)
    parent_b = get_parent_backend(cfg)
    standby_parent_revs = []
    if not args.roles and orch_mode == "offload":
        child_revs = [r for r in reviewers if get_node_role(cfg, r["node"]) == "child"]
        if child_revs:
            standby_parent_revs = [r for r in reviewers if r["node"] == parent_b]
            reviewers = child_revs

    if getattr(args, "fast", False) and not args.roles and len(reviewers) > 1:
        if orch_mode == "offload":
            fast_pick = next((r for r in reviewers if get_node_role(cfg, r["node"]) == "child"), reviewers[0])
        else:
            fast_pick = next((r for r in reviewers if r["node"] == parent_b), reviewers[0])
        reviewers = [fast_pick]

    chunk_chars = _compute_chunk_budget(
        reviewers,
        explicit_chunk_size=args.chunk_size,
        explicit_max_chars=args.max_chars,
        no_chunk=args.no_chunk,
    )
    chunks, labels, skipped_labels, omitted_chunks = _build_review_chunks(
        items, chunk_chars, no_chunk=args.no_chunk, max_chunks=args.max_chunks
    )

    n = len(reviewers)
    chunked_mode = len(chunks) > 1
    mode_label = f"CHUNKED ({len(chunks)} chunks @ {chunk_chars} chars)" if chunked_mode else "SINGLE-CHUNK MULTI-LENS"
    print(f"=== DYNAMIC REVIEW ({n} active node{'s' if n > 1 else ''} | {mode_label}) ===")
    print(f"Target(s): {', '.join(labels)}")

    static_by_file = {}
    if not getattr(args, "no_static", False):
        static_by_file = _run_static_analysis(items)
        total_static = sum(len(v) for v in static_by_file.values())
        if total_static:
            print(f"\n=== STATIC PRE-CHECK ({total_static} finding(s)) ===")
            for fname, flines in static_by_file.items():
                for fl in flines[:10]:
                    print(f"  {fl}")
            for ch in chunks:
                ch_static = []
                lrange = ch.get("line_range") if ch.get("partial_file") else None
                for fname in ch["files"]:
                    ch_static.extend(_filter_static_for_chunk(static_by_file.get(fname, []), lrange))
                if ch_static:
                    ch["text"] = (
                        "=== STATIC ANALYSIS DIAGNOSTICS (VERIFIED) ===\n"
                        + "\n".join(ch_static)
                        + "\n\n"
                        + ch["text"]
                    )
    if omitted_chunks:
        print(
            f"[info] Chunk cap (--max-chunks {args.max_chunks}) reached: {omitted_chunks} chunk(s) omitted "
            "(use --max-chunks 0 for unlimited or --ext to filter)."
        )
    if skipped_labels:
        print(
            f"[info] Skipped {len(skipped_labels)} file(s): "
            f"{', '.join(skipped_labels[:8])}{'...' if len(skipped_labels) > 8 else ''}"
        )

    omitted_rule = ""
    if skipped_labels or omitted_chunks or chunked_mode:
        parts_note = []
        if chunked_mode:
            parts_note.append("each prompt shows only one slice/chunk of the codebase")
        if skipped_labels:
            omitted_preview = ", ".join(skipped_labels[:12])
            if len(skipped_labels) > 12:
                omitted_preview += f", ... (+{len(skipped_labels) - 12} more)"
            parts_note.append(f"omitted files: {omitted_preview}")
        detail = "; ".join(parts_note)
        omitted_rule = (
            f"- IMPORTANT: This is a PARTIAL codebase snapshot ({detail}). "
            "NEVER claim that functions, imports, CLI commands, or features are missing or unimplemented just because they are not shown in this slice.\n"
        )

    extra = f"\nAdditional requested focus: {args.focus}" if args.focus else ""

    def _make_sys_prompt(lens_title, lens_desc):
        return (
            "You are a thorough senior code reviewer. "
            f"Primary focus: {lens_title} ({lens_desc}).{extra}\n"
            "Rules:\n"
            f"{omitted_rule}"
            "- Carefully inspect the shown code for real bugs, crashes, unhandled edge cases, logic errors, "
            "race conditions, resource/socket leaks, silent failures, or security vulnerabilities.\n"
            "- Report up to 5 concrete, verifiable findings grounded in the exact code at the cited line number.\n"
            "- Only reply `No concrete bugs found.` after verifying there are genuinely no bugs, edge cases, or error-handling flaws in this slice.\n"
            "- Do NOT report: (a) functions/methods that already appear in the `[File outline]` header or unrequested HTTP methods (e.g. HEAD/PUT/DELETE), "
            "(b) using print/sys.stderr instead of the logging module, (c) pure comment, docstring, or type-hint requests, "
            "or (d) invalid syntax suggestions (such as comments in .json files).\n"
            "- Format every finding strictly as: `- **<exact_filename>** (Line N): [CRITICAL|IMPORTANT|SUGGESTION] <issue> — <fix>`."
        )

    def _run_one(rev, lens_title, sys_prompt, chunk_text, chunk_label="", chunk_idx=0, cancel_event=None):
        t0 = time.time()
        opts = {"temperature": 0.1}
        if args.max_tokens is not None:
            opts["num_predict"] = args.max_tokens
        payload = {
            "model": rev["target"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Review the following code:\n\n{chunk_text}"},
            ],
            "options": opts,
            "stream": False,
        }
        if not args.think:
            payload["think"] = False
        body, backend, model = _post_json_cancellable(
            f"{rurl}/api/chat",
            payload,
            timeout=600.0 if args.deep else 240.0,
            cancel_event=cancel_event,
        )
        wall = time.time() - t0
        eval_c = body.get("eval_count", 0)
        eval_ns = body.get("eval_duration", 0)
        tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
        msg = body.get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            thinking = (msg.get("thinking") or "").strip()
            if thinking:
                raise RuntimeError(
                    "model spent all tokens in thinking mode with empty final content (increase --max-tokens or omit --think)"
                )
            raise RuntimeError("empty response from backend (possible GPU/OOM crash; check Ollama logs)")
        return {
            "node": rev["node"],
            "target": rev["target"],
            "ctx": rev.get("ctx", 8192),
            "backend": backend,
            "model": model,
            "lens": lens_title,
            "chunk_idx": chunk_idx,
            "chunk_label": chunk_label,
            "content": content,
            "tokens": eval_c,
            "tps": tps,
            "wall": wall,
        }

    results = []
    failed_nodes = set()
    if not chunked_mode:
        single_chunk = chunks[0]
        tasks = []
        for idx, rev in enumerate(reviewers):
            if n == 1:
                lens_title, lens_desc = (
                    "Full audit",
                    "critical bugs, security, edge cases, architecture, and maintainability",
                )
            else:
                lens_title, lens_desc = REVIEW_LENSES[idx % len(REVIEW_LENSES)]
            sys_prompt = _make_sys_prompt(lens_title, lens_desc)
            tasks.append((rev, lens_title, sys_prompt))
            print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) -> {lens_title}")
        print("\nRunning reviews in parallel...", flush=True)

        global_cancel = threading.Event()
        failed_lenses = []
        try:
            with ThreadPoolExecutor(max_workers=n) as pool:
                fut_map = {
                    pool.submit(
                        _run_one, rev, lt, sp, single_chunk["text"], single_chunk["label"], idx, global_cancel
                    ): (rev, lt, sp, idx)
                    for idx, (rev, lt, sp) in enumerate(tasks)
                }
                for fut in as_completed(fut_map):
                    rev, lt, sp, idx = fut_map[fut]
                    try:
                        res = fut.result()
                        results.append(res)
                        print(
                            f"  [OK] {res['node']:10s} ({res['target']}) | {res['lens']} | "
                            f"{res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)",
                            flush=True,
                        )
                    except RequestCancelled:
                        pass
                    except Exception as exc:
                        failed_nodes.add(rev["node"])
                        failed_lenses.append((lt, sp, idx))
                        print(f"  [ERR] {rev['node']} ({rev['target']}): {exc}", flush=True)
        except KeyboardInterrupt:
            global_cancel.set()
            raise
        finally:
            global_cancel.set()

        # Failover dropped lenses to a surviving healthy reviewer or standby parent (in offload mode)
        if failed_lenses:
            fallback_rev = None
            if results:
                best_ok = max(results, key=lambda r: r["tps"])
                fallback_rev = next((r for r in reviewers if r["target"] == best_ok["target"]), None)
            elif standby_parent_revs:
                fallback_rev = standby_parent_revs[0]
                print(
                    f"  [failover] Child reviewer(s) failed in offload mode; falling back to parent '{fallback_rev['node']}'...",
                    flush=True,
                )
            if fallback_rev is not None:
                for lt, sp, idx in failed_lenses:
                    try:
                        res = _run_one(
                            fallback_rev, lt, sp, single_chunk["text"], single_chunk["label"], idx, cancel_event=None
                        )
                        results.append(res)
                        print(
                            f"  [OK] {res['node']:10s} ({res['target']}) | {res['lens']} [failover] | "
                            f"{res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"  [ERR] Failover {fallback_rev['node']} ({lt}): {exc}", flush=True)
        results.sort(key=lambda r: r["chunk_idx"])
    else:
        for rev in reviewers:
            print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) [worker]")
        print(f"\nDispatching {len(chunks)} chunks across {n} node(s) (dynamic work-stealing)...", flush=True)

        full_lens_title = "Full audit"
        full_lens_desc = "critical bugs, security, edge cases, architecture, and maintainability"
        sys_prompt = _make_sys_prompt(full_lens_title, full_lens_desc)

        # Shared work queue with dynamic work-stealing, failover, and speculative straggler rescue
        pending = [
            {"idx": idx, "chunk": ch, "attempts": 0, "avoid_nodes": set()}
            for idx, ch in enumerate(chunks)
        ]
        in_flight = {}
        results_by_idx = {}
        completed_walls = []
        completed_by_node = {}
        cond = threading.Condition()
        active_threads = [n]
        total_workers = [n]
        standby_activated = [False]
        stop_flag = [False]
        total_chunks = len(chunks)
        hedge_min = 30.0 if args.deep else 12.0
        hedge_max = 90.0 if args.deep else 45.0
        threads = []

        def _cancel_all_in_flight():
            for infl in in_flight.values():
                for ev in infl.get("cancels", {}).values():
                    ev.set()

        def _worker(rev):
            my_node = rev["node"]
            decremented = False
            consecutive_errs = 0
            try:
                while True:
                    job = None
                    rescued_from = None
                    my_cancel = None
                    with cond:
                        while True:
                            if stop_flag[0] or len(results_by_idx) >= total_chunks:
                                stop_flag[0] = True
                                _cancel_all_in_flight()
                                return

                            # 1. Pick next pending chunk not avoiding this node (drop stale already-done jobs)
                            pick_pos = None
                            pos = 0
                            while pos < len(pending):
                                cand = pending[pos]
                                if cand["idx"] in results_by_idx:
                                    pending.pop(pos)
                                    continue
                                if my_node not in cand["avoid_nodes"]:
                                    pick_pos = pos
                                    break
                                pos += 1
                            if pick_pos is not None:
                                job = pending.pop(pick_pos)
                                my_cancel = threading.Event()
                                in_flight[job["idx"]] = {
                                    "job": job,
                                    "node": my_node,
                                    "started": time.monotonic(),
                                    "hedged": False,
                                    "active_nodes": {my_node},
                                    "cancels": {my_node: my_cancel},
                                }
                                break

                            # 2. Exit cleanly if no work remains (or only unassignable jobs and no other workers)
                            if not pending and not in_flight:
                                return
                            if pending and not in_flight and active_threads[0] <= 1:
                                return

                            # 3. Speculative straggler rescue (hedging) by proven fast workers
                            if not pending and completed_by_node.get(my_node, 0) > 0 and in_flight:
                                now = time.monotonic()
                                sorted_walls = sorted(completed_walls)
                                median_wall = sorted_walls[len(sorted_walls) // 2] if sorted_walls else 5.0
                                hedge_after = max(hedge_min, min(hedge_max, median_wall * 4.0))
                                oldest_idx = None
                                oldest_elapsed = 0.0
                                for c_idx, info in in_flight.items():
                                    if (
                                        not info["hedged"]
                                        and my_node not in info["active_nodes"]
                                        and c_idx not in results_by_idx
                                        and my_node not in info["job"]["avoid_nodes"]
                                    ):
                                        elapsed = now - info["started"]
                                        if elapsed >= hedge_after and elapsed > oldest_elapsed:
                                            oldest_elapsed = elapsed
                                            oldest_idx = c_idx
                                if oldest_idx is not None:
                                    info = in_flight[oldest_idx]
                                    info["hedged"] = True
                                    my_cancel = threading.Event()
                                    info["active_nodes"].add(my_node)
                                    info["cancels"][my_node] = my_cancel
                                    job = info["job"]
                                    rescued_from = info["node"]
                                    break

                            # 4. Stay alive while other workers have in-flight chunks (for failover/hedging)
                            cond.wait(timeout=1.0)

                    ch = job["chunk"]
                    try:
                        res = _run_one(
                            rev, ch["label"], sys_prompt, ch["text"], ch["label"], job["idx"], cancel_event=my_cancel
                        )
                        consecutive_errs = 0
                        first_to_finish = False
                        done_n = 0
                        with cond:
                            if job["idx"] not in results_by_idx:
                                first_to_finish = True
                                results_by_idx[job["idx"]] = res
                                infl = in_flight.pop(job["idx"], None)
                                if infl:
                                    # Immediately cancel any superseded/hedged worker still running this chunk
                                    for ev in infl.get("cancels", {}).values():
                                        if ev is not my_cancel:
                                            ev.set()
                                completed_walls.append(res["wall"])
                                completed_by_node[my_node] = completed_by_node.get(my_node, 0) + 1
                                done_n = len(results_by_idx)
                                if done_n >= total_chunks:
                                    stop_flag[0] = True
                                    _cancel_all_in_flight()
                                cond.notify_all()
                        if first_to_finish:
                            tag = f" [rescued from {rescued_from}]" if rescued_from else ""
                            print(
                                f"  [{done_n}/{total_chunks}] [OK] {res['node']:10s} ({res['target']}) | {ch['label']}{tag} | "
                                f"{res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        requeued = False
                        stale = False
                        retire_worker = False
                        spawn_standby = []
                        with cond:
                            if (
                                isinstance(exc, RequestCancelled)
                                or (my_cancel is not None and my_cancel.is_set())
                                or job["idx"] in results_by_idx
                                or stop_flag[0]
                            ):
                                stale = True
                                infl = in_flight.get(job["idx"])
                                if infl:
                                    infl["active_nodes"].discard(my_node)
                                    infl["cancels"].pop(my_node, None)
                                    if not infl["active_nodes"]:
                                        in_flight.pop(job["idx"], None)
                            else:
                                consecutive_errs += 1
                                job["avoid_nodes"].add(my_node)
                                infl = in_flight.get(job["idx"])
                                still_active_elsewhere = False
                                if infl:
                                    infl["active_nodes"].discard(my_node)
                                    infl["cancels"].pop(my_node, None)
                                    if infl["active_nodes"]:
                                        # Another worker (original or hedge) is still running this chunk; keep it in-flight
                                        infl["node"] = next(iter(infl["active_nodes"]))
                                        infl["hedged"] = len(infl["active_nodes"]) > 1
                                        still_active_elsewhere = True
                                    else:
                                        in_flight.pop(job["idx"], None)
                                failed_nodes.add(my_node)

                                # In offload mode, wake up the standby parent worker if the last child worker fails
                                if (
                                    active_threads[0] <= 1
                                    and standby_parent_revs
                                    and not standby_activated[0]
                                ):
                                    standby_activated[0] = True
                                    spawn_standby = list(standby_parent_revs)
                                    active_threads[0] += len(spawn_standby)
                                    total_workers[0] += len(spawn_standby)

                                if (
                                    not still_active_elsewhere
                                    and len(job["avoid_nodes"]) < total_workers[0]
                                    and active_threads[0] > 1
                                ):
                                    job["attempts"] += 1
                                    pending.append(job)
                                    requeued = True

                                # Retire failing worker if peers remain, or abort the last surviving worker after 2 consecutive failures
                                if active_threads[0] > 1 or consecutive_errs >= 2:
                                    active_threads[0] = max(0, active_threads[0] - 1)
                                    decremented = True
                                    retire_worker = True
                                cond.notify_all()
                        if spawn_standby:
                            new_threads = []
                            for s_rev in spawn_standby:
                                print(
                                    f"  [failover] Child workers failed in offload mode; activating parent '{s_rev['node']}' ({s_rev['target']})...",
                                    flush=True,
                                )
                                st_thread = threading.Thread(target=_worker, args=(s_rev,), daemon=True)
                                new_threads.append(st_thread)
                            with cond:
                                threads.extend(new_threads)
                            for st_thread in new_threads:
                                st_thread.start()
                        if not stale:
                            suffix = " -> re-queued to another node" if requeued else ""
                            retire_tag = " [worker retired]" if retire_worker else ""
                            print(
                                f"  [ERR] {my_node:10s} ({rev['target']}) | {ch['label']}: {exc}{suffix}{retire_tag}",
                                flush=True,
                            )
                        if retire_worker:
                            return
            finally:
                with cond:
                    if not decremented:
                        active_threads[0] = max(0, active_threads[0] - 1)
                    cond.notify_all()

        initial_threads = [
            threading.Thread(target=_worker, args=(rev,), daemon=True)
            for rev in reviewers
        ]
        with cond:
            threads.extend(initial_threads)
        for t in initial_threads:
            t.start()

        try:
            with cond:
                while len(results_by_idx) < total_chunks and active_threads[0] > 0:
                    cond.wait(timeout=0.5)
                stop_flag[0] = True
                _cancel_all_in_flight()
                cond.notify_all()
        except KeyboardInterrupt:
            with cond:
                stop_flag[0] = True
                _cancel_all_in_flight()
                cond.notify_all()
            raise

        # Give cancelled workers a brief bounded window to close their sockets cleanly
        join_deadline = time.monotonic() + 0.5
        for t in list(threads):
            rem = join_deadline - time.monotonic()
            if rem <= 0:
                break
            t.join(timeout=rem)

        results = [results_by_idx[i] for i in sorted(results_by_idx)]
        if 0 < len(results) < total_chunks:
            print(
                f"\n[WARN] Incomplete review: {len(results)}/{total_chunks} chunk(s) completed "
                f"({total_chunks - len(results)} failed).",
                flush=True,
            )

    if not results:
        print("No review completed successfully.")
        sys.exit(1)

    final_report = ""
    raw_parts = []
    for res in results:
        cleaned_content = _filter_review_noise(res["content"], items)
        res["cleaned_content"] = cleaned_content
        raw_parts.append(f"## {res['node']} ({res['model']}) — {res['lens']}\n\n{cleaned_content}")
    raw_report = "\n\n".join(raw_parts)

    if len(results) == 1 or args.no_synth or args.raw:
        for res in results:
            header = f"\n================ {res['node'].upper()} : {res['lens']} ({res['model']}) ================"
            print(header)
            print(res["cleaned_content"])
        final_report = raw_report

    if len(results) >= 2 and not args.no_synth:
        best_by_target = {}
        for r in results:
            prev = best_by_target.get(r["target"])
            if prev is None or r["tps"] > prev["tps"]:
                best_by_target[r["target"]] = r

        ranked_reviewers = sorted(
            best_by_target.values(),
            key=lambda r: (
                r["node"] not in failed_nodes,
                (get_node_role(cfg, r["node"]) == "child") if orch_mode == "offload" else True,
                r.get("ctx", 8192) >= 16384,
                r["tps"],
            ),
            reverse=True,
        )

        synth_candidates = []
        synth_override = getattr(args, "synth_role", None)
        if synth_override:
            s_node, s_model, s_ctx, s_en = _resolve_target_meta(cfg, synth_override)
            if not s_en:
                print(f"[warn] --synth-role '{synth_override}' is disabled; falling back to fastest reviewer.")
            else:
                synth_candidates.append({"node": s_node, "target": synth_override, "model": s_model, "ctx": s_ctx})
        seen_synth = {(c["node"], c["target"]) for c in synth_candidates}
        for r in ranked_reviewers:
            key = (r["node"], r["target"])
            if key not in seen_synth:
                seen_synth.add(key)
                synth_candidates.append(r)

        findings_blocks = []
        if static_by_file:
            static_all = [fl for flines in static_by_file.values() for fl in flines[:10]]
            findings_blocks.append("### Verified Static Analysis Pre-Check\n" + "\n".join(static_all))
        findings_blocks.extend(
            (
                f"### Chunk {r['chunk_idx'] + 1} ({r['chunk_label']}) — via {r['node']} ({r['model']})\n{r['cleaned_content']}"
                if chunked_mode
                else f"### Review from {r['node']} ({r['model']}) — Focus: {r['lens']}\n{r['cleaned_content']}"
            )
            for r in results
        )
        synth_title = "CHUNKED SYNTHESIS" if chunked_mode else "MULTI-NODE SYNTHESIS"

        synth_succeeded = False
        last_exc = None
        for idx_s, synth_rev in enumerate(synth_candidates):
            gt_budget = max(2500, min(6000, int(max(2048, synth_rev.get("ctx", 8192) - 4000) * 1.2)))
            ground_truth = _build_ground_truth_context(items, findings_blocks, max_chars=gt_budget)
            print(
                f"\n================ {synth_title} (via {synth_rev['node']} / {synth_rev['target']}) ================",
                flush=True,
            )
            try:
                synth_raw = _synthesize_findings(
                    cfg,
                    synth_rev,
                    findings_blocks,
                    omitted_rule,
                    ground_truth=ground_truth,
                    stream_final=False,
                )
                final_report = _filter_review_noise(synth_raw, items)
                print(final_report)
                synth_succeeded = True
                break
            except Exception as exc:
                last_exc = exc
                if idx_s + 1 < len(synth_candidates):
                    nxt = synth_candidates[idx_s + 1]
                    print(
                        f"[warn] Synthesis on {synth_rev['node']} failed ({exc}); "
                        f"failing over to {nxt['node']} ({nxt['target']})...",
                        flush=True,
                    )

        if not synth_succeeded:
            print(f"[warn] Synthesis failed ({last_exc}); falling back to raw chunk findings.")
            if not args.raw:
                for res in results:
                    header = f"\n================ {res['node'].upper()} : {res['lens']} ({res['model']}) ================"
                    print(header)
                    print(res["cleaned_content"])
            final_report = raw_report

    if final_report:
        ensure_dirs()
        header_lines = [
            f"# Review base: {os.getcwd()}",
            f"# Review targets: {', '.join(labels)}",
        ]
        diff_files = _extract_diff_files(items)
        if diff_files:
            header_lines.append(f"# Review files: {', '.join(diff_files)}")
        if skipped_labels:
            header_lines.append(f"# Review skipped: {', '.join(skipped_labels)}")
        header_meta = "\n".join(header_lines) + "\n\n"
        last_review_path = os.path.join(RUN_DIR, "last-review.md")
        with open(last_review_path, "w", encoding="utf-8") as f:
            f.write(f"{header_meta}{final_report.strip()}\n")
        if args.save:
            with open(args.save, "w", encoding="utf-8") as f:
                f.write(f"{header_meta}{final_report.strip()}\n")
            print(f"\n[saved] Review written to {args.save}")
        else:
            print(f"\n[saved] Last review cached at {last_review_path} (run 'llm-stack fix' to apply fixes)")

