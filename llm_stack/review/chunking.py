"""Git/file collection, source prioritization, Python AST outlines, and adaptive review chunking."""

import ast
import os
import re
import subprocess
import sys

from ..model_catalog import try_parse_param_size_b
from .discovery import _rev_attr

REVIEW_IGNORE_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", "target", ".next", ".nuxt", ".cache", ".pytest_cache", ".mypy_cache", "run", "logs",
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
REVIEW_DOC_EXTS = {".md", ".markdown", ".rst", ".txt", ".adoc", ".org"}

REVIEW_BOUNDARY_RE = re.compile(
    r"^(?:\s*\d+\s*\|\s*)?"
    r"(?:def |async def |class |function |export |func |fn |struct |impl |interface |type |public |private |protected |## |diff --git )"
)
LINE_NUM_PREFIX_RE = re.compile(r"^\s*(\d+)\s*\|\s?")
_DIFF_PLUS_PATH_RE = re.compile(r"^\+\+\+\s+(?:\"b/(.+?)\"|b/(.+?))\s*$", re.MULTILINE)
_DIFF_GIT_PATH_RE = re.compile(r"^diff --git (?:\"a/.+?\"|a/.+?) (?:\"b/(.+?)\"|b/(.+?))$", re.MULTILINE)


def _parse_model_size_b(model_name, role_name=""):
    return try_parse_param_size_b(param_str=role_name, model_name=model_name)


def _review_file_priority(rel, full):
    """Order directory files so production source code precedes tests, config, and docs."""
    base = os.path.basename(rel)
    base_lower = base.lower()
    _, ext = os.path.splitext(base_lower)
    if base.startswith(".") or ext in REVIEW_DOC_EXTS or base_lower.startswith("license"):
        return 3
    if ext in REVIEW_CODE_EXTS or (not ext and os.access(full, os.X_OK)):
        parts = [p.lower() for p in rel.replace("\\", "/").split("/")]
        is_test = (
            any(p in ("test", "tests", "__tests__", "spec", "specs") for p in parts[:-1])
            or base_lower.startswith("test_")
            or base_lower.endswith(
                ("_test.py", "_test.go", ".test.js", ".test.ts", ".test.tsx", ".spec.js", ".spec.ts", ".spec.tsx")
            )
        )
        return 1 if is_test else 0
    return 2


def _is_binary_file(path):
    _, ext = os.path.splitext(path.lower())
    if ext in REVIEW_BINARY_EXTS:
        return True
    try:
        with open(path, "rb") as f:
            return b"\x00" in f.read(4096)
    except OSError:
        return True


def _iter_directory_files(dirpath, exts=None):
    norm_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts} if exts else None
    abs_dir = os.path.abspath(dirpath)
    rel_paths = None
    subp = _rev_attr("subprocess", subprocess)

    try:
        probe = subp.run(["git", "-C", abs_dir, "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
        if probe.returncode == 0 and probe.stdout.strip() == "true":
            ls_proc = subp.run(
                ["git", "-C", abs_dir, "-c", "core.quotePath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                capture_output=True,
                text=True,
            )
            if ls_proc.returncode == 0:
                rel_paths = [p for p in ls_proc.stdout.split("\0") if p.strip()]
    except FileNotFoundError:
        rel_paths = None

    if rel_paths is None:
        rel_paths = []
        for root, dirs, files in os.walk(abs_dir):
            dirs[:] = sorted(d for d in dirs if d not in REVIEW_IGNORE_DIRS and not d.startswith("."))
            for fname in sorted(files):
                rel_paths.append(os.path.relpath(os.path.join(root, fname), abs_dir))

    results = []
    for rel in sorted(set(rel_paths)):
        full = os.path.join(abs_dir, rel)
        if os.path.islink(full) or not os.path.isfile(full):
            continue
        if norm_exts is not None and os.path.splitext(rel.lower())[1] not in norm_exts:
            continue
        if _is_binary_file(full):
            continue
        results.append((rel, full))
    results.sort(key=lambda item: (_review_file_priority(item[0], item[1]), item[0]))
    return results


def _strip_line_numbers(numbered_text):
    return "\n".join(LINE_NUM_PREFIX_RE.sub("", line, count=1) for line in numbered_text.splitlines())


def _extract_file_outline(name, numbered_text, max_chars=900):
    """Build a compact symbol/line outline (AST for Python, regex fallback otherwise)."""
    if not numbered_text or name in ("git diff", "stdin"):
        return ""
    entries = []
    if name.lower().endswith((".py", ".pyi")):
        try:
            tree = ast.parse(_strip_line_numbers(numbered_text))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    entries.append(f"{prefix} {node.name} (L{node.lineno}-{getattr(node, 'end_lineno', node.lineno)})")
                elif isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    methods = [f"{m.name}(L{m.lineno})" for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    if methods:
                        m_str = ", ".join(methods[:12]) + (f", +{len(methods) - 12} more" if len(methods) > 12 else "")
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
                entries.append(f"L{ln}: {clean[:69] + '...' if len(clean) > 72 else clean}")
    if not entries:
        return ""

    out, used = [], 0
    for idx, entry in enumerate(entries):
        if used + len(entry) + 2 > max_chars:
            rem = len(entries) - idx
            if rem > 0:
                out.append(f"... (+{rem} more)")
            break
        out.append(entry)
        used += len(entry) + 2
    return "; ".join(out)


def _compute_chunk_budget(reviewers, explicit_chunk_size=None, explicit_max_chars=None, no_chunk=False):
    """Compute a safe per-chunk character budget based on active reviewers' num_ctx and model size."""
    if explicit_chunk_size is not None:
        return max(2000, explicit_chunk_size)
    if explicit_max_chars is not None:
        return max(2000, explicit_max_chars)
    if no_chunk:
        return 28000
    min_ctx = min((r.get("ctx", 8192) for r in reviewers), default=8192)
    usable_tokens = max(1200, min_ctx - 2800)
    sizes = [
        s
        for r in reviewers
        for s in (_parse_model_size_b(r.get("model", ""), r.get("target", "")),)
        if s is not None
    ]
    max_cap = 10000 if (sizes and min(sizes) <= 10.0) else 16000
    return max(3000, min(max_cap, int(usable_tokens * 2.2)))


def _split_large_item(name, numbered_text, max_chars, overlap_lines=10):
    """Split an oversized numbered file/diff into overlapping line-aligned chunks with a symbol outline."""
    lines = numbered_text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return [{"label": name, "files": [name], "text": f"=== FILE: {name} ===\n", "partial_file": False}]

    outline = _extract_file_outline(name, numbered_text, max_chars=min(900, max(250, max_chars // 12)))
    outline_prefix = f"[File outline — all symbols in {name}: {outline}]\n" if outline else ""
    header_reserve = len(f"=== FILE: {name} (lines {total_lines}-{total_lines} of {total_lines}) ===\n") + len(outline_prefix) + 16
    body_budget = max(1000, max_chars - header_reserve)

    slices, start = [], 0
    while start < total_lines:
        used, end = 0, start
        while end < total_lines:
            line_len = len(lines[end]) + 1
            if end > start and used + line_len > body_budget:
                break
            used += line_len
            end += 1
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

        slices.append(
            {
                "label": f"{name} (lines {start_no}-{end_no})",
                "files": [name],
                "text": f"=== FILE: {name} (lines {start_no}-{end_no} of {total_lines}) ===\n{outline_prefix}" + "\n".join(slice_lines),
                "partial_file": True,
                "line_range": (start_no, end_no),
            }
        )
        if end >= total_lines:
            break
        next_start = end - overlap_lines
        start = next_start if next_start > start else end
    return slices


def _run_git(args):
    subp = _rev_attr("subprocess", subprocess)
    try:
        return subp.run(["git"] + list(args), capture_output=True, text=True)
    except FileNotFoundError:
        return None


def _git_call(args):
    return _rev_attr("_run_git", _run_git)(args)


def _get_uncommitted_diff():
    head_chk = _git_call(["rev-parse", "--verify", "--quiet", "HEAD"])
    if head_chk is not None and head_chk.returncode == 0:
        proc = _git_call(["diff", "HEAD"])
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            unstaged = _git_call(["diff"])
            has_unstaged = bool(unstaged and unstaged.returncode == 0 and unstaged.stdout.strip())
            return ("git diff" if has_unstaged else "git diff (staged)"), proc.stdout.strip()
        return None

    parts = []
    for cmd_args in (["diff"], ["diff", "--cached"]):
        proc = _git_call(cmd_args)
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            parts.append(proc.stdout.strip())
    return ("git diff", "\n".join(parts)) if parts else None


def _is_safe_git_ref(ref):
    return bool(ref) and not ref.strip().startswith("-")


def _try_resolve_git_target(target):
    if not _is_safe_git_ref(target):
        return None
    if ".." in target:
        proc = _git_call(["diff", "--end-of-options", target])
        return (f"git diff {target}", proc.stdout.strip()) if (proc is not None and proc.returncode == 0) else None

    is_branch = any(
        (chk := _git_call(["show-ref", "--verify", "--quiet", ref_p])) is not None and chk.returncode == 0
        for ref_p in (f"refs/heads/{target}", f"refs/remotes/origin/{target}")
    )
    if is_branch:
        proc = _git_call(["diff", "--end-of-options", f"{target}...HEAD"])
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            return f"git diff {target}...HEAD", proc.stdout.strip()
        show = _git_call(["show", "--patch", "--format=", "--end-of-options", target])
        if show is not None and show.returncode == 0 and show.stdout.strip():
            return f"git commit {target}", show.stdout.strip()
        return None

    rev_chk = _git_call(["rev-parse", "--verify", "--quiet", f"{target}^{{commit}}"])
    if rev_chk is not None and rev_chk.returncode == 0:
        show = _git_call(["show", "--patch", "--format=", "--end-of-options", target])
        if show is not None and show.returncode == 0 and show.stdout.strip():
            return f"git commit {target}", show.stdout.strip()
    return None


def _auto_detect_git_review():
    probe = _git_call(["rev-parse", "--is-inside-work-tree"])
    if probe is None or probe.returncode != 0 or probe.stdout.strip() != "true":
        return None
    uncommitted = _get_uncommitted_diff()
    if uncommitted is not None:
        print(f"[auto] Reviewing uncommitted changes ({uncommitted[0]})")
        return uncommitted

    br_proc = _git_call(["rev-parse", "--abbrev-ref", "HEAD"])
    cur_branch = br_proc.stdout.strip() if br_proc else ""
    for base in ("main", "master"):
        if cur_branch and cur_branch != base:
            chk = _git_call(["show-ref", "--verify", "--quiet", f"refs/heads/{base}"])
            if chk is not None and chk.returncode == 0:
                proc = _git_call(["diff", f"{base}...HEAD"])
                if proc is not None and proc.returncode == 0 and proc.stdout.strip():
                    print(f"[auto] Reviewing branch diff ({base}...HEAD)")
                    return f"git diff {base}...HEAD", proc.stdout.strip()

    show = _git_call(["show", "--patch", "--format=", "HEAD"])
    if show is not None and show.returncode == 0 and show.stdout.strip():
        print("[auto] Clean working tree; reviewing latest commit (HEAD)")
        return "git commit HEAD", show.stdout.strip()
    return None


def _collect_review_items(args):
    items = []
    if args.diff:
        uncommitted = _get_uncommitted_diff()
        if uncommitted is None:
            print("Error: no changes found in git diff (working tree or staged).")
            sys.exit(1)
        items.append(uncommitted)

    if getattr(args, "branch", None):
        ref = args.branch
        if not _is_safe_git_ref(ref):
            print(f"Error: invalid git branch/ref '{ref}' (must not start with '-').")
            sys.exit(1)
        proc = _git_call(["diff", "--end-of-options", f"{ref}...HEAD"])
        if proc is None or proc.returncode != 0:
            print(f"Error: git diff {ref}...HEAD failed: {proc.stderr.strip() if proc else 'git unavailable'}")
            sys.exit(1)
        if not proc.stdout.strip():
            print(f"Error: no diff found between '{ref}' and HEAD.")
            sys.exit(1)
        items.append((f"git diff {ref}...HEAD", proc.stdout.strip()))

    if getattr(args, "commit", None):
        rev = args.commit
        if not _is_safe_git_ref(rev):
            print(f"Error: invalid git commit '{rev}' (must not start with '-').")
            sys.exit(1)
        proc = _git_call(["show", "--patch", "--format=", "--end-of-options", rev])
        if proc is None or proc.returncode != 0:
            print(f"Error: git show {rev} failed: {proc.stderr.strip() if proc else 'git unavailable'}")
            sys.exit(1)
        if not proc.stdout.strip():
            print(f"Error: commit '{rev}' has an empty patch.")
            sys.exit(1)
        items.append((f"git commit {rev}", proc.stdout.strip()))

    max_file_bytes = 2 * 1024 * 1024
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
                try:
                    if os.path.getsize(full) > max_file_bytes:
                        print(f"[skip] Large file ignored (>{max_file_bytes // (1024 * 1024)} MB): '{rel}'")
                        continue
                except OSError:
                    continue
                seen_paths.add(full)
                with open(full, "r", encoding="utf-8", errors="replace") as f:
                    numbered = "\n".join(f"{idx:4d} | {line}" for idx, line in enumerate(f.read().splitlines(), 1))
                label = rel if target in (".", "./") else os.path.join(target.rstrip("/"), rel)
                items.append((label, numbered))
        elif os.path.isfile(target):
            full = os.path.abspath(target)
            if full in seen_paths:
                continue
            if _is_binary_file(full):
                print(f"[skip] Binary file ignored: '{target}'")
                continue
            try:
                if os.path.getsize(full) > max_file_bytes:
                    print(f"[skip] Large file ignored (>{max_file_bytes // (1024 * 1024)} MB): '{target}'")
                    continue
            except OSError:
                continue
            seen_paths.add(full)
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                numbered = "\n".join(f"{idx:4d} | {line}" for idx, line in enumerate(f.read().splitlines(), 1))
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
    if no_chunk:
        included_parts, included_files, skipped_files, used = [], [], [], 0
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
            print(f"[info] Large input ({len(first_block)} chars), truncated to {chunk_chars} chars (--no-chunk).")
        if skipped_files:
            print(
                f"[info] Context budget ({chunk_chars} chars) reached (--no-chunk): skipped {len(skipped_files)} file(s): "
                f"{', '.join(skipped_files[:8])}{'...' if len(skipped_files) > 8 else ''}"
            )
            print("       Omit --no-chunk to enable automatic parallel chunking, or use --ext / --max-chars.")
        label = ", ".join(included_files) if len(included_files) <= 3 else f"{included_files[0]}, {included_files[1]} (+{len(included_files) - 2} more)"
        return [{"label": label, "files": included_files, "text": "\n\n".join(included_parts), "partial_file": False}], included_files, skipped_files, 0

    chunks, cur_parts, cur_files, cur_used = [], [], [], 0

    def _flush():
        nonlocal cur_parts, cur_files, cur_used
        if not cur_parts:
            return
        lbl = ", ".join(cur_files) if len(cur_files) <= 3 else f"{cur_files[0]}, {cur_files[1]} (+{len(cur_files) - 2} more)"
        chunks.append({"label": lbl, "files": list(cur_files), "text": "\n\n".join(cur_parts), "partial_file": False})
        cur_parts, cur_files, cur_used = [], [], 0

    for name, txt in items:
        block = f"=== FILE: {name} ===\n{txt}"
        if len(block) > chunk_chars:
            _flush()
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

    included_files, seen_inc = [], set()
    for ch in chunks:
        for fname in ch["files"]:
            if fname not in seen_inc:
                seen_inc.add(fname)
                included_files.append(fname)
    skipped_files = [name for name, _ in items if name not in seen_inc]
    return chunks, included_files, skipped_files, omitted_chunk_count


def _extract_diff_files(items):
    root_proc = _git_call(["rev-parse", "--show-toplevel"])
    git_root = root_proc.stdout.strip() if (root_proc is not None and root_proc.returncode == 0 and root_proc.stdout.strip()) else None
    paths, seen = [], set()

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
