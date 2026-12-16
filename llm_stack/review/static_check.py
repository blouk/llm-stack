"""Local static analysis pre-pass (Python AST, JSON, Bash syntax, optional Ruff & ShellCheck)."""

import ast
import json
import os
import re
import shutil
import subprocess

from .chunking import _strip_line_numbers
from .discovery import _rev_attr

_STATIC_LINE_RE = re.compile(r"\(Lines?\s+(\d+)\)", re.IGNORECASE)


def _run_static_analysis(items):
    """Run lightweight local static checks (stdlib + optional ruff/shellcheck) on reviewed files."""
    by_file, py_paths, sh_paths = {}, [], []
    shutil_mod = _rev_attr("shutil", shutil)
    subp = _rev_attr("subprocess", subprocess)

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
        elif lower.endswith((".sh", ".bash")) or bool(re.match(r"^#!.*\b(?:ba|da|a)?sh\b", first_line)):
            if full_path:
                sh_paths.append((name, full_path))
                if shutil_mod.which("bash"):
                    try:
                        proc = subp.run(["bash", "-n", full_path], capture_output=True, text=True, timeout=10)
                        if proc.returncode != 0:
                            for line in (proc.stderr or proc.stdout).strip().splitlines()[:3]:
                                m_ln = re.search(r":\s*line\s+(\d+):", line)
                                ln_no = int(m_ln.group(1)) if m_ln else 1
                                by_file.setdefault(name, []).append(
                                    f"- **{name}** (Line {ln_no}): [CRITICAL] Shell syntax error: {line}"
                                )
                    except Exception:
                        pass

    if py_paths and shutil_mod.which("ruff"):
        path_to_label = {fp: lbl for lbl, fp in py_paths}
        for i in range(0, len(py_paths), 100):
            batch = [fp for _, fp in py_paths[i : i + 100]]
            try:
                proc = subp.run(
                    ["ruff", "check", "--output-format=concise", "--no-fix"] + batch,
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

    if sh_paths and shutil_mod.which("shellcheck"):
        path_to_label = {fp: lbl for lbl, fp in sh_paths}
        for i in range(0, len(sh_paths), 100):
            batch = [fp for _, fp in sh_paths[i : i + 100]]
            try:
                proc = subp.run(["shellcheck", "-f", "gcc"] + batch, capture_output=True, text=True, timeout=20)
                for line in proc.stdout.splitlines():
                    m = re.match(r"^(.+?):(\d+):\d+:\s*(error|warning|note):\s*(.+)$", line.strip())
                    if m and m.group(3) != "note":
                        fp, ln, level, desc = m.groups()
                        lbl = path_to_label.get(os.path.abspath(fp), fp)
                        sev = "CRITICAL" if level == "error" else "IMPORTANT"
                        by_file.setdefault(lbl, []).append(f"- **{lbl}** (Line {ln}): [{sev}] [shellcheck] {desc}")
            except Exception:
                pass

    return by_file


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
        if start_no <= int(m.group(1)) <= end_no:
            matched.append(line)
    return matched[:10]
