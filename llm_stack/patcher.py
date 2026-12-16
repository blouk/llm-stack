"""Three-tier SEARCH/REPLACE patch engine, syntax validators, report guidance parser, and large-file windowing."""

import ast
import json
import os
import re
import shutil
import subprocess

SEARCH_REPLACE_RE = re.compile(
    r"<{4,}[ \t]*(?:SEARCH|ORIGINAL)[ \t]*\r?\n(.*?)\r?\n={4,}[ \t]*\r?\n(.*?)(?:\r?\n)?>{4,}[ \t]*(?:REPLACE|UPDATED)",
    re.DOTALL | re.IGNORECASE,
)
FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
_SEVERITY_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?:critical|important|suggestions?|summary|findings|overview|code\s+review|review\s+summary)\b",
    re.IGNORECASE,
)
_FILE_EXT_IN_HEADING_RE = re.compile(r"(?:/|\.[a-z0-9_+-]{1,8}\b)", re.IGNORECASE)
_CITED_LINE_RANGE_RE = re.compile(r"\bLines?\s+(\d+)(?:\s*[-–]\s*(\d+))?\b", re.IGNORECASE)
_OMITTED_MARKER_PREFIX = "# ... [OMITTED UNCHANGED LINES "


def parse_search_replace_blocks(text):
    return [(m.group(1), m.group(2)) for m in SEARCH_REPLACE_RE.finditer(text)]


def _extract_fenced_blocks(text):
    """Extract outer Markdown fenced code blocks safely, even when inner lines contain triple backticks."""
    blocks = []
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        m_open = re.match(r"^[ \t]*(`{3,})[a-zA-Z0-9_+-]*[ \t]*\r?\n?$", lines[i])
        if not m_open:
            i += 1
            continue
        fence_len = len(m_open.group(1))
        close_idx = None
        # Find the last matching closing fence at column 0..indent when a block is the primary fence,
        # or the first matching fence of length >= fence_len that has no trailing text.
        j = i + 1
        while j < len(lines):
            m_close = re.match(r"^[ \t]*(`{" + str(fence_len) + r",})[ \t]*\r?\n?$", lines[j])
            if m_close and len(m_close.group(1)) >= fence_len:
                close_idx = j
                # If an outer fence uses >3 backticks, first exact/longer match closes it;
                # for 3-backtick fences, keep scanning if another closing fence appears later
                # with no intervening opening fence header? No — if it's a full-file reply,
                # check whether remaining lines are empty/whitespace or another fence.
                break
            j += 1
        if close_idx is not None:
            # Handle embedded ``` inside a full-file block when a later closing ``` exists near the end
            if fence_len == 3:
                later_close = None
                for k in range(len(lines) - 1, close_idx, -1):
                    if re.match(r"^[ \t]*`{3,}[ \t]*\r?\n?$", lines[k]):
                        # Only extend to later_close if lines between close_idx and later_close look like code
                        # (not a second independent fenced block with a language tag).
                        between = lines[close_idx + 1 : k]
                        if not any(re.match(r"^[ \t]*`{3,}[a-zA-Z0-9_+-]+[ \t]*\r?\n?$", bl) for bl in between):
                            later_close = k
                        break
                if later_close is not None:
                    close_idx = later_close
            body = "".join(lines[i + 1 : close_idx])
            if body.endswith("\r\n"):
                body = body[:-2]
            elif body.endswith("\n"):
                body = body[:-1]
            blocks.append(body)
            i = close_idx + 1
        else:
            i += 1
    return blocks


def extract_full_file_fallback(raw_reply, original):
    """If the model returned a full rewritten file in a fenced code block, safely extract it."""
    matches = _extract_fenced_blocks(raw_reply)
    if not matches:
        return None
    candidate = max(matches, key=len)
    orig_lines = len(original.splitlines())
    cand_lines = len(candidate.splitlines())
    if orig_lines >= 20 and cand_lines < int(orig_lines * 0.6):
        return None
    if 4 <= orig_lines < 20 and cand_lines < max(2, int(orig_lines * 0.5)):
        return None
    if original.endswith("\n") and not candidate.endswith("\n"):
        candidate += "\n"
    return candidate


def _leading_indent(line):
    return line[: len(line) - len(line.lstrip(" \t"))]


def match_and_replace_lines(original, search, replace):
    if _OMITTED_MARKER_PREFIX in search:
        return None, 0

    count = original.count(search)
    if count > 1:
        return None, count
    if count == 1:
        if replace == "":
            pos = original.find(search)
            end = pos + len(search)
            if (pos == 0 or original[pos - 1] == "\n") and not search.endswith("\n"):
                if end < len(original) and original[end] == "\n":
                    return original[:pos] + original[end + 1 :], 1
                if end + 1 < len(original) and original[end : end + 2] == "\r\n":
                    return original[:pos] + original[end + 2 :], 1
        return original.replace(search, replace, 1), 1

    orig_lines = original.splitlines(keepends=True)
    search_lines = search.splitlines()
    if not search_lines:
        return None, 0

    target_r = [l.rstrip() for l in search_lines]
    n = len(target_r)
    r_matches = [i for i in range(len(orig_lines) - n + 1) if [orig_lines[i + j].rstrip() for j in range(n)] == target_r]
    if len(r_matches) > 1:
        return None, len(r_matches)
    if len(r_matches) == 1:
        i = r_matches[0]
        nl = "\r\n" if orig_lines[i].endswith("\r\n") else "\n"
        rep_lines = [] if replace == "" else [l + nl for l in replace.replace("\r\n", "\n").split("\n")]
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    target_s = [l.strip() for l in search_lines]
    s_matches = [i for i in range(len(orig_lines) - n + 1) if [orig_lines[i + j].strip() for j in range(n)] == target_s]
    if len(s_matches) > 1:
        return None, len(s_matches)
    if len(s_matches) == 1:
        i = s_matches[0]
        non_empty_pairs = [
            (_leading_indent(orig_lines[i + j]), _leading_indent(search_lines[j]))
            for j in range(n)
            if orig_lines[i + j].strip()
        ]
        if not non_empty_pairs:
            return None, 0
        orig_base = min((oi for oi, _ in non_empty_pairs), key=len)
        search_base = min((si for _, si in non_empty_pairs), key=len)
        for oi, si in non_empty_pairs:
            if not oi.startswith(orig_base) or not si.startswith(search_base):
                return None, 0
            if oi[len(orig_base) :] != si[len(search_base) :]:
                return None, 0

        nl = "\r\n" if orig_lines[i].endswith("\r\n") else "\n"
        rep_lines = []
        if replace != "":
            for line in replace.replace("\r\n", "\n").split("\n"):
                if not line.strip():
                    rep_lines.append(nl)
                    continue
                if search_base and line.startswith(search_base):
                    adjusted = orig_base + line[len(search_base) :]
                elif not search_base:
                    adjusted = orig_base + line
                else:
                    cur_ind = _leading_indent(line)
                    if not search_base.startswith(cur_ind):
                        return None, 0
                    dedent_suffix = search_base[len(cur_ind) :]
                    if not orig_base.endswith(dedent_suffix):
                        return None, 0
                    adjusted = orig_base[: len(orig_base) - len(dedent_suffix)] + line[len(cur_ind) :]
                rep_lines.append(adjusted + nl)
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    return None, 0


def apply_search_replace_blocks(original, blocks):
    updated, applied, skipped = original, 0, 0
    for idx, (search, replace) in enumerate(blocks, 1):
        if not search.strip():
            skipped += 1
            print(f"  [warn] Edit #{idx} has empty SEARCH block (skipped)")
            continue
        new_text, count = match_and_replace_lines(updated, search, replace)
        if new_text is not None:
            updated = new_text
            applied += 1
        elif count > 1:
            skipped += 1
            first_line = search.splitlines()[0].strip() if search.splitlines() else ""
            print(f"  [warn] Edit #{idx} matched {count} times (ambiguous; starts with: {first_line[:70]!r}) — skipped")
        else:
            skipped += 1
            first_line = search.splitlines()[0].strip() if search.splitlines() else ""
            print(f"  [warn] Edit #{idx} did not match (starts with: {first_line[:70]!r}) — skipped")
    return updated, applied, skipped


def check_syntax(filepath, content):
    _, ext = os.path.splitext(filepath.lower())
    if ext == ".py":
        try:
            ast.parse(content, filename=filepath)
            return True, "Python AST syntax OK"
        except SyntaxError as exc:
            return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
    if ext == ".json":
        try:
            json.loads(content)
            return True, "JSON syntax OK"
        except Exception as exc:
            return False, f"JSON syntax error: {exc}"
    first_line = content.splitlines()[0] if content.splitlines() else ""
    if ext in (".sh", ".bash") or bool(re.match(r"^#!.*\b(?:ba|da|a)?sh\b", first_line)):
        if not shutil.which("bash"):
            return True, None
        try:
            proc = subprocess.run(["bash", "-n"], input=content, text=True, capture_output=True, timeout=10)
        except Exception:
            return True, None
        if proc.returncode == 0:
            return True, "Bash syntax OK"
        err = (proc.stderr or "").strip().splitlines()[0] if proc.stderr else "syntax error"
        return False, f"Bash syntax error: {err}"
    return True, None


def _token_matches_file(line, rel_display, basename, extra_tokens=()):
    candidates = [rel_display, basename] + list(extra_tokens or ())
    seen = set()
    for tok in candidates:
        if not tok or tok in seen:
            continue
        seen.add(tok)
        if re.search(r"(?<![\w./-])" + re.escape(tok) + r"(?![\w./-])", line, flags=re.IGNORECASE):
            return True
    return False


def extract_file_guidance(guidance_body, rel_display, basename, extra_tokens=()):
    """Extract only the review sections/bullets that specifically target `(rel_display / basename)`."""
    lines = guidance_body.splitlines()
    blocks, current_heading, current_file_heading, i = [], "", "", 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("#"):
            if _SEVERITY_HEADING_RE.match(stripped) and not _FILE_EXT_IN_HEADING_RE.search(stripped):
                current_heading, current_file_heading = stripped, ""
            else:
                current_file_heading = stripped
            i += 1
            continue
        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            item_lines, item_header = [line], stripped
            i += 1
            while i < len(lines):
                nxt = lines[i]
                nxt_s = nxt.strip()
                if not nxt_s:
                    if i + 1 < len(lines) and (lines[i + 1].startswith("  ") or lines[i + 1].startswith("\t")):
                        item_lines.append(nxt)
                        i += 1
                        continue
                    break
                if (nxt_s.startswith("#") or re.match(r"^([-*]|\d+\.)\s+", nxt_s)) and not (
                    nxt.startswith("  ") or nxt.startswith("\t")
                ):
                    break
                item_lines.append(nxt)
                i += 1
            blocks.append((current_heading, current_file_heading, item_header, item_lines))
            continue
        if stripped and current_file_heading:
            para_lines = [line]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                nxt_s = nxt.strip()
                if not nxt_s or nxt_s.startswith("#") or re.match(r"^([-*]|\d+\.)\s+", nxt_s):
                    break
                para_lines.append(nxt)
                i += 1
            blocks.append((current_heading, current_file_heading, stripped, para_lines))
            continue
        i += 1

    matched_by_heading, matched_count = {}, 0
    for heading, file_heading, item_header, item_lines in blocks:
        if _token_matches_file(item_header, rel_display, basename, extra_tokens=extra_tokens) or (
            file_heading and _token_matches_file(file_heading, rel_display, basename, extra_tokens=extra_tokens)
        ):
            matched_by_heading.setdefault(heading, []).append("\n".join(item_lines))
            matched_count += 1

    if matched_count == 0:
        return "", 0
    out_parts = []
    for heading, items in matched_by_heading.items():
        if heading:
            out_parts.append(heading)
        out_parts.extend(items)
        out_parts.append("")
    return "\n".join(out_parts).strip(), matched_count


def parse_review_report(filepath):
    """Detect a saved llm-stack review report and extract its base dir and target files."""
    if not os.path.isfile(filepath):
        return False, None, []
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            head = [f.readline().strip() for _ in range(8)]
    except OSError:
        return False, None, []

    base_dir, targets, diff_files, found_marker = None, [], [], False
    for line in head:
        if line.startswith("# Review base:"):
            base_dir, found_marker = line.split(":", 1)[1].strip(), True
        elif line.startswith("# Review targets:"):
            raw = line.split(":", 1)[1].strip()
            targets = [t.strip() for t in raw.split(",") if t.strip() and not (t.strip() == "stdin" or t.strip().startswith("git "))]
            found_marker = True
        elif line.startswith("# Review files:"):
            raw = line.split(":", 1)[1].strip()
            diff_files = [t.strip() for t in raw.split(",") if t.strip()]
            found_marker = True
    merged_targets = list(targets)
    for df in diff_files:
        if df not in merged_targets:
            merged_targets.append(df)
    return found_marker, base_dir, merged_targets


def build_windowed_file_excerpt(original, file_guidance, max_chars, context_lines=40):
    """
    Build a verbatim line-windowed excerpt around `(Line N)` citations when `original` exceeds `max_chars`.
    Preserves exact verbatim lines (without line-number prefixes) so returned SEARCH/REPLACE blocks
    apply cleanly back onto the full original file. Returns None if no valid citations fit `max_chars`.
    """
    if not original or not file_guidance:
        return None
    lines = original.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return None

    windows = []
    for m in _CITED_LINE_RANGE_RE.finditer(file_guidance):
        start_ln = int(m.group(1))
        end_ln = int(m.group(2)) if m.group(2) else start_ln
        if 1 <= start_ln <= total_lines:
            ws = max(1, min(start_ln, end_ln) - context_lines)
            we = min(total_lines, max(start_ln, end_ln) + context_lines)
            windows.append((ws, we))

    if not windows:
        return None
    windows.sort()
    merged = []
    for ws, we in windows:
        if merged and ws <= merged[-1][1] + 5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], we))
        else:
            merged.append((ws, we))

    parts, prev_end = [], 0
    for ws, we in merged:
        if ws > prev_end + 1:
            parts.append(f"{_OMITTED_MARKER_PREFIX}{prev_end + 1}-{ws - 1}] ...")
        parts.extend(lines[ws - 1 : we])
        prev_end = we
    if prev_end < total_lines:
        parts.append(f"{_OMITTED_MARKER_PREFIX}{prev_end + 1}-{total_lines}] ...")

    excerpt = "\n".join(parts)
    return excerpt if len(excerpt) <= max_chars else None


def print_colored_diff(diff_lines):
    for line in diff_lines:
        if line.startswith("+++") or line.startswith("---"):
            print(f"\033[1m{line}\033[0m", end="")
        elif line.startswith("@@"):
            print(f"\033[36m{line}\033[0m", end="")
        elif line.startswith("+"):
            print(f"\033[32m{line}\033[0m", end="")
        elif line.startswith("-"):
            print(f"\033[31m{line}\033[0m", end="")
        else:
            print(line, end="")
