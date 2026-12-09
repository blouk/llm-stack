"""Safe SEARCH/REPLACE fix workflow with syntax verification and unified diff preview."""

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time

from .core import (
    RUN_DIR,
    atomic_write_text,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_is_up,
    http_post_json,
    load_config,
    router_url,
)
from .nodes import ensure_router_running
from .review import _discover_reviewers, _iter_directory_files

# --- SAFE SEARCH/REPLACE FIX WORKFLOW ---

SEARCH_REPLACE_RE = re.compile(
    r"<{4,}[ \t]*(?:SEARCH|ORIGINAL)[ \t]*\r?\n(.*?)\r?\n={4,}[ \t]*\r?\n(.*?)(?:\r?\n)?>{4,}[ \t]*(?:REPLACE|UPDATED)",
    re.DOTALL | re.IGNORECASE,
)

FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)


def _parse_search_replace_blocks(text):
    return [(m.group(1), m.group(2)) for m in SEARCH_REPLACE_RE.finditer(text)]


def _extract_full_file_fallback(raw_reply, original):
    """If the model returned a full rewritten file in a fenced code block, safely extract it."""
    matches = [m.group(1) for m in FENCED_CODE_RE.finditer(raw_reply)]
    if not matches:
        return None
    candidate = max(matches, key=len)
    orig_lines = len(original.splitlines())
    cand_lines = len(candidate.splitlines())
    # Guard against replacing a whole file with a tiny snippet
    if orig_lines >= 20 and cand_lines < int(orig_lines * 0.6):
        return None
    if original.endswith("\n") and not candidate.endswith("\n"):
        candidate += "\n"
    return candidate


def _leading_indent(line):
    return line[: len(line) - len(line.lstrip(" \t"))]


def _match_and_replace_lines(original, search, replace):
    # Tier 1: exact substring match (refuse ambiguous multiple matches)
    count = original.count(search)
    if count > 1:
        return None, count
    if count == 1:
        if replace == "":
            pos = original.find(search)
            end = pos + len(search)
            at_line_start = pos == 0 or original[pos - 1] == "\n"
            if at_line_start and not search.endswith("\n"):
                if end < len(original) and original[end] == "\n":
                    return original[:pos] + original[end + 1 :], 1
                if end + 1 < len(original) and original[end : end + 2] == "\r\n":
                    return original[:pos] + original[end + 2 :], 1
        return original.replace(search, replace, 1), 1

    orig_lines = original.splitlines(keepends=True)
    search_lines = search.splitlines()
    if not search_lines:
        return None, 0

    # Tier 2: line-by-line rstrip match
    target_r = [l.rstrip() for l in search_lines]
    n = len(target_r)
    r_matches = []
    for i in range(len(orig_lines) - n + 1):
        if [orig_lines[i + j].rstrip() for j in range(n)] == target_r:
            r_matches.append(i)
    if len(r_matches) == 1:
        i = r_matches[0]
        nl = "\r\n" if orig_lines[i].endswith("\r\n") else "\n"
        rep_lines = [l + nl for l in replace.splitlines()]
        if replace == "":
            rep_lines = []
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    # Tier 3: unique stripped-line window match with verified uniform indentation shift
    target_s = [l.strip() for l in search_lines]
    s_matches = []
    for i in range(len(orig_lines) - n + 1):
        if [orig_lines[i + j].strip() for j in range(n)] == target_s:
            s_matches.append(i)
    if len(s_matches) == 1:
        i = s_matches[0]
        # Verify relative indentation consistency across all non-empty lines so Python nesting cannot be corrupted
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
            for line in replace.splitlines():
                if not line.strip():
                    rep_lines.append(nl)
                    continue
                if search_base and line.startswith(search_base):
                    adjusted = orig_base + line[len(search_base) :]
                elif not search_base:
                    adjusted = orig_base + line
                else:
                    # Dedented relative to search_base: shift only when indentation style matches cleanly
                    cur_ind = _leading_indent(line)
                    if not search_base.startswith(cur_ind):
                        return None, 0
                    dedent_suffix = search_base[len(cur_ind) :]
                    if not orig_base.endswith(dedent_suffix):
                        return None, 0
                    new_ind = orig_base[: len(orig_base) - len(dedent_suffix)]
                    adjusted = new_ind + line[len(cur_ind) :]
                rep_lines.append(adjusted + nl)
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    return None, 0


def _apply_search_replace_blocks(original, blocks):
    updated = original
    applied = 0
    skipped = 0
    for idx, (search, replace) in enumerate(blocks, 1):
        if not search.strip():
            skipped += 1
            print(f"  [warn] Edit #{idx} has empty SEARCH block (skipped)")
            continue
        new_text, count = _match_and_replace_lines(updated, search, replace)
        if new_text is not None:
            updated = new_text
            applied += 1
        elif count > 1:
            skipped += 1
            first_line = search.splitlines()[0].strip() if search.splitlines() else ""
            print(
                f"  [warn] Edit #{idx} matched {count} times (ambiguous; starts with: {first_line[:70]!r}) — skipped"
            )
        else:
            skipped += 1
            first_line = search.splitlines()[0].strip() if search.splitlines() else ""
            print(f"  [warn] Edit #{idx} did not match (starts with: {first_line[:70]!r}) — skipped")
    return updated, applied, skipped


def _check_syntax(filepath, content):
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
    """Match a filename token at path/word boundaries (avoids matching parent dir names)."""
    candidates = [rel_display, basename]
    if extra_tokens:
        candidates.extend(extra_tokens)
    seen = set()
    for tok in candidates:
        if not tok or tok in seen:
            continue
        seen.add(tok)
        pat = r"(?<![\w./-])" + re.escape(tok) + r"(?![\w./-])"
        if re.search(pat, line, flags=re.IGNORECASE):
            return True
    return False


_SEVERITY_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?:critical|important|suggestions?|summary|findings|overview|code\s+review|review\s+summary)\b",
    re.IGNORECASE,
)
_FILE_EXT_IN_HEADING_RE = re.compile(r"(?:/|\.[a-z0-9_+-]{1,8}\b)", re.IGNORECASE)


def _extract_file_guidance(guidance_body, rel_display, basename, extra_tokens=()):
    """
    Extract only the review sections/bullets that specifically target (rel_display / basename),
    preventing cross-file bleed when fixing from a multi-file review report.
    """
    lines = guidance_body.splitlines()
    blocks = []  # list of (heading, file_heading, item_header, item_lines)
    current_heading = ""
    current_file_heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("#"):
            # Track whether this heading is a severity/section heading or a file heading
            # (never mistake filenames like `### llm_stack/review.py` for a severity heading)
            if _SEVERITY_HEADING_RE.match(stripped) and not _FILE_EXT_IN_HEADING_RE.search(stripped):
                current_heading = stripped
                current_file_heading = ""
            else:
                current_file_heading = stripped
            i += 1
            continue

        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            item_lines = [line]
            item_header = stripped
            i += 1
            while i < len(lines):
                nxt = lines[i]
                nxt_s = nxt.strip()
                if not nxt_s:
                    # Peek ahead: keep blank line only if followed by indented continuation
                    if i + 1 < len(lines) and (lines[i + 1].startswith("  ") or lines[i + 1].startswith("\t")):
                        item_lines.append(nxt)
                        i += 1
                        continue
                    break
                if nxt_s.startswith("#") or re.match(r"^([-*]|\d+\.)\s+", nxt_s):
                    # Top-level bullet (not indented) starts a new item
                    if not (nxt.startswith("  ") or nxt.startswith("\t")):
                        break
                item_lines.append(nxt)
                i += 1
            blocks.append((current_heading, current_file_heading, item_header, item_lines))
            continue

        # Also capture prose paragraphs directly under an explicit file heading (e.g. `### router.py`)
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

    matched_by_heading = {}
    matched_count = 0
    for heading, file_heading, item_header, item_lines in blocks:
        # Match strictly on the bullet header or enclosing file heading (not arbitrary mentions in another file's body)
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


def _print_colored_diff(diff_lines):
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


def _is_virtual_review_target(tok):
    return tok == "stdin" or tok.startswith("git ")


def _parse_review_report(filepath):
    """Detect a saved llm-stack review report and extract its base dir and target files."""
    if not os.path.isfile(filepath):
        return False, None, []
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            head = [f.readline().strip() for _ in range(8)]
    except OSError:
        return False, None, []

    base_dir = None
    targets = []
    diff_files = []
    found_marker = False
    for line in head:
        if line.startswith("# Review base:"):
            base_dir = line.split(":", 1)[1].strip()
            found_marker = True
        elif line.startswith("# Review targets:"):
            raw = line.split(":", 1)[1].strip()
            targets = [t.strip() for t in raw.split(",") if t.strip() and not _is_virtual_review_target(t.strip())]
            found_marker = True
        elif line.startswith("# Review files:"):
            raw = line.split(":", 1)[1].strip()
            diff_files = [t.strip() for t in raw.split(",") if t.strip()]
            found_marker = True
    return found_marker, base_dir, (targets or diff_files)


def _resolve_fix_files(targets, exts=None, base_dir=None):
    resolved = []
    seen = set()
    for target in targets:
        candidate = target
        if not os.path.exists(candidate) and base_dir:
            alt = os.path.join(base_dir, target)
            if os.path.exists(alt):
                candidate = alt

        if os.path.isdir(candidate):
            for _, full in _iter_directory_files(candidate, exts=exts):
                if full not in seen:
                    seen.add(full)
                    resolved.append(full)
        elif os.path.isfile(candidate):
            full = os.path.abspath(candidate)
            if full not in seen:
                seen.add(full)
                resolved.append(full)
        else:
            print(f"Error: path not found '{target}'.")
            sys.exit(1)
    return resolved


def cmd_fix(args):
    cfg = load_config()
    rurl = router_url(cfg)
    if not http_is_up(f"{rurl}/stats") and not http_is_up(f"{rurl}/health"):
        if not ensure_router_running(cfg):
            print(f"Error: router is not running at {rurl}. Run 'llm-stack start'.")
            sys.exit(1)

    from_file = args.from_file
    raw_targets = list(args.files)
    report_base = None

    # Allow both `llm-stack fix run/last-review.md` and `llm-stack fix` (no args)
    if len(raw_targets) == 1 and not from_file:
        is_rep, rep_base, rep_targets = _parse_review_report(raw_targets[0])
        if is_rep:
            from_file = raw_targets[0]
            raw_targets = rep_targets
            report_base = rep_base
            print(f"[info] Detected review report '{from_file}' -> targeting: {', '.join(raw_targets)}")

    if not raw_targets:
        candidate_report = from_file or os.path.join(RUN_DIR, "last-review.md")
        if candidate_report != "-" and os.path.isfile(candidate_report):
            is_rep, rep_base, rep_targets = _parse_review_report(candidate_report)
            if is_rep and rep_targets:
                from_file = candidate_report
                raw_targets = rep_targets
                report_base = rep_base
                print(f"[info] Loaded targets from '{candidate_report}': {', '.join(raw_targets)}")

    target_files = _resolve_fix_files(raw_targets, exts=args.ext, base_dir=report_base)
    if not target_files:
        print("Usage: llm-stack fix [file_or_dir...|review.md] [--from review.md] [--instruction '...']")
        sys.exit(1)

    # Gather review / fix instructions
    guidance_parts = []
    if from_file:
        if from_file == "-":
            guidance_parts.append(sys.stdin.read())
        else:
            if not os.path.isfile(from_file):
                print(f"Error: review file not found '{from_file}'.")
                sys.exit(1)
            with open(from_file, "r", encoding="utf-8", errors="replace") as f:
                guidance_parts.append(f.read())
    elif not args.instruction:
        last_review = os.path.join(RUN_DIR, "last-review.md")
        if os.path.isfile(last_review):
            print(f"[info] Using cached last review: {last_review}")
            with open(last_review, "r", encoding="utf-8", errors="replace") as f:
                guidance_parts.append(f.read())
        else:
            print("Error: no review found. Run 'llm-stack review <file>' first, or pass --from <file> or --instruction '...'.")
            sys.exit(1)

    if args.instruction:
        guidance_parts.append(f"Additional user instruction:\n{args.instruction}")

    guidance = "\n\n".join(p.strip() for p in guidance_parts if p.strip())

    # Pick ordered fixer candidates (explicit --role, or topology-aware online coder with automatic failover)
    if args.role:
        rinfo = (cfg.get("roles") or {}).get(args.role) or {}
        role_ctx = int((rinfo.get("options") or {}).get("num_ctx", 16384))
        fixer_candidates = [{"target": args.role, "node": rinfo.get("backend", "?"), "ctx": role_ctx}]
    else:
        reviewers = _discover_reviewers(cfg, deep=args.deep)
        if not reviewers:
            print("Error: no reachable machine available.")
            sys.exit(1)
        # In parent-first mode prefer parent coder with children as failover; in offload mode prefer children with parent as failover
        parent_b = get_parent_backend(cfg)
        if get_orchestration_mode(cfg) == "offload":
            fixer_candidates = sorted(
                reviewers,
                key=lambda r: (0 if get_node_role(cfg, r["node"]) == "child" else 1),
            )
        else:
            fixer_candidates = sorted(
                reviewers,
                key=lambda r: (0 if r["node"] == parent_b else 1),
            )
    fixer_target = fixer_candidates[0]["target"]
    fixer_ctx = int(fixer_candidates[0].get("ctx", 8192))

    print(f"=== SAFE FIX MODE (model: {fixer_target}) ===")
    if args.dry_run:
        print("[mode] Dry-run enabled (no files will be modified)")
    if args.patch:
        print(f"[mode] Unified diff patch will be saved to {args.patch}")

    # Strip metadata header lines when isolating per-file findings
    guidance_body = "\n".join(
        line
        for line in guidance.splitlines()
        if not line.startswith("# Review base:")
        and not line.startswith("# Review targets:")
        and not line.startswith("# Review files:")
        and not line.startswith("# Review skipped:")
    )

    all_patches = []
    sys_prompt = (
        "You are a senior software engineer applying requested fixes to a source file.\n"
        "Apply every valid fix from the review or instruction that targets this file "
        "(skip only suggestions that would break syntax, such as comments in JSON).\n"
        "Output edits using one or more exact SEARCH/REPLACE blocks in this exact format:\n"
        "<<<<<<< SEARCH\n"
        "exact verbatim lines from the file\n"
        "=======\n"
        "replacement lines\n"
        ">>>>>>> REPLACE\n\n"
        "Rules:\n"
        "- Every SEARCH block MUST copy existing lines from the target file verbatim (exact indentation, no line numbers).\n"
        "- Keep each SEARCH block small (3-15 lines with 2-3 surrounding context lines); never copy the entire file into one block.\n"
        "- Keep changes minimal, preserve existing style, and output valid code."
    )

    for fpath in target_files:
        rel_display = os.path.relpath(fpath, os.getcwd())
        bname = os.path.basename(fpath)
        extra_tokens = []
        if report_base:
            try:
                rel_from_base = os.path.relpath(fpath, report_base)
                if rel_from_base and not rel_from_base.startswith(".."):
                    extra_tokens.append(rel_from_base)
            except ValueError:
                pass

        # Strictly isolate review findings for this file to prevent cross-file hallucinations
        file_guidance = guidance_body
        if from_file or not args.instruction:
            filtered_text, matched_count = _extract_file_guidance(
                guidance_body, rel_display, bname, extra_tokens=extra_tokens
            )
            if matched_count > 0:
                file_guidance = filtered_text
                if args.instruction:
                    file_guidance = f"{file_guidance}\n\nAdditional user instruction:\n{args.instruction}"
            elif not args.instruction and (
                len(target_files) > 1
                or re.search(r"\bno concrete bugs (?:were )?found\b", guidance_body, re.IGNORECASE)
            ):
                print(f"\n[skip] {rel_display} (no review findings targeting this file)")
                continue

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                original = f.read()
        except UnicodeDecodeError:
            print(f"\n[skip] {rel_display} is not valid UTF-8 (skipped to avoid encoding corruption).")
            continue

        if len(original) > args.max_chars:
            print(f"\n[skip] {rel_display} is too large ({len(original)} chars > --max-chars {args.max_chars}).")
            continue

        safe_ctx_chars = int(max(2048, fixer_ctx - 2500) * 3.0)
        if len(original) + len(file_guidance) > safe_ctx_chars:
            print(
                f"  [warn] {rel_display} + guidance ({len(original) + len(file_guidance)} chars) may exceed "
                f"'{fixer_target}' num_ctx={fixer_ctx} (~{safe_ctx_chars} chars); consider --role with >=16k context."
            )

        print(f"\n--- Generating fixes for {rel_display} ({len(original.splitlines())} lines) ---", flush=True)
        user_prompt = (
            f"Target file to edit: {rel_display}\n"
            f"Apply the valid fixes below to {bname} using SEARCH/REPLACE blocks.\n\n"
            f"Findings / Fix instructions for {bname}:\n{file_guidance}\n\n"
            f"Current content of {rel_display}:\n```\n{original}\n```"
        )
        fix_opts = {"temperature": 0.0}
        if args.max_tokens is not None:
            fix_opts["num_predict"] = args.max_tokens

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        updated = None
        applied = 0
        raw_reply = ""
        for attempt in (1, 2):
            t0 = time.time()
            body = None
            backend = "?"
            model = "?"
            last_exc = None
            for c_idx, cand in enumerate(list(fixer_candidates)):
                try:
                    body, backend, model = http_post_json(
                        f"{rurl}/api/chat",
                        {
                            "model": cand["target"],
                            "messages": messages,
                            "options": fix_opts,
                            "think": False,
                            "stream": False,
                        },
                        timeout=420.0,
                    )
                    if c_idx > 0:
                        # Promote working failover candidate for subsequent files/attempts
                        fixer_candidates = fixer_candidates[c_idx:] + fixer_candidates[:c_idx]
                        fixer_target = fixer_candidates[0]["target"]
                        fixer_ctx = int(fixer_candidates[0].get("ctx", 8192))
                    break
                except Exception as exc:
                    last_exc = exc
                    if c_idx + 1 < len(fixer_candidates):
                        nxt = fixer_candidates[c_idx + 1]
                        print(
                            f"  [warn] Fixer '{cand['target']}' failed ({exc}); "
                            f"failing over to '{nxt['target']}'...",
                            flush=True,
                        )
            if body is None:
                print(f"  [ERR] Model call failed: {last_exc}")
                break

            wall = time.time() - t0
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            raw_reply = (body.get("message", {}).get("content") or "").strip()
            attempt_lbl = "" if attempt == 1 else " (retry)"
            print(f"  [{backend}:{model}]{attempt_lbl} {eval_c} tok @ {tps:.1f} tok/s ({wall:.1f}s)")

            if "NO_CHANGES_NEEDED" in raw_reply and "<<<<<<< SEARCH" not in raw_reply:
                print("  No changes needed.")
                updated = original
                break

            blocks = _parse_search_replace_blocks(raw_reply)
            if blocks:
                cand, n_app, n_skip = _apply_search_replace_blocks(original, blocks)
                if n_app > 0 and cand != original:
                    updated = cand
                    applied = n_app
                    break
                retry_reason = f"Your SEARCH blocks did not match verbatim ({n_skip} failed)."
            else:
                fallback = _extract_full_file_fallback(raw_reply, original)
                if fallback is not None and fallback != original:
                    print("  [info] Model returned a full rewritten file; computing unified diff...")
                    updated = fallback
                    applied = 1
                    break
                retry_reason = (
                    "Your output contained neither valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks "
                    "nor a complete rewritten file."
                )

            if attempt == 1:
                print(f"  [retry] {retry_reason} Requesting strict format...")
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{retry_reason}\n"
                            "Retry now: output ONLY exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks "
                            "(copying original lines verbatim, 3-15 lines each), with no prose."
                        ),
                    }
                )
            else:
                print(f"  [warn] Still no applicable edits after retry ({retry_reason}).")
                if args.raw:
                    print(raw_reply)

        if updated is None or updated == original:
            continue

        syntax_ok, syntax_msg = _check_syntax(fpath, updated)
        if syntax_msg:
            tag = "OK" if syntax_ok else "WARN"
            print(f"  [check:{tag}] {syntax_msg}")

        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_display}",
                tofile=f"b/{rel_display}",
            )
        )
        if not diff_lines:
            print("  Diff is empty.")
            continue

        print()
        _print_colored_diff(diff_lines)
        print()

        if args.dry_run:
            continue

        if not syntax_ok and not args.force:
            print(f"  [blocked] Refusing to apply/emit {rel_display} due to syntax error (pass --force to override).")
            continue

        if args.patch:
            all_patches.append("".join(diff_lines))
            continue

        should_apply = args.yes
        if not should_apply:
            prompt_str = f"Apply {applied} edit(s) to {rel_display}? [y/N]: "
            if from_file == "-":
                try:
                    with open("/dev/tty", "r", encoding="utf-8") as tty_in:
                        sys.stdout.write(prompt_str)
                        sys.stdout.flush()
                        ans = tty_in.readline().strip().lower()
                        should_apply = ans in ("y", "yes", "o", "oui")
                except OSError:
                    print("  [skipped] stdin was consumed by '--from -' and /dev/tty is unavailable (use --yes, --dry-run, or --patch).")
                    should_apply = False
            else:
                try:
                    ans = input(prompt_str).strip().lower()
                    should_apply = ans in ("y", "yes", "o", "oui")
                except EOFError:
                    should_apply = False

        if should_apply:
            atomic_write_text(fpath, updated, encoding="utf-8")
            print(f"  [applied] Updated {rel_display}")
        else:
            print(f"  [skipped] Left {rel_display} unchanged")

    if args.patch:
        if all_patches:
            atomic_write_text(args.patch, "".join(all_patches), encoding="utf-8")
            print(f"\n[patch] Saved unified diff to {args.patch} (apply with: git apply {args.patch})")
        else:
            print(f"\n[patch] No applicable edits generated; '{args.patch}' was not written.")

