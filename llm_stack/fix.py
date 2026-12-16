"""Safe SEARCH/REPLACE fix workflow orchestrator with failover, large-file windowing, and diff preview."""

import difflib
import os
import re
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
from .patcher import (
    FENCED_CODE_RE,
    SEARCH_REPLACE_RE,
    apply_search_replace_blocks as _apply_search_replace_blocks,
    build_windowed_file_excerpt as _build_windowed_file_excerpt,
    check_syntax as _check_syntax,
    extract_file_guidance as _extract_file_guidance,
    extract_full_file_fallback as _extract_full_file_fallback,
    match_and_replace_lines as _match_and_replace_lines,
    parse_review_report as _parse_review_report,
    parse_search_replace_blocks as _parse_search_replace_blocks,
    print_colored_diff as _print_colored_diff,
)
from .review import _discover_reviewers, _iter_directory_files


def _is_within_any_root(path, roots):
    real_p = os.path.realpath(path)
    for root in roots:
        try:
            if os.path.commonpath([root, real_p]) == root:
                return True
        except ValueError:
            continue
    return False


def _resolve_fix_files(targets, exts=None, base_dir=None, from_report=False, allowed_roots=None):
    resolved, seen = [], set()
    roots = [os.path.realpath(r) for r in (allowed_roots or [os.getcwd()])]
    for target in targets:
        if from_report and os.path.isabs(target):
            print(f"Error: refusing absolute target path '{target}' from review report.")
            sys.exit(1)
        candidate = target
        if not os.path.exists(candidate) and base_dir:
            if from_report and not _is_within_any_root(base_dir, roots):
                print(f"Error: refusing review base directory '{base_dir}' outside allowed workspace.")
                sys.exit(1)
            alt = os.path.join(base_dir, target)
            if os.path.exists(alt):
                candidate = alt

        if os.path.islink(candidate):
            print(f"Error: refusing to modify symlink '{target}'.")
            sys.exit(1)

        if from_report and not _is_within_any_root(candidate, roots):
            print(f"Error: refusing target '{target}' outside allowed workspace.")
            sys.exit(1)

        if os.path.isdir(candidate):
            for _, full in _iter_directory_files(candidate, exts=exts):
                if from_report and not _is_within_any_root(full, roots):
                    continue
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

    targets_from_report = False
    allowed_roots = [os.getcwd()]
    if len(raw_targets) == 1 and not from_file:
        is_rep, rep_base, rep_targets = _parse_review_report(raw_targets[0])
        if is_rep:
            report_dir = os.path.dirname(os.path.abspath(raw_targets[0]))
            if report_dir:
                allowed_roots.append(report_dir)
            from_file, raw_targets, report_base = raw_targets[0], rep_targets, rep_base
            targets_from_report = True
            print(f"[info] Detected review report '{from_file}' -> targeting: {', '.join(raw_targets)}")

    if not raw_targets:
        candidate_report = from_file or os.path.join(RUN_DIR, "last-review.md")
        if candidate_report != "-" and os.path.isfile(candidate_report):
            is_rep, rep_base, rep_targets = _parse_review_report(candidate_report)
            if is_rep and rep_targets:
                if from_file:
                    report_dir = os.path.dirname(os.path.abspath(from_file))
                    if report_dir:
                        allowed_roots.append(report_dir)
                from_file, raw_targets, report_base = candidate_report, rep_targets, rep_base
                targets_from_report = True
                print(f"[info] Loaded targets from '{candidate_report}': {', '.join(raw_targets)}")

    target_files = _resolve_fix_files(
        raw_targets,
        exts=args.ext,
        base_dir=report_base,
        from_report=targets_from_report,
        allowed_roots=allowed_roots,
    )
    if not target_files:
        print("Usage: llm-stack fix [file_or_dir...|review.md] [--from review.md] [--instruction '...']")
        sys.exit(1)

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

    if args.role:
        rinfo = (cfg.get("roles") or {}).get(args.role) or {}
        role_ctx = int((rinfo.get("options") or {}).get("num_ctx", 16384))
        fixer_candidates = [{"target": args.role, "node": rinfo.get("backend", "?"), "ctx": role_ctx}]
    else:
        reviewers = _discover_reviewers(cfg, deep=args.deep)
        if not reviewers:
            print("Error: no reachable machine available.")
            sys.exit(1)
        parent_b = get_parent_backend(cfg)
        if get_orchestration_mode(cfg) == "offload":
            fixer_candidates = sorted(reviewers, key=lambda r: (0 if get_node_role(cfg, r["node"]) == "child" else 1))
        else:
            fixer_candidates = sorted(reviewers, key=lambda r: (0 if r["node"] == parent_b else 1))
    fixer_target = fixer_candidates[0]["target"]
    fixer_ctx = int(fixer_candidates[0].get("ctx", 8192))

    print(f"=== SAFE FIX MODE (model: {fixer_target}) ===")
    if args.dry_run:
        print("[mode] Dry-run enabled (no files will be modified)")
    if args.patch:
        print(f"[mode] Unified diff patch will be saved to {args.patch}")

    guidance_body = "\n".join(
        line for line in guidance.splitlines()
        if not line.startswith(("# Review base:", "# Review targets:", "# Review files:", "# Review skipped:"))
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
        "- Every SEARCH block MUST copy existing lines from the target file verbatim (exact indentation, no line numbers, no `[OMITTED UNCHANGED LINES]` markers).\n"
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
                len(target_files) > 1 or re.search(r"\bno concrete bugs (?:were )?found\b", guidance_body, re.IGNORECASE)
            ):
                print(f"\n[skip] {rel_display} (no review findings targeting this file)")
                continue

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                original = f.read()
        except UnicodeDecodeError:
            print(f"\n[skip] {rel_display} is not valid UTF-8 (skipped to avoid encoding corruption).")
            continue

        shown_source = original
        windowed_mode = False
        if len(original) > args.max_chars:
            windowed = _build_windowed_file_excerpt(original, file_guidance, args.max_chars)
            if windowed is None:
                print(
                    f"\n[skip] {rel_display} is too large ({len(original)} chars > --max-chars {args.max_chars}) "
                    "and has no line-anchored windows fitting budget."
                )
                continue
            shown_source = windowed
            windowed_mode = True
            print(
                f"\n[info] {rel_display} ({len(original)} chars) exceeds --max-chars {args.max_chars}; "
                f"using line-anchored context windows ({len(shown_source)} chars)."
            )

        safe_ctx_chars = int(max(2048, fixer_ctx - 2500) * 2.5)
        if len(shown_source) + len(file_guidance) > safe_ctx_chars:
            print(
                f"  [warn] {rel_display} + guidance ({len(shown_source) + len(file_guidance)} chars) may exceed "
                f"'{fixer_target}' num_ctx={fixer_ctx} (~{safe_ctx_chars} chars); consider --role with >=16k context."
            )

        print(f"\n--- Generating fixes for {rel_display} ({len(original.splitlines())} lines) ---", flush=True)
        content_hdr = f"Windowed excerpts of {rel_display}" if windowed_mode else f"Current content of {rel_display}"
        user_prompt = (
            f"Target file to edit: {rel_display}\n"
            f"Apply the valid fixes below to {bname} using SEARCH/REPLACE blocks.\n\n"
            f"Findings / Fix instructions for {bname}:\n{file_guidance}\n\n"
            f"{content_hdr}:\n```\n{shown_source}\n```"
        )
        fix_opts = {"temperature": 0.0}
        if args.max_tokens is not None:
            fix_opts["num_predict"] = args.max_tokens
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]

        updated, applied, raw_reply = None, 0, ""
        for attempt in (1, 2):
            t0 = time.time()
            body, backend, model, last_exc = None, "?", "?", None
            for c_idx, cand in enumerate(list(fixer_candidates)):
                try:
                    body, backend, model = http_post_json(
                        f"{rurl}/api/chat",
                        {"model": cand["target"], "messages": messages, "options": fix_opts, "think": False, "stream": False},
                        timeout=420.0,
                    )
                    if c_idx > 0:
                        fixer_candidates = fixer_candidates[c_idx:] + fixer_candidates[:c_idx]
                        fixer_target = fixer_candidates[0]["target"]
                        fixer_ctx = int(fixer_candidates[0].get("ctx", 8192))
                    break
                except Exception as exc:
                    last_exc = exc
                    if c_idx + 1 < len(fixer_candidates):
                        print(f"  [warn] Fixer '{cand['target']}' failed ({exc}); failing over to '{fixer_candidates[c_idx + 1]['target']}'...", flush=True)
            if body is None:
                print(f"  [ERR] Model call failed: {last_exc}")
                break

            wall = time.time() - t0
            eval_c, eval_ns = body.get("eval_count", 0), body.get("eval_duration", 0)
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            raw_reply = (body.get("message", {}).get("content") or "").strip()
            print(f"  [{backend}:{model}]{'' if attempt == 1 else ' (retry)'} {eval_c} tok @ {tps:.1f} tok/s ({wall:.1f}s)")

            if "NO_CHANGES_NEEDED" in raw_reply and "<<<<<<< SEARCH" not in raw_reply:
                print("  No changes needed.")
                updated = original
                break

            blocks = _parse_search_replace_blocks(raw_reply)
            if blocks:
                cand, n_app, n_skip = _apply_search_replace_blocks(original, blocks)
                if n_app > 0 and cand != original:
                    updated, applied = cand, n_app
                    break
                retry_reason = f"Your SEARCH blocks did not match verbatim ({n_skip} failed)."
            else:
                fallback = None if windowed_mode else _extract_full_file_fallback(raw_reply, original)
                if fallback is not None and fallback != original:
                    print("  [info] Model returned a full rewritten file; computing unified diff...")
                    updated, applied = fallback, 1
                    break
                retry_reason = "Your output contained no valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks."

            if attempt == 1:
                print(f"  [retry] {retry_reason} Requesting strict format...")
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"{retry_reason}\nRetry now: output ONLY exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks (copying original lines verbatim, 3-15 lines each), with no prose.",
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
            print(f"  [check:{'OK' if syntax_ok else 'WARN'}] {syntax_msg}")

        raw_diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_display}",
                tofile=f"b/{rel_display}",
            )
        )
        diff_lines = []
        for dl in raw_diff_lines:
            if dl.endswith("\n"):
                diff_lines.append(dl)
            else:
                diff_lines.append(dl + "\n\\ No newline at end of file\n")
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
                        should_apply = tty_in.readline().strip().lower() in ("y", "yes", "o", "oui")
                except OSError:
                    print("  [skipped] stdin was consumed by '--from -' and /dev/tty is unavailable (use --yes, --dry-run, or --patch).")
            else:
                try:
                    should_apply = input(prompt_str).strip().lower() in ("y", "yes", "o", "oui")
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
