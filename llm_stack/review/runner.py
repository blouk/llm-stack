"""High-level `llm-stack review` CLI workflow coordinator and report persistence."""

import os
import sys

from ..core import (
    RUN_DIR,
    atomic_write_text,
    ensure_dirs,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_is_up,
    load_config,
    router_url,
)
from ..nodes import _resolve_target_meta, ensure_router_running
from .chunking import (
    _build_review_chunks,
    _collect_review_items,
    _compute_chunk_budget,
    _extract_diff_files,
)
from .discovery import _discover_reviewers, _rev_attr
from .executor import (
    _post_json_cancellable,
    execute_single_chunk_lenses,
    execute_work_stealing_chunks,
)
from .static_check import _filter_static_for_chunk, _run_static_analysis
from .synthesis import (
    _build_ground_truth_context,
    _filter_review_noise,
    _is_clean_review,
    _strip_checked_lines,
    _synthesize_findings,
)


def _make_worker_sys_prompt(lens_title, lens_desc, omitted_rule="", extra=""):
    return (
        "You are a thorough senior code reviewer auditing production code. "
        f"Primary focus: {lens_title} ({lens_desc}).{extra}\n"
        "Inspection checklist:\n"
        "- Trace control flow, error handling, boundary/None/empty cases, concurrency/locking, "
        "resource/socket/file cleanup, subprocess/network timeouts, and subtle logic or security bugs.\n"
        "- Report up to 5 concrete, line-grounded issues (CRITICAL, IMPORTANT, or SUGGESTION) "
        "backed by the exact code shown in this slice.\n"
        f"{omitted_rule}"
        "- Skip: (a) symbols already present in `[File outline]` or unrequested HTTP methods (HEAD/PUT/DELETE), "
        "(b) `print`/`sys.stderr` vs `logging`, (c) pure comment/docstring/type-hint nitpicks, "
        "and (d) invalid syntax suggestions (e.g. comments in JSON).\n"
        "Required output format:\n"
        "1. First line: `Checked: <comma-separated functions, classes, or code paths inspected>`\n"
        "2. Following lines: one bullet per issue:\n"
        "   `- **<exact_filename>** (Line N): [CRITICAL|IMPORTANT|SUGGESTION] <defect or risk> — <concrete fix>`\n"
        "3. Only if zero concrete defects or risks exist in any inspected path, write `None.` on line 2."
    )


def cmd_review(args):
    items = _collect_review_items(args)

    if args.list_files:
        preview_budget = (
            args.chunk_size or args.max_chars or (28000 if args.no_chunk else (16000 if args.deep else 10000))
        )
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

    cfg = _rev_attr("load_config", load_config)()
    rurl = router_url(cfg)
    is_up_fn = _rev_attr("http_is_up", http_is_up)
    if not is_up_fn(f"{rurl}/stats") and not is_up_fn(f"{rurl}/health"):
        if not ensure_router_running(cfg):
            print(f"Error: router is not running at {rurl}. Run 'llm-stack start'.")
            sys.exit(1)

    reviewers = _rev_attr("_discover_reviewers", _discover_reviewers)(cfg, args.roles, deep=args.deep)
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
        reviewers, explicit_chunk_size=args.chunk_size, explicit_max_chars=args.max_chars, no_chunk=args.no_chunk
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
        chunk_file_set = {fname for ch in chunks for fname in ch.get("files", [])}
        static_items = [item for item in items if item[0] in chunk_file_set] if chunk_file_set else items
        static_by_file = _run_static_analysis(static_items)
        total_static = sum(len(v) for v in static_by_file.values())
        if total_static:
            print(f"\n=== STATIC PRE-CHECK ({total_static} finding(s)) ===")
            for fname, flines in static_by_file.items():
                for fl in flines[:10]:
                    print(f"  {fl}")
            for ch in chunks:
                lrange = ch.get("line_range") if ch.get("partial_file") else None
                ch_static = [fl for fname in ch["files"] for fl in _filter_static_for_chunk(static_by_file.get(fname, []), lrange)]
                if ch_static:
                    ch["text"] = "=== STATIC ANALYSIS DIAGNOSTICS (VERIFIED) ===\n" + "\n".join(ch_static) + "\n\n" + ch["text"]

    if omitted_chunks:
        print(f"[info] Chunk cap (--max-chunks {args.max_chunks}) reached: {omitted_chunks} chunk(s) omitted (use --max-chunks 0 for unlimited or --ext to filter).")
    if skipped_labels:
        print(f"[info] Skipped {len(skipped_labels)} file(s): {', '.join(skipped_labels[:8])}{'...' if len(skipped_labels) > 8 else ''}")

    omitted_rule = ""
    if skipped_labels or omitted_chunks or chunked_mode:
        parts_note = []
        if chunked_mode:
            parts_note.append("each prompt shows only one slice/chunk of the codebase")
        if skipped_labels:
            omitted_preview = ", ".join(skipped_labels[:12]) + (f", ... (+{len(skipped_labels) - 12} more)" if len(skipped_labels) > 12 else "")
            parts_note.append(f"omitted files: {omitted_preview}")
        omitted_rule = (
            f"- IMPORTANT: This is a PARTIAL codebase snapshot ({'; '.join(parts_note)}). "
            "NEVER claim that functions, imports, CLI commands, or features are missing or unimplemented just because they are not shown in this slice.\n"
        )
    extra = f"\nAdditional requested focus: {args.focus}" if args.focus else ""

    if not chunked_mode:
        results, failed_nodes = execute_single_chunk_lenses(
            rurl,
            reviewers,
            standby_parent_revs,
            chunks[0],
            lambda lt, ld: _make_worker_sys_prompt(lt, ld, omitted_rule, extra),
            args,
        )
    else:
        sys_prompt = _make_worker_sys_prompt(
            "Full audit", "critical bugs, security, edge cases, architecture, and maintainability", omitted_rule, extra
        )
        results, failed_nodes = execute_work_stealing_chunks(
            rurl, reviewers, standby_parent_revs, chunks, sys_prompt, args
        )

    if not results:
        print("No review completed successfully.")
        sys.exit(1)

    final_report, raw_parts = "", []
    for res in results:
        res["cleaned_content"] = _filter_review_noise(res["content"], items)
        raw_parts.append(f"## {res['node']} ({res['model']}) — {res['lens']}\n\n{res['cleaned_content']}")
    raw_report = "\n\n".join(raw_parts)

    if len(results) == 1 or args.no_synth or args.raw:
        for res in results:
            print(f"\n================ {res['node'].upper()} : {res['lens']} ({res['model']}) ================")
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
        for r in results:
            if _is_clean_review(r["cleaned_content"]):
                continue
            body_txt = _strip_checked_lines(r["cleaned_content"]) or r["cleaned_content"]
            findings_blocks.append(
                f"### Chunk {r['chunk_idx'] + 1} ({r['chunk_label']}) — via {r['node']} ({r['model']})\n{body_txt}"
                if chunked_mode
                else f"### Review from {r['node']} ({r['model']}) — Focus: {r['lens']}\n{body_txt}"
            )
        synth_title = "CHUNKED SYNTHESIS" if chunked_mode else "MULTI-NODE SYNTHESIS"

        if not findings_blocks:
            print(f"\n================ {synth_title} (skipped: all {len(results)} review(s) clean) ================", flush=True)
            final_report = "No concrete bugs were found."
            print(final_report)
            if chunked_mode and len(results) >= 3 and not args.deep:
                print(f"[tip] All {len(results)} chunks reported no findings. For deeper analysis on large codebases, try --deep or a smaller --chunk-size (e.g. 8000).")
            synth_succeeded = True
        else:
            synth_succeeded, last_exc = False, None
            for idx_s, synth_rev in enumerate(synth_candidates):
                gt_budget = max(2500, min(6000, int(max(2048, synth_rev.get("ctx", 8192) - 4000) * 1.2)))
                ground_truth = _build_ground_truth_context(items, findings_blocks, max_chars=gt_budget)
                print(f"\n================ {synth_title} (via {synth_rev['node']} / {synth_rev['target']}) ================", flush=True)
                try:
                    synth_raw = _synthesize_findings(cfg, synth_rev, findings_blocks, omitted_rule, ground_truth=ground_truth, stream_final=False)
                    cleaned_synth = _filter_review_noise(_strip_checked_lines(synth_raw), items)
                    final_report = "No concrete bugs were found." if _is_clean_review(cleaned_synth) else cleaned_synth
                    print(final_report)
                    synth_succeeded = True
                    break
                except Exception as exc:
                    last_exc = exc
                    if idx_s + 1 < len(synth_candidates):
                        nxt = synth_candidates[idx_s + 1]
                        print(f"[warn] Synthesis on {synth_rev['node']} failed ({exc}); failing over to {nxt['node']} ({nxt['target']})...", flush=True)

        if not synth_succeeded:
            print(f"[warn] Synthesis failed ({last_exc}); falling back to raw chunk findings.")
            if not args.raw:
                for res in results:
                    print(f"\n================ {res['node'].upper()} : {res['lens']} ({res['model']}) ================")
                    print(res["cleaned_content"])
            final_report = raw_report

    if final_report:
        ensure_dirs()
        header_lines = [f"# Review base: {os.getcwd()}", f"# Review targets: {', '.join(labels)}"]
        diff_files = _extract_diff_files(items)
        if diff_files:
            header_lines.append(f"# Review files: {', '.join(diff_files)}")
        if skipped_labels:
            header_lines.append(f"# Review skipped: {', '.join(skipped_labels)}")
        payload_md = "\n".join(header_lines) + "\n\n" + final_report.strip() + "\n"
        last_review_path = os.path.join(RUN_DIR, "last-review.md")
        atomic_write_text(last_review_path, payload_md, encoding="utf-8")
        if args.save:
            atomic_write_text(args.save, payload_md, encoding="utf-8")
            print(f"\n[saved] Review written to {args.save}")
        else:
            print(f"\n[saved] Last review cached at {last_review_path} (run 'llm-stack fix' to apply fixes)")
