"""Ground-truth code verification, noise & Checked-preamble filtering, and LLM synthesis compaction."""

import os
import re

from ..core import http_post_json, router_url
from .chunking import _extract_file_outline
from .discovery import _rev_attr

FINDING_LINE_RE = re.compile(
    r"(?:\*\*([^*]+?)\*\*|([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+))\s*\(\s*Lines?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*\)",
    re.IGNORECASE,
)
_BANNED_PRINT_LOGGING_RE = re.compile(
    r"(?:using\s+`?print(?:\(\))?`?.*logging\s+module|replace\s+`?print\b.*logging\.(?:error|warning|info|debug))",
    re.IGNORECASE | re.DOTALL,
)
_BULLET_LINE_REF_RE = re.compile(
    r"^\s*(?:[-*]|\d+\.)\s+(?:\*\*([^*]+)\*\*|`([^`]+)`)\s*\(\s*Lines?\s+(\d+)(?:\s*[-–]\s*(\d+))?",
    re.IGNORECASE,
)
_CHECKED_LINE_RE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?Checked(?:\*\*)?\s*:", re.IGNORECASE)
_NO_FINDINGS_RE = re.compile(
    r"^(?:[-*]\s+)?"
    r"(?:`|\*\*|\*)?"
    r"(?:none(?:\s+found)?|"
    r"no\s+(?:concrete\s+)?(?:bugs?|issues?|defects?|findings?|problems?)"
    r"(?:\s+(?:were\s+)?found)?(?:\s+in\s+this\s+(?:slice|chunk|file|code))?)"
    r"\.?(?:`|\*\*|\*)?$",
    re.IGNORECASE,
)


def _strip_checked_lines(text):
    """Remove standalone 'Checked: ...' audit preamble lines from worker output."""
    if not text:
        return ""
    return "\n".join(line for line in text.splitlines() if not _CHECKED_LINE_RE.match(line)).strip()


def _is_clean_review(text):
    """Return True when a review output contains no actionable findings (only empty/checked/none text)."""
    if not text or not text.strip():
        return True
    meaningful = []
    for line in text.splitlines():
        s = line.strip()
        if not s or _CHECKED_LINE_RE.match(s) or re.match(r"^#{1,6}\s+", s):
            continue
        meaningful.append(s)
    if not meaningful:
        return True
    return all(bool(_NO_FINDINGS_RE.match(line)) for line in meaningful)


def _build_ground_truth_context(items, findings_blocks, max_chars=4500):
    """Build file outlines + exact verbatim excerpts around cited line numbers for synthesis verification."""
    by_name, by_base, base_counts = {}, {}, {}
    for name, numbered_text in items:
        by_name[name] = (numbered_text, numbered_text.splitlines())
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
        return by_base[base] if (base_counts.get(base) == 1 and base in by_base) else None

    cited_windows, invalid_notes, seen_invalid = {}, [], set()
    for m in FINDING_LINE_RE.finditer("\n".join(findings_blocks)):
        resolved = _resolve_name(m.group(1) or m.group(2) or "")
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
        cited_windows.setdefault(resolved, []).append((max(1, start_ln - 3), min(total_lines, max(start_ln, end_ln) + 3)))

    sections, used = [], 0
    outline_budget = max(400, max_chars // 2)
    outline_names = list(cited_windows.keys()) + [n for n in by_name if n not in cited_windows]
    outline_lines, outline_used = [], len("=== FILE OUTLINES ===\n")
    for name in outline_names:
        numbered_text, lines = by_name[name]
        outline = _extract_file_outline(name, numbered_text, max_chars=700)
        entry = f"- {name} ({len(lines)} lines): {outline}" if outline else f"- {name} ({len(lines)} lines)"
        if outline_lines and outline_used + len(entry) + 1 > outline_budget:
            break
        outline_lines.append(entry)
        outline_used += len(entry) + 1
    if outline_lines:
        outline_blk = "=== FILE OUTLINES ===\n" + "\n".join(outline_lines)
        sections.append(outline_blk)
        used += len(outline_blk) + 2

    if invalid_notes:
        inv_blk = "=== INVALID CITATIONS ===\n" + "\n".join(invalid_notes[:12])
        sections.append(inv_blk)
        used += len(inv_blk) + 2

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
            blk = f"=== VERBATIM EXCERPT: {fname} (lines {ws}-{we}) ===\n" + "\n".join(file_lines[ws - 1 : we])
            if used + len(blk) + 2 > max_chars:
                break
            sections.append(blk)
            used += len(blk) + 2

    return "\n\n".join(sections)


def _filter_review_noise(report, items):
    """Deterministically drop review bullets that violate explicit rules (out-of-range lines, print-vs-logging nitpicks)."""
    if not report or not report.strip():
        return report
    line_counts, base_counts, base_line_counts = {}, {}, {}
    for name, numbered in items:
        count = len(numbered.splitlines())
        line_counts[name] = count
        base = os.path.basename(name)
        base_counts[base] = base_counts.get(base, 0) + 1
        base_line_counts[base] = count

    raw_lines = report.splitlines()
    kept_lines, saw_bullet, kept_bullet, i = [], False, False, 0
    while i < len(raw_lines):
        line = raw_lines[i]
        if re.match(r"^\s*(?:[-*]|\d+\.)\s+", line):
            saw_bullet = True
            block, j = [line], i + 1
            while j < len(raw_lines):
                nxt = raw_lines[j]
                if nxt.strip() and nxt.startswith((" ", "\t")) and not re.match(r"^(?:[-*]|\d+\.)\s+", nxt):
                    block.append(nxt)
                    j += 1
                else:
                    break
            drop = bool(_BANNED_PRINT_LOGGING_RE.search("\n".join(block)))
            if not drop:
                m_ref = _BULLET_LINE_REF_RE.match(line)
                if m_ref:
                    fname = (m_ref.group(1) or m_ref.group(2) or "").strip()
                    start_ln = int(m_ref.group(3))
                    end_ln = int(m_ref.group(4)) if m_ref.group(4) else start_ln
                    max_ln = line_counts.get(fname)
                    if max_ln is None and base_counts.get(os.path.basename(fname)) == 1:
                        max_ln = base_line_counts.get(os.path.basename(fname))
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

    compact, prev_blank = [], False
    for line in pruned:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        compact.append(line)
        prev_blank = is_blank
    return "\n".join(compact).strip()


def _synthesize_findings(cfg, synth_rev, findings_blocks, omitted_rule, ground_truth="", stream_final=True):
    """Merge review findings into one deduplicated, ground-truth-verified severity-ranked report."""
    post_fn = _rev_attr("http_post_json", http_post_json)
    synth_ctx = synth_rev.get("ctx", 8192)
    synth_budget = max(6000, int(max(2048, synth_ctx - 3000) * 2.5))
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
        batches, cur, cur_len = [], [], 0
        for blk in findings_blocks:
            if cur and cur_len + len(blk) > findings_budget:
                batches.append("\n\n".join(cur))
                cur, cur_len = [], 0
            cur.append(blk)
            cur_len += len(blk) + 2
        if cur:
            batches.append("\n\n".join(cur))

        if len(batches) > 1:
            rurl = router_url(cfg)
            compacted = []
            for b_idx, batch_txt in enumerate(batches, 1):
                print(f"  [synth] Compacting batch {b_idx}/{len(batches)} on {synth_rev['node']} ({synth_rev['target']})...", flush=True)
                payload = {
                    "model": synth_rev["target"],
                    "messages": [{"role": "system", "content": synth_sys}, {"role": "user", "content": f"{batch_txt}{gt_block}"}],
                    "options": {"temperature": 0.1},
                    "stream": False,
                    "think": False,
                }
                body, _, _ = post_fn(f"{rurl}/api/chat", payload, timeout=300.0)
                content = ((body.get("message") or {}).get("content") or "").strip()
                if content:
                    compacted.append(f"### Compacted batch {b_idx}\n{content}")
            if compacted:
                merged = "\n\n".join(compacted)
                if len(merged) > findings_budget and len(compacted) > 1:
                    print(f"  [synth] Running final compaction pass on {synth_rev['node']} ({synth_rev['target']})...", flush=True)
                    payload = {
                        "model": synth_rev["target"],
                        "messages": [{"role": "system", "content": synth_sys}, {"role": "user", "content": merged[:findings_budget]}],
                        "options": {"temperature": 0.1},
                        "stream": False,
                        "think": False,
                    }
                    body, _, _ = post_fn(f"{rurl}/api/chat", payload, timeout=300.0)
                    reduced = ((body.get("message") or {}).get("content") or "").strip()
                    if reduced:
                        merged = reduced

    if len(merged) > findings_budget:
        cut = merged.rfind("\n", 0, findings_budget)
        if cut < findings_budget // 2:
            cut = findings_budget
        merged = merged[:cut].rstrip() + "\n\n... [ADDITIONAL FINDINGS TRUNCATED TO FIT SYNTHESIS CONTEXT]"

    user_content = (
        f"=== DRAFT REVIEWS TO VERIFY & MERGE ===\n{merged}\n\n=== GROUND-TRUTH VERIFICATION CONTEXT ===\n{ground_truth}"
        if ground_truth
        else merged
    )

    if not stream_final:
        payload = {
            "model": synth_rev["target"],
            "messages": [{"role": "system", "content": synth_sys}, {"role": "user", "content": user_content}],
            "options": {"temperature": 0.1},
            "stream": False,
            "think": False,
        }
        body, _, _ = post_fn(f"{router_url(cfg)}/api/chat", payload, timeout=300.0)
        content = ((body.get("message") or {}).get("content") or "").strip()
        if not content:
            raise RuntimeError("empty synthesis response from backend")
        return content

    from ..chat import stream_chat

    return stream_chat(
        cfg,
        synth_rev["target"],
        [{"role": "system", "content": synth_sys}, {"role": "user", "content": user_content}],
        think=False,
    )
