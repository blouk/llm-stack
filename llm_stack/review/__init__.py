"""Modular parallel multi-GPU code review package (discovery, chunking, static check, synthesis, runner)."""

import shutil
import subprocess
import time

from ..core import http_get_json, http_is_up, http_post_json, load_config
from .chunking import (
    LINE_NUM_PREFIX_RE,
    REVIEW_BINARY_EXTS,
    REVIEW_BOUNDARY_RE,
    REVIEW_CODE_EXTS,
    REVIEW_DOC_EXTS,
    REVIEW_IGNORE_DIRS,
    _auto_detect_git_review,
    _build_review_chunks,
    _collect_review_items,
    _compute_chunk_budget,
    _extract_diff_files,
    _extract_file_outline,
    _get_uncommitted_diff,
    _is_binary_file,
    _iter_directory_files,
    _parse_model_size_b,
    _review_file_priority,
    _run_git,
    _split_large_item,
    _strip_line_numbers,
    _try_resolve_git_target,
)
from .discovery import (
    REVIEW_LENSES,
    _discover_reviewers,
    _model_review_score,
    _probe_online_backends,
    _probe_warm_vram_models,
)
from .runner import _make_worker_sys_prompt, _post_json_cancellable, cmd_review
from .static_check import _filter_static_for_chunk, _run_static_analysis
from .synthesis import (
    FINDING_LINE_RE,
    _build_ground_truth_context,
    _filter_review_noise,
    _is_clean_review,
    _strip_checked_lines,
    _synthesize_findings,
)

__all__ = [
    "FINDING_LINE_RE",
    "LINE_NUM_PREFIX_RE",
    "REVIEW_BINARY_EXTS",
    "REVIEW_BOUNDARY_RE",
    "REVIEW_CODE_EXTS",
    "REVIEW_DOC_EXTS",
    "REVIEW_IGNORE_DIRS",
    "REVIEW_LENSES",
    "_auto_detect_git_review",
    "_build_ground_truth_context",
    "_build_review_chunks",
    "_collect_review_items",
    "_compute_chunk_budget",
    "_discover_reviewers",
    "_extract_diff_files",
    "_extract_file_outline",
    "_filter_review_noise",
    "_filter_static_for_chunk",
    "_get_uncommitted_diff",
    "_is_binary_file",
    "_is_clean_review",
    "_iter_directory_files",
    "_make_worker_sys_prompt",
    "_model_review_score",
    "_parse_model_size_b",
    "_post_json_cancellable",
    "_probe_online_backends",
    "_probe_warm_vram_models",
    "_review_file_priority",
    "_run_git",
    "_run_static_analysis",
    "_split_large_item",
    "_strip_checked_lines",
    "_strip_line_numbers",
    "_synthesize_findings",
    "_try_resolve_git_target",
    "cmd_review",
    "http_get_json",
    "http_is_up",
    "http_post_json",
    "load_config",
    "shutil",
    "subprocess",
    "time",
]
