"""Unit tests for llm_stack.review (chunking, AST outlines, static pre-pass, ground truth, straggler rescue)."""

import os
import socket
import threading
import time
import types
import unittest
from unittest import mock

from llm_stack import core, review


class TestReviewChunkingAndOutlines(unittest.TestCase):
    def test_compute_chunk_budget_adapts_to_min_ctx(self):
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}]), 17076)
        self.assertEqual(review._compute_chunk_budget([{"ctx": 16384}]), 24000)
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}, {"ctx": 16384}]), 17076)
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}], explicit_chunk_size=12000), 12000)

    def test_extract_python_ast_outline(self):
        code = "def alpha():\n    return 1\n\nclass Handler:\n    def do_GET(self):\n        pass\n    def do_POST(self):\n        pass\n"
        numbered = "\n".join(f"{i:4d} | {l}" for i, l in enumerate(code.splitlines(), 1))
        outline = review._extract_file_outline("sample.py", numbered)
        self.assertIn("def alpha (L1-2)", outline)
        self.assertIn("class Handler (L4-8): do_GET(L5), do_POST(L7)", outline)

    def test_split_large_item_includes_outline_and_overlap(self):
        src_lines = []
        for i in range(1, 11):
            src_lines.append(f"def func_{i}():")
            for j in range(15):
                src_lines.append(f"    val_{j} = {i * 100 + j}  # filler body line")
            src_lines.append(f"    return val_0")
        numbered = "\n".join(f"{idx:4d} | {l}" for idx, l in enumerate(src_lines, 1))
        chunks = review._split_large_item("big.py", numbered, max_chars=2500, overlap_lines=5)
        self.assertGreater(len(chunks), 2)
        self.assertIn("[File outline", chunks[0]["text"])
        self.assertIn("func_10", chunks[0]["text"])  # outline reveals later symbols

    def test_split_single_giant_line_does_not_loop(self):
        chunks = review._split_large_item("min.js", "   1 | " + "x" * 9000, max_chars=2500)
        self.assertEqual(len(chunks), 1)
        self.assertIn("[LINE TRUNCATED]", chunks[0]["text"])

    def test_build_ground_truth_detects_invalid_lines_and_extracts_excerpts(self):
        numbered = "\n".join(f"{i:4d} | line_{i} = {i}" for i in range(1, 21))
        gt = review._build_ground_truth_context(
            [("mod.py", numbered)],
            ["- **mod.py** (Line 10): bad\n- **mod.py** (Line 999): nonexistent"],
        )
        self.assertIn("INVALID LINE CITATION", gt)
        self.assertIn("line_10 = 10", gt)

    def test_static_analysis_catches_python_and_json_errors(self):
        findings = review._run_static_analysis([
            ("broken.py", "   1 | def oops(:\n   2 |     pass"),
            ("broken.json", '   1 | {"a": 1, // comment\n   2 | }'),
            ("clean.py", "   1 | def ok():\n   2 |     return 42"),
        ])
        self.assertIn("broken.py", findings)
        self.assertIn("SyntaxError", findings["broken.py"][0])
        self.assertIn("broken.json", findings)
        self.assertIn("Invalid JSON", findings["broken.json"][0])
        self.assertNotIn("clean.py", findings)

    def test_max_chunks_cap_reports_omitted_and_skipped(self):
        big = "\n".join(f"{i:4d} | def f{i}(): return {i}" for i in range(1, 300))
        chunks, inc, skip, omitted = review._build_review_chunks(
            [("a.py", big), ("b.py", "   1 | pass")],
            chunk_chars=2500,
            max_chunks=2,
        )
        self.assertEqual(len(chunks), 2)
        self.assertGreater(omitted, 0)
        self.assertIn("a.py", inc)
        self.assertIn("b.py", skip)


class TestReviewStragglerRescue(unittest.TestCase):
    def test_straggler_rescued_without_blocking_on_slow_node(self):
        real_mono = time.monotonic
        t_start = real_mono()

        def fast_clock():
            return t_start + (real_mono() - t_start) * 30.0

        def fake_post(url, payload, timeout=240.0):
            if payload["model"] == "slow-node":
                time.sleep(5.0)
                return ({"message": {"content": "late"}, "eval_count": 6, "eval_duration": 10**9}, "slow", "m")
            time.sleep(0.03)
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "fast", "m")

        fake_reviewers = [
            {"node": "local", "target": "fast-node", "model": "m", "ctx": 16384},
            {"node": "nwi", "target": "slow-node", "model": "m", "ctx": 8192},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["router.py"], ext=None,
            list_files=False, chunk_size=14000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        t0 = real_mono()
        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch.object(review.time, "monotonic", side_effect=fast_clock), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)
        elapsed = real_mono() - t0
        self.assertLess(elapsed, 2.0)

    def test_straggler_rescue_cancels_slow_worker_event(self):
        real_mono = time.monotonic
        t_start = real_mono()
        slow_cancelled = threading.Event()

        def fast_clock():
            return t_start + (real_mono() - t_start) * 30.0

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            if payload["model"] == "slow-node":
                assert cancel_event is not None
                if cancel_event.wait(timeout=3.0):
                    slow_cancelled.set()
                    raise core.RequestCancelled("rescued")
                return ({"message": {"content": "late"}, "eval_count": 6, "eval_duration": 10**9}, "slow", "m")
            time.sleep(0.03)
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "fast", "m")

        fake_reviewers = [
            {"node": "local", "target": "fast-node", "model": "m", "ctx": 16384},
            {"node": "nwi", "target": "slow-node", "model": "m", "ctx": 8192},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["router.py"], ext=None,
            list_files=False, chunk_size=14000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch.object(review.time, "monotonic", side_effect=fast_clock), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        self.assertTrue(slow_cancelled.is_set())

    def test_http_post_json_cancel_event_aborts_hanging_server(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        accepted = []

        def _accept_and_hang():
            try:
                conn, _ = srv.accept()
                accepted.append(conn)
                conn.recv(4096)
                time.sleep(5.0)
            except OSError:
                pass

        t = threading.Thread(target=_accept_and_hang, daemon=True)
        t.start()
        cancel_ev = threading.Event()
        threading.Timer(0.12, cancel_ev.set).start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(core.RequestCancelled):
                core.http_post_json(
                    f"http://127.0.0.1:{port}/api/chat",
                    {"model": "m"},
                    timeout=10.0,
                    cancel_event=cancel_ev,
                )
            self.assertLess(time.monotonic() - t0, 1.0)
        finally:
            for c in accepted:
                c.close()
            srv.close()

    def test_filter_review_noise_and_auto_role_preference(self):
        items = [("router.py", "\n".join(f"{i:4d} | line {i}" for i in range(1, 51)))]
        noisy = (
            "- **router.py** (Line 10): **CRITICAL** using `print` for error logging instead of the logging module.\n"
            "- **router.py** (Line 999): **IMPORTANT** out-of-range line hallucination.\n"
            "- **router.py** (Line 25): **IMPORTANT** real bug with null dereference.\n"
        )
        cleaned = review._filter_review_noise(noisy, items)
        self.assertNotIn("logging module", cleaned)
        self.assertNotIn("Line 999", cleaned)
        self.assertIn("Line 25", cleaned)

        only_noise = "- **router.py** (Line 10): using print for error logging instead of the logging module."
        self.assertEqual(review._filter_review_noise(only_noise, items), "No concrete bugs were found.")

        cfg = {
            "backends": {"lou": {"url": "http://127.0.0.1:11435", "enabled": True}},
            "roles": {
                "lou-7b": {"backend": "lou", "model": "qwen2.5-coder:7b-8k", "options": {"num_ctx": 8192}},
                "lou-coder": {
                    "backend": "lou",
                    "model": "qwen2.5-coder:7b-8k",
                    "options": {"num_ctx": 8192},
                    "tier": "coder",
                },
            },
            "pools": {"auto": {"strategy": "smart", "targets": ["lou-coder"]}},
        }
        with mock.patch.object(review, "_probe_online_backends", return_value={"lou": ["qwen2.5-coder:7b-8k"]}):
            revs = review._discover_reviewers(cfg)
        self.assertEqual(len(revs), 1)
        self.assertEqual(revs[0]["target"], "lou-coder")


if __name__ == "__main__":
    unittest.main()
