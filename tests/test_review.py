"""Unit tests for llm_stack.review (chunking, AST outlines, static pre-pass, ground truth, straggler rescue)."""

import socket
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import urllib.error

from llm_stack import core, review


class TestReviewChunkingAndOutlines(unittest.TestCase):
    def test_compute_chunk_budget_adapts_to_min_ctx(self):
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}]), 11862)
        self.assertEqual(review._compute_chunk_budget([{"ctx": 16384}]), 16000)
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}, {"ctx": 16384}]), 11862)
        self.assertEqual(
            review._compute_chunk_budget([{"ctx": 16384, "model": "qwen2.5-coder:7b-16k"}]),
            10000,
        )
        self.assertEqual(
            review._compute_chunk_budget([{"ctx": 16384, "model": "qwen3-coder:30b-16k"}]),
            16000,
        )
        self.assertEqual(review._compute_chunk_budget([{"ctx": 8192}], explicit_chunk_size=12000), 12000)

    def test_build_review_chunks_preserves_small_file_order_before_large_file(self):
        big = "\n".join(f"{i:4d} | def f{i}(): return {i}" for i in range(1, 300))
        chunks, inc, skip, omitted = review._build_review_chunks(
            [("small_first.py", "   1 | x = 1"), ("big.py", big), ("small_last.py", "   1 | y = 2")],
            chunk_chars=2500,
            max_chunks=2,
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["files"], ["small_first.py"])
        self.assertEqual(chunks[1]["files"], ["big.py"])
        self.assertIn("small_first.py", inc)
        self.assertIn("small_last.py", skip)
        self.assertGreater(omitted, 0)

    def test_review_file_priority_places_prod_code_before_tests_and_docs(self):
        self.assertLess(
            review._review_file_priority("llm_stack/chat.py", "/tmp/chat.py"),
            review._review_file_priority("tests/test_chat.py", "/tmp/test_chat.py"),
        )
        self.assertLess(
            review._review_file_priority("tests/test_chat.py", "/tmp/test_chat.py"),
            review._review_file_priority("config.example.json", "/tmp/config.example.json"),
        )
        self.assertLess(
            review._review_file_priority("config.example.json", "/tmp/config.example.json"),
            review._review_file_priority("README.md", "/tmp/README.md"),
        )

    def test_is_clean_review_and_strip_checked_lines(self):
        self.assertTrue(review._is_clean_review(""))
        self.assertTrue(review._is_clean_review("No concrete bugs found."))
        self.assertTrue(review._is_clean_review("Checked: build_parser, main\nNone."))
        self.assertTrue(review._is_clean_review("Checked: _foo\nNo issues found in this slice."))
        self.assertTrue(review._is_clean_review("#### CRITICAL\nNone.\n#### IMPORTANT\n- None."))

        finding = "Checked: _foo, _bar\n- **cli.py** (Line 10): [IMPORTANT] bug — fix"
        self.assertFalse(review._is_clean_review(finding))
        self.assertEqual(
            review._strip_checked_lines(finding),
            "- **cli.py** (Line 10): [IMPORTANT] bug — fix",
        )
        self.assertFalse(
            review._is_clean_review("No issues found in foo(), however bar() leaks a socket on line 42.")
        )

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

    def test_static_analysis_ruff_multiletter_and_chunk_scoping(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write("x = 1\n")
            fpath = tf.name
        try:
            fake_proc = types.SimpleNamespace(
                returncode=1,
                stdout=(
                    f"{fpath}:10:1: UP035 Import from collections.abc\n"
                    f"{fpath}:250:5: SIM102 Use a single if statement\n"
                ),
            )
            with mock.patch.object(review.shutil, "which", return_value="/usr/bin/ruff"), \
                 mock.patch.object(review.subprocess, "run", return_value=fake_proc):
                findings = review._run_static_analysis([(fpath, "   1 | x = 1")])
            self.assertIn(fpath, findings)
            self.assertEqual(len(findings[fpath]), 2)
            self.assertIn("UP035", findings[fpath][0])
            self.assertIn("SIM102", findings[fpath][1])

            # Chunk-scoped filtering only injects diagnostics falling within the chunk's line range
            chunk1_diag = review._filter_static_for_chunk(findings[fpath], (1, 100))
            chunk2_diag = review._filter_static_for_chunk(findings[fpath], (200, 300))
            self.assertEqual(len(chunk1_diag), 1)
            self.assertIn("UP035", chunk1_diag[0])
            self.assertEqual(len(chunk2_diag), 1)
            self.assertIn("SIM102", chunk2_diag[0])
        finally:
            try:
                import os as _os
                _os.remove(fpath)
            except OSError:
                pass

    def test_extract_diff_files_finds_existing_paths(self):
        diff = "diff --git a/router.py b/router.py\n--- a/router.py\n+++ b/router.py\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(review._extract_diff_files([("git commit HEAD", diff)]), ["router.py"])


class TestReviewStragglerRescue(unittest.TestCase):
    def test_straggler_rescued_without_blocking_on_slow_node(self):
        real_mono = time.monotonic
        t_start = real_mono()
        release_slow = threading.Event()

        def fast_clock():
            return t_start + (real_mono() - t_start) * 30.0

        def fake_post(url, payload, timeout=240.0):
            if payload["model"] == "slow-node":
                release_slow.wait(timeout=5.0)
                return ({"message": {"content": "late"}, "eval_count": 6, "eval_duration": 10**9}, "slow", "m")
            time.sleep(0.03)
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "fast", "m")

        fake_reviewers = [
            {"node": "local", "target": "fast-node", "model": "m", "ctx": 16384},
            {"node": "nwi", "target": "slow-node", "model": "m", "ctx": 8192},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["router.py"], ext=None,
            list_files=False, chunk_size=2000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        t0 = real_mono()
        try:
            with mock.patch.object(review, "http_is_up", return_value=True), \
                 mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
                 mock.patch.object(review, "http_post_json", side_effect=fake_post), \
                 mock.patch.object(review.time, "monotonic", side_effect=fast_clock), \
                 mock.patch("builtins.open", side_effect=safe_open):
                review.cmd_review(args)
            elapsed = real_mono() - t0
            self.assertLess(elapsed, 2.0)
        finally:
            release_slow.set()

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
            list_files=False, chunk_size=2000, max_chunks=24, no_chunk=False,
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

    def test_filter_review_noise_drops_multiline_continuations_and_empty_headings(self):
        items = [("router.py", "\n".join(f"{i:4d} | line {i}" for i in range(1, 51)))]
        noisy = (
            "#### CRITICAL\n"
            "- **router.py** (Line 25): real bug.\n"
            "  Indented details kept.\n\n"
            "#### IMPORTANT\n"
            "- **router.py** (Line 999): hallucinated line.\n"
            "  Orphaned detail that must also be dropped.\n"
        )
        cleaned = review._filter_review_noise(noisy, items)
        self.assertIn("#### CRITICAL", cleaned)
        self.assertIn("Indented details kept.", cleaned)
        self.assertNotIn("#### IMPORTANT", cleaned)
        self.assertNotIn("Orphaned detail", cleaned)

    def test_http_post_json_http_error_preserves_body(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def _serve_400():
            try:
                conn, _ = srv.accept()
                conn.recv(4096)
                body = b'{"error":"bad request detail"}'
                conn.sendall(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                conn.close()
            except OSError:
                pass

        threading.Thread(target=_serve_400, daemon=True).start()
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                core.http_post_json(
                    f"http://127.0.0.1:{port}/api/chat",
                    {"model": "m"},
                    timeout=5.0,
                    cancel_event=threading.Event(),
                )
            self.assertEqual(ctx.exception.code, 400)
            self.assertIn(b"bad request detail", ctx.exception.read())
        finally:
            srv.close()

    def test_original_worker_failure_during_active_hedge_does_not_duplicate(self):
        real_mono = time.monotonic
        t_start = real_mono()
        hedge_started = threading.Event()
        slow_hdr = [None]
        call_counts = {}

        def fast_clock():
            return t_start + (real_mono() - t_start) * 40.0

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            user_msg = payload["messages"][1]["content"]
            first_hdr = user_msg.splitlines()[2]
            if payload["model"] == "slow-node":
                slow_hdr[0] = first_hdr
                # Wait until fast-node starts hedging this chunk, then fail!
                hedge_started.wait(timeout=2.0)
                raise RuntimeError("slow node timed out")
            if slow_hdr[0] and first_hdr == slow_hdr[0]:
                # This is the hedge call: wake slow-node so it fails mid-hedge
                hedge_started.set()
                time.sleep(0.08)
            call_counts[first_hdr] = call_counts.get(first_hdr, 0) + 1
            time.sleep(0.02)
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "fast", "m")

        fake_reviewers = [
            {"node": "local", "target": "fast-node", "model": "m", "ctx": 16384},
            {"node": "gpu2", "target": "slow-node", "model": "m", "ctx": 8192},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["cli.py"], ext=None,
            list_files=False, chunk_size=4000, max_chunks=24, no_chunk=False,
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

        # Every chunk was completed at most once by fast-node (no duplicate re-queue)
        self.assertTrue(all(cnt == 1 for cnt in call_counts.values()), f"Unexpected duplicate counts: {call_counts}")

    def test_synthesis_skips_disconnected_retired_node_and_uses_healthy_peer(self):
        lou_calls = [0]
        synth_models = []

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            sys_msg = payload["messages"][0]["content"]
            model = payload["model"]
            if "skeptical lead developer" in sys_msg:
                synth_models.append(model)
                if model == "lou-deep":
                    raise RuntimeError("lou disconnected")
                return ({"message": {"content": "No concrete bugs were found."}, "eval_count": 6, "eval_duration": 10**8}, "local", "m")
            if model == "lou-deep":
                lou_calls[0] += 1
                if lou_calls[0] == 1:
                    # Lou succeeds very fast on first chunk, then disconnects on second chunk
                    return (
                        {
                            "message": {
                                "content": "Checked: build_parser\n- **cli.py** (Line 10): [IMPORTANT] sample finding — sample fix."
                            },
                            "eval_count": 100,
                            "eval_duration": 10**8,
                        },
                        "lou",
                        "m",
                    )
                raise RuntimeError("lou SSH tunnel dropped")
            time.sleep(0.03)
            return (
                {
                    "message": {
                        "content": "Checked: main\n- **cli.py** (Line 20): [IMPORTANT] another finding — another fix."
                    },
                    "eval_count": 10,
                    "eval_duration": 10**8,
                },
                "local",
                "m",
            )

        fake_reviewers = [
            {"node": "local", "target": "chat-general", "model": "m", "ctx": 16384},
            {"node": "lou", "target": "lou-deep", "model": "m", "ctx": 16384},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["cli.py"], ext=None,
            list_files=False, chunk_size=4000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=False, synth_role=None, no_static=True,
            think=False, save=None,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        # Even though lou had higher tok/s on chunk 1, it retired on chunk 2 so synthesis must pick healthy local directly!
        self.assertEqual(synth_models, ["chat-general"])

    def test_review_offload_mode_skips_parent_when_children_are_online(self):
        used_models = []

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            used_models.append(payload["model"])
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "lou", "m")

        cfg_offload = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "default_backend": "local",
            "orchestration_mode": "offload",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
            },
        }
        fake_reviewers = [
            {"node": "local", "target": "chat-general", "model": "m", "ctx": 16384},
            {"node": "lou", "target": "lou-deep", "model": "m", "ctx": 16384},
        ]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["llm-stack"], ext=None,
            list_files=False, chunk_size=14000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None, fast=False,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "load_config", return_value=cfg_offload), \
             mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        self.assertEqual(used_models, ["lou-deep"])

    def test_http_post_json_cancel_event_handles_slow_chunked_and_content_length(self):
        def _run_slow(send_fn):
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.listen(1)

            def _serve():
                try:
                    c, _ = srv.accept()
                    c.recv(4096)
                    send_fn(c)
                    c.close()
                except OSError:
                    pass

            threading.Thread(target=_serve, daemon=True).start()
            try:
                body, _, _ = core.http_post_json(
                    f"http://127.0.0.1:{port}/api/chat",
                    {"model": "m"},
                    timeout=5.0,
                    cancel_event=threading.Event(),
                )
                return body
            finally:
                srv.close()

        def _slow_chunked(c):
            c.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n{\"a\": 1,")
            time.sleep(0.35)
            c.sendall(b"\r\n9")
            time.sleep(0.35)
            c.sendall(b"\r\n \"b\": 22}\r\n0\r\n\r\n")

        def _slow_cl(c):
            payload = b'{"ok": true}'
            c.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode())
            time.sleep(0.35)
            c.sendall(payload)

        self.assertEqual(_run_slow(_slow_chunked), {"a": 1, "b": 22})
        self.assertEqual(_run_slow(_slow_cl), {"ok": True})

    def test_review_offload_mode_falls_back_to_parent_when_child_fails(self):
        called = []

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            called.append(payload["model"])
            if payload["model"] == "lou-deep":
                raise RuntimeError("lou disconnected mid-review")
            return ({"message": {"content": "No concrete bugs found."}, "eval_count": 6, "eval_duration": 10**8}, "local", "m")

        cfg_offload = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "default_backend": "local",
            "orchestration_mode": "offload",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
            },
        }
        fake_reviewers = [
            {"node": "local", "target": "chat-general", "model": "m", "ctx": 16384},
            {"node": "lou", "target": "lou-deep", "model": "m", "ctx": 16384},
        ]
        # Chunked mode offload failover to standby parent
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["cli.py"], ext=None,
            list_files=False, chunk_size=4000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None, fast=False,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "load_config", return_value=cfg_offload), \
             mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        self.assertIn("lou-deep", called)
        self.assertIn("chat-general", called)

    def test_review_last_worker_aborts_after_two_consecutive_failures(self):
        attempts = [0]

        def always_fail(url, payload, timeout=240.0, cancel_event=None):
            attempts[0] += 1
            raise RuntimeError("backend dead")

        fake_reviewers = [{"node": "local", "target": "chat-general", "model": "m", "ctx": 16384}]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["router.py"], ext=None,
            list_files=False, chunk_size=2000, max_chunks=10, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=True, synth_role=None, no_static=True,
            think=False, save=None, fast=False,
        )
        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=always_fail):
            with self.assertRaises(SystemExit):
                review.cmd_review(args)
        # Must abort after 2 consecutive failures instead of attempting all 10 chunks
        self.assertEqual(attempts[0], 2)

    def test_filter_review_noise_multiline_banned_and_end_line_range(self):
        items = [("router.py", "\n".join(f"{i:4d} | line {i}" for i in range(1, 51)))]
        noisy = (
            "- **router.py** (Line 10): Replace `print()` calls with\n"
            "  logging.error for better diagnostics.\n"
            "- **router.py** (Lines 10-999): Out of range end line.\n"
            "1. `router.py` (Line 20): Concrete real issue.\n"
        )
        cleaned = review._filter_review_noise(noisy, items)
        self.assertNotIn("logging.error", cleaned)
        self.assertNotIn("999", cleaned)
        self.assertIn("Concrete real issue", cleaned)

    def test_extract_diff_files_handles_spaces_and_subdirectory(self):
        import os as _os
        with tempfile.TemporaryDirectory() as td:
            sub = _os.path.join(td, "sub")
            _os.makedirs(sub)
            spaced = _os.path.join(td, "my file.py")
            with open(spaced, "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            diff = 'diff --git "a/my file.py" "b/my file.py"\n--- "a/my file.py"\n+++ "b/my file.py"\n@@ -1 +1 @@\n-x = 1\n+x = 2\n'
            orig_cwd = _os.getcwd()
            _os.chdir(sub)
            try:
                fake_root = types.SimpleNamespace(returncode=0, stdout=td + "\n")
                with mock.patch.object(review, "_run_git", return_value=fake_root):
                    found = review._extract_diff_files([("git diff", diff)])
                self.assertEqual(found, [_os.path.relpath(spaced, sub)])
            finally:
                _os.chdir(orig_cwd)

    def test_synthesis_short_circuits_when_all_chunks_clean(self):
        synth_calls = []

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            sys_msg = payload["messages"][0]["content"]
            if "skeptical lead developer" in sys_msg:
                synth_calls.append(payload)
            return (
                {"message": {"content": "Checked: build_parser, main\nNone."}, "eval_count": 14, "eval_duration": 10**8},
                "local",
                "m",
            )

        fake_reviewers = [{"node": "local", "target": "code-fast", "model": "qwen2.5-coder:7b-16k", "ctx": 16384}]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["cli.py"], ext=None,
            list_files=False, chunk_size=6000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=False, synth_role=None, no_static=True,
            think=False, save=None, fast=False,
        )
        orig_open = open
        written = {}

        class _CaptureWrite:
            def __init__(self, path):
                self._path = path
                self._buf = []

            def write(self, data):
                self._buf.append(data)
                return len(data)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                written[self._path] = "".join(self._buf)

        def safe_open(path, mode="r", *a, **kw):
            return _CaptureWrite(path) if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        self.assertEqual(synth_calls, [])
        saved_reports = "\n".join(written.values())
        self.assertIn("No concrete bugs were found.", saved_reports)

    def test_synthesis_forwards_only_non_clean_chunks_without_checked_preamble(self):
        chunk_seen = [0]
        synth_user_msgs = []

        def fake_post(url, payload, timeout=240.0, cancel_event=None):
            sys_msg = payload["messages"][0]["content"]
            if "skeptical lead developer" in sys_msg:
                synth_user_msgs.append(payload["messages"][1]["content"])
                return (
                    {
                        "message": {
                            "content": "#### IMPORTANT\n- **cli.py** (Line 20): [IMPORTANT] real bug — fix it."
                        },
                        "eval_count": 20,
                        "eval_duration": 10**8,
                    },
                    "local",
                    "m",
                )
            chunk_seen[0] += 1
            if chunk_seen[0] == 1:
                content = "Checked: build_parser\nNone."
            else:
                content = "Checked: main\n- **cli.py** (Line 20): [IMPORTANT] real bug — fix it."
            return ({"message": {"content": content}, "eval_count": 20, "eval_duration": 10**8}, "local", "m")

        fake_reviewers = [{"node": "local", "target": "code-fast", "model": "qwen2.5-coder:7b-16k", "ctx": 16384}]
        args = types.SimpleNamespace(
            diff=False, branch=None, commit=None, files=["cli.py"], ext=None,
            list_files=False, chunk_size=12000, max_chunks=24, no_chunk=False,
            max_chars=None, roles=None, deep=False, max_tokens=None, focus="",
            raw=False, no_synth=False, synth_role=None, no_static=True,
            think=False, save=None, fast=False,
        )
        orig_open = open

        def safe_open(path, mode="r", *a, **kw):
            return mock.mock_open().return_value if "w" in mode else orig_open(path, mode, *a, **kw)

        with mock.patch.object(review, "http_is_up", return_value=True), \
             mock.patch.object(review, "_discover_reviewers", return_value=fake_reviewers), \
             mock.patch.object(review, "http_post_json", side_effect=fake_post), \
             mock.patch("builtins.open", side_effect=safe_open):
            review.cmd_review(args)

        self.assertEqual(len(synth_user_msgs), 1)
        self.assertIn("real bug", synth_user_msgs[0])
        self.assertNotIn("Checked: main", synth_user_msgs[0])
        self.assertNotIn("Checked: build_parser", synth_user_msgs[0])
        self.assertNotIn("None.", synth_user_msgs[0])

    def test_discover_reviewers_prefers_warm_vram_model_on_constrained_gpu(self):
        cfg = {
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True, "vram_constrained": True},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True, "vram_constrained": True},
            },
            "roles": {
                "code-fast": {"backend": "local", "model": "qwen2.5-coder:7b-16k", "options": {"num_ctx": 16384}},
                "chat-general": {
                    "backend": "local",
                    "model": "qwen3:8b-16k",
                    "options": {"num_ctx": 16384},
                    "tier": "agent",
                },
                "lou-coder": {"backend": "lou", "model": "qwen2.5-coder:7b-8k", "options": {"num_ctx": 8192}, "tier": "coder"},
                "lou-deep": {"backend": "lou", "model": "qwen3-coder:30b-16k", "options": {"num_ctx": 16384}, "tier": "deep"},
            },
            "pools": {"auto": {"strategy": "smart", "targets": ["chat-general", "lou-deep"]}},
        }
        online_map = {
            "local": ["qwen2.5-coder:7b-16k", "qwen3:8b-16k"],
            "lou": ["qwen2.5-coder:7b-8k", "qwen3-coder:30b-16k"],
        }
        warm_map = {
            "local": {"qwen3:8b-16k"},
            "lou": {"qwen3-coder:30b-16k"},
        }
        with mock.patch.object(review, "_probe_online_backends", return_value=online_map), \
             mock.patch.object(review, "_probe_warm_vram_models", return_value=warm_map):
            revs_warm = review._discover_reviewers(cfg, deep=False)
        by_node = {r["node"]: r["target"] for r in revs_warm}
        # Zero-Swap: avoids evicting warm qwen3:8b-16k on local and warm qwen3-coder:30b-16k on lou
        self.assertEqual(by_node["local"], "chat-general")
        self.assertEqual(by_node["lou"], "lou-deep")

        # When completely cold, standard review falls back to fast coder 7B models
        with mock.patch.object(review, "_probe_online_backends", return_value=online_map), \
             mock.patch.object(review, "_probe_warm_vram_models", return_value={}):
            revs_cold = review._discover_reviewers(cfg, deep=False)
        by_node_cold = {r["node"]: r["target"] for r in revs_cold}
        self.assertEqual(by_node_cold["local"], "code-fast")
        self.assertEqual(by_node_cold["lou"], "lou-coder")


if __name__ == "__main__":
    unittest.main()
