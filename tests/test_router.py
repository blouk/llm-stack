"""Unit tests for router.py (HTTP framing, routing, pool strategies, metrics, failover)."""

import http.client
import io
import json
import socket
import struct
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import router


def _make_handler(headers, body_bytes=b""):
    h = object.__new__(router.RouterHandler)
    h.headers = headers
    h.rfile = io.BytesIO(body_bytes)
    h.close_connection = False
    return h


class TestRouterFraming(unittest.TestCase):
    def test_valid_content_length(self):
        h = _make_handler({"Content-Length": "13"}, b'{"model":"x"}')
        self.assertEqual(h._read_request_body(), b'{"model":"x"}')

    def test_missing_content_length_returns_empty_json(self):
        h = _make_handler({}, b"")
        self.assertEqual(h._read_request_body(), b"{}")

    def test_invalid_content_length_raises(self):
        with self.assertRaises(ValueError):
            _make_handler({"Content-Length": "not-a-number"}, b"")._read_request_body()

    def test_negative_content_length_raises(self):
        with self.assertRaises(ValueError):
            _make_handler({"Content-Length": "-5"}, b"")._read_request_body()

    def test_chunked_transfer_encoding(self):
        p1, p2 = b'{"model":', b'"qwen3:8b"}'
        raw = (
            f"{len(p1):x}\r\n".encode()
            + p1
            + b"\r\n"
            + f"{len(p2):x}\r\n".encode()
            + p2
            + b"\r\n0\r\n\r\n"
        )
        h = _make_handler({"Transfer-Encoding": "chunked"}, raw)
        self.assertEqual(h._read_request_body(), b'{"model":"qwen3:8b"}')

    def test_keepalive_connection_reset_handled_quietly(self):
        h = _make_handler({})
        with mock.patch.object(
            router.BaseHTTPRequestHandler,
            "handle_one_request",
            side_effect=ConnectionResetError,
        ):
            h.handle_one_request()
        self.assertTrue(h.close_connection)

    def test_truncated_and_oversized_body_raises(self):
        with self.assertRaises(ValueError):
            _make_handler({"Content-Length": "20"}, b"short")._read_request_body()
        with mock.patch.object(router, "MAX_REQUEST_BODY_BYTES", 8):
            with self.assertRaises(ValueError):
                _make_handler({"Content-Length": "16"}, b"x" * 16)._read_request_body()

    def test_https_connection_factory(self):
        c_http = router._make_http_connection("http://127.0.0.1:11434", timeout=2.0)
        c_https = router._make_http_connection("https://ollama.example.com:8443", timeout=2.0)
        self.assertIsInstance(c_http, http.client.HTTPConnection)
        self.assertNotIsInstance(c_http, http.client.HTTPSConnection)
        self.assertIsInstance(c_https, http.client.HTTPSConnection)
        self.assertEqual(c_https.port, 8443)
        c_http.close()
        c_https.close()


class TestRouterPoolsAndMetrics(unittest.TestCase):
    def setUp(self):
        router._metrics.clear()
        router._in_flight.clear()
        router._rr_counters.clear()
        router._unhealthy_until.clear()
        router._recent_requests.clear()
        self.cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": "http://127.0.0.1:11434", "enabled": True},
                "b": {"url": "http://127.0.0.1:11435", "enabled": True},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rb": {"backend": "b", "model": "m:7b", "options": {"num_ctx": 8192}},
            },
            "pools": {
                "p-least": {"strategy": "least-busy", "targets": ["ra", "rb"]},
                "p-fast": {"strategy": "fastest", "targets": ["ra", "rb"]},
                "p-rr": {"strategy": "round-robin", "targets": ["ra", "rb"]},
                "p-fail": {"strategy": "failover", "targets": ["ra", "rb"]},
            },
        }

    def test_fastest_ranks_lower_ema_latency_first(self):
        router._record_metric("a", 200, 25.0, ttft_s=4.0, model="m:7b", path="/api/chat", requested="p-fast", pool="p-fast")
        router._record_metric("b", 200, 1.5, ttft_s=0.2, model="m:7b", path="/api/chat", requested="p-fast", pool="p-fast")
        cands, pname, err = router.resolve_candidates(self.cfg, "p-fast")
        self.assertIsNone(err)
        self.assertEqual(pname, "p-fast")
        self.assertEqual([c[0] for c in cands], ["b", "a"])

    def test_least_busy_spills_when_primary_in_flight(self):
        router._acquire_backend("a")
        try:
            cands, _, err = router.resolve_candidates(self.cfg, "p-least")
            self.assertIsNone(err)
            self.assertEqual([c[0] for c in cands], ["b", "a"])
        finally:
            router._release_backend("a")

    def test_unhealthy_backend_moves_to_back(self):
        router._mark_unhealthy("a", cooldown=30.0)
        cands, _, err = router.resolve_candidates(self.cfg, "p-fail")
        self.assertIsNone(err)
        self.assertEqual([c[0] for c in cands], ["b", "a"])

    def test_round_robin_rotates(self):
        c1, _, _ = router.resolve_candidates(self.cfg, "p-rr")
        c2, _, _ = router.resolve_candidates(self.cfg, "p-rr")
        self.assertEqual([c[0] for c in c1], ["a", "b"])
        self.assertEqual([c[0] for c in c2], ["b", "a"])

    def test_4xx_does_not_pollute_ema_latency(self):
        router._record_metric("a", 200, 10.0, ttft_s=1.0, model="m:7b")
        router._record_metric("a", 404, 0.005, ttft_s=0.002, model="m:7b")
        _, _, m = router._backend_runtime_stats("a")
        self.assertAlmostEqual(m["ema_latency_s"], 10.0)
        self.assertAlmostEqual(m["ema_ttft_s"], 1.0)

    def test_latest_tag_normalization_avoids_false_swap_penalty(self):
        router._vram_loaded["a"] = {"qwen3:latest"}
        self.assertTrue(router._is_model_warm(router._vram_loaded["a"], "qwen3"))
        self.assertTrue(router._is_model_warm(router._vram_loaded["a"], "qwen3:latest"))
        self.assertFalse(router._is_model_warm(router._vram_loaded["a"], "qwen3:8b"))

    def test_atomic_slot_reservation_prevents_double_booking(self):
        c1, _, _, _, err1 = router._resolve_and_acquire_first(self.cfg, "p-least")
        c2, _, _, _, err2 = router._resolve_and_acquire_first(self.cfg, "p-least")
        try:
            self.assertIsNone(err1)
            self.assertIsNone(err2)
            self.assertEqual(c1[0][0], "a")
            self.assertEqual(c2[0][0], "b")
            self.assertEqual(router._in_flight.get("a"), 1)
            self.assertEqual(router._in_flight.get("b"), 1)
        finally:
            router._release_backend(c1[0][0])
            router._release_backend(c2[0][0])


class TestRouterSecurityAndFailover(unittest.TestCase):
    def setUp(self):
        router._metrics.clear()
        router._in_flight.clear()
        router._unhealthy_until.clear()
        router._recent_requests.clear()
        router._vram_loaded.clear()
        router._prefix_affinity.clear()

    def test_post_allowlist_cors_non_dict_and_pool_failover(self):
        class FakeBackend(BaseHTTPRequestHandler):
            mode = "ok"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/api/tags":
                    data = json.dumps({"models": [{"name": "m:7b"}]}).encode()
                elif self.path == "/api/ps":
                    data = json.dumps({"models": [{"name": "m:7b"}]}).encode()
                else:
                    data = json.dumps({"version": "0.9.0"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                if self.mode == "fail500":
                    data = json.dumps({"error": "boom"}).encode()
                    self.send_response(500)
                else:
                    data = json.dumps({"message": {"content": "from-b"}}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class FailBackend(FakeBackend):
            mode = "fail500"

        class OkBackend(FakeBackend):
            mode = "ok"

        srv_a = ThreadingHTTPServer(("127.0.0.1", 0), FailBackend)
        srv_b = ThreadingHTTPServer(("127.0.0.1", 0), OkBackend)
        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": f"http://127.0.0.1:{srv_a.server_address[1]}", "enabled": True},
                "b": {"url": f"http://127.0.0.1:{srv_b.server_address[1]}", "enabled": True},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b"},
                "rb": {"backend": "b", "model": "m:7b"},
            },
            "pools": {
                "p-fail": {"strategy": "failover", "targets": ["ra", "rb"]},
            },
        }
        for s in (srv_a, srv_b, r_srv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        r_port = r_srv.server_address[1]
        try:
            with mock.patch.object(router, "load_config", return_value=cfg):
                # 1. Disallowed management POST path -> 403 and no wildcard CORS by default
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                conn.request("POST", "/api/pull", body=b'{"model":"evil"}', headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 403)
                self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
                conn.close()

                # 2. Non-object JSON body -> 400
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                conn.request("POST", "/api/chat", body=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 400)
                conn.close()

                # 3. Pool failover on HTTP 500 -> automatically succeeds on backend b
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                conn.request("POST", "/api/chat", body=b'{"model":"p-fail"}', headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode())
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-LLM-Backend"), "b")
                self.assertEqual(body["message"]["content"], "from-b")
                conn.close()

                # 4. GET endpoints (/health, /stats, /v1/models, /api/tags, /api/ps)
                for ep in ("/health", "/stats", "/v1/models", "/api/tags", "/api/ps"):
                    conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                    conn.request("GET", ep)
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode())
                    self.assertEqual(resp.status, 200, f"GET {ep} failed")
                    self.assertIsInstance(data, dict)
                    conn.close()

                # 5. Opt-in CORS header via CORS_ALLOW_ORIGIN
                with mock.patch.object(router, "CORS_ALLOW_ORIGIN", "http://localhost:3000"):
                    conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                    conn.request("OPTIONS", "/v1/chat/completions")
                    resp = conn.getresponse()
                    resp.read()
                    self.assertEqual(resp.status, 204)
                    self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "http://localhost:3000")
                    self.assertIn("X-Session-Id", resp.getheader("Access-Control-Allow-Headers") or "")
                    conn.close()
        finally:
            for s in (r_srv, srv_a, srv_b):
                s.shutdown()
                s.server_close()

    def test_upstream_tcp_reset_before_headers_triggers_pool_failover(self):
        """Simulate a remote node/SSH tunnel dying mid-request before headers -> seamless failover to healthy peer."""
        # Backend A: raw socket that accepts and immediately sends TCP RST (or closes without response)
        rst_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        rst_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rst_srv.bind(("127.0.0.1", 0))
        rst_port = rst_srv.getsockname()[1]
        rst_srv.listen(4)
        stop_rst = threading.Event()

        def _accept_and_reset():
            rst_srv.settimeout(0.2)
            while not stop_rst.is_set():
                try:
                    c, _ = rst_srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    c.recv(4096)
                    # Force TCP RST with SO_LINGER(1, 0) to trigger ConnectionResetError on upstream read
                    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                except OSError:
                    pass
                finally:
                    c.close()

        class HealthyB(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                data = json.dumps({"message": {"content": "rescued-by-b"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv_b = ThreadingHTTPServer(("127.0.0.1", 0), HealthyB)
        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": f"http://127.0.0.1:{rst_port}", "enabled": True, "max_concurrency": 1},
                "b": {"url": f"http://127.0.0.1:{srv_b.server_address[1]}", "enabled": True, "max_concurrency": 1},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rb": {"backend": "b", "model": "m:7b", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["ra", "rb"]},
            },
        }
        router._vram_loaded["a"] = {"m:7b"}
        router._record_prefix_affinity("sess1", "a", "m:7b")

        threading.Thread(target=_accept_and_reset, daemon=True).start()
        threading.Thread(target=srv_b.serve_forever, daemon=True).start()
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(router, "load_config", return_value=cfg):
                conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
                conn.request(
                    "POST",
                    "/api/chat",
                    body=b'{"model":"auto","messages":[{"role":"user","content":"hello"}]}',
                    headers={"Content-Type": "application/json", "X-Session-Id": "sess1"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode())
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-LLM-Backend"), "b")
                self.assertEqual(body["message"]["content"], "rescued-by-b")
                # Disconnected node 'a' must now be cooling down with stale VRAM & affinity purged
                self.assertIn("a", router._unhealthy_until)
                self.assertNotIn("a", router._vram_loaded)
                # Next request resolves straight to 'b' without touching 'a'
                cands, _, _ = router.resolve_candidates(cfg, "auto")
                self.assertEqual(cands[0][0], "b")
        finally:
            stop_rst.set()
            rst_srv.close()
            r_srv.shutdown()
            r_srv.server_close()
            srv_b.shutdown()
            srv_b.server_close()

    def test_vram_poller_marks_disconnected_node_unhealthy_and_recovers(self):
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": "http://127.0.0.1:11434", "enabled": True},
                "b": {"url": "http://127.0.0.1:11435", "enabled": True},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b"},
                "rb": {"backend": "b", "model": "m:7b"},
            },
            "pools": {
                "p-fail": {"strategy": "failover", "targets": ["ra", "rb"]},
            },
        }
        router._vram_online.clear()
        router._vram_loaded["a"] = {"m:7b"}
        router._record_prefix_affinity("h1", "a", "m:7b")

        # Poll 1: 'a' drops offline while 'b' stays online
        def fake_get(url, path, timeout=1.5, quiet=False):
            return {"models": [{"name": "m:7b"}]} if "11435" in url else None

        with mock.patch.object(router, "backend_get_json", side_effect=fake_get):
            router._poll_vram_once(cfg)
        self.assertIn("a", router._unhealthy_until)
        self.assertNotIn("a", router._vram_loaded)
        self.assertIsNone(router._lookup_prefix_affinity("h1"))
        cands, _, _ = router.resolve_candidates(cfg, "p-fail")
        self.assertEqual(cands[0][0], "b")

        # Poll 2: 'a' comes back online -> immediately healthy again
        with mock.patch.object(router, "backend_get_json", return_value={"models": [{"name": "m:7b"}]}):
            router._poll_vram_once(cfg)
        self.assertNotIn("a", router._unhealthy_until)
        cands2, _, _ = router.resolve_candidates(cfg, "p-fail")
        self.assertEqual(cands2[0][0], "a")

    def test_sticky_wait_aborts_immediately_when_node_becomes_unhealthy(self):
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": "http://127.0.0.1:11434", "enabled": True, "max_concurrency": 1},
                "b": {"url": "http://127.0.0.1:11435", "enabled": True, "max_concurrency": 1},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rb": {"backend": "b", "model": "m:7b", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["ra", "rb"]},
            },
        }
        req_info = router._inspect_request({"messages": [{"role": "user", "content": "hello world"}]})
        router._record_prefix_affinity(req_info["prefix_hash"], "a", "m:7b")
        router._acquire_backend("a")

        def _kill_a_soon():
            time.sleep(0.06)
            router._mark_unhealthy("a")

        t = threading.Thread(target=_kill_a_soon, daemon=True)
        t.start()
        t0 = time.monotonic()
        cands, _, _, sticky_waited, err = router._resolve_and_acquire_first(cfg, "auto", req_info=req_info)
        elapsed = time.monotonic() - t0
        try:
            self.assertIsNone(err)
            self.assertFalse(sticky_waited)
            self.assertEqual(cands[0][0], "b")
            self.assertLess(elapsed, 0.5)
        finally:
            router._release_backend(cands[0][0])
            router._release_backend("a")

    def test_vram_poller_hysteresis_protects_online_and_busy_backends(self):
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": "http://127.0.0.1:11434", "enabled": True},
            },
        }
        router._vram_online.clear()
        router._vram_fail_counts.clear()
        router._vram_loaded["a"] = {"m:7b"}
        router._record_prefix_affinity("h2", "a", "m:7b")

        # Mark 'a' online first
        with mock.patch.object(router, "backend_get_json", return_value={"models": [{"name": "m:7b"}]}):
            router._poll_vram_once(cfg)
        self.assertTrue(router._vram_online["a"])

        # 1 transient miss when idle must NOT evict warm VRAM or KV affinity
        with mock.patch.object(router, "backend_get_json", return_value=None):
            router._poll_vram_once(cfg)
        self.assertNotIn("a", router._unhealthy_until)
        self.assertIn("a", router._vram_loaded)
        self.assertIsNotNone(router._lookup_prefix_affinity("h2"))

        # 2nd consecutive miss when idle DOES evict
        with mock.patch.object(router, "backend_get_json", return_value=None):
            router._poll_vram_once(cfg)
        self.assertIn("a", router._unhealthy_until)
        self.assertNotIn("a", router._vram_loaded)

        # Recover 'a', then simulate an active in-flight request: 2 misses still protect it, 3rd evicts
        with mock.patch.object(router, "backend_get_json", return_value={"models": [{"name": "m:7b"}]}):
            router._poll_vram_once(cfg)
        router._acquire_backend("a")
        try:
            with mock.patch.object(router, "backend_get_json", return_value=None):
                router._poll_vram_once(cfg)
                router._poll_vram_once(cfg)
                self.assertNotIn("a", router._unhealthy_until)
                router._poll_vram_once(cfg)
                self.assertIn("a", router._unhealthy_until)
        finally:
            router._release_backend("a")

    def test_sticky_wait_timeout_reranks_candidates_with_fresh_state(self):
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": "http://127.0.0.1:11434", "enabled": True, "max_concurrency": 1},
                "b": {"url": "http://127.0.0.1:11435", "enabled": True, "max_concurrency": 1},
                "c": {"url": "http://127.0.0.1:11436", "enabled": True, "max_concurrency": 1},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rb": {"backend": "b", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rc": {"backend": "c", "model": "m:7b", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["ra", "rb", "rc"]},
            },
        }
        req_info = router._inspect_request({"messages": [{"role": "user", "content": "sticky timeout test"}]})
        router._record_prefix_affinity(req_info["prefix_hash"], "a", "m:7b")
        router._acquire_backend("a")

        # While waiting for 'a' to free up, 'b' goes unhealthy -> timeout re-rank must pick 'c', not stale 'b'
        def _fail_b_mid_wait():
            time.sleep(0.05)
            router._mark_unhealthy("b", cooldown=30.0)

        threading.Thread(target=_fail_b_mid_wait, daemon=True).start()
        with mock.patch.object(router, "STICKY_WAIT_SECONDS", 0.15):
            cands, _, _, sticky_waited, err = router._resolve_and_acquire_first(cfg, "auto", req_info=req_info)
        try:
            self.assertIsNone(err)
            self.assertFalse(sticky_waited)
            self.assertEqual(cands[0][0], "c")
        finally:
            router._release_backend(cands[0][0])
            router._release_backend("a")

    def test_content_length_truncation_and_direct_5xx_mark_unhealthy(self):
        # Upstream A sends Content-Length: 500 then closes after 10 bytes
        trunc_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        trunc_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        trunc_srv.bind(("127.0.0.1", 0))
        trunc_port = trunc_srv.getsockname()[1]
        trunc_srv.listen(4)
        stop_trunc = threading.Event()

        def _serve_trunc():
            trunc_srv.settimeout(0.2)
            while not stop_trunc.is_set():
                try:
                    c, _ = trunc_srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    c.recv(4096)
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{\"partial\"")
                except OSError:
                    pass
                finally:
                    c.close()

        class Err500(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                data = b'{"error":"internal"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv_500 = ThreadingHTTPServer(("127.0.0.1", 0), Err500)
        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": f"http://127.0.0.1:{trunc_port}", "enabled": True},
                "b": {"url": f"http://127.0.0.1:{srv_500.server_address[1]}", "enabled": True},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b"},
                "rb": {"backend": "b", "model": "m:7b"},
            },
        }
        threading.Thread(target=_serve_trunc, daemon=True).start()
        threading.Thread(target=srv_500.serve_forever, daemon=True).start()
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(router, "load_config", return_value=cfg):
                # 1. Truncated Content-Length marks 'a' unhealthy and does not mark VRAM warm
                conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
                conn.request("POST", "/api/chat", body=b'{"model":"ra"}', headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                try:
                    resp.read()
                except http.client.IncompleteRead:
                    pass
                conn.close()
                self.assertIn("a", router._unhealthy_until)
                self.assertNotIn("a", router._vram_loaded)

                # 2. Direct role HTTP 500 marks 'b' unhealthy
                conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
                conn.request("POST", "/api/chat", body=b'{"model":"rb"}', headers={"Content-Type": "application/json"})
                resp2 = conn.getresponse()
                resp2.read()
                conn.close()
                self.assertEqual(resp2.status, 500)
                self.assertIn("b", router._unhealthy_until)
        finally:
            stop_trunc.set()
            trunc_srv.close()
            r_srv.shutdown()
            r_srv.server_close()
            srv_500.shutdown()
            srv_500.server_close()

    def test_streaming_client_disconnect_aborts_blocked_upstream_mid_stream(self):
        first_chunk_sent = threading.Event()
        upstream_aborted = threading.Event()

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        up_port = srv.getsockname()[1]
        srv.listen(2)

        def _serve_slow_stream():
            try:
                c, _ = srv.accept()
                # Read full HTTP request (headers + body) so subsequent recv(1) strictly waits for FIN/EOF
                buf = b""
                while b"\r\n\r\n" not in buf:
                    part = c.recv(4096)
                    if not part:
                        break
                    buf += part
                hdr_raw, _, rest = buf.partition(b"\r\n\r\n")
                clen = 0
                for hline in hdr_raw.decode("latin-1").splitlines()[1:]:
                    if hline.lower().startswith("content-length:"):
                        clen = int(hline.split(":", 1)[1].strip())
                while len(rest) < clen:
                    part = c.recv(4096)
                    if not part:
                        break
                    rest += part
                chunk1 = b'{"message":{"content":"hi"}}\n'
                c.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n"
                    + f"{len(chunk1):x}\r\n".encode()
                    + chunk1
                    + b"\r\n"
                )
                first_chunk_sent.set()
                # Stall mid-stream waiting for upstream abort when router closes upstream socket
                c.settimeout(3.0)
                try:
                    if c.recv(1) == b"":
                        upstream_aborted.set()
                except OSError:
                    upstream_aborted.set()
                c.close()
            except OSError:
                pass

        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        cfg = {
            "default_backend": "a",
            "backends": {"a": {"url": f"http://127.0.0.1:{up_port}", "enabled": True}},
            "roles": {"ra": {"backend": "a", "model": "m:7b"}},
        }
        threading.Thread(target=_serve_slow_stream, daemon=True).start()
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(router, "load_config", return_value=cfg):
                conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
                conn.request("POST", "/api/chat", body=b'{"model":"ra","stream":true}', headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertTrue(first_chunk_sent.wait(timeout=2.0))
                self.assertTrue(resp.read1(256))
                # Client disconnects mid-stream while upstream is stalled between chunks (close both resp and conn to release socket fd)
                resp.close()
                conn.close()
                self.assertTrue(upstream_aborted.wait(timeout=2.0))
                deadline = time.monotonic() + 1.0
                while router._in_flight.get("a", 0) != 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(router._in_flight.get("a", 0), 0)
                self.assertNotIn("a", router._unhealthy_until)
        finally:
            srv.close()
            r_srv.shutdown()
            r_srv.server_close()

    def test_watchdog_skips_spawn_when_pidfile_process_is_already_alive(self):
        binfo = {"type": "ssh", "ssh_host": "remote1", "local_port": 19999, "remote_port": 11434}
        with mock.patch.object(router, "_tcp_port_open", return_value=False), \
             mock.patch.object(router, "read_pidfile_alive", return_value=12345), \
             mock.patch.object(router.subprocess, "Popen") as m_popen:
            ok = router._ensure_ssh_tunnel("remote1", binfo)
        self.assertFalse(ok)
        self.assertEqual(m_popen.call_count, 0)


if __name__ == "__main__":
    unittest.main()
