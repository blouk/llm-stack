"""Unit tests for router.py (HTTP framing, routing, pool strategies, metrics, failover)."""

import io
import unittest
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


if __name__ == "__main__":
    unittest.main()
