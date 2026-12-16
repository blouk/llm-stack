"""Unit tests for smart cache-aware routing, VRAM swap penalty, sticky wait, and OpenCode 7-agent mapping."""

import json
import os
import socket
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import router
from llm_stack import opencode


class TestSmartRouting(unittest.TestCase):
    def setUp(self):
        router._metrics.clear()
        router._in_flight.clear()
        router._rr_counters.clear()
        router._unhealthy_until.clear()
        router._recent_requests.clear()
        router._vram_loaded.clear()
        router._prefix_affinity.clear()

        self.cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True, "max_concurrency": 1, "vram_constrained": True},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True, "max_concurrency": 1, "vram_constrained": True},
                "nwi": {"url": "http://127.0.0.1:11436", "enabled": True, "max_concurrency": 1, "vram_constrained": False},
            },
            "roles": {
                "chat-general": {
                    "backend": "local",
                    "model": "qwen3:8b-16k",
                    "options": {"num_ctx": 16384},
                    "capabilities": ["tools"],
                    "params_b": 8.2,
                    "tier": "agent",
                },
                "reasoner": {
                    "backend": "local",
                    "model": "deepseek-r1:8b-16k",
                    "options": {"num_ctx": 16384},
                    "capabilities": ["reasoner"],
                    "params_b": 8.2,
                    "tier": "agent",
                },
                "lou-coder": {
                    "backend": "lou",
                    "model": "qwen2.5-coder:7b-8k",
                    "options": {"num_ctx": 8192},
                    "capabilities": ["tools", "coder"],
                    "params_b": 7.6,
                    "tier": "coder",
                },
                "lou-fast": {
                    "backend": "lou",
                    "model": "qwen3:4b-8k",
                    "options": {"num_ctx": 8192},
                    "capabilities": ["tools"],
                    "params_b": 4.0,
                    "tier": "fast",
                },
                "nwi-deep": {
                    "backend": "nwi",
                    "model": "glm-4.7-flash:16k",
                    "options": {"num_ctx": 16384},
                    "capabilities": ["tools"],
                    "params_b": 30.0,
                    "tier": "deep",
                },
            },
            "pools": {
                "auto": {
                    "strategy": "smart",
                    "targets": ["chat-general", "reasoner", "lou-coder", "lou-fast", "nwi-deep"],
                }
            },
        }

    def test_hard_context_filter_excludes_8k_for_11k_prompt(self):
        # 33,000 chars -> ~11,000 tokens (> 8192 - 1024), must never route to lou (8k)
        big_msg = "x" * 33000
        req_info = router._inspect_request({"messages": [{"role": "user", "content": big_msg}]})
        self.assertGreaterEqual(req_info["est_tokens"], 10000)
        cands, pname, reasons, _, err = router.resolve_candidates_detailed(self.cfg, "auto", req_info=req_info)
        self.assertIsNone(err)
        self.assertEqual(pname, "auto")
        # Top candidates must have 16k ctx (local or nwi), never lou (8k)
        self.assertIn(cands[0][0], ("local", "nwi"))
        self.assertIn("ctx>=16384", reasons[(cands[0][0], cands[0][2])])

    def test_hard_tools_filter_excludes_non_tool_reasoner(self):
        body = {
            "messages": [{"role": "user", "content": "Read router.py and inspect it"}],
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
        }
        req_info = router._inspect_request(body)
        self.assertTrue(req_info["has_tools"])
        cands, _, reasons, _, err = router.resolve_candidates_detailed(self.cfg, "auto", req_info=req_info)
        self.assertIsNone(err)
        self.assertNotEqual(cands[0][2], "deepseek-r1:8b-16k")
        self.assertEqual(reasons[("local", "deepseek-r1:8b-16k")], "smart-fallback")

    def test_kv_prefix_affinity_sticks_across_turns(self):
        turn1 = {
            "messages": [
                {"role": "system", "content": "You are OpenCode coding assistant."},
                {"role": "user", "content": "Let us refactor router.py cleanly."},
            ]
        }
        turn2 = {
            "messages": turn1["messages"] + [
                {"role": "assistant", "content": "Sure, reading router.py..."},
                {"role": "user", "content": "Now update resolve_candidates too."},
            ]
        }
        info1 = router._inspect_request(turn1)
        info2 = router._inspect_request(turn2)
        self.assertIsNotNone(info1["prefix_hash"])
        self.assertEqual(info1["prefix_hash"], info2["prefix_hash"])

        # Record that turn1 landed on nwi:glm-4.7-flash:16k
        router._record_prefix_affinity(info1["prefix_hash"], "nwi", "glm-4.7-flash:16k")
        cands, _, reasons, _, err = router.resolve_candidates_detailed(self.cfg, "auto", req_info=info2)
        self.assertIsNone(err)
        self.assertEqual((cands[0][0], cands[0][2]), ("nwi", "glm-4.7-flash:16k"))
        self.assertIn("kv-hit", reasons[("nwi", "glm-4.7-flash:16k")])

    def test_vram_swap_penalty_prefers_warm_model(self):
        # lou already has qwen2.5-coder:7b-8k warm in VRAM; local has an unrelated model loaded
        router._vram_loaded["local"] = {"other-model:8b"}
        router._vram_loaded["lou"] = {"qwen2.5-coder:7b-8k"}
        body = {"messages": [{"role": "user", "content": "```python\ndef f(x): return x + 1\n```\nFix edge case"}]}
        req_info = router._inspect_request(body)
        cands, _, reasons, _, err = router.resolve_candidates_detailed(self.cfg, "auto", req_info=req_info)
        self.assertIsNone(err)
        self.assertEqual((cands[0][0], cands[0][2]), ("lou", "qwen2.5-coder:7b-8k"))
        self.assertIn("warm", reasons[("lou", "qwen2.5-coder:7b-8k")])
        self.assertIn("swap-pen", reasons[("local", "qwen3:8b-16k")])

    def test_concurrency_saturation_triggers_spillover_and_sticky_wait(self):
        body = {"messages": [{"role": "user", "content": "```python\npass\n```"}]}
        req_info = router._inspect_request(body)
        router._record_prefix_affinity(req_info["prefix_hash"], "local", "qwen3:8b-16k")
        router._vram_loaded["local"] = {"qwen3:8b-16k"}

        # Saturate local (max_concurrency=1)
        router._acquire_backend("local")
        try:
            cands, _, reasons, sticky_target, err = router.resolve_candidates_detailed(self.cfg, "auto", req_info=req_info)
            self.assertIsNone(err)
            # While saturated, spillover candidate leads AND sticky_target points to local
            self.assertNotEqual(cands[0][0], "local")
            self.assertEqual(sticky_target, ("local", 1))
            self.assertIn("busy", reasons[("local", "qwen3:8b-16k")])

            # Verify 2A _wait_for_backend_slot wakes promptly when backend releases
            def _release_soon():
                time.sleep(0.08)
                router._release_backend("local")

            t = threading.Thread(target=_release_soon)
            t.start()
            t0 = time.monotonic()
            freed = router._wait_for_backend_slot("local", 1, timeout_s=1.0)
            elapsed = time.monotonic() - t0
            t.join()
            self.assertTrue(freed)
            self.assertLess(elapsed, 0.5)
        finally:
            router._in_flight.clear()

    def test_wait_upstream_or_client_disconnect_detects_eof_and_upstream_ready(self):
        c1, c2 = socket.socketpair()
        u1, u2 = socket.socketpair()
        try:
            # Closing peer end of client socket triggers immediate False
            c2.close()
            t0 = time.monotonic()
            ready = router._wait_upstream_or_client_disconnect(c1, u1, timeout_s=5.0)
            self.assertFalse(ready)
            self.assertLess(time.monotonic() - t0, 0.5)
        finally:
            c1.close()
            u1.close()
            u2.close()

        c1, c2 = socket.socketpair()
        u1, u2 = socket.socketpair()
        try:
            # Writing data on upstream triggers immediate True
            u2.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
            ready = router._wait_upstream_or_client_disconnect(c1, u1, timeout_s=5.0)
            self.assertTrue(ready)
        finally:
            c1.close()
            c2.close()
            u1.close()
            u2.close()

    def test_direct_request_does_not_pollute_kv_affinity_and_client_abort_releases_slot(self):
        upstream_aborted = threading.Event()
        upstream_entered = threading.Event()

        class FakeOllama(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if body.get("model") == "hang-model":
                    upstream_entered.set()
                    # Block until client disconnects (router closes upstream socket)
                    self.connection.settimeout(3.0)
                    try:
                        data = self.connection.recv(1)
                        if data == b"":
                            upstream_aborted.set()
                    except OSError:
                        upstream_aborted.set()
                    return
                resp = json.dumps({"message": {"content": "ok"}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        up_port = upstream.server_address[1]
        r_srv = ThreadingHTTPServer(("127.0.0.1", 0), router.RouterHandler)
        r_port = r_srv.server_address[1]
        cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"url": f"http://127.0.0.1:{up_port}", "enabled": True, "max_concurrency": 1},
            },
            "roles": {
                "direct-ok": {"backend": "local", "model": "ok-model", "options": {"num_ctx": 8192}},
                "direct-hang": {"backend": "local", "model": "hang-model", "options": {"num_ctx": 8192}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["direct-ok"]},
            },
        }
        t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
        t_r = threading.Thread(target=r_srv.serve_forever, daemon=True)
        t_up.start()
        t_r.start()
        try:
            with mock.patch.object(router, "load_config", return_value=cfg):
                import http.client

                # 1. Direct role call should NOT add an entry to _prefix_affinity
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                payload = json.dumps({
                    "model": "direct-ok",
                    "messages": [{"role": "user", "content": "Direct one-shot review chunk"}],
                }).encode("utf-8")
                conn.request("POST", "/api/chat", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertEqual(len(router._prefix_affinity), 0)

                # 2. Smart pool call SHOULD record prefix affinity
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                payload2 = json.dumps({
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Pooled OpenCode chat turn"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=payload2, headers={"Content-Type": "application/json"})
                resp2 = conn.getresponse()
                resp2.read()
                conn.close()
                self.assertEqual(resp2.status, 200)
                self.assertEqual(len(router._prefix_affinity), 1)

                # 3. Client disconnecting mid-request must abort upstream, release slot, and NOT mark backend unhealthy
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                payload3 = json.dumps({
                    "model": "direct-hang",
                    "messages": [{"role": "user", "content": "Slow chunk to be cancelled"}],
                }).encode("utf-8")
                conn.request("POST", "/api/chat", body=payload3, headers={"Content-Type": "application/json"})
                self.assertTrue(upstream_entered.wait(timeout=2.0))
                conn.close()  # simulate rescued review worker cancelling request
                self.assertTrue(upstream_aborted.wait(timeout=2.0))
                # Wait briefly for router finally block to release slot
                deadline = time.monotonic() + 1.0
                while router._in_flight.get("local", 0) != 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(router._in_flight.get("local", 0), 0)
                self.assertNotIn("local", router._unhealthy_until)
        finally:
            r_srv.shutdown()
            r_srv.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_parent_first_and_offload_orchestration_modes(self):
        cfg = {
            "default_backend": "local",
            "orchestration_mode": "parent-first",
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True, "node_role": "parent", "max_concurrency": 1},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True, "node_role": "child", "max_concurrency": 1},
            },
            "roles": {
                "chat-general": {
                    "backend": "local", "model": "qwen3:8b-16k",
                    "options": {"num_ctx": 16384}, "capabilities": ["tools"], "params_b": 8.2, "tier": "agent",
                },
                "lou-deep": {
                    "backend": "lou", "model": "qwen3-coder:30b-16k",
                    "options": {"num_ctx": 16384}, "capabilities": ["tools", "coder"], "params_b": 30.5, "tier": "deep",
                },
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["chat-general", "lou-deep"]},
                "auto-code": {"strategy": "fastest", "targets": ["chat-general", "lou-deep"]},
                "auto-fail": {"strategy": "failover", "targets": ["chat-general", "lou-deep"]},
            },
        }
        router._vram_loaded["local"] = {"qwen3:8b-16k"}
        router._vram_loaded["lou"] = {"qwen3-coder:30b-16k"}

        # 1. parent-first: trivial prompt stays on parent; deep prompt delegates to child
        triv = router._inspect_request({"messages": [{"role": "user", "content": "Say hi"}]})
        c_triv, _, r_triv, _, _ = router.resolve_candidates_detailed(cfg, "auto", req_info=triv)
        self.assertEqual(c_triv[0][0], "local")
        self.assertIn("parent", r_triv[("local", "qwen3:8b-16k")])

        deep = router._inspect_request({"messages": [{"role": "user", "content": "Architect a distributed scheduler"}]})
        c_deep, _, r_deep, _, _ = router.resolve_candidates_detailed(cfg, "auto", req_info=deep)
        self.assertEqual(c_deep[0][0], "lou")
        self.assertIn("child-delegate", r_deep[("lou", "qwen3-coder:30b-16k")])

        # 2. offload: shifts even trivial + KV-pinned + fastest/failover requests onto healthy child
        cfg["orchestration_mode"] = "offload"
        router._record_prefix_affinity(triv["prefix_hash"], "local", "qwen3:8b-16k")
        c_off, _, r_off, sticky_off, _ = router.resolve_candidates_detailed(cfg, "auto", req_info=triv)
        self.assertEqual(c_off[0][0], "lou")
        self.assertIn("offload:child", r_off[("lou", "qwen3-coder:30b-16k")])
        self.assertIn("parent-reserve", r_off[("local", "qwen3:8b-16k")])
        self.assertIsNone(sticky_off)

        c_fast, _, r_fast, _, _ = router.resolve_candidates_detailed(cfg, "auto-code")
        self.assertEqual(c_fast[0][0], "lou")
        self.assertIn("offload", r_fast[("lou", "qwen3-coder:30b-16k")])

        c_fail, _, r_fail, _, _ = router.resolve_candidates_detailed(cfg, "auto-fail")
        self.assertEqual(c_fail[0][0], "lou")
        self.assertEqual(c_fail[1][0], "local")
        self.assertIn("parent-reserve", r_fail[("local", "qwen3:8b-16k")])

        # 3. offload fallback: if all children disconnect/cool down, parent seamlessly serves traffic
        router._mark_unhealthy("lou", cooldown=30.0)
        c_fb, _, r_fb, _, _ = router.resolve_candidates_detailed(cfg, "auto", req_info=triv)
        self.assertEqual(c_fb[0][0], "local")
        self.assertNotIn("parent-reserve", r_fb[("local", "qwen3:8b-16k")])

        # 4. offload must still pick healthy cold/slower child over kv-warm parent
        router._mark_healthy("lou")
        router._vram_loaded.pop("lou", None)
        router._record_metric("lou", 200, 18.0, ttft_s=2.0, model="qwen3-coder:30b-16k")
        router._record_metric("local", 200, 1.0, ttft_s=0.1, model="qwen3:8b-16k")
        c_cold_child, _, r_cc, _, _ = router.resolve_candidates_detailed(cfg, "auto", req_info=triv)
        self.assertEqual(c_cold_child[0][0], "lou")
        self.assertNotIn("kv-hit", r_cc[("local", "qwen3:8b-16k")])


class TestOpenCodeSevenAgentIntegration(unittest.TestCase):
    def test_local_and_hybrid_opencode_wiring(self):
        cfg = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True},
                "nwi": {"url": "http://127.0.0.1:11436", "enabled": True},
            },
            "roles": {
                "chat-general": {"backend": "local", "model": "qwen3:8b-16k", "options": {"num_ctx": 16384}},
                "lou-coder": {"backend": "lou", "model": "qwen2.5-coder:7b-8k", "options": {"num_ctx": 8192}},
                "nwi-deep": {"backend": "nwi", "model": "glm-4.7-flash:16k", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["chat-general", "lou-coder", "nwi-deep"]},
                "auto-agent": {"strategy": "failover", "targets": ["chat-general", "nwi-deep"]},
                "auto-code": {"strategy": "fastest", "targets": ["chat-general", "lou-coder"]},
                "auto-architect": {"strategy": "failover", "targets": ["nwi-deep", "chat-general"]},
                "auto-explore": {"strategy": "fastest", "targets": ["lou-coder", "chat-general"]},
                "auto-compaction": {"strategy": "failover", "targets": ["nwi-deep", "chat-general"]},
                "auto-fast": {"strategy": "least-busy", "targets": ["lou-coder", "chat-general"]},
            },
        }
        models = opencode._build_opencode_models(cfg)
        # Smart pool 'auto' safely advertises max(ctxs) = 16384
        self.assertEqual(models["auto"]["limit"]["context"], 16384)
        # Non-smart pool 'auto-code' conservatively advertises min(ctxs) = 8192
        self.assertEqual(models["auto-code"]["limit"]["context"], 8192)

        with tempfile.TemporaryDirectory() as td:
            args = types.SimpleNamespace(
                config_dir=td, model=None, small_model=None, plan_model=None,
                keep_default_model=False, hybrid=False, local_primary=False,
                no_agents=False, no_commands=False, no_skill=False,
                no_permissions=False, reset_permissions=False, no_reload=True, dry_run=False,
            )
            with mock.patch.object(opencode, "load_config", return_value=cfg):
                opencode.cmd_opencode_init(args)

            with open(os.path.join(td, "opencode.json"), encoding="utf-8") as f:
                oc = json.load(f)
            self.assertEqual(oc["model"], "llm-stack/auto")
            self.assertEqual(oc["small_model"], "llm-stack/auto-fast")
            self.assertEqual(oc["agent"]["plan"]["model"], "llm-stack/auto-architect")
            self.assertEqual(oc["agent"]["explore"]["model"], "llm-stack/auto-explore")
            self.assertEqual(oc["agent"]["general"]["model"], "llm-stack/auto-code")
            self.assertEqual(oc["agent"]["compaction"]["model"], "llm-stack/auto-compaction")
            self.assertEqual(oc["agent"]["summary"]["model"], "llm-stack/auto-fast")

            # Now test automatic Hybrid mode when a cloud primary model is configured
            oc["model"] = "anthropic/claude-sonnet-4"
            with open(os.path.join(td, "opencode.json"), "w", encoding="utf-8") as f:
                json.dump(oc, f)
            with mock.patch.object(opencode, "load_config", return_value=cfg):
                opencode.cmd_opencode_init(args)
            with open(os.path.join(td, "opencode.json"), encoding="utf-8") as f:
                oc_hyb = json.load(f)
            self.assertEqual(oc_hyb["model"], "anthropic/claude-sonnet-4")
            self.assertEqual(oc_hyb["small_model"], "llm-stack/auto-fast")
            self.assertEqual(oc_hyb["agent"]["explore"]["model"], "llm-stack/auto-explore")
            self.assertEqual(oc_hyb["agent"]["compaction"]["model"], "llm-stack/auto-compaction")
            # Switching from local to hybrid must clear stale llm-stack overrides on cloud-owned plan/general agents
            self.assertNotIn("model", oc_hyb["agent"].get("plan", {}))
            self.assertNotIn("general", oc_hyb["agent"])


class TestArchitecturalRoutingEnhancements(unittest.TestCase):
    def setUp(self):
        router.DEFAULT_STATE.reset()
        self.cfg = {
            "default_backend": "local",
            "orchestration_mode": "parent-first",
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True, "node_role": "parent", "max_concurrency": 1, "vram_constrained": True},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True, "node_role": "child", "max_concurrency": 1, "vram_constrained": True},
            },
            "roles": {
                "chat-general": {"backend": "local", "model": "qwen3:8b", "options": {"num_ctx": 16384}, "capabilities": ["tools"], "tier": "agent"},
                "lou-coder": {"backend": "lou", "model": "qwen2.5-coder:7b-8k", "options": {"num_ctx": 8192}, "capabilities": ["tools"], "tier": "coder"},
            },
            "pools": {
                "auto-code": {"strategy": "fastest", "targets": ["chat-general", "lou-coder"]},
                "auto": {"strategy": "smart", "targets": ["chat-general", "lou-coder"]},
            },
        }

    def test_long_response_on_fast_gpu_does_not_poison_fastest_or_smart_routing(self):
        # local had a long 20s streaming generation, but fast TTFT (0.3s) and high throughput (~380 B/s)
        router._record_metric("local", 200, 20.0, ttft_s=0.3, model="qwen3:8b", path="/v1/chat/completions", resp_bytes=7500)
        # lou had a short 1.1s reply, with slower TTFT (1.0s) and small output (60 B)
        router._record_metric("lou", 200, 1.1, ttft_s=1.0, model="qwen2.5-coder:7b-8k", path="/v1/chat/completions", resp_bytes=60)
        router._vram_loaded["local"] = {"qwen3:8b"}
        router._vram_loaded["lou"] = {"qwen2.5-coder:7b-8k"}

        cands, _, err = router.resolve_candidates(self.cfg, "auto-code")
        self.assertIsNone(err)
        # Fast GPU (local) must NOT be penalized for generating a long answer on the previous turn
        self.assertEqual(cands[0][0], "local")

    def test_prefix_hash_separates_parallel_subagents_sharing_system_header(self):
        shared_sys = "You are OpenCode assistant. " + ("Boilerplate guideline. " * 80)
        shared_env = "<environment>\nWorking dir: /repo\n</environment>\n" + ("context " * 80)
        main_turn1 = {
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": shared_env + "\nImplement feature X in router.py"},
            ],
            "tools": [{"type": "function", "function": {"name": "edit"}}, {"type": "function", "function": {"name": "bash"}}],
        }
        main_turn2 = {
            "messages": main_turn1["messages"] + [
                {"role": "assistant", "content": "Editing..."},
                {"role": "user", "content": "Run tests now"},
            ],
            "tools": main_turn1["tools"],
        }
        explore_subagent = {
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": shared_env + "\nSearch for usages of resolve_route"},
            ],
            "tools": [{"type": "function", "function": {"name": "grep"}}],
        }
        h_main1 = router._extract_prefix_hash(main_turn1)
        h_main2 = router._extract_prefix_hash(main_turn2)
        h_explore = router._extract_prefix_hash(explore_subagent)
        self.assertEqual(h_main1, h_main2)
        self.assertNotEqual(h_main1, h_explore)

    def test_v1_auto_promotes_installed_baked_ctx_variant(self):
        router._record_installed_models("local", {"qwen3:8b:latest", "qwen3:8b-16k"})
        promoted = router.maybe_promote_v1_baked_model("local", "qwen3:8b", {"num_ctx": 16384})
        self.assertEqual(promoted, "qwen3:8b-16k")
        # Unrecorded backend leaves tag untouched
        untouched = router.maybe_promote_v1_baked_model("lou", "qwen3:8b", {"num_ctx": 16384})
        self.assertEqual(untouched, "qwen3:8b")

    def test_cluster_saturation_waits_briefly_for_first_free_backend(self):
        router._acquire_backend("local")
        router._acquire_backend("lou")

        def _free_lou():
            time.sleep(0.06)
            router._release_backend("lou")

        threading.Thread(target=_free_lou, daemon=True).start()
        try:
            with mock.patch.object(router, "STICKY_WAIT_SECONDS", 0.5):
                cands, _, _, _, err = router._resolve_and_acquire_first(self.cfg, "auto-code")
            self.assertIsNone(err)
            self.assertEqual(cands[0][0], "lou")
            self.assertEqual(router._in_flight.get("lou"), 1)
        finally:
            router._in_flight.clear()

    def test_ssh_watchdog_checks_pid_before_tcp_and_resets_backoff_only_on_http_online(self):
        binfo = {"type": "ssh", "ssh_host": "nwi", "local_port": 11436, "remote_port": 11434, "url": "http://127.0.0.1:11436", "enabled": True}
        with mock.patch.object(router, "read_pidfile_alive", return_value=4242), \
             mock.patch.object(router, "_tcp_port_open") as m_tcp:
            self.assertFalse(router._ensure_ssh_tunnel("nwi", binfo))
            # Zero noisy TCP probes when managed SSH process is already alive
            self.assertEqual(m_tcp.call_count, 0)

        router._tunnel_retry_count["nwi"] = 3
        cfg = {"backends": {"nwi": binfo}}
        with mock.patch.object(router, "backend_get_json", return_value=None):
            router._poll_vram_once(cfg)
        self.assertEqual(router._tunnel_retry_count.get("nwi"), 3)

        with mock.patch.object(router, "backend_get_json", return_value={"models": []}):
            router._poll_vram_once(cfg)
        self.assertNotIn("nwi", router._tunnel_retry_count)

    def test_router_config_hot_reload_detects_same_size_atomic_replace(self):
        from llm_stack.core import atomic_write_text

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "config.json")
            atomic_write_text(p, json.dumps({"default_backend": "a11"}))
            with mock.patch.object(router, "CONFIG_PATH", p):
                c1 = router.load_config()
                self.assertEqual(c1["default_backend"], "a11")
                # Same exact byte size replaced atomically (new inode)
                atomic_write_text(p, json.dumps({"default_backend": "b22"}))
                c2 = router.load_config()
                self.assertEqual(c2["default_backend"], "b22")

    def test_non_streaming_metric_does_not_poison_ttft_and_per_model_metrics_isolate_models(self):
        # Fast 7B streaming request on lou
        router._record_metric(
            "lou", 200, 2.5, ttft_s=0.3, model="qwen2.5-coder:7b-8k",
            path="/v1/chat/completions", resp_bytes=1200, is_stream=True,
        )
        # Slow non-streaming 30B review chunk on the same backend
        router._record_metric(
            "lou", 200, 45.0, ttft_s=45.0, model="qwen3-coder:30b-16k",
            path="/api/chat", resp_bytes=500, is_stream=False,
        )
        # Aggregate backend TTFT must remain 0.3s (unpoisoned by stream:false generation time)
        _, _, agg = router._backend_runtime_stats("lou")
        self.assertAlmostEqual(agg["ema_ttft_s"], 0.3)

        # Per-model speed cost isolates fast 7B from slow 30B on the same host
        with router._state_lock:
            fast_cost = router._candidate_speed_cost("lou", "qwen2.5-coder:7b-8k")
            slow_cost = router._candidate_speed_cost("lou", "qwen3-coder:30b-16k")
        self.assertLess(fast_cost, 1.0)
        self.assertGreaterEqual(slow_cost, 10.0)

    def test_failover_spills_to_idle_backup_when_primary_saturated(self):
        cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"url": "http://127.0.0.1:11434", "enabled": True, "max_concurrency": 1},
                "lou": {"url": "http://127.0.0.1:11435", "enabled": True, "max_concurrency": 1},
            },
            "roles": {
                "r1": {"backend": "local", "model": "qwen3:8b-16k", "options": {"num_ctx": 16384}},
                "r2": {"backend": "lou", "model": "qwen3-coder:30b-16k", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto-agent": {"strategy": "failover", "targets": ["r1", "r2"]},
            },
        }
        c_idle, _, _, _, _ = router.resolve_candidates_detailed(cfg, "auto-agent")
        self.assertEqual([c[0] for c in c_idle], ["local", "lou"])

        router._acquire_backend("local")
        try:
            c_sat, _, reasons, _, _ = router.resolve_candidates_detailed(cfg, "auto-agent")
            self.assertEqual([c[0] for c in c_sat], ["lou", "local"])
            self.assertIn("busy", reasons[("local", "qwen3:8b-16k")])
        finally:
            router._release_backend("local")

    def test_french_deep_intent_routes_to_deep_tier(self):
        req_info = router._inspect_request(
            {"messages": [{"role": "user", "content": "Fais une revue de sécurité et conception réseau"}]}
        )
        self.assertEqual(req_info["intent"], "deep")

    def test_http_400_no_tool_support_fails_over_and_auth_header_not_leaked_by_default(self):
        received_auth = {}

        class NoToolsA(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                received_auth["a"] = self.headers.get("Authorization")
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                data = json.dumps({"error": "model does not support tools"}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class ToolsOkB(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                received_auth["b"] = self.headers.get("Authorization")
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                data = json.dumps({"choices": [{"message": {"content": "ok-from-b"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv_a = ThreadingHTTPServer(("127.0.0.1", 0), NoToolsA)
        srv_b = ThreadingHTTPServer(("127.0.0.1", 0), ToolsOkB)
        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        cfg = {
            "default_backend": "a",
            "backends": {
                "a": {"url": f"http://127.0.0.1:{srv_a.server_address[1]}", "enabled": True},
                "b": {"url": f"http://127.0.0.1:{srv_b.server_address[1]}", "enabled": True, "forward_auth": True},
            },
            "roles": {
                "ra": {"backend": "a", "model": "m:7b", "options": {"num_ctx": 16384}},
                "rb": {"backend": "b", "model": "m:7b", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "p-tools": {"strategy": "failover", "targets": ["ra", "rb"]},
            },
        }
        for s in (srv_a, srv_b, r_srv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            import http.client

            with mock.patch.object(router, "load_config", return_value=cfg):
                conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
                payload = json.dumps({
                    "model": "p-tools",
                    "messages": [{"role": "user", "content": "call tool"}],
                    "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
                }).encode()
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=payload,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer super-secret"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode())
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-LLM-Backend"), "b")
            self.assertEqual(body["choices"][0]["message"]["content"], "ok-from-b")
            # Backend A lacks forward_auth -> must NOT receive Authorization header; Backend B opted in -> receives it
            self.assertIsNone(received_auth["a"])
            self.assertEqual(received_auth["b"], "Bearer super-secret")
        finally:
            for s in (r_srv, srv_a, srv_b):
                s.shutdown()
                s.server_close()

    def test_ssh_watchdog_recycles_wedged_tunnel_and_poller_refreshes_tags(self):
        binfo = {"type": "ssh", "ssh_host": "nwi", "local_port": 11436, "remote_port": 11434, "url": "http://127.0.0.1:11436", "enabled": True}
        router._vram_online["nwi"] = False
        router._vram_fail_counts["nwi"] = 6
        fake_proc = mock.MagicMock()
        fake_proc.pid = 9999

        with mock.patch.object(router, "read_pidfile_alive", return_value=4242), \
             mock.patch("os.kill") as m_kill, \
             mock.patch("time.sleep"), \
             mock.patch.object(router.subprocess, "Popen", return_value=fake_proc) as m_popen:
            restarted = router._ensure_ssh_tunnel("nwi", binfo)
        self.assertTrue(restarted)
        self.assertTrue(m_kill.called)
        self.assertEqual(m_popen.call_count, 1)

        # Periodic /api/tags refresh discovers newly baked models when TAGS_REFRESH_INTERVAL expires
        cfg = {"backends": {"nwi": binfo}}
        router._installed_models["nwi"] = {"qwen3:8b:latest"}
        router._vram_online["nwi"] = True
        router._tags_refreshed_at["nwi"] = 0.0

        def fake_get(url, path, timeout=1.5, quiet=False):
            if path == "/api/ps":
                return {"models": []}
            return {"models": [{"name": "qwen3:8b:latest"}, {"name": "qwen3:8b-16k"}]}

        with mock.patch.object(router, "backend_get_json", side_effect=fake_get):
            router._poll_vram_once(cfg)
        self.assertIn("qwen3:8b-16k", router._installed_models["nwi"])

    def test_multimodal_image_request_routes_to_vision_model_while_text_stays_resident(self):
        from llm_stack import autoconfig

        cfg_auto = {
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
            }
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b-16k", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "has_vision": False, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen2.5vl:7b", "size_gb": 5.5, "params_b": 7.6, "has_tools": True, "has_vision": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            }
        }
        roles, pools, b_upd, _ = autoconfig.build_recommended_config(cfg_auto, reports, zero_swap=True)
        self.assertIn("chat-general", roles)
        self.assertIn("local-vision", roles)
        self.assertIn("local-vision", pools["auto"]["targets"])

        full_cfg = {
            "default_backend": "local",
            "backends": {"local": {**cfg_auto["backends"]["local"], **b_upd["local"]}},
            "roles": roles,
            "pools": pools,
        }
        oc_models = opencode._build_opencode_models(full_cfg, online_backends={"local"})
        self.assertEqual(oc_models["auto"]["modalities"]["input"], ["text", "image"])

        # 1. Text-only request must stay on resident chat-general (qwen3:8b-16k), NOT swap to local-vision
        text_req = router._inspect_request({"messages": [{"role": "user", "content": "Explain Python GIL"}]})
        self.assertFalse(text_req["has_images"])
        c_txt, _, r_txt, _, _ = router.resolve_candidates_detailed(full_cfg, "auto", req_info=text_req)
        self.assertEqual(c_txt[0][2], "qwen3:8b-16k")
        self.assertIn("vision-standby", r_txt[("local", "qwen2.5vl:7b")])

        # 2. Multimodal OpenAI image_url request must hard-route to qwen2.5vl:7b
        img_req = router._inspect_request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What error is in this screenshot?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        ],
                    }
                ]
            }
        )
        self.assertTrue(img_req["has_images"])
        c_img, _, r_img, _, _ = router.resolve_candidates_detailed(full_cfg, "auto", req_info=img_req)
        self.assertEqual(c_img[0][2], "qwen2.5vl:7b")
        self.assertIn("vision", r_img[("local", "qwen2.5vl:7b")])


if __name__ == "__main__":
    unittest.main()
