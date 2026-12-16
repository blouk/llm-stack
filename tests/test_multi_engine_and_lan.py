"""Unit tests for native llama.cpp (llama-server) support, direct LAN HTTP migration, and AMD GPU doctor audits."""

import http.client
import io
import json
import os
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import cli
import router
from llm_stack import core, doctor, nodes, probe, provision, registry


class TestMultiEngineLlamaServerAndLAN(unittest.TestCase):
    def setUp(self):
        router.DEFAULT_STATE.reset()

    def test_llama_cpp_backend_end_to_end_v1_and_ollama_chat_bridge(self):
        seen_paths = []

        class FakeLlamaServer(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    data = json.dumps(
                        {
                            "object": "list",
                            "data": [{"id": "qwen3:8b-16k", "meta": {"n_params": 8_200_000_000, "size": 5_000_000_000}}],
                        }
                    ).encode()
                elif self.path == "/props":
                    data = json.dumps({"total_slots": 2, "default_generation_settings": {"n_ctx": 16384}}).encode()
                else:
                    data = json.dumps({"status": "ok"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_paths.append(self.path)
                if body.get("stream"):
                    chunks = [
                        b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                        b'data: {"choices":[{"delta":{"content":"llama!"}}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    data = json.dumps(
                        {
                            "choices": [{"message": {"role": "assistant", "content": "bridge-ok"}}],
                            "usage": {"completion_tokens": 12},
                            "timings": {"predicted_n": 12, "predicted_ms": 200.0},
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        srv_llama = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaServer)
        r_srv = router._RouterServer(("127.0.0.1", 0), router.RouterHandler)
        llama_url = f"http://127.0.0.1:{srv_llama.server_address[1]}"
        cfg = {
            "default_backend": "local-llama",
            "backends": {
                "local-llama": {
                    "type": "http",
                    "engine": "llama.cpp",
                    "url": llama_url,
                    "enabled": True,
                    "max_concurrency": 2,
                }
            },
            "roles": {
                "llama-main": {"backend": "local-llama", "model": "qwen3:8b-16k", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["llama-main"]},
            },
        }
        for s in (srv_llama, r_srv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            # 1. VRAM poller detects llama.cpp warm model via /v1/models
            router._poll_vram_once(cfg)
            self.assertIn("qwen3:8b-16k", router._vram_loaded.get("local-llama", set()))
            self.assertTrue(router._vram_online.get("local-llama"))

            # 2. probe_llama_cpp_models extracts n_ctx from /props
            probed = probe.probe_llama_cpp_models(llama_url)
            self.assertEqual(len(probed), 1)
            self.assertEqual(probed[0]["name"], "qwen3:8b-16k")
            self.assertEqual(probed[0]["baked_ctx"], 16384)

            with mock.patch.object(router, "load_config", return_value=cfg):
                r_port = r_srv.server_address[1]

                # 3. GET /health aggregates llama.cpp backend cleanly
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                conn.request("GET", "/health")
                h_resp = conn.getresponse()
                h_data = json.loads(h_resp.read().decode())
                conn.close()
                self.assertEqual(h_resp.status, 200)
                self.assertTrue(h_data["backends"]["local-llama"]["online"])

                # 4. Non-streaming Ollama /api/chat bridges to /v1/chat/completions with timings
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                payload = json.dumps(
                    {
                        "model": "llama-main",
                        "messages": [{"role": "user", "content": "ping"}],
                        "options": {"num_predict": 32, "temperature": 0.1},
                        "stream": False,
                    }
                ).encode()
                conn.request("POST", "/api/chat", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode())
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertEqual(body["message"]["content"], "bridge-ok")
                self.assertEqual(body["eval_count"], 12)
                self.assertEqual(body["eval_duration"], 200_000_000)

                # 5. Streaming Ollama /api/chat translates OpenAI SSE -> Ollama NDJSON
                conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
                payload_s = json.dumps(
                    {
                        "model": "auto",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    }
                ).encode()
                conn.request("POST", "/api/chat", body=payload_s, headers={"Content-Type": "application/json"})
                resp_s = conn.getresponse()
                raw_lines = [ln for ln in resp_s.read().decode().splitlines() if ln.strip()]
                conn.close()
                self.assertEqual(resp_s.status, 200)
                parsed = [json.loads(ln) for ln in raw_lines]
                text = "".join(p["message"]["content"] for p in parsed)
                self.assertEqual(text, "Hello llama!")
                self.assertTrue(parsed[-1]["done"])
                self.assertEqual(seen_paths, ["/v1/chat/completions", "/v1/chat/completions"])

                # 6. llm-stack review discovery detects llama.cpp backends via /v1/models
                from llm_stack.review import discovery as rev_disc

                online = rev_disc._probe_online_backends(cfg)
                self.assertEqual(online.get("local-llama"), ["qwen3:8b-16k"])
                warm = rev_disc._probe_warm_vram_models(cfg, ["local-llama"])
                self.assertIn("qwen3:8b-16k", warm.get("local-llama", set()))
        finally:
            for s in (r_srv, srv_llama):
                s.shutdown()
                s.server_close()

    def test_http_backend_with_ssh_host_still_supports_hardware_probing(self):
        fake_proc = types.SimpleNamespace(
            returncode=0,
            stdout="RAM_KB=33554432\nDRM_VRAM_B=6442450944\nPCI_GPU=0c:00.0 VGA: AMD RX 5600 XT\n",
        )
        binfo = {"type": "http", "url": "http://192.168.129.210:11434", "ssh_host": "lou"}
        with mock.patch("subprocess.run", return_value=fake_proc) as m_run:
            hw = probe.probe_node_hardware(binfo)
        self.assertTrue(m_run.called)
        self.assertEqual(hw["gpu_vendor"], "amd")
        self.assertAlmostEqual(hw["vram_gb"], 6.0)
        self.assertAlmostEqual(hw["ram_gb"], 32.0)

    def test_direct_lan_script_and_node_direct_migration_preserves_ssh_host(self):
        script = registry.build_direct_lan_script(11434, allow_ip="192.168.129.10", max_models=1, enable_vulkan=True)
        self.assertIn("OLLAMA_HOST=0.0.0.0:11434", script)
        self.assertIn("OLLAMA_VULKAN=1", script)
        self.assertIn("ufw allow from 192.168.129.10 to any port 11434 proto tcp", script)

        initial = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {
                    "type": "ssh",
                    "node_role": "child",
                    "enabled": True,
                    "ssh_host": "lou",
                    "remote_port": 11434,
                    "local_port": 11435,
                    "url": "http://127.0.0.1:11435",
                    "description": "Lou (RX 5600 XT 6 Go Vulkan + 32 Go RAM)",
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(initial, f)
            args = types.SimpleNamespace(
                name="lou", ip="192.168.129.210", port=11434, allow_ip="192.168.129.10",
                vulkan=True, skip_remote=True, dry_run=False,
            )
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "stop_backend") as m_stop, \
                 mock.patch.object(nodes, "http_is_up", return_value=True):
                ok = registry.cmd_node_direct(args)
                saved = core.load_config()
            self.assertTrue(ok)
            self.assertTrue(m_stop.called)
            lou = saved["backends"]["lou"]
            self.assertEqual(lou["type"], "http")
            self.assertEqual(lou["url"], "http://192.168.129.210:11434")
            self.assertEqual(lou["ssh_host"], "lou")
            self.assertNotIn("local_port", lou)

    def test_doctor_flags_amd_missing_vulkan_and_cpu_only_offload(self):
        cfg = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "backends": {
                "nwi-laptop": {
                    "type": "http",
                    "ssh_host": "nwi-laptop",
                    "enabled": True,
                    "url": "http://192.168.129.209:11434",
                    "description": "AMD HawkPoint2 + 29 GB RAM",
                },
            },
            "roles": {},
            "pools": {},
        }
        buf = io.StringIO()

        def fake_get(url, timeout=2.5):
            if url.endswith("/api/ps"):
                return {"models": [{"name": "qwen2.5-coder:7b", "size": 5_000_000_000, "size_vram": 0}]}
            return None

        with mock.patch.object(nodes, "load_config", return_value=cfg), \
             mock.patch.object(nodes, "http_get_json", side_effect=fake_get), \
             mock.patch.object(nodes, "http_is_up", side_effect=lambda u, **kw: u.endswith("/api/version")), \
             mock.patch.object(doctor, "_probe_ollama_env", return_value={"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_KEEP_ALIVE": "30m"}), \
             redirect_stdout(buf):
            doctor.cmd_doctor(fix=False)
        out = buf.getvalue()
        self.assertIn("OLLAMA_VULKAN=1", out)
        self.assertIn("0% GPU (CPU-only)", out)

    def test_cli_parses_node_direct_and_engine_llama_cpp(self):
        parser = cli.build_parser()
        a_add = parser.parse_args(
            ["node", "add", "lou", "--url", "http://192.168.129.210:8080", "--ssh-host", "lou", "--engine", "llama.cpp"]
        )
        self.assertEqual(a_add.engine, "llama.cpp")
        self.assertEqual(a_add.ssh_host, "lou")

        a_dir = parser.parse_args(["node", "direct", "lou", "--vulkan", "--dry-run"])
        self.assertEqual(a_dir.node_cmd, "direct")
        self.assertEqual(a_dir.name, "lou")
        self.assertTrue(a_dir.vulkan)
        self.assertTrue(a_dir.dry_run)

        a_prov = parser.parse_args(["node", "provision", "nwi-laptop", "--engine", "llama.cpp", "--dry-run"])
        self.assertEqual(a_prov.node_cmd, "provision")
        self.assertEqual(a_prov.name, "nwi-laptop")
        self.assertEqual(a_prov.engine, "llama.cpp")
        self.assertTrue(a_prov.dry_run)

    def test_provision_selects_hardware_profiles_and_updates_config(self):
        # 1. AMD 6 GB discrete (lou) -> Vulkan + 7B coder 8k batch 128
        p_lou = provision.select_llama_cpp_profile({"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"})
        self.assertEqual(p_lou["build_backend"], "vulkan")
        self.assertEqual(p_lou["alias"], "qwen2.5-coder:7b-8k")
        self.assertEqual(p_lou["batch"], 128)
        self.assertEqual(p_lou["ctx"], 8192)

        # 2. AMD APU 29 GB RAM (nwi-laptop, 1 GB UMA) defaults to crash-proof CPU AVX-512 (-ngl 0)
        p_nwi = provision.select_llama_cpp_profile({"gpu": "HawkPoint2", "vram_gb": 1.0, "ram_gb": 29.5, "gpu_vendor": "amd"})
        self.assertEqual(p_nwi["build_backend"], "cpu")
        self.assertEqual(p_nwi["alias"], "qwen3-coder:30b-16k")
        self.assertEqual(p_nwi["ctx"], 16384)
        self.assertEqual(p_nwi["ngl"], "0")
        # Opt-in --vulkan enables -ngl auto + --cpu-moe + GGML_VK_PREFER_HOST_MEMORY=1
        p_nwi_vk = provision.select_llama_cpp_profile(
            {"gpu": "HawkPoint2", "vram_gb": 1.0, "ram_gb": 29.5, "gpu_vendor": "amd"}, force_vulkan=True
        )
        self.assertEqual(p_nwi_vk["build_backend"], "vulkan")
        self.assertEqual(p_nwi_vk["ngl"], "auto")
        self.assertTrue(p_nwi_vk["cpu_moe"])
        nwi_script = provision.build_llama_cpp_provision_script(p_nwi_vk, port=8080, allow_ip="192.168.129.2")
        self.assertIn("-ngl auto", nwi_script)
        self.assertIn("--cpu-moe", nwi_script)
        self.assertIn("GGML_VK_PREFER_HOST_MEMORY=1", nwi_script)

        # 3. NVIDIA 8 GB -> CUDA + speculative draft model
        p_nv = provision.select_llama_cpp_profile({"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"})
        self.assertEqual(p_nv["build_backend"], "cuda")
        self.assertIsNotNone(p_nv["draft_hf"])

        # 4. Generated script contains Vulkan cmake flag, systemd unit, and firewall rule
        script = provision.build_llama_cpp_provision_script(p_lou, port=8080, allow_ip="192.168.129.10")
        self.assertIn("-DGGML_VULKAN=ON", script)
        self.assertIn("llama-server.service", script)
        self.assertIn("ufw allow from 192.168.129.10 to any port 8080 proto tcp", script)

        # 5. cmd_node_provision end-to-end updates config.json to direct LAN HTTP llama.cpp keeping ssh_host
        initial = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "ssh_host": "lou", "local_port": 11435, "url": "http://127.0.0.1:11435"},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(initial, f)
            args = types.SimpleNamespace(
                name="lou", ssh=None, ssh_port=None, engine="llama.cpp", tier=None,
                hf=None, alias=None, ctx=None, model=None, ip="192.168.129.210",
                port=8080, allow_ip="192.168.129.10", vulkan=False, rebuild=False,
                keep_ollama=False, no_sync=True, dry_run=False,
            )
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(provision, "probe_node_hardware", return_value={"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"}), \
                 mock.patch("subprocess.run", return_value=types.SimpleNamespace(returncode=0)) as m_ssh, \
                 mock.patch.object(nodes, "stop_backend"), \
                 mock.patch.object(nodes, "http_is_up", return_value=True):
                ok = provision.cmd_node_provision(args)
                saved = core.load_config()
            self.assertTrue(ok)
            self.assertTrue(m_ssh.called)
            lou = saved["backends"]["lou"]
            self.assertEqual(lou["type"], "http")
            self.assertEqual(lou["engine"], "llama.cpp")
            self.assertEqual(lou["url"], "http://192.168.129.210:8080")
            self.assertEqual(lou["ssh_host"], "lou")


if __name__ == "__main__":
    unittest.main()
