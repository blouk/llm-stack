"""Regression tests for security, concurrency, and edge-case hardening across llm-stack."""

import email.message
import io
import json
import os
import stat
import tempfile
import types
import unittest
from unittest import mock

import cli
from llm_stack import autoconfig, chat, doctor, fix, model_catalog, opencode, opencode_templates, patcher, probe, process, registry
from llm_stack.review import chunking, executor, synthesis
from llm_stack.router import monitors, proxy, routing, state, stream_relay


class TestProcessPidSafety(unittest.TestCase):
    def test_non_positive_pids_are_never_signaled(self):
        self.assertFalse(process.pid_alive(0))
        self.assertFalse(process.pid_alive(-1))
        self.assertFalse(process._pid_matches_expected(0, "ssh"))
        self.assertFalse(process._pid_matches_expected(-1, "ollama"))

        with tempfile.TemporaryDirectory() as td:
            for bad_pid in ("0", "-1", "-42"):
                pf = os.path.join(td, "tunnel-a.pid")
                with open(pf, "w", encoding="utf-8") as f:
                    f.write(bad_pid)
                self.assertIsNone(process.read_pidfile_alive(td, "tunnel-a.pid"))
                with mock.patch("os.kill") as kill_mock:
                    self.assertFalse(process.stop_pidfile(td, "a", "tunnel-a.pid"))
                    kill_mock.assert_not_called()
                self.assertFalse(os.path.exists(pf))


class TestRouterHardening(unittest.TestCase):
    def test_framing_rejects_te_cl_conflict_duplicate_cl_and_huge_trailers(self):
        h_both = email.message.Message()
        h_both["Transfer-Encoding"] = "chunked"
        h_both["Content-Length"] = "2"
        with self.assertRaises(ValueError):
            stream_relay.read_framed_request_body(io.BytesIO(b"{}"), h_both, 1024)

        h_dup = email.message.Message()
        h_dup["Content-Length"] = "2"
        h_dup["Content-Length"] = "10"
        with self.assertRaises(ValueError):
            stream_relay.read_framed_request_body(io.BytesIO(b"{}"), h_dup, 1024)

        h_chunked = email.message.Message()
        h_chunked["Transfer-Encoding"] = "chunked"
        trailers = b"0\r\n" + b"X-Trailer: val\r\n" * 70 + b"\r\n"
        with self.assertRaises(ValueError):
            stream_relay.read_framed_request_body(io.BytesIO(trailers), h_chunked, 1024)

    def test_sanitize_header_value_strips_crlf_and_non_ascii(self):
        self.assertEqual(proxy._sanitize_header_value("ok\r\nSet-Cookie: a=1"), "okSet-Cookie: a=1")
        self.assertEqual(proxy._sanitize_header_value("model-🚀"), "model-")

    def test_vram_warm_matches_baked_ctx_variant_and_poll_handles_null_models(self):
        st = state.RouterState()
        st.vram_loaded["local"] = {"qwen3:8b-16k"}
        st.vram_loaded["lou"] = set()
        cand_with_meta = [
            (
                ("local", "http://127.0.0.1:11434", "qwen3:8b", {"num_ctx": 16384}),
                {"num_ctx": 16384, "tier": "agent", "has_tools": True, "max_concurrency": 1, "vram_constrained": True, "node_role": "parent"},
            ),
            (
                ("lou", "http://127.0.0.1:11435", "qwen3:8b", {"num_ctx": 16384}),
                {"num_ctx": 16384, "tier": "agent", "has_tools": True, "max_concurrency": 1, "vram_constrained": True, "node_role": "child"},
            ),
        ]
        with st.state_lock:
            ordered, reasons, _ = routing.rank_pool_locked(
                "auto", "smart", cand_with_meta, {"intent": "general", "est_tokens": 100, "has_tools": False}, None, state=st
            )
        self.assertEqual(ordered[0][0], "local")
        self.assertIn("warm", reasons[("local", "qwen3:8b")])
        self.assertNotIn("swap-pen", reasons[("local", "qwen3:8b")])

        cfg = {"backends": {"local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"}}}
        st2 = state.RouterState()
        with mock.patch.object(monitors, "rt_attr", return_value=lambda *a, **kw: {"models": None}):
            monitors.poll_vram_once(cfg, state=st2)
        self.assertEqual(st2.vram_loaded["local"], set())


class TestInfraAndCatalogHardening(unittest.TestCase):
    def test_model_catalog_date_tags_ctx_suffix_and_sub_billion_params(self):
        self.assertEqual(model_catalog.base_model_key("qwen3:30b-a3b-2507"), "qwen3:30b-a3b-2507")
        self.assertEqual(model_catalog.base_model_key("deepseek-r1:8b-0528"), "deepseek-r1:8b-0528")
        self.assertEqual(model_catalog.base_model_key("qwen3:8b-ctx16k"), "qwen3:8b")
        self.assertEqual(model_catalog.base_model_key("qwen3:8b-16k"), "qwen3:8b")
        self.assertEqual(model_catalog.try_parse_param_size_b("135M", "smollm2:135m"), 0.135)
        self.assertEqual(model_catalog.try_parse_param_size_b("", "smollm2:360m"), 0.36)

    def test_multi_gpu_nvidia_probe_sums_vram(self):
        out = "RAM_KB=67108864\nNVIDIA=NVIDIA RTX 3060, 12288\nNVIDIA=NVIDIA RTX 3090, 24576\n"
        hw = probe.parse_hardware_probe(out)
        self.assertEqual(hw["gpu_vendor"], "nvidia")
        self.assertEqual(hw["vram_gb"], 36.0)
        self.assertIn("3090", hw["gpu"])
        self.assertIn("x2", hw["gpu"])

    def test_doctor_probe_env_returns_none_on_ssh_failure(self):
        fake_proc = types.SimpleNamespace(returncode=255, stdout="", stderr="Permission denied")
        with mock.patch("subprocess.run", return_value=fake_proc):
            res = doctor._probe_ollama_env({"type": "ssh", "ssh_host": "lou"})
        self.assertIsNone(res)

    def test_autoconfig_multi_model_fallback_and_intel_rank(self):
        reports = {
            "local": {
                "hw": {"gpu": "Intel Arc A770", "vram_gb": 16.0, "ram_gb": 32.0, "gpu_vendor": "intel"},
                "models": [
                    {"name": "deepseek-r1:8b", "params_b": 8.0, "size_gb": 5.0, "has_tools": False, "is_coder": False, "is_reasoner": True, "is_uncensored": False}
                ],
            }
        }
        cfg = {"backends": {"local": {"type": "local", "enabled": True, "node_role": "parent"}}}
        roles, pools, _, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=False)
        self.assertIn("local-main", roles)
        self.assertIn("auto", pools)
        intel_score = autoconfig._node_tier_score("a", {"type": "http"}, {"gpu_vendor": "intel", "vram_gb": 8.0, "ram_gb": 16.0}, [])
        cpu_score = autoconfig._node_tier_score("b", {"type": "http"}, {"gpu_vendor": "cpu", "vram_gb": 0.0, "ram_gb": 16.0}, [])
        self.assertGreater(intel_score, cpu_score)

    def test_node_add_replace_preserves_parent_role_and_stops_old_backend(self):
        cfg = {
            "default_backend": "local",
            "backends": {"local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"}},
        }
        args = types.SimpleNamespace(
            name="local", replace=True, ssh=None, url="http://127.0.0.1:11499",
            local_port=None, remote_port=11434, ssh_port=None, desc="Replaced", connect=False, auto=False,
        )
        from llm_stack import nodes
        with mock.patch.object(nodes, "load_config", return_value=cfg), \
             mock.patch.object(registry, "load_config", return_value=cfg), \
             mock.patch.object(registry, "save_config") as save_m, \
             mock.patch.object(nodes, "stop_backend") as stop_m, \
             mock.patch.object(nodes, "router_is_up", return_value=False):
            registry.cmd_node_add(args)
        stop_m.assert_called_once()
        save_m.assert_called_once()
        self.assertEqual(cfg["backends"]["local"]["node_role"], "parent")


class TestReviewAndFixHardening(unittest.TestCase):
    def test_fix_rejects_report_path_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            outside = os.path.join(td, "secret.txt")
            ws = os.path.join(td, "ws")
            os.makedirs(ws)
            with open(outside, "w", encoding="utf-8") as f:
                f.write("secret\n")
            sym = os.path.join(ws, "link.py")
            os.symlink(outside, sym)

            with self.assertRaises(SystemExit):
                fix._resolve_fix_files(["/etc/hosts"], from_report=True, allowed_roots=[ws])
            with self.assertRaises(SystemExit):
                fix._resolve_fix_files(["../secret.txt"], base_dir=ws, from_report=True, allowed_roots=[ws])
            with self.assertRaises(SystemExit):
                fix._resolve_fix_files([sym], from_report=False, allowed_roots=[ws])

    def test_patcher_fallback_and_tier2_ambiguity_and_report_merge(self):
        orig_small = "\n".join(f"x_{i} = {i}" for i in range(10)) + "\n"
        self.assertIsNone(patcher.extract_full_file_fallback("Here is a snippet:\n```python\nx_1 = 2\n```\n", orig_small))

        orig_with_ticks = "a = 1\nDOC = '''\n```\nhello\n```\n'''\nb = 2\n"
        reply_with_ticks = f"```python\n{orig_with_ticks.replace('b = 2', 'b = 3')}```"
        extracted = patcher.extract_full_file_fallback(reply_with_ticks, orig_with_ticks)
        self.assertIsNotNone(extracted)
        self.assertIn("b = 3", extracted)

        dup_src = "foo = 1  \nbar = 2\nfoo = 1\n"
        new_txt, count = patcher.match_and_replace_lines(dup_src, "foo = 1", "foo = 9")
        self.assertIsNone(new_txt)
        self.assertEqual(count, 2)

        with tempfile.TemporaryDirectory() as td:
            rep = os.path.join(td, "r.md")
            with open(rep, "w", encoding="utf-8") as f:
                f.write("# Review base: /tmp\n# Review targets: a.py\n# Review files: b.py, a.py\n")
            found, base_dir, targets = patcher.parse_review_report(rep)
            self.assertTrue(found)
            self.assertEqual(targets, ["a.py", "b.py"])

    def test_git_ref_option_injection_rejected(self):
        self.assertIsNone(chunking._try_resolve_git_target("--output=/tmp/pwn..HEAD"))

    def test_empty_synthesis_raises_runtime_error(self):
        cfg = {"router": {"host": "127.0.0.1", "port": 11400}}
        synth_rev = {"node": "local", "target": "code-fast", "model": "m", "ctx": 8192}
        with mock.patch("llm_stack.review.synthesis._rev_attr", return_value=lambda *a, **kw: ({"message": {"content": ""}}, "local", "m")):
            with self.assertRaises(RuntimeError):
                synthesis._synthesize_findings(cfg, synth_rev, ["### Finding\n- a.py (Line 1): bug"], "", stream_final=False)

    def test_ground_truth_caps_outlines_and_keeps_excerpts(self):
        items = [(f"mod_{i}.py", "\n".join(f"{ln:4d} | def fn_{i}_{ln}(): pass" for ln in range(1, 25))) for i in range(60)]
        findings = ["### Finding\n- **mod_0.py** (Line 10): [CRITICAL] real bug here"]
        gt = synthesis._build_ground_truth_context(items, findings, max_chars=2500)
        self.assertIn("=== VERBATIM EXCERPT: mod_0.py", gt)
        self.assertLessEqual(len(gt), 3200)

    def test_work_stealing_three_reviewers_same_node_no_deadlock(self):
        reviewers = [
            {"node": "local", "target": "r1", "model": "m1", "ctx": 8192},
            {"node": "local", "target": "r2", "model": "m2", "ctx": 8192},
            {"node": "local", "target": "r3", "model": "m3", "ctx": 8192},
        ]
        chunks = [{"label": "c0", "text": "x"}, {"label": "c1", "text": "y"}]
        args = types.SimpleNamespace(deep=False, max_tokens=None, think=False)

        def fake_run(rurl, rev, lens, sys_p, text, args, chunk_label, chunk_idx, cancel_event=None):
            if rev["target"] == "r1":
                raise RuntimeError("r1 failed")
            return {"node": rev["node"], "target": rev["target"], "model": rev["model"], "lens": lens, "chunk_idx": chunk_idx, "chunk_label": chunk_label, "content": "None.", "tokens": 5, "tps": 50.0, "wall": 0.01}

        with mock.patch.object(executor, "run_one_chunk", side_effect=fake_run):
            results, _ = executor.execute_work_stealing_chunks("http://127.0.0.1:11400", reviewers, [], chunks, "sys", args)
        self.assertEqual(len(results), 2)


class TestCliChatAndOpenCodeHardening(unittest.TestCase):
    def test_opencode_validates_plan_model_backup_perms_and_save_permission(self):
        perms = opencode_templates.default_opencode_permissions()
        self.assertEqual(perms["bash"].get("llm-stack review*--save*"), "ask")

        cfg = {
            "router": {"host": "127.0.0.1", "port": 11400},
            "backends": {"local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"}},
            "roles": {"chat-general": {"backend": "local", "model": "qwen3:8b", "options": None}},
            "pools": {},
        }
        with tempfile.TemporaryDirectory() as td:
            bad_args = types.SimpleNamespace(
                config_dir=td, model=None, small_model=None, plan_model="does-not-exist",
                keep_default_model=False, hybrid=False, local_primary=False,
                no_agents=True, no_commands=True, no_skill=True, no_permissions=False,
                reset_permissions=False, no_reload=True, dry_run=True,
            )
            with mock.patch.object(opencode, "load_config", return_value=cfg):
                with self.assertRaises(SystemExit) as cm:
                    opencode.cmd_opencode_init(bad_args)
                self.assertEqual(cm.exception.code, 1)

            oc_path = os.path.join(td, "opencode.json")
            with open(oc_path, "w", encoding="utf-8") as f:
                json.dump({"model": "anthropic/claude-sonnet-4", "agent": {"compaction": {"model": "llm-stack/chat-general"}}}, f)
            good_args = types.SimpleNamespace(
                config_dir=td, model=None, small_model=None, plan_model=None,
                keep_default_model=False, hybrid=True, local_primary=False,
                no_agents=True, no_commands=True, no_skill=True, no_permissions=False,
                reset_permissions=False, no_reload=True, dry_run=False,
            )
            with mock.patch.object(opencode, "load_config", return_value=cfg):
                opencode.cmd_opencode_init(good_args)
            bak_mode = stat.S_IMODE(os.stat(oc_path + ".bak").st_mode)
            self.assertEqual(bak_mode, 0o600)
            with open(oc_path, "r", encoding="utf-8") as f:
                written = json.load(f)
            self.assertNotIn("compaction", written.get("agent", {}))

    def test_chat_is_known_target_rejects_empty_model_and_truncated_stream_raises(self):
        cfg = {"backends": {"local": {}}, "roles": {}, "pools": {}}
        self.assertFalse(chat._is_known_target(cfg, "local/"))
        self.assertTrue(chat._is_known_target(cfg, "local/qwen3:8b"))

        class _FakeResp:
            headers = {"X-LLM-Backend": "local", "X-LLM-Model": "m"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter([b'{"message": {"content": "partial"}, "done": false}\n'])

        with mock.patch.object(chat, "_urlopen", return_value=_FakeResp()):
            with self.assertRaises(RuntimeError):
                chat.stream_chat({"router": {"host": "127.0.0.1", "port": 11400}}, "auto", [{"role": "user", "content": "hi"}])

    def test_cli_sync_accepts_no_reload_and_opencode_rejects_conflicting_flags(self):
        parser = cli.build_parser()
        ns = parser.parse_args(["sync", "--no-reload"])
        self.assertTrue(ns.no_reload)
        with self.assertRaises(SystemExit):
            parser.parse_args(["opencode", "init", "--hybrid", "--local-primary"])


if __name__ == "__main__":
    unittest.main()
