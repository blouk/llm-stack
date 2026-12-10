"""Unit tests for core PID guard, fix SEARCH/REPLACE, model sync-ctx, and OpenCode config."""

import json
import os
import tempfile
import types
import unittest
from unittest import mock

import cli
from llm_stack import chat, core, fix, nodes, opencode


class TestCorePidGuard(unittest.TestCase):
    def test_pid_matches_expected_guards_against_reuse(self):
        self.assertTrue(core._pid_matches_expected(os.getpid(), "python"))
        self.assertFalse(core._pid_matches_expected(os.getpid(), "ollama"))
        self.assertFalse(core._pid_matches_expected(os.getpid(), "ssh"))

    def test_pid_matches_interpreter_flags_and_rejects_empty_cmdline(self):
        with mock.patch("builtins.open", mock.mock_open(read_data=b"python3\x00-u\x00/opt/llm-stack/router.py\x00")):
            self.assertTrue(core._pid_matches_expected(99999, "router.py"))
        with mock.patch("builtins.open", mock.mock_open(read_data=b"python3\x00-W\x00ignore\x00/opt/llm-stack/router.py\x00")):
            self.assertTrue(core._pid_matches_expected(99999, "router.py"))
        with mock.patch("builtins.open", mock.mock_open(read_data=b"python3\x00-c\x00print('router.py')\x00")):
            self.assertFalse(core._pid_matches_expected(99999, "router.py"))
        with mock.patch("builtins.open", mock.mock_open(read_data=b"")):
            self.assertFalse(core._pid_matches_expected(99999, "router.py"))
        with mock.patch("builtins.open", mock.mock_open(read_data="123 (ssh) Z 1 1 1\n")):
            self.assertTrue(core._is_zombie_pid(123))

    def test_wait_http_aborts_on_exited_proc_and_router_is_up_checks_stats_first(self):
        dead_proc = types.SimpleNamespace(poll=lambda: 255)
        with mock.patch.object(core, "http_is_up") as m_up:
            self.assertFalse(core.wait_http("http://127.0.0.1:11436/api/version", max_tries=10, interval=1.0, proc=dead_proc))
            self.assertEqual(m_up.call_count, 0)

        called = []
        def fake_up(url, timeout=1.5):
            called.append(url)
            return url.endswith("/stats")

        with mock.patch.object(core, "http_is_up", side_effect=fake_up):
            self.assertTrue(core.router_is_up("http://127.0.0.1:11400"))
        self.assertEqual(called, ["http://127.0.0.1:11400/stats"])

    def test_stop_pidfile_does_not_kill_unrelated_process(self):
        with tempfile.TemporaryDirectory() as td:
            orig_run = core.RUN_DIR
            core.RUN_DIR = td
            try:
                pidf = os.path.join(td, "ollama-local.pid")
                with open(pidf, "w", encoding="utf-8") as f:
                    f.write(str(os.getpid()))
                stopped = core.stop_pidfile("local", "ollama-local.pid")
                self.assertFalse(stopped)
                self.assertFalse(os.path.exists(pidf))
            finally:
                core.RUN_DIR = orig_run


class TestFixWorkflow(unittest.TestCase):
    def test_search_replace_exact_and_empty_replace(self):
        original = "a = 1\nb = 2\nc = 3\n"
        reply = "<<<<<<< SEARCH\nb = 2\n=======\nb = 20\n>>>>>>> REPLACE\n"
        blocks = fix._parse_search_replace_blocks(reply)
        self.assertEqual(len(blocks), 1)
        updated, applied, skipped = fix._apply_search_replace_blocks(original, blocks)
        self.assertEqual(applied, 1)
        self.assertEqual(skipped, 0)
        self.assertEqual(updated, "a = 1\nb = 20\nc = 3\n")

        del_reply = "<<<<<<< SEARCH\nb = 2\n=======\n>>>>>>> REPLACE\n"
        del_blocks = fix._parse_search_replace_blocks(del_reply)
        self.assertEqual(len(del_blocks), 1)
        self.assertEqual(del_blocks[0][1], "")
        deleted, d_app, d_skip = fix._apply_search_replace_blocks(original, del_blocks)
        self.assertEqual((d_app, d_skip), (1, 0))
        self.assertEqual(deleted, "a = 1\nc = 3\n")

    def test_search_replace_rejects_ambiguous_and_bad_relative_indent(self):
        dup = "def f():\n    return None\n\ndef g():\n    return None\n"
        updated, applied, skipped = fix._apply_search_replace_blocks(dup, [("    return None", "    return 1")])
        self.assertEqual((applied, skipped), (0, 1))
        self.assertEqual(updated, dup)

        # Tier 3: uniform indent shift succeeds
        nested = "def f():\n    if True:\n        x = 1\n        y = 2\n"
        out, applied, skipped = fix._apply_search_replace_blocks(
            nested, [("if True:\n    x = 1\n    y = 2", "if True:\n    x = 10\n    y = 2")]
        )
        self.assertEqual((applied, skipped), (1, 0))
        self.assertIn("        x = 10\n", out)

        # Tier 3: mismatched relative nesting is rejected instead of corrupting Python indentation
        bad_nest = "def f():\n    if cond:\n        x = 1\n    y = 2\n"
        out2, applied2, skipped2 = fix._apply_search_replace_blocks(
            bad_nest, [("if cond:\n    x = 1\n    y = 2", "if cond:\n    x = 9\n    y = 2")]
        )
        self.assertEqual((applied2, skipped2), (0, 1))
        self.assertEqual(out2, bad_nest)

        # Tier 3: mixed tab/space dedent is rejected instead of silently corrupting indentation
        orig_spaces = "def f():\n        x = 1\n        y = 2\n"
        out3, applied3, skipped3 = fix._apply_search_replace_blocks(
            orig_spaces, [("    x = 1\n    y = 2", "\tx = 1\n    y = 3")]
        )
        self.assertEqual((applied3, skipped3), (0, 1))
        self.assertEqual(out3, orig_spaces)

    def test_extract_file_guidance_handles_review_py_heading_and_prose(self):
        report = (
            "#### CRITICAL\n"
            "### llm_stack/review.py\n"
            "- Line 42: Worker loop bug\n"
            "### router.py\n"
            "Line 99 leaks a socket on error.\n"
        )
        rev_txt, rev_cnt = fix._extract_file_guidance(report, "llm_stack/review.py", "review.py")
        self.assertEqual(rev_cnt, 1)
        self.assertIn("Worker loop bug", rev_txt)
        rtr_txt, rtr_cnt = fix._extract_file_guidance(report, "router.py", "router.py")
        self.assertEqual(rtr_cnt, 1)
        self.assertIn("leaks a socket", rtr_txt)

    def test_cmd_fix_skips_non_utf8_preserves_mode_and_fails_over(self):
        import stat
        with tempfile.TemporaryDirectory() as td:
            latin1_path = os.path.join(td, "latin.py")
            with open(latin1_path, "wb") as f:
                f.write(b"# caf\xe9\nx = 1\n")
            script_path = os.path.join(td, "tool.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            os.chmod(script_path, 0o755)

            called_models = []

            def fake_post(url, payload, timeout=420.0):
                called_models.append(payload["model"])
                if payload["model"] == "lou-deep":
                    raise RuntimeError("lou offline")
                return (
                    {
                        "message": {"content": "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"},
                        "eval_count": 10,
                        "eval_duration": 10**8,
                    },
                    "local",
                    "qwen3:8b",
                )

            cfg = {
                "router_host": "127.0.0.1",
                "router_port": 11400,
                "default_backend": "local",
                "orchestration_mode": "offload",
                "backends": {
                    "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                    "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
                },
            }
            fake_revs = [
                {"node": "local", "target": "chat-general", "model": "qwen3:8b", "ctx": 16384},
                {"node": "lou", "target": "lou-deep", "model": "qwen3-coder:30b", "ctx": 16384},
            ]
            args = types.SimpleNamespace(
                files=[latin1_path, script_path], from_file=None, instruction="Change x to 2", role=None,
                deep=False, ext=None, max_chars=40000, max_tokens=None,
                dry_run=False, patch=None, yes=True, force=False, raw=False,
            )
            with mock.patch.object(fix, "load_config", return_value=cfg), \
                 mock.patch.object(fix, "http_is_up", return_value=True), \
                 mock.patch.object(fix, "_discover_reviewers", return_value=fake_revs), \
                 mock.patch.object(fix, "http_post_json", side_effect=fake_post):
                fix.cmd_fix(args)

            # Non-UTF-8 file left untouched; executable script updated atomically with 0755 preserved after failover
            with open(latin1_path, "rb") as f:
                self.assertEqual(f.read(), b"# caf\xe9\nx = 1\n")
            with open(script_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "x = 2\n")
            self.assertEqual(stat.S_IMODE(os.stat(script_path).st_mode), 0o755)
            self.assertEqual(called_models, ["lou-deep", "chat-general"])

    def test_parse_review_report_handles_git_targets_and_no_stack_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            sample = os.path.join(td, "app.py")
            with open(sample, "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            rep = os.path.join(td, "report.md")
            with open(rep, "w", encoding="utf-8") as f:
                f.write(
                    f"# Review base: {td}\n"
                    "# Review targets: git commit HEAD\n"
                    "# Review files: app.py\n\n"
                    "- **app.py** (Line 1): bug\n"
                )
            is_rep, base_dir, targets = fix._parse_review_report(rep)
            self.assertTrue(is_rep)
            self.assertEqual(base_dir, td)
            self.assertEqual(targets, ["app.py"])

            # Missing file must NOT fall back silently to STACK_DIR/cli.py
            orig_cwd = os.getcwd()
            os.chdir(td)
            try:
                with self.assertRaises(SystemExit):
                    fix._resolve_fix_files(["cli.py"])
            finally:
                os.chdir(orig_cwd)

    def test_cmd_fix_skips_clean_single_file_review(self):
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
            tf.write(
                f"# Review base: {os.getcwd()}\n"
                "# Review targets: router.py\n\n"
                "No concrete bugs were found.\n"
            )
            rep_path = tf.name
        try:
            args = types.SimpleNamespace(
                files=[], from_file=rep_path, instruction="", role="code-fast",
                deep=False, ext=None, max_chars=40000, max_tokens=None,
                dry_run=True, patch=None, yes=False, force=False,
            )
            with mock.patch.object(fix, "http_is_up", return_value=True), \
                 mock.patch.object(fix, "http_post_json") as m_post:
                fix.cmd_fix(args)
                self.assertEqual(m_post.call_count, 0)
        finally:
            os.remove(rep_path)


class TestModelsAndOpenCode(unittest.TestCase):
    def test_baked_ctx_model_name(self):
        self.assertEqual(nodes._baked_ctx_model_name("qwen2.5-coder:14b", 16384), "qwen2.5-coder:14b-16k")
        self.assertEqual(nodes._baked_ctx_model_name("glm-4.7-flash:latest", 16384), "glm-4.7-flash:16k")
        self.assertEqual(nodes._baked_ctx_model_name("glm-4.7-flash:16k", 8192), "glm-4.7-flash:8k")
        self.assertEqual(nodes._baked_ctx_model_name("qwen3:8b-8k", 16384), "qwen3:8b-16k")
        self.assertEqual(
            nodes._baked_ctx_model_name("registry.local:5000/org/model:7b", 16384),
            "registry.local:5000/org/model:7b-16k",
        )
        self.assertEqual(nodes._parse_baked_num_ctx({"parameters": "num_ctx 16384\n"}), 16384)
        self.assertIsNone(nodes._parse_baked_num_ctx({"parameters": ""}))

    def test_node_role_pool_crud_validation_and_pruning(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            initial = {
                "router_host": "127.0.0.1",
                "router_port": 11400,
                "default_backend": "local",
                "backends": {
                    "local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"},
                    "gpu2": {"type": "ssh", "enabled": True, "ssh_host": "gpu2", "local_port": 11435, "url": "http://127.0.0.1:11435"},
                },
                "roles": {
                    "code-fast": {"backend": "local", "model": "qwen2.5-coder:7b"},
                    "gpu2-coder": {"backend": "gpu2", "model": "qwen2.5-coder:7b"},
                },
                "pools": {
                    "auto-code": {"strategy": "fastest", "targets": ["code-fast", "gpu2-coder", "gpu2/qwen3:8b"]},
                },
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(initial, f)

            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "stop_backend"):
                # Reject SSH host starting with '-'
                bad_node = types.SimpleNamespace(
                    name="evil", ssh="-oProxyCommand=id", ssh_port=None, remote_port=11434,
                    local_port=None, url=None, desc="", replace=False, connect=False, auto=False,
                )
                with self.assertRaises(SystemExit):
                    nodes.cmd_node_add(bad_node)

                # Reject role name colliding with existing pool
                bad_role = types.SimpleNamespace(role="auto-code", node="local", model="qwen3:8b", ctx=8192, desc="")
                with self.assertRaises(SystemExit):
                    nodes.cmd_role_add(bad_role)

                # Removing node prunes both deleted roles and <node>/<model> targets from pools
                nodes.cmd_node_remove(types.SimpleNamespace(name="gpu2", keep_roles=False, force=False))
                updated = core.load_config()
                self.assertNotIn("gpu2", updated["backends"])
                self.assertNotIn("gpu2-coder", updated["roles"])
                self.assertEqual(updated["pools"]["auto-code"]["targets"], ["code-fast"])

                # Removing role prunes it from pools too
                nodes.cmd_role_remove(types.SimpleNamespace(role="code-fast"))
                updated2 = core.load_config()
                self.assertEqual(updated2["pools"]["auto-code"]["targets"], [])

    def test_build_ssh_tunnel_cmd_uses_end_of_options_and_rejects_leading_dash(self):
        cmd, _, _ = core.build_ssh_tunnel_cmd({"ssh_host": "gpu2", "local_port": 11435, "remote_port": 11434})
        self.assertEqual(cmd[-2:], ["--", "gpu2"])
        with self.assertRaises(ValueError):
            core.build_ssh_tunnel_cmd({"ssh_host": "-oProxyCommand=sh", "local_port": 11435})

    def test_opencode_default_permissions_and_agents(self):
        perms = opencode._default_opencode_permissions()
        self.assertEqual(perms["edit"], "ask")
        self.assertEqual(perms["bash"]["git push*"], "deny")
        self.assertEqual(perms["bash"]["llm-stack stats*"], "allow")
        agents = opencode._render_opencode_agents("auto-architect", "auto-code", primary_review="auto-agent")
        self.assertIn("mode: primary", agents["review.md"])
        self.assertIn("edit: deny", agents["review.md"])
        self.assertIn("bash: deny", agents["review.md"])
        self.assertIn("edit: deny", agents["llm-reviewer.md"])
        self.assertIn("bash: deny", agents["llm-reviewer.md"])
        self.assertIn("edit: deny", agents["llm-architect.md"])
        self.assertIn("bash: deny", agents["llm-architect.md"])
        self.assertIn('"git push*": deny', agents["llm-coder.md"])
        cmds = opencode._render_opencode_commands()
        self.assertIn("review.md", cmds)
        self.assertIn("stack.md", cmds)
        self.assertTrue(opencode._is_cloud_model("anthropic/claude-sonnet-4"))
        self.assertFalse(opencode._is_cloud_model("llm-stack/auto-agent"))

    def test_zero_role_ask_resolution(self):
        cfg = {
            "backends": {"local": {}, "gpu2": {}},
            "roles": {"code-fast": {}},
            "pools": {"auto-agent": {}, "auto-code": {}},
        }
        self.assertEqual(chat.resolve_ask_args(cfg, ["explain", "this"]), ("auto-agent", "explain this"))
        self.assertEqual(chat.resolve_ask_args(cfg, ["code-fast", "write", "tests"]), ("code-fast", "write tests"))
        self.assertEqual(chat.resolve_ask_args(cfg, ["gpu2/qwen3:4b", "hi"]), ("gpu2/qwen3:4b", "hi"))
        # Single target token with piped stdin routes to that target
        self.assertEqual(chat.resolve_ask_args(cfg, ["auto-code"], has_stdin=True), ("auto-code", ""))
        self.assertEqual(chat.resolve_ask_args(cfg, ["auto-code"], has_stdin=False), ("auto-agent", "auto-code"))
        # Delegate picks configured pools dynamically instead of missing hardcoded roles
        self.assertEqual(chat._pick_delegate_target(cfg, ("auto-architect", "architect-14b")), "auto-agent")
        self.assertEqual(chat._pick_delegate_target(cfg, ("auto-code", "code-fast")), "auto-code")

    def test_opencode_preserves_custom_permissions_and_strips_provider_prefix(self):
        cfg = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "backends": {"local": {"url": "http://127.0.0.1:11434", "enabled": True}},
            "roles": {"chat-general": {"backend": "local", "model": "qwen3:8b", "options": {"num_ctx": 16384}}},
            "pools": {"auto": {"strategy": "smart", "targets": ["chat-general"]}},
        }
        with tempfile.TemporaryDirectory() as td:
            oc_path = os.path.join(td, "opencode.json")
            with open(oc_path, "w", encoding="utf-8") as f:
                json.dump({"permission": {"bash": {"*": "deny"}}}, f)
            args = types.SimpleNamespace(
                config_dir=td, model="llm-stack/auto", small_model=None, plan_model=None,
                keep_default_model=False, hybrid=False, local_primary=True,
                no_agents=True, no_commands=True, no_skill=True,
                no_permissions=False, reset_permissions=False, no_reload=True, dry_run=False,
            )
            with mock.patch.object(opencode, "load_config", return_value=cfg):
                opencode.cmd_opencode_init(args)
            with open(oc_path, encoding="utf-8") as f:
                oc = json.load(f)
            self.assertEqual(oc["model"], "llm-stack/auto")
            # Custom user bash permissions must NOT be mutated
            self.assertEqual(oc["permission"]["bash"], {"*": "deny"})
            self.assertTrue(os.path.exists(oc_path + ".orig.bak"))

    def test_cli_parser_has_all_subcommands(self):
        parser = cli.build_parser()
        args = parser.parse_args(["review", "--fast", "--synth-role", "nwi-glm", "--no-static"])
        self.assertTrue(args.fast)
        self.assertEqual(args.synth_role, "nwi-glm")
        self.assertTrue(args.no_static)
        args_ask = parser.parse_args(["ask", "explain", "this"])
        self.assertEqual(args_ask.prompt, ["explain", "this"])
        args_auto = parser.parse_args(["auto", "--apply", "--bench"])
        self.assertTrue(args_auto.apply)
        self.assertTrue(args_auto.bench)
        args_sync = parser.parse_args(["sync", "--auto", "--dry-run", "--hybrid"])
        self.assertTrue(args_sync.auto)
        self.assertTrue(args_sync.dry_run)
        self.assertTrue(args_sync.hybrid)
        args_stats = parser.parse_args(["stats", "--json", "-n", "10"])
        self.assertTrue(args_stats.json)
        self.assertEqual(args_stats.limit, 10)
        args_mod = parser.parse_args(["model", "sync-ctx", "--dry-run", "--update-config"])
        self.assertEqual(args_mod.model_cmd, "sync-ctx")
        self.assertTrue(args_mod.dry_run)
        self.assertTrue(args_mod.update_config)
        args_doc = parser.parse_args(["doctor"])
        self.assertEqual(args_doc.cmd, "doctor")
        args_pool = parser.parse_args(["pool", "add", "auto", "chat-general", "--strategy", "smart"])
        self.assertEqual(args_pool.strategy, "smart")
        args_mode = parser.parse_args(["mode", "offload"])
        self.assertEqual(args_mode.cmd, "mode")
        self.assertEqual(args_mode.orchestration_mode, "offload")

    def test_parent_child_helpers_and_mode_command(self):
        legacy_cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"},
                "gpu2": {"type": "ssh", "enabled": True, "url": "http://127.0.0.1:11435"},
            },
        }
        self.assertEqual(core.get_parent_backend(legacy_cfg), "local")
        self.assertEqual(core.get_node_role(legacy_cfg, "local"), "parent")
        self.assertEqual(core.get_node_role(legacy_cfg, "gpu2"), "child")
        self.assertEqual(core.get_orchestration_mode(legacy_cfg), "parent-first")

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(legacy_cfg, f)
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "CONFIG_PATH", cfg_path):
                nodes.cmd_mode("offload")
                self.assertEqual(core.get_orchestration_mode(core.load_config()), "offload")
                nodes.cmd_mode("parent-first")
                self.assertEqual(core.get_orchestration_mode(core.load_config()), "parent-first")
                # Newly added node gets node_role='child'
                add_args = types.SimpleNamespace(
                    name="worker3", ssh=None, ssh_port=None, remote_port=11434, local_port=None,
                    url="http://192.168.1.99:11434", desc="", replace=False, connect=False, auto=False,
                )
                with mock.patch.object(nodes, "router_is_up", return_value=False):
                    nodes.cmd_node_add(add_args)
                saved = core.load_config()
                self.assertEqual(saved["backends"]["worker3"]["node_role"], "child")

                # Force-removing parent promotes remaining backend to node_role='parent' (no split-brain)
                with mock.patch.object(nodes, "stop_backend"):
                    nodes.cmd_node_remove(types.SimpleNamespace(name="local", keep_roles=False, force=True))
                after_rm = core.load_config()
                new_parent = core.get_parent_backend(after_rm)
                self.assertEqual(core.get_node_role(after_rm, new_parent), "parent")

    def test_cmd_model_sync_ctx_reuses_existing_and_checks_api_error(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            cfg = {
                "backends": {"local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"}},
                "roles": {
                    "reuse-role": {"backend": "local", "model": "qwen3:8b", "options": {"num_ctx": 16384}},
                    "err-role": {"backend": "local", "model": "bad:7b", "options": {"num_ctx": 16384}},
                },
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)

            create_calls = []

            def fake_post(url, payload, timeout=5.0):
                if url.endswith("/api/show"):
                    if payload["name"] == "qwen3:8b-16k":
                        return {"parameters": "num_ctx 16384\n"}, "local", payload["name"]
                    if payload["name"] in ("qwen3:8b", "bad:7b"):
                        return {"parameters": ""}, "local", payload["name"]
                    raise RuntimeError("404 not found")
                create_calls.append(payload["model"])
                return {"error": "invalid modelfile"}, "local", payload["model"]

            args = types.SimpleNamespace(role=None, update_config=True, dry_run=False)
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "http_post_json", side_effect=fake_post):
                nodes.cmd_model_sync_ctx(args)
                saved = core.load_config()
            # reuse-role reused existing qwen3:8b-16k without calling /api/create
            self.assertEqual(saved["roles"]["reuse-role"]["model"], "qwen3:8b-16k")
            # err-role called /api/create, saw {"error": ...}, and did NOT overwrite config
            self.assertEqual(create_calls, ["bad:7b-16k"])
            self.assertEqual(saved["roles"]["err-role"]["model"], "bad:7b")

    def test_stream_chat_raises_on_ndjson_error_and_warmup_respects_offload(self):
        class _FakeResp:
            headers = {"X-LLM-Backend": "local", "X-LLM-Model": "m:7b"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter([b'{"error": "model OOM"}\n'])

        cfg_off = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "default_backend": "local",
            "orchestration_mode": "offload",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
            },
            "roles": {
                "chat-general": {"backend": "local", "model": "qwen3:8b"},
                "lou-deep": {"backend": "lou", "model": "qwen3-coder:30b"},
            },
            "pools": {"auto": {"strategy": "smart", "targets": ["chat-general", "lou-deep"]}},
        }
        with mock.patch.object(chat, "_urlopen", return_value=_FakeResp()):
            with self.assertRaises(RuntimeError) as ctx:
                chat.stream_chat(cfg_off, "chat-general", [{"role": "user", "content": "hi"}])
            self.assertIn("model OOM", str(ctx.exception))

        warmed = []

        def fake_warm_post(url, payload, timeout=180.0):
            warmed.append(payload["model"])
            return {}, "lou", "qwen3-coder:30b"

        with mock.patch.object(chat, "load_config", return_value=cfg_off), \
             mock.patch.object(chat, "router_is_up", return_value=True), \
             mock.patch.object(chat, "http_post_json", side_effect=fake_warm_post):
            chat.cmd_warmup([])
        self.assertEqual(warmed, ["lou-deep"])

    def test_cmd_model_sync_ctx_rebakes_when_num_batch_is_missing(self):
        cfg = {
            "backends": {"lou": {"type": "ssh", "enabled": True, "url": "http://127.0.0.1:11435"}},
            "roles": {
                "lou-coder": {
                    "backend": "lou",
                    "model": "qwen2.5-coder:7b-8k",
                    "options": {"num_ctx": 8192, "num_batch": 128},
                }
            },
        }
        created_payloads = []

        def fake_post(url, payload, timeout=5.0):
            if url.endswith("/api/show"):
                # Existing model only baked num_ctx 8192, missing num_batch 128!
                return {"parameters": "num_ctx 8192\n"}, "lou", payload["name"]
            if url.endswith("/api/create"):
                created_payloads.append(payload)
                return {"status": "success"}, "lou", payload["model"]
            raise AssertionError(f"Unexpected URL {url}")

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(nodes, "http_post_json", side_effect=fake_post):
                nodes.cmd_model_sync_ctx(types.SimpleNamespace(role="lou-coder", update_config=True, dry_run=False))
        self.assertEqual(len(created_payloads), 1)
        self.assertEqual(created_payloads[0]["parameters"], {"num_ctx": 8192, "num_batch": 128})

    def test_cmd_fix_windows_oversized_file_around_cited_lines(self):
        src_lines = [f"def helper_{i}():\n    return {i}\n" for i in range(1, 401)]
        original = "".join(src_lines)
        seen_prompts = []

        def fake_post(url, payload, timeout=420.0):
            user_msg = payload["messages"][1]["content"]
            seen_prompts.append(user_msg)
            reply = (
                "<<<<<<< SEARCH\n"
                "def helper_250():\n"
                "    return 250\n"
                "=======\n"
                "def helper_250():\n"
                "    return 250000\n"
                ">>>>>>> REPLACE"
            )
            return {"message": {"content": reply}, "eval_count": 25, "eval_duration": 10**8}, "local", "m"

        with tempfile.TemporaryDirectory() as td:
            big_py = os.path.join(td, "huge_mod.py")
            rep_md = os.path.join(td, "review.md")
            with open(big_py, "w", encoding="utf-8") as f:
                f.write(original)
            with open(rep_md, "w", encoding="utf-8") as f:
                f.write(
                    f"# Review base: {td}\n# Review targets: huge_mod.py\n\n"
                    "#### IMPORTANT\n- **huge_mod.py** (Line 500): [IMPORTANT] wrong return value in helper_250 — return 250000.\n"
                )
            args = types.SimpleNamespace(
                files=[rep_md], from_file=None, instruction="", role="code-fast",
                deep=False, ext=None, max_chars=3500, max_tokens=None,
                dry_run=False, patch=None, yes=True, force=False, raw=False,
            )
            cfg = {"roles": {"code-fast": {"backend": "local", "model": "m", "options": {"num_ctx": 16384}}}}
            with mock.patch.object(fix, "load_config", return_value=cfg), \
                 mock.patch.object(fix, "http_is_up", return_value=True), \
                 mock.patch.object(fix, "http_post_json", side_effect=fake_post):
                fix.cmd_fix(args)

            with open(big_py, "r", encoding="utf-8") as f:
                updated = f.read()
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("[OMITTED UNCHANGED LINES", seen_prompts[0])
        self.assertLess(len(seen_prompts[0]), len(original))
        self.assertIn("return 250000", updated)
        self.assertIn("def helper_1():", updated)
        self.assertIn("def helper_400():", updated)

    def test_single_supervisor_ssh_default_and_log_rotation(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_STACK_USE_AUTOSSH", None)
            cmd, _, lbl = core.build_ssh_tunnel_cmd({"ssh_host": "lou", "local_port": 11435})
            self.assertEqual(cmd[0], "ssh")
            self.assertEqual(lbl, "SSH")

        with tempfile.TemporaryDirectory() as td:
            log_p = os.path.join(td, "router.log")
            with open(log_p, "wb") as f:
                f.write(b"x" * 2048)
            self.assertTrue(core.rotate_log_if_needed(log_p, max_bytes=1024))
            self.assertFalse(os.path.exists(log_p))
            self.assertTrue(os.path.isfile(f"{log_p}.1"))


if __name__ == "__main__":
    unittest.main()
