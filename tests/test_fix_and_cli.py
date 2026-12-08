"""Unit tests for core PID guard, fix SEARCH/REPLACE, model sync-ctx, and OpenCode config."""

import os
import tempfile
import types
import unittest
from unittest import mock

import cli
from llm_stack import core, fix, nodes, opencode


class TestCorePidGuard(unittest.TestCase):
    def test_pid_matches_expected_guards_against_reuse(self):
        self.assertTrue(core._pid_matches_expected(os.getpid(), "python"))
        self.assertFalse(core._pid_matches_expected(os.getpid(), "ollama"))
        self.assertFalse(core._pid_matches_expected(os.getpid(), "ssh"))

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
        self.assertEqual(nodes._baked_ctx_model_name("qwen3:8b-8k", 16384), "qwen3:8b-16k")
        self.assertEqual(nodes._parse_baked_num_ctx({"parameters": "num_ctx 16384\n"}), 16384)
        self.assertIsNone(nodes._parse_baked_num_ctx({"parameters": ""}))

    def test_opencode_default_permissions_and_agents(self):
        perms = opencode._default_opencode_permissions()
        self.assertEqual(perms["edit"], "ask")
        self.assertEqual(perms["bash"]["git push*"], "deny")
        agents = opencode._render_opencode_agents("auto-architect", "auto-code")
        self.assertIn("edit: deny", agents["llm-reviewer.md"])
        self.assertIn("bash: deny", agents["llm-reviewer.md"])
        self.assertIn("edit: deny", agents["llm-architect.md"])
        self.assertIn("bash: deny", agents["llm-architect.md"])
        self.assertIn('"git push*": deny', agents["llm-coder.md"])

    def test_cli_parser_has_all_subcommands(self):
        parser = cli.build_parser()
        args = parser.parse_args(["review", "--branch", "main", "--synth-role", "nwi-glm", "--no-static"])
        self.assertEqual(args.branch, "main")
        self.assertEqual(args.synth_role, "nwi-glm")
        self.assertTrue(args.no_static)
        args_stats = parser.parse_args(["stats", "--json", "-n", "10"])
        self.assertTrue(args_stats.json)
        self.assertEqual(args_stats.limit, 10)
        args_mod = parser.parse_args(["model", "sync-ctx", "--dry-run", "--update-config"])
        self.assertEqual(args_mod.model_cmd, "sync-ctx")
        self.assertTrue(args_mod.dry_run)
        self.assertTrue(args_mod.update_config)


if __name__ == "__main__":
    unittest.main()
