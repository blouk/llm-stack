"""Unit tests for autonomous model upgrades (llm_stack.upgrade) and dynamic OpenCode launch/prepare."""

import json
import os
import tempfile
import time
import unittest
from unittest import mock

import cli
from llm_stack import core, opencode, upgrade


class TestAutonomousModelUpgrade(unittest.TestCase):
    def test_hardware_fit_and_upgrade_planning_with_disk_and_cooldown_guards(self):
        cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
            },
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b-16k", "size_gb": 5.2, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "quant_quality": 2},
                ],
            },
            "lou": {
                "hw": {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"},
                "models": [
                    {"name": "qwen2.5-coder:14b-16k", "size_gb": 9.0, "params_b": 14.8, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "quant_quality": 2},
                ],
            },
        }
        catalog = [
            # Newer stronger 8B fitting comfortably in 8 GB VRAM (5.4 <= 6.2)
            {"name": "qwen4:8b", "params_b": 8.2, "size_gb": 5.4, "is_coder": False, "is_moe": False, "has_tools": True, "quant_quality": 2, "tiers": ("agent", "coder")},
            # Oversized 12B model that would spill 8 GB VRAM -> must NOT be recommended for local
            {"name": "qwen4:12b", "params_b": 12.0, "size_gb": 7.4, "is_coder": False, "is_moe": False, "has_tools": True, "quant_quality": 2, "tiers": ("agent",)},
            # 30B MoE Q4_K_M for lou (32 GB RAM -> 18.6 <= 24.0)
            {"name": "qwen3-coder:30b", "params_b": 30.5, "size_gb": 18.6, "is_coder": True, "is_moe": True, "has_tools": True, "quant_quality": 2, "tiers": ("deep",)},
            # Ultra-low quant IQ3_XXS must lose to Q4_K_M
            {"name": "qwen4:35b-a3b-iq3_xxs", "params_b": 35.0, "size_gb": 14.5, "is_coder": False, "is_moe": True, "has_tools": True, "quant_quality": 0, "tiers": ("deep",)},
        ]

        # 1. Plenty of free disk on local (40 GB), tight disk on lou (25 GB -> 25 - 18.6 = 6.4 < 15 GB guard)
        plans = upgrade.plan_node_upgrades(
            cfg,
            reports,
            catalog,
            disk_free_by_node={"local": 40.0, "lou": 25.0},
            min_free_disk_gb=15.0,
        )
        by_node = {p["node"]: p for p in plans}
        self.assertIn("local", by_node)
        self.assertEqual(by_node["local"]["candidate"], "qwen4:8b")
        self.assertNotIn("lou", by_node)

        # 2. With 50 GB free on lou, lou picks Q4_K_M qwen3-coder:30b (not IQ3_XXS)
        plans2 = upgrade.plan_node_upgrades(
            cfg,
            reports,
            catalog,
            disk_free_by_node={"local": 40.0, "lou": 50.0},
            min_free_disk_gb=15.0,
        )
        by_node2 = {p["node"]: p for p in plans2}
        self.assertEqual(by_node2["lou"]["candidate"], "qwen3-coder:30b")

        # 3. Failed-candidate cooldown skips local:qwen4:8b
        state_failed = {"failed": {"local:qwen4:8b": time.time() - 60}}
        plans3 = upgrade.plan_node_upgrades(
            cfg,
            reports,
            catalog,
            disk_free_by_node={"local": 40.0, "lou": 50.0},
            state_data=state_failed,
            min_free_disk_gb=15.0,
        )
        self.assertNotIn("local", {p["node"] for p in plans3})

    def test_live_catalog_and_registry_manifest_parsing(self):
        search_html = (
            '<a href="/library/qwen4">Qwen 4</a>'
            '<a href="/library/random-untrusted-finetune">Nope</a>'
            '<a href="/library/glm-5-flash">GLM 5</a>'
        )
        qwen4_tags_html = (
            '<a href="/library/qwen4:8b">8b</a><span>5.4GB</span>'
            '<a href="/library/qwen4:8b-fp16">fp16</a><span>16GB</span>'
            '<a href="/library/qwen4:8b-iq2_xs">iq2</a><span>2.9GB</span>'
            '<a href="/library/qwen4:30b-a3b">30b-a3b</a><span>18.2GB</span>'
        )
        glm5_tags_html = '<a href="/library/glm-5-flash:latest">latest</a><span>19.1GB</span>'

        def fake_get_text(url, timeout=4.0, headers=None):
            if "search" in url:
                return search_html
            if "/qwen4/tags" in url:
                return qwen4_tags_html
            if "/glm-5-flash/tags" in url:
                return glm5_tags_html
            if "registry.ollama.ai" in url:
                return json.dumps(
                    {
                        "layers": [
                            {"mediaType": "application/vnd.ollama.image.model", "size": 5 * (1024 ** 3), "digest": "sha256:abc123"},
                            {"mediaType": "application/vnd.ollama.image.template", "size": 1024, "digest": "sha256:def456"},
                        ]
                    }
                )
            raise RuntimeError("unexpected url")

        with mock.patch.object(upgrade, "_http_get_text", side_effect=fake_get_text):
            cands = upgrade.discover_live_ollama_candidates(timeout=2.0)
            manifest = upgrade.fetch_registry_manifest_info("qwen4:8b", timeout=2.0)

        names = {c["name"] for c in cands}
        self.assertIn("qwen4:8b", names)
        self.assertIn("qwen4:30b-a3b", names)
        self.assertIn("glm-5-flash:latest", names)
        self.assertNotIn("qwen4:8b-fp16", names)
        self.assertNotIn("qwen4:8b-iq2_xs", names)
        self.assertAlmostEqual(manifest["size_gb"], 5.0)
        self.assertEqual(manifest["digest"], "sha256:abc123")

    def test_smoke_test_gate_promotes_healthy_and_rolls_back_vram_spill(self):
        cfg = {"backends": {"local": {"url": "http://127.0.0.1:11434"}}}
        hw_8gb = {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"}
        plan = {"node": "local", "tier": "agent", "candidate": "qwen4:8b", "size_gb": 5.4, "hw": hw_8gb}

        def fake_post(url, payload, timeout=10.0):
            if url.endswith("/api/pull"):
                return {"status": "success"}, "local", payload["name"]
            if url.endswith("/api/show"):
                return {"details": {"quantization_level": "Q4_K_M", "family": "qwen4"}, "capabilities": ["tools"]}, "local", payload["name"]
            return {"message": {"content": "OK"}, "eval_count": 10, "eval_duration": 100_000_000}, "local", payload["model"]

        # 1. 100% GPU resident -> verified, no rollback
        deleted = []
        ok, rep = upgrade.install_and_verify_upgrade(
            cfg,
            plan,
            post_fn=fake_post,
            get_fn=lambda url, timeout=3.0: {"models": [{"name": "qwen4:8b", "size": 5_000_000_000, "size_vram": 5_000_000_000}]},
            delete_fn=lambda burl, m: deleted.append(m) or True,
        )
        self.assertTrue(ok)
        self.assertEqual(rep["gpu_pct"], 100.0)
        self.assertEqual(deleted, [])

        # 2. 55% GPU spill on 8 GB VRAM -> rejected AND rolled back (deleted)
        ok2, rep2 = upgrade.install_and_verify_upgrade(
            cfg,
            plan,
            post_fn=fake_post,
            get_fn=lambda url, timeout=3.0: {"models": [{"name": "qwen4:8b", "size": 6_000_000_000, "size_vram": 3_300_000_000}]},
            delete_fn=lambda burl, m: deleted.append(m) or True,
        )
        self.assertFalse(ok2)
        self.assertIn("VRAM spill", rep2["error"])
        self.assertEqual(deleted, ["qwen4:8b"])

    def test_background_auto_upgrade_respects_mode_and_ttl(self):
        with tempfile.TemporaryDirectory() as td:
            state_path = os.path.join(td, "upgrade-state.json")
            with mock.patch.object(upgrade, "UPGRADE_STATE_FILE", state_path), \
                 mock.patch.object(upgrade, "RUN_DIR", td), \
                 mock.patch.object(upgrade, "LOG_DIR", td), \
                 mock.patch.object(upgrade, "read_pidfile_alive", return_value=None), \
                 mock.patch.object(upgrade.subprocess, "Popen") as m_popen:
                fake_p = mock.MagicMock()
                fake_p.pid = 7777
                m_popen.return_value = fake_p

                # mode='off' never spawns
                self.assertFalse(upgrade.maybe_trigger_auto_upgrade({"auto_upgrade": "off"}, quiet=True))
                self.assertEqual(m_popen.call_count, 0)

                # mode='auto' with stale/empty state spawns --background --yes
                self.assertTrue(upgrade.maybe_trigger_auto_upgrade({"auto_upgrade": "auto", "auto_upgrade_interval_hours": 24}, quiet=True))
                self.assertEqual(m_popen.call_count, 1)
                spawned_cmd = m_popen.call_args[0][0]
                self.assertIn("upgrade", spawned_cmd)
                self.assertIn("--yes", spawned_cmd)
                self.assertIn("--background", spawned_cmd)

                # Recent check within TTL does not spawn again
                upgrade.save_upgrade_state({"last_check_ts": time.time(), "failed": {}, "pending": [], "history": []}, path=state_path)
                self.assertFalse(upgrade.maybe_trigger_auto_upgrade({"auto_upgrade": "auto", "auto_upgrade_interval_hours": 24}, quiet=True))
                self.assertEqual(m_popen.call_count, 1)


class TestDynamicOpenCodePrepare(unittest.TestCase):
    def test_prepare_dynamically_adapts_opencode_for_1_2_or_3_online_machines(self):
        base_cfg = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "default_backend": "local",
            "orchestration_mode": "parent-first",
            "auto_upgrade": "off",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
                "nwi-laptop": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11436"},
            },
            "roles": {},
            "pools": {},
        }
        rep_local = {
            "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
            "models": [
                {"name": "qwen3:8b-16k", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
            ],
        }
        rep_lou = {
            "hw": {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"},
            "models": [
                {"name": "qwen3-coder:30b-16k", "size_gb": 17.5, "params_b": 30.5, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                {"name": "qwen2.5-coder:7b-8k", "size_gb": 4.4, "params_b": 7.6, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
            ],
        }
        rep_nwi = {
            "hw": {"gpu": "HawkPoint2", "vram_gb": 1.0, "ram_gb": 29.5, "gpu_vendor": "amd"},
            "models": [
                {"name": "glm-4.7-flash:16k", "size_gb": 17.7, "params_b": 29.9, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
            ],
        }

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            oc_dir = os.path.join(td, "opencode")
            topo_path = os.path.join(td, "opencode-topology.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(base_cfg, f)

            def _run_prepare(online_reports):
                with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                     mock.patch.object(opencode, "TOPOLOGY_STATE_FILE", topo_path), \
                     mock.patch("llm_stack.lifecycle.ensure_router_running", return_value=True), \
                     mock.patch.object(opencode, "_reconnect_offline_backends"), \
                     mock.patch("llm_stack.probe.probe_cluster", return_value=online_reports), \
                     mock.patch("llm_stack.nodes.cmd_model_sync_ctx"), \
                     mock.patch.object(opencode, "_try_opencode_reload", return_value=False):
                    return opencode.prepare_opencode_for_available_machines(
                        config_dir=oc_dir, quiet=True, no_upgrade=True
                    )

            # 1. Only local online -> 16k everywhere, single-node config
            res1 = _run_prepare({"local": rep_local})
            self.assertTrue(res1["synced"])
            self.assertEqual(res1["online"], ["local"])
            with open(os.path.join(oc_dir, "opencode.json"), encoding="utf-8") as f:
                oc1 = json.load(f)
            self.assertEqual(oc1["provider"]["llm-stack"]["models"]["auto-code"]["limit"]["context"], 16384)
            self.assertIn("1/3 online: local", oc1["provider"]["llm-stack"]["name"])
            self.assertIn("[1/1 online: local]", oc1["provider"]["llm-stack"]["models"]["auto"]["name"])

            # 2. Same topology again -> fast no-op (synced=False)
            res1b = _run_prepare({"local": rep_local})
            self.assertFalse(res1b["synced"])

            # 3. local + lou online (nwi offline) -> lou becomes 30B deep worker automatically!
            res2 = _run_prepare({"local": rep_local, "lou": rep_lou})
            self.assertTrue(res2["synced"])
            with open(cfg_path, encoding="utf-8") as f:
                cfg2 = json.load(f)
            with open(os.path.join(oc_dir, "opencode.json"), encoding="utf-8") as f:
                oc2 = json.load(f)
            self.assertIn("lou-deep", cfg2["roles"])
            self.assertEqual(cfg2["roles"]["lou-deep"]["model"], "qwen3-coder:30b-16k")
            self.assertEqual(cfg2["pools"]["auto-architect"]["targets"][0], "lou-deep")
            self.assertIn("2/3 online: local, lou", oc2["provider"]["llm-stack"]["name"])
            self.assertIn("[2/2 online: local, lou]", oc2["provider"]["llm-stack"]["models"]["auto"]["name"])

            # 4. All 3 online -> lou shifts to 7B VRAM coder, nwi-laptop anchors 30B MoE deep!
            res3 = _run_prepare({"local": rep_local, "lou": rep_lou, "nwi-laptop": rep_nwi})
            self.assertTrue(res3["synced"])
            with open(cfg_path, encoding="utf-8") as f:
                cfg3 = json.load(f)
            with open(os.path.join(oc_dir, "opencode.json"), encoding="utf-8") as f:
                oc3 = json.load(f)
            self.assertIn("lou-coder", cfg3["roles"])
            self.assertNotIn("lou-deep", cfg3["roles"])
            self.assertEqual(cfg3["pools"]["auto-explore"]["targets"][0], "lou-coder")
            self.assertEqual(cfg3["pools"]["auto-architect"]["targets"][0], "nwi-laptop-deep")
            self.assertIn("3/3 online: local, lou, nwi-laptop", oc3["provider"]["llm-stack"]["name"])
            self.assertIn("[3/3 online: local, lou, nwi-laptop]", oc3["provider"]["llm-stack"]["models"]["auto"]["name"])

            # 5. Back to local-only -> auto-code context restores to 16384 (not capped by offline 8k lou!)
            res4 = _run_prepare({"local": rep_local})
            self.assertTrue(res4["synced"])
            with open(os.path.join(oc_dir, "opencode.json"), encoding="utf-8") as f:
                oc4 = json.load(f)
            self.assertEqual(oc4["provider"]["llm-stack"]["models"]["auto-code"]["limit"]["context"], 16384)

    def test_cli_parses_upgrade_and_opencode_prepare_launch(self):
        parser = cli.build_parser()
        a_upg = parser.parse_args(["upgrade", "--check", "--prune", "--min-free-gb", "20"])
        self.assertEqual(a_upg.cmd, "upgrade")
        self.assertTrue(a_upg.check)
        self.assertTrue(a_upg.prune)
        self.assertEqual(a_upg.min_free_gb, 20.0)

        a_prep = parser.parse_args(["opencode", "prepare", "--force", "--quiet"])
        self.assertEqual(a_prep.cmd, "opencode")
        self.assertEqual(a_prep.opencode_cmd, "prepare")
        self.assertTrue(a_prep.force)
        self.assertTrue(a_prep.quiet)

        a_launch = parser.parse_args(["opencode", "launch", "--", "."])
        self.assertEqual(a_launch.opencode_cmd, "launch")
        self.assertEqual(a_launch.opencode_args, ["--", "."])


if __name__ == "__main__":
    unittest.main()
