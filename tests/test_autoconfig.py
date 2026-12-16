"""Unit tests for hardware-aware auto-configuration (llm_stack.autoconfig)."""

import unittest

from unittest import mock

from llm_stack import autoconfig


class TestHardwareAutoConfig(unittest.TestCase):
    def test_parse_hardware_probe_nvidia(self):
        out = "RAM_KB=16777216\nNVIDIA=NVIDIA GeForce RTX 3060 Ti, 8192\n"
        hw = autoconfig.parse_hardware_probe(out)
        self.assertEqual(hw["gpu_vendor"], "nvidia")
        self.assertEqual(hw["gpu"], "NVIDIA GeForce RTX 3060 Ti")
        self.assertAlmostEqual(hw["vram_gb"], 8.0)
        self.assertAlmostEqual(hw["ram_gb"], 16.0)

    def test_parse_hardware_probe_amd_strips_pci_prefix(self):
        out = (
            "RAM_KB=16300000\n"
            "DRM_VRAM_B=6442450944\n"
            "PCI_GPU=0c:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 10\n"
        )
        hw = autoconfig.parse_hardware_probe(out)
        self.assertEqual(hw["gpu_vendor"], "amd")
        self.assertAlmostEqual(hw["vram_gb"], 6.0)
        self.assertTrue(hw["gpu"].startswith("Advanced Micro Devices"))

    def test_parse_hardware_probe_multi_drm_picks_max_and_intel_vendor(self):
        # iGPU card0 (512 MB) + dGPU card1 (8 GB) should pick 8 GB and prefer AMD over Intel PCI
        out_dual = (
            "RAM_KB=33554432\n"
            "DRM_VRAM_B=536870912\n"
            "DRM_VRAM_B=8589934592\n"
            "PCI_GPU=00:02.0 VGA compatible controller: Intel Corporation UHD Graphics\n"
            "PCI_GPU=01:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] RX 6600\n"
        )
        hw = autoconfig.parse_hardware_probe(out_dual)
        self.assertAlmostEqual(hw["vram_gb"], 8.0)
        self.assertEqual(hw["gpu_vendor"], "amd")
        self.assertIn("RX 6600", hw["gpu"])

        # Intel Arc discrete GPU with DRM_VRAM_B must report vendor 'intel', not 'amd'
        out_intel = (
            "RAM_KB=16777216\n"
            "DRM_VRAM_B=8589934592\n"
            "PCI_GPU=03:00.0 VGA compatible controller: Intel Corporation DG2 [Arc A750]\n"
        )
        hw_i = autoconfig.parse_hardware_probe(out_intel)
        self.assertEqual(hw_i["gpu_vendor"], "intel")
        self.assertAlmostEqual(hw_i["vram_gb"], 8.0)

    def test_probe_node_models_bench_sets_tps_only_on_probed_model(self):
        tags = {
            "models": [
                {"name": "qwen2.5-coder:7b", "size": 4_500_000_000},
                {"name": "glm-4.7-flash:latest", "size": 18_000_000_000},
            ]
        }

        def fake_post(url, payload, timeout=4.0):
            if url.endswith("/api/show"):
                return {"details": {}, "capabilities": ["tools"]}, "local", payload["name"]
            return {"eval_count": 12, "eval_duration": 200_000_000}, "local", payload["model"]

        with mock.patch.object(autoconfig, "http_get_json", return_value=tags), \
             mock.patch.object(autoconfig, "http_post_json", side_effect=fake_post):
            models = autoconfig.probe_node_models("http://127.0.0.1:11434", bench=True)
        by_name = {m["name"]: m for m in models}
        self.assertAlmostEqual(by_name["qwen2.5-coder:7b"]["tps"], 60.0)
        self.assertIsNone(by_name["glm-4.7-flash:latest"]["tps"])

    def test_recommend_options_scales_with_vram_and_ram(self):
        # 8 GB VRAM + 4.4 GB 7B -> comfortable 16k
        self.assertEqual(
            autoconfig.recommend_options({"vram_gb": 8.0, "ram_gb": 16.0}, {"size_gb": 4.4}),
            {"num_ctx": 16384},
        )
        # 6 GB VRAM + 4.4 GB 7B -> tight fit 8k + num_batch 128
        self.assertEqual(
            autoconfig.recommend_options({"vram_gb": 6.0, "ram_gb": 16.0}, {"size_gb": 4.4}),
            {"num_ctx": 8192, "num_batch": 128},
        )
        # 29 GB unified RAM + 17.7 GB MoE -> 16k
        self.assertEqual(
            autoconfig.recommend_options({"vram_gb": 1.0, "ram_gb": 29.5}, {"size_gb": 17.7}),
            {"num_ctx": 16384},
        )
        # 24 GB VRAM + 8.5 GB 14B -> 32k
        self.assertEqual(
            autoconfig.recommend_options({"vram_gb": 24.0, "ram_gb": 32.0}, {"size_gb": 8.5}),
            {"num_ctx": 32768},
        )

    def test_build_recommended_config_excludes_reasoners_and_8k_from_auto_agent(self):
        cfg = {
            "backends": {
                "local": {"type": "local", "enabled": True},
                "lou": {"type": "ssh", "enabled": True},
                "nwi": {"type": "ssh", "enabled": True},
            }
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 8.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b-16k", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen2.5-coder:7b", "size_gb": 4.4, "params_b": 7.6, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "deepseek-r1:8b", "size_gb": 4.9, "params_b": 8.2, "has_tools": False, "is_coder": False, "is_reasoner": True, "is_uncensored": False, "tps": None},
                ],
            },
            "lou": {
                "hw": {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 16.0, "gpu_vendor": "amd"},
                "models": [
                    {"name": "qwen2.5-coder:14b", "size_gb": 8.4, "params_b": 14.8, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen2.5-coder:7b", "size_gb": 4.4, "params_b": 7.6, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen3:4b-8k", "size_gb": 2.3, "params_b": 4.0, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "nwi": {
                "hw": {"gpu": "HawkPoint2", "vram_gb": 1.0, "ram_gb": 29.5, "gpu_vendor": "amd"},
                "models": [
                    {"name": "glm-4.7-flash:16k", "size_gb": 17.7, "params_b": 29.9, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
        }
        # 1. Zero-Swap mode (default): 1 resident warm model per machine + smart 'auto' meta-pool
        roles_zs, pools_zs, b_upd, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=True)
        self.assertEqual(len(roles_zs), 3)
        self.assertEqual(roles_zs["chat-general"]["backend"], "local")
        self.assertEqual(roles_zs["lou-coder"]["backend"], "lou")
        self.assertEqual(roles_zs["nwi-deep"]["backend"], "nwi")
        self.assertEqual(b_upd["local"]["max_concurrency"], 1)
        self.assertTrue(b_upd["local"]["vram_constrained"])
        self.assertFalse(b_upd["nwi"]["vram_constrained"])
        self.assertEqual(pools_zs["auto"]["strategy"], "smart")
        self.assertEqual(pools_zs["auto-agent"]["targets"], ["chat-general", "nwi-deep"])
        self.assertEqual(pools_zs["auto-explore"]["targets"][0], "lou-coder")
        self.assertEqual(pools_zs["auto-compaction"]["targets"][0], "nwi-deep")
        self.assertFalse(any("deepseek-r1" in r["model"] for r in roles_zs.values()))

        # 2. Multi-model mode (--multi-model): exposes all roles per node + smart pools
        roles, pools, _, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=False)
        self.assertEqual(pools["auto"]["strategy"], "smart")
        self.assertEqual(pools["auto-agent"]["strategy"], "failover")
        self.assertEqual(pools["auto-agent"]["targets"], ["chat-general", "nwi-agent"])
        self.assertEqual(pools["auto-code"]["strategy"], "fastest")
        self.assertEqual(pools["auto-code"]["targets"][0], "code-fast")
        self.assertEqual(pools["auto-architect"]["targets"][:2], ["nwi-agent", "lou-agent"])
        self.assertFalse(any("deepseek-r1" in r["model"] for r in roles.values()))

    def test_parent_node_stays_anchored_even_when_child_has_stronger_gpu(self):
        cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True},
                "big-child": {"type": "ssh", "node_role": "child", "enabled": True},
            },
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": 60.0},
                ],
            },
            "big-child": {
                "hw": {"gpu": "RTX 4090", "vram_gb": 24.0, "ram_gb": 64.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3-coder:30b", "size_gb": 17.3, "params_b": 30.5, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": 120.0},
                ],
            },
        }
        roles, _, b_upd, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=True)
        # Parent stays anchored as primary coordinator (chat-general), child becomes deep worker
        self.assertEqual(b_upd["local"]["node_role"], "parent")
        self.assertEqual(b_upd["big-child"]["node_role"], "child")
        self.assertEqual(roles["chat-general"]["backend"], "local")
        self.assertEqual(roles["big-child-deep"]["backend"], "big-child")

    def test_probe_node_models_does_not_prefer_oversized_baked_ctx(self):
        tags = {
            "models": [
                {"name": "qwen2.5-coder:7b", "size": 4_500_000_000},
                {"name": "qwen2.5-coder:7b-32k", "size": 4_500_000_000},
            ]
        }
        hw_6gb = {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 16.0, "gpu_vendor": "amd"}

        def fake_post(url, payload, timeout=4.0):
            params = "num_ctx 32768\n" if payload["name"].endswith("-32k") else ""
            return {"details": {}, "capabilities": ["tools"], "parameters": params}, "lou", payload["name"]

        with mock.patch.object(autoconfig, "http_get_json", return_value=tags), \
             mock.patch.object(autoconfig, "http_post_json", side_effect=fake_post):
            models = autoconfig.probe_node_models("http://127.0.0.1:11435", bench=False, hw=hw_6gb)
        self.assertEqual(len(models), 1)
        # On 6 GB VRAM (rec_ctx=8192), unbaked base model must beat oversized 32k baked clone
        self.assertEqual(models[0]["name"], "qwen2.5-coder:7b")

    def test_unprobed_http_backend_gets_16k_and_deep_classification(self):
        cfg = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True},
                "lan-box": {"type": "http", "node_role": "child", "enabled": True, "url": "http://10.0.0.9:11434"},
            },
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "lan-box": {
                "hw": {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"},
                "models": [
                    {"name": "qwen3-coder:30b", "size_gb": 17.5, "params_b": 30.5, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
        }
        roles, pools, _, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=True)
        self.assertIn("lan-box-deep", roles)
        self.assertEqual(roles["lan-box-deep"]["options"]["num_ctx"], 16384)
        self.assertEqual(pools["auto-architect"]["targets"][0], "lan-box-deep")

    def test_cmd_auto_apply_preserves_offline_nodes_and_prunes_stale_auto_roles(self):
        import json, os, tempfile, types
        from llm_stack import core

        initial = {
            "default_backend": "local",
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True, "url": "http://127.0.0.1:11434"},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11435"},
                "nwi": {"type": "ssh", "node_role": "child", "enabled": True, "url": "http://127.0.0.1:11436"},
            },
            "roles": {
                "chat-general": {"backend": "local", "model": "qwen3:8b", "tier": "agent", "options": {"num_ctx": 16384}},
                "lou-coder": {"backend": "lou", "model": "qwen2.5-coder:7b", "tier": "coder", "options": {"num_ctx": 8192}},
                "lou-custom": {"backend": "lou", "model": "custom:latest", "options": {"num_ctx": 8192}},
                "nwi-deep": {"backend": "nwi", "model": "glm-4.7-flash:16k", "tier": "deep", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["chat-general", "lou-coder", "nwi-deep"]},
                "auto-architect": {"strategy": "failover", "targets": ["nwi-deep", "chat-general"]},
            },
        }
        # nwi is offline; lou upgraded RAM to 32 GB and now has 30B model
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "lou": {
                "hw": {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"},
                "models": [
                    {"name": "qwen3-coder:30b", "size_gb": 17.5, "params_b": 30.5, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(initial, f)
            args = types.SimpleNamespace(apply=True, replace=False, bench=False, multi_model=False)
            with mock.patch.object(core, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(autoconfig, "CONFIG_PATH", cfg_path), \
                 mock.patch.object(autoconfig, "probe_cluster", return_value=reports):
                ok = autoconfig.cmd_auto(args)
                saved = core.load_config()
            self.assertTrue(ok)
            # Stale auto role 'lou-coder' replaced by 'lou-deep'; custom role 'lou-custom' preserved
            self.assertNotIn("lou-coder", saved["roles"])
            self.assertIn("lou-deep", saved["roles"])
            self.assertIn("lou-custom", saved["roles"])
            # Offline node 'nwi-deep' preserved in roles AND auto* pools
            self.assertIn("nwi-deep", saved["roles"])
            self.assertIn("nwi-deep", saved["pools"]["auto"]["targets"])
            self.assertIn("nwi-deep", saved["pools"]["auto-architect"]["targets"])

    def test_quant_quality_prefers_q4_coder_over_iq3_xxs_and_keeps_batch_128_on_6gb_gpu(self):
        hw_6gb_32ram = {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"}
        # Constrained 6 GB discrete GPU spilling to 32 GB RAM must keep num_batch=128
        self.assertEqual(
            autoconfig.recommend_options(hw_6gb_32ram, {"size_gb": 17.5}),
            {"num_ctx": 16384, "num_batch": 128},
        )
        cfg = {
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True},
            }
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b-16k", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "lou": {
                "hw": hw_6gb_32ram,
                "models": [
                    {"name": "qwen4:35b-a3b-ud-iq3_xxs-16k", "size_gb": 14.5, "params_b": 35.0, "quant": "IQ3_XXS", "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen3-coder:30b-16k", "size_gb": 17.5, "params_b": 30.5, "quant": "Q4_K_M", "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
        }
        roles, pools, _, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=True)
        self.assertEqual(roles["lou-deep"]["model"], "qwen3-coder:30b-16k")
        self.assertEqual(roles["lou-deep"]["options"], {"num_ctx": 16384, "num_batch": 128})
        self.assertNotIn("lou-deep", pools["auto-fast"]["targets"])

    def test_zero_swap_three_node_cluster_balances_discrete_gpu_coder_and_unified_ram_deep(self):
        cfg = {
            "backends": {
                "local": {"type": "local", "node_role": "parent", "enabled": True},
                "lou": {"type": "ssh", "node_role": "child", "enabled": True},
                "nwi-laptop": {"type": "ssh", "node_role": "child", "enabled": True},
            }
        }
        reports = {
            "local": {
                "hw": {"gpu": "RTX 3060 Ti", "vram_gb": 8.0, "ram_gb": 16.0, "gpu_vendor": "nvidia"},
                "models": [
                    {"name": "qwen3:8b-16k", "size_gb": 4.9, "params_b": 8.2, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "lou": {
                "hw": {"gpu": "RX 5600 XT", "vram_gb": 6.0, "ram_gb": 32.0, "gpu_vendor": "amd"},
                "models": [
                    {"name": "qwen3-coder:30b-16k", "size_gb": 17.5, "params_b": 30.5, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                    {"name": "qwen2.5-coder:7b-8k", "size_gb": 4.4, "params_b": 7.6, "has_tools": True, "is_coder": True, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
            "nwi-laptop": {
                "hw": {"gpu": "HawkPoint2", "vram_gb": 1.0, "ram_gb": 29.5, "gpu_vendor": "amd"},
                "models": [
                    {"name": "glm-4.7-flash:16k", "size_gb": 17.7, "params_b": 29.9, "has_tools": True, "is_coder": False, "is_reasoner": False, "is_uncensored": False, "tps": None},
                ],
            },
        }
        roles, pools, _, _ = autoconfig.build_recommended_config(cfg, reports, zero_swap=True)
        # All 3 tiers represented instead of collapsing both children into 'deep'
        self.assertEqual(roles["chat-general"]["backend"], "local")
        self.assertEqual(roles["lou-coder"]["backend"], "lou")
        self.assertEqual(roles["nwi-laptop-deep"]["backend"], "nwi-laptop")
        self.assertEqual(pools["auto-explore"]["targets"][0], "lou-coder")
        self.assertEqual(pools["auto-architect"]["targets"][0], "nwi-laptop-deep")
        self.assertNotIn("nwi-laptop-deep", pools["auto-fast"]["targets"])

    def test_doctor_audits_duplicates_low_quant_and_heavy_auto_fast(self):
        import io
        from contextlib import redirect_stdout
        from llm_stack import doctor, nodes

        bad_cfg = {
            "router_host": "127.0.0.1",
            "router_port": 11400,
            "backends": {
                "local": {"type": "local", "enabled": True, "url": "http://127.0.0.1:11434"},
            },
            "roles": {
                "r1": {"backend": "local", "model": "qwen4:35b-a3b-ud-iq3_xxs-16k", "options": {"num_ctx": 16384}, "tier": "deep", "params_b": 35.0},
                "r2": {"backend": "local", "model": "qwen4:35b-a3b-ud-iq3_xxs-16k", "options": {"num_ctx": 16384}},
            },
            "pools": {
                "auto": {"strategy": "smart", "targets": ["r1"]},
                "auto-fast": {"strategy": "least-busy", "targets": ["r1"]},
            },
        }
        buf = io.StringIO()
        with mock.patch.object(nodes, "load_config", return_value=bad_cfg), \
             mock.patch.object(nodes, "http_get_json", return_value=None), \
             mock.patch.object(nodes, "http_is_up", return_value=False), \
             redirect_stdout(buf):
            doctor.cmd_doctor(fix=False)
        out = buf.getvalue()
        self.assertIn("Duplicate roles", out)
        self.assertIn("ultra-low quantization", out)
        self.assertIn("Pool 'auto-fast' includes heavy deep role", out)


if __name__ == "__main__":
    unittest.main()
