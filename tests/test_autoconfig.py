"""Unit tests for hardware-aware auto-configuration (llm_stack.autoconfig)."""

import unittest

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


if __name__ == "__main__":
    unittest.main()
