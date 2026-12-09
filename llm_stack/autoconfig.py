"""Hardware-aware node probing, optimal model/context selection, and automatic cluster configuration."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import time

from .core import (
    CONFIG_PATH,
    base_model_key,
    get_node_role,
    get_parent_backend,
    http_get_json,
    http_post_json,
    is_enabled,
    load_config,
    save_config,
)
from .nodes import _parse_baked_num_ctx

_HW_PROBE_SH = (
    'ram_kb=$(awk \'/^MemTotal:/ {print $2; exit}\' /proc/meminfo 2>/dev/null || echo 0); '
    'echo "RAM_KB=$ram_kb"; '
    'if command -v nvidia-smi >/dev/null 2>&1; then '
    '  nv=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1); '
    '  [ -n "$nv" ] && echo "NVIDIA=$nv"; '
    'fi; '
    'for f in /sys/class/drm/card*/device/mem_info_vram_total; do '
    '  if [ -r "$f" ]; then '
    '    vb=$(cat "$f" 2>/dev/null || echo 0); '
    '    [ "${vb:-0}" -gt 0 ] 2>/dev/null && echo "DRM_VRAM_B=$vb"; '
    '  fi; '
    'done; '
    'if command -v lspci >/dev/null 2>&1; then '
    '  lspci 2>/dev/null | grep -iE "vga|3d|display" | while IFS= read -r line; do '
    '    [ -n "$line" ] && echo "PCI_GPU=$line"; '
    '  done; '
    'fi'
)


def parse_hardware_probe(output):
    """Parse key=value lines emitted by _HW_PROBE_SH into a normalized hardware dict."""
    hw = {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "cpu"}
    drm_vram_max_gb = 0.0
    pci_gpus = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if line.startswith("RAM_KB="):
            try:
                hw["ram_gb"] = round(int(line.split("=", 1)[1].strip()) / (1024 * 1024), 1)
            except ValueError:
                pass
        elif line.startswith("NVIDIA="):
            val = line.split("=", 1)[1].strip()
            parts = [p.strip() for p in val.split(",")]
            if parts:
                hw["gpu"] = parts[0]
                hw["gpu_vendor"] = "nvidia"
            if len(parts) >= 2:
                try:
                    hw["vram_gb"] = round(float(parts[1]) / 1024.0, 1)
                except ValueError:
                    pass
        elif line.startswith("DRM_VRAM_B="):
            try:
                vram_b = int(line.split("=", 1)[1].strip())
                if vram_b > 0:
                    drm_vram_max_gb = max(drm_vram_max_gb, round(vram_b / (1024 ** 3), 1))
            except ValueError:
                pass
        elif line.startswith("PCI_GPU="):
            raw_pci = line.split("=", 1)[1].strip()
            cleaned = re.sub(r"^[0-9a-fA-F:.]+\s+[^:]+:\s*", "", raw_pci)
            if cleaned:
                pci_gpus.append(cleaned)

    if hw["vram_gb"] == 0.0 and drm_vram_max_gb > 0.0:
        hw["vram_gb"] = drm_vram_max_gb

    if not hw["gpu"] and pci_gpus:
        # Prefer discrete NVIDIA/AMD GPU over integrated Intel/generic graphics when multiple adapters exist
        def _is_amd(low_name):
            return "amd" in low_name or "radeon" in low_name or bool(re.search(r"\bati\b", low_name))

        def _pci_rank(name):
            low = name.lower()
            if "nvidia" in low:
                return 3
            if _is_amd(low):
                return 2
            if "intel" in low:
                return 1
            return 0

        chosen_pci = max(pci_gpus, key=_pci_rank)
        hw["gpu"] = chosen_pci
        low = chosen_pci.lower()
        if "nvidia" in low:
            hw["gpu_vendor"] = "nvidia"
        elif _is_amd(low):
            hw["gpu_vendor"] = "amd"
        elif "intel" in low:
            hw["gpu_vendor"] = "intel"

    if hw["gpu_vendor"] == "cpu" and drm_vram_max_gb > 0.0:
        hw["gpu_vendor"] = "amd"
    return hw


def probe_node_hardware(binfo):
    """Detect GPU, VRAM, and system RAM for a local or SSH backend (best effort)."""
    btype = binfo.get("type", "http")
    if btype == "local":
        cmd = ["sh", "-c", _HW_PROBE_SH]
    elif btype == "ssh":
        ssh_host = (binfo.get("ssh_host") or "").strip()
        if not ssh_host or ssh_host.startswith("-"):
            return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(int(binfo["ssh_port"]))]
        cmd += ["--", ssh_host, _HW_PROBE_SH]
    else:
        return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        if proc.returncode == 0:
            return parse_hardware_probe(proc.stdout)
    except Exception:
        pass
    return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}


def parse_param_size(param_str, model_name=""):
    """Extract parameter count in billions (e.g. '8.2B' -> 8.2, 'glm-4.7-flash' -> 30.0)."""
    for candidate in (param_str or "", model_name or ""):
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", candidate)
        if m:
            return float(m.group(1))
    low = (model_name or "").lower()
    if "glm-4" in low or "glm4" in low:
        return 30.0
    return 7.0


def _base_model_key(name):
    """Normalize baked context suffixes (e.g. 'qwen2.5-coder:7b-16k' -> 'qwen2.5-coder:7b')."""
    return base_model_key(name)


def _infer_has_tools(capabilities, model_name, family=""):
    """Determine if a model supports reliable OpenAI/Ollama tool calling."""
    low = f"{model_name} {family}".lower()
    if "embed" in low or "deepseek-r1" in low or "uncensored" in low:
        return False
    if capabilities:
        return "tools" in [c.lower() for c in capabilities]
    return any(tok in low for tok in ("qwen3", "qwen2.5", "glm", "llama3.1", "llama3.2", "llama3.3", "mistral", "ministral"))


def probe_node_models(burl, bench=False, hw=None, prefetched_tags=None):
    """Query /api/tags + /api/show on a backend and return deduplicated model metadata."""
    tags = prefetched_tags if prefetched_tags is not None else http_get_json(f"{burl.rstrip('/')}/api/tags", timeout=3.0)
    if tags is None:
        return None

    raw_models = []
    for entry in tags.get("models", []):
        mname = entry.get("name", "")
        if not mname or "embed" in mname.lower():
            continue
        size_gb = round((entry.get("size", 0) or 0) / (1024 ** 3), 2)
        show = {}
        try:
            show, _, _ = http_post_json(f"{burl.rstrip('/')}/api/show", {"name": mname}, timeout=4.0)
        except Exception:
            pass
        details = show.get("details") or entry.get("details") or {}
        caps = show.get("capabilities") or []
        family = details.get("family", "")
        params_b = parse_param_size(details.get("parameter_size", ""), mname)
        baked_ctx = _parse_baked_num_ctx(show)
        raw_models.append(
            {
                "name": mname,
                "base_key": _base_model_key(mname),
                "size_gb": size_gb,
                "params_b": params_b,
                "family": family,
                "quant": details.get("quantization_level", ""),
                "capabilities": caps,
                "has_tools": _infer_has_tools(caps, mname, family),
                "baked_ctx": baked_ctx,
                "is_coder": ("coder" in mname.lower() or "code" in mname.lower()),
                "is_reasoner": ("deepseek-r1" in mname.lower() or "qwq" in mname.lower()),
                "is_uncensored": ("uncensored" in mname.lower()),
                "tps": None,
            }
        )

    # Deduplicate clones sharing the same base_key (prefer baked variant <= recommended num_ctx; never pick oversized ctx over base)
    dedup = {}
    for m in raw_models:
        key = m["base_key"]
        rec_ctx = recommend_options(hw, m)["num_ctx"] if hw else None
        prev = dedup.get(key)
        if prev is None:
            dedup[key] = m
        else:
            def _variant_rank(item):
                bctx = item["baked_ctx"]
                exact_match = 1 if (rec_ctx and bctx == rec_ctx) else 0
                not_oversized = 0 if (bctx and rec_ctx and bctx > rec_ctx) else 1
                safe_baked = 1 if (bctx and (not rec_ctx or bctx <= rec_ctx)) else 0
                target_ctx = rec_ctx or 16384
                return (exact_match, not_oversized, safe_baked, -abs((bctx or target_ctx) - target_ctx))

            if _variant_rank(m) > _variant_rank(prev):
                dedup[key] = m
    models = list(dedup.values())

    if bench and models:
        # Micro-benchmark the top fast coding/agent candidate (12 tokens) to measure node speed
        probe_m = max(
            models,
            key=lambda m: (not m["is_uncensored"], m["params_b"] <= 10.0, m["is_coder"], m["has_tools"], -m["size_gb"]),
        )
        try:
            t0 = time.monotonic()
            body, _, _ = http_post_json(
                f"{burl.rstrip('/')}/api/chat",
                {
                    "model": probe_m["name"],
                    "messages": [{"role": "user", "content": "Reply with one word: ok"}],
                    "options": {"num_predict": 12, "temperature": 0.0},
                    "think": False,
                    "stream": False,
                },
                timeout=60.0,
            )
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else (eval_c / max(0.1, time.monotonic() - t0))
            probe_m["tps"] = round(tps, 1)
        except Exception:
            pass

    return models


def recommend_options(hw, model_info):
    """Choose safe num_ctx and num_batch options given hardware VRAM/RAM and model size."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    size = model_info.get("size_gb", 4.5)

    # Unprobed remote HTTP endpoint (no SSH hardware telemetry): avoid artificially capping capable servers at 8k
    if hw.get("gpu_vendor") == "unknown" and vram == 0.0 and ram == 0.0:
        return {"num_ctx": 16384}
    # Comfortable full-VRAM fit (leaves headroom for KV cache)
    if vram >= 15.0 and size <= vram - 3.5:
        return {"num_ctx": 32768}
    if vram > 0.0 and size <= vram - 2.0:
        return {"num_ctx": 16384}
    # Tight VRAM fit (e.g. 6 GB GPU + 4.7 GB 7B): cap ctx and batch to avoid spilling to CPU
    if vram > 0.0 and size <= vram + 0.5:
        return {"num_ctx": 8192, "num_batch": 128}
    # CPU / unified RAM offload
    if ram >= 24.0:
        return {"num_ctx": 16384}
    return {"num_ctx": 8192, "num_batch": 128}


def suggest_pulls_for_hardware(hw, models):
    """Recommend practical ollama pull commands if a machine lacks models suited to its VRAM/RAM."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    has_coder = any(m["is_coder"] and m["params_b"] >= 6.0 and not m["is_uncensored"] for m in models)
    has_agent = any(m["has_tools"] and m["params_b"] >= 7.0 for m in models)
    has_deep = any(m["params_b"] >= 13.0 and not m["is_reasoner"] for m in models)
    has_fast = any(m["params_b"] <= 4.5 and not m["is_uncensored"] for m in models)

    tips = []
    if vram >= 14.0:
        if not has_deep:
            tips.append("qwen2.5-coder:14b")
        if not has_agent:
            tips.append("qwen3:14b")
    elif vram >= 7.5:
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
        if not has_agent:
            tips.append("qwen3:8b")
    elif vram >= 5.0:
        if ram >= 24.0 and not has_deep:
            tips.append("qwen3-coder:30b")
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
        if not has_fast:
            tips.append("qwen3:4b")
    elif ram >= 24.0:
        if not has_deep:
            tips.append("glm-4.7-flash")
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
    else:
        if not has_fast:
            tips.append("qwen3:4b")
    return tips


def _node_tier_score(bname, binfo, hw, models):
    """Rank nodes so faster local/CUDA GPUs precede slower remote/CPU nodes."""
    tps_vals = [m["tps"] for m in models if m.get("tps")]
    if tps_vals:
        return (2, max(tps_vals), hw.get("vram_gb", 0.0))
    vendor_rank = {"nvidia": 3, "amd": 2, "cpu": 1, "unknown": 0}.get(hw.get("gpu_vendor", "unknown"), 0)
    local_bonus = 1 if binfo.get("type") == "local" else 0
    return (1, vendor_rank * 10 + local_bonus * 5 + hw.get("vram_gb", 0.0), hw.get("ram_gb", 0.0))


def _format_hw_desc(hw, binfo):
    parts = []
    if hw.get("gpu"):
        gpu_txt = hw["gpu"]
        if hw.get("vram_gb", 0) > 0:
            gpu_txt += f" {hw['vram_gb']:.0f} GB VRAM"
        parts.append(gpu_txt)
    if hw.get("ram_gb", 0) > 0:
        parts.append(f"{hw['ram_gb']:.0f} GB RAM")
    if not parts:
        return binfo.get("description", "")
    prefix = "SSH: " if binfo.get("type") == "ssh" else ""
    return f"{prefix}{' + '.join(parts)}"


def _role_caps_list(model_info):
    caps = []
    if model_info.get("has_tools"):
        caps.append("tools")
    if model_info.get("is_coder"):
        caps.append("coder")
    if model_info.get("is_reasoner"):
        caps.append("reasoner")
    return caps


def _backend_tuning(hw):
    """Recommend max_concurrency and vram_constrained flags from detected hardware."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    if vram >= 15.0:
        return {"max_concurrency": 2, "vram_constrained": False}
    if vram >= 3.0:
        return {"max_concurrency": 1, "vram_constrained": True}
    # CPU or iGPU unified-RAM node (e.g. 1 GB carve-out + 29 GB RAM)
    return {"max_concurrency": 1, "vram_constrained": ram < 20.0}


def build_recommended_config(cfg, node_reports, zero_swap=True):
    """
    Build recommended roles, pools, backend tuning, and pull tips from probed node reports.
    In zero_swap mode (default), pins 1 resident warm model per VRAM-constrained machine to avoid swap thrashing.
    Returns (roles_dict, pools_dict, backend_updates_dict, pull_tips_dict).
    """
    backends = cfg.get("backends", {})
    parent_node = get_parent_backend(cfg)

    def _node_rank_key(item):
        bname, rep = item
        is_parent = 1 if bname == parent_node else 0
        return (is_parent, _node_tier_score(bname, backends.get(bname, {}), rep["hw"], rep["models"]))

    sorted_nodes = sorted(node_reports.items(), key=_node_rank_key, reverse=True)

    roles = {}
    backend_updates = {}
    pull_tips = {}

    all_smart_roles = []       # (sort_key, role_name)
    agent_candidates = []      # (sort_key, role_name)
    code_candidates = []       # (sort_key, role_name)
    architect_candidates = []  # (sort_key, role_name)
    explore_candidates = []    # (sort_key, role_name)  -- secondary fast nodes first
    compaction_candidates = [] # (sort_key, role_name)  -- high-RAM 16k+ nodes first
    fast_candidates = []       # (sort_key, role_name)

    # Anchor primary coordinator role to parent node whenever parent is online
    primary_node = parent_node if parent_node in node_reports else (sorted_nodes[0][0] if sorted_nodes else None)

    for rank_idx, (bname, rep) in enumerate(sorted_nodes):
        binfo = backends.get(bname, {})
        hw = rep["hw"]
        models = [m for m in rep["models"] if not m["is_uncensored"]]
        pull_tips[bname] = suggest_pulls_for_hardware(hw, models)

        tuning = _backend_tuning(hw)
        b_upd = dict(tuning)
        b_upd["node_role"] = "parent" if bname == parent_node else "child"
        if not binfo.get("description"):
            desc = _format_hw_desc(hw, binfo)
            if desc:
                b_upd["description"] = desc
        backend_updates[bname] = b_upd

        if not models:
            continue

        is_local = binfo.get("type") == "local"
        is_primary = bname == primary_node
        vram = hw.get("vram_gb", 0.0)
        ram = hw.get("ram_gb", 0.0)
        used_models = {}

        def _add_role(rname, model_info, tier, desc):
            opts = recommend_options(hw, model_info)
            roles[rname] = {
                "backend": bname,
                "model": model_info["name"],
                "description": desc,
                "options": opts,
                "capabilities": _role_caps_list(model_info),
                "params_b": round(float(model_info["params_b"]), 1),
                "tier": tier,
            }
            used_models[model_info["name"]] = (rname, opts, tier)
            all_smart_roles.append(((-rank_idx, opts["num_ctx"], model_info["params_b"]), rname))
            return rname, opts

        agent_pool = [m for m in models if m["has_tools"] and m["params_b"] >= 7.0 and not m["is_reasoner"]]
        coder_pool = [m for m in models if m["is_coder"] and 5.0 <= m["params_b"] <= 11.0]
        arch_pool = [m for m in models if m["params_b"] >= 13.0 and not m["is_reasoner"]]
        fast_pool = [m for m in models if m["params_b"] <= 4.5]

        if zero_swap:
            # Zero-Swap specialization: pin 1 resident warm model per machine based on hardware class
            unprobed_http = hw.get("gpu_vendor") == "unknown" and vram == 0.0 and ram == 0.0
            is_deep_node = (not is_primary) and bool(arch_pool) and (ram >= 24.0 or vram >= 14.0 or unprobed_http)
            if is_primary and agent_pool:
                chosen = max(
                    agent_pool,
                    key=lambda m: (
                        not m["is_coder"],
                        "qwen3" in m["name"].lower() or "glm" in m["name"].lower(),
                        recommend_options(hw, m)["num_ctx"],
                        m["params_b"],
                    ),
                )
                rname = "chat-general" if (is_local and "chat-general" not in roles) else f"{bname}-agent"
                rname, opts = _add_role(
                    rname,
                    chosen,
                    "agent",
                    f"Zero-swap resident primary agent ({chosen['params_b']:.0f}B, ctx={opts_ctx_label(hw, chosen)}) on {bname}",
                )
                agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
                explore_candidates.append(((0, -rank_idx, chosen["params_b"]), rname))
                compaction_candidates.append(((opts["num_ctx"] >= 16384, 0, chosen["params_b"]), rname))
                fast_candidates.append(((0, -rank_idx, chosen["params_b"]), rname))
            elif is_deep_node:
                chosen = max(arch_pool, key=lambda m: (m["params_b"], m["has_tools"], m["is_coder"]))
                rname = f"{bname}-deep"
                rname, opts = _add_role(
                    rname,
                    chosen,
                    "deep",
                    f"Zero-swap resident deep/compaction model ({chosen['params_b']:.0f}B) on {bname}",
                )
                architect_candidates.append(((chosen["params_b"], opts["num_ctx"], -rank_idx), rname))
                compaction_candidates.append(((opts["num_ctx"] >= 16384, 2, chosen["params_b"]), rname))
                if chosen["has_tools"]:
                    agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
                code_candidates.append(((-rank_idx - 2, chosen["params_b"]), rname))
            elif coder_pool:
                chosen = max(coder_pool, key=lambda m: (m["has_tools"], m["params_b"], recommend_options(hw, m)["num_ctx"]))
                rname = "code-fast" if (is_local and "code-fast" not in roles) else f"{bname}-coder"
                rname, opts = _add_role(
                    rname,
                    chosen,
                    "coder",
                    f"Zero-swap resident parallel coder/explore worker ({chosen['params_b']:.0f}B) on {bname}",
                )
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
                # Secondary fast GPU gets top priority for explore & fast tasks so primary GPU stays warm for build
                explore_candidates.append(((2 if not is_primary else 1, -rank_idx, chosen["params_b"]), rname))
                fast_candidates.append(((1 if not is_primary else 0, -rank_idx, chosen["params_b"]), rname))
                if chosen["has_tools"]:
                    agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
            elif fast_pool:
                chosen = max(fast_pool, key=lambda m: (m["has_tools"], m["params_b"]))
                rname = f"{bname}-fast"
                rname, opts = _add_role(
                    rname,
                    chosen,
                    "fast",
                    f"Zero-swap resident fast worker ({chosen['params_b']:.0f}B) on {bname}",
                )
                fast_candidates.append(((2, -rank_idx, chosen["params_b"]), rname))
                explore_candidates.append(((1, -rank_idx, chosen["params_b"]), rname))
            else:
                chosen = max(models, key=lambda m: (m["has_tools"], not m["is_reasoner"], m["params_b"]))
                rname = f"{bname}-main"
                rname, opts = _add_role(rname, chosen, "agent", f"Resident model ({chosen['params_b']:.0f}B) on {bname}")
                agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
            continue

        # Multi-model mode (--multi-model): expose distinct roles per machine and let router SwapPenalty arbitrate
        if agent_pool:
            best_agent = max(
                agent_pool,
                key=lambda m: (
                    not m["is_coder"],
                    "qwen3" in m["name"].lower() or "glm" in m["name"].lower(),
                    recommend_options(hw, m)["num_ctx"],
                    m["params_b"],
                ),
            )
            rname = "chat-general" if (is_local and "chat-general" not in roles) else f"{bname}-agent"
            rname, opts = _add_role(
                rname,
                best_agent,
                "agent",
                f"Tool-calling agent ({best_agent['params_b']:.0f}B, ctx={opts_ctx_label(hw, best_agent)}) on {bname}",
            )
            agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, best_agent["params_b"]), rname))
            compaction_candidates.append(((opts["num_ctx"] >= 16384, 1 if not is_primary else 0, best_agent["params_b"]), rname))

        if coder_pool:
            best_coder = max(coder_pool, key=lambda m: (m["params_b"], recommend_options(hw, m)["num_ctx"]))
            rname = "code-fast" if (is_local and "code-fast" not in roles) else f"{bname}-coder"
            rname, opts = _add_role(
                rname,
                best_coder,
                "coder",
                f"Fast coding worker ({best_coder['params_b']:.0f}B) on {bname}",
            )
            code_candidates.append(((-rank_idx, best_coder["params_b"]), rname))
            explore_candidates.append(((2 if not is_primary else 0, -rank_idx, best_coder["params_b"]), rname))

        if arch_pool:
            best_arch = max(arch_pool, key=lambda m: (m["params_b"], m["is_coder"], m["has_tools"]))
            if best_arch["name"] in used_models:
                rname, opts, _ = used_models[best_arch["name"]]
                roles[rname]["tier"] = "deep"
            else:
                rname = "architect-14b" if best_arch["params_b"] < 20.0 and "architect-14b" not in roles else f"{bname}-deep"
                rname, opts = _add_role(
                    rname,
                    best_arch,
                    "deep",
                    f"Deep planning & code review ({best_arch['params_b']:.0f}B) on {bname}",
                )
            architect_candidates.append(((best_arch["params_b"], opts["num_ctx"], -rank_idx), rname))
            compaction_candidates.append(((opts["num_ctx"] >= 16384, 2, best_arch["params_b"]), rname))

        if fast_pool:
            best_fast = max(fast_pool, key=lambda m: (m["has_tools"], m["params_b"]))
            rname = f"{bname}-fast"
            rname, _ = _add_role(
                rname,
                best_fast,
                "fast",
                f"Fast lightweight model ({best_fast['params_b']:.0f}B) on {bname}",
            )
            fast_candidates.append(((2 if not is_primary else 0, -rank_idx, best_fast["params_b"]), rname))
            explore_candidates.append(((1 if not is_primary else 0, -rank_idx, best_fast["params_b"]), rname))

    def _ordered_unique(items):
        out = []
        seen = set()
        for _, rname in sorted(items, key=lambda x: x[0], reverse=True):
            if rname not in seen:
                seen.add(rname)
                out.append(rname)
        return out

    # Keep auto-agent strictly >=16k whenever at least one 16k+ tool-capable node exists
    agent_16k = [item for item in agent_candidates if item[0][0]]
    agent_targets = _ordered_unique(agent_16k if agent_16k else agent_candidates)
    code_targets = _ordered_unique(code_candidates)
    arch_targets = _ordered_unique(architect_candidates)
    explore_targets = _ordered_unique(explore_candidates)
    compaction_16k = [item for item in compaction_candidates if item[0][0]]
    compaction_targets = _ordered_unique(compaction_16k if compaction_16k else compaction_candidates)
    fast_targets = _ordered_unique(fast_candidates)
    smart_targets = _ordered_unique(all_smart_roles)

    # Ensure sensible fallbacks across pools
    if not agent_targets and code_targets:
        agent_targets = list(code_targets[:2])
    if not code_targets and agent_targets:
        code_targets = list(agent_targets[:2])
    for fallback in agent_targets:
        if fallback not in arch_targets:
            arch_targets.append(fallback)
        if fallback not in compaction_targets:
            compaction_targets.append(fallback)
    for fallback in code_targets:
        if fallback not in explore_targets:
            explore_targets.append(fallback)
    for fallback in agent_targets[:1]:
        if fallback not in fast_targets:
            fast_targets.append(fallback)

    pools = {}
    if smart_targets:
        pools["auto"] = {
            "strategy": "smart",
            "targets": smart_targets,
            "description": "Smart cache-aware meta-router (KV affinity, VRAM warm, ctx/tools filter & intent fit)",
        }
    if agent_targets:
        pools["auto-agent"] = {
            "strategy": "failover",
            "targets": agent_targets,
            "description": "Auto-configured tool-calling agent pool (16k+ preferred, failover)",
        }
    if code_targets:
        pools["auto-code"] = {
            "strategy": "fastest",
            "targets": code_targets,
            "description": "Auto-configured coding pool ranked by real latency (fastest)",
        }
    if arch_targets:
        pools["auto-architect"] = {
            "strategy": "failover",
            "targets": arch_targets,
            "description": "Auto-configured deep planning & review pool (largest model with failover)",
        }
    if explore_targets:
        pools["auto-explore"] = {
            "strategy": "fastest",
            "targets": explore_targets,
            "description": "Offloaded parallel search/explore pool (prefers secondary GPU to protect primary VRAM)",
        }
    if compaction_targets:
        pools["auto-compaction"] = {
            "strategy": "failover",
            "targets": compaction_targets,
            "description": "Long-context compaction pool (prefers high-RAM 16k+ node to keep primary KV cache hot)",
        }
    if fast_targets:
        pools["auto-fast"] = {
            "strategy": "least-busy",
            "targets": fast_targets,
            "description": "Auto-configured lightweight pool for titles, summaries, and quick tasks",
        }

    return roles, pools, backend_updates, pull_tips


def opts_ctx_label(hw, model_info):
    return recommend_options(hw, model_info)["num_ctx"]


def probe_cluster(cfg, bench=False):
    """Probe hardware and installed models across all enabled backends in parallel."""
    backends = cfg.get("backends", {})
    enabled = [(name, binfo) for name, binfo in backends.items() if is_enabled(binfo)]
    reports = {}
    if not enabled:
        return reports

    def _probe_one(bname, binfo):
        burl = binfo.get("url")
        if not burl:
            return bname, {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}, None
        # Check /api/tags before running SSH hardware probe so offline nodes fail fast without SSH timeouts
        tags = http_get_json(f"{burl.rstrip('/')}/api/tags", timeout=3.0)
        if tags is None:
            return bname, {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}, None
        hw = probe_node_hardware(binfo)
        models = probe_node_models(burl, bench=bench, hw=hw, prefetched_tags=tags)
        return bname, hw, models

    with ThreadPoolExecutor(max_workers=len(enabled)) as pool:
        futs = {pool.submit(_probe_one, name, binfo): name for name, binfo in enabled}
        for fut in as_completed(futs):
            bname = futs[fut]
            try:
                bname, hw, models = fut.result()
            except Exception as exc:
                print(f"[skip] Node '{bname}' probe failed ({exc})")
                continue
            if models is not None:
                reports[bname] = {"hw": hw, "models": models}
            else:
                print(f"[skip] Node '{bname}' offline (not included in auto-config)")
    return reports


def cmd_auto(args):
    """Probe hardware + installed models and recommend or apply optimal roles and pools."""
    cfg = load_config()
    zero_swap = not getattr(args, "multi_model", False)
    mode_lbl = "ZERO-SWAP (1 resident model/GPU)" if zero_swap else "MULTI-MODEL (router SwapPenalty)"
    print(f"=== HARDWARE & MODEL AUTO-DISCOVERY [{mode_lbl}] ===")
    reports = probe_cluster(cfg, bench=getattr(args, "bench", False))
    if not reports:
        print("Error: no online backends found. Start your stack with 'llm-stack start'.")
        return False

    roles, pools, backend_updates, pull_tips = build_recommended_config(cfg, reports, zero_swap=zero_swap)

    for bname, rep in reports.items():
        hw = rep["hw"]
        gpu_s = hw["gpu"] or "CPU only"
        vram_s = f"{hw['vram_gb']:.1f} GB VRAM" if hw["vram_gb"] else "no dedicated VRAM"
        ram_s = f"{hw['ram_gb']:.1f} GB RAM" if hw["ram_gb"] else "RAM unknown"
        b_upd = backend_updates.get(bname, {})
        nrole = b_upd.get("node_role") or get_node_role(cfg, bname)
        print(
            f"\n--- {bname} [{nrole}] ({gpu_s} | {vram_s} | {ram_s} | "
            f"max_conc={b_upd.get('max_concurrency', 1)}) ---"
        )
        if not rep["models"]:
            print("  No models installed.")
        for m in rep["models"]:
            opts = recommend_options(hw, m)
            caps = []
            if m["has_tools"]:
                caps.append("tools")
            if m["is_coder"]:
                caps.append("coder")
            if m["is_reasoner"]:
                caps.append("reasoner")
            tps_s = f" | {m['tps']:.1f} tok/s" if m.get("tps") else ""
            cap_s = ",".join(caps) if caps else "chat"
            print(
                f"  - {m['name']:34s} {m['params_b']:4.1f}B ({m['size_gb']:4.1f} GB) "
                f"[{cap_s:12s}] -> rec ctx={opts['num_ctx']}{tps_s}"
            )
        if pull_tips.get(bname):
            print(f"  Tip: recommended pulls for this hardware -> {', '.join(pull_tips[bname])}")

    print("\n--- Recommended roles ---")
    for rname, rinfo in roles.items():
        opts = rinfo.get("options", {})
        tier = rinfo.get("tier", "-")
        print(f"  {rname:18s} [{tier:5s}] -> {rinfo['backend']:10s} : {rinfo['model']:26s} opts={opts}")

    print("\n--- Recommended pools ---")
    for pname, pinfo in pools.items():
        print(f"  {pname:18s} [{pinfo['strategy']:10s}] -> {', '.join(pinfo['targets'])}")

    if not getattr(args, "apply", False):
        print("\n[preview] No changes written. Run 'llm-stack auto --apply' (or 'llm-stack sync --auto') to apply.")
        return True

    # Apply cleanly: replace/merge recommended roles & pools while preserving offline nodes and pruning stale auto-roles
    if getattr(args, "replace", False):
        cfg["roles"] = roles
        cfg["pools"] = pools
    else:
        existing_roles = cfg.setdefault("roles", {})
        probed_backends = set(reports.keys())
        offline_enabled = {
            bn
            for bn, bi in (cfg.get("backends") or {}).items()
            if is_enabled(bi) and bn not in probed_backends
        }

        # Prune stale auto-generated roles (identified by 'tier') on probed backends that changed class
        pruned_roles = []
        for rname in list(existing_roles.keys()):
            rinfo = existing_roles[rname]
            if (
                isinstance(rinfo, dict)
                and rinfo.get("backend") in probed_backends
                and rinfo.get("tier")
                and rname not in roles
            ):
                del existing_roles[rname]
                pruned_roles.append(rname)
        existing_roles.update(roles)

        existing_pools = cfg.setdefault("pools", {})
        preserved_offline = []
        for pname, new_pool in pools.items():
            merged_targets = list(new_pool.get("targets") or [])
            prev_pool = existing_pools.get(pname)
            if isinstance(prev_pool, dict) and offline_enabled:
                for prev_t in prev_pool.get("targets") or []:
                    if prev_t in merged_targets:
                        continue
                    prev_b = None
                    if prev_t in existing_roles:
                        prev_b = existing_roles[prev_t].get("backend")
                    elif "/" in prev_t:
                        prev_b = prev_t.split("/", 1)[0]
                    if prev_b in offline_enabled:
                        merged_targets.append(prev_t)
                        if prev_t not in preserved_offline:
                            preserved_offline.append(prev_t)
            updated_pool = dict(new_pool)
            updated_pool["targets"] = merged_targets
            existing_pools[pname] = updated_pool

        if pruned_roles:
            print(f"\n[info] Replaced stale auto-configured role(s): {', '.join(pruned_roles)}")
        if preserved_offline:
            print(f"[info] Preserved offline node target(s) in pools: {', '.join(preserved_offline)}")

    cfg.setdefault("orchestration_mode", "parent-first")
    for bname, b_upd in backend_updates.items():
        if bname in cfg.get("backends", {}):
            for k, v in b_upd.items():
                if k == "description" and cfg["backends"][bname].get("description"):
                    continue
                cfg["backends"][bname][k] = v

    save_config(cfg)
    print(f"\n[saved] Updated {CONFIG_PATH} with {len(roles)} role(s) and {len(pools)} pool(s).")
    return True


def cmd_sync(args):
    """One-command full cluster sync: optional hardware auto-config -> bake num_ctx -> sync OpenCode."""
    import types
    from .nodes import cmd_model_sync_ctx
    from .opencode import cmd_opencode_init

    dry_run = getattr(args, "dry_run", False)
    if getattr(args, "auto", False):
        auto_args = types.SimpleNamespace(
            apply=not dry_run,
            replace=getattr(args, "replace", False),
            bench=getattr(args, "bench", False),
            multi_model=getattr(args, "multi_model", False),
        )
        ok = cmd_auto(auto_args)
        if not ok:
            return
        print()

    if not getattr(args, "no_ctx", False):
        print("=== SYNCING BAKED CONTEXT LENGTHS (/v1) ===")
        ctx_args = types.SimpleNamespace(role=None, update_config=True, dry_run=dry_run)
        cmd_model_sync_ctx(ctx_args)
        print()

    if not getattr(args, "no_opencode", False):
        print("=== SYNCING OPENCODE INTEGRATION ===")
        oc_args = types.SimpleNamespace(
            config_dir=getattr(args, "config_dir", None),
            model=None,
            small_model=None,
            plan_model=None,
            keep_default_model=getattr(args, "keep_default_model", False),
            hybrid=getattr(args, "hybrid", False),
            local_primary=getattr(args, "local_primary", False),
            no_agents=False,
            no_commands=False,
            no_skill=False,
            no_permissions=False,
            reset_permissions=False,
            no_reload=getattr(args, "no_reload", False),
            dry_run=dry_run,
        )
        cmd_opencode_init(oc_args)
