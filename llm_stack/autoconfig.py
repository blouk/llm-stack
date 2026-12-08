"""Hardware-aware node probing, optimal model/context selection, and automatic cluster configuration."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import time

from .core import (
    CONFIG_PATH,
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
    '    [ "${vb:-0}" -gt 0 ] 2>/dev/null && echo "DRM_VRAM_B=$vb" && break; '
    '  fi; '
    'done; '
    'if command -v lspci >/dev/null 2>&1; then '
    '  gpu=$(lspci 2>/dev/null | grep -iE "vga|3d|display" | head -n1 | sed "s/^[^:]*: //"); '
    '  [ -n "$gpu" ] && echo "PCI_GPU=$gpu"; '
    'fi'
)


def parse_hardware_probe(output):
    """Parse key=value lines emitted by _HW_PROBE_SH into a normalized hardware dict."""
    hw = {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "cpu"}
    pci_gpu = None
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
        elif line.startswith("DRM_VRAM_B=") and hw["vram_gb"] == 0.0:
            try:
                vram_b = int(line.split("=", 1)[1].strip())
                if vram_b > 0:
                    hw["vram_gb"] = round(vram_b / (1024 ** 3), 1)
                    hw["gpu_vendor"] = "amd"
            except ValueError:
                pass
        elif line.startswith("PCI_GPU="):
            raw_pci = line.split("=", 1)[1].strip()
            pci_gpu = re.sub(r"^[0-9a-fA-F:.]+\s+[^:]+:\s*", "", raw_pci)

    if not hw["gpu"] and pci_gpu:
        hw["gpu"] = pci_gpu
        low = pci_gpu.lower()
        if "nvidia" in low:
            hw["gpu_vendor"] = "nvidia"
        elif "amd" in low or "radeon" in low or "ati" in low:
            hw["gpu_vendor"] = "amd"
    return hw


def probe_node_hardware(binfo):
    """Detect GPU, VRAM, and system RAM for a local or SSH backend (best effort)."""
    btype = binfo.get("type", "http")
    if btype == "local":
        cmd = ["sh", "-c", _HW_PROBE_SH]
    elif btype == "ssh":
        ssh_host = binfo.get("ssh_host")
        if not ssh_host:
            return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(binfo["ssh_port"])]
        cmd += [ssh_host, _HW_PROBE_SH]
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
    if ":" not in name:
        return name.lower()
    repo, tag = name.split(":", 1)
    tag_clean = re.sub(r"-\d+k$", "", tag.lower())
    if re.fullmatch(r"\d+k", tag_clean):
        tag_clean = "latest"
    return f"{repo.lower()}:{tag_clean}"


def _infer_has_tools(capabilities, model_name, family=""):
    """Determine if a model supports reliable OpenAI/Ollama tool calling."""
    low = f"{model_name} {family}".lower()
    if "embed" in low or "deepseek-r1" in low or "uncensored" in low:
        return False
    if capabilities:
        return "tools" in [c.lower() for c in capabilities]
    return any(tok in low for tok in ("qwen3", "qwen2.5", "glm", "llama3.1", "llama3.2", "llama3.3", "mistral", "ministral"))


def probe_node_models(burl, bench=False, hw=None):
    """Query /api/tags + /api/show on a backend and return deduplicated model metadata."""
    tags = http_get_json(f"{burl.rstrip('/')}/api/tags", timeout=3.0)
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

    # Deduplicate clones sharing the same base_key (prefer baked variant matching hardware's recommended num_ctx)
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
                has_baked = 1 if bctx else 0
                return (exact_match, has_baked, -(abs((bctx or 0) - (rec_ctx or 16384))))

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
            for m in models:
                m["tps"] = round(tps, 1)
        except Exception:
            pass

    return models


def recommend_options(hw, model_info):
    """Choose safe num_ctx and num_batch options given hardware VRAM/RAM and model size."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    size = model_info.get("size_gb", 4.5)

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


def build_recommended_config(cfg, node_reports):
    """
    Build recommended roles and pools from probed node reports.
    Returns (roles_dict, pools_dict, descriptions_dict, pull_tips_dict).
    """
    backends = cfg.get("backends", {})
    sorted_nodes = sorted(
        node_reports.items(),
        key=lambda item: _node_tier_score(item[0], backends.get(item[0], {}), item[1]["hw"], item[1]["models"]),
        reverse=True,
    )

    roles = {}
    descriptions = {}
    pull_tips = {}

    agent_candidates = []      # (sort_key, role_name)
    code_candidates = []       # (sort_key, role_name)
    architect_candidates = []  # (sort_key, role_name)
    fast_candidates = []       # (sort_key, role_name)

    for rank_idx, (bname, rep) in enumerate(sorted_nodes):
        binfo = backends.get(bname, {})
        hw = rep["hw"]
        models = [m for m in rep["models"] if not m["is_uncensored"]]
        pull_tips[bname] = suggest_pulls_for_hardware(hw, models)
        if not binfo.get("description"):
            desc = _format_hw_desc(hw, binfo)
            if desc:
                descriptions[bname] = desc

        if not models:
            continue

        is_local = binfo.get("type") == "local"
        used_models = {}

        def _add_role(rname, model_info, desc):
            opts = recommend_options(hw, model_info)
            roles[rname] = {
                "backend": bname,
                "model": model_info["name"],
                "description": desc,
                "options": opts,
            }
            used_models[model_info["name"]] = (rname, opts)
            return rname, opts

        # 1. Agent role (tool-capable >= 7B, non-reasoner, prefers qwen3 / glm-4)
        agent_pool = [m for m in models if m["has_tools"] and m["params_b"] >= 7.0 and not m["is_reasoner"]]
        if agent_pool:
            best_agent = max(
                agent_pool,
                key=lambda m: (
                    not m["is_coder"],  # prefer general tool-calling models (qwen3, glm-4) over coder-only
                    "qwen3" in m["name"].lower() or "glm" in m["name"].lower(),
                    recommend_options(hw, m)["num_ctx"],
                    m["params_b"],
                ),
            )
            rname = "chat-general" if is_local else f"{bname}-agent"
            rname, opts = _add_role(
                rname,
                best_agent,
                f"Tool-calling agent ({best_agent['params_b']:.0f}B, ctx={opts_ctx_label(hw, best_agent)}) on {bname}",
            )
            agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, best_agent["params_b"]), rname))

        # 2. Coder role (prefers 7B-10B VRAM-resident coder model)
        coder_pool = [m for m in models if m["is_coder"] and 5.0 <= m["params_b"] <= 11.0]
        if coder_pool:
            best_coder = max(coder_pool, key=lambda m: (m["params_b"], recommend_options(hw, m)["num_ctx"]))
            rname = "code-fast" if is_local else f"{bname}-coder"
            rname, opts = _add_role(
                rname,
                best_coder,
                f"Fast coding worker ({best_coder['params_b']:.0f}B) on {bname}",
            )
            code_candidates.append(((-rank_idx, best_coder["params_b"]), rname))

        # 3. Architect / deep role (>= 13B or 30B MoE, non-reasoner)
        arch_pool = [m for m in models if m["params_b"] >= 13.0 and not m["is_reasoner"]]
        if arch_pool:
            best_arch = max(arch_pool, key=lambda m: (m["params_b"], m["is_coder"], m["has_tools"]))
            if best_arch["name"] in used_models:
                rname, opts = used_models[best_arch["name"]]
            else:
                rname = "architect-14b" if best_arch["params_b"] < 20.0 and "architect-14b" not in roles else f"{bname}-deep"
                rname, opts = _add_role(
                    rname,
                    best_arch,
                    f"Deep planning & code review ({best_arch['params_b']:.0f}B) on {bname}",
                )
            architect_candidates.append(((best_arch["params_b"], opts["num_ctx"], -rank_idx), rname))

        # 4. Fast / lightweight role (<= 4.5B for titles & tiny tasks)
        fast_pool = [m for m in models if m["params_b"] <= 4.5]
        if fast_pool:
            best_fast = max(fast_pool, key=lambda m: (m["has_tools"], m["params_b"]))
            rname = f"{bname}-fast"
            rname, _ = _add_role(
                rname,
                best_fast,
                f"Fast lightweight model ({best_fast['params_b']:.0f}B) on {bname}",
            )
            fast_candidates.append(((-rank_idx, best_fast["has_tools"], best_fast["params_b"]), rname))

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
    fast_targets = _ordered_unique(fast_candidates)

    # Ensure sensible fallbacks across pools
    if not agent_targets and code_targets:
        agent_targets = list(code_targets[:2])
    if not code_targets and agent_targets:
        code_targets = list(agent_targets[:2])
    for fallback in agent_targets:
        if fallback not in arch_targets:
            arch_targets.append(fallback)
    for fallback in agent_targets[:1]:
        if fallback not in fast_targets:
            fast_targets.append(fallback)

    pools = {}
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
    if fast_targets:
        pools["auto-fast"] = {
            "strategy": "least-busy",
            "targets": fast_targets,
            "description": "Auto-configured lightweight pool for titles and quick tasks",
        }

    return roles, pools, descriptions, pull_tips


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
        hw = probe_node_hardware(binfo)
        models = probe_node_models(binfo["url"], bench=bench, hw=hw)
        return bname, hw, models

    with ThreadPoolExecutor(max_workers=len(enabled)) as pool:
        futs = [pool.submit(_probe_one, name, binfo) for name, binfo in enabled]
        for fut in as_completed(futs):
            bname, hw, models = fut.result()
            if models is not None:
                reports[bname] = {"hw": hw, "models": models}
            else:
                print(f"[skip] Node '{bname}' offline (not included in auto-config)")
    return reports


def cmd_auto(args):
    """Probe hardware + installed models and recommend or apply optimal roles and pools."""
    cfg = load_config()
    print("=== HARDWARE & MODEL AUTO-DISCOVERY ===")
    reports = probe_cluster(cfg, bench=getattr(args, "bench", False))
    if not reports:
        print("Error: no online backends found. Start your stack with 'llm-stack start'.")
        return False

    roles, pools, descriptions, pull_tips = build_recommended_config(cfg, reports)

    for bname, rep in reports.items():
        hw = rep["hw"]
        gpu_s = hw["gpu"] or "CPU only"
        vram_s = f"{hw['vram_gb']:.1f} GB VRAM" if hw["vram_gb"] else "no dedicated VRAM"
        ram_s = f"{hw['ram_gb']:.1f} GB RAM" if hw["ram_gb"] else "RAM unknown"
        print(f"\n--- {bname} ({gpu_s} | {vram_s} | {ram_s}) ---")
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
        print(f"  {rname:18s} -> {rinfo['backend']:10s} : {rinfo['model']:30s} opts={opts}")

    print("\n--- Recommended pools ---")
    for pname, pinfo in pools.items():
        print(f"  {pname:18s} [{pinfo['strategy']:10s}] -> {', '.join(pinfo['targets'])}")

    if not getattr(args, "apply", False):
        print("\n[preview] No changes written. Run 'llm-stack auto --apply' (or 'llm-stack sync --auto') to apply.")
        return True

    # Apply cleanly: replace/merge recommended roles & pools (preserve unrelated custom roles unless --replace)
    if getattr(args, "replace", False):
        cfg["roles"] = roles
        cfg["pools"] = pools
    else:
        cfg.setdefault("roles", {}).update(roles)
        cfg.setdefault("pools", {}).update(pools)

    for bname, desc in descriptions.items():
        if bname in cfg.get("backends", {}) and not cfg["backends"][bname].get("description"):
            cfg["backends"][bname]["description"] = desc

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
