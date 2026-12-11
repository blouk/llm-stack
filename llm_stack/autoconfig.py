"""Zero-Swap & Multi-Model cluster configuration planner and `auto` / `sync` CLI workflows."""

from .core import (
    CONFIG_PATH,
    base_model_key as _base_model_key,
    get_node_role,
    get_parent_backend,
    http_get_json,
    http_post_json,
    is_enabled,
    load_config,
    save_config,
)
from .model_catalog import infer_has_tools as _infer_has_tools
from .probe import (
    parse_hardware_probe,
    parse_param_size,
    probe_cluster,
    probe_node_hardware,
    probe_node_models,
    recommend_options,
    suggest_pulls_for_hardware,
)


def _node_tier_score(bname, binfo, hw, models):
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
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    if vram >= 15.0:
        return {"max_concurrency": 2, "vram_constrained": False}
    if vram >= 3.0:
        return {"max_concurrency": 1, "vram_constrained": True}
    return {"max_concurrency": 1, "vram_constrained": ram < 20.0}


def opts_ctx_label(hw, model_info):
    return recommend_options(hw, model_info)["num_ctx"]


def build_recommended_config(cfg, node_reports, zero_swap=True):
    """
    Build recommended roles, pools, backend tuning, and pull tips from probed node reports.
    In zero_swap mode (default), pins 1 resident warm model per VRAM-constrained machine.
    """
    backends = cfg.get("backends", {})
    parent_node = get_parent_backend(cfg)

    def _node_rank_key(item):
        bname, rep = item
        return (1 if bname == parent_node else 0, _node_tier_score(bname, backends.get(bname, {}), rep["hw"], rep["models"]))

    sorted_nodes = sorted(node_reports.items(), key=_node_rank_key, reverse=True)
    roles, backend_updates, pull_tips = {}, {}, {}

    all_smart_roles, agent_candidates, code_candidates = [], [], []
    architect_candidates, explore_candidates, compaction_candidates, fast_candidates = [], [], [], []
    primary_node = parent_node if parent_node in node_reports else (sorted_nodes[0][0] if sorted_nodes else None)

    for rank_idx, (bname, rep) in enumerate(sorted_nodes):
        binfo = backends.get(bname, {})
        hw = rep["hw"]
        models = [m for m in rep["models"] if not m["is_uncensored"]]
        pull_tips[bname] = suggest_pulls_for_hardware(hw, models)

        b_upd = dict(_backend_tuning(hw))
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
        vram, ram = hw.get("vram_gb", 0.0), hw.get("ram_gb", 0.0)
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
            unprobed_http = hw.get("gpu_vendor") == "unknown" and vram == 0.0 and ram == 0.0
            is_deep_node = (not is_primary) and bool(arch_pool) and (ram >= 24.0 or vram >= 14.0 or unprobed_http)
            if is_primary and agent_pool:
                chosen = max(
                    agent_pool,
                    key=lambda m: (
                        not m["is_coder"],
                        any(fam in m["name"].lower() for fam in ("qwen4", "qwen3", "glm")),
                        recommend_options(hw, m)["num_ctx"],
                        m["params_b"],
                    ),
                )
                rname = "chat-general" if (is_local and "chat-general" not in roles) else f"{bname}-agent"
                rname, opts = _add_role(
                    rname, chosen, "agent",
                    f"Zero-swap resident primary agent ({chosen['params_b']:.0f}B, ctx={opts_ctx_label(hw, chosen)}) on {bname}",
                )
                agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
                explore_candidates.append(((0, -rank_idx, chosen["params_b"]), rname))
                compaction_candidates.append(((opts["num_ctx"] >= 16384, 0, chosen["params_b"]), rname))
                fast_candidates.append(((0, -rank_idx, chosen["params_b"]), rname))
            elif is_deep_node:
                chosen = max(arch_pool, key=lambda m: (m["params_b"], m["has_tools"], m["is_coder"]))
                rname, opts = _add_role(
                    f"{bname}-deep", chosen, "deep",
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
                    rname, chosen, "coder",
                    f"Zero-swap resident parallel coder/explore worker ({chosen['params_b']:.0f}B) on {bname}",
                )
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
                explore_candidates.append(((2 if not is_primary else 1, -rank_idx, chosen["params_b"]), rname))
                fast_candidates.append(((1 if not is_primary else 0, -rank_idx, chosen["params_b"]), rname))
                if chosen["has_tools"]:
                    agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
            elif fast_pool:
                chosen = max(fast_pool, key=lambda m: (m["has_tools"], m["params_b"]))
                rname, _ = _add_role(
                    f"{bname}-fast", chosen, "fast",
                    f"Zero-swap resident fast worker ({chosen['params_b']:.0f}B) on {bname}",
                )
                fast_candidates.append(((2, -rank_idx, chosen["params_b"]), rname))
                explore_candidates.append(((1, -rank_idx, chosen["params_b"]), rname))
            else:
                chosen = max(models, key=lambda m: (m["has_tools"], not m["is_reasoner"], m["params_b"]))
                rname, opts = _add_role(f"{bname}-main", chosen, "agent", f"Resident model ({chosen['params_b']:.0f}B) on {bname}")
                agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, chosen["params_b"]), rname))
                code_candidates.append(((-rank_idx, chosen["params_b"]), rname))
            continue

        if agent_pool:
            best_agent = max(
                agent_pool,
                key=lambda m: (
                    not m["is_coder"],
                    any(fam in m["name"].lower() for fam in ("qwen4", "qwen3", "glm")),
                    recommend_options(hw, m)["num_ctx"],
                    m["params_b"],
                ),
            )
            rname = "chat-general" if (is_local and "chat-general" not in roles) else f"{bname}-agent"
            rname, opts = _add_role(
                rname, best_agent, "agent",
                f"Tool-calling agent ({best_agent['params_b']:.0f}B, ctx={opts_ctx_label(hw, best_agent)}) on {bname}",
            )
            agent_candidates.append(((opts["num_ctx"] >= 16384, -rank_idx, best_agent["params_b"]), rname))
            compaction_candidates.append(((opts["num_ctx"] >= 16384, 1 if not is_primary else 0, best_agent["params_b"]), rname))

        if coder_pool:
            best_coder = max(coder_pool, key=lambda m: (m["params_b"], recommend_options(hw, m)["num_ctx"]))
            rname = "code-fast" if (is_local and "code-fast" not in roles) else f"{bname}-coder"
            rname, _ = _add_role(rname, best_coder, "coder", f"Fast coding worker ({best_coder['params_b']:.0f}B) on {bname}")
            code_candidates.append(((-rank_idx, best_coder["params_b"]), rname))
            explore_candidates.append(((2 if not is_primary else 0, -rank_idx, best_coder["params_b"]), rname))

        if arch_pool:
            best_arch = max(arch_pool, key=lambda m: (m["params_b"], m["is_coder"], m["has_tools"]))
            if best_arch["name"] in used_models:
                rname, opts, _ = used_models[best_arch["name"]]
                roles[rname]["tier"] = "deep"
            else:
                rname = "architect-14b" if best_arch["params_b"] < 20.0 and "architect-14b" not in roles else f"{bname}-deep"
                rname, opts = _add_role(rname, best_arch, "deep", f"Deep planning & code review ({best_arch['params_b']:.0f}B) on {bname}")
            architect_candidates.append(((best_arch["params_b"], opts["num_ctx"], -rank_idx), rname))
            compaction_candidates.append(((opts["num_ctx"] >= 16384, 2, best_arch["params_b"]), rname))

        if fast_pool:
            best_fast = max(fast_pool, key=lambda m: (m["has_tools"], m["params_b"]))
            rname, _ = _add_role(f"{bname}-fast", best_fast, "fast", f"Fast lightweight model ({best_fast['params_b']:.0f}B) on {bname}")
            fast_candidates.append(((2 if not is_primary else 0, -rank_idx, best_fast["params_b"]), rname))
            explore_candidates.append(((1 if not is_primary else 0, -rank_idx, best_fast["params_b"]), rname))

    def _ordered_unique(items):
        out, seen = [], set()
        for _, rname in sorted(items, key=lambda x: x[0], reverse=True):
            if rname not in seen:
                seen.add(rname)
                out.append(rname)
        return out

    agent_16k = [item for item in agent_candidates if item[0][0]]
    agent_targets = _ordered_unique(agent_16k if agent_16k else agent_candidates)
    code_targets = _ordered_unique(code_candidates)
    arch_targets = _ordered_unique(architect_candidates)
    explore_targets = _ordered_unique(explore_candidates)
    compaction_16k = [item for item in compaction_candidates if item[0][0]]
    compaction_targets = _ordered_unique(compaction_16k if compaction_16k else compaction_candidates)
    fast_targets = _ordered_unique(fast_candidates)
    smart_targets = _ordered_unique(all_smart_roles)

    if not agent_targets and code_targets:
        agent_targets = list(code_targets[:2])
    if not code_targets and agent_targets:
        code_targets = list(agent_targets[:2])
    for fb in agent_targets:
        if fb not in arch_targets:
            arch_targets.append(fb)
        if fb not in compaction_targets:
            compaction_targets.append(fb)
    for fb in code_targets:
        if fb not in explore_targets:
            explore_targets.append(fb)
    for fb in agent_targets[:1]:
        if fb not in fast_targets:
            fast_targets.append(fb)

    pools = {}
    for pname, targets, strategy, desc in (
        ("auto", smart_targets, "smart", "Smart cache-aware meta-router (KV affinity, VRAM warm, ctx/tools filter & intent fit)"),
        ("auto-agent", agent_targets, "failover", "Auto-configured tool-calling agent pool (16k+ preferred, failover)"),
        ("auto-code", code_targets, "fastest", "Auto-configured coding pool ranked by real latency (fastest)"),
        ("auto-architect", arch_targets, "failover", "Auto-configured deep planning & review pool (largest model with failover)"),
        ("auto-explore", explore_targets, "fastest", "Offloaded parallel search/explore pool (prefers secondary GPU to protect primary VRAM)"),
        ("auto-compaction", compaction_targets, "failover", "Long-context compaction pool (prefers high-RAM 16k+ node to keep primary KV cache hot)"),
        ("auto-fast", fast_targets, "least-busy", "Auto-configured lightweight pool for titles, summaries, and quick tasks"),
    ):
        if targets:
            pools[pname] = {"strategy": strategy, "targets": targets, "description": desc}

    return roles, pools, backend_updates, pull_tips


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
        print(f"\n--- {bname} [{nrole}] ({gpu_s} | {vram_s} | {ram_s} | max_conc={b_upd.get('max_concurrency', 1)}) ---")
        if not rep["models"]:
            print("  No models installed.")
        for m in rep["models"]:
            opts = recommend_options(hw, m)
            caps = _role_caps_list(m)
            tps_s = f" | {m['tps']:.1f} tok/s" if m.get("tps") else ""
            cap_s = ",".join(caps) if caps else "chat"
            print(f"  - {m['name']:34s} {m['params_b']:4.1f}B ({m['size_gb']:4.1f} GB) [{cap_s:12s}] -> rec ctx={opts['num_ctx']}{tps_s}")
        if pull_tips.get(bname):
            print(f"  Tip: recommended pulls for this hardware -> {', '.join(pull_tips[bname])}")

    print("\n--- Recommended roles ---")
    for rname, rinfo in roles.items():
        print(f"  {rname:18s} [{rinfo.get('tier', '-'):5s}] -> {rinfo['backend']:10s} : {rinfo['model']:26s} opts={rinfo.get('options', {})}")
    print("\n--- Recommended pools ---")
    for pname, pinfo in pools.items():
        print(f"  {pname:18s} [{pinfo['strategy']:10s}] -> {', '.join(pinfo['targets'])}")

    if not getattr(args, "apply", False):
        print("\n[preview] No changes written. Run 'llm-stack auto --apply' (or 'llm-stack sync --auto') to apply.")
        return True

    if getattr(args, "replace", False):
        cfg["roles"] = roles
        cfg["pools"] = pools
    else:
        existing_roles = cfg.setdefault("roles", {})
        probed_backends = set(reports.keys())
        offline_enabled = {bn for bn, bi in (cfg.get("backends") or {}).items() if is_enabled(bi) and bn not in probed_backends}

        pruned_roles = []
        for rname in list(existing_roles.keys()):
            rinfo = existing_roles[rname]
            if isinstance(rinfo, dict) and rinfo.get("backend") in probed_backends and rinfo.get("tier") and rname not in roles:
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
                    prev_b = existing_roles[prev_t].get("backend") if prev_t in existing_roles else (prev_t.split("/", 1)[0] if "/" in prev_t else None)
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
        if not cmd_auto(auto_args):
            return
        print()

    if not getattr(args, "no_ctx", False):
        print("=== SYNCING BAKED CONTEXT LENGTHS (/v1) ===")
        cmd_model_sync_ctx(types.SimpleNamespace(role=None, update_config=True, dry_run=dry_run))
        print()

    if not getattr(args, "no_opencode", False):
        print("=== SYNCING OPENCODE INTEGRATION ===")
        cmd_opencode_init(
            types.SimpleNamespace(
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
        )
