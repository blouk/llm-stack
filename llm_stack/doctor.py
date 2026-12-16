"""Cluster observability, runtime stats, log viewer, and interactive Ollama engine doctor."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
import shlex
import subprocess
import sys

from .core import (
    LOG_DIR,
    get_backend_engine,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_get_json,
    http_is_up,
    http_post_json,
    is_enabled,
    load_config,
    router_is_up,
    router_url,
)
from .lifecycle import _nodes_attr, ordered_backends_parent_first
from .model_catalog import options_match_baked, parse_baked_params, parse_quant_quality
from .registry import count_enabled_pool_targets, resolve_target_meta


def cmd_status():
    cfg = _nodes_attr("load_config", load_config)()
    rurl = router_url(cfg)
    r_up = _nodes_attr("router_is_up", router_is_up)(rurl)
    parent_b = get_parent_backend(cfg)
    orch_mode = get_orchestration_mode(cfg)

    print("=== LLM STACK STATUS ===")
    print(f"Router API ({rurl}) : {'UP' if r_up else 'DOWN'}")
    print(f"Topology             : parent={parent_b} | mode={orch_mode}\n")

    ordered_nodes = ordered_backends_parent_first(cfg)
    child_names = [n for n, _, r in ordered_nodes if r == "child"]

    enabled_nodes = [(n, b) for n, b, _ in ordered_nodes if is_enabled(b) and b.get("url")]
    probed = {}
    if enabled_nodes:
        get_fn = _nodes_attr("http_get_json", http_get_json)

        def _probe_status(bname, binfo):
            burl = binfo["url"].rstrip("/")
            if get_backend_engine(binfo) == "llama.cpp":
                v1 = get_fn(f"{burl}/v1/models")
                if not isinstance(v1, dict) or not isinstance(v1.get("data"), list):
                    return bname, None, None
                m_list = [{"name": m.get("id")} for m in v1["data"] if isinstance(m, dict) and m.get("id")]
                return bname, {"models": m_list}, {"models": m_list}
            tags = get_fn(f"{burl}/api/tags")
            ps = get_fn(f"{burl}/api/ps") if tags is not None else None
            return bname, tags, ps

        with ThreadPoolExecutor(max_workers=len(enabled_nodes)) as pool:
            futs = [pool.submit(_probe_status, n, b) for n, b in enabled_nodes]
            for fut in as_completed(futs):
                try:
                    bn, tags, ps = fut.result()
                    probed[bn] = (tags, ps)
                except Exception:
                    pass

    for name, binfo, nrole in ordered_nodes:
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo.get("url", "-")
        desc = binfo.get("description", "")
        prefix = "" if nrole == "parent" else ("└── " if name == child_names[-1] else "├── ")

        if not enabled:
            print(f"{prefix}--- {name} [{nrole} | {btype} | DISABLED] ({url}) ---")
            if desc:
                print(f"  Info : {desc}")
            print("  (disabled)")
            continue

        tags, ps = probed.get(name, (None, None))
        print(f"{prefix}--- {name} [{nrole} | {btype} | {'UP' if tags is not None else 'DOWN'}] ({url}) ---")
        if desc:
            print(f"  Info : {desc}")
        if tags is None:
            print("  (offline)")
            continue
        names = [m["name"] for m in tags.get("models", [])]
        print(f"  Installed models ({len(names)}) : {', '.join(names) if names else 'none'}")
        loaded = (ps or {}).get("models", [])
        if loaded:
            for m in loaded:
                size_gb = m.get("size", 0) / (1024**3)
                vram_gb = m.get("size_vram", 0) / (1024**3)
                pct = (vram_gb / size_gb * 100) if size_gb > 0 else 0
                print(f"  Loaded in memory  : {m['name']} ({size_gb:.1f} GB total, {vram_gb:.1f} GB VRAM = {pct:.0f}% GPU)")
        else:
            print("  Loaded in memory  : none (cold)")

    print(f"\n--- Available roles on {rurl} ---")
    backends = cfg.get("backends", {})
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo.get("backend", "?")
        flag = "" if (bname in backends and is_enabled(backends[bname])) else " [BACKEND DISABLED]"
        ctx = rinfo.get("options", {}).get("num_ctx", "-")
        print(f"  {rname:15s} -> {bname:10s} : {rinfo.get('model', '?')} (ctx={ctx}){flag}")

    pools = cfg.get("pools", {})
    if pools:
        print(f"\n--- Load-balanced pools on {rurl} ---")
        for pname, pinfo in pools.items():
            strategy = pinfo.get("strategy", "least-busy")
            targets = pinfo.get("targets", [])
            active = count_enabled_pool_targets(cfg, pinfo)
            flag = "" if active > 0 else " [NO ENABLED TARGETS]"
            print(f"  {pname:15s} [{strategy:11s}] -> {', '.join(targets)} ({active}/{len(targets)} enabled){flag}")


def _probe_ollama_env(binfo):
    """Best-effort inspection of Ollama engine env flags on local, SSH, or SSH-annotated HTTP nodes."""
    btype = binfo.get("type", "http")
    ssh_host = (binfo.get("ssh_host") or "").strip()
    probe_sh = (
        'pid=$(pgrep -f "[o]llama serve" 2>/dev/null | head -n1); '
        '[ -z "$pid" ] && pid=$(pgrep -x ollama 2>/dev/null | head -n1); '
        'if [ -n "$pid" ] && [ -r "/proc/$pid/environ" ]; then '
        '  tr "\\0" "\\n" < "/proc/$pid/environ" | grep -E "^(OLLAMA_|HSA_|ROCR_|GGML_VK_)" || true; '
        'elif command -v systemctl >/dev/null 2>&1; then '
        '  systemctl show ollama -p Environment 2>/dev/null || true; '
        'fi'
    )
    if btype == "local":
        cmd = ["sh", "-c", probe_sh]
    elif (btype == "ssh" or ssh_host) and ssh_host:
        if ssh_host.startswith("-"):
            return None
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(int(binfo["ssh_port"]))]
        cmd += ["--", ssh_host, probe_sh]
    else:
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        if proc.returncode != 0:
            return None
        env_map = {}
        env_prefixes = ("OLLAMA_", "HSA_", "ROCR_", "GGML_VK_")
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("Environment="):
                raw_env = line[len("Environment=") :]
                try:
                    tokens = shlex.split(raw_env)
                except ValueError:
                    tokens = raw_env.split()
                for tok in tokens:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k.startswith(env_prefixes):
                            env_map[k] = v.strip('"')
            elif "=" in line:
                k, v = line.split("=", 1)
                if k.startswith(env_prefixes):
                    env_map[k] = v.strip()
        return env_map
    except Exception:
        return None


def _looks_like_amd_node(binfo):
    desc = str(binfo.get("description") or "").lower()
    return any(tok in desc for tok in ("amd", "radeon", "rx ", "hawkpoint", "rdna", "vulkan"))


def cmd_doctor(fix=False):
    """Audit Ollama engine settings, baked `/v1` Modelfile parameters (`num_ctx`, `num_batch`), and topology."""
    cfg = _nodes_attr("load_config", load_config)()
    get_fn = _nodes_attr("http_get_json", http_get_json)
    is_up_fn = _nodes_attr("http_is_up", http_is_up)
    post_fn = _nodes_attr("http_post_json", http_post_json)
    rurl = router_url(cfg)
    print("=== LLM-STACK CLUSTER DOCTOR ===\n")

    stats = get_fn(f"{rurl}/stats", timeout=2.5)
    if stats:
        print(f"[OK]   Router {rurl} is UP (uptime {int(stats.get('uptime_s', 0))}s, affinity sessions: {stats.get('affinity_sessions', 0)})")
    elif is_up_fn(f"{rurl}/health"):
        print(f"[WARN] Router {rurl} is UP on an older build without /stats — run 'llm-stack restart'")
    else:
        print(f"[WARN] Router {rurl} is DOWN — run 'llm-stack start'")

    print("\n--- Node Engine Audit (Flash Attention, KV Cache q8_0, GPU Accel, Keep-Alive) ---")
    needs_systemd_tip = []
    offline_backends = set()
    for bname, binfo in cfg.get("backends", {}).items():
        if not is_enabled(binfo):
            print(f"  [skip] {bname:12s} disabled")
            continue
        burl = (binfo.get("url") or "").rstrip("/")
        if not burl:
            print(f"  [WARN] {bname:12s} missing url")
            continue
        engine = get_backend_engine(binfo)
        if engine == "llama.cpp":
            models_v1 = get_fn(f"{burl}/v1/models", timeout=2.0)
            if models_v1 is None and not is_up_fn(f"{burl}/health"):
                offline_backends.add(bname)
                print(f"  [ERR]  {bname:12s} offline ({burl}) [llama.cpp]")
                continue
            props = get_fn(f"{burl}/props", timeout=2.0) or {}
            slots = props.get("total_slots") or len(get_fn(f"{burl}/slots", timeout=1.5) or []) or "?"
            n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or "?"
            m_ids = [m.get("id") for m in ((models_v1 or {}).get("data") or []) if isinstance(m, dict) and m.get("id")]
            print(f"  [OK]   {bname:12s} [llama.cpp] models={', '.join(m_ids) or '-'} | n_ctx={n_ctx} | slots={slots}")
            continue

        if not is_up_fn(f"{burl}/api/version"):
            offline_backends.add(bname)
            print(f"  [ERR]  {bname:12s} offline ({burl})")
            continue
        env_map = _probe_ollama_env(binfo)
        if env_map is None:
            print(f"  [INFO] {bname:12s} online (env inspection unavailable for {binfo.get('type')})")
            continue
        fa = env_map.get("OLLAMA_FLASH_ATTENTION", "(unset)")
        kv = env_map.get("OLLAMA_KV_CACHE_TYPE", "(unset)")
        ka = env_map.get("OLLAMA_KEEP_ALIVE", "(unset)")
        ml = env_map.get("OLLAMA_MAX_LOADED_MODELS", "(unset)")
        vk = env_map.get("OLLAMA_VULKAN", "(unset)")
        hsa = env_map.get("HSA_OVERRIDE_GFX_VERSION", "")
        issues = []
        if fa not in ("1", "true", "TRUE"):
            issues.append("OLLAMA_FLASH_ATTENTION=1")
        if kv not in ("q8_0", "q4_0"):
            issues.append("OLLAMA_KV_CACHE_TYPE=q8_0")
        if ka == "(unset)":
            issues.append("OLLAMA_KEEP_ALIVE=30m")
        is_amd = _looks_like_amd_node(binfo)
        if is_amd and vk not in ("1", "true", "TRUE") and not hsa:
            issues.append("OLLAMA_VULKAN=1 (AMD GPU acceleration)")
        vk_s = f" | VULKAN={vk}" if (is_amd or vk != "(unset)") else ""
        print(f"  {'[OK]  ' if not issues else '[WARN]'} {bname:12s} FA={fa} | KV={kv} | KEEP_ALIVE={ka} | MAX_MODELS={ml}{vk_s}")
        # Warn if a loaded model is running 0% GPU (CPU-only fallback!)
        ps = get_fn(f"{burl}/api/ps", timeout=2.0)
        for lm in ((ps or {}).get("models") or []):
            if isinstance(lm, dict) and (lm.get("size") or 0) > 0:
                vram_b = lm.get("size_vram") or 0
                if vram_b == 0 and is_amd:
                    print(
                        f"         [WARN] Model '{lm.get('name')}' is running 0% GPU (CPU-only)! "
                        "Enable OLLAMA_VULKAN=1 and ensure the ollama user is in the 'render' and 'video' groups."
                    )
        if issues:
            print(f"         Missing optimizations: {', '.join(issues)}")
            if binfo.get("type") in ("ssh", "local") or binfo.get("ssh_host"):
                needs_systemd_tip.append((bname, binfo, is_amd))

    if needs_systemd_tip:
        if fix:
            print("\n--- Applying Ollama systemd drop-ins ---")
            for bname, binfo, is_amd in needs_systemd_tip:
                btype = binfo.get("type", "http")
                is_constrained = (
                    binfo.get("vram_constrained", True) is not False
                    or int(binfo.get("max_concurrency", 1)) <= 1
                )
                max_models = 1 if is_constrained else max(2, int(binfo.get("max_concurrency", 2)))
                env_lines = [
                    "Environment=OLLAMA_FLASH_ATTENTION=1",
                    "Environment=OLLAMA_KV_CACHE_TYPE=q8_0",
                    "Environment=OLLAMA_KEEP_ALIVE=30m",
                    f"Environment=OLLAMA_MAX_LOADED_MODELS={max_models}",
                ]
                if is_amd:
                    env_lines.append("Environment=OLLAMA_VULKAN=1")
                if btype == "http":
                    import urllib.parse as _up

                    p_port = _up.urlparse(binfo.get("url", "")).port or 11434
                    env_lines.append(f"Environment=OLLAMA_HOST=0.0.0.0:{p_port}")
                unit_body = "[Service]\\n" + "\\n".join(env_lines) + "\\n"
                dropin_script = (
                    "sudo mkdir -p /etc/systemd/system/ollama.service.d && "
                    f"printf '{unit_body}' "
                    "| sudo tee /etc/systemd/system/ollama.service.d/llm-stack.conf >/dev/null && "
                    "sudo systemctl daemon-reload && sudo systemctl restart ollama"
                )
                if btype == "local":
                    print(f"\n[{bname}] Configuring local systemd ollama.service (you may be prompted for sudo password)...")
                    proc = subprocess.run(["sh", "-c", dropin_script])
                else:
                    shost = binfo.get("ssh_host", bname)
                    if shost.startswith("-"):
                        print(f"[{bname}] SKIPPED: invalid ssh_host '{shost}'.")
                        continue
                    cmd = ["ssh", "-t"]
                    if binfo.get("ssh_port"):
                        cmd += ["-p", str(int(binfo["ssh_port"]))]
                    cmd += ["--", shost, dropin_script]
                    print(f"\n[{bname}] Configuring {shost} (you may be prompted for sudo password)...")
                    proc = subprocess.run(cmd)
                print(f"[{bname}] {'OK — systemd drop-in applied and Ollama restarted.' if proc.returncode == 0 else f'FAILED (exit {proc.returncode}).'}")
        else:
            print("\n  Tip: run 'llm-stack doctor --fix' to apply the systemd drop-in automatically (local & SSH).")

    print("\n--- Role Baked Options Audit (/v1 OpenCode Safety) ---")
    unbaked = 0
    for rname, rinfo in cfg.get("roles", {}).items():
        bname, model_name = rinfo.get("backend"), rinfo.get("model")
        binfo = cfg.get("backends", {}).get(bname) if bname else None
        if not binfo or not model_name or not is_enabled(binfo):
            continue
        opts = rinfo.get("options") or {}
        if not opts.get("num_ctx"):
            continue
        if bname in offline_backends:
            print(f"  [skip] {rname:16s} ({bname} offline)")
            continue
        if get_backend_engine(binfo) == "llama.cpp":
            print(f"  [OK]   {rname:16s} {bname}:{model_name} (llama.cpp native n_ctx)")
            continue
        try:
            show, _, _ = post_fn(f"{binfo['url'].rstrip('/')}/api/show", {"name": model_name}, timeout=3.0)
            baked_map = parse_baked_params(show)
        except Exception as exc:
            if getattr(exc, "code", None) == 404:
                print(f"  [WARN] {rname:16s} {bname}:{model_name} (model not installed on {bname})")
            else:
                print(f"  [skip] {rname:16s} ({bname} unreachable)")
            continue
        if options_match_baked(opts, show):
            print(f"  [OK]   {rname:16s} {bname}:{model_name} (baked={baked_map})")
        else:
            unbaked += 1
            print(f"  [WARN] {rname:16s} {bname}:{model_name} (baked={baked_map or 'default'}, expected={opts})")
    if unbaked:
        print(f"  Tip: run 'llm-stack model sync-ctx --update-config' to bake {unbaked} role(s).")

    parent_b = get_parent_backend(cfg)
    orch_mode = get_orchestration_mode(cfg)
    child_nodes = [n for n, b in cfg.get("backends", {}).items() if get_node_role(cfg, n, b) == "child" and is_enabled(b)]
    online_children = [n for n in child_nodes if n not in offline_backends]
    print("\n--- Topology & Smart Stacking Pools ---")
    print(f"  [OK]   Parent orchestrator: {parent_b} | mode={orch_mode} | active children: {len(online_children)}/{len(child_nodes)}")
    pools = cfg.get("pools", {})
    if "auto" in pools and pools["auto"].get("strategy") == "smart":
        print(f"  [OK]   Meta-pool 'auto' [smart] -> {', '.join(pools['auto'].get('targets', []))}")
    else:
        print("  [WARN] Meta-pool 'auto' [smart] not configured — run 'llm-stack sync --auto' to enable Zero-Swap smart routing.")

    # Audit config hygiene: duplicate roles, ultra-low quants in pools, heavy deep models in auto-fast
    seen_role_sigs = {}
    dup_groups = []
    for rname, rinfo in (cfg.get("roles") or {}).items():
        if not isinstance(rinfo, dict):
            continue
        sig = (rinfo.get("backend"), rinfo.get("model"), (rinfo.get("options") or {}).get("num_ctx"))
        seen_role_sigs.setdefault(sig, []).append(rname)
    for sig, rnames in seen_role_sigs.items():
        if len(rnames) > 1:
            dup_groups.append((rnames, sig))
    if dup_groups:
        for rnames, (bn, mn, ctx) in dup_groups:
            print(f"  [WARN] Duplicate roles for {bn}:{mn} (ctx={ctx or 'default'}): {', '.join(rnames)}")

    low_quant_warned = set()
    for pname, pinfo in pools.items():
        for target in pinfo.get("targets") or []:
            bn, mn, _, en = resolve_target_meta(cfg, target)
            if not en or not mn:
                continue
            if parse_quant_quality("", mn) == 0 and (pname, target) not in low_quant_warned:
                low_quant_warned.add((pname, target))
                print(
                    f"  [WARN] Pool '{pname}' target '{target}' ({bn}:{mn}) uses ultra-low quantization "
                    "(IQ2/IQ3_XXS/Q2_K) — consider Q4_K_M for reliable code & tool calling."
                )
    if "auto-fast" in pools:
        roles_cfg = cfg.get("roles") or {}
        for t in pools["auto-fast"].get("targets") or []:
            rinfo = roles_cfg.get(t) or {}
            if rinfo.get("tier") == "deep" or float(rinfo.get("params_b") or 0) >= 13.0:
                print(f"  [WARN] Pool 'auto-fast' includes heavy deep role '{t}' — prefer <=8B resident models for titles/summaries.")


def cmd_stats(args):
    cfg = _nodes_attr("load_config", load_config)()
    rurl = router_url(cfg)
    data = _nodes_attr("http_get_json", http_get_json)(f"{rurl}/stats", timeout=3.0)
    if not data:
        print(f"Error: router stats unavailable at {rurl}/stats (is the latest router running? Try 'llm-stack restart').")
        sys.exit(1)
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return

    uptime_s = int(data.get("uptime_s", 0))
    hrs, rem = divmod(uptime_s, 3600)
    mins, secs = divmod(rem, 60)
    parent_b = data.get("parent_backend") or get_parent_backend(cfg)
    orch_mode = data.get("orchestration_mode") or get_orchestration_mode(cfg)
    print(
        f"=== LLM STACK ROUTER STATS (uptime {hrs:02d}:{mins:02d}:{secs:02d} | "
        f"mode: {orch_mode} | KV sessions: {data.get('affinity_sessions', 0)}) ==="
    )
    print(f"Router API : {rurl} (parent: {parent_b})\n")
    print("--- Backends ---")
    print(f"  {'NODE':12s} {'ROLE':6s} {'STATE':9s} {'SLOT':>5s} {'REQS':>5s} {'ERRS':>4s} {'TTFT':>7s} {'LAT':>7s}  WARM VRAM")
    backends_data = data.get("backends") or {}
    sorted_items = sorted(
        backends_data.items(),
        key=lambda item: (0 if (item[1].get("node_role") or get_node_role(cfg, item[0])) == "parent" else 1),
    )
    for bname, info in sorted_items:
        nrole = info.get("node_role") or get_node_role(cfg, bname)
        cd = info.get("cooldown_remaining") or 0
        state = f"CD({cd}s)" if cd > 0 else ("ON" if info.get("enabled", True) else "OFF")
        ttft = f"{info['ema_ttft_s']:.2f}s" if info.get("ema_ttft_s") is not None else "-"
        lat = f"{info['ema_latency_s']:.2f}s" if info.get("ema_latency_s") is not None else "-"
        slot = f"{info.get('in_flight', 0)}/{info.get('max_concurrency', 1)}"
        warm_s = ", ".join(info.get("loaded_models") or []) or (info.get("last_model") or "-")
        print(f"  {bname:12s} {nrole:6s} {state:9s} {slot:>5s} {info.get('requests', 0):5d} {info.get('errors', 0):4d} {ttft:>7s} {lat:>7s}  {warm_s}")

    recent = data.get("recent") or []
    limit = max(1, args.limit)
    if recent:
        print(f"\n--- Last {min(limit, len(recent))} routed request(s) ---")
        for rec in recent[-limit:]:
            pool_s = f" [{rec['pool']}]" if rec.get("pool") else ""
            ttft_s = f"ttft={rec['ttft_s']:.2f}s " if rec.get("ttft_s") is not None else ""
            lat_s = f"{rec['latency_s']:.2f}s" if rec.get("latency_s") is not None else "-"
            reason_s = f" ({rec['reason']})" if rec.get("reason") else ""
            print(
                f"  [{rec.get('ts', '-')}] {rec.get('path', '-'):20s} "
                f"{rec.get('requested', '-')}{pool_s} -> {rec.get('backend', '-')}:{rec.get('model', '-')} "
                f"HTTP {rec.get('status', '-')} [{ttft_s}total={lat_s}]{reason_s}"
            )
    else:
        print("\n--- Recent requests: none yet ---")


def cmd_logs():
    files = sorted(glob.glob(os.path.join(LOG_DIR, "*.log")))
    if not files:
        print("No log files found.")
        return
    for fpath in files:
        print(f"=== {os.path.basename(fpath)} ===")
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as lf:
                for line in deque(lf, maxlen=20):
                    sys.stdout.write(line)
        except Exception as exc:
            print(f"(read error: {exc})")
        print()
