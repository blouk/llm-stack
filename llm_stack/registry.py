"""Node, role, pool, and Modelfile baked-context/batch registry commands."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import sys
import urllib.parse

from .core import (
    CONFIG_PATH,
    NAME_RE,
    VALID_ENGINES,
    VALID_POOL_STRATEGIES,
    baked_ctx_model_name,
    find_free_local_port,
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
    save_config,
    split_model_tag,
)
from .lifecycle import _nodes_attr, ordered_backends_parent_first, start_backend, stop_backend
from .model_catalog import options_match_baked, parse_baked_num_ctx, parse_baked_params


def resolve_target_meta(cfg, target):
    """Return (backend_name, model_name, num_ctx, enabled) for a role or <node>/<model>."""
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    if target in roles:
        rinfo = roles[target]
        bname = rinfo["backend"]
        binfo = backends.get(bname)
        enabled = bool(binfo and is_enabled(binfo))
        ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
        return bname, rinfo["model"], ctx, enabled
    if "/" in target:
        bname, model = target.split("/", 1)
        binfo = backends.get(bname)
        enabled = bool(binfo and is_enabled(binfo))
        return bname, model, 8192, enabled
    default_b = get_parent_backend(cfg)
    binfo = backends.get(default_b)
    enabled = bool(binfo and is_enabled(binfo))
    return default_b, target, 8192, enabled


def count_enabled_pool_targets(cfg, pinfo):
    return sum(1 for target in pinfo.get("targets", []) if resolve_target_meta(cfg, target)[3])


def _prune_pool_targets(cfg, removed_roles=(), removed_backend=None):
    """Remove dangling role or <backend>/<model> targets from pools."""
    removed_set = set(removed_roles)
    prefix = f"{removed_backend}/" if removed_backend else None
    changes = []
    for pname, pinfo in (cfg.get("pools") or {}).items():
        targets = pinfo.get("targets") or []
        kept, removed = [], []
        for t in targets:
            if t in removed_set or (prefix and t.startswith(prefix)):
                removed.append(t)
            else:
                kept.append(t)
        if removed:
            pinfo["targets"] = kept
            changes.append((pname, removed, len(kept)))
    return changes


def cmd_node_list():
    cfg = _nodes_attr("load_config", load_config)()
    print(f"Orchestration: parent={get_parent_backend(cfg)} | mode={get_orchestration_mode(cfg)}\n")
    print(f"{'NODE':18s} {'ROLE':7s} {'STATE':9s} {'TYPE':6s} {'ONLINE':7s} {'ENDPOINT':26s} {'TARGET / DESCRIPTION'}")
    print("-" * 105)
    ordered_nodes = ordered_backends_parent_first(cfg)
    child_names = [n for n, _, r in ordered_nodes if r == "child"]
    enabled_nodes = [(n, b) for n, b, _ in ordered_nodes if is_enabled(b) and b.get("url")]
    probed_tags = {}
    if enabled_nodes:
        get_fn = _nodes_attr("http_get_json", http_get_json)

        def _probe_models_count(binfo):
            burl = binfo["url"].rstrip("/")
            if get_backend_engine(binfo) == "llama.cpp":
                v1 = get_fn(f"{burl}/v1/models")
                if isinstance(v1, dict) and isinstance(v1.get("data"), list):
                    return len(v1["data"])
                return None
            tags = get_fn(f"{burl}/api/tags")
            if isinstance(tags, dict) and isinstance(tags.get("models"), list):
                return len(tags["models"])
            return None

        with ThreadPoolExecutor(max_workers=len(enabled_nodes)) as pool:
            futs = {pool.submit(_probe_models_count, b): n for n, b in enabled_nodes}
            for fut in as_completed(futs):
                bn = futs[fut]
                try:
                    probed_tags[bn] = fut.result()
                except Exception:
                    probed_tags[bn] = None
    for name, binfo, nrole in ordered_nodes:
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        engine = get_backend_engine(binfo)
        url = binfo.get("url", "-")
        if enabled:
            cnt = probed_tags.get(name)
            online = f"UP({cnt})" if cnt is not None else "DOWN"
        else:
            online = "-"
        extra = f"ssh:{binfo.get('ssh_host')}:{binfo.get('remote_port', 11434)} " if btype == "ssh" else ""
        if engine != "ollama":
            extra += f"[{engine}] "
        disp_name = name if nrole == "parent" else (("└── " if name == child_names[-1] else "├── ") + name)
        print(
            f"{disp_name:18s} {nrole:7s} {'enabled' if enabled else 'disabled':9s} {btype:6s} {online:7s} "
            f"{url:26s} {extra}{binfo.get('description', '')}"
        )


def cmd_node_add(args):
    cfg = _nodes_attr("load_config", load_config)()
    cfg_path = _nodes_attr("CONFIG_PATH", CONFIG_PATH)
    name = args.name.lower()
    if not NAME_RE.match(name):
        print(f"Error: invalid node name '{name}' (allowed: a-z, 0-9, -, _).")
        sys.exit(1)

    backends = cfg.setdefault("backends", {})
    if name in backends and not args.replace:
        print(f"Error: node '{name}' already exists (use --replace to overwrite).")
        sys.exit(1)
    if bool(args.ssh) == bool(args.url):
        print("Error: specify exactly one of --ssh <ssh_host> OR --url <http://host:port>.")
        sys.exit(1)

    existing_binfo = backends.get(name)
    node_role = get_node_role(cfg, name, existing_binfo) if existing_binfo is not None else "child"

    engine = str(getattr(args, "engine", None) or "ollama").strip().lower()
    if engine not in VALID_ENGINES:
        print(f"Error: invalid engine '{engine}'. Choose from: {', '.join(VALID_ENGINES)}")
        sys.exit(1)

    if args.ssh:
        if args.ssh.strip().startswith("-"):
            print(f"Error: invalid SSH host '{args.ssh}' (must not start with '-').")
            sys.exit(1)
        for port_lbl, port_val in (
            ("--local-port", args.local_port),
            ("--remote-port", args.remote_port),
            ("--ssh-port", args.ssh_port),
        ):
            if port_val is not None and not (1 <= int(port_val) <= 65535):
                print(f"Error: invalid {port_lbl} '{port_val}' (must be 1..65535).")
                sys.exit(1)
        local_port = args.local_port or find_free_local_port(cfg)
        entry = {
            "type": "ssh",
            "node_role": node_role,
            "enabled": True,
            "ssh_host": args.ssh,
            "remote_port": args.remote_port,
            "local_port": local_port,
            "url": f"http://127.0.0.1:{local_port}",
            "description": args.desc or f"Remote child worker via SSH ({args.ssh})",
        }
        if args.ssh_port:
            entry["ssh_port"] = args.ssh_port
        if engine != "ollama":
            entry["engine"] = engine
    else:
        parsed = urllib.parse.urlparse(args.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            print(f"Error: invalid URL '{args.url}' (example: http://192.168.1.50:11434)")
            sys.exit(1)
        entry = {
            "type": "http",
            "node_role": node_role,
            "enabled": True,
            "url": args.url.rstrip("/"),
            "description": args.desc or f"Direct HTTP child worker ({args.url})",
        }
        opt_ssh_host = (getattr(args, "ssh_host", None) or "").strip()
        if opt_ssh_host:
            if opt_ssh_host.startswith("-"):
                print(f"Error: invalid --ssh-host '{opt_ssh_host}' (must not start with '-').")
                sys.exit(1)
            entry["ssh_host"] = opt_ssh_host
            if args.ssh_port:
                entry["ssh_port"] = args.ssh_port
        if engine != "ollama":
            entry["engine"] = engine

    if existing_binfo is not None:
        _nodes_attr("stop_backend", stop_backend)(name, existing_binfo)
    backends[name] = entry
    save_config(cfg)
    print(f"Node '{name}' added to {cfg_path} -> {entry['url']} (engine={engine})")

    r_up_fn = _nodes_attr("router_is_up", router_is_up)
    if r_up_fn(router_url(cfg)) or args.connect or getattr(args, "auto", False):
        if _nodes_attr("start_backend", start_backend)(name, entry):
            if engine == "llama.cpp":
                v1 = _nodes_attr("http_get_json", http_get_json)(f"{entry['url']}/v1/models")
                models = [m["id"] for m in (v1 or {}).get("data", []) if isinstance(m, dict) and m.get("id")]
            else:
                tags = _nodes_attr("http_get_json", http_get_json)(f"{entry['url']}/api/tags")
                models = [m["name"] for m in (tags or {}).get("models", [])]
            if models:
                print(f"  Detected models on '{name}' : {', '.join(models)}")
                print(f"  Available immediately via '{name}/{models[0]}'")
                if getattr(args, "auto", False):
                    import types
                    from .autoconfig import cmd_sync

                    print()
                    cmd_sync(types.SimpleNamespace(auto=True, dry_run=False, bench=False, replace=False))
                else:
                    print("  Tip: run 'llm-stack sync --auto' to auto-configure roles, pools, num_ctx, and OpenCode.")


def _resolve_ssh_hostname(ssh_host, ssh_port=None):
    """Resolve the IP/hostname for an SSH alias via `ssh -G`."""
    cmd = ["ssh", "-G"]
    if ssh_port:
        cmd += ["-p", str(int(ssh_port))]
    cmd += ["--", ssh_host]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.lower().startswith("hostname "):
                    return line.split(None, 1)[1].strip()
    except Exception:
        pass
    return ssh_host.split("@")[-1]


def _detect_local_ip_for_target(target_ip):
    """Find the local source IP address used to reach target_ip on the LAN/VPN."""
    try:
        proc = subprocess.run(["ip", "-4", "route", "get", target_ip], capture_output=True, text=True, timeout=3)
        if proc.returncode == 0:
            m = re.search(r"\bsrc\s+([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)\b", proc.stdout)
            if m:
                return m.group(1)
    except Exception:
        pass
    return None


def build_direct_lan_script(port, allow_ip=None, max_models=1, enable_vulkan=False):
    """Build the remote shell setup script to expose Ollama on LAN with a strict firewall rule."""
    env_lines = [
        f"Environment=OLLAMA_HOST=0.0.0.0:{int(port)}",
        "Environment=OLLAMA_FLASH_ATTENTION=1",
        "Environment=OLLAMA_KV_CACHE_TYPE=q8_0",
        "Environment=OLLAMA_KEEP_ALIVE=30m",
        f"Environment=OLLAMA_MAX_LOADED_MODELS={int(max_models)}",
    ]
    if enable_vulkan:
        env_lines.append("Environment=OLLAMA_VULKAN=1")
    unit_body = "[Service]\\n" + "\\n".join(env_lines) + "\\n"
    parts = [
        "sudo mkdir -p /etc/systemd/system/ollama.service.d",
        f"printf '{unit_body}' | sudo tee /etc/systemd/system/ollama.service.d/llm-stack.conf >/dev/null",
        "sudo systemctl daemon-reload",
        "sudo systemctl restart ollama",
    ]
    if allow_ip:
        parts.append(
            "if command -v ufw >/dev/null 2>&1 && sudo ufw status 2>/dev/null | grep -qi active; then "
            f"sudo ufw allow from {allow_ip} to any port {int(port)} proto tcp; "
            f"sudo ufw deny {int(port)}/tcp; "
            "elif command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then "
            f"sudo firewall-cmd --permanent --add-rich-rule='rule family=\"ipv4\" source address=\"{allow_ip}\" port port=\"{int(port)}\" protocol=\"tcp\" accept' && "
            "sudo firewall-cmd --reload; "
            "else echo '[info] No active ufw/firewalld detected; ensure port "
            f"{int(port)} is restricted to {allow_ip} on your LAN.'; fi"
        )
    return " && ".join(parts)


def cmd_node_direct(args):
    """Migrate an SSH-tunneled node to direct LAN HTTP with strict firewall filtering (keeping ssh_host for probes)."""
    cfg = _nodes_attr("load_config", load_config)()
    name = args.name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Error: node '{name}' not found.")
        sys.exit(1)
    binfo = backends[name]
    if binfo.get("type") == "local":
        print(f"Error: '{name}' is the local backend; direct LAN migration applies to remote nodes only.")
        sys.exit(1)

    ssh_host = (binfo.get("ssh_host") or "").strip()
    if not ssh_host and not args.ip:
        print(f"Error: node '{name}' has no ssh_host configured. Pass --ip <lan-ip>.")
        sys.exit(1)
    if ssh_host.startswith("-"):
        print(f"Error: invalid ssh_host '{ssh_host}'.")
        sys.exit(1)

    remote_port = int(args.port or binfo.get("remote_port") or 11434)
    target_ip = (args.ip or _resolve_ssh_hostname(ssh_host, binfo.get("ssh_port"))).strip()
    if not target_ip:
        print(f"Error: could not resolve LAN IP for '{name}'. Pass --ip <lan-ip>.")
        sys.exit(1)
    allow_ip = (args.allow_ip or _detect_local_ip_for_target(target_ip) or "").strip()

    desc_low = str(binfo.get("description") or "").lower()
    enable_vulkan = bool(getattr(args, "vulkan", False)) or any(
        tok in desc_low for tok in ("amd", "radeon", "rx ", "hawkpoint", "rdna", "vulkan")
    )
    is_constrained = binfo.get("vram_constrained", True) is not False or int(binfo.get("max_concurrency", 1)) <= 1
    max_models = 1 if is_constrained else max(2, int(binfo.get("max_concurrency", 2)))
    new_url = f"http://{target_ip}:{remote_port}"
    remote_script = build_direct_lan_script(
        remote_port, allow_ip=allow_ip or None, max_models=max_models, enable_vulkan=enable_vulkan
    )

    print(f"=== DIRECT LAN HTTP MIGRATION ({name}) ===")
    print(f"  Target URL    : {new_url}")
    print(f"  Firewall allow: {allow_ip or '(auto-detect unavailable; set --allow-ip)'}")
    print(f"  AMD Vulkan    : {'enabled (OLLAMA_VULKAN=1)' if enable_vulkan else 'auto'}")
    print(f"  SSH probing   : preserved (ssh_host={ssh_host or 'none'})")

    if getattr(args, "dry_run", False):
        print(f"\n[dry-run] Remote setup command:\n  {remote_script}")
        print(f"[dry-run] Would update '{name}' in config.json -> type=http, url={new_url}")
        return True

    if ssh_host and not getattr(args, "skip_remote", False):
        cmd = ["ssh", "-t"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(int(binfo["ssh_port"]))]
        cmd += ["--", ssh_host, remote_script]
        print(f"\n[{name}] Configuring remote Ollama + firewall on {ssh_host} (sudo password may be requested)...")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"[{name}] ERROR: remote setup failed (exit {proc.returncode}). Config not modified.")
            sys.exit(1)

    if binfo.get("type") == "ssh":
        _nodes_attr("stop_backend", stop_backend)(name, binfo)

    binfo["type"] = "http"
    binfo["url"] = new_url
    binfo.pop("local_port", None)
    if ssh_host:
        binfo["ssh_host"] = ssh_host
    save_config(cfg)

    check_ep = f"{new_url}/v1/models" if get_backend_engine(binfo) == "llama.cpp" else f"{new_url}/api/version"
    up = _nodes_attr("http_is_up", http_is_up)(check_ep, timeout=3.0)
    print(f"\n[{name}] Switched to direct LAN HTTP -> {new_url} ({'REACHABLE' if up else 'NOT YET REACHABLE — check firewall/IP'})")
    return True


def cmd_node_remove(args):
    cfg = _nodes_attr("load_config", load_config)()
    cfg_path = _nodes_attr("CONFIG_PATH", CONFIG_PATH)
    name = args.name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Error: node '{name}' not found.")
        sys.exit(1)
    was_parent = get_node_role(cfg, name, backends[name]) == "parent"
    if (name == "local" or was_parent) and not args.force:
        print(f"Error: '{name}' is the orchestrating parent node. Use 'llm-stack node disable {name}' or pass --force.")
        sys.exit(1)

    _nodes_attr("stop_backend", stop_backend)(name, backends[name])
    del backends[name]

    removed_roles = []
    if not args.keep_roles:
        roles = cfg.get("roles", {})
        for rname in list(roles.keys()):
            if roles[rname].get("backend") == name:
                del roles[rname]
                removed_roles.append(rname)

    pruned_pools = _prune_pool_targets(cfg, removed_roles=removed_roles, removed_backend=name)
    if (cfg.get("default_backend") == name or was_parent) and backends:
        new_parent = next(iter(backends.keys()))
        cfg["default_backend"] = new_parent
        if isinstance(backends[new_parent], dict):
            backends[new_parent]["node_role"] = "parent"

    save_config(cfg)
    print(f"Node '{name}' removed from {cfg_path}.")
    if removed_roles:
        print(f"Removed associated roles: {', '.join(removed_roles)}")
    for pname, removed_t, remaining in pruned_pools:
        empty_note = " (pool now has 0 targets!)" if remaining == 0 else ""
        print(f"Pruned pool '{pname}': removed {', '.join(removed_t)}{empty_note}")


def cmd_node_toggle(name, enable):
    cfg = _nodes_attr("load_config", load_config)()
    name = name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Error: node '{name}' not found.")
        sys.exit(1)

    backends[name]["enabled"] = enable
    save_config(cfg)
    if enable:
        print(f"Node '{name}' enabled.")
        if _nodes_attr("router_is_up", router_is_up)(router_url(cfg)):
            _nodes_attr("start_backend", start_backend)(name, backends[name])
    else:
        _nodes_attr("stop_backend", stop_backend)(name, backends[name])
        print(f"Node '{name}' disabled (configuration preserved).")


def cmd_role_list():
    cfg = _nodes_attr("load_config", load_config)()
    backends = cfg.get("backends", {})
    print(f"{'ROLE':16s} {'NODE':12s} {'STATE':10s} {'CTX':7s} {'MODEL'}")
    print("-" * 85)
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo.get("backend", "?")
        binfo = backends.get(bname)
        state = "enabled" if (binfo and is_enabled(binfo)) else "disabled"
        ctx = str(rinfo.get("options", {}).get("num_ctx", "-"))
        print(f"{rname:16s} {bname:12s} {state:10s} {ctx:7s} {rinfo.get('model', '?')}")


def cmd_role_add(args):
    cfg = _nodes_attr("load_config", load_config)()
    rname, bname = args.role.lower(), args.node.lower()
    if not NAME_RE.match(rname):
        print(f"Error: invalid role name '{rname}'.")
        sys.exit(1)
    if rname in cfg.get("pools", {}):
        print(f"Error: '{rname}' already exists as a pool. Choose a distinct role name.")
        sys.exit(1)
    if bname not in cfg.get("backends", {}):
        print(f"Error: unknown node '{bname}'. Configured nodes: {', '.join(cfg.get('backends', {}).keys())}")
        sys.exit(1)
    if args.ctx is not None and args.ctx <= 0:
        print(f"Error: --ctx must be a positive integer (got {args.ctx}).")
        sys.exit(1)

    entry = {
        "backend": bname,
        "model": args.model,
        "description": args.desc or f"Role {rname} on {bname} ({args.model})",
    }
    if args.ctx:
        entry["options"] = {"num_ctx": args.ctx}
    cfg.setdefault("roles", {})[rname] = entry
    save_config(cfg)
    print(f"Role '{rname}' configured -> {bname}:{args.model} (active immediately)")


def cmd_role_remove(args):
    cfg = _nodes_attr("load_config", load_config)()
    rname = args.role.lower()
    roles = cfg.get("roles", {})
    if rname not in roles:
        print(f"Error: role '{rname}' not found.")
        sys.exit(1)
    del roles[rname]
    pruned_pools = _prune_pool_targets(cfg, removed_roles=(rname,))
    save_config(cfg)
    print(f"Role '{rname}' removed.")
    for pname, removed_t, remaining in pruned_pools:
        empty_note = " (pool now has 0 targets!)" if remaining == 0 else ""
        print(f"Pruned pool '{pname}': removed {', '.join(removed_t)}{empty_note}")


def cmd_pool_list():
    cfg = _nodes_attr("load_config", load_config)()
    pools = cfg.get("pools", {})
    if not pools:
        print("No pools configured. Add one with: llm-stack pool add auto-code code-fast gpu2-coder")
        return
    print(f"{'POOL':16s} {'STRATEGY':12s} {'ACTIVE':8s} {'TARGETS'}")
    print("-" * 85)
    for pname, pinfo in pools.items():
        strategy = pinfo.get("strategy", "least-busy")
        targets = pinfo.get("targets", [])
        active = count_enabled_pool_targets(cfg, pinfo)
        print(f"{pname:16s} {strategy:12s} {f'{active}/{len(targets)}':8s} {', '.join(targets)}")


def cmd_pool_add(args):
    cfg = _nodes_attr("load_config", load_config)()
    pname = args.pool.lower()
    if not NAME_RE.match(pname):
        print(f"Error: invalid pool name '{pname}' (allowed: a-z, 0-9, -, _).")
        sys.exit(1)
    if pname in cfg.get("roles", {}):
        print(f"Error: '{pname}' already exists as a role. Choose a distinct pool name.")
        sys.exit(1)
    if args.strategy not in VALID_POOL_STRATEGIES:
        print(f"Error: invalid strategy '{args.strategy}'. Choose from: {', '.join(VALID_POOL_STRATEGIES)}")
        sys.exit(1)
    if not args.targets:
        print("Error: specify at least one target role or <node>/<model>.")
        sys.exit(1)

    roles, backends = cfg.get("roles", {}), cfg.get("backends", {})
    for t in args.targets:
        if t in roles:
            continue
        if "/" in t:
            bname = t.split("/", 1)[0]
            if bname not in backends:
                print(f"Error: target '{t}' references unknown node '{bname}'.")
                sys.exit(1)
        else:
            print(f"Error: unknown target role '{t}'. Use an existing role or <node>/<model>.")
            sys.exit(1)

    cfg.setdefault("pools", {})[pname] = {
        "strategy": args.strategy,
        "targets": list(args.targets),
        "description": args.desc or f"{args.strategy} pool across {', '.join(args.targets)}",
    }
    save_config(cfg)
    print(f"Pool '{pname}' [{args.strategy}] configured -> {', '.join(args.targets)} (active immediately)")


def cmd_pool_remove(args):
    cfg = _nodes_attr("load_config", load_config)()
    pname = args.pool.lower()
    pools = cfg.get("pools", {})
    if pname not in pools:
        print(f"Error: pool '{pname}' not found.")
        sys.exit(1)
    del pools[pname]
    save_config(cfg)
    print(f"Pool '{pname}' removed.")


def cmd_model_list():
    cfg = _nodes_attr("load_config", load_config)()
    post_fn = _nodes_attr("http_post_json", http_post_json)
    get_fn = _nodes_attr("http_get_json", http_get_json)
    print("=== INSTALLED MODELS & BAKED CONTEXT ===")
    for bname, binfo in cfg.get("backends", {}).items():
        if not is_enabled(binfo):
            print(f"\n--- {bname} [DISABLED] ---")
            continue
        burl = (binfo.get("url") or "").rstrip("/")
        if not burl:
            print(f"\n--- {bname} [NO URL] ---")
            continue
        tags = get_fn(f"{burl}/api/tags", timeout=3.0)
        if not tags:
            print(f"\n--- {bname} [OFFLINE] ({burl}) ---")
            continue
        print(f"\n--- {bname} [ONLINE] ({burl}) ---")
        for m in tags.get("models") or []:
            mname = m.get("name", "?")
            size_gb = (m.get("size", 0) or 0) / (1024 ** 3)
            baked_params = {}
            try:
                show, _, _ = post_fn(f"{burl}/api/show", {"name": mname}, timeout=3.0)
                baked_params = parse_baked_params(show)
            except Exception:
                pass
            if baked_params:
                p_str = ", ".join(f"{k}={v}" for k, v in sorted(baked_params.items()))
                ctx_lbl = f"baked {p_str}"
            else:
                ctx_lbl = "default num_ctx"
            print(f"  - {mname:42s} ({size_gb:4.1f} GB | {ctx_lbl})")


def cmd_model_sync_ctx(args):
    """Create baked Ollama model variants matching each role's options (`num_ctx` and `num_batch`) for `/v1/*` safety."""
    cfg = _nodes_attr("load_config", load_config)()
    cfg_path = _nodes_attr("CONFIG_PATH", CONFIG_PATH)
    post_fn = _nodes_attr("http_post_json", http_post_json)
    is_up_fn = _nodes_attr("http_is_up", http_is_up)
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    target_roles = [args.role.lower()] if args.role else list(roles.keys())

    created = 0
    updated_cfg = False
    offline_backends = set()
    for rname in target_roles:
        if rname not in roles:
            print(f"[skip] Unknown role '{rname}'")
            continue
        rinfo = roles[rname]
        bname = rinfo.get("backend")
        binfo = backends.get(bname) if bname else None
        if not binfo or not is_enabled(binfo):
            print(f"[skip] {rname}: backend '{bname}' disabled or missing")
            continue
        opts = dict(rinfo.get("options") or {})
        ctx = opts.get("num_ctx")
        if not ctx:
            print(f"[skip] {rname}: no options.num_ctx configured")
            continue
        ctx = int(ctx)
        base_model = rinfo.get("model")
        if not base_model:
            print(f"[skip] {rname}: no model configured")
            continue
        burl = binfo["url"].rstrip("/")
        if get_backend_engine(binfo) == "llama.cpp":
            print(f"[ok]   {rname:16s} -> {bname}:{base_model} (llama.cpp server manages num_ctx natively)")
            continue
        if bname in offline_backends:
            print(f"[skip] {rname} ({bname}:{base_model}): backend offline")
            continue

        try:
            show, _, _ = post_fn(f"{burl}/api/show", {"name": base_model}, timeout=5.0)
        except Exception as exc:
            if not is_up_fn(f"{burl}/api/version", timeout=1.0):
                offline_backends.add(bname)
            print(f"[skip] {rname} ({bname}:{base_model}): backend unreachable or model missing ({exc})")
            continue

        if options_match_baked(opts, show):
            print(f"[ok]   {rname:16s} -> {bname}:{base_model} already bakes options={opts}")
            continue

        new_name = baked_ctx_model_name(base_model, ctx)
        if new_name == base_model:
            repo, tag = split_model_tag(base_model)
            suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
            new_name = f"{repo}:{tag or 'latest'}-ctx{suffix}"

        if new_name != base_model:
            try:
                existing_show, _, _ = post_fn(f"{burl}/api/show", {"name": new_name}, timeout=5.0)
                if options_match_baked(opts, existing_show):
                    print(f"[ok]   {rname:16s} -> {bname}:{new_name} already exists with options={opts}")
                    if args.update_config and not args.dry_run and rinfo.get("model") != new_name:
                        rinfo["model"] = new_name
                        updated_cfg = True
                    elif args.update_config and args.dry_run:
                        print(f"[dry-run] Would update role '{rname}'.model -> '{new_name}'")
                    continue
            except Exception:
                pass

        if args.dry_run:
            print(f"[dry-run] Would create {bname}:{new_name} from {base_model} with parameters={opts}")
            if args.update_config:
                print(f"[dry-run] Would update role '{rname}'.model -> '{new_name}'")
            continue

        print(f"[create] {rname:16s}: creating {bname}:{new_name} from {base_model} (options={opts})...", flush=True)
        try:
            create_resp, _, _ = post_fn(
                f"{burl}/api/create",
                {"model": new_name, "from": base_model, "parameters": opts, "stream": False},
                timeout=120.0,
            )
            if isinstance(create_resp, dict) and create_resp.get("error"):
                raise RuntimeError(create_resp["error"])
            created += 1
            print(f"  [OK] Created {bname}:{new_name}")
            if args.update_config and rinfo.get("model") != new_name:
                rinfo["model"] = new_name
                updated_cfg = True
        except Exception as exc:
            print(f"  [ERR] Failed to create {bname}:{new_name}: {exc}")

    if updated_cfg:
        save_config(cfg)
        print(f"\n[saved] Updated {cfg_path} with baked num_ctx model names.")
    elif created and not args.update_config:
        print("\nTip: Re-run with --update-config to point roles in config.json to the baked variants.")
