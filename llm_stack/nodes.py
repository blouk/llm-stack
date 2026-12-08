"""Lifecycle, node/role/pool management, model ctx sync, stats, and logs."""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse

from . import core
from .core import (
    CONFIG_PATH,
    LOG_DIR,
    NAME_RE,
    OLLAMA_BIN,
    RUN_DIR,
    STACK_DIR,
    VALID_POOL_STRATEGIES,
    ensure_dirs,
    find_free_local_port,
    http_get_json,
    http_is_up,
    http_post_json,
    is_enabled,
    load_config,
    router_url,
    save_config,
    stop_pidfile,
    wait_http,
)

def start_backend(name, binfo):
    ensure_dirs()
    btype = binfo.get("type", "http")
    url = binfo["url"].rstrip("/")

    if not is_enabled(binfo):
        print(f"[{name}] Disabled (skipped)")
        return True

    if btype == "local":
        port = int(binfo.get("port", 11434))
        if http_is_up(f"{url}/api/version"):
            print(f"[{name}] Local Ollama already running at {url}")
            return True
        print(f"[{name}] Starting local Ollama on 127.0.0.1:{port}...")
        env = os.environ.copy()
        env.update(
            {
                "OLLAMA_HOST": f"127.0.0.1:{port}",
                "OLLAMA_CONTEXT_LENGTH": "16384",
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_KEEP_ALIVE": "15m",
                "OLLAMA_MAX_LOADED_MODELS": "2",
            }
        )
        log_path = os.path.join(LOG_DIR, f"ollama-{name}.log")
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                [OLLAMA_BIN, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, f"ollama-{name}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=30):
            print(f"[{name}] OK -> {url}")
            return True
        print(f"[{name}] ERROR: local Ollama did not respond (see {log_path})")
        return False

    if btype == "ssh":
        if http_is_up(f"{url}/api/version"):
            print(f"[{name}] SSH tunnel already active at {url}")
            return True
        stop_pidfile(name, f"tunnel-{name}.pid")
        ssh_host = binfo["ssh_host"]
        local_port = int(binfo["local_port"])
        remote_port = int(binfo.get("remote_port", 11434))
        ssh_port = binfo.get("ssh_port")

        autossh_bin = shutil.which("autossh")
        env = os.environ.copy()
        if autossh_bin:
            env["AUTOSSH_GATETIME"] = "0"
            cmd = [autossh_bin, "-M", "0", "-NT"]
        else:
            cmd = ["ssh", "-NT"]
        cmd += [
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=2",
        ]
        if ssh_port:
            cmd += ["-p", str(ssh_port)]
        cmd += ["-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}", ssh_host]

        tool_lbl = "autossh" if autossh_bin else "SSH"
        print(f"[{name}] Opening {tool_lbl} tunnel (127.0.0.1:{local_port} -> {ssh_host}:{remote_port})...")
        log_path = os.path.join(LOG_DIR, f"tunnel-{name}.log")
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, f"tunnel-{name}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=20):
            print(f"[{name}] OK -> {url} (via SSH {ssh_host})")
            return True
        print(f"[{name}] WARNING: tunnel opened but remote service did not respond at {url} (see {log_path})")
        return False

    # type == "http"
    if http_is_up(f"{url}/api/tags") or http_is_up(f"{url}/v1/models"):
        print(f"[{name}] Direct HTTP endpoint reachable -> {url}")
        return True
    print(f"[{name}] WARNING: direct HTTP endpoint unreachable -> {url}")
    return False


def stop_backend(name, binfo):
    btype = binfo.get("type", "http")
    if btype == "local":
        stop_pidfile(name, f"ollama-{name}.pid")
    elif btype == "ssh":
        stopped = stop_pidfile(name, f"tunnel-{name}.pid")
        if not stopped and binfo.get("local_port"):
            pattern = f"127.0.0.1:{binfo['local_port']}:127.0.0.1:{binfo.get('remote_port', 11434)}"
            subprocess.run(["pkill", "-f", pattern], stderr=subprocess.DEVNULL)


def start_router(cfg):
    ensure_dirs()
    rurl = router_url(cfg)
    if http_is_up(f"{rurl}/health"):
        print(f"[router] Router already running at {rurl}")
        return True
    print(f"[router] Starting unified router at {rurl}...")
    log_path = os.path.join(LOG_DIR, "router.log")
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(STACK_DIR, "router.py")],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with open(os.path.join(RUN_DIR, "router.pid"), "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))
    if wait_http(f"{rurl}/health", max_tries=20):
        print(f"[router] OK -> {rurl} (OpenAI: /v1 | Ollama: /api)")
        return True
    print(f"[router] ERROR: router did not respond (see {log_path})")
    return False


def ensure_router_running(cfg=None, quiet=False):
    """Ensure the unified router (and enabled backends) are running, auto-starting if down."""
    if cfg is None:
        cfg = load_config()
    rurl = router_url(cfg)
    if http_is_up(f"{rurl}/health"):
        return True
    if not quiet:
        print(f"[auto-start] Router not running at {rurl}; starting llm-stack...")
    for name, binfo in cfg.get("backends", {}).items():
        if is_enabled(binfo):
            start_backend(name, binfo)
    return start_router(cfg)


def cmd_start():
    cfg = load_config()
    for name, binfo in cfg.get("backends", {}).items():
        if is_enabled(binfo):
            start_backend(name, binfo)
    start_router(cfg)
    print()
    cmd_status()


def cmd_stop():
    cfg = load_config()
    if not stop_pidfile("router", "router.pid"):
        subprocess.run(
            ["pkill", "-f", os.path.join(STACK_DIR, "router.py")],
            stderr=subprocess.DEVNULL,
        )
    for name, binfo in cfg.get("backends", {}).items():
        stop_backend(name, binfo)
    for path in glob.glob(os.path.join(RUN_DIR, "tunnel-*.pid")):
        fname = os.path.basename(path)
        stop_pidfile(fname.replace(".pid", ""), fname)


def cmd_status():
    cfg = load_config()
    rurl = router_url(cfg)
    r_up = http_is_up(f"{rurl}/health")

    print("=== LLM STACK STATUS ===")
    print(f"Router API ({rurl}) : {'UP' if r_up else 'DOWN'}")
    print()

    for name, binfo in cfg.get("backends", {}).items():
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo["url"]
        desc = binfo.get("description", "")

        if not enabled:
            print(f"--- {name} [{btype} | DISABLED] ({url}) ---")
            if desc:
                print(f"  Info : {desc}")
            print("  (disabled)")
            continue

        tags = http_get_json(f"{url}/api/tags")
        ps = http_get_json(f"{url}/api/ps")
        up_lbl = "UP" if tags is not None else "DOWN"
        print(f"--- {name} [{btype} | {up_lbl}] ({url}) ---")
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
                print(
                    f"  Loaded in memory  : {m['name']} "
                    f"({size_gb:.1f} GB total, {vram_gb:.1f} GB VRAM = {pct:.0f}% GPU)"
                )
        else:
            print("  Loaded in memory  : none (cold)")

    print(f"\n--- Available roles on {rurl} ---")
    backends = cfg.get("backends", {})
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo["backend"]
        b_ok = bname in backends and is_enabled(backends[bname])
        flag = "" if b_ok else " [BACKEND DISABLED]"
        ctx = rinfo.get("options", {}).get("num_ctx", "-")
        print(f"  {rname:15s} -> {bname:10s} : {rinfo['model']} (ctx={ctx}){flag}")

    pools = cfg.get("pools", {})
    if pools:
        print(f"\n--- Load-balanced pools on {rurl} ---")
        for pname, pinfo in pools.items():
            strategy = pinfo.get("strategy", "least-busy")
            targets = pinfo.get("targets", [])
            active = _count_enabled_pool_targets(cfg, pinfo)
            flag = "" if active > 0 else " [NO ENABLED TARGETS]"
            print(f"  {pname:15s} [{strategy:11s}] -> {', '.join(targets)} ({active}/{len(targets)} enabled){flag}")


# --- NODE MANAGEMENT ---

def cmd_node_list():
    cfg = load_config()
    print(f"{'NAME':14s} {'STATE':10s} {'TYPE':6s} {'ONLINE':7s} {'ENDPOINT':26s} {'TARGET / DESCRIPTION'}")
    print("-" * 95)
    for name, binfo in cfg.get("backends", {}).items():
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo["url"]
        if enabled:
            tags = http_get_json(f"{url}/api/tags")
            online = f"UP({len(tags.get('models', []))})" if tags is not None else "DOWN"
        else:
            online = "-"
        extra = ""
        if btype == "ssh":
            extra = f"ssh:{binfo.get('ssh_host')}:{binfo.get('remote_port', 11434)} "
        desc = binfo.get("description", "")
        print(
            f"{name:14s} {'enabled' if enabled else 'disabled':10s} {btype:6s} {online:7s} "
            f"{url:26s} {extra}{desc}"
        )


def cmd_node_add(args):
    cfg = load_config()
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

    if args.ssh:
        local_port = args.local_port or find_free_local_port(cfg)
        entry = {
            "type": "ssh",
            "enabled": True,
            "ssh_host": args.ssh,
            "remote_port": args.remote_port,
            "local_port": local_port,
            "url": f"http://127.0.0.1:{local_port}",
            "description": args.desc or f"Remote machine via SSH ({args.ssh})",
        }
        if args.ssh_port:
            entry["ssh_port"] = args.ssh_port
    else:
        parsed = urllib.parse.urlparse(args.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            print(f"Error: invalid URL '{args.url}' (example: http://192.168.1.50:11434)")
            sys.exit(1)
        entry = {
            "type": "http",
            "enabled": True,
            "url": args.url.rstrip("/"),
            "description": args.desc or f"Direct HTTP endpoint ({args.url})",
        }

    backends[name] = entry
    save_config(cfg)
    print(f"Node '{name}' added to {CONFIG_PATH} -> {entry['url']}")

    if http_is_up(f"{router_url(cfg)}/health") or args.connect:
        ok = start_backend(name, entry)
        if ok:
            tags = http_get_json(f"{entry['url']}/api/tags")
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
                    print(f"  Tip: run 'llm-stack sync --auto' to auto-configure roles, pools, num_ctx, and OpenCode.")


def cmd_node_remove(args):
    cfg = load_config()
    name = args.name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Error: node '{name}' not found.")
        sys.exit(1)
    if name == "local" and not args.force:
        print("Error: use 'llm-stack node disable local' or pass --force to remove 'local'.")
        sys.exit(1)

    binfo = backends[name]
    stop_backend(name, binfo)
    del backends[name]

    removed_roles = []
    if not args.keep_roles:
        roles = cfg.get("roles", {})
        for rname in list(roles.keys()):
            if roles[rname].get("backend") == name:
                del roles[rname]
                removed_roles.append(rname)

    if cfg.get("default_backend") == name and backends:
        cfg["default_backend"] = next(iter(backends.keys()))

    save_config(cfg)
    print(f"Node '{name}' removed from {CONFIG_PATH}.")
    if removed_roles:
        print(f"Removed associated roles: {', '.join(removed_roles)}")


def cmd_node_toggle(name, enable):
    cfg = load_config()
    name = name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Error: node '{name}' not found.")
        sys.exit(1)

    backends[name]["enabled"] = enable
    save_config(cfg)

    if enable:
        print(f"Node '{name}' enabled.")
        if http_is_up(f"{router_url(cfg)}/health"):
            start_backend(name, backends[name])
    else:
        stop_backend(name, backends[name])
        print(f"Node '{name}' disabled (configuration preserved).")


# --- ROLE MANAGEMENT ---

def cmd_role_list():
    cfg = load_config()
    backends = cfg.get("backends", {})
    print(f"{'ROLE':16s} {'NODE':12s} {'STATE':10s} {'CTX':7s} {'MODEL'}")
    print("-" * 85)
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo["backend"]
        binfo = backends.get(bname)
        state = "enabled" if (binfo and is_enabled(binfo)) else "disabled"
        ctx = str(rinfo.get("options", {}).get("num_ctx", "-"))
        print(f"{rname:16s} {bname:12s} {state:10s} {ctx:7s} {rinfo['model']}")


def cmd_role_add(args):
    cfg = load_config()
    rname = args.role.lower()
    bname = args.node.lower()
    if not NAME_RE.match(rname):
        print(f"Error: invalid role name '{rname}'.")
        sys.exit(1)
    if bname not in cfg.get("backends", {}):
        print(f"Error: unknown node '{bname}'. Configured nodes: {', '.join(cfg.get('backends', {}).keys())}")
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
    cfg = load_config()
    rname = args.role.lower()
    roles = cfg.get("roles", {})
    if rname not in roles:
        print(f"Error: role '{rname}' not found.")
        sys.exit(1)
    del roles[rname]
    save_config(cfg)
    print(f"Role '{rname}' removed.")


# --- POOL MANAGEMENT ---

def _resolve_target_meta(cfg, target):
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
    default_b = cfg.get("default_backend", "local")
    binfo = backends.get(default_b)
    enabled = bool(binfo and is_enabled(binfo))
    return default_b, target, 8192, enabled


def _count_enabled_pool_targets(cfg, pinfo):
    count = 0
    for target in pinfo.get("targets", []):
        _, _, _, enabled = _resolve_target_meta(cfg, target)
        if enabled:
            count += 1
    return count


def cmd_pool_list():
    cfg = load_config()
    pools = cfg.get("pools", {})
    if not pools:
        print("No pools configured. Add one with: llm-stack pool add auto-code code-fast lou-7b")
        return
    print(f"{'POOL':16s} {'STRATEGY':12s} {'ACTIVE':8s} {'TARGETS'}")
    print("-" * 85)
    for pname, pinfo in pools.items():
        strategy = pinfo.get("strategy", "least-busy")
        targets = pinfo.get("targets", [])
        active = _count_enabled_pool_targets(cfg, pinfo)
        print(f"{pname:16s} {strategy:12s} {f'{active}/{len(targets)}':8s} {', '.join(targets)}")


def cmd_pool_add(args):
    cfg = load_config()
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

    roles = cfg.get("roles", {})
    backends = cfg.get("backends", {})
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

    entry = {
        "strategy": args.strategy,
        "targets": list(args.targets),
        "description": args.desc or f"{args.strategy} pool across {', '.join(args.targets)}",
    }
    cfg.setdefault("pools", {})[pname] = entry
    save_config(cfg)
    print(f"Pool '{pname}' [{args.strategy}] configured -> {', '.join(args.targets)} (active immediately)")


def cmd_pool_remove(args):
    cfg = load_config()
    pname = args.pool.lower()
    pools = cfg.get("pools", {})
    if pname not in pools:
        print(f"Error: pool '{pname}' not found.")
        sys.exit(1)
    del pools[pname]
    save_config(cfg)
    print(f"Pool '{pname}' removed.")



def _parse_baked_num_ctx(show_resp):
    """Extract baked num_ctx from Ollama /api/show response parameters, if any."""
    params = (show_resp or {}).get("parameters") or ""
    m = re.search(r"^\s*num_ctx\s+(\d+)\b", params, re.MULTILINE)
    return int(m.group(1)) if m else None


def _baked_ctx_model_name(base_model, ctx):
    """Generate a clean Ollama model tag encoding the baked context length (e.g. qwen2.5-coder:14b-16k)."""
    suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    if ":" in base_model:
        repo, tag = base_model.split(":", 1)
        tag = re.sub(r"-\d+k$", "", tag)
        if tag == "latest":
            return f"{repo}:{suffix}"
        return f"{repo}:{tag}-{suffix}"
    return f"{base_model}:{suffix}"


def cmd_model_list():
    cfg = load_config()
    backends = cfg.get("backends", {})
    print("=== INSTALLED MODELS & BAKED CONTEXT ===")
    for bname, binfo in backends.items():
        if not is_enabled(binfo):
            print(f"\n--- {bname} [DISABLED] ---")
            continue
        tags = http_get_json(f"{binfo['url']}/api/tags", timeout=3.0)
        if not tags:
            print(f"\n--- {bname} [OFFLINE] ({binfo['url']}) ---")
            continue
        print(f"\n--- {bname} [ONLINE] ({binfo['url']}) ---")
        for m in tags.get("models", []):
            mname = m.get("name", "?")
            size_gb = (m.get("size", 0) or 0) / (1024 ** 3)
            baked = None
            try:
                show, _, _ = http_post_json(f"{binfo['url']}/api/show", {"name": mname}, timeout=3.0)
                baked = _parse_baked_num_ctx(show)
            except Exception:
                pass
            ctx_lbl = f"baked num_ctx={baked}" if baked else "default num_ctx"
            print(f"  - {mname:42s} ({size_gb:4.1f} GB | {ctx_lbl})")


def cmd_model_sync_ctx(args):
    """Create baked Ollama model variants with each role's configured num_ctx so /v1/chat/completions honors it."""
    cfg = load_config()
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    target_roles = [args.role] if args.role else list(roles.keys())

    created = 0
    updated_cfg = False
    for rname in target_roles:
        if rname not in roles:
            print(f"[skip] Unknown role '{rname}'")
            continue
        rinfo = roles[rname]
        bname = rinfo["backend"]
        binfo = backends.get(bname)
        if not binfo or not is_enabled(binfo):
            print(f"[skip] {rname}: backend '{bname}' disabled or missing")
            continue
        opts = dict(rinfo.get("options") or {})
        ctx = opts.get("num_ctx")
        if not ctx:
            print(f"[skip] {rname}: no options.num_ctx configured")
            continue
        ctx = int(ctx)
        base_model = rinfo["model"]
        burl = binfo["url"].rstrip("/")

        try:
            show, _, _ = http_post_json(f"{burl}/api/show", {"name": base_model}, timeout=5.0)
        except Exception as exc:
            print(f"[skip] {rname} ({bname}:{base_model}): backend unreachable or model missing ({exc})")
            continue

        baked = _parse_baked_num_ctx(show)
        if baked == ctx:
            print(f"[ok]   {rname:16s} -> {bname}:{base_model} already bakes num_ctx={ctx}")
            continue

        new_name = _baked_ctx_model_name(base_model, ctx)
        if args.dry_run:
            print(f"[dry-run] Would create {bname}:{new_name} from {base_model} with parameters={opts}")
            if args.update_config:
                print(f"[dry-run] Would update role '{rname}'.model -> '{new_name}'")
            continue

        print(f"[create] {rname:16s}: creating {bname}:{new_name} from {base_model} (num_ctx={ctx})...", flush=True)
        try:
            http_post_json(
                f"{burl}/api/create",
                {"model": new_name, "from": base_model, "parameters": opts, "stream": False},
                timeout=120.0,
            )
            created += 1
            print(f"  [OK] Created {bname}:{new_name}")
            if args.update_config:
                rinfo["model"] = new_name
                updated_cfg = True
        except Exception as exc:
            print(f"  [ERR] Failed to create {bname}:{new_name}: {exc}")

    if updated_cfg:
        save_config(cfg)
        print(f"\n[saved] Updated {CONFIG_PATH} with baked num_ctx model names.")
    elif created and not args.update_config:
        print("\nTip: Re-run with --update-config to point roles in config.json to the baked variants.")


def cmd_stats(args):
    cfg = load_config()
    rurl = router_url(cfg)
    data = http_get_json(f"{rurl}/stats", timeout=3.0)
    if not data:
        print(f"Error: router stats unavailable at {rurl}/stats (is the latest router running? Try 'llm-stack restart').")
        sys.exit(1)

    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return

    uptime_s = int(data.get("uptime_s", 0))
    hrs, rem = divmod(uptime_s, 3600)
    mins, secs = divmod(rem, 60)
    print(f"=== LLM STACK ROUTER STATS (uptime {hrs:02d}:{mins:02d}:{secs:02d}) ===")
    print(f"Router API : {rurl}\n")

    print("--- Backends ---")
    print(f"  {'NODE':14s} {'STATE':8s} {'INFL':>4s} {'REQS':>6s} {'ERRS':>5s} {'EMA_TTFT':>9s} {'EMA_LAT':>9s}  LAST MODEL")
    for bname, info in (data.get("backends") or {}).items():
        state = "ON" if info.get("enabled", True) else "OFF"
        cd = info.get("cooldown_remaining") or 0
        if cd > 0:
            state = f"CD({cd}s)"
        ttft = f"{info['ema_ttft_s']:.2f}s" if info.get("ema_ttft_s") is not None else "-"
        lat = f"{info['ema_latency_s']:.2f}s" if info.get("ema_latency_s") is not None else "-"
        last_m = info.get("last_model") or "-"
        print(
            f"  {bname:14s} {state:8s} {info.get('in_flight', 0):4d} "
            f"{info.get('requests', 0):6d} {info.get('errors', 0):5d} {ttft:>9s} {lat:>9s}  {last_m}"
        )

    recent = data.get("recent") or []
    limit = max(1, args.limit)
    if recent:
        print(f"\n--- Last {min(limit, len(recent))} routed request(s) ---")
        for rec in recent[-limit:]:
            pool_s = f" [{rec['pool']}]" if rec.get("pool") else ""
            ttft_s = f"ttft={rec['ttft_s']:.2f}s " if rec.get("ttft_s") is not None else ""
            lat_s = f"{rec['latency_s']:.2f}s" if rec.get("latency_s") is not None else "-"
            print(
                f"  [{rec.get('ts', '-')}] {rec.get('path', '-'):20s} "
                f"{rec.get('requested', '-')}{pool_s} -> {rec.get('backend', '-')}:{rec.get('model', '-')} "
                f"HTTP {rec.get('status', '-')} ({ttft_s}total={lat_s})"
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
            lines = open(fpath, "r", encoding="utf-8", errors="replace").readlines()
            for line in lines[-20:]:
                sys.stdout.write(line)
        except Exception as exc:
            print(f"(read error: {exc})")
        print()

