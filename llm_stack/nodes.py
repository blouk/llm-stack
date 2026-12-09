"""Lifecycle, node/role/pool management, model ctx sync, stats, and logs."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.parse

from .core import (
    CONFIG_PATH,
    LOG_DIR,
    NAME_RE,
    OLLAMA_BIN,
    RUN_DIR,
    STACK_DIR,
    VALID_ORCHESTRATION_MODES,
    VALID_POOL_STRATEGIES,
    baked_ctx_model_name,
    build_ssh_tunnel_cmd,
    ensure_dirs,
    find_free_local_port,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_get_json,
    http_is_up,
    http_post_json,
    is_enabled,
    load_config,
    pid_alive,
    router_is_up,
    router_url,
    save_config,
    split_model_tag,
    stop_pidfile,
    wait_http,
)


def _stop_matching_procs(label, argv_predicate, pass_pid=False):
    """Safely locate, SIGTERM, and wait for matching processes via /proc/<pid>/cmdline."""
    if not os.path.isdir("/proc"):
        return False
    my_pid = os.getpid()
    targets = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        matched = argv_predicate(pid, parts) if pass_pid else argv_predicate(parts)
        if matched:
            targets.append(pid)

    stopped = False
    signaled = []
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
            stopped = True
            print(f"[{label}] Stopped fallback process (PID {pid})")
        except OSError:
            pass

    if signaled:
        deadline = time.monotonic() + 2.0
        while signaled and time.monotonic() < deadline:
            signaled = [p for p in signaled if pid_alive(p)]
            if signaled:
                time.sleep(0.1)
        for pid in signaled:
            if pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    return stopped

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
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
        for k, v in (
            ("OLLAMA_CONTEXT_LENGTH", "16384"),
            ("OLLAMA_FLASH_ATTENTION", "1"),
            ("OLLAMA_KV_CACHE_TYPE", "q8_0"),
            ("OLLAMA_KEEP_ALIVE", "30m"),
            ("OLLAMA_MAX_LOADED_MODELS", "1"),
        ):
            env.setdefault(k, v)
        log_path = os.path.join(LOG_DIR, f"ollama-{name}.log")
        try:
            with open(log_path, "ab") as lf:
                proc = subprocess.Popen(
                    [OLLAMA_BIN, "serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
        except OSError as exc:
            print(f"[{name}] ERROR: failed to launch local Ollama ({OLLAMA_BIN}): {exc}")
            return False
        with open(os.path.join(RUN_DIR, f"ollama-{name}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=30, proc=proc):
            print(f"[{name}] OK -> {url}")
            return True
        if proc.poll() is not None:
            print(f"[{name}] ERROR: local Ollama exited immediately (code {proc.returncode}; see {log_path})")
        else:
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
        try:
            cmd, env, tool_lbl = build_ssh_tunnel_cmd(binfo)
        except ValueError as exc:
            print(f"[{name}] ERROR: {exc}")
            return False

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
        if wait_http(f"{url}/api/version", max_tries=12, interval=0.5, proc=proc):
            print(f"[{name}] OK -> {url} (via SSH {ssh_host})")
            return True
        if proc.poll() is not None:
            print(f"[{name}] WARNING: SSH tunnel exited immediately (code {proc.returncode}; see {log_path})")
        else:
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
        stop_pidfile(name, f"tunnel-{name}.pid")
        # Always sweep for any orphaned ssh/autossh processes sharing this exact port-forward spec
        if binfo.get("local_port"):
            forward_spec = f"127.0.0.1:{int(binfo['local_port'])}:127.0.0.1:{int(binfo.get('remote_port', 11434))}"
            _stop_matching_procs(
                name,
                lambda argv: os.path.basename(argv[0]) in ("ssh", "autossh") and forward_spec in argv,
            )


def start_router(cfg):
    ensure_dirs()
    rurl = router_url(cfg)
    if router_is_up(rurl):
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
    if wait_http(f"{rurl}/stats", max_tries=20, interval=0.3, proc=proc):
        print(f"[router] OK -> {rurl} (OpenAI: /v1 | Ollama: /api)")
        return True
    print(f"[router] ERROR: router did not respond (see {log_path})")
    return False


def _start_enabled_backends(cfg):
    """Start enabled backends concurrently so offline SSH nodes never delay local/router startup."""
    enabled_items = [
        (name, binfo)
        for name, binfo in (cfg.get("backends") or {}).items()
        if is_enabled(binfo)
    ]
    if not enabled_items:
        return
    if len(enabled_items) == 1:
        name, binfo = enabled_items[0]
        start_backend(name, binfo)
        return
    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(start_backend, name, binfo) for name, binfo in enabled_items]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                print(f"[start] Backend startup error: {exc}")


def ensure_router_running(cfg=None, quiet=False):
    """Ensure the unified router (and enabled backends) are running, auto-starting if down."""
    if cfg is None:
        cfg = load_config()
    rurl = router_url(cfg)
    if router_is_up(rurl):
        return True
    if not quiet:
        print(f"[auto-start] Router not running at {rurl}; starting llm-stack...")
    _start_enabled_backends(cfg)
    return start_router(cfg)


def cmd_start():
    cfg = load_config()
    _start_enabled_backends(cfg)
    start_router(cfg)
    print()
    cmd_status()


def cmd_stop():
    cfg = load_config()
    if not stop_pidfile("router", "router.pid"):
        router_script = os.path.realpath(os.path.join(STACK_DIR, "router.py"))

        def _is_router_proc(pid, argv):
            exe = os.path.basename(argv[0]).lower()
            if not exe.startswith("python"):
                return False
            idx = 1
            while idx < len(argv):
                tok = argv[idx]
                if tok in ("-c", "-m"):
                    return False
                if tok in ("-W", "-X", "--check-hash-based-pycs"):
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                if os.path.isabs(tok):
                    cand = os.path.realpath(tok)
                else:
                    try:
                        proc_cwd = os.readlink(f"/proc/{pid}/cwd")
                        cand = os.path.realpath(os.path.join(proc_cwd, tok))
                    except OSError:
                        cand = os.path.realpath(tok)
                return cand == router_script
            return False

        _stop_matching_procs("router", _is_router_proc, pass_pid=True)
    for name, binfo in cfg.get("backends", {}).items():
        stop_backend(name, binfo)
    for path in glob.glob(os.path.join(RUN_DIR, "tunnel-*.pid")):
        fname = os.path.basename(path)
        stop_pidfile(fname.replace(".pid", ""), fname)


def _ordered_backends_parent_first(cfg):
    """Return list of (bname, binfo, node_role) with the parent orchestrator first, followed by children."""
    backends = cfg.get("backends", {})
    parents = []
    children = []
    for name, binfo in backends.items():
        nrole = get_node_role(cfg, name, binfo)
        if nrole == "parent":
            parents.append((name, binfo, nrole))
        else:
            children.append((name, binfo, nrole))
    return parents + children


def cmd_mode(mode_arg=None):
    """Inspect or switch cluster orchestration mode ('parent-first' or 'offload') with instant router hot-reload."""
    cfg = load_config()
    parent_b = get_parent_backend(cfg)
    cur_mode = get_orchestration_mode(cfg)
    children = [n for n, b in cfg.get("backends", {}).items() if get_node_role(cfg, n, b) == "child"]

    if not mode_arg:
        print("=== LLM STACK ORCHESTRATION MODE ===")
        print(f"Parent (coordinator) : {parent_b}")
        print(f"Children (workers)   : {', '.join(children) if children else '(none)'}")
        print(f"Active mode          : {cur_mode}")
        print()
        print("Available modes (hot-reloaded immediately, no restart needed):")
        print("  parent-first  Interactive/fast loop on parent; deep/architect/review/compaction delegated to children")
        print("  offload       Parent orchestrates only; inference prioritized on healthy children (frees parent GPU)")
        return

    new_mode = mode_arg.strip().lower()
    if new_mode not in VALID_ORCHESTRATION_MODES:
        print(f"Error: invalid orchestration mode '{mode_arg}'. Choose from: {', '.join(VALID_ORCHESTRATION_MODES)}")
        sys.exit(1)

    cfg["orchestration_mode"] = new_mode
    save_config(cfg)
    if new_mode == "offload":
        detail = f"inference prioritized on healthy children ({', '.join(children) or 'none'}); parent '{parent_b}' kept as fallback"
    else:
        detail = f"interactive/fast loop on parent '{parent_b}'; heavy tasks delegated to children"
    print(f"Orchestration mode set to '{new_mode}' (active immediately): {detail}")


def cmd_status():
    cfg = load_config()
    rurl = router_url(cfg)
    r_up = router_is_up(rurl)
    parent_b = get_parent_backend(cfg)
    orch_mode = get_orchestration_mode(cfg)

    print("=== LLM STACK STATUS ===")
    print(f"Router API ({rurl}) : {'UP' if r_up else 'DOWN'}")
    print(f"Topology             : parent={parent_b} | mode={orch_mode}")
    print()

    ordered_nodes = _ordered_backends_parent_first(cfg)
    child_names = [n for n, _, r in ordered_nodes if r == "child"]

    # Probe enabled backends concurrently so offline SSH nodes do not delay status output
    enabled_nodes = [(n, b) for n, b, _ in ordered_nodes if is_enabled(b) and b.get("url")]
    probed = {}
    if enabled_nodes:
        def _probe_status(bname, burl):
            tags = http_get_json(f"{burl}/api/tags")
            ps = http_get_json(f"{burl}/api/ps") if tags is not None else None
            return bname, tags, ps

        with ThreadPoolExecutor(max_workers=len(enabled_nodes)) as pool:
            futs = [pool.submit(_probe_status, n, b["url"].rstrip("/")) for n, b in enabled_nodes]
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
        if nrole == "parent":
            prefix = ""
        else:
            branch = "└── " if name == child_names[-1] else "├── "
            prefix = branch

        if not enabled:
            print(f"{prefix}--- {name} [{nrole} | {btype} | DISABLED] ({url}) ---")
            if desc:
                print(f"  Info : {desc}")
            print("  (disabled)")
            continue

        tags, ps = probed.get(name, (None, None))
        up_lbl = "UP" if tags is not None else "DOWN"
        print(f"{prefix}--- {name} [{nrole} | {btype} | {up_lbl}] ({url}) ---")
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
        bname = rinfo.get("backend", "?")
        model_name = rinfo.get("model", "?")
        b_ok = bname in backends and is_enabled(backends[bname])
        flag = "" if b_ok else " [BACKEND DISABLED]"
        ctx = rinfo.get("options", {}).get("num_ctx", "-")
        print(f"  {rname:15s} -> {bname:10s} : {model_name} (ctx={ctx}){flag}")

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
    print(f"Orchestration: parent={get_parent_backend(cfg)} | mode={get_orchestration_mode(cfg)}\n")
    print(f"{'NODE':18s} {'ROLE':7s} {'STATE':9s} {'TYPE':6s} {'ONLINE':7s} {'ENDPOINT':26s} {'TARGET / DESCRIPTION'}")
    print("-" * 105)
    ordered_nodes = _ordered_backends_parent_first(cfg)
    child_names = [n for n, _, r in ordered_nodes if r == "child"]
    enabled_nodes = [(n, b) for n, b, _ in ordered_nodes if is_enabled(b) and b.get("url")]
    probed_tags = {}
    if enabled_nodes:
        with ThreadPoolExecutor(max_workers=len(enabled_nodes)) as pool:
            futs = {pool.submit(http_get_json, f"{b['url'].rstrip('/')}/api/tags"): n for n, b in enabled_nodes}
            for fut in as_completed(futs):
                bn = futs[fut]
                try:
                    probed_tags[bn] = fut.result()
                except Exception:
                    probed_tags[bn] = None
    for name, binfo, nrole in ordered_nodes:
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo.get("url", "-")
        if enabled:
            tags = probed_tags.get(name)
            online = f"UP({len(tags.get('models', []))})" if tags is not None else "DOWN"
        else:
            online = "-"
        extra = ""
        if btype == "ssh":
            extra = f"ssh:{binfo.get('ssh_host')}:{binfo.get('remote_port', 11434)} "
        desc = binfo.get("description", "")
        if nrole == "parent":
            disp_name = name
        else:
            disp_name = ("└── " if name == child_names[-1] else "├── ") + name
        print(
            f"{disp_name:18s} {nrole:7s} {'enabled' if enabled else 'disabled':9s} {btype:6s} {online:7s} "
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
            "node_role": "child",
            "enabled": True,
            "ssh_host": args.ssh,
            "remote_port": args.remote_port,
            "local_port": local_port,
            "url": f"http://127.0.0.1:{local_port}",
            "description": args.desc or f"Remote child worker via SSH ({args.ssh})",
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
            "node_role": "child",
            "enabled": True,
            "url": args.url.rstrip("/"),
            "description": args.desc or f"Direct HTTP child worker ({args.url})",
        }

    backends[name] = entry
    save_config(cfg)
    print(f"Node '{name}' added to {CONFIG_PATH} -> {entry['url']}")

    if router_is_up(router_url(cfg)) or args.connect or getattr(args, "auto", False):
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
    was_parent = get_node_role(cfg, name, backends[name]) == "parent"
    if (name == "local" or was_parent) and not args.force:
        print(f"Error: '{name}' is the orchestrating parent node. Use 'llm-stack node disable {name}' or pass --force.")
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

    pruned_pools = _prune_pool_targets(cfg, removed_roles=removed_roles, removed_backend=name)

    if (cfg.get("default_backend") == name or was_parent) and backends:
        new_parent = next(iter(backends.keys()))
        cfg["default_backend"] = new_parent
        if isinstance(backends[new_parent], dict):
            backends[new_parent]["node_role"] = "parent"

    save_config(cfg)
    print(f"Node '{name}' removed from {CONFIG_PATH}.")
    if removed_roles:
        print(f"Removed associated roles: {', '.join(removed_roles)}")
    for pname, removed_t, remaining in pruned_pools:
        empty_note = " (pool now has 0 targets!)" if remaining == 0 else ""
        print(f"Pruned pool '{pname}': removed {', '.join(removed_t)}{empty_note}")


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
        if router_is_up(router_url(cfg)):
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
        bname = rinfo.get("backend", "?")
        model_name = rinfo.get("model", "?")
        binfo = backends.get(bname)
        state = "enabled" if (binfo and is_enabled(binfo)) else "disabled"
        ctx = str(rinfo.get("options", {}).get("num_ctx", "-"))
        print(f"{rname:16s} {bname:12s} {state:10s} {ctx:7s} {model_name}")


def _prune_pool_targets(cfg, removed_roles=(), removed_backend=None):
    """Remove dangling role or <backend>/<model> targets from pools. Returns list of (pool, removed, remaining)."""
    removed_set = set(removed_roles)
    prefix = f"{removed_backend}/" if removed_backend else None
    changes = []
    for pname, pinfo in (cfg.get("pools") or {}).items():
        targets = pinfo.get("targets") or []
        kept = []
        removed = []
        for t in targets:
            if t in removed_set or (prefix and t.startswith(prefix)):
                removed.append(t)
            else:
                kept.append(t)
        if removed:
            pinfo["targets"] = kept
            changes.append((pname, removed, len(kept)))
    return changes


def cmd_role_add(args):
    cfg = load_config()
    rname = args.role.lower()
    bname = args.node.lower()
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
    cfg = load_config()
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
        print("No pools configured. Add one with: llm-stack pool add auto-code code-fast gpu2-coder")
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
    return baked_ctx_model_name(base_model, ctx)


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
        if bname in offline_backends:
            print(f"[skip] {rname} ({bname}:{base_model}): backend offline")
            continue

        try:
            show, _, _ = http_post_json(f"{burl}/api/show", {"name": base_model}, timeout=5.0)
        except Exception as exc:
            if not http_is_up(f"{burl}/api/version", timeout=1.0):
                offline_backends.add(bname)
            print(f"[skip] {rname} ({bname}:{base_model}): backend unreachable or model missing ({exc})")
            continue

        baked = _parse_baked_num_ctx(show)
        if baked == ctx:
            print(f"[ok]   {rname:16s} -> {bname}:{base_model} already bakes num_ctx={ctx}")
            continue

        new_name = _baked_ctx_model_name(base_model, ctx)
        if new_name == base_model:
            repo, tag = split_model_tag(base_model)
            suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
            new_name = f"{repo}:{tag or 'latest'}-ctx{suffix}"

        # Reuse an already-baked target variant if it exists with the requested num_ctx
        try:
            existing_show, _, _ = http_post_json(f"{burl}/api/show", {"name": new_name}, timeout=5.0)
            if _parse_baked_num_ctx(existing_show) == ctx:
                print(f"[ok]   {rname:16s} -> {bname}:{new_name} already exists with num_ctx={ctx}")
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

        print(f"[create] {rname:16s}: creating {bname}:{new_name} from {base_model} (num_ctx={ctx})...", flush=True)
        try:
            create_resp, _, _ = http_post_json(
                f"{burl}/api/create",
                {"model": new_name, "from": base_model, "parameters": opts, "stream": False},
                timeout=120.0,
            )
            if isinstance(create_resp, dict) and create_resp.get("error"):
                raise RuntimeError(create_resp["error"])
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


def _probe_ollama_env(binfo):
    """Best-effort inspection of Ollama engine env flags on local or SSH nodes."""
    btype = binfo.get("type", "http")
    probe_sh = (
        'pid=$(pgrep -f "ollama serve" 2>/dev/null | head -n1); '
        '[ -z "$pid" ] && pid=$(pgrep -x ollama 2>/dev/null | head -n1); '
        'if [ -n "$pid" ] && [ -r "/proc/$pid/environ" ]; then '
        '  tr "\\0" "\\n" < "/proc/$pid/environ" | grep -E "^OLLAMA_"; '
        'elif command -v systemctl >/dev/null 2>&1; then '
        '  systemctl show ollama -p Environment 2>/dev/null; '
        'fi'
    )
    if btype == "local":
        cmd = ["sh", "-c", probe_sh]
    elif btype == "ssh" and binfo.get("ssh_host"):
        ssh_host = binfo["ssh_host"]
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
            return {}
        env_map = {}
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("Environment="):
                raw_env = line[len("Environment="):]
                try:
                    tokens = shlex.split(raw_env)
                except ValueError:
                    tokens = raw_env.split()
                for tok in tokens:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k.startswith("OLLAMA_"):
                            env_map[k] = v.strip('"')
            elif "=" in line:
                k, v = line.split("=", 1)
                if k.startswith("OLLAMA_"):
                    env_map[k] = v.strip()
        return env_map
    except Exception:
        return None


def cmd_doctor(fix=False):
    """Audit Ollama engine settings (Flash Attention, q8_0 KV cache, keep-alive), baked num_ctx, and router/OpenCode health."""
    cfg = load_config()
    rurl = router_url(cfg)
    print("=== LLM-STACK CLUSTER DOCTOR ===\n")

    # 1. Router health
    stats = http_get_json(f"{rurl}/stats", timeout=2.5)
    if stats:
        print(f"[OK]   Router {rurl} is UP (uptime {int(stats.get('uptime_s', 0))}s, affinity sessions: {stats.get('affinity_sessions', 0)})")
    elif http_is_up(f"{rurl}/health"):
        print(f"[WARN] Router {rurl} is UP on an older build without /stats — run 'llm-stack restart'")
    else:
        print(f"[WARN] Router {rurl} is DOWN — run 'llm-stack start'")

    # 2. Per-node Ollama engine flags
    print("\n--- Node Engine Audit (Flash Attention, KV Cache q8_0, Keep-Alive) ---")
    needs_systemd_tip = []
    offline_backends = set()
    for bname, binfo in cfg.get("backends", {}).items():
        if not is_enabled(binfo):
            print(f"  [skip] {bname:12s} disabled")
            continue
        online = http_is_up(f"{binfo['url']}/api/version")
        if not online:
            offline_backends.add(bname)
            print(f"  [ERR]  {bname:12s} offline ({binfo['url']})")
            continue
        env_map = _probe_ollama_env(binfo)
        if env_map is None:
            print(f"  [INFO] {bname:12s} online (env inspection unavailable for {binfo.get('type')})")
            continue
        fa = env_map.get("OLLAMA_FLASH_ATTENTION", "(unset)")
        kv = env_map.get("OLLAMA_KV_CACHE_TYPE", "(unset)")
        ka = env_map.get("OLLAMA_KEEP_ALIVE", "(unset)")
        ml = env_map.get("OLLAMA_MAX_LOADED_MODELS", "(unset)")
        issues = []
        if fa not in ("1", "true", "TRUE"):
            issues.append("OLLAMA_FLASH_ATTENTION=1")
        if kv not in ("q8_0", "q4_0"):
            issues.append("OLLAMA_KV_CACHE_TYPE=q8_0")
        if ka == "(unset)":
            issues.append("OLLAMA_KEEP_ALIVE=30m")
        status_tag = "[OK]  " if not issues else "[WARN]"
        print(
            f"  {status_tag} {bname:12s} FA={fa} | KV={kv} | KEEP_ALIVE={ka} | MAX_MODELS={ml}"
        )
        if issues:
            print(f"         Missing optimizations: {', '.join(issues)}")
            if binfo.get("type") == "ssh":
                needs_systemd_tip.append((bname, binfo))
            elif binfo.get("type") == "local":
                print("         Tip: restart local Ollama via 'llm-stack restart' (or add a systemd drop-in if managed by systemd).")

    if needs_systemd_tip:
        if fix:
            print("\n--- Applying Ollama systemd drop-ins via interactive SSH ---")
            for bname, binfo in needs_systemd_tip:
                shost = binfo.get("ssh_host", bname)
                if shost.startswith("-"):
                    print(f"[{bname}] SKIPPED: invalid ssh_host '{shost}'.")
                    continue
                max_models = 1 if binfo.get("vram_constrained", True) is not False else max(2, int(binfo.get("max_concurrency", 2)))
                dropin_script = (
                    "sudo mkdir -p /etc/systemd/system/ollama.service.d && "
                    "printf '[Service]\\nEnvironment=OLLAMA_FLASH_ATTENTION=1\\n"
                    "Environment=OLLAMA_KV_CACHE_TYPE=q8_0\\n"
                    "Environment=OLLAMA_KEEP_ALIVE=30m\\n"
                    f"Environment=OLLAMA_MAX_LOADED_MODELS={max_models}\\n' "
                    "| sudo tee /etc/systemd/system/ollama.service.d/llm-stack.conf >/dev/null && "
                    "sudo systemctl daemon-reload && sudo systemctl restart ollama"
                )
                cmd = ["ssh", "-t"]
                if binfo.get("ssh_port"):
                    cmd += ["-p", str(int(binfo["ssh_port"]))]
                cmd += ["--", shost, dropin_script]
                print(f"\n[{bname}] Configuring {shost} (you may be prompted for sudo password)...")
                proc = subprocess.run(cmd)
                if proc.returncode == 0:
                    print(f"[{bname}] OK — systemd drop-in applied and Ollama restarted.")
                else:
                    print(f"[{bname}] FAILED (exit {proc.returncode}).")
        else:
            print("\n  Tip: run 'llm-stack doctor --fix' to apply the systemd drop-in automatically over SSH.")

    # 3. Baked num_ctx check for /v1 safety
    print("\n--- Role Baked num_ctx Audit (/v1 OpenCode Safety) ---")
    unbaked = 0
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo.get("backend")
        model_name = rinfo.get("model")
        binfo = cfg.get("backends", {}).get(bname) if bname else None
        if not binfo or not model_name or not is_enabled(binfo):
            continue
        target_ctx = (rinfo.get("options") or {}).get("num_ctx")
        if not target_ctx:
            continue
        if bname in offline_backends:
            print(f"  [skip] {rname:16s} ({bname} offline)")
            continue
        try:
            show, _, _ = http_post_json(f"{binfo['url'].rstrip('/')}/api/show", {"name": model_name}, timeout=3.0)
            baked = _parse_baked_num_ctx(show)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code == 404:
                print(f"  [WARN] {rname:16s} {bname}:{model_name} (model not installed on {bname})")
            else:
                print(f"  [skip] {rname:16s} ({bname} unreachable)")
            continue
        if baked == int(target_ctx):
            print(f"  [OK]   {rname:16s} {bname}:{model_name} (baked num_ctx={baked})")
        else:
            unbaked += 1
            print(f"  [WARN] {rname:16s} {bname}:{model_name} (baked={baked or 'default'}, expected={target_ctx})")
    if unbaked:
        print(f"  Tip: run 'llm-stack model sync-ctx --update-config' to bake {unbaked} role(s).")

    # 4. Topology & smart pool check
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
    aff_n = data.get("affinity_sessions", 0)
    parent_b = data.get("parent_backend") or get_parent_backend(cfg)
    orch_mode = data.get("orchestration_mode") or get_orchestration_mode(cfg)
    print(
        f"=== LLM STACK ROUTER STATS (uptime {hrs:02d}:{mins:02d}:{secs:02d} | "
        f"mode: {orch_mode} | KV sessions: {aff_n}) ==="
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
        state = "ON" if info.get("enabled", True) else "OFF"
        cd = info.get("cooldown_remaining") or 0
        if cd > 0:
            state = f"CD({cd}s)"
        ttft = f"{info['ema_ttft_s']:.2f}s" if info.get("ema_ttft_s") is not None else "-"
        lat = f"{info['ema_latency_s']:.2f}s" if info.get("ema_latency_s") is not None else "-"
        slot = f"{info.get('in_flight', 0)}/{info.get('max_concurrency', 1)}"
        warm_list = info.get("loaded_models") or []
        warm_s = ", ".join(warm_list) if warm_list else (info.get("last_model") or "-")
        print(
            f"  {bname:12s} {nrole:6s} {state:9s} {slot:>5s} "
            f"{info.get('requests', 0):5d} {info.get('errors', 0):4d} {ttft:>7s} {lat:>7s}  {warm_s}"
        )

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
                tail = deque(lf, maxlen=20)
            for line in tail:
                sys.stdout.write(line)
        except Exception as exc:
            print(f"(read error: {exc})")
        print()

