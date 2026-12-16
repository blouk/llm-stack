"""Daemon lifecycle management (start, stop, parallel startup, orchestration mode switching)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import os
import subprocess
import sys

from .core import (
    LOG_DIR,
    OLLAMA_BIN,
    RUN_DIR,
    STACK_DIR,
    VALID_ORCHESTRATION_MODES,
    build_ssh_tunnel_cmd,
    ensure_dirs,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    http_is_up,
    is_enabled,
    load_config,
    rotate_log_if_needed,
    router_is_up,
    router_url,
    save_config,
    stop_matching_procs,
    stop_pidfile,
    wait_http,
)


def _nodes_attr(name, default):
    mod = sys.modules.get("llm_stack.nodes")
    return getattr(mod, name, default) if mod is not None else default


def ordered_backends_parent_first(cfg):
    """Return list of (bname, binfo, node_role) with the parent orchestrator first, followed by children."""
    backends = cfg.get("backends", {})
    parents, children = [], []
    for name, binfo in backends.items():
        nrole = get_node_role(cfg, name, binfo)
        (parents if nrole == "parent" else children).append((name, binfo, nrole))
    return parents + children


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
        rotate_log_if_needed(log_path)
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
        pid_path = os.path.join(RUN_DIR, f"ollama-{name}.pid")
        with open(pid_path, "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=30, proc=proc):
            print(f"[{name}] OK -> {url}")
            return True
        if proc.poll() is not None:
            try:
                os.remove(pid_path)
            except OSError:
                pass
            print(f"[{name}] ERROR: local Ollama exited immediately (code {proc.returncode}; see {log_path})")
        else:
            print(f"[{name}] ERROR: local Ollama did not respond (see {log_path})")
        return False

    if btype == "ssh":
        if http_is_up(f"{url}/api/version"):
            print(f"[{name}] SSH tunnel already active at {url}")
            return True
        stop_pidfile(name, f"tunnel-{name}.pid")
        try:
            cmd, env, tool_lbl = build_ssh_tunnel_cmd(binfo)
        except (ValueError, TypeError, KeyError) as exc:
            print(f"[{name}] ERROR: {exc}")
            return False
        ssh_host = binfo["ssh_host"]
        local_port = int(binfo["local_port"])
        remote_port = int(binfo.get("remote_port", 11434))

        print(f"[{name}] Opening {tool_lbl} tunnel (127.0.0.1:{local_port} -> {ssh_host}:{remote_port})...")
        log_path = os.path.join(LOG_DIR, f"tunnel-{name}.log")
        rotate_log_if_needed(log_path)
        try:
            with open(log_path, "ab") as lf:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
        except OSError as exc:
            print(f"[{name}] ERROR: failed to launch {tool_lbl} tunnel: {exc}")
            return False
        pid_path = os.path.join(RUN_DIR, f"tunnel-{name}.pid")
        with open(pid_path, "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=12, interval=0.5, proc=proc):
            print(f"[{name}] OK -> {url} (via SSH {ssh_host})")
            return True
        if proc.poll() is not None:
            try:
                os.remove(pid_path)
            except OSError:
                pass
            print(f"[{name}] WARNING: SSH tunnel exited immediately (code {proc.returncode}; see {log_path})")
        else:
            print(f"[{name}] WARNING: tunnel opened but remote service did not respond at {url} (see {log_path})")
        return False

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
        if binfo.get("local_port"):
            forward_spec = f"127.0.0.1:{int(binfo['local_port'])}:127.0.0.1:{int(binfo.get('remote_port', 11434))}"
            stop_matching_procs(
                name,
                lambda argv: os.path.basename(argv[0]) in ("ssh", "autossh") and forward_spec in argv,
            )


def start_router(cfg):
    ensure_dirs()
    rurl = router_url(cfg)
    r_up_fn = _nodes_attr("router_is_up", router_is_up)
    if r_up_fn(rurl):
        print(f"[router] Router already running at {rurl}")
        return True
    print(f"[router] Starting unified router at {rurl}...")
    log_path = os.path.join(LOG_DIR, "router.log")
    rotate_log_if_needed(log_path)
    try:
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                [sys.executable, os.path.join(STACK_DIR, "router.py")],
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as exc:
        print(f"[router] ERROR: failed to launch router: {exc}")
        return False
    pid_path = os.path.join(RUN_DIR, "router.pid")
    with open(pid_path, "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))
    if wait_http(f"{rurl}/stats", max_tries=20, interval=0.3, proc=proc):
        print(f"[router] OK -> {rurl} (OpenAI: /v1 | Ollama: /api)")
        return True
    if proc.poll() is not None:
        try:
            os.remove(pid_path)
        except OSError:
            pass
    print(f"[router] ERROR: router did not respond (see {log_path})")
    return False


def start_enabled_backends(cfg):
    """Start enabled backends concurrently so offline SSH nodes never delay local/router startup."""
    enabled_items = [(n, b) for n, b in (cfg.get("backends") or {}).items() if is_enabled(b)]
    if not enabled_items:
        return
    start_fn = _nodes_attr("start_backend", start_backend)
    if len(enabled_items) == 1:
        start_fn(*enabled_items[0])
        return
    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(start_fn, name, binfo) for name, binfo in enabled_items]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                print(f"[start] Backend startup error: {exc}")


def ensure_router_running(cfg=None, quiet=False):
    """Ensure the unified router (and enabled backends) are running, auto-starting if down."""
    if cfg is None:
        cfg = _nodes_attr("load_config", load_config)()
    rurl = router_url(cfg)
    if _nodes_attr("router_is_up", router_is_up)(rurl):
        return True
    if not quiet:
        print(f"[auto-start] Router not running at {rurl}; starting llm-stack...")
    start_enabled_backends(cfg)
    return start_router(cfg)


def cmd_start():
    from .doctor import cmd_status
    from .upgrade import maybe_trigger_auto_upgrade

    cfg = _nodes_attr("load_config", load_config)()
    start_enabled_backends(cfg)
    start_router(cfg)
    print()
    cmd_status()
    maybe_trigger_auto_upgrade(cfg)


def cmd_stop():
    cfg = _nodes_attr("load_config", load_config)()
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

        stop_matching_procs("router", _is_router_proc, pass_pid=True)

    stop_pidfile("upgrade", "upgrade.pid", expected_substr="cli.py")
    stop_fn = _nodes_attr("stop_backend", stop_backend)
    for name, binfo in cfg.get("backends", {}).items():
        stop_fn(name, binfo)
    for path in glob.glob(os.path.join(RUN_DIR, "tunnel-*.pid")):
        fname = os.path.basename(path)
        stop_pidfile(fname.replace(".pid", ""), fname)


def cmd_mode(mode_arg=None):
    """Inspect or switch cluster orchestration mode ('parent-first' or 'offload') with instant router hot-reload."""
    cfg = _nodes_attr("load_config", load_config)()
    parent_b = get_parent_backend(cfg)
    cur_mode = get_orchestration_mode(cfg)
    children = [n for n, b in cfg.get("backends", {}).items() if get_node_role(cfg, n, b) == "child"]

    if not mode_arg:
        print("=== LLM STACK ORCHESTRATION MODE ===")
        print(f"Parent (coordinator) : {parent_b}")
        print(f"Children (workers)   : {', '.join(children) if children else '(none)'}")
        print(f"Active mode          : {cur_mode}\n")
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
