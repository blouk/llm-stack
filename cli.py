#!/usr/bin/env python3
"""
Unified CLI for llm-stack:
- Lifecycle management: start | stop | restart | status | logs
- Dynamic machine management: node list|add|remove|enable|disable
- Dynamic role & pool management: role list|add|remove, pool list|add|remove
- Client integrations: opencode init|sync|status|wrapper
- Usage & workflows: warmup | test | ask | delegate | review | fix
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

STACK_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("LLM_STACK_CONFIG", os.path.join(STACK_DIR, "config.json"))
EXAMPLE_CONFIG_PATH = os.path.join(STACK_DIR, "config.example.json")
RUN_DIR = os.path.join(STACK_DIR, "run")
LOG_DIR = os.path.join(STACK_DIR, "logs")
OLLAMA_BIN = (
    os.environ.get("OLLAMA_BIN")
    or shutil.which("ollama")
    or os.path.expanduser("~/.local/bin/ollama")
)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
VALID_POOL_STRATEGIES = ("least-busy", "round-robin", "failover", "fastest")


def ensure_dirs():
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def ensure_config():
    if not os.path.exists(CONFIG_PATH) and os.path.exists(EXAMPLE_CONFIG_PATH):
        shutil.copyfile(EXAMPLE_CONFIG_PATH, CONFIG_PATH)
        print(f"[init] Created {CONFIG_PATH} from {EXAMPLE_CONFIG_PATH}")


def load_config():
    ensure_config()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg):
    tmp_path = CONFIG_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, CONFIG_PATH)


def router_url(cfg):
    return f"http://{cfg.get('router_host', '127.0.0.1')}:{cfg.get('router_port', 11400)}"


def is_enabled(binfo):
    return binfo.get("enabled", True) is not False


def http_get_json(url, timeout=2.5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def http_is_up(url, timeout=1.5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def wait_http(url, max_tries=25, interval=0.5):
    for _ in range(max_tries):
        if http_is_up(url):
            return True
        time.sleep(interval)
    return False


def http_post_json(url, payload, timeout=300.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        backend = r.headers.get("X-LLM-Backend", "?")
        model = r.headers.get("X-LLM-Model", "?")
        body = json.loads(r.read().decode("utf-8"))
        return body, backend, model


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_matches_expected(pid, expected_substr):
    """On Linux, verify /proc/<pid>/cmdline executable matches the expected process to guard against PID reuse."""
    if not expected_substr:
        return True
    cmdline_path = f"/proc/{pid}/cmdline"
    try:
        with open(cmdline_path, "rb") as f:
            raw = f.read()
        parts = [p.decode("utf-8", errors="replace").lower() for p in raw.split(b"\x00") if p]
        if not parts:
            return True
        target = expected_substr.lower()
        # Check executable (argv[0]) and script path (argv[1], e.g. python3 router.py), not arbitrary later args
        head = parts[:2] if len(parts) > 1 and not parts[1].startswith("-") else parts[:1]
        return any(target in tok for tok in head)
    except OSError:
        # Non-Linux or unreadable /proc entry: do not block stopping
        return True


def _infer_expected_process(pid_filename):
    if pid_filename.startswith("ollama-"):
        return "ollama"
    if pid_filename.startswith("tunnel-"):
        return "ssh"
    if pid_filename == "router.pid":
        return "router.py"
    return None


def stop_pidfile(label, pid_filename, expected_substr=None):
    path = os.path.join(RUN_DIR, pid_filename)
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as pf:
            pid = int(pf.read().strip())
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        return False

    expected = expected_substr if expected_substr is not None else _infer_expected_process(pid_filename)
    stopped = False
    if pid_alive(pid):
        if not _pid_matches_expected(pid, expected):
            print(f"[{label}] Stale PID {pid} belongs to an unrelated process; removing pidfile only")
        else:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(10):
                    if not pid_alive(pid):
                        break
                    time.sleep(0.2)
                if pid_alive(pid) and _pid_matches_expected(pid, expected):
                    os.kill(pid, signal.SIGKILL)
                stopped = True
                print(f"[{label}] Stopped (PID {pid})")
            except OSError:
                pass
    try:
        os.remove(path)
    except OSError:
        pass
    return stopped


def find_free_local_port(cfg, start_port=11435):
    used = {int(cfg.get("router_port", 11400))}
    for b in cfg.get("backends", {}).values():
        for key in ("port", "local_port"):
            if key in b and b[key] is not None:
                used.add(int(b[key]))
        p = urllib.parse.urlparse(b.get("url", ""))
        if p.hostname in ("127.0.0.1", "localhost") and p.port:
            used.add(int(p.port))

    port = start_port
    while port < 65000:
        if port not in used:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    pass
        port += 1
    raise RuntimeError("No free local port found")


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
                print(f"  Create a dedicated role: llm-stack role add my-role {name} {models[0]}")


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


# --- OPENCODE INTEGRATION ---

def _default_opencode_dir(custom_dir=None):
    if custom_dir:
        return os.path.abspath(os.path.expanduser(custom_dir))
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = os.path.expanduser(xdg) if xdg else os.path.expanduser("~/.config")
    return os.path.join(base, "opencode")


def _build_opencode_models(cfg):
    """Build OpenCode provider model definitions for enabled pools and roles."""
    models = {}
    pools = cfg.get("pools", {})
    roles = cfg.get("roles", {})
    backends = cfg.get("backends", {})

    for pname, pinfo in pools.items():
        targets = pinfo.get("targets", [])
        ctxs = []
        active = 0
        for t in targets:
            _, _, ctx, enabled = _resolve_target_meta(cfg, t)
            if enabled:
                active += 1
                ctxs.append(ctx)
        if active == 0:
            continue
        min_ctx = min(ctxs) if ctxs else 8192
        strategy = pinfo.get("strategy", "least-busy")
        models[pname] = {
            "name": f"[pool:{strategy}] {', '.join(targets)}",
            "limit": {
                "context": min_ctx,
                "output": min(4096, max(1024, min_ctx // 2)),
            },
        }

    for rname, rinfo in roles.items():
        bname = rinfo["backend"]
        binfo = backends.get(bname)
        if not (binfo and is_enabled(binfo)):
            continue
        ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
        models[rname] = {
            "name": f"[{bname}] {rinfo['model']}",
            "limit": {
                "context": ctx,
                "output": min(4096, max(1024, ctx // 2)),
            },
        }

    return models


def _pick_first_available(candidates, available):
    for c in candidates:
        if c in available:
            return c
    return next(iter(available.keys()), None)


def _default_opencode_permissions():
    """Safe default OpenCode permissions for local LLM workflows."""
    return {
        "edit": "ask",
        "bash": {
            "*": "ask",
            "git status*": "allow",
            "git diff*": "allow",
            "git log*": "allow",
            "git show*": "allow",
            "llm-stack status*": "allow",
            "llm-stack review*": "allow",
            "git push*": "deny",
        },
    }


def _render_opencode_agents(primary_plan, primary_code):
    return {
        "llm-architect.md": (
            "---\n"
            "description: Architecture, planning, and deep technical analysis offloaded via llm-stack\n"
            "mode: subagent\n"
            f"model: llm-stack/{primary_plan}\n"
            "permission:\n"
            "  edit: deny\n"
            "  bash: deny\n"
            "---\n"
            "You are a concise software architect running via llm-stack.\n"
            "Analyze the codebase, identify edge cases and risks, and produce clear, actionable implementation plans.\n"
            "Do not edit files or run shell commands; return concrete file paths, line references, and step-by-step recommendations.\n"
        ),
        "llm-coder.md": (
            "---\n"
            "description: Parallel coding worker load-balanced across active llm-stack GPUs\n"
            "mode: subagent\n"
            f"model: llm-stack/{primary_code}\n"
            "permission:\n"
            "  edit: ask\n"
            "  bash:\n"
            '    "*": ask\n'
            '    "git commit*": deny\n'
            '    "git push*": deny\n'
            '    "git reset*": deny\n'
            '    "rm -rf*": deny\n'
            "---\n"
            "You are a focused implementation worker running on llm-stack's load-balanced coding pool.\n"
            "Implement scoped edits cleanly, verify syntax or tests when possible, and keep responses concise.\n"
            "Never run git commit or git push.\n"
        ),
        "llm-reviewer.md": (
            "---\n"
            "description: Code reviewer running on secondary GPU with automatic fallback via llm-stack\n"
            "mode: subagent\n"
            f"model: llm-stack/{primary_plan}\n"
            "permission:\n"
            "  edit: deny\n"
            "  bash: deny\n"
            "---\n"
            "You are a strict code reviewer running via llm-stack.\n"
            "Inspect changes for bugs, security issues, concurrency hazards, and missing edge cases.\n"
            "Report findings ordered by severity with file paths and line numbers. Do not edit files or run shell commands.\n"
        ),
    }


def _render_opencode_skill(cfg):
    rurl = router_url(cfg)
    pools = cfg.get("pools", {})
    roles = cfg.get("roles", {})

    pool_lines = []
    for pname, pinfo in pools.items():
        targets = ", ".join(pinfo.get("targets", []))
        strategy = pinfo.get("strategy", "least-busy")
        pool_lines.append(f"- `{pname}` (`{strategy}` -> {targets}): {pinfo.get('description', '')}")

    role_lines = []
    for rname, rinfo in roles.items():
        role_lines.append(f"- `{rname}` (`{rinfo['backend']}:{rinfo['model']}`): {rinfo.get('description', '')}")

    pools_section = "\n".join(pool_lines) if pool_lines else "- (none configured)"
    roles_section = "\n".join(role_lines) if role_lines else "- (none configured)"

    return (
        "---\n"
        "name: llm-stack\n"
        "description: Offload parallel multi-GPU code reviews, secondary analysis, and heavy local inference to llm-stack across all active machines.\n"
        "compatibility: opencode\n"
        "---\n\n"
        "# llm-stack Multi-GPU Offloading\n\n"
        f"`llm-stack` runs a unified OpenAI + Ollama router at `{rurl}` orchestrating multiple local and remote GPUs.\n\n"
        "## When to use this skill\n"
        "- The user asks for a multi-model or parallel code review (`llm-stack review`).\n"
        "- You want a second opinion or heavy analysis offloaded to a secondary GPU without competing with the active model.\n"
        "- You need to verify which machines, models, or load-balanced pools are currently online.\n\n"
        "## Available pools (auto load-balanced with failover)\n"
        f"{pools_section}\n\n"
        "## Available roles\n"
        f"{roles_section}\n\n"
        "## Commands\n"
        "```bash\n"
        "# Check router health, active GPUs, loaded models, and pools\n"
        "llm-stack status\n\n"
        "# Start stack if router is not running\n"
        "llm-stack start\n\n"
        "# Parallel multi-machine code review with severity-ranked synthesis\n"
        "llm-stack review <file-or-dir>\n"
        "llm-stack review --diff --focus \"bugs and concurrency\"\n\n"
        "# Offload a focused prompt to a pool or specific role\n"
        "llm-stack ask auto-architect \"Review this design for edge cases: ...\"\n"
        "llm-stack ask auto-code \"Write unit tests for ...\"\n"
        "```\n\n"
        "## Guidelines\n"
        "- Prefer `llm-stack review --diff` before finalizing non-trivial changes.\n"
        "- Prefer pools (`auto-agent`, `auto-code`, `auto-fast`, `auto-architect`) over pinned remote roles so requests automatically fail over to `local` if a remote GPU is offline.\n"
        "- For OpenCode subagents configured with `llm-stack`, you can also delegate directly to `@llm-architect`, `@llm-coder`, or `@llm-reviewer`.\n"
    )


def cmd_opencode_init(args):
    cfg = load_config()
    oc_dir = _default_opencode_dir(args.config_dir)
    oc_cfg_path = os.path.join(oc_dir, "opencode.json")
    agents_dir = os.path.join(oc_dir, "agents")
    skill_path = os.path.join(oc_dir, "skills", "llm-stack", "SKILL.md")

    models = _build_opencode_models(cfg)
    if not models:
        print("Error: no enabled roles or pools found in llm-stack config.")
        sys.exit(1)

    primary_model = args.model or _pick_first_available(
        ("auto-agent", "chat-general", "auto-code", "code-fast"), models
    )
    small_model = args.small_model or _pick_first_available(
        ("auto-fast", "lou-fast", "auto-agent", "chat-general"), models
    )
    plan_model = args.plan_model or _pick_first_available(
        ("auto-architect", "architect-14b", "reasoner-8b", primary_model), models
    )
    coder_model = _pick_first_available(
        ("auto-code", "code-fast", "lou-7b", primary_model), models
    )

    for label, choice in (("model", primary_model), ("small-model", small_model), ("plan-model", plan_model)):
        if choice not in models:
            print(f"Error: --{label} '{choice}' is not an enabled pool or role. Available: {', '.join(models.keys())}")
            sys.exit(1)

    existing = {}
    if os.path.exists(oc_cfg_path):
        try:
            with open(oc_cfg_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if not isinstance(existing, dict):
                print(f"Error: {oc_cfg_path} does not contain a JSON object.")
                sys.exit(1)
        except json.JSONDecodeError as exc:
            print(f"Error: could not parse existing {oc_cfg_path}: {exc}")
            print("Fix JSON syntax (or remove JSONC comments) before syncing.")
            sys.exit(1)

    oc_cfg = dict(existing)
    oc_cfg.setdefault("$schema", "https://opencode.ai/config.json")

    providers = dict(oc_cfg.get("provider", {})) if isinstance(oc_cfg.get("provider"), dict) else {}
    providers["llm-stack"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "llm-stack (multi-GPU router)",
        "options": {
            "baseURL": f"{router_url(cfg)}/v1",
            "apiKey": "local",
        },
        "models": models,
    }
    oc_cfg["provider"] = providers

    if not args.keep_default_model:
        oc_cfg["model"] = f"llm-stack/{primary_model}"
        oc_cfg["small_model"] = f"llm-stack/{small_model}"
        agents_cfg = dict(oc_cfg.get("agent", {})) if isinstance(oc_cfg.get("agent"), dict) else {}
        plan_cfg = dict(agents_cfg.get("plan", {})) if isinstance(agents_cfg.get("plan"), dict) else {}
        plan_cfg["model"] = f"llm-stack/{plan_model}"
        if not getattr(args, "no_permissions", False):
            plan_cfg.setdefault("permission", {"edit": "deny"})
        agents_cfg["plan"] = plan_cfg
        oc_cfg["agent"] = agents_cfg

    permissions_updated = False
    if not getattr(args, "no_permissions", False):
        has_existing_perms = "permission" in oc_cfg or "permissions" in oc_cfg
        if getattr(args, "reset_permissions", False) or not has_existing_perms:
            oc_cfg.pop("permissions", None)
            oc_cfg["permission"] = _default_opencode_permissions()
            permissions_updated = True

    agent_files = _render_opencode_agents(plan_model, coder_model)
    skill_content = _render_opencode_skill(cfg)

    if args.dry_run:
        print(f"[dry-run] Target OpenCode directory: {oc_dir}")
        print(f"[dry-run] Would write {oc_cfg_path}:")
        print(json.dumps(oc_cfg, indent=2, ensure_ascii=False))
        if not args.no_agents:
            print(f"[dry-run] Would write agents in {agents_dir}: {', '.join(sorted(agent_files.keys()))}")
        if not args.no_skill:
            print(f"[dry-run] Would write skill: {skill_path}")
        return

    os.makedirs(oc_dir, exist_ok=True)
    if os.path.exists(oc_cfg_path):
        backup_path = oc_cfg_path + ".bak"
        shutil.copyfile(oc_cfg_path, backup_path)
        print(f"[opencode] Backed up existing config to {backup_path}")

    tmp_path = oc_cfg_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(oc_cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, oc_cfg_path)
    print(f"[opencode] Updated {oc_cfg_path}")
    print(f"  Provider baseURL : {router_url(cfg)}/v1 ({len(models)} models/pools)")
    if not args.keep_default_model:
        print(f"  Default model    : llm-stack/{primary_model}")
        print(f"  Small model      : llm-stack/{small_model}")
        print(f"  Plan agent model : llm-stack/{plan_model}")
        primary_ctx = models[primary_model]["limit"]["context"]
        if primary_ctx < 16384:
            print(
                f"  Warning          : '{primary_model}' context limit is {primary_ctx} (< 16384); "
                "OpenCode agent loops may silently truncate context and hallucinate."
            )
    else:
        print("  Default models   : preserved (--keep-default-model)")

    if permissions_updated:
        print("  Permissions      : safe defaults installed (edit=ask, bash=ask, git push=deny)")
    elif getattr(args, "no_permissions", False):
        print("  Permissions      : skipped (--no-permissions)")
    else:
        print("  Permissions      : preserved existing rules (use --reset-permissions to overwrite)")

    if not args.no_agents:
        os.makedirs(agents_dir, exist_ok=True)
        for fname, content in agent_files.items():
            fpath = os.path.join(agents_dir, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
        print(f"[opencode] Installed subagents in {agents_dir}: {', '.join(sorted(agent_files.keys()))}")

    if not args.no_skill:
        os.makedirs(os.path.dirname(skill_path), exist_ok=True)
        with open(skill_path, "w", encoding="utf-8") as f:
            f.write(skill_content)
        print(f"[opencode] Installed global skill: {skill_path}")

    print("\nTip: Run 'llm-stack opencode wrapper' to print a shell wrapper that auto-starts llm-stack.")


def cmd_opencode_status(args):
    cfg = load_config()
    rurl = router_url(cfg)
    oc_dir = _default_opencode_dir(args.config_dir)
    oc_cfg_path = os.path.join(oc_dir, "opencode.json")
    agents_dir = os.path.join(oc_dir, "agents")
    skill_path = os.path.join(oc_dir, "skills", "llm-stack", "SKILL.md")

    print("=== OPENCODE INTEGRATION STATUS ===")
    print(f"Config dir : {oc_dir}")
    print(f"Router API : {rurl} ({'UP' if http_is_up(f'{rurl}/health') else 'DOWN'})")

    if os.path.exists(oc_cfg_path):
        try:
            with open(oc_cfg_path, "r", encoding="utf-8") as f:
                oc_cfg = json.load(f)
            prov = (oc_cfg.get("provider") or {}).get("llm-stack")
            if prov:
                base_url = (prov.get("options") or {}).get("baseURL", "-")
                n_models = len(prov.get("models") or {})
                url_match = "OK" if base_url == f"{rurl}/v1" else f"MISMATCH (expected {rurl}/v1)"
                print(f"opencode.json : PRESENT | provider.llm-stack = {base_url} [{url_match}] ({n_models} models)")
                print(f"  model       : {oc_cfg.get('model', '(unset)')}")
                print(f"  small_model : {oc_cfg.get('small_model', '(unset)')}")
                plan_m = ((oc_cfg.get("agent") or {}).get("plan") or {}).get("model", "(unset)")
                print(f"  agent.plan  : {plan_m}")
                perms = oc_cfg.get("permission") or oc_cfg.get("permissions")
                print(
                    "  permissions : CONFIGURED"
                    if perms
                    else "  permissions : UNCONFIGURED (run 'llm-stack opencode sync' to install safe defaults)"
                )
            else:
                print("opencode.json : PRESENT (provider 'llm-stack' not configured; run 'llm-stack opencode init')")
        except Exception as exc:
            print(f"opencode.json : ERROR ({exc})")
    else:
        print("opencode.json : MISSING (run 'llm-stack opencode init')")

    expected_agents = ("llm-architect.md", "llm-coder.md", "llm-reviewer.md")
    present_agents = [a for a in expected_agents if os.path.exists(os.path.join(agents_dir, a))]
    print(f"Subagents     : {len(present_agents)}/{len(expected_agents)} ({', '.join(present_agents) if present_agents else 'none'})")
    print(f"Global skill  : {'INSTALLED' if os.path.exists(skill_path) else 'MISSING'} ({skill_path})")


def cmd_opencode_wrapper():
    cfg = load_config()
    rurl = router_url(cfg)
    print(
        "# Add this function to ~/.bashrc or ~/.zshrc to auto-start llm-stack\n"
        "# whenever you open OpenCode (works identically in WSL and over SSH):\n"
        "opencode() {\n"
        f"  curl -sf {rurl}/health >/dev/null 2>&1 || llm-stack start\n"
        '  command opencode "$@"\n'
        "}"
    )


# --- BENCHMARK / CHAT / DELEGATE ---

def stream_chat(cfg, role, messages, think=None):
    rurl = router_url(cfg)
    payload = {"model": role, "messages": messages, "stream": True}
    if think is not None:
        payload["think"] = think
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{rurl}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    full_text = []
    stats = {}
    with urllib.request.urlopen(req, timeout=600.0) as r:
        backend = r.headers.get("X-LLM-Backend", "?")
        model = r.headers.get("X-LLM-Model", "?")
        print(f"\033[2m[{role} -> {backend}:{model}]\033[0m", flush=True)
        for line in r:
            if not line.strip():
                continue
            chunk = json.loads(line.decode("utf-8"))
            content = chunk.get("message", {}).get("content", "")
            if content:
                sys.stdout.write(content)
                sys.stdout.flush()
                full_text.append(content)
            if chunk.get("done"):
                stats = chunk
        print()
    eval_count = stats.get("eval_count", 0)
    eval_ns = stats.get("eval_duration", 0)
    if eval_count and eval_ns:
        tps = eval_count / (eval_ns / 1e9)
        print(f"\033[2m({eval_count} tokens @ {tps:.1f} tok/s)\033[0m")
    return "".join(full_text)


def cmd_test(target_roles):
    cfg = load_config()
    rurl = router_url(cfg)
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})

    if not target_roles:
        defaults = [
            r
            for r in ("code-fast", "lou-fast", "architect-14b")
            if r in roles and is_enabled(backends.get(roles[r]["backend"], {}))
        ]
        seen_backends = {roles[r]["backend"] for r in defaults}
        for rname, rinfo in roles.items():
            b = rinfo["backend"]
            if b not in seen_backends and b in backends and is_enabled(backends[b]):
                defaults.append(rname)
                seen_backends.add(b)
        target_roles = defaults

    prompt = "Answer in exactly 2 short sentences: what is an SSH tunnel?"
    print(f"=== UNIFIED ROUTER BENCHMARK ({rurl}) ===\n")
    for role in target_roles:
        t0 = time.time()
        try:
            body, backend, model = http_post_json(
                f"{rurl}/api/chat",
                {
                    "model": role,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=240.0,
            )
            wall = time.time() - t0
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            load_s = body.get("load_duration", 0) / 1e9
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            ans = body.get("message", {}).get("content", "").strip().replace("\n", " ")
            print(f"[{role}] -> {backend}:{model}")
            print(f"  Speed    : {tps:.1f} tok/s | Tokens : {eval_c} | Load : {load_s:.1f}s | Total : {wall:.1f}s")
            print(f"  Response : {ans[:180]}")
            print()
        except Exception as exc:
            print(f"[{role}] ERROR: {exc}\n")

    print("--- VRAM status after benchmark ---")
    for name, binfo in backends.items():
        if not is_enabled(binfo):
            continue
        ps = http_get_json(f"{binfo['url']}/api/ps")
        for m in (ps or {}).get("models", []):
            size_gb = m.get("size", 0) / (1024**3)
            vram_gb = m.get("size_vram", 0) / (1024**3)
            pct = (vram_gb / size_gb * 100) if size_gb > 0 else 0
            print(f"  {name:14s} | {m['name']:30s} | {vram_gb:.1f}/{size_gb:.1f} GB VRAM ({pct:.0f}% GPU)")


def cmd_warmup(roles):
    cfg = load_config()
    rurl = router_url(cfg)
    if not roles:
        roles = [r for r in ("code-fast", "lou-7b") if r in cfg.get("roles", {})]
    for role in roles:
        print(f"Preloading '{role}'...", flush=True)
        try:
            _, backend, model = http_post_json(
                f"{rurl}/api/generate",
                {"model": role, "prompt": "", "stream": False},
                timeout=180.0,
            )
            print(f"  OK -> {backend}:{model} loaded in memory.")
        except Exception as exc:
            print(f"  ERROR on {role}: {exc}")


def cmd_ask(role, prompt_parts):
    cfg = load_config()
    stream_chat(cfg, role, [{"role": "user", "content": " ".join(prompt_parts)}])


def cmd_delegate(task_parts):
    cfg = load_config()
    task = " ".join(task_parts)
    print("=== STAGE 1: Architect Sub-Agent (architect-14b) ===")
    plan = stream_chat(
        cfg,
        "architect-14b",
        [
            {
                "role": "system",
                "content": "You are a concise software architect. Produce a short technical plan (max 5 bullet points) and key edge cases to handle, without writing full code.",
            },
            {"role": "user", "content": task},
        ],
    )
    print("\n=== STAGE 2: Fast Coding Agent (code-fast) ===")
    stream_chat(
        cfg,
        "code-fast",
        [
            {
                "role": "system",
                "content": "You are an expert developer. Implement the task cleanly following the provided architecture plan.",
            },
            {
                "role": "user",
                "content": f"Task:\n{task}\n\nApproved architecture plan:\n{plan}\n\nWrite the complete, clean implementation.",
            },
        ],
    )


# --- DYNAMIC MULTI-MACHINE PARALLEL CODE REVIEW ---

REVIEW_LENSES = [
    (
        "Bugs & edge cases",
        "logic bugs, edge cases, error handling, resource or process leaks",
    ),
    (
        "Security & architecture",
        "security vulnerabilities, input validation, networking, concurrency/race conditions, and design quality",
    ),
    (
        "Performance & reliability",
        "bottlenecks, timeouts, streaming/memory behavior, and fault resilience",
    ),
    (
        "Maintainability & portability",
        "readability, Linux/WSL portability, configuration handling, and technical debt",
    ),
]


def _model_review_score(model_name, role_name="", deep=False):
    text = f"{role_name} {model_name}".lower()
    m = re.search(r"(\d+(?:\.\d+)?)b\b", text)
    if m:
        size = float(m.group(1))
    elif "glm-4" in text or "glm4" in text:
        size = 30.0
    else:
        size = 7.0
    if not deep:
        # Favor models that stay fast in VRAM (7B-9B sweet spot); penalize slow CPU-offload 14B+ unless --deep
        if size > 10.0:
            score = 6.0 - (size - 10.0) * 0.2
        else:
            score = size
    else:
        score = size
    if "coder" in text or "code" in text:
        score += 3.0
    if "16k" in text:
        score += 1.0
    if deep and "architect" in text:
        score += 2.0
    if "uncensored" in text:
        score -= 2.0
    if "embed" in text:
        score -= 100.0
    return score


def _probe_online_backends(cfg):
    backends = cfg.get("backends", {})
    online = {}

    def _probe(name, binfo):
        tags = http_get_json(f"{binfo['url']}/api/tags", timeout=2.0)
        return name, tags

    enabled_items = [(n, b) for n, b in backends.items() if is_enabled(b)]
    if not enabled_items:
        return online

    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(_probe, n, b) for n, b in enabled_items]
        for fut in as_completed(futs):
            name, tags = fut.result()
            if tags is not None:
                online[name] = [m["name"] for m in tags.get("models", [])]
            else:
                print(f"[skip] Node '{name}' offline (ignored)")
    return online


def _discover_reviewers(cfg, explicit_roles=None, deep=False):
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    online = _probe_online_backends(cfg)
    reviewers = []

    if explicit_roles:
        for req in explicit_roles:
            if req in roles:
                rinfo = roles[req]
                bname = rinfo["backend"]
                model = rinfo["model"]
                ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": ctx})
                else:
                    print(f"[skip] Role '{req}' skipped (node '{bname}' offline or disabled)")
            elif "/" in req:
                bname, model = req.split("/", 1)
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": 8192})
                else:
                    print(f"[skip] Target '{req}' skipped (node '{bname}' offline or disabled)")
            else:
                print(f"[skip] Unknown role '{req}'")
        return reviewers

    # Auto-pick the best reviewer on every live machine
    for bname, binfo in backends.items():
        if bname not in online:
            continue
        installed = online[bname]
        if not installed:
            print(f"[skip] Node '{bname}' online but has no installed models")
            continue

        # 1. Explicit per-node review_role override if configured
        pref_role = binfo.get("review_role")
        if pref_role and pref_role in roles and roles[pref_role]["backend"] == bname:
            rinfo = roles[pref_role]
            ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
            reviewers.append(
                {"node": bname, "target": pref_role, "model": rinfo["model"], "ctx": ctx}
            )
            continue

        # 2. Best role configured for this machine whose model is installed
        node_roles = [
            (rname, rinfo)
            for rname, rinfo in roles.items()
            if rinfo.get("backend") == bname and rinfo.get("model") in installed
        ]
        if node_roles:
            best_rname, best_rinfo = max(
                node_roles,
                key=lambda item: _model_review_score(item[1]["model"], item[0], deep=deep),
            )
            ctx = int(best_rinfo.get("options", {}).get("num_ctx", 8192))
            reviewers.append(
                {"node": bname, "target": best_rname, "model": best_rinfo["model"], "ctx": ctx}
            )
            continue

        # 3. Fallback: best installed model directly via <node>/<model>
        best_model = max(installed, key=lambda m: _model_review_score(m, deep=deep))
        reviewers.append(
            {"node": bname, "target": f"{bname}/{best_model}", "model": best_model, "ctx": 8192}
        )

    return reviewers


REVIEW_IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    "run",
    "logs",
}

REVIEW_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".bin", ".o", ".a",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".wav", ".avi",
    ".sqlite", ".db", ".gguf", ".safetensors", ".pt", ".pth",
}

REVIEW_CODE_EXTS = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".go", ".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".java", ".kt", ".kts", ".cs", ".rb", ".php", ".swift", ".scala",
    ".lua", ".sql", ".sh", ".bash", ".zsh", ".fish", ".ps1",
    ".html", ".css", ".scss", ".sass", ".less", ".vue", ".svelte",
}

REVIEW_DOC_EXTS = {
    ".md", ".markdown", ".rst", ".txt", ".adoc", ".org",
}


def _review_file_priority(rel, full):
    """Order directory files so source code is prioritized before config and docs."""
    base = os.path.basename(rel)
    base_lower = base.lower()
    _, ext = os.path.splitext(base_lower)
    if base.startswith(".") or ext in REVIEW_DOC_EXTS or base_lower.startswith("license"):
        return 2
    if ext in REVIEW_CODE_EXTS or (not ext and os.access(full, os.X_OK)):
        return 0
    return 1


def _is_binary_file(path):
    _, ext = os.path.splitext(path.lower())
    if ext in REVIEW_BINARY_EXTS:
        return True
    try:
        with open(path, "rb") as f:
            sample = f.read(4096)
        return b"\x00" in sample
    except OSError:
        return True


def _iter_directory_files(dirpath, exts=None):
    norm_exts = None
    if exts:
        norm_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}

    abs_dir = os.path.abspath(dirpath)
    rel_paths = None

    # Prefer git ls-files inside a git repository to automatically respect .gitignore
    probe = subprocess.run(
        ["git", "-C", abs_dir, "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0 and probe.stdout.strip() == "true":
        ls_proc = subprocess.run(
            ["git", "-C", abs_dir, "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
        )
        if ls_proc.returncode == 0:
            rel_paths = [p for p in ls_proc.stdout.splitlines() if p.strip()]

    if rel_paths is None:
        rel_paths = []
        for root, dirs, files in os.walk(abs_dir):
            dirs[:] = sorted(
                d for d in dirs if d not in REVIEW_IGNORE_DIRS and not d.startswith(".")
            )
            for fname in sorted(files):
                full = os.path.join(root, fname)
                rel_paths.append(os.path.relpath(full, abs_dir))

    results = []
    for rel in sorted(set(rel_paths)):
        full = os.path.join(abs_dir, rel)
        if not os.path.isfile(full):
            continue
        if norm_exts is not None:
            _, ext = os.path.splitext(rel.lower())
            if ext not in norm_exts:
                continue
        if _is_binary_file(full):
            continue
        results.append((rel, full))
    results.sort(key=lambda item: (_review_file_priority(item[0], item[1]), item[0]))
    return results


REVIEW_BOUNDARY_RE = re.compile(
    r"^(?:\s*\d+\s*\|\s*)?"
    r"(?:def |async def |class |function |export |func |fn |struct |impl |interface |type |public |private |protected |## |diff --git )"
)
LINE_NUM_PREFIX_RE = re.compile(r"^\s*(\d+)\s*\|\s?")
FINDING_LINE_RE = re.compile(
    r"(?:\*\*([^*]+?)\*\*|([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+))\s*\(\s*Lines?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*\)",
    re.IGNORECASE,
)


def _strip_line_numbers(numbered_text):
    """Strip '  12 | ' prefixes added for review prompts back to raw source."""
    return "\n".join(LINE_NUM_PREFIX_RE.sub("", line, count=1) for line in numbered_text.splitlines())


def _extract_file_outline(name, numbered_text, max_chars=900):
    """Build a compact symbol/line outline (AST for Python, regex fallback otherwise)."""
    if not numbered_text or name in ("git diff", "stdin"):
        return ""

    entries = []
    if name.lower().endswith((".py", ".pyi")):
        raw = _strip_line_numbers(numbered_text)
        try:
            tree = ast.parse(raw)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    entries.append(f"{prefix} {node.name} (L{node.lineno}-{end_ln})")
                elif isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    methods = [
                        f"{m.name}(L{m.lineno})"
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if methods:
                        m_str = ", ".join(methods[:12])
                        if len(methods) > 12:
                            m_str += f", +{len(methods) - 12} more"
                        entries.append(f"class {node.name} (L{node.lineno}-{end_ln}): {m_str}")
                    else:
                        entries.append(f"class {node.name} (L{node.lineno}-{end_ln})")
        except SyntaxError:
            entries = []

    if not entries:
        for idx, line in enumerate(numbered_text.splitlines(), 1):
            if REVIEW_BOUNDARY_RE.match(line):
                m = LINE_NUM_PREFIX_RE.match(line)
                ln = int(m.group(1)) if m else idx
                clean = LINE_NUM_PREFIX_RE.sub("", line, count=1).strip()
                if len(clean) > 72:
                    clean = clean[:69] + "..."
                entries.append(f"L{ln}: {clean}")

    if not entries:
        return ""

    out = []
    used = 0
    for idx, entry in enumerate(entries):
        if used + len(entry) + 2 > max_chars:
            rem = len(entries) - idx
            if rem > 0:
                out.append(f"... (+{rem} more)")
            break
        out.append(entry)
        used += len(entry) + 2
    return "; ".join(out)


def _build_ground_truth_context(items, findings_blocks, max_chars=4500):
    """Build file outlines + exact verbatim excerpts around cited line numbers for synthesis verification."""
    by_name = {}
    by_base = {}
    base_counts = {}
    for name, numbered_text in items:
        lines = numbered_text.splitlines()
        by_name[name] = (numbered_text, lines)
        base = os.path.basename(name)
        base_counts[base] = base_counts.get(base, 0) + 1
        by_base[base] = name

    def _resolve_name(raw_name):
        cand = raw_name.strip().strip("`")
        if cand in by_name:
            return cand
        norm = cand.lstrip("./")
        if norm in by_name:
            return norm
        base = os.path.basename(cand)
        if base_counts.get(base) == 1 and base in by_base:
            return by_base[base]
        return None

    sections = []
    used = 0

    # 1. Compact file outlines for all reviewed files
    outline_lines = []
    for name, (numbered_text, lines) in by_name.items():
        outline = _extract_file_outline(name, numbered_text, max_chars=700)
        if outline:
            outline_lines.append(f"- {name} ({len(lines)} lines): {outline}")
        else:
            outline_lines.append(f"- {name} ({len(lines)} lines)")
    if outline_lines:
        outline_blk = "=== FILE OUTLINES ===\n" + "\n".join(outline_lines)
        sections.append(outline_blk)
        used += len(outline_blk) + 2

    # 2. Extract cited (file, line) ranges from raw findings
    cited_windows = {}
    invalid_notes = []
    seen_invalid = set()
    all_raw = "\n".join(findings_blocks)
    for m in FINDING_LINE_RE.finditer(all_raw):
        fname_raw = m.group(1) or m.group(2) or ""
        resolved = _resolve_name(fname_raw)
        if not resolved:
            continue
        start_ln = int(m.group(3))
        end_ln = int(m.group(4)) if m.group(4) else start_ln
        total_lines = len(by_name[resolved][1])
        if start_ln < 1 or start_ln > total_lines:
            key = (resolved, start_ln)
            if key not in seen_invalid:
                seen_invalid.add(key)
                invalid_notes.append(
                    f"- INVALID LINE CITATION: {resolved} has only {total_lines} lines (line {start_ln} does not exist)."
                )
            continue
        win_start = max(1, start_ln - 3)
        win_end = min(total_lines, max(start_ln, end_ln) + 3)
        cited_windows.setdefault(resolved, []).append((win_start, win_end))

    if invalid_notes:
        inv_blk = "=== INVALID CITATIONS ===\n" + "\n".join(invalid_notes[:12])
        sections.append(inv_blk)
        used += len(inv_blk) + 2

    # 3. Merge overlapping line windows per file and include verbatim ground-truth code
    for fname, windows in cited_windows.items():
        windows.sort()
        merged_wins = []
        for ws, we in windows:
            if merged_wins and ws <= merged_wins[-1][1] + 2:
                merged_wins[-1] = (merged_wins[-1][0], max(merged_wins[-1][1], we))
            else:
                merged_wins.append((ws, we))

        _, file_lines = by_name[fname]
        for ws, we in merged_wins:
            excerpt = "\n".join(file_lines[ws - 1 : we])
            blk = f"=== VERBATIM EXCERPT: {fname} (lines {ws}-{we}) ===\n{excerpt}"
            if used + len(blk) + 2 > max_chars:
                break
            sections.append(blk)
            used += len(blk) + 2

    return "\n\n".join(sections)


def _compute_chunk_budget(reviewers, explicit_chunk_size=None, explicit_max_chars=None, no_chunk=False):
    """Compute a safe per-chunk character budget based on active reviewers' num_ctx."""
    if explicit_chunk_size is not None:
        return max(2000, explicit_chunk_size)
    if explicit_max_chars is not None:
        return max(2000, explicit_max_chars)
    if no_chunk:
        return 28000
    min_ctx = min((r.get("ctx", 8192) for r in reviewers), default=8192)
    usable_tokens = max(2048, min_ctx - 2500)
    # ~3.0 chars/token for line-numbered code; cap at 24k chars to keep local 7B-14B models sharp
    return max(8000, min(24000, int(usable_tokens * 3.0)))


def _split_large_item(name, numbered_text, max_chars, overlap_lines=10):
    """Split an oversized numbered file/diff into overlapping line-aligned chunks with a symbol outline."""
    lines = numbered_text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return [{
            "label": name,
            "files": [name],
            "text": f"=== FILE: {name} ===\n",
            "partial_file": False,
        }]

    outline = _extract_file_outline(name, numbered_text, max_chars=min(900, max(250, max_chars // 12)))
    outline_prefix = f"[File outline — all symbols in {name}: {outline}]\n" if outline else ""

    header_reserve = (
        len(f"=== FILE: {name} (lines {total_lines}-{total_lines} of {total_lines}) ===\n")
        + len(outline_prefix)
        + 16
    )
    body_budget = max(1000, max_chars - header_reserve)

    slices = []
    start = 0
    while start < total_lines:
        used = 0
        end = start
        while end < total_lines:
            line_len = len(lines[end]) + 1
            if end > start and used + line_len > body_budget:
                break
            used += line_len
            end += 1

        # Prefer cutting right before a top-level function/class/diff boundary in the last 30%
        if end < total_lines:
            min_cut = start + max(1, int((end - start) * 0.7))
            for cand in range(end - 1, min_cut - 1, -1):
                if REVIEW_BOUNDARY_RE.match(lines[cand]):
                    end = cand
                    break

        slice_lines = list(lines[start:end])
        if len(slice_lines) == 1 and len(slice_lines[0]) > body_budget:
            slice_lines[0] = slice_lines[0][:body_budget] + " ... [LINE TRUNCATED]"

        m_start = LINE_NUM_PREFIX_RE.match(slice_lines[0])
        m_end = LINE_NUM_PREFIX_RE.match(slice_lines[-1])
        start_no = int(m_start.group(1)) if m_start else (start + 1)
        end_no = int(m_end.group(1)) if m_end else end

        body = "\n".join(slice_lines)
        slices.append({
            "label": f"{name} (lines {start_no}-{end_no})",
            "files": [name],
            "text": (
                f"=== FILE: {name} (lines {start_no}-{end_no} of {total_lines}) ===\n"
                f"{outline_prefix}{body}"
            ),
            "partial_file": True,
        })

        if end >= total_lines:
            break
        next_start = end - overlap_lines
        start = next_start if next_start > start else end

    return slices


def _run_static_analysis(items):
    """Run lightweight local static checks (stdlib + optional ruff/bandit/shellcheck) on reviewed files."""
    by_file = {}
    py_paths = []
    sh_paths = []

    for name, numbered_text in items:
        if name in ("git diff", "stdin") or name.startswith("git "):
            continue
        raw = _strip_line_numbers(numbered_text)
        lower = name.lower()
        first_line = raw.splitlines()[0] if raw.splitlines() else ""
        full_path = os.path.abspath(name) if os.path.isfile(name) else None

        if lower.endswith(".py"):
            try:
                ast.parse(raw, filename=name)
            except SyntaxError as exc:
                by_file.setdefault(name, []).append(
                    f"- **{name}** (Line {exc.lineno or 1}): [CRITICAL] Python SyntaxError: {exc.msg}"
                )
            if full_path:
                py_paths.append((name, full_path))
        elif lower.endswith(".json"):
            try:
                json.loads(raw)
            except json.JSONDecodeError as exc:
                by_file.setdefault(name, []).append(
                    f"- **{name}** (Line {exc.lineno}): [CRITICAL] Invalid JSON: {exc.msg}"
                )
        elif lower.endswith((".sh", ".bash")) or (
            first_line.startswith("#!") and ("bash" in first_line or first_line.endswith("/sh"))
        ):
            if full_path:
                sh_paths.append((name, full_path))
                if shutil.which("bash"):
                    proc = subprocess.run(["bash", "-n", full_path], capture_output=True, text=True, timeout=10)
                    if proc.returncode != 0:
                        msg = (proc.stderr or proc.stdout).strip().splitlines()[:3]
                        for line in msg:
                            by_file.setdefault(name, []).append(
                                f"- **{name}** (Line 1): [CRITICAL] Shell syntax error: {line}"
                            )

    if py_paths and shutil.which("ruff"):
        path_to_label = {fp: lbl for lbl, fp in py_paths}
        try:
            proc = subprocess.run(
                ["ruff", "check", "--output-format=concise", "--no-fix"] + [fp for _, fp in py_paths],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in proc.stdout.splitlines():
                m = re.match(r"^(.+?):(\d+):\d+:\s*([A-Z]\d+)\s+(.+)$", line.strip())
                if m:
                    fp, ln, code, desc = m.groups()
                    lbl = path_to_label.get(os.path.abspath(fp), fp)
                    sev = "CRITICAL" if code.startswith(("E9", "F82", "F81")) else "IMPORTANT"
                    by_file.setdefault(lbl, []).append(f"- **{lbl}** (Line {ln}): [{sev}] [ruff {code}] {desc}")
        except Exception:
            pass

    if sh_paths and shutil.which("shellcheck"):
        path_to_label = {fp: lbl for lbl, fp in sh_paths}
        try:
            proc = subprocess.run(
                ["shellcheck", "-f", "gcc"] + [fp for _, fp in sh_paths],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in proc.stdout.splitlines():
                m = re.match(r"^(.+?):(\d+):\d+:\s*(error|warning|note):\s*(.+)$", line.strip())
                if m:
                    fp, ln, level, desc = m.groups()
                    if level == "note":
                        continue
                    lbl = path_to_label.get(os.path.abspath(fp), fp)
                    sev = "CRITICAL" if level == "error" else "IMPORTANT"
                    by_file.setdefault(lbl, []).append(f"- **{lbl}** (Line {ln}): [{sev}] [shellcheck] {desc}")
        except Exception:
            pass

    return by_file


def _collect_review_items(args):
    """Collect prioritized (label, numbered_text) items from --diff, --branch, --commit, stdin, files, and dirs."""
    items = []
    if args.diff:
        proc = subprocess.run(["git", "diff"], capture_output=True, text=True)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            proc_staged = subprocess.run(
                ["git", "diff", "--cached"], capture_output=True, text=True
            )
            diff_txt = proc_staged.stdout.strip()
        if not diff_txt:
            print("Error: no changes found in git diff (working tree or staged).")
            sys.exit(1)
        items.append(("git diff", diff_txt))

    if getattr(args, "branch", None):
        ref = args.branch
        proc = subprocess.run(["git", "diff", f"{ref}...HEAD"], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"Error: git diff {ref}...HEAD failed: {proc.stderr.strip()}")
            sys.exit(1)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            print(f"Error: no diff found between '{ref}' and HEAD.")
            sys.exit(1)
        items.append((f"git diff {ref}...HEAD", diff_txt))

    if getattr(args, "commit", None):
        rev = args.commit
        proc = subprocess.run(["git", "show", "--patch", "--format=", rev], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"Error: git show {rev} failed: {proc.stderr.strip()}")
            sys.exit(1)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            print(f"Error: commit '{rev}' has an empty patch.")
            sys.exit(1)
        items.append((f"git commit {rev}", diff_txt))

    seen_paths = set()
    for target in args.files:
        if target == "-":
            items.append(("stdin", sys.stdin.read()))
        elif os.path.isdir(target):
            dir_files = _iter_directory_files(target, exts=args.ext)
            if not dir_files:
                print(f"[skip] No reviewable text files found in directory '{target}'.")
                continue
            for rel, full in dir_files:
                if full in seen_paths:
                    continue
                seen_paths.add(full)
                with open(full, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                numbered = "\n".join(
                    f"{idx:4d} | {line}" for idx, line in enumerate(content.splitlines(), 1)
                )
                label = rel if target in (".", "./") else os.path.join(target.rstrip("/"), rel)
                items.append((label, numbered))
        elif os.path.isfile(target):
            full = os.path.abspath(target)
            if full in seen_paths:
                continue
            seen_paths.add(full)
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            numbered = "\n".join(
                f"{idx:4d} | {line}" for idx, line in enumerate(content.splitlines(), 1)
            )
            items.append((target, numbered))
        else:
            print(f"Error: path not found '{target}'.")
            sys.exit(1)

    if not items:
        print("Usage: llm-stack review <file_or_dir...> | --diff | -")
        sys.exit(1)

    return items


def _build_review_chunks(items, chunk_chars, no_chunk=False, max_chunks=24):
    """Pack and/or split collected items into review chunks fitting chunk_chars."""
    if no_chunk:
        included_parts = []
        included_files = []
        skipped_files = []
        used = 0

        for name, txt in items:
            block = f"=== FILE: {name} ===\n{txt}"
            if used + len(block) <= chunk_chars:
                included_parts.append(block)
                included_files.append(name)
                used += len(block) + 2
            else:
                skipped_files.append(name)

        if not included_parts and items:
            first_name, first_txt = items[0]
            first_block = f"=== FILE: {first_name} ===\n{first_txt}"
            included_parts.append(first_block[:chunk_chars] + "\n... [TRUNCATED]")
            included_files.append(first_name)
            skipped_files = [lbl for lbl in skipped_files if lbl != first_name]
            print(
                f"[info] Large input ({len(first_block)} chars), truncated to {chunk_chars} chars (--no-chunk)."
            )

        if skipped_files:
            print(
                f"[info] Context budget ({chunk_chars} chars) reached (--no-chunk): skipped {len(skipped_files)} file(s): "
                f"{', '.join(skipped_files[:8])}{'...' if len(skipped_files) > 8 else ''}"
            )
            print("       Omit --no-chunk to enable automatic parallel chunking, or use --ext / --max-chars.")

        label = ", ".join(included_files) if len(included_files) <= 3 else (
            f"{included_files[0]}, {included_files[1]} (+{len(included_files) - 2} more)"
        )
        single = {
            "label": label,
            "files": included_files,
            "text": "\n\n".join(included_parts),
            "partial_file": False,
        }
        return [single], included_files, skipped_files, 0

    chunks = []
    cur_parts = []
    cur_files = []
    cur_used = 0

    def _flush():
        nonlocal cur_parts, cur_files, cur_used
        if not cur_parts:
            return
        if len(cur_files) <= 3:
            lbl = ", ".join(cur_files)
        else:
            lbl = f"{cur_files[0]}, {cur_files[1]} (+{len(cur_files) - 2} more)"
        chunks.append({
            "label": lbl,
            "files": list(cur_files),
            "text": "\n\n".join(cur_parts),
            "partial_file": False,
        })
        cur_parts = []
        cur_files = []
        cur_used = 0

    for name, txt in items:
        block = f"=== FILE: {name} ===\n{txt}"
        if len(block) > chunk_chars:
            chunks.extend(_split_large_item(name, txt, chunk_chars))
        else:
            if cur_parts and cur_used + len(block) > chunk_chars:
                _flush()
            cur_parts.append(block)
            cur_files.append(name)
            cur_used += len(block) + 2

    _flush()

    omitted_chunk_count = 0
    if max_chunks and max_chunks > 0 and len(chunks) > max_chunks:
        omitted_chunk_count = len(chunks) - max_chunks
        chunks = chunks[:max_chunks]

    included_files = []
    seen_inc = set()
    for ch in chunks:
        for fname in ch["files"]:
            if fname not in seen_inc:
                seen_inc.add(fname)
                included_files.append(fname)

    skipped_files = [name for name, _ in items if name not in seen_inc]
    return chunks, included_files, skipped_files, omitted_chunk_count


def _synthesize_findings(cfg, synth_rev, findings_blocks, omitted_rule, ground_truth="", stream_final=True):
    """Merge review findings into one deduplicated, ground-truth-verified severity-ranked report."""
    synth_ctx = synth_rev.get("ctx", 8192)
    synth_budget = max(8000, int(max(2048, synth_ctx - 3000) * 3.0))
    gt_rule = (
        "- A GROUND-TRUTH VERIFICATION section (actual file outlines and verbatim code excerpts around cited lines) is provided.\n"
        "- Cross-check EVERY claim against the ground truth: IMMEDIATELY DISCARD any finding that contradicts the actual code or file outline "
        "(e.g. claiming a method/function is missing when it exists in the outline, misquoting what a line does, or citing an out-of-range line).\n"
        if ground_truth
        else ""
    )
    synth_sys = (
        "You are a skeptical lead developer performing final verification on draft code reviews. "
        "Merge ONLY verified, concrete issues into one concise, deduplicated summary grouped under "
        "#### CRITICAL, #### IMPORTANT, and #### SUGGESTIONS.\n"
        "Rules:\n"
        f"{omitted_rule}"
        f"{gt_rule}"
        "- Discard false positives, speculative claims, unrequested HTTP methods (e.g. missing HEAD/PUT/DELETE), "
        "generic logging-vs-print/stderr nitpicks, broad-except nitpicks without a concrete failure mode, "
        "style/comment/docstring requests, and invalid syntax suggestions (such as comments in JSON).\n"
        "- Prefix every kept bullet with the exact filename and line number: `- **<filename>** (Line N): ...`.\n"
        "- Prefer an empty section or stating 'No concrete bugs were found.' over keeping any weak or unverified claim."
    )

    gt_block = f"\n\n{ground_truth}" if ground_truth else ""
    findings_budget = max(4000, synth_budget - len(gt_block))
    merged = "\n\n".join(findings_blocks)
    if len(merged) > findings_budget and len(findings_blocks) > 1:
        # Intermediate batch compaction when many chunks produced large raw reviews
        batches = []
        cur = []
        cur_len = 0
        for blk in findings_blocks:
            if cur and cur_len + len(blk) > findings_budget:
                batches.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            cur.append(blk)
            cur_len += len(blk) + 2
        if cur:
            batches.append("\n\n".join(cur))

        if len(batches) > 1:
            rurl = router_url(cfg)
            compacted = []
            for b_idx, batch_txt in enumerate(batches, 1):
                print(
                    f"  [synth] Compacting batch {b_idx}/{len(batches)} on {synth_rev['node']} ({synth_rev['target']})...",
                    flush=True,
                )
                payload = {
                    "model": synth_rev["target"],
                    "messages": [
                        {"role": "system", "content": synth_sys},
                        {"role": "user", "content": f"{batch_txt}{gt_block}"},
                    ],
                    "options": {"temperature": 0.1},
                    "stream": False,
                    "think": False,
                }
                body, _, _ = http_post_json(f"{rurl}/api/chat", payload, timeout=300.0)
                content = ((body.get("message") or {}).get("content") or "").strip()
                if content:
                    compacted.append(f"### Compacted batch {b_idx}\n{content}")
            if compacted:
                merged = "\n\n".join(compacted)

    user_content = (
        f"=== DRAFT REVIEWS TO VERIFY & MERGE ===\n{merged}\n\n"
        f"=== GROUND-TRUTH VERIFICATION CONTEXT ===\n{ground_truth}"
        if ground_truth
        else merged
    )

    if not stream_final:
        rurl = router_url(cfg)
        payload = {
            "model": synth_rev["target"],
            "messages": [
                {"role": "system", "content": synth_sys},
                {"role": "user", "content": user_content},
            ],
            "options": {"temperature": 0.1},
            "stream": False,
            "think": False,
        }
        body, _, _ = http_post_json(f"{rurl}/api/chat", payload, timeout=300.0)
        return ((body.get("message") or {}).get("content") or "").strip()

    return stream_chat(
        cfg,
        synth_rev["target"],
        [
            {"role": "system", "content": synth_sys},
            {"role": "user", "content": user_content},
        ],
        think=False,
    )


def cmd_review(args):
    items = _collect_review_items(args)

    if args.list_files:
        preview_budget = args.chunk_size or args.max_chars or (28000 if args.no_chunk else 18000)
        chunks, _, skipped_files, omitted_chunks = _build_review_chunks(
            items, preview_budget, no_chunk=args.no_chunk, max_chunks=args.max_chunks
        )
        total_chars = sum(len(txt) for _, txt in items)
        print(f"Matched {len(items)} target(s) ({total_chars} chars total):")
        for name, txt in items:
            print(f"  - {name} ({len(txt)} chars)")
        mode_str = "single-shot (--no-chunk)" if args.no_chunk else f"{len(chunks)} chunk(s) @ ~{preview_budget} chars/chunk"
        print(f"\nReview plan: {mode_str}")
        if not args.no_chunk:
            for idx, ch in enumerate(chunks, 1):
                print(f"  [{idx}/{len(chunks)}] {ch['label']} ({len(ch['text'])} chars)")
            if omitted_chunks:
                print(f"  [cap] {omitted_chunks} additional chunk(s) omitted by --max-chunks {args.max_chunks} (use --max-chunks 0 for unlimited)")
        if skipped_files:
            print(f"  [skipped] {', '.join(skipped_files)}")
        sys.exit(0)

    cfg = load_config()
    rurl = router_url(cfg)
    if not http_is_up(f"{rurl}/health"):
        print(f"Error: router is not running at {rurl}. Run 'llm-stack start'.")
        sys.exit(1)

    reviewers = _discover_reviewers(cfg, args.roles, deep=args.deep)
    if not reviewers:
        print("Error: no reachable machine available for review.")
        sys.exit(1)

    chunk_chars = _compute_chunk_budget(
        reviewers,
        explicit_chunk_size=args.chunk_size,
        explicit_max_chars=args.max_chars,
        no_chunk=args.no_chunk,
    )
    chunks, labels, skipped_labels, omitted_chunks = _build_review_chunks(
        items, chunk_chars, no_chunk=args.no_chunk, max_chunks=args.max_chunks
    )

    n = len(reviewers)
    chunked_mode = len(chunks) > 1
    mode_label = f"CHUNKED ({len(chunks)} chunks @ {chunk_chars} chars)" if chunked_mode else "SINGLE-CHUNK MULTI-LENS"
    print(f"=== DYNAMIC REVIEW ({n} active node{'s' if n > 1 else ''} | {mode_label}) ===")
    print(f"Target(s): {', '.join(labels)}")

    static_by_file = {}
    if not getattr(args, "no_static", False):
        static_by_file = _run_static_analysis(items)
        total_static = sum(len(v) for v in static_by_file.values())
        if total_static:
            print(f"\n=== STATIC PRE-CHECK ({total_static} finding(s)) ===")
            for fname, flines in static_by_file.items():
                for fl in flines[:10]:
                    print(f"  {fl}")
            for ch in chunks:
                ch_static = []
                for fname in ch["files"]:
                    ch_static.extend(static_by_file.get(fname, [])[:10])
                if ch_static:
                    ch["text"] = (
                        "=== STATIC ANALYSIS DIAGNOSTICS (VERIFIED) ===\n"
                        + "\n".join(ch_static)
                        + "\n\n"
                        + ch["text"]
                    )
    if omitted_chunks:
        print(
            f"[info] Chunk cap (--max-chunks {args.max_chunks}) reached: {omitted_chunks} chunk(s) omitted "
            "(use --max-chunks 0 for unlimited or --ext to filter)."
        )
    if skipped_labels:
        print(
            f"[info] Skipped {len(skipped_labels)} file(s): "
            f"{', '.join(skipped_labels[:8])}{'...' if len(skipped_labels) > 8 else ''}"
        )

    omitted_rule = ""
    if skipped_labels or omitted_chunks or chunked_mode:
        parts_note = []
        if chunked_mode:
            parts_note.append("each prompt shows only one slice/chunk of the codebase")
        if skipped_labels:
            omitted_preview = ", ".join(skipped_labels[:12])
            if len(skipped_labels) > 12:
                omitted_preview += f", ... (+{len(skipped_labels) - 12} more)"
            parts_note.append(f"omitted files: {omitted_preview}")
        detail = "; ".join(parts_note)
        omitted_rule = (
            f"- IMPORTANT: This is a PARTIAL codebase snapshot ({detail}). "
            "NEVER claim that functions, imports, CLI commands, or features are missing or unimplemented just because they are not shown in this slice.\n"
        )

    extra = f"\nAdditional requested focus: {args.focus}" if args.focus else ""

    def _make_sys_prompt(lens_title, lens_desc):
        return (
            "You are a thorough senior code reviewer. "
            f"Primary focus: {lens_title} ({lens_desc}).{extra}\n"
            "Rules:\n"
            f"{omitted_rule}"
            "- Carefully inspect the shown code for real bugs, crashes, unhandled edge cases, logic errors, "
            "race conditions, resource/socket leaks, silent failures, or security vulnerabilities.\n"
            "- Report up to 5 concrete, verifiable findings grounded in the exact code at the cited line number.\n"
            "- Only reply `No concrete bugs found.` after verifying there are genuinely no bugs, edge cases, or error-handling flaws in this slice.\n"
            "- Do NOT report: (a) functions/methods that already appear in the `[File outline]` header or unrequested HTTP methods (e.g. HEAD/PUT/DELETE), "
            "(b) using print/sys.stderr instead of the logging module, (c) pure comment, docstring, or type-hint requests, "
            "or (d) invalid syntax suggestions (such as comments in .json files).\n"
            "- Format every finding strictly as: `- **<exact_filename>** (Line N): [CRITICAL|IMPORTANT|SUGGESTION] <issue> — <fix>`."
        )

    def _run_one(rev, lens_title, sys_prompt, chunk_text, chunk_label="", chunk_idx=0):
        t0 = time.time()
        opts = {"temperature": 0.1}
        if args.max_tokens is not None:
            opts["num_predict"] = args.max_tokens
        payload = {
            "model": rev["target"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Review the following code:\n\n{chunk_text}"},
            ],
            "options": opts,
            "stream": False,
        }
        if not args.think:
            payload["think"] = False
        body, backend, model = http_post_json(
            f"{rurl}/api/chat",
            payload,
            timeout=600.0 if args.deep else 240.0,
        )
        wall = time.time() - t0
        eval_c = body.get("eval_count", 0)
        eval_ns = body.get("eval_duration", 0)
        tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
        msg = body.get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            thinking = (msg.get("thinking") or "").strip()
            if thinking:
                raise RuntimeError(
                    "model spent all tokens in thinking mode with empty final content (increase --max-tokens or omit --think)"
                )
            raise RuntimeError("empty response from backend (possible GPU/OOM crash; check Ollama logs)")
        return {
            "node": rev["node"],
            "target": rev["target"],
            "ctx": rev.get("ctx", 8192),
            "backend": backend,
            "model": model,
            "lens": lens_title,
            "chunk_idx": chunk_idx,
            "chunk_label": chunk_label,
            "content": content,
            "tokens": eval_c,
            "tps": tps,
            "wall": wall,
        }

    results = []
    if not chunked_mode:
        single_chunk = chunks[0]
        tasks = []
        for idx, rev in enumerate(reviewers):
            if n == 1:
                lens_title, lens_desc = (
                    "Full audit",
                    "critical bugs, security, edge cases, architecture, and maintainability",
                )
            else:
                lens_title, lens_desc = REVIEW_LENSES[idx % len(REVIEW_LENSES)]
            sys_prompt = _make_sys_prompt(lens_title, lens_desc)
            tasks.append((rev, lens_title, sys_prompt))
            print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) -> {lens_title}")
        print("\nRunning reviews in parallel...", flush=True)

        with ThreadPoolExecutor(max_workers=n) as pool:
            fut_map = {
                pool.submit(_run_one, rev, lt, sp, single_chunk["text"], single_chunk["label"], idx): (rev, lt)
                for idx, (rev, lt, sp) in enumerate(tasks)
            }
            for fut in as_completed(fut_map):
                rev, lt = fut_map[fut]
                try:
                    res = fut.result()
                    results.append(res)
                    print(
                        f"  [OK] {res['node']:10s} ({res['target']}) | {res['lens']} | "
                        f"{res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [ERR] {rev['node']} ({rev['target']}): {exc}", flush=True)
        results.sort(key=lambda r: r["chunk_idx"])
    else:
        for rev in reviewers:
            print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) [worker]")
        print(f"\nDispatching {len(chunks)} chunks across {n} node(s) (dynamic work-stealing)...", flush=True)

        full_lens_title = "Full audit"
        full_lens_desc = "critical bugs, security, edge cases, architecture, and maintainability"
        sys_prompt = _make_sys_prompt(full_lens_title, full_lens_desc)

        # Shared work queue with dynamic work-stealing, failover, and speculative straggler rescue
        pending = [
            {"idx": idx, "chunk": ch, "attempts": 0, "avoid_nodes": set()}
            for idx, ch in enumerate(chunks)
        ]
        in_flight = {}
        results_by_idx = {}
        completed_walls = []
        completed_by_node = {}
        cond = threading.Condition()
        active_threads = [n]
        stop_flag = [False]
        total_chunks = len(chunks)
        hedge_min = 30.0 if args.deep else 12.0
        hedge_max = 90.0 if args.deep else 45.0

        def _worker(rev):
            my_node = rev["node"]
            while True:
                job = None
                rescued_from = None
                with cond:
                    while True:
                        if stop_flag[0] or len(results_by_idx) >= total_chunks:
                            stop_flag[0] = True
                            active_threads[0] -= 1
                            cond.notify_all()
                            return

                        # 1. Pick next pending chunk not avoiding this node
                        pick_pos = None
                        for pos, cand in enumerate(pending):
                            if my_node not in cand["avoid_nodes"]:
                                pick_pos = pos
                                break
                        if pick_pos is not None:
                            job = pending.pop(pick_pos)
                            in_flight[job["idx"]] = {
                                "job": job,
                                "node": my_node,
                                "started": time.monotonic(),
                                "hedged": False,
                            }
                            break

                        # 2. Exit cleanly if no work remains (or only unassignable jobs and no other workers)
                        if not pending and not in_flight:
                            active_threads[0] -= 1
                            cond.notify_all()
                            return
                        if pending and not in_flight and active_threads[0] <= 1:
                            active_threads[0] -= 1
                            cond.notify_all()
                            return

                        # 3. Speculative straggler rescue (hedging) by proven fast workers
                        if not pending and completed_by_node.get(my_node, 0) > 0 and in_flight:
                            now = time.monotonic()
                            sorted_walls = sorted(completed_walls)
                            median_wall = sorted_walls[len(sorted_walls) // 2] if sorted_walls else 5.0
                            hedge_after = max(hedge_min, min(hedge_max, median_wall * 4.0))
                            oldest_idx = None
                            oldest_elapsed = 0.0
                            for c_idx, info in in_flight.items():
                                if (
                                    not info["hedged"]
                                    and info["node"] != my_node
                                    and c_idx not in results_by_idx
                                    and my_node not in info["job"]["avoid_nodes"]
                                ):
                                    elapsed = now - info["started"]
                                    if elapsed >= hedge_after and elapsed > oldest_elapsed:
                                        oldest_elapsed = elapsed
                                        oldest_idx = c_idx
                            if oldest_idx is not None:
                                info = in_flight[oldest_idx]
                                info["hedged"] = True
                                job = info["job"]
                                rescued_from = info["node"]
                                break

                        # 4. Stay alive while other workers have in-flight chunks (for failover/hedging)
                        cond.wait(timeout=1.0)

                ch = job["chunk"]
                try:
                    res = _run_one(rev, ch["label"], sys_prompt, ch["text"], ch["label"], job["idx"])
                    first_to_finish = False
                    done_n = 0
                    with cond:
                        if job["idx"] not in results_by_idx:
                            first_to_finish = True
                            results_by_idx[job["idx"]] = res
                            in_flight.pop(job["idx"], None)
                            completed_walls.append(res["wall"])
                            completed_by_node[my_node] = completed_by_node.get(my_node, 0) + 1
                            done_n = len(results_by_idx)
                            if done_n >= total_chunks:
                                stop_flag[0] = True
                            cond.notify_all()
                    if first_to_finish:
                        tag = f" [rescued from {rescued_from}]" if rescued_from else ""
                        print(
                            f"  [{done_n}/{total_chunks}] [OK] {res['node']:10s} ({res['target']}) | {ch['label']}{tag} | "
                            f"{res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)",
                            flush=True,
                        )
                except Exception as exc:
                    requeued = False
                    stale = False
                    retire_worker = False
                    with cond:
                        if job["idx"] in results_by_idx or stop_flag[0]:
                            stale = True
                        else:
                            if not rescued_from:
                                in_flight.pop(job["idx"], None)
                            elif job["idx"] in in_flight:
                                in_flight[job["idx"]]["hedged"] = False
                            job["avoid_nodes"].add(my_node)
                            if not rescued_from and len(job["avoid_nodes"]) < len(reviewers) and active_threads[0] > 1:
                                job["attempts"] += 1
                                pending.append(job)
                                requeued = True
                            # Retire a failing/timed-out worker if other healthy workers remain
                            if active_threads[0] > 1:
                                active_threads[0] -= 1
                                retire_worker = True
                            cond.notify_all()
                    if not stale:
                        suffix = " -> re-queued to another node" if requeued else ""
                        retire_tag = " [worker retired]" if retire_worker else ""
                        print(
                            f"  [ERR] {my_node:10s} ({rev['target']}) | {ch['label']}: {exc}{suffix}{retire_tag}",
                            flush=True,
                        )
                    if retire_worker:
                        return

        threads = [
            threading.Thread(target=_worker, args=(rev,), daemon=True)
            for rev in reviewers
        ]
        for t in threads:
            t.start()

        with cond:
            while len(results_by_idx) < total_chunks and active_threads[0] > 0:
                cond.wait(timeout=0.5)
            stop_flag[0] = True
            cond.notify_all()

        results = [results_by_idx[i] for i in sorted(results_by_idx)]

    if not results:
        print("No review completed successfully.")
        sys.exit(1)

    final_report = ""
    if len(results) == 1 or args.no_synth or args.raw:
        parts = []
        for res in results:
            header = f"\n================ {res['node'].upper()} : {res['lens']} ({res['model']}) ================"
            print(header)
            print(res["content"])
            parts.append(f"## {res['node']} ({res['model']}) — {res['lens']}\n\n{res['content']}")
        final_report = "\n\n".join(parts)

    if len(results) >= 2 and not args.no_synth:
        synth_override = getattr(args, "synth_role", None)
        if synth_override:
            s_node, s_model, s_ctx, s_en = _resolve_target_meta(cfg, synth_override)
            if not s_en:
                print(f"[warn] --synth-role '{synth_override}' is disabled; falling back to fastest reviewer.")
                synth_override = None
            else:
                synth_rev = {"node": s_node, "target": synth_override, "model": s_model, "ctx": s_ctx}
        if not synth_override:
            # Prefer a synthesizer with >=16k context among the fastest responsive nodes
            best_by_target = {}
            for r in results:
                prev = best_by_target.get(r["target"])
                if prev is None or r["tps"] > prev["tps"]:
                    best_by_target[r["target"]] = r
            synth_rev = max(
                best_by_target.values(),
                key=lambda r: (r.get("ctx", 8192) >= 16384, r["tps"]),
            )
        findings_blocks = []
        if static_by_file:
            static_all = [fl for flines in static_by_file.values() for fl in flines[:10]]
            findings_blocks.append("### Verified Static Analysis Pre-Check\n" + "\n".join(static_all))
        findings_blocks.extend(
            (
                f"### Chunk {r['chunk_idx'] + 1} ({r['chunk_label']}) — via {r['node']} ({r['model']})\n{r['content']}"
                if chunked_mode
                else f"### Review from {r['node']} ({r['model']}) — Focus: {r['lens']}\n{r['content']}"
            )
            for r in results
        )
        synth_title = "CHUNKED SYNTHESIS" if chunked_mode else "MULTI-NODE SYNTHESIS"
        gt_budget = max(2500, min(6000, int(max(2048, synth_rev.get("ctx", 8192) - 4000) * 1.2)))
        ground_truth = _build_ground_truth_context(items, findings_blocks, max_chars=gt_budget)
        print(
            f"\n================ {synth_title} (via {synth_rev['node']} / {synth_rev['target']}) ================",
            flush=True,
        )
        final_report = _synthesize_findings(
            cfg,
            synth_rev,
            findings_blocks,
            omitted_rule,
            ground_truth=ground_truth,
            stream_final=True,
        )

    if final_report:
        ensure_dirs()
        header_lines = [
            f"# Review base: {os.getcwd()}",
            f"# Review targets: {', '.join(labels)}",
        ]
        if skipped_labels:
            header_lines.append(f"# Review skipped: {', '.join(skipped_labels)}")
        header_meta = "\n".join(header_lines) + "\n\n"
        last_review_path = os.path.join(RUN_DIR, "last-review.md")
        with open(last_review_path, "w", encoding="utf-8") as f:
            f.write(f"{header_meta}{final_report.strip()}\n")
        if args.save:
            with open(args.save, "w", encoding="utf-8") as f:
                f.write(f"{header_meta}{final_report.strip()}\n")
            print(f"\n[saved] Review written to {args.save}")
        else:
            print(f"\n[saved] Last review cached at {last_review_path} (run 'llm-stack fix' to apply fixes)")


# --- SAFE SEARCH/REPLACE FIX WORKFLOW ---

SEARCH_REPLACE_RE = re.compile(
    r"<{4,}[ \t]*(?:SEARCH|ORIGINAL)[ \t]*\r?\n(.*?)\r?\n={4,}[ \t]*\r?\n(.*?)(?:\r?\n)?>{4,}[ \t]*(?:REPLACE|UPDATED)",
    re.DOTALL | re.IGNORECASE,
)

FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)


def _parse_search_replace_blocks(text):
    return [(m.group(1), m.group(2)) for m in SEARCH_REPLACE_RE.finditer(text)]


def _extract_full_file_fallback(raw_reply, original):
    """If the model returned a full rewritten file in a fenced code block, safely extract it."""
    matches = [m.group(1) for m in FENCED_CODE_RE.finditer(raw_reply)]
    if not matches:
        return None
    candidate = max(matches, key=len)
    orig_lines = len(original.splitlines())
    cand_lines = len(candidate.splitlines())
    # Guard against replacing a whole file with a tiny snippet
    if orig_lines >= 20 and cand_lines < int(orig_lines * 0.6):
        return None
    if original.endswith("\n") and not candidate.endswith("\n"):
        candidate += "\n"
    return candidate


def _match_and_replace_lines(original, search, replace):
    # Tier 1: exact substring match
    count = original.count(search)
    if count >= 1:
        return original.replace(search, replace, 1), count

    orig_lines = original.splitlines(keepends=True)
    search_lines = search.splitlines()
    if not search_lines:
        return None, 0

    # Tier 2: line-by-line rstrip match
    target_r = [l.rstrip() for l in search_lines]
    n = len(target_r)
    r_matches = []
    for i in range(len(orig_lines) - n + 1):
        if [orig_lines[i + j].rstrip() for j in range(n)] == target_r:
            r_matches.append(i)
    if len(r_matches) == 1:
        i = r_matches[0]
        nl = "\r\n" if orig_lines[i].endswith("\r\n") else "\n"
        rep_lines = [l + nl for l in replace.splitlines()]
        if replace == "":
            rep_lines = []
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    # Tier 3: unique stripped-line window match (auto-adjusts uniform indentation shift)
    target_s = [l.strip() for l in search_lines]
    s_matches = []
    for i in range(len(orig_lines) - n + 1):
        if [orig_lines[i + j].strip() for j in range(n)] == target_s:
            s_matches.append(i)
    if len(s_matches) == 1:
        i = s_matches[0]
        nl = "\r\n" if orig_lines[i].endswith("\r\n") else "\n"
        # Compute indentation delta between first non-empty matched original line and search line
        orig_indent = ""
        search_indent = ""
        for j in range(n):
            if orig_lines[i + j].strip():
                orig_indent = orig_lines[i + j][: len(orig_lines[i + j]) - len(orig_lines[i + j].lstrip(" \t"))]
                search_indent = search_lines[j][: len(search_lines[j]) - len(search_lines[j].lstrip(" \t"))]
                break

        rep_lines = []
        if replace != "":
            for line in replace.splitlines():
                if not line.strip():
                    rep_lines.append(nl)
                    continue
                if search_indent and line.startswith(search_indent):
                    adjusted = orig_indent + line[len(search_indent) :]
                else:
                    adjusted = orig_indent + line if not search_indent else line
                rep_lines.append(adjusted + nl)
        return "".join(orig_lines[:i] + rep_lines + orig_lines[i + n :]), 1

    return None, 0


def _apply_search_replace_blocks(original, blocks):
    updated = original
    applied = 0
    skipped = 0
    for idx, (search, replace) in enumerate(blocks, 1):
        if not search.strip():
            skipped += 1
            print(f"  [warn] Edit #{idx} has empty SEARCH block (skipped)")
            continue
        new_text, count = _match_and_replace_lines(updated, search, replace)
        if new_text is not None:
            if count > 1:
                print(f"  [warn] Edit #{idx} matched {count} times; applying to first occurrence only")
            updated = new_text
            applied += 1
        else:
            skipped += 1
            first_line = search.splitlines()[0].strip() if search.splitlines() else ""
            print(f"  [warn] Edit #{idx} did not match (starts with: {first_line[:70]!r}) — skipped")
    return updated, applied, skipped


def _check_syntax(filepath, content):
    _, ext = os.path.splitext(filepath.lower())
    if ext == ".py":
        try:
            ast.parse(content, filename=filepath)
            return True, "Python AST syntax OK"
        except SyntaxError as exc:
            return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
    if ext == ".json":
        try:
            json.loads(content)
            return True, "JSON syntax OK"
        except Exception as exc:
            return False, f"JSON syntax error: {exc}"
    first_line = content.splitlines()[0] if content.splitlines() else ""
    if ext in (".sh", ".bash") or ("bash" in first_line and first_line.startswith("#!")):
        proc = subprocess.run(["bash", "-n"], input=content, text=True, capture_output=True)
        if proc.returncode == 0:
            return True, "Bash syntax OK"
        err = (proc.stderr or "").strip().splitlines()[0] if proc.stderr else "syntax error"
        return False, f"Bash syntax error: {err}"
    return True, None


def _token_matches_file(line, rel_display, basename):
    """Match a filename token at path/word boundaries (avoids matching parent dir names)."""
    for tok in (rel_display, basename):
        if not tok:
            continue
        pat = r"(?<![\w./-])" + re.escape(tok) + r"(?![\w./-])"
        if re.search(pat, line, flags=re.IGNORECASE):
            return True
    return False


def _extract_file_guidance(guidance_body, rel_display, basename):
    """
    Extract only the review sections/bullets that specifically target (rel_display / basename),
    preventing cross-file bleed when fixing from a multi-file review report.
    """
    lines = guidance_body.splitlines()
    blocks = []  # list of (heading, item_header, item_lines)
    current_heading = ""
    current_file_heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("#"):
            # Track whether this heading is a severity heading or a file heading
            if re.search(r"\b(critical|important|suggestion|summary|review)\b", stripped, re.IGNORECASE):
                current_heading = stripped
                current_file_heading = ""
            else:
                current_file_heading = stripped
            i += 1
            continue

        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            item_lines = [line]
            item_header = stripped
            i += 1
            while i < len(lines):
                nxt = lines[i]
                nxt_s = nxt.strip()
                if not nxt_s:
                    # Peek ahead: keep blank line only if followed by indented continuation
                    if i + 1 < len(lines) and (lines[i + 1].startswith("  ") or lines[i + 1].startswith("\t")):
                        item_lines.append(nxt)
                        i += 1
                        continue
                    break
                if nxt_s.startswith("#") or re.match(r"^([-*]|\d+\.)\s+", nxt_s):
                    # Top-level bullet (not indented) starts a new item
                    if not (nxt.startswith("  ") or nxt.startswith("\t")):
                        break
                item_lines.append(nxt)
                i += 1
            blocks.append((current_heading, current_file_heading, item_header, item_lines))
            continue

        i += 1

    matched_by_heading = {}
    matched_count = 0
    for heading, file_heading, item_header, item_lines in blocks:
        # Match strictly on the bullet header or enclosing file heading (not arbitrary mentions in another file's body)
        if _token_matches_file(item_header, rel_display, basename) or (
            file_heading and _token_matches_file(file_heading, rel_display, basename)
        ):
            matched_by_heading.setdefault(heading, []).append("\n".join(item_lines))
            matched_count += 1

    if matched_count == 0:
        return "", 0

    out_parts = []
    for heading, items in matched_by_heading.items():
        if heading:
            out_parts.append(heading)
        out_parts.extend(items)
        out_parts.append("")
    return "\n".join(out_parts).strip(), matched_count


def _print_colored_diff(diff_lines):
    for line in diff_lines:
        if line.startswith("+++") or line.startswith("---"):
            print(f"\033[1m{line}\033[0m", end="")
        elif line.startswith("@@"):
            print(f"\033[36m{line}\033[0m", end="")
        elif line.startswith("+"):
            print(f"\033[32m{line}\033[0m", end="")
        elif line.startswith("-"):
            print(f"\033[31m{line}\033[0m", end="")
        else:
            print(line, end="")


def _parse_review_report(filepath):
    """Detect a saved llm-stack review report and extract its base dir and target files."""
    if not os.path.isfile(filepath):
        return False, None, []
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            head = [f.readline().strip() for _ in range(5)]
    except OSError:
        return False, None, []

    base_dir = None
    targets = []
    found_marker = False
    for line in head:
        if line.startswith("# Review base:"):
            base_dir = line.split(":", 1)[1].strip()
            found_marker = True
        elif line.startswith("# Review targets:"):
            raw = line.split(":", 1)[1].strip()
            targets = [t.strip() for t in raw.split(",") if t.strip() and t.strip() not in ("git diff", "stdin")]
            found_marker = True
    return found_marker, base_dir, targets


def _resolve_fix_files(targets, exts=None, base_dir=None):
    resolved = []
    seen = set()
    for target in targets:
        candidate = target
        if not os.path.exists(candidate) and base_dir:
            alt = os.path.join(base_dir, target)
            if os.path.exists(alt):
                candidate = alt
        if not os.path.exists(candidate):
            alt_stack = os.path.join(STACK_DIR, target)
            if os.path.exists(alt_stack):
                candidate = alt_stack

        if os.path.isdir(candidate):
            for _, full in _iter_directory_files(candidate, exts=exts):
                if full not in seen:
                    seen.add(full)
                    resolved.append(full)
        elif os.path.isfile(candidate):
            full = os.path.abspath(candidate)
            if full not in seen:
                seen.add(full)
                resolved.append(full)
        else:
            print(f"Error: path not found '{target}'.")
            sys.exit(1)
    return resolved


def cmd_fix(args):
    cfg = load_config()
    rurl = router_url(cfg)
    if not http_is_up(f"{rurl}/health"):
        print(f"Error: router is not running at {rurl}. Run 'llm-stack start'.")
        sys.exit(1)

    from_file = args.from_file
    raw_targets = list(args.files)
    report_base = None

    # Allow both `llm-stack fix run/last-review.md` and `llm-stack fix` (no args)
    if len(raw_targets) == 1 and not from_file:
        is_rep, rep_base, rep_targets = _parse_review_report(raw_targets[0])
        if is_rep:
            from_file = raw_targets[0]
            raw_targets = rep_targets
            report_base = rep_base
            print(f"[info] Detected review report '{from_file}' -> targeting: {', '.join(raw_targets)}")

    if not raw_targets:
        candidate_report = from_file or os.path.join(RUN_DIR, "last-review.md")
        if candidate_report != "-" and os.path.isfile(candidate_report):
            is_rep, rep_base, rep_targets = _parse_review_report(candidate_report)
            if is_rep and rep_targets:
                from_file = candidate_report
                raw_targets = rep_targets
                report_base = rep_base
                print(f"[info] Loaded targets from '{candidate_report}': {', '.join(raw_targets)}")

    target_files = _resolve_fix_files(raw_targets, exts=args.ext, base_dir=report_base)
    if not target_files:
        print("Usage: llm-stack fix [file_or_dir...|review.md] [--from review.md] [--instruction '...']")
        sys.exit(1)

    # Gather review / fix instructions
    guidance_parts = []
    if from_file:
        if from_file == "-":
            guidance_parts.append(sys.stdin.read())
        else:
            if not os.path.isfile(from_file):
                print(f"Error: review file not found '{from_file}'.")
                sys.exit(1)
            with open(from_file, "r", encoding="utf-8", errors="replace") as f:
                guidance_parts.append(f.read())
    elif not args.instruction:
        last_review = os.path.join(RUN_DIR, "last-review.md")
        if os.path.isfile(last_review):
            print(f"[info] Using cached last review: {last_review}")
            with open(last_review, "r", encoding="utf-8", errors="replace") as f:
                guidance_parts.append(f.read())
        else:
            print("Error: no review found. Run 'llm-stack review <file>' first, or pass --from <file> or --instruction '...'.")
            sys.exit(1)

    if args.instruction:
        guidance_parts.append(f"Additional user instruction:\n{args.instruction}")

    guidance = "\n\n".join(p.strip() for p in guidance_parts if p.strip())

    # Pick fixer model (explicit --role, or fastest/best online coding role)
    if args.role:
        fixer_target = args.role
    else:
        reviewers = _discover_reviewers(cfg, deep=args.deep)
        if not reviewers:
            print("Error: no reachable machine available.")
            sys.exit(1)
        # Prefer local coder if online, otherwise first discovered reviewer
        preferred = next((r for r in reviewers if r["node"] == cfg.get("default_backend", "local")), reviewers[0])
        fixer_target = preferred["target"]

    print(f"=== SAFE FIX MODE (model: {fixer_target}) ===")
    if args.dry_run:
        print("[mode] Dry-run enabled (no files will be modified)")
    if args.patch:
        print(f"[mode] Unified diff patch will be saved to {args.patch}")

    # Strip metadata header lines when isolating per-file findings
    guidance_body = "\n".join(
        line
        for line in guidance.splitlines()
        if not line.startswith("# Review base:")
        and not line.startswith("# Review targets:")
        and not line.startswith("# Review skipped:")
    )

    all_patches = []
    sys_prompt = (
        "You are a senior software engineer applying requested fixes to a source file.\n"
        "Apply every valid fix from the review or instruction that targets this file "
        "(skip only suggestions that would break syntax, such as comments in JSON).\n"
        "Output edits using one or more exact SEARCH/REPLACE blocks in this exact format:\n"
        "<<<<<<< SEARCH\n"
        "exact verbatim lines from the file\n"
        "=======\n"
        "replacement lines\n"
        ">>>>>>> REPLACE\n\n"
        "Rules:\n"
        "- Every SEARCH block MUST copy existing lines from the target file verbatim (exact indentation, no line numbers).\n"
        "- Keep each SEARCH block small (3-15 lines with 2-3 surrounding context lines); never copy the entire file into one block.\n"
        "- Keep changes minimal, preserve existing style, and output valid code."
    )

    for fpath in target_files:
        rel_display = os.path.relpath(fpath, os.getcwd())
        bname = os.path.basename(fpath)

        # Strictly isolate review findings for this file to prevent cross-file hallucinations
        file_guidance = guidance_body
        if from_file or not args.instruction:
            filtered_text, matched_count = _extract_file_guidance(guidance_body, rel_display, bname)
            if matched_count > 0:
                file_guidance = filtered_text
                if args.instruction:
                    file_guidance = f"{file_guidance}\n\nAdditional user instruction:\n{args.instruction}"
            elif not args.instruction and (
                len(target_files) > 1
                or re.search(r"\bno concrete bugs (?:were )?found\b", guidance_body, re.IGNORECASE)
            ):
                print(f"\n[skip] {rel_display} (no review findings targeting this file)")
                continue

        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            original = f.read()

        if len(original) > args.max_chars:
            print(f"\n[skip] {rel_display} is too large ({len(original)} chars > --max-chars {args.max_chars}).")
            continue

        print(f"\n--- Generating fixes for {rel_display} ({len(original.splitlines())} lines) ---", flush=True)
        user_prompt = (
            f"Target file to edit: {rel_display}\n"
            f"Apply the valid fixes below to {bname} using SEARCH/REPLACE blocks.\n\n"
            f"Findings / Fix instructions for {bname}:\n{file_guidance}\n\n"
            f"Current content of {rel_display}:\n```\n{original}\n```"
        )
        fix_opts = {"temperature": 0.0}
        if args.max_tokens is not None:
            fix_opts["num_predict"] = args.max_tokens

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        updated = None
        applied = 0
        raw_reply = ""
        for attempt in (1, 2):
            t0 = time.time()
            try:
                body, backend, model = http_post_json(
                    f"{rurl}/api/chat",
                    {
                        "model": fixer_target,
                        "messages": messages,
                        "options": fix_opts,
                        "think": False,
                        "stream": False,
                    },
                    timeout=420.0,
                )
            except Exception as exc:
                print(f"  [ERR] Model call failed: {exc}")
                break

            wall = time.time() - t0
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            raw_reply = (body.get("message", {}).get("content") or "").strip()
            attempt_lbl = "" if attempt == 1 else " (retry)"
            print(f"  [{backend}:{model}]{attempt_lbl} {eval_c} tok @ {tps:.1f} tok/s ({wall:.1f}s)")

            if "NO_CHANGES_NEEDED" in raw_reply and "<<<<<<< SEARCH" not in raw_reply:
                print("  No changes needed.")
                updated = original
                break

            blocks = _parse_search_replace_blocks(raw_reply)
            if blocks:
                cand, n_app, n_skip = _apply_search_replace_blocks(original, blocks)
                if n_app > 0 and cand != original:
                    updated = cand
                    applied = n_app
                    break
                retry_reason = f"Your SEARCH blocks did not match verbatim ({n_skip} failed)."
            else:
                fallback = _extract_full_file_fallback(raw_reply, original)
                if fallback is not None and fallback != original:
                    print("  [info] Model returned a full rewritten file; computing unified diff...")
                    updated = fallback
                    applied = 1
                    break
                retry_reason = (
                    "Your output contained neither valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks "
                    "nor a complete rewritten file."
                )

            if attempt == 1:
                print(f"  [retry] {retry_reason} Requesting strict format...")
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{retry_reason}\n"
                            "Retry now: output ONLY exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks "
                            "(copying original lines verbatim, 3-15 lines each), with no prose."
                        ),
                    }
                )
            else:
                print(f"  [warn] Still no applicable edits after retry ({retry_reason}).")
                if args.raw:
                    print(raw_reply)

        if updated is None or updated == original:
            continue

        syntax_ok, syntax_msg = _check_syntax(fpath, updated)
        if syntax_msg:
            tag = "OK" if syntax_ok else "WARN"
            print(f"  [check:{tag}] {syntax_msg}")

        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_display}",
                tofile=f"b/{rel_display}",
            )
        )
        if not diff_lines:
            print("  Diff is empty.")
            continue

        print()
        _print_colored_diff(diff_lines)
        print()
        all_patches.append("".join(diff_lines))

        if args.dry_run or args.patch:
            continue

        if not syntax_ok and not args.force:
            print(f"  [blocked] Refusing to write {rel_display} due to syntax error (pass --force to override).")
            continue

        should_apply = args.yes
        if not should_apply:
            try:
                ans = input(f"Apply {applied} edit(s) to {rel_display}? [y/N]: ").strip().lower()
                should_apply = ans in ("y", "yes", "o", "oui")
            except EOFError:
                should_apply = False

        if should_apply:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(updated)
            print(f"  [applied] Updated {rel_display}")
        else:
            print(f"  [skipped] Left {rel_display} unchanged")

    if args.patch and all_patches:
        with open(args.patch, "w", encoding="utf-8") as f:
            f.write("\n".join(all_patches))
        print(f"\n[patch] Saved unified diff to {args.patch} (apply with: git apply {args.patch})")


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


def build_parser():
    p = argparse.ArgumentParser(
        prog="llm-stack",
        description="Manage a multi-machine Ollama stack with a unified OpenAI + Ollama router.",
    )
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("start", help="Start all enabled nodes and the unified router")
    sub.add_parser("stop", help="Stop router, all managed SSH tunnels, and local Ollama")
    sub.add_parser("restart", help="Restart the full stack")
    sub.add_parser("status", help="Show node status, GPU/VRAM usage, and roles")
    p_stats = sub.add_parser("stats", help="Show router runtime metrics, backend latencies, and recent routed requests")
    p_stats.add_argument("-n", "--limit", type=int, default=15, help="Max recent requests to display (default: 15)")
    p_stats.add_argument("--json", action="store_true", help="Output raw JSON from /stats")
    sub.add_parser("logs", help="Show recent log entries")

    p_warm = sub.add_parser("warmup", help="Preload roles into memory")
    p_warm.add_argument("roles", nargs="*")

    p_test = sub.add_parser("test", help="Run timed tok/s benchmarks through the unified router")
    p_test.add_argument("roles", nargs="*")

    p_ask = sub.add_parser("ask", help="Query a role or <node>/<model> directly")
    p_ask.add_argument("role")
    p_ask.add_argument("prompt", nargs="+")

    p_del = sub.add_parser("delegate", help="Multi-agent demo (architect-14b -> code-fast)")
    p_del.add_argument("task", nargs="+")

    p_rev = sub.add_parser(
        "review",
        help="Dynamic parallel code review across all online nodes + merged synthesis",
    )
    p_rev.add_argument("files", nargs="*", help="File(s) or directory(ies) to review (or '-' for stdin)")
    p_rev.add_argument("--diff", action="store_true", help="Review current git diff")
    p_rev.add_argument("--branch", help="Review git diff against a base branch/ref (git diff <ref>...HEAD)")
    p_rev.add_argument("--commit", help="Review a specific git commit patch (git show <rev>)")
    p_rev.add_argument("--ext", nargs="+", help="Filter directory files by extension (e.g. --ext py sh)")
    p_rev.add_argument(
        "--synth-role",
        help="Force a specific role or <node>/<model> for final ground-truth synthesis (e.g. nwi-glm, architect-14b)",
    )
    p_rev.add_argument("--no-static", action="store_true", help="Disable static analysis pre-pass (ast/ruff/shellcheck/json)")
    p_rev.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Target characters per review chunk (default: auto-sized from active reviewers' num_ctx)",
    )
    p_rev.add_argument(
        "--max-chunks",
        type=int,
        default=24,
        help="Maximum number of chunks to dispatch in chunked mode (0 = unlimited, default: 24)",
    )
    p_rev.add_argument(
        "--no-chunk",
        action="store_true",
        help="Disable automatic chunking and truncate/skip to a single prompt",
    )
    p_rev.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Legacy alias for --chunk-size (or single-prompt budget with --no-chunk)",
    )
    p_rev.add_argument("--list-files", action="store_true", help="Preview matched files and chunk plan without calling models")
    p_rev.add_argument("--roles", nargs="+", help="Force specific roles or <node>/<model> targets")
    p_rev.add_argument("--deep", action="store_true", help="Prefer larger models (14B+) even if slower")
    p_rev.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per review (default: unlimited)")
    p_rev.add_argument("--focus", default="", help="Extra review instructions or focus area")
    p_rev.add_argument("--raw", action="store_true", help="Also print each node's raw review")
    p_rev.add_argument("--no-synth", action="store_true", help="Skip merged synthesis")
    p_rev.add_argument("--think", action="store_true", help="Enable extended thinking on reasoning models (needs larger --max-tokens)")
    p_rev.add_argument("--save", help="Save the review report to a Markdown file")

    p_fix = sub.add_parser(
        "fix",
        help="Generate safe SEARCH/REPLACE fixes from the last review (or --from / --instruction) with diff preview",
    )
    p_fix.add_argument("files", nargs="*", help="File(s), directory(ies), or a saved review report (defaults to last review targets)")
    p_fix.add_argument("--from", dest="from_file", help="Path to a saved review file (or '-' for stdin; defaults to last review)")
    p_fix.add_argument("--instruction", "-i", default="", help="Direct fix instruction (optional if using a review)")
    p_fix.add_argument("--role", help="Force a specific role or <node>/<model> (default: auto-selected coder)")
    p_fix.add_argument("--deep", action="store_true", help="Prefer larger models (14B+) when auto-selecting")
    p_fix.add_argument("--ext", nargs="+", help="Filter directory files by extension (e.g. --ext py)")
    p_fix.add_argument("--max-chars", type=int, default=40000, help="Max file size in characters (default: 40000)")
    p_fix.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per file (default: unlimited)")
    p_fix.add_argument("--dry-run", action="store_true", help="Preview diffs only without modifying files")
    p_fix.add_argument("--patch", help="Write unified diff to a patch file (compatible with git apply)")
    p_fix.add_argument("--yes", "-y", action="store_true", help="Apply edits without interactive confirmation")
    p_fix.add_argument("--force", action="store_true", help="Allow --yes even if syntax validation warns")
    p_fix.add_argument("--raw", action="store_true", help="Print raw model output if no SEARCH/REPLACE blocks matched")

    p_node = sub.add_parser("node", help="Add, remove, enable, or disable machines")
    nsub = p_node.add_subparsers(dest="node_cmd")

    nsub.add_parser("list", help="List all configured machines")

    p_nadd = nsub.add_parser("add", help="Add a new machine (via SSH tunnel or direct HTTP URL)")
    p_nadd.add_argument("name", help="Short machine name (e.g. gpu2, mac, server)")
    p_nadd.add_argument("--ssh", help="~/.ssh/config alias or user@host (creates an SSH tunnel)")
    p_nadd.add_argument("--ssh-port", type=int, help="SSH port if different from 22")
    p_nadd.add_argument("--remote-port", type=int, default=11434, help="Remote Ollama port (default: 11434)")
    p_nadd.add_argument("--local-port", type=int, help="Local tunnel port (default: auto >= 11435)")
    p_nadd.add_argument("--url", help="Direct HTTP URL (e.g. http://192.168.1.50:11434)")
    p_nadd.add_argument("--desc", default="", help="Human-readable machine description")
    p_nadd.add_argument("--replace", action="store_true", help="Overwrite if the node already exists")
    p_nadd.add_argument("--connect", action="store_true", help="Open tunnel even if router is stopped")

    p_nrm = nsub.add_parser("remove", help="Remove a machine and close its tunnel")
    p_nrm.add_argument("name", help="Name of the machine to remove")
    p_nrm.add_argument("--keep-roles", action="store_true", help="Keep roles pointing to this machine")
    p_nrm.add_argument("--force", action="store_true", help="Allow removing 'local'")

    p_nen = nsub.add_parser("enable", help="Re-enable a disabled machine")
    p_nen.add_argument("name")

    p_ndis = nsub.add_parser("disable", help="Temporarily disable a machine (keeps config)")
    p_ndis.add_argument("name")

    p_role = sub.add_parser("role", help="Manage role aliases (e.g. code-fast, architect-14b)")
    rsub = p_role.add_subparsers(dest="role_cmd")

    rsub.add_parser("list", help="List all roles")

    p_radd = rsub.add_parser("add", help="Add or update a role")
    p_radd.add_argument("role", help="Role name (e.g. chat-mac, big-32b)")
    p_radd.add_argument("node", help="Target machine name (e.g. local, lou, gpu2)")
    p_radd.add_argument("model", help="Exact Ollama model name on that machine")
    p_radd.add_argument("--ctx", type=int, default=8192, help="Default num_ctx context length (default: 8192)")
    p_radd.add_argument("--desc", default="", help="Role description")

    p_rrm = rsub.add_parser("remove", help="Remove a role")
    p_rrm.add_argument("role")

    p_pool = sub.add_parser("pool", help="Manage load-balanced pools with automatic failover")
    psub = p_pool.add_subparsers(dest="pool_cmd")

    psub.add_parser("list", help="List all configured pools")

    p_padd = psub.add_parser("add", help="Add or update a load-balanced pool")
    p_padd.add_argument("pool", help="Pool name (e.g. auto-code, auto-fast)")
    p_padd.add_argument("targets", nargs="+", help="Ordered list of role names or <node>/<model> targets")
    p_padd.add_argument(
        "--strategy",
        choices=VALID_POOL_STRATEGIES,
        default="least-busy",
        help="Routing strategy: least-busy (default), round-robin, failover, or fastest",
    )
    p_padd.add_argument("--desc", default="", help="Pool description")

    p_prm = psub.add_parser("remove", help="Remove a pool")
    p_prm.add_argument("pool")

    p_mod = sub.add_parser("model", help="Inspect installed models and bake num_ctx variants for /v1 clients")
    msub = p_mod.add_subparsers(dest="model_cmd")
    msub.add_parser("list", help="List installed models and baked num_ctx per online node")
    p_msync = msub.add_parser("sync-ctx", help="Create baked Ollama model variants matching each role's options.num_ctx")
    p_msync.add_argument("--role", help="Only sync a single role")
    p_msync.add_argument("--update-config", action="store_true", help="Update config.json roles to point to baked variants")
    p_msync.add_argument("--dry-run", action="store_true", help="Preview model creations without calling /api/create")

    p_oc = sub.add_parser("opencode", help="Configure OpenCode to use llm-stack (provider, subagents, global skill)")
    osub = p_oc.add_subparsers(dest="opencode_cmd")

    for oc_alias in ("init", "sync"):
        p_oi = osub.add_parser(
            oc_alias,
            help="Install or sync OpenCode provider config, subagents, and global skill",
        )
        p_oi.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")
        p_oi.add_argument("--model", help="Override default primary model/pool under llm-stack")
        p_oi.add_argument("--small-model", help="Override small_model/pool under llm-stack")
        p_oi.add_argument("--plan-model", help="Override agent.plan model/pool under llm-stack")
        p_oi.add_argument(
            "--keep-default-model",
            action="store_true",
            help="Only register provider/subagents/skill without changing default model or small_model",
        )
        p_oi.add_argument("--no-agents", action="store_true", help="Skip installing Markdown subagents")
        p_oi.add_argument("--no-skill", action="store_true", help="Skip installing the global llm-stack skill")
        p_oi.add_argument(
            "--no-permissions",
            action="store_true",
            help="Skip installing safe default permission rules in opencode.json",
        )
        p_oi.add_argument(
            "--reset-permissions",
            action="store_true",
            help="Overwrite existing permission rules in opencode.json with safe defaults",
        )
        p_oi.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")

    p_os = osub.add_parser("status", help="Check OpenCode integration status")
    p_os.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")

    osub.add_parser("wrapper", help="Print a bash/zsh wrapper function to auto-start llm-stack before opencode")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "start":
        cmd_start()
    elif args.cmd == "stop":
        cmd_stop()
    elif args.cmd == "restart":
        cmd_stop()
        time.sleep(0.8)
        cmd_start()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "stats":
        cmd_stats(args)
    elif args.cmd == "logs":
        cmd_logs()
    elif args.cmd == "warmup":
        cmd_warmup(args.roles)
    elif args.cmd == "test":
        cmd_test(args.roles)
    elif args.cmd == "ask":
        cmd_ask(args.role, args.prompt)
    elif args.cmd == "delegate":
        cmd_delegate(args.task)
    elif args.cmd == "review":
        cmd_review(args)
    elif args.cmd == "fix":
        cmd_fix(args)
    elif args.cmd == "node":
        if args.node_cmd == "list":
            cmd_node_list()
        elif args.node_cmd == "add":
            cmd_node_add(args)
        elif args.node_cmd == "remove":
            cmd_node_remove(args)
        elif args.node_cmd == "enable":
            cmd_node_toggle(args.name, True)
        elif args.node_cmd == "disable":
            cmd_node_toggle(args.name, False)
        else:
            parser.parse_args(["node", "--help"])
    elif args.cmd == "role":
        if args.role_cmd == "list":
            cmd_role_list()
        elif args.role_cmd == "add":
            cmd_role_add(args)
        elif args.role_cmd == "remove":
            cmd_role_remove(args)
        else:
            parser.parse_args(["role", "--help"])
    elif args.cmd == "pool":
        if args.pool_cmd == "list":
            cmd_pool_list()
        elif args.pool_cmd == "add":
            cmd_pool_add(args)
        elif args.pool_cmd == "remove":
            cmd_pool_remove(args)
        else:
            parser.parse_args(["pool", "--help"])
    elif args.cmd == "model":
        if args.model_cmd == "list":
            cmd_model_list()
        elif args.model_cmd == "sync-ctx":
            cmd_model_sync_ctx(args)
        else:
            parser.parse_args(["model", "--help"])
    elif args.cmd == "opencode":
        if args.opencode_cmd in ("init", "sync"):
            cmd_opencode_init(args)
        elif args.opencode_cmd == "status":
            cmd_opencode_status(args)
        elif args.opencode_cmd == "wrapper":
            cmd_opencode_wrapper()
        else:
            parser.parse_args(["opencode", "--help"])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
