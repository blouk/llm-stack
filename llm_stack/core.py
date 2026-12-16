"""Core configuration, atomic persistence, topology helpers, and shared foundation re-exports."""

import json
import os
import re
import shutil
import socket
import stat
import tempfile
import urllib.parse

from .http_client import (
    RequestCancelled,
    _is_loopback_url,
    _urlopen,
    http_get_json,
    http_is_up,
    http_post_json,
    router_is_up as _router_is_up_impl,
    wait_http as _wait_http_impl,
)
from .model_catalog import (
    _strip_baked_ctx_from_tag,
    baked_ctx_model_name,
    base_model_key,
    normalize_model_name,
    resolve_route_in_config,
    split_model_tag,
)
from .process import (
    _infer_expected_process,
    _is_zombie_pid,
    _pid_matches_expected,
    build_ssh_tunnel_cmd,
    pid_alive as _pid_alive_impl,
    read_pidfile_alive as _read_pidfile_alive_impl,
    rotate_log_if_needed,
    stop_matching_procs,
    stop_pidfile as _stop_pidfile_impl,
)

STACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
VALID_POOL_STRATEGIES = ("least-busy", "round-robin", "failover", "fastest", "smart")
VALID_NODE_ROLES = ("parent", "child")
VALID_ORCHESTRATION_MODES = ("parent-first", "offload")
VALID_ENGINES = ("ollama", "llama.cpp")


def get_backend_engine(binfo):
    """Return normalized inference engine for a backend ('ollama' or 'llama.cpp')."""
    raw = str((binfo or {}).get("engine") or "ollama").strip().lower()
    if raw in ("llama.cpp", "llama-server", "llamacpp", "llama"):
        return "llama.cpp"
    return "ollama"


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


def atomic_write_text(path, content, encoding="utf-8", default_mode=None):
    """Atomically write text to path, preserving existing file permissions when overwriting."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    orig_mode = None
    try:
        orig_mode = stat.S_IMODE(os.stat(abs_path).st_mode)
    except OSError:
        pass
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(abs_path)}.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        target_mode = orig_mode if orig_mode is not None else default_mode
        if target_mode is not None:
            os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def save_config(cfg):
    payload = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(CONFIG_PATH, payload, encoding="utf-8")


def router_url(cfg):
    return f"http://{cfg.get('router_host', '127.0.0.1')}:{cfg.get('router_port', 11400)}"


def is_enabled(binfo):
    return binfo.get("enabled", True) is not False


def get_parent_backend(cfg):
    """Return the name of the orchestrating parent backend (explicit node_role='parent', else default_backend/local)."""
    backends = (cfg or {}).get("backends") or {}
    for bname, binfo in backends.items():
        if isinstance(binfo, dict) and binfo.get("node_role") == "parent":
            return bname
    default_b = (cfg or {}).get("default_backend", "local")
    if default_b in backends:
        return default_b
    for bname, binfo in backends.items():
        if isinstance(binfo, dict) and binfo.get("type") == "local":
            return bname
    return default_b


def get_node_role(cfg, bname, binfo=None):
    """Return 'parent' or 'child' for a backend, inferring cleanly for legacy configs without node_role."""
    if binfo is None:
        binfo = ((cfg or {}).get("backends") or {}).get(bname) or {}
    explicit = binfo.get("node_role") if isinstance(binfo, dict) else None
    if explicit in VALID_NODE_ROLES:
        return explicit
    return "parent" if bname == get_parent_backend(cfg) else "child"


def get_orchestration_mode(cfg):
    """Return the active cluster orchestration mode ('parent-first' or 'offload')."""
    mode = (cfg or {}).get("orchestration_mode", "parent-first")
    return mode if mode in VALID_ORCHESTRATION_MODES else "parent-first"


def resolve_route(cfg, requested_model):
    """Resolve a role, `<node>/<model>`, or bare model name using the active cluster parent fallback."""
    return resolve_route_in_config(cfg, requested_model, is_enabled, get_parent_backend)


def router_is_up(rurl, timeout=1.5):
    return _router_is_up_impl(rurl, timeout=timeout, is_up_fn=http_is_up)


def wait_http(url, max_tries=25, interval=0.5, proc=None):
    return _wait_http_impl(url, max_tries=max_tries, interval=interval, proc=proc, is_up_fn=http_is_up)


def pid_alive(pid):
    return _pid_alive_impl(pid, is_zombie_fn=_is_zombie_pid)


def read_pidfile_alive(pid_filename, expected_substr=None):
    return _read_pidfile_alive_impl(
        RUN_DIR,
        pid_filename,
        expected_substr=expected_substr,
        alive_fn=pid_alive,
        match_fn=_pid_matches_expected,
    )


def stop_pidfile(label, pid_filename, expected_substr=None):
    return _stop_pidfile_impl(
        RUN_DIR,
        label,
        pid_filename,
        expected_substr=expected_substr,
        alive_fn=pid_alive,
        match_fn=_pid_matches_expected,
    )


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


__all__ = [
    "CONFIG_PATH",
    "EXAMPLE_CONFIG_PATH",
    "LOG_DIR",
    "NAME_RE",
    "OLLAMA_BIN",
    "RUN_DIR",
    "RequestCancelled",
    "STACK_DIR",
    "VALID_ENGINES",
    "VALID_NODE_ROLES",
    "VALID_ORCHESTRATION_MODES",
    "VALID_POOL_STRATEGIES",
    "get_backend_engine",
    "_infer_expected_process",
    "_is_loopback_url",
    "_is_zombie_pid",
    "_pid_matches_expected",
    "_strip_baked_ctx_from_tag",
    "_urlopen",
    "atomic_write_text",
    "baked_ctx_model_name",
    "base_model_key",
    "build_ssh_tunnel_cmd",
    "ensure_config",
    "ensure_dirs",
    "find_free_local_port",
    "get_node_role",
    "get_orchestration_mode",
    "get_parent_backend",
    "http_get_json",
    "http_is_up",
    "http_post_json",
    "is_enabled",
    "load_config",
    "normalize_model_name",
    "pid_alive",
    "read_pidfile_alive",
    "resolve_route",
    "rotate_log_if_needed",
    "router_is_up",
    "router_url",
    "save_config",
    "split_model_tag",
    "stop_matching_procs",
    "stop_pidfile",
    "wait_http",
]
