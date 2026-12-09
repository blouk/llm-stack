"""Core configuration, HTTP, port, and PID utilities for llm-stack."""

import http.client
import io
import json
import os
import re
import shutil
import signal
import socket
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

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


def split_model_tag(name):
    """Split an Ollama/OCI model reference into (repo, tag_or_None), preserving registry host ports."""
    if not name:
        return "", None
    last_slash = name.rfind("/")
    colon_idx = name.find(":", last_slash + 1)
    if colon_idx == -1:
        return name, None
    return name[:colon_idx], name[colon_idx + 1 :]


def normalize_model_name(name):
    """Normalize an Ollama model name so bare references match ':latest' reported by /api/tags and /api/ps."""
    if not name:
        return ""
    repo, tag = split_model_tag(name.strip())
    return f"{repo}:{tag}" if tag else f"{repo}:latest"


def _strip_baked_ctx_from_tag(tag):
    """Remove an existing baked context suffix (e.g. '-16k', '-12000', or bare '16k') from a tag."""
    low = (tag or "").strip()
    if not low:
        return "latest"
    if re.fullmatch(r"(?:\d+k|\d{4,})", low, re.IGNORECASE):
        return "latest"
    cleaned = re.sub(r"-(?:\d+k|\d{4,})$", "", low, flags=re.IGNORECASE)
    return cleaned or "latest"


def base_model_key(name):
    """Normalize baked context suffixes (e.g. 'qwen2.5-coder:7b-16k' -> 'qwen2.5-coder:7b')."""
    repo, tag = split_model_tag(name)
    if tag is None:
        return f"{repo.lower()}:latest"
    tag_clean = _strip_baked_ctx_from_tag(tag.lower())
    return f"{repo.lower()}:{tag_clean}"


def baked_ctx_model_name(base_model, ctx):
    """Generate a clean Ollama model tag encoding the baked context length (e.g. qwen2.5-coder:14b-16k)."""
    suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    repo, tag = split_model_tag(base_model)
    if tag is None:
        return f"{repo}:{suffix}"
    clean_tag = _strip_baked_ctx_from_tag(tag)
    if clean_tag.lower() == "latest":
        return f"{repo}:{suffix}"
    return f"{repo}:{clean_tag}-{suffix}"


def build_ssh_tunnel_cmd(binfo):
    """Build an autossh/ssh port-forward command and environment for an SSH backend."""
    ssh_host = (binfo.get("ssh_host") or "").strip()
    local_port = binfo.get("local_port")
    if not ssh_host or not local_port:
        raise ValueError("Missing ssh_host or local_port")
    if ssh_host.startswith("-"):
        raise ValueError(f"Invalid ssh_host '{ssh_host}': must not start with '-'")
    remote_port = int(binfo.get("remote_port", 11434))
    ssh_port = binfo.get("ssh_port")

    autossh_bin = shutil.which("autossh")
    env = os.environ.copy()
    if autossh_bin:
        env["AUTOSSH_GATETIME"] = "0"
        cmd = [autossh_bin, "-M", "0", "-NT"]
        tool_lbl = "autossh"
    else:
        cmd = ["ssh", "-NT"]
        tool_lbl = "SSH"
    cmd += [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2",
    ]
    if ssh_port:
        cmd += ["-p", str(int(ssh_port))]
    cmd += ["-L", f"127.0.0.1:{int(local_port)}:127.0.0.1:{remote_port}", "--", ssh_host]
    return cmd, env, tool_lbl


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


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_loopback_url(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _urlopen(req_or_url, timeout=2.5):
    url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else req_or_url
    if _is_loopback_url(url):
        return _NO_PROXY_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


def http_get_json(url, timeout=2.5):
    try:
        with _urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def http_is_up(url, timeout=1.5):
    try:
        with _urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def router_is_up(rurl, timeout=1.5):
    """Fast local liveness check for the router (uses /stats so offline remote backends never cause false DOWN)."""
    base = rurl.rstrip("/")
    if http_is_up(f"{base}/stats", timeout=timeout):
        return True
    return http_is_up(f"{base}/health", timeout=timeout)


def wait_http(url, max_tries=25, interval=0.5, proc=None):
    for _ in range(max_tries):
        if proc is not None and proc.poll() is not None:
            return False
        if http_is_up(url):
            return True
        time.sleep(interval)
    return False


class RequestCancelled(RuntimeError):
    """Raised when an in-flight HTTP request is cancelled via cancel_event."""


def http_post_json(url, payload, timeout=300.0, cancel_event=None):
    data = json.dumps(payload).encode("utf-8")
    if cancel_event is None:
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with _urlopen(req, timeout=timeout) as r:
            backend = r.headers.get("X-LLM-Backend", "?")
            model = r.headers.get("X-LLM-Model", "?")
            body = json.loads(r.read().decode("utf-8"))
            return body, backend, model

    if cancel_event.is_set():
        raise RequestCancelled("Request cancelled before dispatch")

    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    is_https = parsed.scheme == "https"
    port = parsed.port or (443 if is_https else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
    deadline = time.monotonic() + float(timeout)
    conn = conn_cls(host, port, timeout=min(10.0, max(1.0, float(timeout))))

    # Abort blocking socket I/O immediately when cancel_event fires without using short
    # socket timeouts on HTTPResponse (CPython SocketIO permanently poisons itself after a timeout).
    done_event = threading.Event()
    sock_lock = threading.Lock()
    active_sock = [None]

    def _abort_socket():
        with sock_lock:
            s = active_sock[0]
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def _cancel_watcher():
        while not done_event.is_set():
            if cancel_event.wait(0.05):
                _abort_socket()
                return

    watcher = threading.Thread(target=_cancel_watcher, daemon=True)
    watcher.start()

    try:
        conn.connect()
        with sock_lock:
            active_sock[0] = conn.sock
        if cancel_event.is_set():
            raise RequestCancelled("Request cancelled after connect")

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise socket.timeout("timed out before sending HTTP request")
        if conn.sock is not None:
            conn.sock.settimeout(remaining)

        conn.request(
            "POST",
            path,
            body=data,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(data)),
            },
        )

        # Wait for response headers with real overall timeout; watcher aborts socket instantly on cancel
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise socket.timeout("timed out waiting for HTTP response")
        if conn.sock is not None:
            conn.sock.settimeout(remaining)
        resp = conn.getresponse()

        chunks = []
        while True:
            if cancel_event.is_set():
                raise RequestCancelled("Request cancelled while reading response")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("timed out while reading HTTP response")
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
            if not chunk:
                break
            chunks.append(chunk)

        if cancel_event.is_set():
            raise RequestCancelled("Request cancelled during response read")

        raw = b"".join(chunks)
        if resp.status >= 400:
            raise urllib.error.HTTPError(
                url, resp.status, resp.reason, resp.headers, io.BytesIO(raw)
            )
        backend = resp.getheader("X-LLM-Backend", "?")
        model = resp.getheader("X-LLM-Model", "?")
        body = json.loads(raw.decode("utf-8"))
        return body, backend, model
    except RequestCancelled:
        raise
    except Exception:
        if cancel_event.is_set():
            raise RequestCancelled("Request cancelled during HTTP I/O") from None
        raise
    finally:
        done_event.set()
        with sock_lock:
            active_sock[0] = None
        try:
            conn.close()
        except Exception:
            pass
        watcher.join(timeout=0.2)


def _is_zombie_pid(pid):
    """On Linux, return True if /proc/<pid>/stat indicates a zombie ('Z') process."""
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
            stat = f.read()
        rparen = stat.rfind(")")
        if rparen != -1:
            rest = stat[rparen + 1 :].lstrip()
            if rest and rest[0] == "Z":
                return True
    except OSError:
        pass
    return False


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return not _is_zombie_pid(pid)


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
            # Empty cmdline corresponds to kernel threads or zombie processes
            return False
        target = expected_substr.lower()
        exe_base = os.path.basename(parts[0])
        if target in exe_base:
            return True
        if exe_base.startswith("python"):
            # Skip interpreter flags, including two-token flags like `-W ignore` or `-X utf8`, and stop at `-c`/`-m`
            idx = 1
            while idx < len(parts):
                tok = parts[idx]
                if tok in ("-c", "-m"):
                    return False
                if tok in ("-w", "-x", "--check-hash-based-pycs"):
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                return target in tok
            return False
        # Generic fallback: check argv[0] and first non-flag argument
        for tok in parts[1:]:
            if not tok.startswith("-"):
                return target in tok
        return False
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


def read_pidfile_alive(pid_filename, expected_substr=None):
    """Return PID if pid_filename points to a live matching process; else None."""
    path = os.path.join(RUN_DIR, pid_filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as pf:
            pid = int(pf.read().strip())
    except Exception:
        return None
    expected = expected_substr if expected_substr is not None else _infer_expected_process(pid_filename)
    if pid_alive(pid) and _pid_matches_expected(pid, expected):
        return pid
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

