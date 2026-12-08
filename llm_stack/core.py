"""Core configuration, HTTP, port, and PID utilities for llm-stack."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import glob
import http.client
import json
import os
import re
import select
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


class RequestCancelled(RuntimeError):
    """Raised when an in-flight HTTP request is cancelled via cancel_event."""


def http_post_json(url, payload, timeout=300.0, cancel_event=None):
    data = json.dumps(payload).encode("utf-8")
    if cancel_event is None:
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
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
    conn = conn_cls(host, port, timeout=min(10.0, max(1.0, float(timeout))))
    deadline = time.monotonic() + float(timeout)
    try:
        conn.connect()
        if cancel_event.is_set():
            raise RequestCancelled("Request cancelled after connect")
        if conn.sock is not None:
            conn.sock.settimeout(float(timeout))
        conn.request(
            "POST",
            path,
            body=data,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(data)),
            },
        )
        # Poll socket readiness so cancel_event aborts promptly (closing TCP triggers upstream cancel)
        while conn.sock is not None:
            if cancel_event.is_set():
                raise RequestCancelled("Request cancelled while awaiting response")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("timed out waiting for HTTP response")
            readable, _, _ = select.select([conn.sock], [], [], min(0.25, remaining))
            if readable:
                break
        resp = conn.getresponse()
        chunks = []
        while True:
            if cancel_event.is_set():
                raise RequestCancelled("Request cancelled while reading response")
            chunk = resp.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        if resp.status >= 400:
            raise urllib.error.HTTPError(
                url, resp.status, resp.reason, resp.headers, None
            )
        backend = resp.getheader("X-LLM-Backend", "?")
        model = resp.getheader("X-LLM-Model", "?")
        body = json.loads(raw.decode("utf-8"))
        return body, backend, model
    finally:
        try:
            conn.close()
        except Exception:
            pass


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

