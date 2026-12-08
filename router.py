#!/usr/bin/env python3
"""
Unified multi-machine OpenAI + Ollama HTTP router
with role routing, load-balanced pools, and automatic failover.
"""

from collections import deque
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STACK_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("LLM_STACK_CONFIG", os.path.join(STACK_DIR, "config.json"))
EXAMPLE_CONFIG_PATH = os.path.join(STACK_DIR, "config.example.json")
RUN_DIR = os.path.join(STACK_DIR, "run")
LOG_DIR = os.path.join(STACK_DIR, "logs")

COOLDOWN_SECONDS = 15.0
CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 600.0
EMA_ALPHA = 0.3
WATCHDOG_INTERVAL = float(os.environ.get("LLM_STACK_WATCHDOG_INTERVAL", "30"))
VALID_POOL_STRATEGIES = ("least-busy", "round-robin", "failover", "fastest")

_started_at = time.time()
_state_lock = threading.Lock()
_in_flight = {}
_rr_counters = {}
_unhealthy_until = {}
_metrics = {}
_recent_requests = deque(maxlen=50)
_tunnel_last_retry = {}


def load_config():
    path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else EXAMPLE_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError) as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        return {}


def is_enabled(binfo):
    return binfo.get("enabled", True) is not False


def parse_url(url):
    p = urllib.parse.urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    return host, port


def _acquire_backend(bname):
    with _state_lock:
        _in_flight[bname] = _in_flight.get(bname, 0) + 1


def _release_backend(bname):
    with _state_lock:
        cur = _in_flight.get(bname, 0)
        if cur <= 1:
            _in_flight.pop(bname, None)
        else:
            _in_flight[bname] = cur - 1


def _mark_unhealthy(bname, cooldown=COOLDOWN_SECONDS):
    with _state_lock:
        _unhealthy_until[bname] = time.monotonic() + cooldown


def _mark_healthy(bname):
    with _state_lock:
        _unhealthy_until.pop(bname, None)


def _record_metric(bname, status, latency_s, ttft_s=None, model=None, path=None, requested=None, pool=None):
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    is_err = status is None or status >= 500
    with _state_lock:
        m = _metrics.setdefault(
            bname,
            {
                "requests": 0,
                "errors": 0,
                "ema_latency_s": None,
                "ema_ttft_s": None,
                "last_status": None,
                "last_model": None,
                "last_ts": None,
            },
        )
        m["requests"] += 1
        if is_err:
            m["errors"] += 1
        elif latency_s is not None:
            prev = m["ema_latency_s"]
            m["ema_latency_s"] = latency_s if prev is None else (EMA_ALPHA * latency_s + (1.0 - EMA_ALPHA) * prev)
            if ttft_s is not None:
                prev_t = m["ema_ttft_s"]
                m["ema_ttft_s"] = ttft_s if prev_t is None else (EMA_ALPHA * ttft_s + (1.0 - EMA_ALPHA) * prev_t)
        m["last_status"] = status
        if model:
            m["last_model"] = model
        m["last_ts"] = now_str

        if path is not None:
            _recent_requests.append(
                {
                    "ts": now_str,
                    "path": path,
                    "requested": requested,
                    "pool": pool,
                    "backend": bname,
                    "model": model,
                    "status": status,
                    "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
                    "latency_s": round(latency_s, 3) if latency_s is not None else None,
                }
            )


def _backend_runtime_stats(bname):
    now = time.monotonic()
    with _state_lock:
        in_flight = _in_flight.get(bname, 0)
        until = _unhealthy_until.get(bname, 0.0)
        cooldown_remaining = max(0.0, until - now)
        if until and cooldown_remaining == 0.0:
            _unhealthy_until.pop(bname, None)
        m = dict(_metrics.get(bname, {}))
    return in_flight, round(cooldown_remaining, 1), m


def _tcp_port_open(host, port, timeout=0.5):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _ensure_ssh_tunnel(bname, binfo):
    """Reconnect a dropped SSH tunnel if its local forwarded port is no longer listening."""
    local_port = binfo.get("local_port")
    ssh_host = binfo.get("ssh_host")
    if not local_port or not ssh_host:
        return False
    if _tcp_port_open("127.0.0.1", int(local_port), timeout=0.5):
        return True

    now = time.monotonic()
    last = _tunnel_last_retry.get(bname, 0.0)
    if now - last < max(15.0, WATCHDOG_INTERVAL):
        return False
    _tunnel_last_retry[bname] = now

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
    cmd += ["-L", f"127.0.0.1:{int(local_port)}:127.0.0.1:{remote_port}", ssh_host]

    try:
        os.makedirs(RUN_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, f"tunnel-{bname}.log")
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, f"tunnel-{bname}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(
            f"[{ts}] [watchdog] Reopened SSH tunnel for '{bname}' (127.0.0.1:{local_port} -> {ssh_host}:{remote_port}, PID {proc.pid})\n"
        )
        sys.stdout.flush()
        return True
    except Exception as exc:
        print(f"[watchdog] Failed to reopen SSH tunnel for '{bname}': {exc}", file=sys.stderr)
        return False


def _ssh_watchdog_loop(stop_event):
    if WATCHDOG_INTERVAL <= 0:
        return
    while not stop_event.wait(WATCHDOG_INTERVAL):
        try:
            cfg = load_config()
            for bname, binfo in cfg.get("backends", {}).items():
                if is_enabled(binfo) and binfo.get("type") == "ssh":
                    _ensure_ssh_tunnel(bname, binfo)
        except Exception as exc:
            print(f"[watchdog] Error: {exc}", file=sys.stderr)


def backend_get_json(url, path, timeout=3.0):
    host, port = parse_url(url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200:
            return json.loads(raw.decode("utf-8", errors="strict"))
        return None
    except Exception as e:
        print(f"Error fetching JSON from {url}: {e}", file=sys.stderr)
        return None
    finally:
        conn.close()


def resolve_route(cfg, requested_model):
    roles = cfg.get("roles", {})
    backends = cfg.get("backends", {})

    if requested_model in roles:
        role = roles[requested_model]
        bname = role["backend"]
        if bname not in backends:
            return bname, None, role["model"], role.get("options", {}), f"Unknown backend '{bname}' for role '{requested_model}'"
        binfo = backends[bname]
        if not is_enabled(binfo):
            return bname, None, role["model"], role.get("options", {}), f"Backend '{bname}' is disabled"
        return bname, binfo["url"], role["model"], role.get("options", {}), None

    if requested_model and "/" in requested_model:
        prefix, rest = requested_model.split("/", 1)
        if prefix in backends:
            binfo = backends[prefix]
            if not is_enabled(binfo):
                return prefix, None, rest, {}, f"Backend '{prefix}' is disabled"
            return prefix, binfo["url"], rest, {}, None

    default_b = cfg.get("default_backend", "local")
    if default_b not in backends:
        return default_b, None, requested_model, {}, f"Default backend '{default_b}' is not configured"
    binfo = backends[default_b]
    if not is_enabled(binfo):
        return default_b, None, requested_model, {}, f"Default backend '{default_b}' is disabled"
    return default_b, binfo["url"], requested_model, {}, None


def resolve_pool_targets(cfg, pool_info):
    """Expand a pool's targets into enabled (backend, url, model, options) tuples."""
    resolved = []
    errors = []
    seen = set()
    for target in pool_info.get("targets", []):
        bname, burl, real_model, opts, err = resolve_route(cfg, target)
        if err or not burl:
            errors.append(f"{target}: {err or 'unavailable'}")
            continue
        key = (bname, real_model)
        if key in seen:
            continue
        seen.add(key)
        resolved.append((bname, burl, real_model, opts))
    return resolved, errors


def resolve_candidates(cfg, requested_model):
    """
    Resolve a requested model name into an ordered list of candidate routes.
    Returns (candidates, pool_name, error_message).
    """
    pools = cfg.get("pools", {})
    if requested_model in pools:
        pool_info = pools[requested_model]
        strategy = pool_info.get("strategy", "least-busy")
        if strategy not in VALID_POOL_STRATEGIES:
            strategy = "least-busy"

        candidates, errors = resolve_pool_targets(cfg, pool_info)
        if not candidates:
            detail = "; ".join(errors) if errors else "no targets configured"
            return [], requested_model, f"Pool '{requested_model}' has no enabled targets ({detail})"

        now = time.monotonic()
        with _state_lock:
            healthy = []
            cooling = []
            for idx, cand in enumerate(candidates):
                bname = cand[0]
                until = _unhealthy_until.get(bname, 0.0)
                if until > now:
                    cooling.append((until, idx, cand))
                else:
                    if until:
                        _unhealthy_until.pop(bname, None)
                    healthy.append((idx, cand))

            if healthy:
                if strategy == "least-busy":
                    healthy.sort(key=lambda item: (_in_flight.get(item[1][0], 0), item[0]))
                    ordered = [item[1] for item in healthy]
                elif strategy == "fastest":
                    def _speed_key(item):
                        idx_i, cand_i = item
                        bn = cand_i[0]
                        inflight = _in_flight.get(bn, 0)
                        ema = (_metrics.get(bn) or {}).get("ema_latency_s")
                        # Unmeasured backends get neutral 1.0s so they are probed once before being ranked
                        score = ema if ema is not None else 1.0
                        return (inflight, score, idx_i)

                    healthy.sort(key=_speed_key)
                    ordered = [item[1] for item in healthy]
                elif strategy == "round-robin":
                    pos = _rr_counters.get(requested_model, 0) % len(healthy)
                    _rr_counters[requested_model] = pos + 1
                    rotated = healthy[pos:] + healthy[:pos]
                    ordered = [item[1] for item in rotated]
                else:  # failover
                    ordered = [item[1] for item in healthy]
            else:
                ordered = []

            if cooling:
                cooling.sort(key=lambda item: (item[0], item[1]))
                ordered.extend(item[2] for item in cooling)

        return ordered, requested_model, None

    bname, burl, real_model, default_opts, err = resolve_route(cfg, requested_model)
    if err or not burl:
        return [], None, err or "Backend unavailable"
    return [(bname, burl, real_model, default_opts)], None, None


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def _read_request_body(self):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            parts = []
            while True:
                size_line = self.rfile.readline(65537)
                if not size_line:
                    raise ValueError("Unexpected EOF while reading chunked request body")
                size_str = size_line.split(b";", 1)[0].strip()
                chunk_size = int(size_str, 16)
                if chunk_size < 0:
                    raise ValueError("Negative chunk size")
                if chunk_size == 0:
                    while True:
                        trailer = self.rfile.readline(65537)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                chunk = self.rfile.read(chunk_size)
                if len(chunk) < chunk_size:
                    raise ValueError("Truncated chunked request body")
                parts.append(chunk)
                self.rfile.readline(65537)
            return b"".join(parts) if parts else b"{}"

        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            return b"{}"
        length = int(raw_len.strip())
        if length < 0:
            raise ValueError("Negative Content-Length")
        return self.rfile.read(length) if length > 0 else b"{}"

    def log_message(self, fmt, *args):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(f"[{ts}] {self.address_string()} {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, code, payload, extra_headers=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        cfg = load_config()
        path = urllib.parse.urlparse(self.path).path
        backends = cfg.get("backends", {})
        roles = cfg.get("roles", {})
        pools = cfg.get("pools", {})

        if path in ("/", "/health"):
            backends_status = {}
            for bname, binfo in backends.items():
                enabled = is_enabled(binfo)
                if enabled:
                    try:
                        tags = backend_get_json(binfo["url"], "/api/tags", timeout=2.5)
                        ps = backend_get_json(binfo["url"], "/api/ps", timeout=2.5)
                    except Exception as e:
                        tags, ps = None, None
                        print(f"Error checking backend {bname}: {e}", file=sys.stderr)
                else:
                    tags, ps = None, None
                in_flight, cooldown_remaining, m = _backend_runtime_stats(bname)
                ema_lat = m.get("ema_latency_s")
                ema_ttft = m.get("ema_ttft_s")
                backends_status[bname] = {
                    "type": binfo.get("type", "http"),
                    "enabled": enabled,
                    "url": binfo["url"],
                    "description": binfo.get("description", ""),
                    "online": tags is not None,
                    "in_flight": in_flight,
                    "cooldown_remaining": cooldown_remaining,
                    "requests": m.get("requests", 0),
                    "errors": m.get("errors", 0),
                    "ema_latency_s": round(ema_lat, 3) if ema_lat is not None else None,
                    "ema_ttft_s": round(ema_ttft, 3) if ema_ttft is not None else None,
                    "models_count": len(tags.get("models", [])) if tags else 0,
                    "loaded_models": [mm.get("name") for mm in (ps or {}).get("models", [])],
                }
            self._send_json(
                200,
                {
                    "status": "ok",
                    "uptime_s": round(time.time() - _started_at, 1),
                    "backends": backends_status,
                    "roles": roles,
                    "pools": pools,
                },
            )
            return

        if path == "/stats":
            stats_backends = {}
            for bname, binfo in backends.items():
                in_flight, cooldown_remaining, m = _backend_runtime_stats(bname)
                ema_lat = m.get("ema_latency_s")
                ema_ttft = m.get("ema_ttft_s")
                stats_backends[bname] = {
                    "enabled": is_enabled(binfo),
                    "type": binfo.get("type", "http"),
                    "in_flight": in_flight,
                    "cooldown_remaining": cooldown_remaining,
                    "requests": m.get("requests", 0),
                    "errors": m.get("errors", 0),
                    "ema_latency_s": round(ema_lat, 3) if ema_lat is not None else None,
                    "ema_ttft_s": round(ema_ttft, 3) if ema_ttft is not None else None,
                    "last_status": m.get("last_status"),
                    "last_model": m.get("last_model"),
                    "last_ts": m.get("last_ts"),
                }
            with _state_lock:
                recent = list(_recent_requests)
            self._send_json(
                200,
                {
                    "uptime_s": round(time.time() - _started_at, 1),
                    "backends": stats_backends,
                    "recent": recent,
                },
            )
            return

        if path == "/v1/models":
            now = int(time.time())
            items = []
            for pool_name, pool_info in pools.items():
                resolved, _ = resolve_pool_targets(cfg, pool_info)
                if resolved:
                    strategy = pool_info.get("strategy", "least-busy")
                    targets = ",".join(pool_info.get("targets", []))
                    items.append(
                        {
                            "id": pool_name,
                            "object": "model",
                            "created": now,
                            "owned_by": f"pool:{strategy}:{targets}",
                        }
                    )
            for role_name, role in roles.items():
                binfo = backends.get(role["backend"])
                if binfo and is_enabled(binfo):
                    items.append(
                        {
                            "id": role_name,
                            "object": "model",
                            "created": now,
                            "owned_by": f"{role['backend']}:{role['model']}",
                        }
                    )
            for bname, binfo in backends.items():
                if not is_enabled(binfo):
                    continue
                try:
                    tags = backend_get_json(binfo["url"], "/api/tags", timeout=2.5)
                except Exception as e:
                    tags = None
                    print(f"Error checking backend {bname}: {e}", file=sys.stderr)
                if tags:
                    for m in tags.get("models", []):
                        items.append(
                            {
                                "id": f"{bname}/{m['name']}",
                                "object": "model",
                                "created": now,
                                "owned_by": bname,
                            }
                        )
            self._send_json(200, {"object": "list", "data": items})
            return

        if path == "/api/tags":
            models = []
            for pool_name, pool_info in pools.items():
                resolved, _ = resolve_pool_targets(cfg, pool_info)
                if resolved:
                    models.append(
                        {
                            "name": pool_name,
                            "model": pool_name,
                            "details": {
                                "family": "pool",
                                "strategy": pool_info.get("strategy", "least-busy"),
                                "targets": pool_info.get("targets", []),
                            },
                        }
                    )
            for role_name, role in roles.items():
                binfo = backends.get(role["backend"])
                if binfo and is_enabled(binfo):
                    models.append(
                        {
                            "name": role_name,
                            "model": role_name,
                            "details": {
                                "family": role["backend"],
                                "target_model": role["model"],
                            },
                        }
                    )
            for bname, binfo in backends.items():
                if not is_enabled(binfo):
                    continue
                try:
                    tags = backend_get_json(binfo["url"], "/api/tags", timeout=2.5)
                except Exception as e:
                    tags = None
                    print(f"Error checking backend {bname}: {e}", file=sys.stderr)
                if tags:
                    for m in tags.get("models", []):
                        entry = dict(m)
                        entry["name"] = f"{bname}/{m['name']}"
                        entry["model"] = entry["name"]
                        models.append(entry)
            self._send_json(200, {"models": models})
            return

        if path == "/api/ps":
            loaded = []
            for bname, binfo in backends.items():
                if not is_enabled(binfo):
                    continue
                try:
                    ps = backend_get_json(binfo["url"], "/api/ps", timeout=2.5)
                except Exception as e:
                    ps = None
                    print(f"Error checking backend {bname}: {e}", file=sys.stderr)
                if ps:
                    for m in ps.get("models", []):
                        entry = dict(m)
                        entry["backend"] = bname
                        entry["name"] = f"{bname}/{m['name']}"
                        loaded.append(entry)
            self._send_json(200, {"models": loaded})
            return

        if path == "/api/version":
            for binfo in backends.values():
                if is_enabled(binfo):
                    try:
                        v = backend_get_json(binfo["url"], "/api/version", timeout=2.0)
                    except Exception as e:
                        v = None
                        print(f"Error checking backend {binfo['url']}: {e}", file=sys.stderr)
                    if v:
                        self._send_json(200, v)
                        return
            self._send_json(200, {"version": "llm-stack-router"})
            return

        self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

    def do_POST(self):
        cfg = load_config()
        path = urllib.parse.urlparse(self.path).path
        try:
            raw_body = self._read_request_body()
        except ValueError as exc:
            self._send_json(400, {"error": f"Invalid request body framing: {exc}"})
            return

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        model_key = "name" if path == "/api/show" and "name" in body else "model"
        requested_model = body.get(model_key, "")
        if not requested_model:
            self._send_json(400, {"error": f"Missing '{model_key}' field"})
            return

        candidates, pool_name, err = resolve_candidates(cfg, requested_model)
        if err or not candidates:
            self._send_json(503, {"error": err or "Backend unavailable", "model": requested_model})
            return

        attempts = []
        headers_sent = False

        for idx, (bname, burl, real_model, default_opts) in enumerate(candidates):
            is_last = idx == len(candidates) - 1
            cand_body = dict(body)
            cand_body[model_key] = real_model

            if path.startswith("/api/") and default_opts:
                opts = dict(default_opts)
                if isinstance(body.get("options"), dict):
                    opts.update(body["options"])
                cand_body["options"] = opts

            forwarded_bytes = json.dumps(cand_body, ensure_ascii=False).encode("utf-8")
            host, port = parse_url(burl)
            conn = http.client.HTTPConnection(host, port, timeout=CONNECT_TIMEOUT)
            _acquire_backend(bname)
            t_req = time.monotonic()

            try:
                headers = {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(forwarded_bytes)),
                }
                if "Authorization" in self.headers:
                    headers["Authorization"] = self.headers["Authorization"]

                conn.connect()
                if conn.sock is not None:
                    conn.sock.settimeout(READ_TIMEOUT)

                conn.request("POST", self.path, body=forwarded_bytes, headers=headers)
                resp = conn.getresponse()
                ttft_s = time.monotonic() - t_req

                if pool_name and not is_last and resp.status in (404, 500, 502, 503, 504):
                    resp.read()
                    if resp.status >= 500:
                        _mark_unhealthy(bname)
                    _record_metric(
                        bname,
                        resp.status,
                        time.monotonic() - t_req,
                        ttft_s=ttft_s,
                        model=real_model,
                        path=path,
                        requested=requested_model,
                        pool=pool_name,
                    )
                    attempts.append(f"{bname} ({burl}): HTTP {resp.status}")
                    self.log_message(
                        "Pool '%s' failover: %s returned HTTP %s, trying next candidate",
                        pool_name,
                        bname,
                        resp.status,
                    )
                    continue

                if resp.status < 500:
                    _mark_healthy(bname)

                self.send_response(resp.status)
                content_type = resp.getheader("Content-Type") or "application/json"
                self.send_header("Content-Type", content_type)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("X-LLM-Backend", bname)
                self.send_header("X-LLM-Model", real_model)
                if pool_name:
                    self.send_header("X-LLM-Pool", pool_name)

                resp_len = resp.getheader("Content-Length")
                if resp_len is not None:
                    self.send_header("Content-Length", resp_len)
                    self.end_headers()
                    headers_sent = True
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    headers_sent = True
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                total_s = time.monotonic() - t_req
                _record_metric(
                    bname,
                    resp.status,
                    total_s,
                    ttft_s=ttft_s,
                    model=real_model,
                    path=path,
                    requested=requested_model,
                    pool=pool_name,
                )
                pool_tag = f" [pool:{pool_name}]" if pool_name else ""
                self.log_message(
                    "route %s model=%s%s -> %s:%s HTTP %d (ttft=%.2fs, total=%.2fs)",
                    path,
                    requested_model,
                    pool_tag,
                    bname,
                    real_model,
                    resp.status,
                    ttft_s,
                    total_s,
                )
                return
            except BrokenPipeError:
                return
            except Exception as exc:
                if headers_sent:
                    return
                _mark_unhealthy(bname)
                _record_metric(
                    bname,
                    502,
                    time.monotonic() - t_req,
                    model=real_model,
                    path=path,
                    requested=requested_model,
                    pool=pool_name,
                )
                attempts.append(f"{bname} ({burl}): {exc}")
                if pool_name and not is_last:
                    self.log_message(
                        "Pool '%s' failover: %s failed (%s), trying next candidate",
                        pool_name,
                        bname,
                        exc,
                    )
                    continue
                try:
                    self._send_json(
                        502,
                        {
                            "error": (
                                f"All candidates failed for pool '{pool_name}': {'; '.join(attempts)}"
                                if pool_name
                                else f"Backend '{bname}' ({burl}) unreachable: {exc}"
                            ),
                            "backend": bname,
                            "model": real_model,
                            "pool": pool_name,
                        },
                    )
                except Exception:
                    pass
                return
            finally:
                _release_backend(bname)
                conn.close()


def main():
    cfg = load_config()
    host = cfg.get("router_host", "127.0.0.1")
    port = int(cfg.get("router_port", 11400))
    stop_event = threading.Event()
    if WATCHDOG_INTERVAL > 0:
        wd = threading.Thread(target=_ssh_watchdog_loop, args=(stop_event,), daemon=True)
        wd.start()
    server = ThreadingHTTPServer((host, port), RouterHandler)
    print(f"llm-stack router listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
