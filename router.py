#!/usr/bin/env python3
"""
Unified multi-machine OpenAI + Ollama HTTP router
with role routing, load-balanced pools, and automatic failover.
"""

from collections import OrderedDict, deque
import hashlib
import http.client
import json
import os
import re
import select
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
STICKY_WAIT_SECONDS = float(os.environ.get("LLM_STACK_STICKY_WAIT", "2.0"))
PREFIX_AFFINITY_TTL = float(os.environ.get("LLM_STACK_AFFINITY_TTL", "600"))
PREFIX_AFFINITY_MAX = 256
VRAM_POLL_INTERVAL = float(os.environ.get("LLM_STACK_VRAM_POLL", "4"))
WATCHDOG_INTERVAL = float(os.environ.get("LLM_STACK_WATCHDOG_INTERVAL", "30"))
VALID_POOL_STRATEGIES = ("least-busy", "round-robin", "failover", "fastest", "smart")

_DEEP_INTENT_RE = re.compile(
    r"\b(architect\w*|design|refactor\w*|review|plan|debug|concurrency|race condition|deadlock|security audit|migration)\b",
    re.IGNORECASE,
)

_started_at = time.time()
_state_lock = threading.Lock()
_slot_cond = threading.Condition(_state_lock)
_in_flight = {}
_rr_counters = {}
_unhealthy_until = {}
_metrics = {}
_recent_requests = deque(maxlen=50)
_tunnel_last_retry = {}
_vram_loaded = {}          # {backend_name: set(model_names)}
_prefix_affinity = OrderedDict()  # {prefix_hash: (backend_name, model_name, monotonic_ts)}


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
        _slot_cond.notify_all()


def _wait_for_backend_slot(bname, max_conc, timeout_s=STICKY_WAIT_SECONDS):
    """Briefly wait for a KV-hot backend slot to free up before spilling over."""
    if timeout_s <= 0:
        return False
    deadline = time.monotonic() + timeout_s
    with _state_lock:
        while _in_flight.get(bname, 0) >= max_conc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _slot_cond.wait(timeout=remaining)
        return True


def _record_vram_warm(bname, model_name, vram_constrained=True):
    """Optimistically update the live VRAM resident cache after a successful call."""
    if not model_name:
        return
    with _state_lock:
        if vram_constrained:
            _vram_loaded[bname] = {model_name}
        else:
            _vram_loaded.setdefault(bname, set()).add(model_name)


def _record_prefix_affinity(prefix_hash, bname, model_name):
    if not prefix_hash or not bname or not model_name:
        return
    now = time.monotonic()
    with _state_lock:
        _prefix_affinity[prefix_hash] = (bname, model_name, now)
        _prefix_affinity.move_to_end(prefix_hash)
        while len(_prefix_affinity) > PREFIX_AFFINITY_MAX:
            _prefix_affinity.popitem(last=False)


def _lookup_prefix_affinity(prefix_hash):
    if not prefix_hash:
        return None
    now = time.monotonic()
    with _state_lock:
        entry = _prefix_affinity.get(prefix_hash)
        if not entry:
            return None
        bname, model_name, ts = entry
        if now - ts > PREFIX_AFFINITY_TTL:
            _prefix_affinity.pop(prefix_hash, None)
            return None
        return bname, model_name


def _msg_text(msg):
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _extract_prefix_hash(body, headers=None):
    """Compute a stable conversation-prefix hash for KV-cache sticky routing."""
    if headers:
        for hdr in ("X-Session-Id", "X-Conversation-Id", "x-session-id", "x-conversation-id"):
            val = headers.get(hdr) if hasattr(headers, "get") else None
            if val and str(val).strip():
                return hashlib.sha256(f"sid:{val}".encode("utf-8")).hexdigest()[:16]

    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        seed_parts = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            txt = _msg_text(m)
            if role == "system" and len(seed_parts) < 2:
                seed_parts.append(f"sys:{txt[:1024]}")
            elif role == "user":
                seed_parts.append(f"u0:{txt[:512]}")
                break
        if seed_parts:
            raw = "\n".join(seed_parts).encode("utf-8", errors="replace")
            return hashlib.sha256(raw).hexdigest()[:16]

    prompt = body.get("prompt")
    if isinstance(prompt, str) and len(prompt) >= 64:
        return hashlib.sha256(prompt[:1024].encode("utf-8", errors="replace")).hexdigest()[:16]
    return None


def _inspect_request(body, headers=None):
    """Inspect request payload in <1ms to extract token estimate, tool requirement, intent, and prefix hash."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    tools = body.get("tools") or body.get("functions") or []
    has_tools = bool(tools)

    total_chars = 0
    last_user_text = ""
    has_code_markers = False

    if messages:
        for m in messages:
            if not isinstance(m, dict):
                continue
            txt = _msg_text(m)
            total_chars += len(txt)
            if m.get("tool_calls"):
                total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
            if m.get("role") == "user":
                last_user_text = txt
            if not has_code_markers and ("```" in txt or "diff --git" in txt or "\ndef " in txt or "\nclass " in txt):
                has_code_markers = True
    elif isinstance(body.get("prompt"), str):
        txt = body["prompt"]
        total_chars = len(txt)
        last_user_text = txt
        has_code_markers = "```" in txt or "diff --git" in txt

    if tools:
        try:
            total_chars += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            total_chars += len(tools) * 400

    # Conservative code/JSON token estimate (~3 chars/token)
    est_tokens = max(1, total_chars // 3)

    if not has_tools and est_tokens < 500 and not has_code_markers and not _DEEP_INTENT_RE.search(last_user_text):
        intent = "trivial"
    elif (
        est_tokens > 9000
        or body.get("reasoning_effort")
        or (not has_tools and _DEEP_INTENT_RE.search(last_user_text))
        or (has_tools and est_tokens > 6000 and _DEEP_INTENT_RE.search(last_user_text))
    ):
        intent = "deep"
    elif has_tools or has_code_markers:
        intent = "code"
    else:
        intent = "general"

    return {
        "est_tokens": est_tokens,
        "has_tools": has_tools,
        "tool_count": len(tools) if isinstance(tools, list) else 0,
        "intent": intent,
        "prefix_hash": _extract_prefix_hash(body, headers),
    }


def _vram_poller_loop(stop_event):
    if VRAM_POLL_INTERVAL <= 0:
        return
    while not stop_event.wait(VRAM_POLL_INTERVAL):
        try:
            cfg = load_config()
            for bname, binfo in cfg.get("backends", {}).items():
                if not is_enabled(binfo):
                    continue
                ps = backend_get_json(binfo["url"], "/api/ps", timeout=1.5)
                if ps is not None:
                    names = {m.get("name") for m in ps.get("models", []) if m.get("name")}
                    with _state_lock:
                        _vram_loaded[bname] = names
        except Exception:
            pass


def _mark_unhealthy(bname, cooldown=COOLDOWN_SECONDS):
    with _state_lock:
        _unhealthy_until[bname] = time.monotonic() + cooldown


def _mark_healthy(bname):
    with _state_lock:
        _unhealthy_until.pop(bname, None)


def _record_metric(
    bname,
    status,
    latency_s,
    ttft_s=None,
    model=None,
    path=None,
    requested=None,
    pool=None,
    reason=None,
):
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
                    "reason": reason,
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


def _infer_candidate_meta(cfg, target, bname, real_model, opts):
    """Build lightweight routing metadata for a role or <node>/<model> target."""
    role = (cfg.get("roles") or {}).get(target) or {}
    binfo = (cfg.get("backends") or {}).get(bname) or {}
    low = real_model.lower()

    ctx = int((opts or {}).get("num_ctx", 8192))
    caps = role.get("capabilities")
    if isinstance(caps, list):
        has_tools = "tools" in [str(c).lower() for c in caps]
    else:
        has_tools = (
            "deepseek-r1" not in low
            and "embed" not in low
            and "uncensored" not in low
        )

    params_b = role.get("params_b")
    if params_b is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", low)
        if m:
            params_b = float(m.group(1))
        elif "glm-4" in low or "glm4" in low:
            params_b = 30.0
        else:
            params_b = 7.0

    tier = role.get("tier")
    if not tier:
        if params_b >= 13.0 and "deepseek-r1" not in low:
            tier = "deep"
        elif params_b <= 4.5:
            tier = "fast"
        elif "coder" in low or "code" in low:
            tier = "coder"
        else:
            tier = "agent"

    max_conc = int(binfo.get("max_concurrency", 1))
    vram_constrained = binfo.get("vram_constrained", True) is not False

    return {
        "num_ctx": ctx,
        "has_tools": has_tools,
        "params_b": float(params_b),
        "tier": tier,
        "is_coder": ("coder" in low or "code" in low),
        "max_concurrency": max(1, max_conc),
        "vram_constrained": vram_constrained,
    }


def _intent_fit_bonus(intent, has_tools, meta):
    tier = meta["tier"]
    if intent == "trivial":
        if tier == "fast":
            return 22.0
        if tier in ("agent", "coder"):
            return 5.0
        return -10.0  # avoid waking a slow 14B/30B model for a 20-token greeting
    if intent == "deep":
        if tier == "deep":
            return 22.0
        if tier in ("agent", "coder") and meta["num_ctx"] >= 16384:
            return 8.0
        return -8.0
    if intent == "code":
        if has_tools:
            if tier in ("agent", "deep") and meta["num_ctx"] >= 16384:
                return 16.0
            if tier == "coder":
                return 14.0
            return 2.0
        if meta["is_coder"] or tier == "coder":
            return 18.0
        if tier in ("agent", "deep"):
            return 10.0
        return 0.0
    # general
    if tier in ("agent", "coder"):
        return 12.0
    if tier == "deep":
        return 8.0
    return 4.0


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


def _resolve_pool_targets_with_meta(cfg, pool_info):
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
        meta = _infer_candidate_meta(cfg, target, bname, real_model, opts)
        resolved.append(((bname, burl, real_model, opts), meta))
    return resolved, errors


def resolve_candidates_detailed(cfg, requested_model, req_info=None):
    """
    Resolve a requested model name into an ordered list of candidate routes plus routing metadata.
    Returns (candidates, pool_name, reasons_by_key, sticky_target, error_message).
    """
    pools = cfg.get("pools", {})
    if requested_model in pools:
        pool_info = pools[requested_model]
        strategy = pool_info.get("strategy", "least-busy")
        if strategy not in VALID_POOL_STRATEGIES:
            strategy = "least-busy"

        cand_with_meta, errors = _resolve_pool_targets_with_meta(cfg, pool_info)
        if not cand_with_meta:
            detail = "; ".join(errors) if errors else "no targets configured"
            return [], requested_model, {}, None, f"Pool '{requested_model}' has no enabled targets ({detail})"

        req_info = req_info or {}
        est_tokens = req_info.get("est_tokens", 0)
        has_tools = bool(req_info.get("has_tools", False))
        intent = req_info.get("intent", "general")
        prefix_hash = req_info.get("prefix_hash")
        aff_hit = _lookup_prefix_affinity(prefix_hash) if prefix_hash else None

        now = time.monotonic()
        reasons = {}
        sticky_target = None

        with _state_lock:
            healthy = []
            cooling = []
            for idx, (cand, meta) in enumerate(cand_with_meta):
                bname = cand[0]
                until = _unhealthy_until.get(bname, 0.0)
                if until > now:
                    cooling.append((until, idx, cand, meta))
                else:
                    if until:
                        _unhealthy_until.pop(bname, None)
                    healthy.append((idx, cand, meta))

            ordered = []
            if healthy:
                if strategy == "smart":
                    # 1. Hard context & tool filtering (soft fallback if none qualify)
                    eligible = healthy
                    ctx_filtered = False
                    tools_filtered = False

                    if has_tools:
                        tool_ok = [item for item in eligible if item[2]["has_tools"]]
                        if tool_ok:
                            if len(tool_ok) < len(eligible):
                                tools_filtered = True
                            eligible = tool_ok

                    if est_tokens > 0:
                        needed_ctx = est_tokens + 1024
                        ctx_ok = [item for item in eligible if item[2]["num_ctx"] >= needed_ctx]
                        if ctx_ok:
                            if len(ctx_ok) < len(eligible):
                                ctx_filtered = True
                            eligible = ctx_ok
                        else:
                            # Soft fallback: keep only candidates with the largest available num_ctx
                            max_ctx = max(item[2]["num_ctx"] for item in eligible)
                            eligible = [item for item in eligible if item[2]["num_ctx"] == max_ctx]
                            ctx_filtered = True

                    # 2. DualMap composite scoring: KVHit + WarmVRAM + IntentFit - InFlight - Latency - SwapPenalty
                    scored = []
                    for idx_i, cand_i, meta_i in eligible:
                        bn, _, rm, _ = cand_i
                        inflight = _in_flight.get(bn, 0)
                        max_conc = meta_i["max_concurrency"]
                        loaded = _vram_loaded.get(bn) or set()
                        ema = (_metrics.get(bn) or {}).get("ema_latency_s")
                        lat = ema if ema is not None else 1.5

                        score = 0.0
                        tags = [f"smart:{intent}"]
                        if ctx_filtered:
                            tags.append(f"ctx>={meta_i['num_ctx']}")
                        if tools_filtered:
                            tags.append("tools")

                        is_kv_hit = aff_hit is not None and aff_hit == (bn, rm)
                        if is_kv_hit:
                            score += 50.0
                            tags.append("kv-hit")
                            if inflight >= max_conc:
                                sticky_target = (bn, max_conc)

                        if rm in loaded:
                            score += 25.0
                            tags.append("warm")
                        elif loaded and meta_i["vram_constrained"]:
                            score -= 30.0
                            tags.append("swap-pen")

                        score += _intent_fit_bonus(intent, has_tools, meta_i)
                        score -= inflight * 35.0
                        if inflight >= max_conc:
                            score -= 60.0
                            tags.append("busy")
                        score -= min(40.0, lat * 1.5)

                        reasons[(bn, rm)] = "+".join(tags)
                        scored.append((score, -idx_i, cand_i))

                    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    ordered = [item[2] for item in scored]

                    # Append filtered-out healthy candidates only as last-resort failover
                    ordered_keys = {(c[0], c[2]) for c in ordered}
                    for _, cand_i, _ in healthy:
                        k = (cand_i[0], cand_i[2])
                        if k not in ordered_keys:
                            reasons[k] = "smart-fallback"
                            ordered.append(cand_i)

                elif strategy == "least-busy":
                    def _lb_key(item):
                        idx_i, cand_i, meta_i = item
                        bn, _, rm, _ = cand_i
                        inflight = _in_flight.get(bn, 0)
                        saturated = 1 if inflight >= meta_i["max_concurrency"] else 0
                        kv_bonus = 0 if (aff_hit == (bn, rm) and not saturated) else 1
                        reasons[(bn, rm)] = "least-busy+kv-hit" if kv_bonus == 0 else "least-busy"
                        if aff_hit == (bn, rm) and saturated:
                            nonlocal sticky_target
                            sticky_target = (bn, meta_i["max_concurrency"])
                        return (saturated, kv_bonus, inflight, idx_i)

                    healthy.sort(key=_lb_key)
                    ordered = [item[1] for item in healthy]

                elif strategy == "fastest":
                    def _speed_key(item):
                        idx_i, cand_i, meta_i = item
                        bn, _, rm, _ = cand_i
                        inflight = _in_flight.get(bn, 0)
                        saturated = 1 if inflight >= meta_i["max_concurrency"] else 0
                        ema = (_metrics.get(bn) or {}).get("ema_latency_s")
                        lat_score = ema if ema is not None else 1.0
                        warm_bonus = -0.3 if rm in (_vram_loaded.get(bn) or set()) else 0.0
                        kv_bonus = -0.5 if aff_hit == (bn, rm) else 0.0
                        if aff_hit == (bn, rm) and saturated:
                            nonlocal sticky_target
                            sticky_target = (bn, meta_i["max_concurrency"])
                        tag = "fastest"
                        if kv_bonus < 0:
                            tag += "+kv-hit"
                        if warm_bonus < 0:
                            tag += "+warm"
                        reasons[(bn, rm)] = tag
                        return (saturated, inflight, lat_score + warm_bonus + kv_bonus, idx_i)

                    healthy.sort(key=_speed_key)
                    ordered = [item[1] for item in healthy]

                elif strategy == "round-robin":
                    pos = _rr_counters.get(requested_model, 0) % len(healthy)
                    _rr_counters[requested_model] = pos + 1
                    rotated = healthy[pos:] + healthy[:pos]
                    ordered = [item[1] for item in rotated]
                    for _, cand_i, _ in rotated:
                        reasons[(cand_i[0], cand_i[2])] = "round-robin"

                else:  # failover
                    ordered = []
                    for _, cand_i, meta_i in healthy:
                        bn, _, rm, _ = cand_i
                        reasons[(bn, rm)] = "failover"
                        ordered.append(cand_i)

            if cooling:
                cooling.sort(key=lambda item: (item[0], item[1]))
                for _, _, cand_i, _ in cooling:
                    reasons[(cand_i[0], cand_i[2])] = "cooldown-fallback"
                    ordered.append(cand_i)

        return ordered, requested_model, reasons, sticky_target, None

    bname, burl, real_model, default_opts, err = resolve_route(cfg, requested_model)
    if err or not burl:
        return [], None, {}, None, err or "Backend unavailable"
    return [(bname, burl, real_model, default_opts)], None, {(bname, real_model): "direct"}, None, None


def resolve_candidates(cfg, requested_model, req_info=None):
    """
    Resolve a requested model name into an ordered list of candidate routes.
    Returns (candidates, pool_name, error_message).
    """
    ordered, pool_name, _, _, err = resolve_candidates_detailed(cfg, requested_model, req_info=req_info)
    return ordered, pool_name, err


def _wait_upstream_or_client_disconnect(client_sock, upstream_sock, timeout_s):
    """
    Wait until upstream_sock becomes readable (response headers ready) or client_sock closes.
    Returns True when upstream is ready to read, False if the client disconnected early.
    Raises socket.timeout if timeout_s elapses before upstream responds.
    """
    if upstream_sock is None:
        return True
    try:
        up_fd = upstream_sock.fileno()
    except Exception:
        return True
    if not isinstance(up_fd, int) or up_fd < 0:
        return True

    watch_client = False
    if client_sock is not None:
        try:
            cl_fd = client_sock.fileno()
            watch_client = isinstance(cl_fd, int) and cl_fd >= 0
        except Exception:
            watch_client = False

    deadline = time.monotonic() + max(0.1, float(timeout_s))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise socket.timeout("timed out waiting for upstream response")
        rlist = [upstream_sock, client_sock] if watch_client else [upstream_sock]
        try:
            readable, _, _ = select.select(rlist, [], [], min(0.5, remaining))
        except (ValueError, TypeError, OSError):
            return True
        if upstream_sock in readable:
            return True
        if watch_client and client_sock in readable:
            try:
                peek = client_sock.recv(1, socket.MSG_PEEK)
            except (ConnectionResetError, BrokenPipeError, OSError):
                return False
            if peek == b"":
                return False
            # Unexpected pipelined request bytes: stop monitoring client_sock
            watch_client = False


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
                with _state_lock:
                    warm_models = sorted(_vram_loaded.get(bname) or set())
                stats_backends[bname] = {
                    "enabled": is_enabled(binfo),
                    "type": binfo.get("type", "http"),
                    "in_flight": in_flight,
                    "max_concurrency": int(binfo.get("max_concurrency", 1)),
                    "cooldown_remaining": cooldown_remaining,
                    "requests": m.get("requests", 0),
                    "errors": m.get("errors", 0),
                    "ema_latency_s": round(ema_lat, 3) if ema_lat is not None else None,
                    "ema_ttft_s": round(ema_ttft, 3) if ema_ttft is not None else None,
                    "loaded_models": warm_models,
                    "last_status": m.get("last_status"),
                    "last_model": m.get("last_model"),
                    "last_ts": m.get("last_ts"),
                }
            with _state_lock:
                recent = list(_recent_requests)
                affinity_entries = len(_prefix_affinity)
            self._send_json(
                200,
                {
                    "uptime_s": round(time.time() - _started_at, 1),
                    "affinity_sessions": affinity_entries,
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

        req_info = _inspect_request(body, self.headers) if path in (
            "/v1/chat/completions",
            "/v1/completions",
            "/api/chat",
            "/api/generate",
        ) else {}

        candidates, pool_name, reasons, sticky_target, err = resolve_candidates_detailed(
            cfg, requested_model, req_info=req_info
        )
        if err or not candidates:
            self._send_json(503, {"error": err or "Backend unavailable", "model": requested_model})
            return

        # 2A Sticky wait: if a KV-cache hot node is briefly busy, wait up to STICKY_WAIT_SECONDS before spilling over
        sticky_waited = False
        if sticky_target is not None and STICKY_WAIT_SECONDS > 0:
            st_backend, st_max_conc = sticky_target
            if _wait_for_backend_slot(st_backend, st_max_conc, timeout_s=STICKY_WAIT_SECONDS):
                sticky_waited = True
                candidates, pool_name, reasons, _, err = resolve_candidates_detailed(
                    cfg, requested_model, req_info=req_info
                )
                if err or not candidates:
                    self._send_json(503, {"error": err or "Backend unavailable", "model": requested_model})
                    return

        attempts = []
        headers_sent = False

        for idx, (bname, burl, real_model, default_opts) in enumerate(candidates):
            is_last = idx == len(candidates) - 1
            route_reason = reasons.get((bname, real_model), "direct")
            if sticky_waited and idx == 0 and "kv-hit" in route_reason:
                route_reason += "+waited"
            if idx > 0:
                route_reason += f"+retry{idx}"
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
                if not _wait_upstream_or_client_disconnect(self.connection, conn.sock, READ_TIMEOUT):
                    self.close_connection = True
                    self.log_message(
                        "client disconnected during %s -> %s:%s (aborted after %.2fs)",
                        path,
                        bname,
                        real_model,
                        time.monotonic() - t_req,
                    )
                    return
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
                self.send_header("X-LLM-Route-Reason", route_reason)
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
                if resp.status < 400:
                    binfo = (cfg.get("backends") or {}).get(bname) or {}
                    _record_vram_warm(bname, real_model, vram_constrained=binfo.get("vram_constrained", True) is not False)
                    if pool_name and req_info.get("prefix_hash"):
                        _record_prefix_affinity(req_info["prefix_hash"], bname, real_model)
                _record_metric(
                    bname,
                    resp.status,
                    total_s,
                    ttft_s=ttft_s,
                    model=real_model,
                    path=path,
                    requested=requested_model,
                    pool=pool_name,
                    reason=route_reason,
                )
                pool_tag = f" [pool:{pool_name}]" if pool_name else ""
                self.log_message(
                    "route %s model=%s%s -> %s:%s HTTP %d (reason=%s, ttft=%.2fs, total=%.2fs)",
                    path,
                    requested_model,
                    pool_tag,
                    bname,
                    real_model,
                    resp.status,
                    route_reason,
                    ttft_s,
                    total_s,
                )
                return
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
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
    if VRAM_POLL_INTERVAL > 0:
        vp = threading.Thread(target=_vram_poller_loop, args=(stop_event,), daemon=True)
        vp.start()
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
