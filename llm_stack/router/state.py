"""Router runtime state, concurrency slots, TTFT/throughput metrics, KV prefix affinity, and config cache."""

from collections import OrderedDict, deque
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse

from ..core import CONFIG_PATH, EXAMPLE_CONFIG_PATH, LOG_DIR, RUN_DIR, normalize_model_name

COOLDOWN_SECONDS = 15.0
CONNECT_TIMEOUT = 5.0
TTFT_TIMEOUT = float(os.environ.get("LLM_STACK_TTFT_TIMEOUT", "180.0"))
READ_TIMEOUT = 600.0
EMA_ALPHA = 0.3
STICKY_WAIT_SECONDS = float(os.environ.get("LLM_STACK_STICKY_WAIT", "2.0"))
PREFIX_AFFINITY_TTL = float(os.environ.get("LLM_STACK_AFFINITY_TTL", "600"))
PREFIX_AFFINITY_MAX = 256
VRAM_POLL_INTERVAL = float(os.environ.get("LLM_STACK_VRAM_POLL", "4"))
VRAM_POLL_FAIL_THRESHOLD = max(1, int(os.environ.get("LLM_STACK_VRAM_FAIL_THRESHOLD", "2")))
TAGS_REFRESH_INTERVAL = float(os.environ.get("LLM_STACK_TAGS_REFRESH", "60"))
WATCHDOG_INTERVAL = float(os.environ.get("LLM_STACK_WATCHDOG_INTERVAL", "30"))
WATCHDOG_MAX_BACKOFF = float(os.environ.get("LLM_STACK_WATCHDOG_MAX_BACKOFF", "300"))
TUNNEL_STUCK_FAILS = max(3, int(os.environ.get("LLM_STACK_TUNNEL_STUCK_FAILS", "6")))
MAX_REQUEST_BODY_BYTES = int(os.environ.get("LLM_STACK_MAX_BODY_BYTES", str(64 * 1024 * 1024)))
CORS_ALLOW_ORIGIN = os.environ.get("LLM_STACK_CORS_ORIGIN", "").strip()

_DEEP_INTENT_RE = re.compile(
    r"\b("
    r"architect\w*|design|refactor\w*|review|plan|debug|concurrency|race condition|deadlock|security audit|migration|"
    r"conception|revue|s[eé]curit[eé]|d[eé]bog\w*|optimis\w*|audit"
    r")\b",
    re.IGNORECASE,
)


def rt_attr(name, default):
    """Look up an overridable attribute on the top-level `router` module (supports unittest.mock.patch)."""
    mod = sys.modules.get("router")
    return getattr(mod, name, default) if mod is not None else default


class RouterState:
    """Thread-safe runtime state container for the HTTP router."""

    def __init__(self):
        self.started_at = time.time()
        self.config_lock = threading.Lock()
        self.config_cache = {"key": None, "data": None}
        self.state_lock = threading.Lock()
        self.slot_cond = threading.Condition(self.state_lock)
        self.in_flight = {}
        self.rr_counters = {}
        self.unhealthy_until = {}
        self.metrics = {}
        self.model_metrics = {}
        self.recent_requests = deque(maxlen=50)
        self.vram_online = {}
        self.vram_fail_counts = {}
        self.vram_loaded = {}
        self.installed_models = {}
        self.tags_refreshed_at = {}
        self.prefix_affinity = OrderedDict()
        self.watchdog_lock = threading.Lock()
        self.watchdog_procs = {}
        self.tunnel_last_retry = {}
        self.tunnel_retry_count = {}

    def reset(self):
        with self.state_lock:
            self.in_flight.clear()
            self.rr_counters.clear()
            self.unhealthy_until.clear()
            self.metrics.clear()
            self.model_metrics.clear()
            self.recent_requests.clear()
            self.vram_online.clear()
            self.vram_fail_counts.clear()
            self.vram_loaded.clear()
            self.installed_models.clear()
            self.tags_refreshed_at.clear()
            self.prefix_affinity.clear()
        with self.watchdog_lock:
            self.tunnel_last_retry.clear()
            self.tunnel_retry_count.clear()


DEFAULT_STATE = RouterState()


def load_config(state=DEFAULT_STATE):
    cfg_path = rt_attr("CONFIG_PATH", CONFIG_PATH)
    ex_path = rt_attr("EXAMPLE_CONFIG_PATH", EXAMPLE_CONFIG_PATH)
    path = cfg_path if os.path.exists(cfg_path) else ex_path
    try:
        st = os.stat(path)
        # Include st_ino so atomic os.replace updates of identical byte length always invalidate cache
        cache_key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError as exc:
        with state.config_lock:
            if state.config_cache["data"] is not None:
                return state.config_cache["data"]
        print(f"Error loading configuration: {exc}", file=sys.stderr)
        return {}

    with state.config_lock:
        if state.config_cache["key"] == cache_key and state.config_cache["data"] is not None:
            return state.config_cache["data"]

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Configuration root must be a JSON object")
    except (FileNotFoundError, PermissionError, json.JSONDecodeError, ValueError, OSError) as exc:
        print(f"Error loading configuration: {exc}", file=sys.stderr)
        with state.config_lock:
            return state.config_cache["data"] if state.config_cache["data"] is not None else {}

    with state.config_lock:
        state.config_cache["key"] = cache_key
        state.config_cache["data"] = data
    return data


def parse_url(url):
    p = urllib.parse.urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    return host, port


def make_http_connection(url, timeout):
    p = urllib.parse.urlparse(url)
    is_https = p.scheme == "https"
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if is_https else 80)
    conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
    return conn_cls(host, port, timeout=timeout)


def is_model_warm(loaded_set, model_name):
    """Return True if model_name is present in loaded_set, normalizing bare ':latest' tags."""
    if not loaded_set or not model_name:
        return False
    if model_name in loaded_set:
        return True
    norm = normalize_model_name(model_name)
    return any(normalize_model_name(m) == norm for m in loaded_set)


def acquire_backend(bname, state=DEFAULT_STATE):
    with state.state_lock:
        state.in_flight[bname] = state.in_flight.get(bname, 0) + 1


def release_backend(bname, state=DEFAULT_STATE):
    with state.state_lock:
        cur = state.in_flight.get(bname, 0)
        if cur <= 1:
            state.in_flight.pop(bname, None)
        else:
            state.in_flight[bname] = cur - 1
        state.slot_cond.notify_all()


def wait_for_backend_slot(bname, max_conc, timeout_s=None, state=DEFAULT_STATE):
    """Briefly wait for a KV-hot backend slot to free up before spilling over."""
    if timeout_s is None:
        timeout_s = rt_attr("STICKY_WAIT_SECONDS", STICKY_WAIT_SECONDS)
    if timeout_s <= 0:
        return False
    deadline = time.monotonic() + timeout_s
    with state.state_lock:
        while state.in_flight.get(bname, 0) >= max_conc:
            if state.unhealthy_until.get(bname, 0.0) > time.monotonic():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            state.slot_cond.wait(timeout=remaining)
        return True


def record_vram_warm(bname, model_name, vram_constrained=True, state=DEFAULT_STATE):
    if not model_name:
        return
    with state.state_lock:
        if vram_constrained:
            state.vram_loaded[bname] = {model_name}
        else:
            state.vram_loaded.setdefault(bname, set()).add(model_name)


def record_installed_models(bname, model_names, state=DEFAULT_STATE):
    if not bname or model_names is None:
        return
    with state.state_lock:
        state.installed_models[bname] = set(model_names)
        state.tags_refreshed_at[bname] = time.monotonic()


def mark_unhealthy(bname, cooldown=COOLDOWN_SECONDS, state=DEFAULT_STATE):
    with state.state_lock:
        state.unhealthy_until[bname] = time.monotonic() + cooldown
        state.vram_loaded.pop(bname, None)
        stale_keys = [k for k, v in state.prefix_affinity.items() if v[0] == bname]
        for k in stale_keys:
            state.prefix_affinity.pop(k, None)
        state.slot_cond.notify_all()


def mark_healthy(bname, state=DEFAULT_STATE):
    with state.state_lock:
        state.unhealthy_until.pop(bname, None)


def record_prefix_affinity(prefix_hash, bname, model_name, state=DEFAULT_STATE):
    if not prefix_hash or not bname or not model_name:
        return
    now = time.monotonic()
    with state.state_lock:
        state.prefix_affinity[prefix_hash] = (bname, model_name, now)
        state.prefix_affinity.move_to_end(prefix_hash)
        while len(state.prefix_affinity) > PREFIX_AFFINITY_MAX:
            state.prefix_affinity.popitem(last=False)


def lookup_prefix_affinity(prefix_hash, state=DEFAULT_STATE):
    if not prefix_hash:
        return None
    now = time.monotonic()
    with state.state_lock:
        entry = state.prefix_affinity.get(prefix_hash)
        if not entry:
            return None
        bname, model_name, ts = entry
        if now - ts > PREFIX_AFFINITY_TTL:
            state.prefix_affinity.pop(prefix_hash, None)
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


def _tools_fingerprint(tools):
    if not isinstance(tools, list) or not tools:
        return ""
    names = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return f"tools:{len(tools)}:{','.join(names)}"


def extract_prefix_hash(body, headers=None):
    """
    Compute a collision-resistant conversation-prefix hash for KV-cache sticky routing.
    Separates parallel subagents sharing boilerplate system headers by hashing full system/first-user
    content plus the active tool-schema fingerprint when no explicit session ID is supplied.
    """
    if headers and hasattr(headers, "get"):
        for hdr in ("X-Session-Id", "X-Conversation-Id", "x-session-id", "x-conversation-id"):
            val = headers.get(hdr)
            if val and str(val).strip():
                return hashlib.sha256(f"sid:{str(val).strip()}".encode("utf-8")).hexdigest()[:16]

    for key in ("prompt_cache_key", "session_id", "conversation_id"):
        val = body.get(key)
        if isinstance(val, str) and val.strip():
            return hashlib.sha256(f"sid:{val.strip()}".encode("utf-8")).hexdigest()[:16]

    tools_fp = _tools_fingerprint(body.get("tools") or body.get("functions"))
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        seed_parts = []
        if tools_fp:
            seed_parts.append(tools_fp)
        sys_count = 0
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            txt = _msg_text(m)
            if role == "system" and sys_count < 3:
                seed_parts.append(f"sys:{txt}")
                sys_count += 1
            elif role == "user":
                seed_parts.append(f"u0:{txt}")
                break
        if seed_parts:
            raw = "\n".join(seed_parts).encode("utf-8", errors="replace")
            return hashlib.sha256(raw).hexdigest()[:16]

    prompt = body.get("prompt")
    if isinstance(prompt, str) and len(prompt) >= 64:
        return hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()[:16]
    return None


def _msg_has_images(msg):
    if msg.get("images"):
        return True
    content = msg.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").lower()
            if itype in ("image_url", "input_image", "image") or "image_url" in item:
                return True
    return False


def inspect_request(body, headers=None):
    """Inspect request payload in <1ms to extract token estimate, tool/image requirements, intent, and prefix hash."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    tools = body.get("tools") or body.get("functions") or []
    has_tools = bool(tools)
    has_images = bool(body.get("images"))

    total_chars = 0
    last_user_text = ""
    has_code_markers = False

    if messages:
        for m in messages:
            if not isinstance(m, dict):
                continue
            if not has_images and _msg_has_images(m):
                has_images = True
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
        "has_images": has_images,
        "tool_count": len(tools) if isinstance(tools, list) else 0,
        "intent": intent,
        "prefix_hash": extract_prefix_hash(body, headers),
    }


def _update_metric_bucket(bucket, status, is_err, latency_s, ttft_s, resp_bytes, is_stream, model, now_str):
    bucket["requests"] += 1
    if is_err:
        bucket["errors"] += 1
    elif status is not None and 200 <= status < 400 and latency_s is not None:
        prev = bucket["ema_latency_s"]
        bucket["ema_latency_s"] = latency_s if prev is None else (EMA_ALPHA * latency_s + (1.0 - EMA_ALPHA) * prev)
        # Only update ema_ttft_s when ttft_s is a real TTFT (streaming or explicit caller measurement);
        # non-streaming Ollama responses return HTTP headers only after full generation completes.
        if ttft_s is not None and is_stream is not False:
            prev_t = bucket["ema_ttft_s"]
            bucket["ema_ttft_s"] = ttft_s if prev_t is None else (EMA_ALPHA * ttft_s + (1.0 - EMA_ALPHA) * prev_t)
            gen_s = latency_s - ttft_s
            if resp_bytes is not None and resp_bytes >= 256 and gen_s >= 0.05:
                bps = resp_bytes / gen_s
                prev_b = bucket.get("ema_stream_bps")
                bucket["ema_stream_bps"] = bps if prev_b is None else (EMA_ALPHA * bps + (1.0 - EMA_ALPHA) * prev_b)
    bucket["last_status"] = status
    if model:
        bucket["last_model"] = model
    bucket["last_ts"] = now_str


def _new_metric_bucket():
    return {
        "requests": 0,
        "errors": 0,
        "ema_latency_s": None,
        "ema_ttft_s": None,
        "ema_stream_bps": None,
        "last_status": None,
        "last_model": None,
        "last_ts": None,
    }


def record_metric(
    bname,
    status,
    latency_s,
    ttft_s=None,
    model=None,
    path=None,
    requested=None,
    pool=None,
    reason=None,
    resp_bytes=None,
    is_stream=None,
    state=DEFAULT_STATE,
):
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    is_err = status is None or status >= 500
    with state.state_lock:
        m = state.metrics.setdefault(bname, _new_metric_bucket())
        _update_metric_bucket(m, status, is_err, latency_s, ttft_s, resp_bytes, is_stream, model, now_str)

        if model:
            mkey = (bname, normalize_model_name(model))
            mm = state.model_metrics.setdefault(mkey, _new_metric_bucket())
            _update_metric_bucket(mm, status, is_err, latency_s, ttft_s, resp_bytes, is_stream, model, now_str)

        if path is not None:
            state.recent_requests.append(
                {
                    "ts": now_str,
                    "path": path,
                    "requested": requested,
                    "pool": pool,
                    "backend": bname,
                    "model": model,
                    "status": status,
                    "ttft_s": round(ttft_s, 3) if (ttft_s is not None and is_stream is not False) else None,
                    "latency_s": round(latency_s, 3) if latency_s is not None else None,
                    "reason": reason,
                }
            )


def backend_speed_cost(metrics_entry):
    """
    Compute output-length-independent responsiveness cost (in effective seconds) for routing decisions.
    Uses bounded TTFT (rather than total generation duration) minus a throughput bonus from streaming B/s,
    preventing long answers on fast GPUs from looking slower than short answers on slow GPUs.
    """
    if not metrics_entry:
        return 1.0
    ttft = metrics_entry.get("ema_ttft_s")
    if ttft is not None:
        base = min(12.0, max(0.0, float(ttft)))
    elif metrics_entry.get("ema_latency_s") is not None:
        base = min(12.0, max(0.0, float(metrics_entry["ema_latency_s"])))
    else:
        return 1.0
    bps = metrics_entry.get("ema_stream_bps")
    tps_bonus = min(1.2, float(bps) / 400.0) if bps else 0.0
    return max(0.05, base - tps_bonus)


def candidate_speed_cost(bname, model_name=None, state=DEFAULT_STATE):
    """
    Look up responsiveness cost preferring per-(backend, model) metrics when available,
    falling back to aggregate backend metrics so heavy 30B runs do not poison fast 7B models on the same host.
    Caller MUST hold state.state_lock.
    """
    if model_name:
        mm = state.model_metrics.get((bname, normalize_model_name(model_name)))
        if mm and (mm.get("ema_ttft_s") is not None or mm.get("ema_latency_s") is not None):
            return backend_speed_cost(mm)
    return backend_speed_cost(state.metrics.get(bname))


def backend_runtime_stats(bname, state=DEFAULT_STATE):
    now = time.monotonic()
    with state.state_lock:
        in_flight = state.in_flight.get(bname, 0)
        until = state.unhealthy_until.get(bname, 0.0)
        cooldown_remaining = max(0.0, until - now)
        if until and cooldown_remaining == 0.0:
            state.unhealthy_until.pop(bname, None)
        m = dict(state.metrics.get(bname, {}))
    return in_flight, round(cooldown_remaining, 1), m


__all__ = [
    "CONNECT_TIMEOUT",
    "COOLDOWN_SECONDS",
    "CORS_ALLOW_ORIGIN",
    "DEFAULT_STATE",
    "EMA_ALPHA",
    "LOG_DIR",
    "MAX_REQUEST_BODY_BYTES",
    "PREFIX_AFFINITY_MAX",
    "PREFIX_AFFINITY_TTL",
    "READ_TIMEOUT",
    "RUN_DIR",
    "RouterState",
    "STICKY_WAIT_SECONDS",
    "TAGS_REFRESH_INTERVAL",
    "TTFT_TIMEOUT",
    "TUNNEL_STUCK_FAILS",
    "VRAM_POLL_FAIL_THRESHOLD",
    "VRAM_POLL_INTERVAL",
    "WATCHDOG_INTERVAL",
    "WATCHDOG_MAX_BACKOFF",
    "acquire_backend",
    "backend_runtime_stats",
    "backend_speed_cost",
    "candidate_speed_cost",
    "extract_prefix_hash",
    "inspect_request",
    "is_model_warm",
    "load_config",
    "lookup_prefix_affinity",
    "make_http_connection",
    "mark_healthy",
    "mark_unhealthy",
    "parse_url",
    "record_installed_models",
    "record_metric",
    "record_prefix_affinity",
    "record_vram_warm",
    "release_backend",
    "rt_attr",
    "wait_for_backend_slot",
]
