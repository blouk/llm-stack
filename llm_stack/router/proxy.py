"""Unified OpenAI + Ollama HTTP handler and ThreadingHTTPServer."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import sys
import time
import urllib.parse

from ..core import get_backend_engine, get_node_role, get_orchestration_mode, get_parent_backend, is_enabled
from .monitors import backend_get_json
from .routing import maybe_promote_v1_baked_model, resolve_and_acquire_first, resolve_pool_targets
from .state import (
    CONNECT_TIMEOUT,
    CORS_ALLOW_ORIGIN,
    DEFAULT_STATE,
    MAX_REQUEST_BODY_BYTES,
    READ_TIMEOUT,
    TTFT_TIMEOUT,
    acquire_backend,
    backend_runtime_stats,
    inspect_request,
    load_config,
    make_http_connection,
    mark_healthy,
    mark_unhealthy,
    record_installed_models,
    record_metric,
    record_prefix_affinity,
    record_vram_warm,
    release_backend,
    rt_attr,
)
from .stream_relay import (
    ClientWriteError,
    client_disconnected,
    read_framed_request_body,
    relay_stream_with_disconnect_watch,
    wait_upstream_or_client_disconnect,
)

ALLOWED_POST_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/api/chat",
        "/api/generate",
        "/api/embed",
        "/api/embeddings",
        "/api/show",
    }
)


def _sanitize_header_value(value):
    """Strip CR/LF and coerce to ASCII-safe header text to prevent header injection or encoding errors."""
    text = str(value).replace("\r", "").replace("\n", "")
    return text.encode("ascii", errors="ignore").decode("ascii")


def _ollama_chat_to_openai_payload(cand_body, real_model):
    """Translate an Ollama /api/chat payload into an OpenAI /v1/chat/completions payload for llama-server."""
    out = {
        "model": real_model,
        "messages": cand_body.get("messages") or [],
        "stream": bool(cand_body.get("stream", True)),
    }
    if cand_body.get("tools"):
        out["tools"] = cand_body["tools"]
    opts = cand_body.get("options") if isinstance(cand_body.get("options"), dict) else {}
    if opts.get("temperature") is not None:
        out["temperature"] = opts["temperature"]
    if opts.get("top_p") is not None:
        out["top_p"] = opts["top_p"]
    if opts.get("num_predict") is not None:
        out["max_tokens"] = int(opts["num_predict"])
    if opts.get("stop") is not None:
        out["stop"] = opts["stop"]
    return out


def _openai_chat_to_ollama_response(oai_body, real_model):
    """Convert an OpenAI /v1/chat/completions JSON response (including llama.cpp timings) into Ollama /api/chat format."""
    choices = oai_body.get("choices") or []
    msg = (choices[0].get("message") if choices and isinstance(choices[0], dict) else None) or {}
    usage = oai_body.get("usage") or {}
    timings = oai_body.get("timings") or {}
    eval_count = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    eval_ns = int(pred_ms * 1_000_000) if pred_ms > 0 else 0
    return {
        "model": real_model,
        "message": {
            "role": msg.get("role") or "assistant",
            "content": msg.get("content") or "",
            **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {}),
            **({"thinking": msg["reasoning_content"]} if msg.get("reasoning_content") else {}),
        },
        "done": True,
        "eval_count": eval_count,
        "eval_duration": eval_ns,
    }


def _extract_model_list(payload):
    """Safely extract a list of dict entries from an Ollama /api/tags or /api/ps payload."""
    if not isinstance(payload, dict):
        return []
    models = payload.get("models")
    if not isinstance(models, list):
        return []
    return [m for m in models if isinstance(m, dict) and m.get("name")]


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30.0
    state = DEFAULT_STATE

    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError, TimeoutError, OSError):
            self.close_connection = True

    def _read_request_body(self):
        max_bytes = rt_attr("MAX_REQUEST_BODY_BYTES", MAX_REQUEST_BODY_BYTES)
        return read_framed_request_body(self.rfile, self.headers, max_bytes)

    def log_message(self, fmt, *args):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(f"[{ts}] {self.address_string()} {fmt % args}\n")
        sys.stdout.flush()

    def _send_cors_headers(self):
        origin = rt_attr("CORS_ALLOW_ORIGIN", CORS_ALLOW_ORIGIN)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)

    def _send_json(self, code, payload, extra_headers=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._send_cors_headers()
        if self.close_connection:
            self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, _sanitize_header_value(v))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        if rt_attr("CORS_ALLOW_ORIGIN", CORS_ALLOW_ORIGIN):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, X-Session-Id, X-Conversation-Id",
            )
        self.send_header("Content-Length", "0")
        self.end_headers()

    @classmethod
    def _probe_backends_parallel(cls, backends, endpoints, timeout=2.5):
        enabled_items = [
            (bname, binfo) for bname, binfo in backends.items() if is_enabled(binfo) and binfo.get("url")
        ]
        results = {}
        if not enabled_items:
            return results
        get_json = rt_attr("backend_get_json", backend_get_json)
        st = cls.state

        def _fetch(bname, binfo):
            burl = binfo["url"]
            engine = get_backend_engine(binfo)
            out = {}
            with st.state_lock:
                is_offline = st.vram_online.get(bname) is False
            eff_timeout = min(timeout, 0.6) if is_offline else timeout
            if engine == "llama.cpp":
                v1 = get_json(burl, "/v1/models", timeout=eff_timeout, quiet=True)
                if isinstance(v1, dict) and isinstance(v1.get("data"), list):
                    m_list = [{"name": m.get("id")} for m in v1["data"] if isinstance(m, dict) and m.get("id")]
                    synth = {"models": m_list}
                    names = {m["name"] for m in m_list}
                    record_installed_models(bname, names, state=st)
                    for ep in endpoints:
                        out[ep] = synth
                else:
                    for ep in endpoints:
                        out[ep] = None
                return bname, out
            for idx_ep, ep in enumerate(endpoints):
                res = get_json(burl, ep, timeout=eff_timeout, quiet=True)
                out[ep] = res
                if ep == "/api/tags" and isinstance(res, dict) and isinstance(res.get("models"), list):
                    names = {m.get("name") for m in res["models"] if isinstance(m, dict) and m.get("name")}
                    record_installed_models(bname, names, state=st)
                if idx_ep == 0 and res is None:
                    break
            return bname, out

        with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
            futs = [pool.submit(_fetch, bname, binfo) for bname, binfo in enabled_items]
            for fut in as_completed(futs):
                try:
                    bname, data = fut.result()
                    results[bname] = data
                except Exception:
                    pass
        return results

    def do_GET(self):
        cfg = rt_attr("load_config", load_config)()
        path = urllib.parse.urlparse(self.path).path
        backends = cfg.get("backends", {})
        roles = cfg.get("roles", {})
        pools = cfg.get("pools", {})
        st = self.state

        if path in ("/", "/health"):
            probed = self._probe_backends_parallel(backends, ("/api/tags", "/api/ps"), timeout=1.5)
            backends_status = {}
            for bname, binfo in backends.items():
                enabled = is_enabled(binfo)
                pdata = probed.get(bname, {}) if enabled else {}
                tags, ps = pdata.get("/api/tags"), pdata.get("/api/ps")
                in_flight, cooldown_rem, m = backend_runtime_stats(bname, state=st)
                ema_lat, ema_ttft = m.get("ema_latency_s"), m.get("ema_ttft_s")
                backends_status[bname] = {
                    "type": binfo.get("type", "http"),
                    "node_role": get_node_role(cfg, bname, binfo),
                    "enabled": enabled,
                    "url": binfo.get("url", ""),
                    "description": binfo.get("description", ""),
                    "online": tags is not None,
                    "in_flight": in_flight,
                    "cooldown_remaining": cooldown_rem,
                    "requests": m.get("requests", 0),
                    "errors": m.get("errors", 0),
                    "ema_latency_s": round(ema_lat, 3) if ema_lat is not None else None,
                    "ema_ttft_s": round(ema_ttft, 3) if ema_ttft is not None else None,
                    "models_count": len(_extract_model_list(tags)),
                    "loaded_models": [mm["name"] for mm in _extract_model_list(ps)],
                }
            self._send_json(
                200,
                {
                    "status": "ok",
                    "uptime_s": round(time.time() - st.started_at, 1),
                    "parent_backend": get_parent_backend(cfg),
                    "orchestration_mode": get_orchestration_mode(cfg),
                    "backends": backends_status,
                    "roles": roles,
                    "pools": pools,
                },
            )
            return

        if path == "/stats":
            stats_backends = {}
            for bname, binfo in backends.items():
                in_flight, cooldown_rem, m = backend_runtime_stats(bname, state=st)
                ema_lat, ema_ttft, ema_bps = m.get("ema_latency_s"), m.get("ema_ttft_s"), m.get("ema_stream_bps")
                with st.state_lock:
                    warm_models = sorted(st.vram_loaded.get(bname) or set())
                    per_model = {}
                    for (mb, mn), mm in st.model_metrics.items():
                        if mb != bname:
                            continue
                        per_model[mn] = {
                            "requests": mm.get("requests", 0),
                            "errors": mm.get("errors", 0),
                            "ema_latency_s": round(mm["ema_latency_s"], 3) if mm.get("ema_latency_s") is not None else None,
                            "ema_ttft_s": round(mm["ema_ttft_s"], 3) if mm.get("ema_ttft_s") is not None else None,
                            "ema_stream_bps": round(mm["ema_stream_bps"], 1) if mm.get("ema_stream_bps") is not None else None,
                        }
                stats_backends[bname] = {
                    "enabled": is_enabled(binfo),
                    "type": binfo.get("type", "http"),
                    "node_role": get_node_role(cfg, bname, binfo),
                    "in_flight": in_flight,
                    "max_concurrency": int(binfo.get("max_concurrency", 1)),
                    "cooldown_remaining": cooldown_rem,
                    "requests": m.get("requests", 0),
                    "errors": m.get("errors", 0),
                    "ema_latency_s": round(ema_lat, 3) if ema_lat is not None else None,
                    "ema_ttft_s": round(ema_ttft, 3) if ema_ttft is not None else None,
                    "ema_stream_bps": round(ema_bps, 1) if ema_bps is not None else None,
                    "loaded_models": warm_models,
                    "models": per_model,
                    "last_status": m.get("last_status"),
                    "last_model": m.get("last_model"),
                    "last_ts": m.get("last_ts"),
                }
            with st.state_lock:
                recent = list(st.recent_requests)
                aff_n = len(st.prefix_affinity)
            self._send_json(
                200,
                {
                    "uptime_s": round(time.time() - st.started_at, 1),
                    "parent_backend": get_parent_backend(cfg),
                    "orchestration_mode": get_orchestration_mode(cfg),
                    "affinity_sessions": aff_n,
                    "backends": stats_backends,
                    "recent": recent,
                },
            )
            return

        if path in ("/v1/models", "/api/tags"):
            probed = self._probe_backends_parallel(backends, ("/api/tags",), timeout=2.5)
            if path == "/v1/models":
                now = int(time.time())
                items = []
                for pname, pinfo in pools.items():
                    resolved, _ = resolve_pool_targets(cfg, pinfo)
                    if resolved:
                        strategy = pinfo.get("strategy", "least-busy")
                        targets = ",".join(pinfo.get("targets", []))
                        items.append({"id": pname, "object": "model", "created": now, "owned_by": f"pool:{strategy}:{targets}"})
                for rname, role in roles.items():
                    rb, rm = role.get("backend"), role.get("model")
                    if rb and rm and backends.get(rb) and is_enabled(backends[rb]):
                        items.append({"id": rname, "object": "model", "created": now, "owned_by": f"{rb}:{rm}"})
                for bname, binfo in backends.items():
                    if is_enabled(binfo):
                        for m in _extract_model_list(probed.get(bname, {}).get("/api/tags")):
                            items.append({"id": f"{bname}/{m['name']}", "object": "model", "created": now, "owned_by": bname})
                self._send_json(200, {"object": "list", "data": items})
                return

            models = []
            for pname, pinfo in pools.items():
                resolved, _ = resolve_pool_targets(cfg, pinfo)
                if resolved:
                    models.append(
                        {
                            "name": pname,
                            "model": pname,
                            "details": {"family": "pool", "strategy": pinfo.get("strategy", "least-busy"), "targets": pinfo.get("targets", [])},
                        }
                    )
            for rname, role in roles.items():
                rb, rm = role.get("backend"), role.get("model")
                if rb and rm and backends.get(rb) and is_enabled(backends[rb]):
                    models.append({"name": rname, "model": rname, "details": {"family": rb, "target_model": rm}})
            for bname, binfo in backends.items():
                if is_enabled(binfo):
                    for m in _extract_model_list(probed.get(bname, {}).get("/api/tags")):
                        entry = dict(m)
                        entry["name"] = entry["model"] = f"{bname}/{m['name']}"
                        models.append(entry)
            self._send_json(200, {"models": models})
            return

        if path == "/api/ps":
            loaded = []
            probed = self._probe_backends_parallel(backends, ("/api/ps",), timeout=2.5)
            for bname, binfo in backends.items():
                if is_enabled(binfo):
                    for m in _extract_model_list(probed.get(bname, {}).get("/api/ps")):
                        entry = dict(m)
                        entry["backend"] = bname
                        entry["name"] = f"{bname}/{m['name']}"
                        loaded.append(entry)
            self._send_json(200, {"models": loaded})
            return

        if path == "/api/version":
            get_json = rt_attr("backend_get_json", backend_get_json)
            with st.state_lock:
                online_snap = dict(st.vram_online)
            parent_b = get_parent_backend(cfg)
            ordered_b = sorted(
                backends.items(),
                key=lambda item: (0 if online_snap.get(item[0]) is not False else 1, 0 if item[0] == parent_b else 1),
            )
            for bname, binfo in ordered_b:
                if is_enabled(binfo) and binfo.get("url"):
                    eff_to = 0.6 if online_snap.get(bname) is False else 2.0
                    v = get_json(binfo["url"], "/api/version", timeout=eff_to, quiet=True)
                    if v:
                        self._send_json(200, v)
                        return
            self._send_json(200, {"version": "llm-stack-router"})
            return

        self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

    def do_POST(self):
        cfg = rt_attr("load_config", load_config)()
        st = self.state
        path = urllib.parse.urlparse(self.path).path
        if path not in ALLOWED_POST_PATHS:
            self.close_connection = True
            self._send_json(403, {"error": f"Unsupported POST endpoint: {path}"})
            return

        try:
            raw_body = self._read_request_body()
        except ValueError as exc:
            self.close_connection = True
            self._send_json(400, {"error": f"Invalid request body framing: {exc}"})
            return
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "JSON request body must be an object"})
            return

        model_key = "name" if path == "/api/show" and "name" in body else "model"
        requested_model = body.get(model_key, "")
        if not isinstance(requested_model, str) or not requested_model.strip():
            self._send_json(400, {"error": f"Missing '{model_key}' field"})
            return
        requested_model = requested_model.strip()
        if any(ord(ch) < 32 or ord(ch) >= 127 for ch in requested_model):
            self._send_json(400, {"error": f"Invalid '{model_key}' value: must be printable ASCII"})
            return

        req_info = inspect_request(body, self.headers) if path in (
            "/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate"
        ) else {}

        candidates, pool_name, reasons, sticky_waited, err = resolve_and_acquire_first(
            cfg, requested_model, req_info=req_info, state=st
        )
        if err or not candidates:
            self._send_json(503, {"error": err or "Backend unavailable", "model": requested_model})
            return

        conn_fn = rt_attr("_make_http_connection", make_http_connection)
        attempts = []
        headers_sent = False
        first_slot_held = True

        try:
            for idx, (bname, burl, base_real_model, default_opts) in enumerate(candidates):
                is_last = idx == len(candidates) - 1
                if idx > 0 and not is_last:
                    with st.state_lock:
                        now_m = time.monotonic()
                        later_healthy = any(
                            st.unhealthy_until.get(c[0], 0.0) <= now_m for c in candidates[idx + 1 :]
                        )
                        if st.unhealthy_until.get(bname, 0.0) > now_m and later_healthy:
                            continue

                route_reason = reasons.get((bname, base_real_model), "direct")
                if sticky_waited and idx == 0 and "kv-hit" in route_reason:
                    route_reason += "+waited"
                if idx > 0:
                    route_reason += f"+retry{idx}"

                binfo_cur = (cfg.get("backends") or {}).get(bname) or {}
                engine = get_backend_engine(binfo_cur)
                bridge_llama_chat = (engine == "llama.cpp") and (path == "/api/chat")

                real_model = (
                    maybe_promote_v1_baked_model(bname, base_real_model, default_opts, state=st)
                    if (path.startswith("/v1/") and engine != "llama.cpp")
                    else base_real_model
                )
                cand_body = dict(body)
                cand_body[model_key] = real_model
                if path.startswith("/api/") and default_opts and engine != "llama.cpp":
                    opts = dict(default_opts)
                    if isinstance(body.get("options"), dict):
                        opts.update(body["options"])
                    cand_body["options"] = opts

                if bridge_llama_chat:
                    upstream_path = "/v1/chat/completions"
                    upstream_payload = _ollama_chat_to_openai_payload(cand_body, real_model)
                    forwarded_bytes = json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8")
                else:
                    upstream_path = self.path
                    forwarded_bytes = json.dumps(cand_body, ensure_ascii=False).encode("utf-8")
                conn = conn_fn(burl, timeout=CONNECT_TIMEOUT)
                if idx == 0:
                    first_slot_held = False
                else:
                    acquire_backend(bname, state=st)
                t_req = time.monotonic()

                try:
                    headers = {"Content-Type": "application/json", "Content-Length": str(len(forwarded_bytes))}
                    if binfo_cur.get("forward_auth") is True and "Authorization" in self.headers:
                        headers["Authorization"] = self.headers["Authorization"]

                    header_timeout = min(
                        float(rt_attr("READ_TIMEOUT", READ_TIMEOUT)),
                        max(1.0, float(rt_attr("TTFT_TIMEOUT", TTFT_TIMEOUT))),
                    )
                    read_timeout = float(rt_attr("READ_TIMEOUT", READ_TIMEOUT))
                    conn.connect()
                    if conn.sock is not None:
                        try:
                            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                        conn.sock.settimeout(header_timeout)
                    conn.request("POST", upstream_path, body=forwarded_bytes, headers=headers)
                    if not wait_upstream_or_client_disconnect(self.connection, conn.sock, header_timeout):
                        self.close_connection = True
                        self.log_message(
                            "client disconnected during %s -> %s:%s (aborted after %.2fs)",
                            path, bname, real_model, time.monotonic() - t_req,
                        )
                        return
                    resp = conn.getresponse()
                    if conn.sock is not None:
                        conn.sock.settimeout(read_timeout)
                    ttft_s = time.monotonic() - t_req

                    if pool_name and not is_last and resp.status in (404, 500, 502, 503, 504):
                        if resp.status >= 500:
                            mark_unhealthy(bname, state=st)
                        record_metric(
                            bname, resp.status, time.monotonic() - t_req, ttft_s=ttft_s,
                            model=real_model, path=path, requested=requested_model, pool=pool_name,
                            reason=route_reason, state=st,
                        )
                        attempts.append(f"{bname} ({burl}): HTTP {resp.status}")
                        self.log_message("Pool '%s' failover: %s returned HTTP %s, trying next candidate", pool_name, bname, resp.status)
                        continue

                    prefetched_err_body = None
                    if resp.status == 400:
                        prefetched_err_body = resp.read(65536)
                        err_snippet = prefetched_err_body.decode("utf-8", errors="replace").strip()
                        err_low = err_snippet.lower()
                        is_cap_mismatch = (
                            "does not support tools" in err_low
                            or "does not support multimodal" in err_low
                            or "does not support image" in err_low
                        )
                        if pool_name and not is_last and is_cap_mismatch:
                            cap_kind = "multimodal/vision" if ("multimodal" in err_low or "image" in err_low) else "tools"
                            record_metric(
                                bname, 400, time.monotonic() - t_req, ttft_s=ttft_s,
                                model=real_model, path=path, requested=requested_model, pool=pool_name,
                                reason=route_reason, is_stream=False, state=st,
                            )
                            attempts.append(f"{bname} ({burl}): HTTP 400 (no {cap_kind} support)")
                            self.log_message(
                                "Pool '%s' failover: %s:%s does not support %s, trying next candidate",
                                pool_name, bname, real_model, cap_kind,
                            )
                            continue
                        if err_snippet:
                            self.log_message(
                                "Upstream HTTP 400 from %s:%s (%s): %s",
                                bname, real_model, path, err_snippet[:200].replace("\n", " "),
                            )

                    if resp.status >= 500:
                        mark_unhealthy(bname, state=st)
                    else:
                        mark_healthy(bname, state=st)

                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                    self._send_cors_headers()
                    self.send_header("X-LLM-Backend", _sanitize_header_value(bname))
                    self.send_header("X-LLM-Model", _sanitize_header_value(real_model))
                    self.send_header("X-LLM-Route-Reason", _sanitize_header_value(route_reason))
                    if pool_name:
                        self.send_header("X-LLM-Pool", _sanitize_header_value(pool_name))

                    forwarded_bytes_out = [0]

                    def _end_client_headers():
                        try:
                            self.end_headers()
                        except (BrokenPipeError, ConnectionResetError) as cw_exc:
                            raise ClientWriteError() from cw_exc

                    def _write_client(data_bytes, count_len=None):
                        try:
                            self.wfile.write(data_bytes)
                            self.wfile.flush()
                            forwarded_bytes_out[0] += len(data_bytes) if count_len is None else count_len
                        except (BrokenPipeError, ConnectionResetError) as cw_exc:
                            raise ClientWriteError() from cw_exc

                    resp_len = resp.getheader("Content-Length")
                    expected_len = None
                    if not getattr(resp, "chunked", False) and resp_len is not None:
                        try:
                            parsed_len = int(resp_len.strip())
                            if parsed_len >= 0:
                                expected_len = parsed_len
                        except ValueError:
                            expected_len = None
                    if prefetched_err_body is not None:
                        self.send_header("Content-Length", str(len(prefetched_err_body)))
                        _end_client_headers()
                        headers_sent = True
                        if prefetched_err_body:
                            _write_client(prefetched_err_body)
                    elif bridge_llama_chat and resp.status == 200 and not bool(cand_body.get("stream", True)):
                        raw_oai = resp.read()
                        oai_json = json.loads(raw_oai.decode("utf-8", errors="replace"))
                        translated = json.dumps(
                            _openai_chat_to_ollama_response(oai_json, real_model), ensure_ascii=False
                        ).encode("utf-8")
                        self.send_header("Content-Length", str(len(translated)))
                        _end_client_headers()
                        headers_sent = True
                        _write_client(translated)
                    elif bridge_llama_chat and resp.status == 200 and bool(cand_body.get("stream", True)):
                        self.send_header("Transfer-Encoding", "chunked")
                        _end_client_headers()
                        headers_sent = True
                        sse_buf = [""]

                        def _translate_sse_chunk(raw_chunk):
                            sse_buf[0] += raw_chunk.decode("utf-8", errors="replace")
                            while "\n" in sse_buf[0]:
                                line, sse_buf[0] = sse_buf[0].split("\n", 1)
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data_s = line[5:].strip()
                                if data_s == "[DONE]":
                                    done_line = (json.dumps({"model": real_model, "message": {"role": "assistant", "content": ""}, "done": True}) + "\n").encode("utf-8")
                                    _write_client(f"{len(done_line):x}\r\n".encode("ascii") + done_line + b"\r\n", count_len=len(done_line))
                                    continue
                                try:
                                    ev = json.loads(data_s)
                                except Exception:
                                    continue
                                choices = ev.get("choices") or []
                                delta = (choices[0].get("delta") if choices and isinstance(choices[0], dict) else None) or {}
                                content_piece = delta.get("content") or ""
                                if content_piece:
                                    nd = (json.dumps({"model": real_model, "message": {"role": "assistant", "content": content_piece}, "done": False}, ensure_ascii=False) + "\n").encode("utf-8")
                                    _write_client(f"{len(nd):x}\r\n".encode("ascii") + nd + b"\r\n", count_len=len(nd))

                        if not relay_stream_with_disconnect_watch(resp, conn.sock, self.connection, _translate_sse_chunk):
                            self.close_connection = True
                            return
                        _write_client(b"0\r\n\r\n", count_len=0)
                    elif expected_len is not None:
                        self.send_header("Content-Length", str(expected_len))
                        _end_client_headers()
                        headers_sent = True
                        while True:
                            chunk = resp.read(8192)
                            if not chunk:
                                break
                            _write_client(chunk)
                        if forwarded_bytes_out[0] < expected_len:
                            raise http.client.IncompleteRead(b"", expected_len - forwarded_bytes_out[0])
                    elif self.request_version == "HTTP/1.0":
                        self.close_connection = True
                        self.send_header("Connection", "close")
                        _end_client_headers()
                        headers_sent = True
                        if not relay_stream_with_disconnect_watch(resp, conn.sock, self.connection, _write_client):
                            return
                    else:
                        self.send_header("Transfer-Encoding", "chunked")
                        _end_client_headers()
                        headers_sent = True
                        if not relay_stream_with_disconnect_watch(
                            resp,
                            conn.sock,
                            self.connection,
                            lambda c: _write_client(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n", count_len=len(c)),
                        ):
                            self.close_connection = True
                            return
                        _write_client(b"0\r\n\r\n", count_len=0)

                    total_s = time.monotonic() - t_req
                    is_stream_resp = (
                        (prefetched_err_body is None)
                        and (body.get("stream") is not False)
                        and (expected_len is None or body.get("stream") is True)
                    )
                    if resp.status < 400:
                        binfo = (cfg.get("backends") or {}).get(bname) or {}
                        record_vram_warm(
                            bname, real_model,
                            vram_constrained=binfo.get("vram_constrained", True) is not False,
                            state=st,
                        )
                        if pool_name and req_info.get("prefix_hash"):
                            record_prefix_affinity(req_info["prefix_hash"], bname, base_real_model, state=st)
                    record_metric(
                        bname, resp.status, total_s, ttft_s=ttft_s, model=real_model,
                        path=path, requested=requested_model, pool=pool_name,
                        reason=route_reason, resp_bytes=forwarded_bytes_out[0],
                        is_stream=is_stream_resp, state=st,
                    )
                    pool_tag = f" [pool:{pool_name}]" if pool_name else ""
                    self.log_message(
                        "route %s model=%s%s -> %s:%s HTTP %d (reason=%s, ttft=%.2fs, total=%.2fs)",
                        path, requested_model, pool_tag, bname, real_model, resp.status, route_reason, ttft_s, total_s,
                    )
                    return
                except ClientWriteError:
                    self.close_connection = True
                    return
                except Exception as exc:
                    mark_unhealthy(bname, state=st)
                    record_metric(
                        bname, 502, time.monotonic() - t_req, model=real_model,
                        path=path, requested=requested_model, pool=pool_name, reason=route_reason, state=st,
                    )
                    if headers_sent:
                        self.close_connection = True
                        self.log_message(
                            "Upstream '%s' dropped mid-stream during %s (%s); marked unhealthy for next requests",
                            bname, path, exc,
                        )
                        return
                    attempts.append(f"{bname} ({burl}): {exc}")
                    if pool_name and not is_last:
                        self.log_message("Pool '%s' failover: %s failed (%s), trying next candidate", pool_name, bname, exc)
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
                    release_backend(bname, state=st)
                    conn.close()
        finally:
            if first_slot_held:
                release_backend(candidates[0][0], state=st)


class RouterServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
