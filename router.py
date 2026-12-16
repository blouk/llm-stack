#!/usr/bin/env python3
"""
Unified multi-machine OpenAI + Ollama HTTP router daemon entrypoint and public facade.
Core implementation lives in `llm_stack.router.{state,routing,monitors,proxy}`.
"""

from http.server import BaseHTTPRequestHandler
import os
import signal
import subprocess
import sys
import threading

STACK_DIR = os.path.dirname(os.path.abspath(__file__))
if STACK_DIR not in sys.path:
    sys.path.insert(0, STACK_DIR)

# Register under "router" even when executed directly as `__main__` so runtime lookups stay consistent
sys.modules.setdefault("router", sys.modules[__name__])

from llm_stack.core import (  # noqa: E402
    CONFIG_PATH,
    EXAMPLE_CONFIG_PATH,
    LOG_DIR,
    RUN_DIR,
    VALID_POOL_STRATEGIES,
    build_ssh_tunnel_cmd,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    is_enabled,
    normalize_model_name,
    read_pidfile_alive,
)
from llm_stack.router.monitors import (  # noqa: E402
    backend_get_json,
    ensure_ssh_tunnel as _ensure_ssh_tunnel,
    poll_vram_once as _poll_vram_once,
    reap_watchdog_procs as _reap_watchdog_procs,
    ssh_watchdog_loop as _ssh_watchdog_loop,
    tcp_port_open as _tcp_port_open,
    vram_poller_loop as _vram_poller_loop,
)
from llm_stack.router.proxy import (  # noqa: E402
    ALLOWED_POST_PATHS,
    RouterHandler,
    RouterServer as _RouterServer,
    client_disconnected as _client_disconnected,
    wait_upstream_or_client_disconnect as _wait_upstream_or_client_disconnect,
)
from llm_stack.router.routing import (  # noqa: E402
    infer_candidate_meta as _infer_candidate_meta,
    maybe_promote_v1_baked_model,
    rank_pool_locked as _rank_pool_locked,
    resolve_and_acquire_first as _resolve_and_acquire_first,
    resolve_candidates,
    resolve_candidates_detailed,
    resolve_pool_targets,
    resolve_route,
)
from llm_stack.router.state import (  # noqa: E402
    CONNECT_TIMEOUT,
    COOLDOWN_SECONDS,
    CORS_ALLOW_ORIGIN,
    DEFAULT_STATE,
    EMA_ALPHA,
    MAX_REQUEST_BODY_BYTES,
    PREFIX_AFFINITY_MAX,
    PREFIX_AFFINITY_TTL,
    READ_TIMEOUT,
    RouterState,
    STICKY_WAIT_SECONDS,
    TAGS_REFRESH_INTERVAL,
    TTFT_TIMEOUT,
    TUNNEL_STUCK_FAILS,
    VRAM_POLL_FAIL_THRESHOLD,
    VRAM_POLL_INTERVAL,
    WATCHDOG_INTERVAL,
    WATCHDOG_MAX_BACKOFF,
    acquire_backend as _acquire_backend,
    backend_runtime_stats as _backend_runtime_stats,
    backend_speed_cost as _backend_speed_cost,
    candidate_speed_cost as _candidate_speed_cost,
    extract_prefix_hash as _extract_prefix_hash,
    inspect_request as _inspect_request,
    is_model_warm as _is_model_warm,
    load_config,
    lookup_prefix_affinity as _lookup_prefix_affinity,
    make_http_connection as _make_http_connection,
    mark_healthy as _mark_healthy,
    mark_unhealthy as _mark_unhealthy,
    parse_url,
    record_installed_models as _record_installed_models,
    record_metric as _record_metric,
    record_prefix_affinity as _record_prefix_affinity,
    record_vram_warm as _record_vram_warm,
    release_backend as _release_backend,
    wait_for_backend_slot as _wait_for_backend_slot,
)

# Shared mutable state bindings preserved for test introspection and backwards compatibility
_state_lock = DEFAULT_STATE.state_lock
_slot_cond = DEFAULT_STATE.slot_cond
_in_flight = DEFAULT_STATE.in_flight
_rr_counters = DEFAULT_STATE.rr_counters
_unhealthy_until = DEFAULT_STATE.unhealthy_until
_metrics = DEFAULT_STATE.metrics
_model_metrics = DEFAULT_STATE.model_metrics
_recent_requests = DEFAULT_STATE.recent_requests
_vram_online = DEFAULT_STATE.vram_online
_vram_fail_counts = DEFAULT_STATE.vram_fail_counts
_vram_loaded = DEFAULT_STATE.vram_loaded
_installed_models = DEFAULT_STATE.installed_models
_tags_refreshed_at = DEFAULT_STATE.tags_refreshed_at
_prefix_affinity = DEFAULT_STATE.prefix_affinity
_watchdog_lock = DEFAULT_STATE.watchdog_lock
_watchdog_procs = DEFAULT_STATE.watchdog_procs
_tunnel_last_retry = DEFAULT_STATE.tunnel_last_retry
_tunnel_retry_count = DEFAULT_STATE.tunnel_retry_count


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
    server = _RouterServer((host, port), RouterHandler)

    def _handle_sigterm(signum, frame):
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        pass

    print(f"llm-stack router listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        _reap_watchdog_procs()
        server.server_close()


if __name__ == "__main__":
    main()
