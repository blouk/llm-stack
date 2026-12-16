"""Background VRAM/health poller and single-supervisor SSH tunnel watchdog."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import signal
import socket
import subprocess
import sys
import time

from ..core import build_ssh_tunnel_cmd, get_backend_engine, is_enabled, read_pidfile_alive, rotate_log_if_needed
from .state import (
    COOLDOWN_SECONDS,
    DEFAULT_STATE,
    LOG_DIR,
    RUN_DIR,
    TAGS_REFRESH_INTERVAL,
    TUNNEL_STUCK_FAILS,
    VRAM_POLL_FAIL_THRESHOLD,
    VRAM_POLL_INTERVAL,
    WATCHDOG_INTERVAL,
    WATCHDOG_MAX_BACKOFF,
    load_config,
    make_http_connection,
    mark_healthy,
    mark_unhealthy,
    record_installed_models,
    rt_attr,
)


def backend_get_json(url, path, timeout=3.0, quiet=False):
    conn_fn = rt_attr("_make_http_connection", make_http_connection)
    conn = conn_fn(url, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200:
            return json.loads(raw.decode("utf-8", errors="strict"))
        return None
    except Exception as exc:
        if not quiet:
            print(f"Error fetching JSON from {url}: {exc}", file=sys.stderr)
        return None
    finally:
        conn.close()


def tcp_port_open(host, port, timeout=0.5):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def poll_vram_once(cfg, state=DEFAULT_STATE):
    """Probe /api/ps (Ollama) or /v1/models (llama.cpp) across enabled backends in parallel and sync health state."""
    enabled_items = [
        (bname, binfo["url"], get_backend_engine(binfo))
        for bname, binfo in (cfg.get("backends") or {}).items()
        if is_enabled(binfo) and binfo.get("url")
    ]
    if not enabled_items:
        return

    get_json = rt_attr("backend_get_json", backend_get_json)

    def _probe(bname, burl, engine):
        with state.state_lock:
            in_flight_now = state.in_flight.get(bname, 0)
        # Use a more forgiving timeout while a backend is actively computing heavy prefills
        ps_timeout = 3.5 if in_flight_now > 0 else 1.5
        if engine == "llama.cpp":
            v1 = get_json(burl, "/v1/models", timeout=ps_timeout, quiet=True)
            if isinstance(v1, dict) and isinstance(v1.get("data"), list):
                m_objs = [{"name": m.get("id")} for m in v1["data"] if isinstance(m, dict) and m.get("id")]
                return bname, burl, {"models": m_objs}, {"models": m_objs}
            return bname, burl, None, None
        ps = get_json(burl, "/api/ps", timeout=ps_timeout, quiet=True)
        tags = None
        if ps is not None:
            now_m = time.monotonic()
            raw_tags_iv = rt_attr("TAGS_REFRESH_INTERVAL", TAGS_REFRESH_INTERVAL)
            tags_iv = float(raw_tags_iv) if isinstance(raw_tags_iv, (int, float)) else TAGS_REFRESH_INTERVAL
            with state.state_lock:
                last_tags = state.tags_refreshed_at.get(bname, 0.0)
                need_tags = (
                    bname not in state.installed_models
                    or state.vram_online.get(bname) is False
                    or (tags_iv > 0 and (now_m - last_tags) >= tags_iv)
                )
            if need_tags:
                tags = get_json(burl, "/api/tags", timeout=2.0, quiet=True)
        return bname, burl, ps, tags

    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(_probe, bname, burl, engine) for bname, burl, engine in enabled_items]
        for fut in as_completed(futs):
            try:
                bname, burl, ps, tags = fut.result()
            except Exception:
                continue
            if isinstance(ps, dict):
                raw_models = ps.get("models")
                names = {
                    m.get("name")
                    for m in (raw_models if isinstance(raw_models, list) else [])
                    if isinstance(m, dict) and m.get("name")
                }
                if isinstance(tags, dict) and isinstance(tags.get("models"), list):
                    tag_names = {m.get("name") for m in tags["models"] if isinstance(m, dict) and m.get("name")}
                    record_installed_models(bname, tag_names, state=state)
                with state.state_lock:
                    state.vram_loaded[bname] = names
                    state.vram_fail_counts.pop(bname, None)
                    was_offline = state.vram_online.get(bname) is False
                    state.vram_online[bname] = True
                # Reset SSH tunnel backoff ONLY once HTTP health through the tunnel is verified
                with state.watchdog_lock:
                    state.tunnel_retry_count.pop(bname, None)
                if was_offline:
                    mark_healthy(bname, state=state)
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    sys.stdout.write(f"[{ts}] [vram-poll] Backend '{bname}' is back online (re-enabled in pools)\n")
                    sys.stdout.flush()
            else:
                with state.state_lock:
                    prev_online = state.vram_online.get(bname)
                    in_flight_now = state.in_flight.get(bname, 0)
                    fails = state.vram_fail_counts.get(bname, 0) + 1
                    state.vram_fail_counts[bname] = fails
                fail_thresh = rt_attr("VRAM_POLL_FAIL_THRESHOLD", VRAM_POLL_FAIL_THRESHOLD)
                if prev_online is True:
                    needed = max(3, fail_thresh + 1) if in_flight_now > 0 else fail_thresh
                    if fails < needed:
                        continue
                poll_iv = rt_attr("VRAM_POLL_INTERVAL", VRAM_POLL_INTERVAL)
                mark_unhealthy(bname, cooldown=max(COOLDOWN_SECONDS, poll_iv * 3.0), state=state)
                with state.state_lock:
                    was_not_offline = state.vram_online.get(bname) is not False
                    state.vram_online[bname] = False
                if was_not_offline:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    sys.stderr.write(
                        f"[{ts}] [vram-poll] Backend '{bname}' ({burl}) unreachable; shifted traffic to healthy nodes\n"
                    )
                    sys.stderr.flush()


def vram_poller_loop(stop_event, state=DEFAULT_STATE):
    poll_iv = rt_attr("VRAM_POLL_INTERVAL", VRAM_POLL_INTERVAL)
    if poll_iv <= 0:
        return
    load_cfg = rt_attr("load_config", load_config)
    try:
        poll_vram_once(load_cfg(), state=state)
    except Exception:
        pass
    while not stop_event.wait(poll_iv):
        try:
            load_cfg = rt_attr("load_config", load_config)
            poll_vram_once(load_cfg(), state=state)
        except Exception:
            pass


def reap_watchdog_procs(state=DEFAULT_STATE):
    """Reap exited SSH tunnel children spawned by the watchdog to prevent zombie accumulation."""
    with state.watchdog_lock:
        for name in list(state.watchdog_procs.keys()):
            proc = state.watchdog_procs.get(name)
            if proc is not None and proc.poll() is not None:
                state.watchdog_procs.pop(name, None)


def ensure_ssh_tunnel(bname, binfo, state=DEFAULT_STATE):
    """
    Reconnect a dropped SSH tunnel with exponential backoff and child reaping.
    Checks live PID state before touching local TCP ports so active tunnels never get poked every 30s,
    and preserves exponential backoff until HTTP `/api/ps` actually succeeds.
    """
    reap_watchdog_procs(state=state)
    local_port = binfo.get("local_port")
    ssh_host = binfo.get("ssh_host")
    if not local_port or not ssh_host:
        return False

    # 1. Fast zero-traffic PID check: if a managed SSH process is already running, do nothing
    # unless /api/ps has failed repeatedly while idle (wedged/half-open SSH forward).
    raw_stuck = rt_attr("TUNNEL_STUCK_FAILS", TUNNEL_STUCK_FAILS)
    stuck_thresh = int(raw_stuck) if isinstance(raw_stuck, (int, float)) else TUNNEL_STUCK_FAILS
    with state.state_lock:
        is_wedged = (
            state.vram_online.get(bname) is False
            and state.vram_fail_counts.get(bname, 0) >= stuck_thresh
            and state.in_flight.get(bname, 0) == 0
        )

    managed_pid = None
    with state.watchdog_lock:
        existing = state.watchdog_procs.get(bname)
        if existing is not None and existing.poll() is None:
            managed_pid = existing.pid
    pid_chk = rt_attr("read_pidfile_alive", read_pidfile_alive)
    if managed_pid is None:
        managed_pid = pid_chk(f"tunnel-{bname}.pid")

    if managed_pid is not None and not is_wedged:
        return False

    # 2. Avoid colliding with an unmanaged external tunnel already listening on local_port
    if managed_pid is None:
        port_chk = rt_attr("_tcp_port_open", tcp_port_open)
        if port_chk("127.0.0.1", int(local_port), timeout=0.5):
            return True

    # 3. Exponential backoff before recycling or spawning a new SSH tunnel
    now = time.monotonic()
    wd_iv = rt_attr("WATCHDOG_INTERVAL", WATCHDOG_INTERVAL)
    wd_max = rt_attr("WATCHDOG_MAX_BACKOFF", WATCHDOG_MAX_BACKOFF)
    with state.watchdog_lock:
        retry_n = state.tunnel_retry_count.get(bname, 0)
        base_delay = max(15.0, wd_iv)
        backoff_delay = min(wd_max, base_delay * (2 ** min(retry_n, 4)))
        last = state.tunnel_last_retry.get(bname, 0.0)
        if last > 0.0 and (now - last) < backoff_delay:
            return False
        state.tunnel_last_retry[bname] = now
        state.tunnel_retry_count[bname] = retry_n + 1

    if managed_pid is not None and is_wedged:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stderr.write(
            f"[{ts}] [watchdog] Recycling wedged SSH tunnel for '{bname}' (PID {managed_pid}, unreachable over HTTP)\n"
        )
        sys.stderr.flush()
        try:
            os.kill(managed_pid, signal.SIGTERM)
        except OSError:
            pass
        with state.watchdog_lock:
            old_proc = state.watchdog_procs.pop(bname, None)
        if old_proc is not None:
            try:
                old_proc.wait(timeout=1.5)
            except Exception:
                try:
                    old_proc.kill()
                except OSError:
                    pass
        else:
            time.sleep(0.2)

    try:
        cmd, env, _ = build_ssh_tunnel_cmd(binfo)
    except ValueError as exc:
        print(f"[watchdog] Skipping invalid SSH backend '{bname}': {exc}", file=sys.stderr)
        return False

    remote_port = int(binfo.get("remote_port", 11434))
    subp = rt_attr("subprocess", subprocess)
    try:
        os.makedirs(RUN_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, f"tunnel-{bname}.log")
        rotate_log_if_needed(log_path)
        with open(log_path, "ab") as lf:
            proc = subp.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        with state.watchdog_lock:
            state.watchdog_procs[bname] = proc
        with open(os.path.join(RUN_DIR, f"tunnel-{bname}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        next_bo = int(min(wd_max, base_delay * (2 ** min(retry_n + 1, 4))))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(
            f"[{ts}] [watchdog] Started SSH tunnel for '{bname}' "
            f"(127.0.0.1:{local_port} -> {ssh_host}:{remote_port}, PID {proc.pid}, next backoff {next_bo}s)\n"
        )
        sys.stdout.flush()
        return True
    except Exception as exc:
        print(f"[watchdog] Failed to reopen SSH tunnel for '{bname}': {exc}", file=sys.stderr)
        return False


def ssh_watchdog_loop(stop_event, state=DEFAULT_STATE):
    wd_iv = rt_attr("WATCHDOG_INTERVAL", WATCHDOG_INTERVAL)
    if wd_iv <= 0:
        return
    while not stop_event.wait(wd_iv):
        try:
            reap_watchdog_procs(state=state)
            load_cfg = rt_attr("load_config", load_config)
            cfg = load_cfg()
            for bname, binfo in cfg.get("backends", {}).items():
                if is_enabled(binfo) and binfo.get("type") == "ssh":
                    ensure_ssh_tunnel(bname, binfo, state=state)
        except Exception as exc:
            print(f"[watchdog] Error: {exc}", file=sys.stderr)
