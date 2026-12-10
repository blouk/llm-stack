"""Loopback-safe and socket-cancellable HTTP client utilities for llm-stack."""

import http.client
import io
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class RequestCancelled(RuntimeError):
    """Raised when an in-flight HTTP request is cancelled via cancel_event."""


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


def router_is_up(rurl, timeout=1.5, is_up_fn=None):
    """Fast local liveness check for the router (uses /stats so offline remote backends never cause false DOWN)."""
    check = is_up_fn or http_is_up
    base = rurl.rstrip("/")
    if check(f"{base}/stats", timeout=timeout):
        return True
    return check(f"{base}/health", timeout=timeout)


def wait_http(url, max_tries=25, interval=0.5, proc=None, is_up_fn=None):
    check = is_up_fn or http_is_up
    for _ in range(max_tries):
        if proc is not None and proc.poll() is not None:
            return False
        if check(url):
            return True
        time.sleep(interval)
    return False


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
