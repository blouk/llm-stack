"""Low-level HTTP request framing reader and client-disconnect-aware upstream streaming relay."""

import os
import select
import socket
import threading
import time


class ClientWriteError(Exception):
    """Raised when writing response bytes to the downstream client socket fails."""


def read_framed_request_body(rfile, headers, max_bytes):
    """Read and validate an HTTP/1.1 chunked or Content-Length JSON request body."""
    te = (headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        parts = []
        total = 0
        while True:
            size_line = rfile.readline(65537)
            if not size_line:
                raise ValueError("Unexpected EOF while reading chunked request body")
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size < 0:
                raise ValueError("Negative chunk size")
            if chunk_size == 0:
                while True:
                    trailer = rfile.readline(65537)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_size
            if max_bytes > 0 and total > max_bytes:
                raise ValueError(f"Request body exceeds limit ({max_bytes} bytes)")
            chunk = rfile.read(chunk_size)
            if len(chunk) < chunk_size:
                raise ValueError("Truncated chunked request body")
            parts.append(chunk)
            if rfile.readline(65537) not in (b"\r\n", b"\n"):
                raise ValueError("Invalid chunk terminator in chunked request body")
        return b"".join(parts) if parts else b"{}"

    raw_len = headers.get("Content-Length")
    if raw_len is None or raw_len.strip() == "":
        return b"{}"
    length = int(raw_len.strip())
    if length < 0:
        raise ValueError("Negative Content-Length")
    if max_bytes > 0 and length > max_bytes:
        raise ValueError(f"Request body exceeds limit ({max_bytes} bytes)")
    if length == 0:
        return b"{}"
    data = rfile.read(length)
    if len(data) < length:
        raise ValueError("Truncated request body")
    return data


def client_disconnected(client_sock):
    """Non-blocking check for whether the client TCP socket has closed (EOF/reset)."""
    if client_sock is None:
        return False
    try:
        fd = client_sock.fileno()
        if not isinstance(fd, int) or fd < 0:
            return False
        readable, _, _ = select.select([client_sock], [], [], 0)
        if not readable:
            return False
        peek = client_sock.recv(1, socket.MSG_PEEK)
        return peek == b""
    except (ConnectionResetError, BrokenPipeError):
        return True
    except (ValueError, TypeError, OSError):
        return False


def wait_upstream_or_client_disconnect(client_sock, upstream_sock, timeout_s):
    """
    Wait until upstream_sock becomes readable (response headers ready) or client_sock closes.
    Returns True when upstream is ready to read, False if the client disconnected early.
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
            watch_client = False


def relay_stream_with_disconnect_watch(resp, up_sock, cl_sock, chunk_writer):
    """Relay streaming response chunks while aborting upstream immediately if downstream client disconnects."""
    client_aborted = threading.Event()
    wake_r, wake_w = os.pipe()

    def _watch_client_eof():
        try:
            if cl_sock is None or cl_sock.fileno() < 0:
                return
        except Exception:
            return
        while True:
            try:
                readable, _, _ = select.select([cl_sock, wake_r], [], [], 1.0)
            except (ValueError, TypeError, OSError):
                return
            if wake_r in readable:
                return
            if cl_sock not in readable:
                continue
            try:
                peek = cl_sock.recv(1, socket.MSG_PEEK)
            except (ConnectionResetError, BrokenPipeError, OSError):
                peek = b""
            if peek == b"":
                client_aborted.set()
                if up_sock is not None:
                    try:
                        up_sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return
            return

    watcher = threading.Thread(target=_watch_client_eof, daemon=True)
    watcher.start()
    try:
        while True:
            if client_aborted.is_set() or client_disconnected(cl_sock):
                client_aborted.set()
                return False
            try:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
            except Exception:
                if client_aborted.is_set():
                    return False
                raise
            if not chunk:
                return not client_aborted.is_set()
            chunk_writer(chunk)
        return True
    finally:
        try:
            os.write(wake_w, b"x")
        except OSError:
            pass
        watcher.join(timeout=0.35)
        for fd in (wake_r, wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
