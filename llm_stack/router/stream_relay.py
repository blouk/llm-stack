"""Low-level HTTP request framing reader and client-disconnect-aware upstream streaming relay."""

import os
import selectors
import socket
import threading
import time


class ClientWriteError(Exception):
    """Raised when writing response bytes to the downstream client socket fails."""


_MAX_CHUNK_TRAILER_LINES = 64
_MAX_CHUNK_TRAILER_BYTES = 65536


def _get_all_headers(headers, name):
    """Return all header values for `name`, supporting both HTTPMessage and plain dicts."""
    if hasattr(headers, "get_all"):
        return headers.get_all(name) or []
    val = headers.get(name)
    if val is None:
        # Case-insensitive fallback for plain dicts
        lname = name.lower()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == lname:
                val = v
                break
    return [val] if val is not None else []


def read_framed_request_body(rfile, headers, max_bytes):
    """Read and validate an HTTP/1.1 chunked or Content-Length JSON request body."""
    te_vals = _get_all_headers(headers, "Transfer-Encoding")
    cl_vals = _get_all_headers(headers, "Content-Length")

    if te_vals and cl_vals:
        raise ValueError("Conflicting Transfer-Encoding and Content-Length headers")

    if te_vals:
        codings = [
            tok.strip().lower()
            for raw in te_vals
            for tok in str(raw).split(",")
            if tok.strip()
        ]
        if not codings or codings[-1] != "chunked":
            raise ValueError(f"Unsupported Transfer-Encoding: {', '.join(codings) or 'empty'}")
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
                trailer_lines = 0
                trailer_bytes = 0
                while True:
                    trailer = rfile.readline(65537)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                    trailer_lines += 1
                    trailer_bytes += len(trailer)
                    if trailer_lines > _MAX_CHUNK_TRAILER_LINES or trailer_bytes > _MAX_CHUNK_TRAILER_BYTES:
                        raise ValueError("Chunked trailer headers exceed limit")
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

    if not cl_vals:
        return b"{}"

    parsed_lengths = []
    for raw in cl_vals:
        for part in str(raw).split(","):
            s = part.strip()
            if s == "":
                continue
            val = int(s)
            if val < 0:
                raise ValueError("Negative Content-Length")
            parsed_lengths.append(val)
    if not parsed_lengths:
        return b"{}"
    if len(set(parsed_lengths)) > 1:
        raise ValueError("Conflicting Content-Length headers")
    length = parsed_lengths[0]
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
        with selectors.DefaultSelector() as sel:
            sel.register(client_sock, selectors.EVENT_READ)
            events = sel.select(timeout=0)
        if not events:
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
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(upstream_sock, selectors.EVENT_READ, data="up")
            if watch_client:
                sel.register(client_sock, selectors.EVENT_READ, data="cl")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise socket.timeout("timed out waiting for upstream response")
                events = sel.select(timeout=min(0.5, remaining))
                ready = {key.data for key, _ in events}
                if "up" in ready:
                    return True
                if watch_client and "cl" in ready:
                    try:
                        peek = client_sock.recv(1, socket.MSG_PEEK)
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        return False
                    if peek == b"":
                        return False
                    watch_client = False
                    try:
                        sel.unregister(client_sock)
                    except Exception:
                        pass
    except socket.timeout:
        raise
    except (ValueError, TypeError, OSError):
        return True


def relay_stream_with_disconnect_watch(resp, up_sock, cl_sock, chunk_writer):
    """Relay streaming response chunks while aborting upstream immediately if downstream client disconnects."""
    client_aborted = threading.Event()
    wake_r, wake_w = os.pipe()

    def _watch_client_eof():
        try:
            try:
                if cl_sock is None or cl_sock.fileno() < 0:
                    return
            except Exception:
                return
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(cl_sock, selectors.EVENT_READ, data="cl")
                    sel.register(wake_r, selectors.EVENT_READ, data="wake")
                    while True:
                        events = sel.select(timeout=1.0)
                        ready = {key.data for key, _ in events}
                        if "wake" in ready:
                            return
                        if "cl" not in ready:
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
            except (ValueError, TypeError, OSError):
                return
        finally:
            try:
                os.close(wake_r)
            except OSError:
                pass

    watcher = threading.Thread(target=_watch_client_eof, daemon=True)
    try:
        watcher.start()
    except Exception:
        for fd in (wake_r, wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
        raise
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
        try:
            os.close(wake_w)
        except OSError:
            pass
        watcher.join(timeout=0.35)
