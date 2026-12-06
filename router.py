#!/usr/bin/env python3
"""
Unified multi-machine OpenAI + Ollama HTTP router
"""

import http.client
import json
import os
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STACK_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("LLM_STACK_CONFIG", os.path.join(STACK_DIR, "config.json"))
EXAMPLE_CONFIG_PATH = os.path.join(STACK_DIR, "config.example.json")


def load_config():
    path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else EXAMPLE_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, PermissionError) as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        return {}


def is_enabled(binfo):
    return binfo.get("enabled", True) is not False


def parse_url(url):
    p = urllib.parse.urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    return host, port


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


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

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
                backends_status[bname] = {
                    "type": binfo.get("type", "http"),
                    "enabled": enabled,
                    "url": binfo["url"],
                    "description": binfo.get("description", ""),
                    "online": tags is not None,
                    "models_count": len(tags.get("models", [])) if tags else 0,
                    "loaded_models": [m.get("name") for m in (ps or {}).get("models", [])],
                }
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backends": backends_status,
                    "roles": roles,
                },
            )
            return

        if path == "/v1/models":
            now = int(time.time())
            items = []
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
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"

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

        bname, burl, real_model, default_opts, err = resolve_route(cfg, requested_model)
        if err or not burl:
            self._send_json(503, {"error": err or "Backend unavailable", "backend": bname})
            return

        body[model_key] = real_model

        if path.startswith("/api/") and default_opts:
            opts = dict(default_opts)
            if isinstance(body.get("options"), dict):
                opts.update(body["options"])
            body["options"] = opts

        forwarded_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        host, port = parse_url(burl)
        conn = http.client.HTTPConnection(host, port, timeout=600)

        try:
            headers = {
                "Content-Type": "application/json",
                "Content-Length": str(len(forwarded_bytes)),
            }
            if "Authorization" in self.headers:
                try:
                    headers["Authorization"] = self.headers["Authorization"]
                except Exception as e:
                    print(f"Error validating Authorization header: {e}", file=sys.stderr)

            conn.request("POST", self.path, body=forwarded_bytes, headers=headers)
            resp = conn.getresponse()

            self.send_response(resp.status)
            content_type = resp.getheader("Content-Type") or "application/json"
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("X-LLM-Backend", bname)
            self.send_header("X-LLM-Model", real_model)

            resp_len = resp.getheader("Content-Length")
            if resp_len is not None:
                self.send_header("Content-Length", resp_len)
                self.end_headers()
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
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
        except BrokenPipeError:
            pass
        except Exception as exc:
            try:
                self._send_json(
                    502,
                    {
                        "error": f"Backend '{bname}' ({burl}) unreachable: {exc}",
                        "backend": bname,
                        "model": real_model,
                    },
                )
            except Exception:
                pass
        finally:
            conn.close()


def main():
    cfg = load_config()
    host = cfg.get("router_host", "127.0.0.1")
    port = int(cfg.get("router_port", 11400))
    server = ThreadingHTTPServer((host, port), RouterHandler)
    print(f"llm-stack router listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
