"""Streaming chat, warmup, benchmark, ask, and delegate workflows."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import sys
import time
import urllib.error
import urllib.request

from .core import (
    _urlopen,
    get_node_role,
    get_orchestration_mode,
    http_get_json,
    http_post_json,
    is_enabled,
    load_config,
    router_is_up,
    router_url,
)
from .nodes import ensure_router_running

# --- BENCHMARK / CHAT / DELEGATE ---

def stream_chat(cfg, role, messages, think=None):
    rurl = router_url(cfg)
    payload = {"model": role, "messages": messages, "stream": True}
    if think is not None:
        payload["think"] = think
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{rurl}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    full_text = []
    stats = {}
    stderr_tty = sys.stderr.isatty()

    def _meta_line(text):
        if stderr_tty:
            print(f"\033[2m{text}\033[0m", file=sys.stderr, flush=True)
        else:
            print(text, file=sys.stderr, flush=True)

    try:
        with _urlopen(req, timeout=600.0) as r:
            backend = r.headers.get("X-LLM-Backend", "?")
            model = r.headers.get("X-LLM-Model", "?")
            _meta_line(f"[{role} -> {backend}:{model}]")
            for line in r:
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8", errors="replace"))
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    raise RuntimeError(f"Error from {backend}:{model}: {chunk['error']}")
                content = (chunk.get("message") or {}).get("content") or ""
                if content:
                    sys.stdout.write(content)
                    sys.stdout.flush()
                    full_text.append(content)
                if chunk.get("done"):
                    stats = chunk
            print()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from router for '{role}': {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error to router at {rurl}: {exc.reason}") from exc
    except (http.client.HTTPException, json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Stream interrupted for '{role}': {exc}") from exc
    if not stats:
        raise RuntimeError(f"Stream truncated for '{role}': connection closed before completion marker")
    eval_count = stats.get("eval_count", 0)
    eval_ns = stats.get("eval_duration", 0)
    if eval_count and eval_ns:
        tps = eval_count / (eval_ns / 1e9)
        _meta_line(f"({eval_count} tokens @ {tps:.1f} tok/s)")
    return "".join(full_text)


def cmd_test(target_roles):
    cfg = load_config()
    rurl = router_url(cfg)
    if not router_is_up(rurl) and not ensure_router_running(cfg):
        print("Error: could not start llm-stack router.")
        sys.exit(1)
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})

    if not target_roles:
        defaults = [
            r
            for r in ("chat-general", "code-fast", "architect-14b")
            if r in roles
            and roles[r].get("backend") in backends
            and is_enabled(backends[roles[r]["backend"]])
        ]
        seen_backends = {roles[r]["backend"] for r in defaults}
        for rname, rinfo in roles.items():
            b = rinfo.get("backend")
            if b not in seen_backends and b in backends and is_enabled(backends[b]):
                defaults.append(rname)
                seen_backends.add(b)
        target_roles = defaults

    prompt = "Answer in exactly 2 short sentences: what is an SSH tunnel?"
    print(f"=== UNIFIED ROUTER BENCHMARK ({rurl}) ===\n")
    failures = 0
    for role in target_roles:
        t0 = time.time()
        try:
            body, backend, model = http_post_json(
                f"{rurl}/api/chat",
                {
                    "model": role,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=240.0,
            )
            wall = time.time() - t0
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            load_s = body.get("load_duration", 0) / 1e9
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            ans = ((body.get("message") or {}).get("content") or "").strip().replace("\n", " ")
            print(f"[{role}] -> {backend}:{model}")
            print(f"  Speed    : {tps:.1f} tok/s | Tokens : {eval_c} | Load : {load_s:.1f}s | Total : {wall:.1f}s")
            print(f"  Response : {ans[:180]}")
            print()
        except Exception as exc:
            failures += 1
            print(f"[{role}] ERROR: {exc}\n")

    print("--- VRAM status after benchmark ---")
    for name, binfo in backends.items():
        if not is_enabled(binfo) or not binfo.get("url"):
            continue
        ps = http_get_json(f"{binfo['url'].rstrip('/')}/api/ps")
        for m in ((ps or {}).get("models") or []):
            if not isinstance(m, dict) or not m.get("name"):
                continue
            size_gb = m.get("size", 0) / (1024**3)
            vram_gb = m.get("size_vram", 0) / (1024**3)
            pct = (vram_gb / size_gb * 100) if size_gb > 0 else 0
            print(f"  {name:14s} | {m['name']:30s} | {vram_gb:.1f}/{size_gb:.1f} GB VRAM ({pct:.0f}% GPU)")
    if failures:
        sys.exit(1)


def cmd_warmup(roles):
    cfg = load_config()
    rurl = router_url(cfg)
    if not router_is_up(rurl) and not ensure_router_running(cfg):
        print("Error: could not start llm-stack router.")
        sys.exit(1)

    if not roles:
        # Zero-swap warmup: pick at most 1 resident role per enabled backend (preferring meta-pool 'auto' targets)
        backends = cfg.get("backends", {})
        all_roles = cfg.get("roles", {})
        orch_mode = get_orchestration_mode(cfg)
        ordered_candidates = []
        auto_pool = (cfg.get("pools") or {}).get("auto") or {}
        for t in auto_pool.get("targets", []):
            if t in all_roles:
                ordered_candidates.append(t)
        for rname in all_roles:
            if rname not in ordered_candidates:
                ordered_candidates.append(rname)

        picked = []
        seen_backends = set()
        for rname in ordered_candidates:
            bname = all_roles[rname].get("backend")
            binfo = backends.get(bname)
            if bname and bname not in seen_backends and binfo and is_enabled(binfo):
                picked.append((rname, bname))
                seen_backends.add(bname)

        if orch_mode == "offload":
            child_picked = [rname for rname, bname in picked if get_node_role(cfg, bname) == "child"]
            if child_picked:
                print("[offload] Keeping parent GPU free; preloading child worker(s) only.")
                roles = child_picked
            else:
                roles = [rname for rname, _ in picked]
        else:
            roles = [rname for rname, _ in picked]

    if not roles:
        print("No enabled roles to warm up.")
        return

    def _warm_one(role):
        _, backend, model = http_post_json(
            f"{rurl}/api/generate",
            {"model": role, "prompt": "", "stream": False},
            timeout=180.0,
        )
        return role, backend, model

    for role in roles:
        print(f"Preloading '{role}'...", flush=True)

    failures = 0
    if len(roles) == 1:
        try:
            role, backend, model = _warm_one(roles[0])
            print(f"  OK -> {backend}:{model} warm in memory.")
        except Exception as exc:
            failures += 1
            print(f"  ERROR on {roles[0]}: {exc}")
        if failures:
            sys.exit(1)
        return

    with ThreadPoolExecutor(max_workers=len(roles)) as pool:
        futs = {pool.submit(_warm_one, role): role for role in roles}
        for fut in as_completed(futs):
            role = futs[fut]
            try:
                _, backend, model = fut.result()
                print(f"  [{role}] OK -> {backend}:{model} warm in memory.", flush=True)
            except Exception as exc:
                failures += 1
                print(f"  [{role}] ERROR: {exc}", flush=True)
    if failures:
        sys.exit(1)


def _is_known_target(cfg, token):
    if not token:
        return False
    if token in cfg.get("roles", {}) or token in cfg.get("pools", {}):
        return True
    if "/" in token:
        prefix, model = token.split("/", 1)
        if prefix in cfg.get("backends", {}) and model.strip():
            return True
    return False


def _pick_default_ask_target(cfg):
    pools = cfg.get("pools", {})
    roles = cfg.get("roles", {})
    for candidate in ("auto", "auto-agent", "chat-general", "auto-code", "code-fast"):
        if candidate in pools or candidate in roles:
            return candidate
    if pools:
        return next(iter(pools))
    if roles:
        return next(iter(roles))
    return "code-fast"


def _pick_delegate_target(cfg, preferred):
    pools = cfg.get("pools", {})
    roles = cfg.get("roles", {})
    for candidate in preferred:
        if candidate in pools or candidate in roles:
            return candidate
    return _pick_default_ask_target(cfg)


def resolve_ask_args(cfg, tokens, has_stdin=False):
    """Resolve optional leading role/pool/<node>/<model> in `llm-stack ask [target] <prompt...>`."""
    if not tokens:
        return _pick_default_ask_target(cfg), ""
    if len(tokens) >= 2 and _is_known_target(cfg, tokens[0]):
        return tokens[0], " ".join(tokens[1:])
    if len(tokens) == 1 and has_stdin and _is_known_target(cfg, tokens[0]):
        return tokens[0], ""
    return _pick_default_ask_target(cfg), " ".join(tokens)


def cmd_ask(role_or_tokens, prompt_parts=None):
    cfg = load_config()
    stdin_txt = ""
    if not sys.stdin.isatty():
        try:
            stdin_txt = sys.stdin.read().strip()
        except Exception:
            stdin_txt = ""

    if prompt_parts is None:
        tokens = list(role_or_tokens) if isinstance(role_or_tokens, (list, tuple)) else [str(role_or_tokens)]
        role, prompt = resolve_ask_args(cfg, tokens, has_stdin=bool(stdin_txt))
    else:
        role = role_or_tokens
        prompt = " ".join(prompt_parts)

    if stdin_txt:
        full_prompt = f"{prompt}\n\n```\n{stdin_txt}\n```" if prompt else stdin_txt
    else:
        full_prompt = prompt

    if not full_prompt.strip():
        print("Usage: llm-stack ask [role|pool] <prompt...>  (or pipe stdin)")
        sys.exit(1)

    if not router_is_up(router_url(cfg)) and not ensure_router_running(cfg):
        print("Error: could not start llm-stack router.")
        sys.exit(1)

    try:
        stream_chat(cfg, role, [{"role": "user", "content": full_prompt}])
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_delegate(task_parts):
    cfg = load_config()
    if not router_is_up(router_url(cfg)) and not ensure_router_running(cfg):
        print("Error: could not start llm-stack router.")
        sys.exit(1)
    task = " ".join(task_parts)
    arch_target = _pick_delegate_target(cfg, ("auto-architect", "architect-14b", "auto", "auto-agent"))
    code_target = _pick_delegate_target(cfg, ("auto-code", "code-fast", "auto", "chat-general"))
    try:
        print(f"=== STAGE 1: Architect Sub-Agent ({arch_target}) ===")
        plan = stream_chat(
            cfg,
            arch_target,
            [
                {
                    "role": "system",
                    "content": "You are a concise software architect. Produce a short technical plan (max 5 bullet points) and key edge cases to handle, without writing full code.",
                },
                {"role": "user", "content": task},
            ],
        )
        if not plan.strip():
            raise RuntimeError(f"Stage 1 ({arch_target}) returned an empty plan; aborting Stage 2.")
        print(f"\n=== STAGE 2: Fast Coding Agent ({code_target}) ===")
        stream_chat(
            cfg,
            code_target,
            [
                {
                    "role": "system",
                    "content": "You are an expert developer. Implement the task cleanly following the provided architecture plan.",
                },
                {
                    "role": "user",
                    "content": f"Task:\n{task}\n\nApproved architecture plan:\n{plan}\n\nWrite the complete, clean implementation.",
                },
            ],
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

