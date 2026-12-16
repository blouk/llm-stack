"""Reviewer discovery across online backends with Zero-Swap warm-VRAM awareness."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

from ..core import get_backend_engine, http_get_json, is_enabled, normalize_model_name
from ..model_catalog import parse_param_size_b

REVIEW_LENSES = [
    (
        "Bugs & edge cases",
        "logic bugs, edge cases, error handling, resource or process leaks",
    ),
    (
        "Security & architecture",
        "security vulnerabilities, input validation, networking, concurrency/race conditions, and design quality",
    ),
    (
        "Performance & reliability",
        "bottlenecks, timeouts, streaming/memory behavior, and fault resilience",
    ),
    (
        "Maintainability & portability",
        "readability, Linux/WSL portability, configuration handling, and technical debt",
    ),
]


def _rev_attr(name, default):
    mod = sys.modules.get("llm_stack.review")
    return getattr(mod, name, default) if mod is not None else default


def _model_review_score(model_name, role_name="", deep=False, is_warm=False, vram_constrained=False):
    text = f"{role_name} {model_name}".lower()
    size = parse_param_size_b(model_name=text, default=7.0)
    if not deep:
        # Favor models that stay fast in VRAM (7B-9B sweet spot); penalize cold CPU-offload 14B+ unless --deep
        score = (6.0 - (size - 10.0) * 0.2) if size > 10.0 else size
    else:
        score = size
    if "coder" in text or "code" in text:
        score += 3.0
    if "16k" in text:
        score += 1.0
    if deep and "architect" in text:
        score += 2.0
    if "uncensored" in text:
        score -= 2.0
    if "embed" in text:
        score -= 100.0
    # Zero-Swap awareness: on VRAM-constrained GPUs in standard mode, prefer an already-warm capable model
    # (>=6.5B) over evicting OpenCode's active model for a 20-30s cold reload.
    if is_warm and vram_constrained and not deep and size >= 6.5 and "embed" not in text and "uncensored" not in text:
        score += 4.5
    return score


def _probe_online_backends(cfg):
    backends = cfg.get("backends", {})
    online = {}
    get_fn = _rev_attr("http_get_json", http_get_json)

    def _probe(name, binfo):
        burl = (binfo.get("url") or "").rstrip("/")
        if not burl:
            return name, None
        if get_backend_engine(binfo) == "llama.cpp":
            v1 = get_fn(f"{burl}/v1/models", timeout=2.0)
            if isinstance(v1, dict) and isinstance(v1.get("data"), list):
                return name, {"models": [{"name": m["id"]} for m in v1["data"] if isinstance(m, dict) and m.get("id")]}
            return name, None
        return name, get_fn(f"{burl}/api/tags", timeout=2.0)

    enabled_items = [(n, b) for n, b in backends.items() if is_enabled(b)]
    if not enabled_items:
        return online

    with ThreadPoolExecutor(max_workers=len(enabled_items)) as pool:
        futs = [pool.submit(_probe, n, b) for n, b in enabled_items]
        for fut in as_completed(futs):
            try:
                name, tags = fut.result()
            except Exception:
                continue
            if isinstance(tags, dict):
                raw_models = tags.get("models")
                online[name] = [
                    m["name"]
                    for m in (raw_models if isinstance(raw_models, list) else [])
                    if isinstance(m, dict) and m.get("name")
                ]
            else:
                print(f"[skip] Node '{name}' offline (ignored)")
    return online


def _probe_warm_vram_models(cfg, online_names):
    """Query `/api/ps` across online backends in parallel to detect resident VRAM models."""
    backends = cfg.get("backends", {})
    targets = [(n, backends[n]) for n in online_names if n in backends and backends[n].get("url")]
    warm = {}
    if not targets:
        return warm
    get_fn = _rev_attr("http_get_json", http_get_json)

    def _probe_ps(name, binfo):
        burl = binfo["url"].rstrip("/")
        if get_backend_engine(binfo) == "llama.cpp":
            v1 = get_fn(f"{burl}/v1/models", timeout=1.0)
            names = {
                normalize_model_name(m.get("id", ""))
                for m in ((v1 or {}).get("data") or [])
                if isinstance(m, dict) and m.get("id")
            }
            return name, names
        ps = get_fn(f"{burl}/api/ps", timeout=1.0)
        names = {normalize_model_name(m.get("name", "")) for m in (ps or {}).get("models", []) if m.get("name")}
        return name, names

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futs = [pool.submit(_probe_ps, n, b) for n, b in targets]
        for fut in as_completed(futs):
            try:
                name, names = fut.result()
                warm[name] = names
            except Exception:
                pass
    return warm


def _discover_reviewers(cfg, explicit_roles=None, deep=False):
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})
    probe_online_fn = _rev_attr("_probe_online_backends", _probe_online_backends)
    online = probe_online_fn(cfg)
    reviewers = []

    if explicit_roles:
        for req in explicit_roles:
            if req in roles:
                rinfo = roles[req]
                bname, model = rinfo["backend"], rinfo["model"]
                ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": ctx})
                else:
                    print(f"[skip] Role '{req}' skipped (node '{bname}' offline or disabled)")
            elif "/" in req:
                bname, model = req.split("/", 1)
                if bname in online:
                    reviewers.append({"node": bname, "target": req, "model": model, "ctx": 8192})
                else:
                    print(f"[skip] Target '{req}' skipped (node '{bname}' offline or disabled)")
            else:
                print(f"[skip] Unknown role '{req}'")
        return reviewers

    # Avoid unintended live `/api/ps` network calls in unit tests that mocked `_probe_online_backends`
    warm_fn = _rev_attr("_probe_warm_vram_models", _probe_warm_vram_models)
    if probe_online_fn is _probe_online_backends or warm_fn is not _probe_warm_vram_models:
        warm_by_node = warm_fn(cfg, list(online.keys()))
    else:
        warm_by_node = {}

    auto_targets = set(((cfg.get("pools") or {}).get("auto") or {}).get("targets") or [])
    for bname, binfo in backends.items():
        if bname not in online:
            continue
        installed = online[bname]
        if not installed:
            print(f"[skip] Node '{bname}' online but has no installed models")
            continue
        installed_norm = {normalize_model_name(m) for m in installed}
        warm_norm = warm_by_node.get(bname) or set()
        vram_constrained = binfo.get("vram_constrained", True) is not False

        pref_role = binfo.get("review_role")
        if pref_role and pref_role in roles and roles[pref_role]["backend"] == bname:
            rinfo = roles[pref_role]
            if rinfo.get("model") in installed or normalize_model_name(rinfo.get("model", "")) in installed_norm:
                ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
                reviewers.append({"node": bname, "target": pref_role, "model": rinfo["model"], "ctx": ctx})
                continue

        node_roles = [
            (rname, rinfo)
            for rname, rinfo in roles.items()
            if rinfo.get("backend") == bname
            and (rinfo.get("model") in installed or normalize_model_name(rinfo.get("model", "")) in installed_norm)
        ]
        if node_roles:
            def _role_rank(item):
                rname, rinfo = item
                is_warm = normalize_model_name(rinfo.get("model", "")) in warm_norm
                score = _model_review_score(
                    rinfo["model"],
                    rname,
                    deep=deep,
                    is_warm=is_warm,
                    vram_constrained=vram_constrained,
                )
                if rname in auto_targets:
                    score += 0.2
                elif rinfo.get("tier"):
                    score += 0.1
                return score

            best_rname, best_rinfo = max(node_roles, key=_role_rank)
            ctx = int(best_rinfo.get("options", {}).get("num_ctx", 8192))
            reviewers.append({"node": bname, "target": best_rname, "model": best_rinfo["model"], "ctx": ctx})
            continue

        best_model = max(
            installed,
            key=lambda m: _model_review_score(
                m,
                deep=deep,
                is_warm=(normalize_model_name(m) in warm_norm),
                vram_constrained=vram_constrained,
            ),
        )
        reviewers.append({"node": bname, "target": f"{bname}/{best_model}", "model": best_model, "ctx": 8192})

    return reviewers
