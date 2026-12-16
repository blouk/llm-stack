"""Autonomous hardware-aware LLM discovery, safe pull, smoke-test gate, and promotion engine."""

import http.client
import json
import os
import re
import subprocess
import sys
import time
import types
import urllib.parse
import urllib.request

from .autoconfig import build_recommended_config
from .core import (
    LOG_DIR,
    RUN_DIR,
    STACK_DIR,
    atomic_write_text,
    base_model_key,
    ensure_dirs,
    http_get_json,
    http_post_json,
    is_enabled,
    load_config,
    normalize_model_name,
    read_pidfile_alive,
    rotate_log_if_needed,
    split_model_tag,
)
from .model_catalog import (
    infer_has_tools,
    is_moe_model,
    is_reasoner_model,
    parse_param_size_b,
    parse_quant_quality,
)
from .probe import probe_cluster, probe_node_disk_free_gb, recommend_options

VALID_AUTO_UPGRADE_MODES = ("off", "notify", "auto")
DEFAULT_UPGRADE_INTERVAL_HOURS = 24.0
DEFAULT_MIN_FREE_DISK_GB = 15.0
FAILED_CANDIDATE_COOLDOWN_S = 7 * 24 * 3600
UPGRADE_STATE_FILE = os.path.join(RUN_DIR, "upgrade-state.json")
UPGRADE_PID_FILE = "upgrade.pid"
MIN_UPGRADE_SCORE_DELTA = 2.0

_TRUSTED_FAMILY_RE = re.compile(
    r"^(qwen\d+(?:\.\d+)?(?:-coder|-vl)?|glm-?\d+(?:\.\d+)?(?:-flash)?|devstral|codestral|"
    r"deepseek-v\d+|llama\d+(?:\.\d+)?|gemma\d+(?:\.\d+)?|mistral|ministral)$",
    re.IGNORECASE,
)

# Curated baseline of high-reliability Q4_K_M tool-capable models across hardware tiers.
# Live discovery augments this list automatically when newer generations ship on ollama.com.
CURATED_UPGRADE_CATALOG = [
    # 8 GB+ VRAM agent / coder sweet spot (100% VRAM @ 16k ctx; Qwen3.5 & Qwen3-VL add native vision)
    {"name": "qwen3.5:9b", "params_b": 9.0, "size_gb": 5.8, "is_coder": False, "is_moe": False, "has_tools": True, "has_vision": True, "tiers": ("agent", "coder")},
    {"name": "qwen3-vl:8b", "params_b": 8.2, "size_gb": 5.3, "is_coder": False, "is_moe": False, "has_tools": True, "has_vision": True, "tiers": ("agent",)},
    {"name": "qwen3:8b", "params_b": 8.2, "size_gb": 5.2, "is_coder": False, "is_moe": False, "has_tools": True, "tiers": ("agent", "coder")},
    {"name": "qwen2.5-coder:7b", "params_b": 7.6, "size_gb": 4.7, "is_coder": True, "is_moe": False, "has_tools": True, "tiers": ("coder", "agent")},
    # 4-6 GB VRAM fast / lightweight tier
    {"name": "qwen3.5:4b", "params_b": 4.0, "size_gb": 2.7, "is_coder": False, "is_moe": False, "has_tools": True, "has_vision": True, "tiers": ("fast",)},
    {"name": "qwen3:4b", "params_b": 4.0, "size_gb": 2.6, "is_coder": False, "is_moe": False, "has_tools": True, "tiers": ("fast",)},
    # 14-16 GB VRAM dense tier
    {"name": "qwen3:14b", "params_b": 14.8, "size_gb": 9.3, "is_coder": False, "is_moe": False, "has_tools": True, "tiers": ("agent", "deep")},
    {"name": "qwen2.5-coder:14b", "params_b": 14.8, "size_gb": 9.0, "is_coder": True, "is_moe": False, "has_tools": True, "tiers": ("deep", "coder")},
    # 24-32 GB RAM / MoE deep tier (fast active-param decode on RAM/APU)
    {"name": "qwen3-coder:30b", "params_b": 30.5, "size_gb": 18.6, "is_coder": True, "is_moe": True, "has_tools": True, "tiers": ("deep",)},
    {"name": "gemma4:26b", "params_b": 26.0, "size_gb": 18.0, "is_coder": False, "is_moe": True, "has_tools": True, "has_vision": True, "tiers": ("deep",)},
    {"name": "qwen3:30b-a3b", "params_b": 30.5, "size_gb": 18.6, "is_coder": False, "is_moe": True, "has_tools": True, "tiers": ("deep",)},
    {"name": "glm-4.7-flash:latest", "params_b": 30.0, "size_gb": 19.0, "is_coder": False, "is_moe": True, "has_tools": True, "tiers": ("deep",)},
    {"name": "devstral:24b", "params_b": 24.0, "size_gb": 14.3, "is_coder": True, "is_moe": False, "has_tools": True, "tiers": ("deep",)},
]


def get_auto_upgrade_mode(cfg):
    mode = str((cfg or {}).get("auto_upgrade", "notify")).strip().lower()
    return mode if mode in VALID_AUTO_UPGRADE_MODES else "notify"


def family_generation_score(model_name):
    """Assign a monotonic generational quality score to known coding/agent model families."""
    low = (model_name or "").lower()
    repo, _ = split_model_tag(low)
    repo = repo.split("/")[-1]

    m_qwen = re.match(r"^qwen(\d+(?:\.\d+)?)", repo)
    if m_qwen:
        ver = float(m_qwen.group(1))
        coder_bonus = 2.0 if "coder" in repo else 0.0
        return ver * 10.0 + coder_bonus

    m_glm = re.match(r"^glm-?(\d+(?:\.\d+)?)", repo)
    if m_glm:
        ver = float(m_glm.group(1))
        return 10.0 + ver * 5.5

    if "devstral" in repo:
        m_v = re.search(r"(\d+(?:\.\d+)?)", repo)
        return 32.0 + (float(m_v.group(1)) if m_v else 0.0)
    if "codestral" in repo:
        return 26.0

    m_ds = re.match(r"^deepseek-v(\d+(?:\.\d+)?)", repo)
    if m_ds:
        return 20.0 + float(m_ds.group(1)) * 5.0

    m_llama = re.match(r"^llama(\d+(?:\.\d+)?)", repo)
    if m_llama:
        return float(m_llama.group(1)) * 8.0

    m_gemma = re.match(r"^gemma(\d+(?:\.\d+)?)", repo)
    if m_gemma:
        return float(m_gemma.group(1)) * 8.0

    if "ministral" in repo or "mistral" in repo:
        return 22.0
    return 15.0


def model_power_score(model_info, hw, target_tier):
    """
    Score how strong and well-suited a model is for a node's target tier.
    Combines family generation, quantization fidelity, coder/MoE fit, and effective size.
    """
    name = model_info.get("name", "")
    params_b = float(model_info.get("params_b") or parse_param_size_b(model_name=name, default=7.0))
    size_gb = float(model_info.get("size_gb") or 0.0)
    q_qual = int(model_info.get("quant_quality", parse_quant_quality(model_info.get("quant", ""), name)))
    is_coder = bool(model_info.get("is_coder", "coder" in name.lower() or "code" in name.lower()))
    is_moe = bool(model_info.get("is_moe", is_moe_model(name)))
    has_tools = bool(model_info.get("has_tools", infer_has_tools(None, name)))
    vram = float((hw or {}).get("vram_gb", 0.0))

    if not has_tools or is_reasoner_model(name) or "uncensored" in name.lower() or "embed" in name.lower():
        return -100.0

    score = family_generation_score(name)
    # Strongly reward Q4_K_M+ over degraded sub-4-bit quants (IQ2/IQ3_XXS/Q2_K)
    if q_qual >= 2:
        score += 12.0
    elif q_qual == 1:
        score += 2.0
    else:
        score -= 18.0

    if target_tier == "coder":
        if is_coder:
            score += 5.0
        score += min(params_b, 10.0) * 0.4
    elif target_tier == "agent":
        score += min(params_b, 14.0) * 0.35
        if is_coder:
            score += 1.0
    elif target_tier == "deep":
        score += min(params_b, 35.0) * 0.25
        if is_coder:
            score += 3.0
        cpu_split = vram < 14.0 and (size_gb == 0.0 or size_gb > max(0.0, vram - 1.5))
        if cpu_split:
            score += 6.0 if is_moe else -3.0
    elif target_tier == "fast":
        score += max(0.0, 5.0 - abs(params_b - 4.0))

    return round(score, 2)


def model_fits_hardware(hw, size_gb, target_tier, is_moe=False):
    """Return True if a model of size_gb fits safely in the node's VRAM/RAM budget for target_tier."""
    vram = float((hw or {}).get("vram_gb", 0.0))
    ram = float((hw or {}).get("ram_gb", 0.0))
    size_gb = float(size_gb or 0.0)
    if size_gb <= 0.0:
        return False

    if target_tier in ("agent", "coder", "fast"):
        if vram >= 15.0:
            return size_gb <= (vram - 3.0)
        if vram >= 7.5:
            # 8 GB VRAM (e.g. RTX 3060 Ti): keep >= 1.8 GB headroom for 16k q8_0 KV cache + CUDA buffers
            return size_gb <= (vram - 1.8)
        if vram >= 5.0:
            # 6 GB VRAM (e.g. RX 5600 XT): keep >= 0.9 GB headroom for 8k q8_0 KV cache + Vulkan buffers
            return size_gb <= (vram - 0.9)
        return ram >= 12.0 and size_gb <= (ram * 0.45)

    if target_tier == "deep":
        if vram >= 14.0 and size_gb <= (vram - 2.5):
            return True
        if ram >= 24.0:
            # Keep >= 8 GB RAM headroom for OS + 16k KV cache; on unified RAM prefer MoE models for usable tok/s
            if vram < 14.0 and not is_moe and size_gb > 12.0:
                return False
            return size_gb <= (ram - 8.0)
        return False

    return False


def _http_get_text(url, timeout=4.0, headers=None):
    req_headers = {"User-Agent": "llm-stack/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_registry_manifest_info(model_tag, timeout=4.0):
    """
    Query Ollama's official OCI registry manifest to obtain exact model download size (GB) and model digest.
    Returns dict {'size_gb': float, 'digest': str} or None on network/registry failure.
    """
    repo, tag = split_model_tag(model_tag.strip())
    if not repo or "/" in repo:
        return None
    tag = tag or "latest"
    url = f"https://registry.ollama.ai/v2/library/{urllib.parse.quote(repo)}/manifests/{urllib.parse.quote(tag)}"
    try:
        raw = _http_get_text(
            url,
            timeout=timeout,
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        )
        manifest = json.loads(raw)
        layers = manifest.get("layers") or []
        total_bytes = sum(int(l.get("size", 0) or 0) for l in layers if isinstance(l, dict))
        model_digest = ""
        for layer in layers:
            if isinstance(layer, dict) and "image.model" in str(layer.get("mediaType", "")):
                model_digest = str(layer.get("digest", ""))
                break
        if not model_digest and isinstance(manifest.get("config"), dict):
            model_digest = str(manifest["config"].get("digest", ""))
        if total_bytes > 0:
            return {"size_gb": round(total_bytes / (1024 ** 3), 2), "digest": model_digest}
    except Exception:
        return None
    return None


def _parse_size_text_gb(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB)\b", text or "", re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return round(val / 1024.0, 2) if m.group(2).upper() == "MB" else round(val, 2)


def _infer_tiers_for_candidate(params_b, is_coder, is_moe):
    if params_b <= 4.5:
        return ("fast",)
    if params_b >= 13.0:
        return ("deep", "coder") if (is_coder and params_b <= 16.0) else ("deep",)
    if is_coder:
        return ("coder", "agent")
    return ("agent", "coder")


def discover_live_ollama_candidates(timeout=4.0, max_repos=8):
    """
    Query ollama.com for newest tool-capable models in trusted families and parse their standard tags/sizes.
    Returns a list of candidate dicts (empty list if offline or blocked — always graceful).
    """
    discovered_repos = []
    seen_repos = set()
    for url in (
        "https://ollama.com/search?c=tools&o=newest",
        "https://ollama.com/search?c=tools&o=popular",
    ):
        try:
            html = _http_get_text(url, timeout=timeout)
        except Exception:
            continue
        for m in re.finditer(r'href="/library/([a-z0-9][a-z0-9._-]{1,40})"', html, re.IGNORECASE):
            slug = m.group(1).lower()
            if slug in seen_repos or not _TRUSTED_FAMILY_RE.match(slug):
                continue
            seen_repos.add(slug)
            discovered_repos.append(slug)

    # Prioritize newest generations first to bound HTTP calls
    discovered_repos.sort(key=family_generation_score, reverse=True)
    candidates = []
    seen_tags = set()
    for repo in discovered_repos[:max_repos]:
        try:
            tags_html = _http_get_text(f"https://ollama.com/library/{repo}/tags", timeout=timeout)
        except Exception:
            continue
        # Match tag references like /library/qwen3:8b followed shortly by size like 5.2GB
        pattern = re.compile(
            rf'href="/library/{re.escape(repo)}:([a-z0-9][a-z0-9._-]{{0,32}})"[\s\S]{{0,500}}?(\d+(?:\.\d+)?\s*(?:GB|MB))',
            re.IGNORECASE,
        )
        for tm in pattern.finditer(tags_html):
            tag = tm.group(1).lower()
            full_name = f"{repo}:{tag}"
            if full_name in seen_tags:
                continue
            # Keep clean default/standard tags (skip fp16, q2/q3/iq2/iq3, text-base, cloud)
            if any(bad in tag for bad in ("fp16", "bf16", "f16", "base", "cloud", "vision", "vl", "embed")):
                continue
            if parse_quant_quality("", tag) < 2:
                continue
            # Prefer clean parameter tags (e.g. 4b, 7b, 8b, 9b, 14b, 24b, 30b, 30b-a3b, latest)
            if not (tag == "latest" or re.fullmatch(r"\d+(?:\.\d+)?b(?:-a\d+(?:\.\d+)?b)?(?:-q4_k_m)?", tag)):
                continue
            size_gb = _parse_size_text_gb(tm.group(2))
            if not size_gb or size_gb < 1.0:
                continue
            params_b = parse_param_size_b(model_name=full_name, default=7.0)
            is_coder = "coder" in repo or "code" in repo or "devstral" in repo
            is_moe = is_moe_model(full_name)
            seen_tags.add(full_name)
            candidates.append(
                {
                    "name": full_name,
                    "params_b": params_b,
                    "size_gb": size_gb,
                    "is_coder": is_coder,
                    "is_moe": is_moe,
                    "has_tools": True,
                    "quant_quality": 2,
                    "tiers": _infer_tiers_for_candidate(params_b, is_coder, is_moe),
                    "source": "ollama.com",
                }
            )
    return candidates


def build_candidate_catalog(live=True, timeout=4.0):
    """Merge curated baseline models with live-discovered ollama.com tool-capable models."""
    by_key = {}
    for entry in CURATED_UPGRADE_CATALOG:
        item = dict(entry)
        item.setdefault("quant_quality", 2)
        item.setdefault("source", "curated")
        by_key[base_model_key(item["name"])] = item
    if live:
        for item in discover_live_ollama_candidates(timeout=timeout):
            k = base_model_key(item["name"])
            if k not in by_key:
                by_key[k] = item
            else:
                # Refresh real size from live listing if available
                by_key[k]["size_gb"] = item["size_gb"]
    return list(by_key.values())


def load_upgrade_state(path=None):
    path = path or UPGRADE_STATE_FILE
    if not os.path.exists(path):
        return {"last_check_ts": 0.0, "failed": {}, "pending": [], "history": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data.setdefault("last_check_ts", 0.0)
            data.setdefault("failed", {})
            data.setdefault("pending", [])
            data.setdefault("history", [])
            return data
    except Exception:
        pass
    return {"last_check_ts": 0.0, "failed": {}, "pending": [], "history": []}


def save_upgrade_state(state_data, path=None):
    path = path or UPGRADE_STATE_FILE
    ensure_dirs()
    atomic_write_text(path, json.dumps(state_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _infer_node_target_tier(cfg, bname, node_reports, recommended_roles):
    for rinfo in recommended_roles.values():
        if rinfo.get("backend") == bname and rinfo.get("tier"):
            return rinfo["tier"]
    hw = (node_reports.get(bname) or {}).get("hw") or {}
    vram = float(hw.get("vram_gb", 0.0))
    ram = float(hw.get("ram_gb", 0.0))
    if bname == cfg.get("default_backend", "local"):
        return "agent"
    if ram >= 24.0 and vram < 3.0:
        return "deep"
    if vram >= 5.0:
        return "coder"
    return "fast"


def plan_node_upgrades(
    cfg,
    node_reports,
    catalog,
    disk_free_by_node=None,
    state_data=None,
    min_free_disk_gb=DEFAULT_MIN_FREE_DISK_GB,
    now_ts=None,
):
    """
    Compute hardware-safe, strictly stronger model upgrade recommendations per online node.
    Returns list of upgrade plan dicts sorted by score improvement.
    """
    now = time.time() if now_ts is None else float(now_ts)
    failed_map = (state_data or {}).get("failed") or {}
    disk_map = disk_free_by_node or {}
    rec_roles, _, _, _ = build_recommended_config(cfg, node_reports, zero_swap=True)
    plans = []

    for bname, rep in node_reports.items():
        hw = rep.get("hw") or {}
        installed = rep.get("models") or []
        target_tier = _infer_node_target_tier(cfg, bname, node_reports, rec_roles)
        installed_keys = {base_model_key(m["name"]) for m in installed if m.get("name")}

        # Find best currently installed model eligible for this node's target tier
        cur_best_model = None
        cur_best_score = -999.0
        for m in installed:
            if m.get("is_uncensored") or m.get("is_reasoner"):
                continue
            if target_tier == "deep" and float(m.get("params_b", 0.0)) < 13.0:
                continue
            if target_tier in ("agent", "coder") and float(m.get("params_b", 0.0)) > 14.9 and float(hw.get("vram_gb", 0.0)) < 14.0:
                continue
            sc = model_power_score(m, hw, target_tier)
            if sc > cur_best_score:
                cur_best_score = sc
                cur_best_model = m

        disk_free = disk_map.get(bname)
        best_cand = None
        best_cand_score = -999.0
        for cand in catalog:
            cname = cand["name"]
            if base_model_key(cname) in installed_keys:
                continue
            tiers = cand.get("tiers") or ()
            if target_tier not in tiers:
                continue
            fail_key = f"{bname}:{base_model_key(cname)}"
            fail_ts = float(failed_map.get(fail_key, 0.0) or 0.0)
            if fail_ts and (now - fail_ts) < FAILED_CANDIDATE_COOLDOWN_S:
                continue
            size_gb = float(cand.get("size_gb") or 0.0)
            if not model_fits_hardware(hw, size_gb, target_tier, is_moe=bool(cand.get("is_moe"))):
                continue
            if disk_free is not None and (disk_free - size_gb) < float(min_free_disk_gb):
                continue
            sc = model_power_score(cand, hw, target_tier)
            if cur_best_model is not None and sc <= (cur_best_score + MIN_UPGRADE_SCORE_DELTA):
                continue
            if sc > best_cand_score:
                best_cand_score = sc
                best_cand = cand

        if best_cand is not None:
            plans.append(
                {
                    "node": bname,
                    "tier": target_tier,
                    "current_model": cur_best_model["name"] if cur_best_model else None,
                    "current_score": round(cur_best_score, 1) if cur_best_model else None,
                    "candidate": best_cand["name"],
                    "candidate_score": round(best_cand_score, 1),
                    "size_gb": float(best_cand["size_gb"]),
                    "disk_free_gb": disk_free,
                    "hw": hw,
                    "source": best_cand.get("source", "curated"),
                }
            )
    plans.sort(key=lambda p: (p["candidate_score"] - (p["current_score"] or 0.0)), reverse=True)
    return plans


def _delete_ollama_model(burl, model_name, timeout=15.0):
    """Best-effort rollback/prune via Ollama DELETE /api/delete."""
    parsed = urllib.parse.urlparse(burl)
    host = parsed.hostname or "127.0.0.1"
    is_https = parsed.scheme == "https"
    port = parsed.port or (443 if is_https else 80)
    conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        payload = json.dumps({"name": model_name}).encode("utf-8")
        conn.request("DELETE", "/api/delete", body=payload, headers={"Content-Type": "application/json", "Content-Length": str(len(payload))})
        resp = conn.getresponse()
        resp.read()
        return 200 <= resp.status < 300
    except Exception:
        return False
    finally:
        conn.close()


def smoke_test_model(burl, model_name, hw, target_tier, post_fn=None, get_fn=None):
    """
    Verify a newly pulled model BEFORE promoting it into config.json:
      1. /api/show confirms tool-calling support (for agent/coder/deep) and Q4+ quantization.
      2. Live /api/chat with a tool schema confirms valid inference + measures tok/s.
      3. /api/ps confirms >= 85% GPU VRAM residency for VRAM-resident tiers on discrete GPUs.
    Returns (ok: bool, report: dict).
    """
    post_json = post_fn or http_post_json
    get_json = get_fn or http_get_json
    base = burl.rstrip("/")

    try:
        show, _, _ = post_json(f"{base}/api/show", {"name": model_name}, timeout=10.0)
    except Exception as exc:
        return False, {"error": f"/api/show failed: {exc}"}

    details = (show or {}).get("details") or {}
    caps = (show or {}).get("capabilities") or []
    quant = details.get("quantization_level", "")
    if parse_quant_quality(quant, model_name) < 2:
        return False, {"error": f"sub-4-bit quantization rejected ({quant or model_name})"}

    has_tools = infer_has_tools(caps, model_name, details.get("family", ""), default_optimistic=False)
    if target_tier in ("agent", "coder", "deep") and not has_tools:
        return False, {"error": "model does not advertise tool-calling support"}

    rec_opts = recommend_options(hw or {}, {"size_gb": 4.5})
    chat_payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Call the ping tool or reply with OK."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Connectivity health check",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "options": {"num_predict": 48, "temperature": 0.0, "num_ctx": rec_opts.get("num_ctx", 8192)},
        "think": False,
        "stream": False,
    }
    t0 = time.monotonic()
    try:
        body, _, _ = post_json(f"{base}/api/chat", chat_payload, timeout=180.0)
    except Exception as exc:
        return False, {"error": f"tool-calling smoke test failed: {exc}"}
    wall = max(0.05, time.monotonic() - t0)

    msg = (body or {}).get("message") or {}
    has_reply = bool((msg.get("content") or "").strip() or msg.get("tool_calls"))
    if not has_reply:
        return False, {"error": "empty assistant response during smoke test"}

    eval_c = int((body or {}).get("eval_count") or 0)
    eval_ns = int((body or {}).get("eval_duration") or 0)
    tps = round((eval_c / (eval_ns / 1e9)) if eval_ns else (eval_c / wall), 1)

    gpu_pct = None
    vram = float((hw or {}).get("vram_gb", 0.0))
    ps = get_json(f"{base}/api/ps", timeout=3.0)
    norm_target = normalize_model_name(model_name)
    for m in ((ps or {}).get("models") or []):
        if isinstance(m, dict) and normalize_model_name(m.get("name", "")) == norm_target:
            tot = float(m.get("size") or 0)
            sv = float(m.get("size_vram") or 0)
            if tot > 0:
                gpu_pct = round(sv / tot * 100.0, 1)
            break

    # Reject VRAM spill on discrete-GPU resident tiers (agent/coder/fast)
    if target_tier in ("agent", "coder", "fast") and vram >= 5.0 and gpu_pct is not None and gpu_pct < 85.0:
        return False, {"error": f"VRAM spill detected ({gpu_pct:.0f}% GPU < 85% required)", "gpu_pct": gpu_pct, "tps": tps}

    return True, {"tps": tps, "gpu_pct": gpu_pct, "tools_ok": True}


def install_and_verify_upgrade(cfg, plan, rollback_on_fail=True, post_fn=None, get_fn=None, delete_fn=None):
    """Pull a planned candidate model on its target node and run the smoke-test gate."""
    post_json = post_fn or http_post_json
    del_model = delete_fn or _delete_ollama_model
    bname = plan["node"]
    burl = ((cfg.get("backends") or {}).get(bname) or {}).get("url", "").rstrip("/")
    if not burl:
        return False, {"error": f"Backend '{bname}' has no URL"}

    model_name = plan["candidate"]
    print(f"[upgrade] Pulling {model_name} (~{plan['size_gb']:.1f} GB) on '{bname}'...", flush=True)
    try:
        pull_resp, _, _ = post_json(f"{burl}/api/pull", {"name": model_name, "stream": False}, timeout=1800.0)
        if isinstance(pull_resp, dict) and pull_resp.get("error"):
            raise RuntimeError(pull_resp["error"])
    except Exception as exc:
        return False, {"error": f"pull failed: {exc}"}

    print(f"[upgrade] Smoke-testing {model_name} on '{bname}' (tools + VRAM residency)...", flush=True)
    ok, report = smoke_test_model(burl, model_name, plan["hw"], plan["tier"], post_fn=post_json, get_fn=get_fn)
    if not ok:
        print(f"[upgrade] REJECTED {model_name} on '{bname}': {report.get('error')}", flush=True)
        if rollback_on_fail:
            if del_model(burl, model_name):
                print(f"[upgrade] Rolled back (deleted) {model_name} on '{bname}'.", flush=True)
        return False, report

    gpu_s = f", {report['gpu_pct']:.0f}% GPU" if report.get("gpu_pct") is not None else ""
    print(f"[upgrade] VERIFIED {model_name} on '{bname}' ({report['tps']:.1f} tok/s{gpu_s}, tools=OK)", flush=True)
    return True, report


def maybe_trigger_auto_upgrade(cfg, quiet=False):
    """
    Check TTL and trigger background auto-upgrade (or print cached upgrade notice) without blocking startup.
    Returns True if a background upgrade worker was launched.
    """
    mode = get_auto_upgrade_mode(cfg)
    if mode == "off":
        return False

    state = load_upgrade_state()
    interval_h = float(cfg.get("auto_upgrade_interval_hours", DEFAULT_UPGRADE_INTERVAL_HOURS))
    now = time.time()
    last_ts = float(state.get("last_check_ts", 0.0) or 0.0)
    pending = state.get("pending") or []

    if pending and not quiet:
        summary = ", ".join(f"{p['node']}: {p.get('current_model') or '-'} -> {p['candidate']}" for p in pending[:3])
        if mode == "notify":
            print(f"[upgrade] Stronger model(s) available: {summary} (run 'llm-stack upgrade')")

    if interval_h > 0 and (now - last_ts) < (interval_h * 3600.0):
        return False

    # Avoid spawning overlapping upgrade workers
    if read_pidfile_alive(UPGRADE_PID_FILE, expected_substr="cli.py") is not None:
        return False

    ensure_dirs()
    log_path = os.path.join(LOG_DIR, "upgrade.log")
    rotate_log_if_needed(log_path)
    cmd = [sys.executable, os.path.join(STACK_DIR, "cli.py"), "upgrade", "--background"]
    if mode == "auto":
        cmd.append("--yes")
    else:
        cmd.append("--check")
    try:
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, UPGRADE_PID_FILE), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if not quiet:
            action = "auto-upgrade" if mode == "auto" else "model update check"
            print(f"[upgrade] Running background {action} (log: logs/upgrade.log)")
        return True
    except OSError:
        return False


def cmd_upgrade(args):
    """Discover stronger hardware-fitted LLMs, optionally pull, smoke-test, promote, and sync OpenCode."""
    from .autoconfig import cmd_sync

    cfg = load_config()
    min_free = float(
        getattr(args, "min_free_gb", None)
        if getattr(args, "min_free_gb", None) is not None
        else cfg.get("auto_upgrade_min_free_gb", DEFAULT_MIN_FREE_DISK_GB)
    )
    target_node = getattr(args, "node", None)
    offline_only = getattr(args, "offline", False)
    check_only = getattr(args, "check", False)
    auto_yes = getattr(args, "yes", False)
    prune_old = getattr(args, "prune", False) or bool(cfg.get("auto_upgrade_prune", False))
    bg_mode = getattr(args, "background", False)

    if bg_mode:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n=== [{ts}] LLM-STACK BACKGROUND UPGRADE CHECK ===", flush=True)
    else:
        print("=== LLM-STACK AUTONOMOUS MODEL UPGRADE ===")

    reports = probe_cluster(cfg, bench=False)
    if target_node:
        reports = {k: v for k, v in reports.items() if k == target_node}
    if not reports:
        print("No online backends found. Start your stack with 'llm-stack start'.")
        return False

    disk_free = {}
    for bname in reports:
        binfo = (cfg.get("backends") or {}).get(bname) or {}
        disk_free[bname] = probe_node_disk_free_gb(binfo)

    catalog = build_candidate_catalog(live=not offline_only)
    state = load_upgrade_state()
    if getattr(args, "force", False):
        state["failed"] = {}

    plans = plan_node_upgrades(
        cfg,
        reports,
        catalog,
        disk_free_by_node=disk_free,
        state_data=state,
        min_free_disk_gb=min_free,
    )

    state["last_check_ts"] = time.time()
    state["pending"] = [
        {"node": p["node"], "current_model": p["current_model"], "candidate": p["candidate"], "size_gb": p["size_gb"]}
        for p in plans
    ]
    save_upgrade_state(state)

    if not plans:
        print("All online machines already have the strongest hardware-fitted models installed.")
        return True

    print(f"\nFound {len(plans)} recommended upgrade(s) (min free disk guard: {min_free:.0f} GB):")
    for p in plans:
        cur = p["current_model"] or "(none)"
        df_s = f" | free={p['disk_free_gb']:.1f} GB" if p["disk_free_gb"] is not None else ""
        print(
            f"  - {p['node']:12s} [{p['tier']:5s}] {cur:26s} -> {p['candidate']:24s} "
            f"(~{p['size_gb']:.1f} GB, score {p['current_score'] or 0:.1f}->{p['candidate_score']:.1f}{df_s})"
        )

    if check_only:
        print("\n[check] No models downloaded. Run 'llm-stack upgrade' (or '--yes') to install & smoke-test.")
        return True

    if not auto_yes:
        try:
            ans = input("\nPull, smoke-test (tools + VRAM), and promote these model(s)? [y/N] ").strip().lower()
        except EOFError:
            ans = "n"
        if ans not in ("y", "yes", "o", "oui"):
            print("Aborted.")
            return True

    promoted = []
    for plan in plans:
        ok, rep = install_and_verify_upgrade(cfg, plan, rollback_on_fail=True)
        if ok:
            promoted.append((plan, rep))
            state["history"].append(
                {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "node": plan["node"],
                    "from": plan["current_model"],
                    "to": plan["candidate"],
                    "tps": rep.get("tps"),
                    "gpu_pct": rep.get("gpu_pct"),
                }
            )
            state["history"] = state["history"][-30:]
        else:
            fail_key = f"{plan['node']}:{base_model_key(plan['candidate'])}"
            state["failed"][fail_key] = time.time()

    if promoted:
        state["pending"] = [
            p for p in state["pending"] if not any(pr["node"] == p["node"] and pr["candidate"] == p["candidate"] for pr, _ in promoted)
        ]
        save_upgrade_state(state)
        print("\n=== PROMOTING VERIFIED MODEL(S) & SYNCING CLUSTER ===")
        cmd_sync(
            types.SimpleNamespace(
                auto=True,
                replace=False,
                bench=False,
                multi_model=False,
                no_ctx=False,
                no_opencode=False,
                dry_run=False,
                no_reload=False,
            )
        )
        if prune_old:
            for plan, _ in promoted:
                old_m = plan.get("current_model")
                if old_m and base_model_key(old_m) != base_model_key(plan["candidate"]):
                    burl = ((cfg.get("backends") or {}).get(plan["node"]) or {}).get("url", "")
                    if burl and _delete_ollama_model(burl, old_m):
                        print(f"[upgrade] Pruned superseded model {plan['node']}:{old_m}")
    else:
        save_upgrade_state(state)
    return True
