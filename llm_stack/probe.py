"""SSH/local hardware probing, Ollama model inspection, and hardware-aware tuning recommendations."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import sys
import time

from .core import base_model_key, get_backend_engine, http_get_json, http_post_json, is_enabled
from .model_catalog import (
    infer_has_tools,
    infer_has_vision,
    is_moe_model,
    is_reasoner_model,
    parse_baked_num_ctx,
    parse_param_size_b,
    parse_quant_quality,
)

_HW_PROBE_SH = (
    'ram_kb=$(awk \'/^MemTotal:/ {print $2; exit}\' /proc/meminfo 2>/dev/null || echo 0); '
    'echo "RAM_KB=$ram_kb"; '
    'if command -v nvidia-smi >/dev/null 2>&1; then '
    '  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | while IFS= read -r nv; do '
    '    [ -n "$nv" ] && echo "NVIDIA=$nv"; '
    '  done; '
    'fi; '
    'for f in /sys/class/drm/card*/device/mem_info_vram_total; do '
    '  if [ -r "$f" ]; then '
    '    vb=$(cat "$f" 2>/dev/null || echo 0); '
    '    [ "${vb:-0}" -gt 0 ] 2>/dev/null && echo "DRM_VRAM_B=$vb"; '
    '  fi; '
    'done; '
    'if command -v lspci >/dev/null 2>&1; then '
    '  lspci 2>/dev/null | grep -iE "vga|3d|display" | while IFS= read -r line; do '
    '    [ -n "$line" ] && echo "PCI_GPU=$line"; '
    '  done; '
    'fi'
)


def _auto_attr(name, default):
    mod = sys.modules.get("llm_stack.autoconfig")
    return getattr(mod, name, default) if mod is not None else default


def parse_hardware_probe(output):
    """Parse key=value lines emitted by _HW_PROBE_SH into a normalized hardware dict."""
    hw = {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "cpu"}
    drm_vram_max_gb = 0.0
    pci_gpus = []
    nvidia_gpus = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if line.startswith("RAM_KB="):
            try:
                hw["ram_gb"] = round(int(line.split("=", 1)[1].strip()) / (1024 * 1024), 1)
            except ValueError:
                pass
        elif line.startswith("NVIDIA="):
            val = line.split("=", 1)[1].strip()
            parts = [p.strip() for p in val.split(",")]
            if parts and parts[0]:
                vram_g = 0.0
                if len(parts) >= 2:
                    try:
                        vram_g = float(parts[1]) / 1024.0
                    except ValueError:
                        vram_g = 0.0
                nvidia_gpus.append((parts[0], vram_g))
        elif line.startswith("DRM_VRAM_B="):
            try:
                vram_b = int(line.split("=", 1)[1].strip())
                if vram_b > 0:
                    drm_vram_max_gb = max(drm_vram_max_gb, round(vram_b / (1024 ** 3), 1))
            except ValueError:
                pass
        elif line.startswith("PCI_GPU="):
            raw_pci = line.split("=", 1)[1].strip()
            cleaned = re.sub(r"^[0-9a-fA-F:.]+\s+[^:]+:\s*", "", raw_pci)
            if cleaned:
                pci_gpus.append(cleaned)

    if nvidia_gpus:
        best_nv_name, _ = max(nvidia_gpus, key=lambda g: g[1])
        hw["gpu"] = f"{best_nv_name} (x{len(nvidia_gpus)})" if len(nvidia_gpus) > 1 else best_nv_name
        hw["gpu_vendor"] = "nvidia"
        hw["vram_gb"] = round(sum(g[1] for g in nvidia_gpus), 1)

    if hw["vram_gb"] == 0.0 and drm_vram_max_gb > 0.0:
        hw["vram_gb"] = drm_vram_max_gb

    if not hw["gpu"] and pci_gpus:
        def _is_amd(low_name):
            return "amd" in low_name or "radeon" in low_name or bool(re.search(r"\bati\b", low_name))

        def _pci_rank(name):
            low = name.lower()
            if "nvidia" in low:
                return 3
            if _is_amd(low):
                return 2
            if "intel" in low:
                return 1
            return 0

        chosen_pci = max(pci_gpus, key=_pci_rank)
        hw["gpu"] = chosen_pci
        low = chosen_pci.lower()
        if "nvidia" in low:
            hw["gpu_vendor"] = "nvidia"
        elif _is_amd(low):
            hw["gpu_vendor"] = "amd"
        elif "intel" in low:
            hw["gpu_vendor"] = "intel"

    if hw["gpu_vendor"] == "cpu" and drm_vram_max_gb > 0.0:
        hw["gpu_vendor"] = "amd"
    return hw


def probe_node_hardware(binfo):
    """Detect GPU, VRAM, and system RAM for a local, SSH, or SSH-annotated HTTP backend (best effort)."""
    btype = binfo.get("type", "http")
    ssh_host = (binfo.get("ssh_host") or "").strip()
    if btype == "local":
        cmd = ["sh", "-c", _HW_PROBE_SH]
    elif btype == "ssh" or ssh_host:
        if not ssh_host or ssh_host.startswith("-"):
            return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(int(binfo["ssh_port"]))]
        cmd += ["--", ssh_host, _HW_PROBE_SH]
    else:
        return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        if proc.returncode == 0:
            return parse_hardware_probe(proc.stdout)
    except Exception:
        pass
    return {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}


_DISK_PROBE_SH = (
    'target="${OLLAMA_MODELS:-$HOME/.ollama}"; '
    '[ -e "$target" ] || target="$HOME"; '
    '[ -e "$target" ] || target="/"; '
    'df -Pk "$target" 2>/dev/null | awk \'NR==2 {print $4}\''
)


def probe_node_disk_free_gb(binfo):
    """Return available disk space (in GB) on the model partition for a local or SSH-reachable node, or None."""
    btype = binfo.get("type", "http")
    ssh_host = (binfo.get("ssh_host") or "").strip()
    if btype == "local":
        cmd = ["sh", "-c", _DISK_PROBE_SH]
    elif btype == "ssh" or ssh_host:
        if not ssh_host or ssh_host.startswith("-"):
            return None
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
        if binfo.get("ssh_port"):
            cmd += ["-p", str(int(binfo["ssh_port"]))]
        cmd += ["--", ssh_host, _DISK_PROBE_SH]
    else:
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        if proc.returncode == 0:
            kb = int((proc.stdout or "").strip().splitlines()[-1].strip())
            if kb >= 0:
                return round(kb / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def parse_param_size(param_str, model_name=""):
    return parse_param_size_b(param_str=param_str, model_name=model_name, default=7.0)


def recommend_options(hw, model_info):
    """Choose safe num_ctx and num_batch options given hardware VRAM/RAM and model size."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    size = model_info.get("size_gb", 4.5)

    if hw.get("gpu_vendor") == "unknown" and vram == 0.0 and ram == 0.0:
        return {"num_ctx": 16384}
    if vram >= 15.0 and size <= vram - 3.5:
        return {"num_ctx": 32768}
    if vram > 0.0 and size <= vram - 2.0:
        return {"num_ctx": 16384}
    if vram > 0.0 and size <= vram + 0.5:
        return {"num_ctx": 8192, "num_batch": 128}
    if ram >= 24.0:
        # Constrained discrete GPUs (<=6.5 GB VRAM, e.g. RDNA1 Vulkan) spilling to RAM still need
        # a smaller prompt batch to prevent Vulkan/VRAM allocation spikes during 16k prefills.
        if 3.0 <= vram <= 6.5:
            return {"num_ctx": 16384, "num_batch": 128}
        return {"num_ctx": 16384}
    return {"num_ctx": 8192, "num_batch": 128}


def suggest_pulls_for_hardware(hw, models):
    """Recommend practical ollama pull commands if a machine lacks models suited to its VRAM/RAM."""
    vram = hw.get("vram_gb", 0.0)
    ram = hw.get("ram_gb", 0.0)
    has_coder = any(m["is_coder"] and m["params_b"] >= 6.0 and not m["is_uncensored"] for m in models)
    has_agent = any(m["has_tools"] and m["params_b"] >= 7.0 for m in models)
    has_deep = any(m["params_b"] >= 13.0 and not m["is_reasoner"] for m in models)
    has_fast = any(m["params_b"] <= 4.5 and not m["is_uncensored"] for m in models)

    tips = []
    if vram >= 14.0:
        if not has_deep:
            tips.append("qwen2.5-coder:14b")
        if not has_agent:
            tips.append("qwen3:14b")
    elif vram >= 7.5:
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
        if not has_agent:
            tips.append("qwen3:8b")
    elif vram >= 5.0:
        if ram >= 24.0 and not has_deep:
            tips.append("qwen3-coder:30b")
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
        if not has_fast:
            tips.append("qwen3:4b")
    elif ram >= 24.0:
        if not has_deep:
            tips.append("glm-4.7-flash")
        if not has_coder:
            tips.append("qwen2.5-coder:7b")
    else:
        if not has_fast:
            tips.append("qwen3:4b")
    return tips


def probe_node_models(burl, bench=False, hw=None, prefetched_tags=None):
    """Query /api/tags + /api/show on a backend and return deduplicated model metadata."""
    get_fn = _auto_attr("http_get_json", http_get_json)
    post_fn = _auto_attr("http_post_json", http_post_json)
    tags = prefetched_tags if prefetched_tags is not None else get_fn(f"{burl.rstrip('/')}/api/tags", timeout=3.0)
    if tags is None:
        return None

    raw_models = []
    for entry in tags.get("models", []):
        mname = entry.get("name", "")
        if not mname or "embed" in mname.lower():
            continue
        size_gb = round((entry.get("size", 0) or 0) / (1024 ** 3), 2)
        show = {}
        try:
            show, _, _ = post_fn(f"{burl.rstrip('/')}/api/show", {"name": mname}, timeout=4.0)
        except Exception:
            pass
        details = show.get("details") or entry.get("details") or {}
        caps = show.get("capabilities") or []
        family = details.get("family", "")
        params_b = parse_param_size(details.get("parameter_size", ""), mname)
        baked_ctx = parse_baked_num_ctx(show)
        quant = details.get("quantization_level", "")
        raw_models.append(
            {
                "name": mname,
                "base_key": base_model_key(mname),
                "size_gb": size_gb,
                "params_b": params_b,
                "family": family,
                "quant": quant,
                "quant_quality": parse_quant_quality(quant, mname),
                "is_moe": is_moe_model(mname, family),
                "capabilities": caps,
                "has_tools": infer_has_tools(caps, mname, family, default_optimistic=False),
                "has_vision": infer_has_vision(caps, mname, family),
                "baked_ctx": baked_ctx,
                "is_coder": ("coder" in mname.lower() or "code" in mname.lower()),
                "is_reasoner": is_reasoner_model(mname, family),
                "is_uncensored": ("uncensored" in mname.lower()),
                "tps": None,
            }
        )

    dedup = {}
    for m in raw_models:
        key = m["base_key"]
        rec_ctx = recommend_options(hw, m)["num_ctx"] if hw else None
        prev = dedup.get(key)
        if prev is None:
            dedup[key] = m
        else:
            def _variant_rank(item):
                bctx = item["baked_ctx"]
                exact_match = 1 if (rec_ctx and bctx == rec_ctx) else 0
                not_oversized = 0 if (bctx and rec_ctx and bctx > rec_ctx) else 1
                safe_baked = 1 if (bctx and (not rec_ctx or bctx <= rec_ctx)) else 0
                target_ctx = rec_ctx or 16384
                return (exact_match, not_oversized, safe_baked, -abs((bctx or target_ctx) - target_ctx))

            if _variant_rank(m) > _variant_rank(prev):
                dedup[key] = m
    models = list(dedup.values())

    if bench and models:
        probe_m = max(
            models,
            key=lambda m: (not m["is_uncensored"], m["params_b"] <= 10.0, m["is_coder"], m["has_tools"], -m["size_gb"]),
        )
        try:
            t0 = time.monotonic()
            body, _, _ = post_fn(
                f"{burl.rstrip('/')}/api/chat",
                {
                    "model": probe_m["name"],
                    "messages": [{"role": "user", "content": "Reply with one word: ok"}],
                    "options": {"num_predict": 12, "temperature": 0.0},
                    "think": False,
                    "stream": False,
                },
                timeout=60.0,
            )
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else (eval_c / max(0.1, time.monotonic() - t0))
            probe_m["tps"] = round(tps, 1)
        except Exception:
            pass

    return models


def probe_llama_cpp_models(burl, hw=None):
    """Query llama-server /v1/models and /props and return normalized model metadata."""
    get_fn = _auto_attr("http_get_json", http_get_json)
    base = burl.rstrip("/")
    v1 = get_fn(f"{base}/v1/models", timeout=3.0)
    if not isinstance(v1, dict) or not isinstance(v1.get("data"), list):
        return None
    props = get_fn(f"{base}/props", timeout=2.5) or {}
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    models = []
    for entry in v1["data"]:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        mname = str(entry["id"])
        meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
        size_b = meta.get("size") or 0
        size_gb = round(size_b / (1024 ** 3), 2) if size_b else 4.5
        n_params = meta.get("n_params") or 0
        params_b = round(n_params / 1e9, 1) if n_params else parse_param_size("", mname)
        models.append(
            {
                "name": mname,
                "base_key": base_model_key(mname),
                "size_gb": size_gb,
                "params_b": params_b,
                "family": "",
                "quant": "",
                "quant_quality": parse_quant_quality("", mname),
                "is_moe": is_moe_model(mname),
                "capabilities": ["tools"] + (["vision"] if infer_has_vision(None, mname) else []),
                "has_tools": infer_has_tools(None, mname, default_optimistic=True),
                "has_vision": infer_has_vision(None, mname),
                "baked_ctx": int(n_ctx) if n_ctx else None,
                "is_coder": ("coder" in mname.lower() or "code" in mname.lower()),
                "is_reasoner": is_reasoner_model(mname),
                "is_uncensored": ("uncensored" in mname.lower()),
                "tps": None,
            }
        )
    return models


def probe_cluster(cfg, bench=False):
    """Probe hardware and installed models across all enabled backends in parallel."""
    backends = cfg.get("backends", {})
    enabled = [(name, binfo) for name, binfo in backends.items() if is_enabled(binfo)]
    reports = {}
    if not enabled:
        return reports
    get_fn = _auto_attr("http_get_json", http_get_json)

    def _probe_one(bname, binfo):
        burl = binfo.get("url")
        if not burl:
            return bname, {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}, None
        if get_backend_engine(binfo) == "llama.cpp":
            hw = probe_node_hardware(binfo)
            models = probe_llama_cpp_models(burl, hw=hw)
            return bname, hw, models
        tags = get_fn(f"{burl.rstrip('/')}/api/tags", timeout=3.0)
        if tags is None:
            return bname, {"gpu": None, "vram_gb": 0.0, "ram_gb": 0.0, "gpu_vendor": "unknown"}, None
        hw = probe_node_hardware(binfo)
        models = probe_node_models(burl, bench=bench, hw=hw, prefetched_tags=tags)
        return bname, hw, models

    with ThreadPoolExecutor(max_workers=len(enabled)) as pool:
        futs = {pool.submit(_probe_one, name, binfo): name for name, binfo in enabled}
        for fut in as_completed(futs):
            bname = futs[fut]
            try:
                bname, hw, models = fut.result()
            except Exception as exc:
                print(f"[skip] Node '{bname}' probe failed ({exc})")
                continue
            if models is not None:
                reports[bname] = {"hw": hw, "models": models}
            else:
                print(f"[skip] Node '{bname}' offline (not included in auto-config)")
    return reports
