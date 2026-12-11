"""Unified model tag normalization, capability/tier inference, Modelfile param parsing, and route resolution."""

import re

_TOOL_CAPABLE_FAMILIES = (
    "qwen4",
    "qwen3",
    "qwen2.5",
    "glm",
    "llama3.1",
    "llama3.2",
    "llama3.3",
    "mistral",
    "ministral",
)


def split_model_tag(name):
    """Split an Ollama/OCI model reference into (repo, tag_or_None), preserving registry host ports."""
    if not name:
        return "", None
    last_slash = name.rfind("/")
    colon_idx = name.find(":", last_slash + 1)
    if colon_idx == -1:
        return name, None
    return name[:colon_idx], name[colon_idx + 1 :]


def normalize_model_name(name):
    """Normalize an Ollama model name so bare references match ':latest' reported by /api/tags and /api/ps."""
    if not name:
        return ""
    repo, tag = split_model_tag(name.strip())
    return f"{repo}:{tag}" if tag else f"{repo}:latest"


def _strip_baked_ctx_from_tag(tag):
    """Remove an existing baked context suffix (e.g. '-16k', '-12000', or bare '16k') from a tag."""
    low = (tag or "").strip()
    if not low:
        return "latest"
    if re.fullmatch(r"(?:\d+k|\d{4,})", low, re.IGNORECASE):
        return "latest"
    cleaned = re.sub(r"-(?:\d+k|\d{4,})$", "", low, flags=re.IGNORECASE)
    return cleaned or "latest"


def base_model_key(name):
    """Normalize baked context suffixes (e.g. 'qwen2.5-coder:7b-16k' -> 'qwen2.5-coder:7b')."""
    repo, tag = split_model_tag(name)
    if tag is None:
        return f"{repo.lower()}:latest"
    tag_clean = _strip_baked_ctx_from_tag(tag.lower())
    return f"{repo.lower()}:{tag_clean}"


def baked_ctx_model_name(base_model, ctx):
    """Generate a clean Ollama model tag encoding the baked context length (e.g. qwen2.5-coder:14b-16k)."""
    suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    repo, tag = split_model_tag(base_model)
    if tag is None:
        return f"{repo}:{suffix}"
    clean_tag = _strip_baked_ctx_from_tag(tag)
    if clean_tag.lower() == "latest":
        return f"{repo}:{suffix}"
    return f"{repo}:{clean_tag}-{suffix}"


def try_parse_param_size_b(param_str="", model_name=""):
    """Extract parameter count in billions (e.g. '8.2B' -> 8.2, 'glm-4.7-flash' -> 30.0), or None if unknown."""
    for candidate in (param_str or "", model_name or ""):
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", candidate)
        if m:
            return float(m.group(1))
    low = f"{param_str or ''} {model_name or ''}".lower()
    if "glm-4" in low or "glm4" in low:
        return 30.0
    return None


def parse_param_size_b(param_str="", model_name="", default=7.0):
    """Extract parameter count in billions, falling back to default when unannotated."""
    val = try_parse_param_size_b(param_str=param_str, model_name=model_name)
    return val if val is not None else float(default)


def is_reasoner_model(model_name, family=""):
    """Return True for pure chain-of-thought reasoning models unsuitable as fast tool-calling loops."""
    low = f"{model_name or ''} {family or ''}".lower()
    return "deepseek-r1" in low or "qwq" in low


def infer_has_tools(capabilities=None, model_name="", family="", default_optimistic=False):
    """
    Determine if a model supports reliable OpenAI/Ollama tool calling.
    Consistently excludes embedding, uncensored, and pure reasoning models (`deepseek-r1`, `qwq`).
    """
    low = f"{model_name or ''} {family or ''}".lower()
    if "embed" in low or "uncensored" in low or is_reasoner_model(model_name, family):
        return False
    if isinstance(capabilities, list) and capabilities:
        return "tools" in [str(c).lower() for c in capabilities]
    if default_optimistic:
        return True
    return any(tok in low for tok in _TOOL_CAPABLE_FAMILIES)


def infer_model_tier(params_b, model_name="", explicit_tier=None):
    """Classify a model into 'deep', 'fast', 'coder', or 'agent' tier."""
    if explicit_tier:
        return explicit_tier
    low = (model_name or "").lower()
    if params_b >= 13.0 and not is_reasoner_model(model_name):
        return "deep"
    if params_b <= 4.5:
        return "fast"
    if "coder" in low or "code" in low:
        return "coder"
    return "agent"


def parse_baked_params(show_resp):
    """Extract integer Modelfile PARAMETER values (`num_ctx`, `num_batch`) from an Ollama `/api/show` payload."""
    params_txt = (show_resp or {}).get("parameters") or ""
    baked = {}
    for key in ("num_ctx", "num_batch"):
        m = re.search(rf"^\s*{key}\s+(\d+)\b", params_txt, re.MULTILINE)
        if m:
            baked[key] = int(m.group(1))
    return baked


def parse_baked_num_ctx(show_resp):
    """Extract baked `num_ctx` from Ollama `/api/show` response parameters, if any."""
    return parse_baked_params(show_resp).get("num_ctx")


def options_match_baked(desired_opts, show_resp):
    """Return True if all bake-critical integer options (`num_ctx`, `num_batch`) are already baked in show_resp."""
    if not desired_opts:
        return True
    baked = parse_baked_params(show_resp)
    for key in ("num_ctx", "num_batch"):
        if key in desired_opts and desired_opts[key] is not None:
            if baked.get(key) != int(desired_opts[key]):
                return False
    return True


def resolve_route_in_config(cfg, requested_model, is_enabled_fn, get_parent_fn):
    """
    Resolve a role name, `<backend>/<model>`, or bare model name into
    `(backend_name, backend_url, real_model, default_options, error_message)`.
    """
    roles = (cfg or {}).get("roles", {})
    backends = (cfg or {}).get("backends", {})

    if requested_model in roles:
        role = roles[requested_model]
        bname = role.get("backend", "")
        if bname not in backends:
            return bname, None, role.get("model", ""), role.get("options", {}), f"Unknown backend '{bname}' for role '{requested_model}'"
        binfo = backends[bname]
        if not is_enabled_fn(binfo):
            return bname, None, role.get("model", ""), role.get("options", {}), f"Backend '{bname}' is disabled"
        burl = binfo.get("url")
        if not burl:
            return bname, None, role.get("model", ""), role.get("options", {}), f"Backend '{bname}' has no URL configured"
        return bname, burl, role.get("model", ""), role.get("options", {}), None

    if requested_model and "/" in requested_model:
        prefix, rest = requested_model.split("/", 1)
        if prefix in backends:
            binfo = backends[prefix]
            if not is_enabled_fn(binfo):
                return prefix, None, rest, {}, f"Backend '{prefix}' is disabled"
            burl = binfo.get("url")
            if not burl:
                return prefix, None, rest, {}, f"Backend '{prefix}' has no URL configured"
            return prefix, burl, rest, {}, None

    default_b = get_parent_fn(cfg)
    if default_b not in backends:
        return default_b, None, requested_model, {}, f"Default backend '{default_b}' is not configured"
    binfo = backends[default_b]
    if not is_enabled_fn(binfo):
        return default_b, None, requested_model, {}, f"Default backend '{default_b}' is disabled"
    burl = binfo.get("url")
    if not burl:
        return default_b, None, requested_model, {}, f"Default backend '{default_b}' has no URL configured"
    return default_b, burl, requested_model, {}, None
