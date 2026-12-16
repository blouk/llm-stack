"""Candidate resolution, 5 pool ranking strategies, saturation backpressure, and /v1 baked-ctx promotion."""

import time

from ..core import (
    VALID_POOL_STRATEGIES,
    baked_ctx_model_name,
    get_node_role,
    get_orchestration_mode,
    get_parent_backend,
    is_enabled,
)
from ..model_catalog import (
    infer_has_tools,
    infer_has_vision,
    infer_model_tier,
    parse_param_size_b,
    resolve_route_in_config,
)
from .state import (
    DEFAULT_STATE,
    STICKY_WAIT_SECONDS,
    acquire_backend,
    candidate_speed_cost,
    is_model_warm,
    lookup_prefix_affinity,
    rt_attr,
)


def resolve_route(cfg, requested_model):
    return resolve_route_in_config(cfg, requested_model, is_enabled, get_parent_backend)


def infer_candidate_meta(cfg, target, bname, real_model, opts):
    """Build lightweight routing metadata for a role or <node>/<model> target."""
    role = (cfg.get("roles") or {}).get(target) or {}
    binfo = (cfg.get("backends") or {}).get(bname) or {}
    low = real_model.lower()

    ctx = int((opts or {}).get("num_ctx", 8192))
    caps = role.get("capabilities")
    has_tools = infer_has_tools(
        capabilities=caps if isinstance(caps, list) else None,
        model_name=real_model,
        default_optimistic=not isinstance(caps, list),
    )
    has_vision = infer_has_vision(
        capabilities=caps if isinstance(caps, list) else None,
        model_name=real_model,
    )

    params_b = role.get("params_b")
    if params_b is None:
        params_b = parse_param_size_b(model_name=real_model, default=7.0)
    params_b = float(params_b)

    tier = infer_model_tier(params_b, model_name=real_model, explicit_tier=role.get("tier"))
    max_conc = int(binfo.get("max_concurrency", 1))
    vram_constrained = binfo.get("vram_constrained", True) is not False

    return {
        "num_ctx": ctx,
        "has_tools": has_tools,
        "has_vision": has_vision,
        "params_b": params_b,
        "tier": tier,
        "is_coder": ("coder" in low or "code" in low),
        "max_concurrency": max(1, max_conc),
        "vram_constrained": vram_constrained,
        "node_role": get_node_role(cfg, bname, binfo),
    }


def _intent_fit_bonus(intent, has_tools, meta):
    tier = meta["tier"]
    if intent == "trivial":
        if tier == "fast":
            return 22.0
        if tier in ("agent", "coder"):
            return 5.0
        return -10.0
    if intent == "deep":
        if tier == "deep":
            return 22.0
        if tier in ("agent", "coder") and meta["num_ctx"] >= 16384:
            return 8.0
        return -8.0
    if intent == "code":
        if has_tools:
            if tier in ("agent", "deep") and meta["num_ctx"] >= 16384:
                return 16.0
            if tier == "coder":
                return 14.0
            return 2.0
        if meta["is_coder"] or tier == "coder":
            return 18.0
        if tier in ("agent", "deep"):
            return 10.0
        return 0.0
    if tier in ("agent", "coder"):
        return 12.0
    if tier == "deep":
        return 8.0
    return 4.0


def resolve_pool_targets(cfg, pool_info):
    """Expand a pool's targets into enabled (backend, url, model, options) tuples."""
    resolved = []
    errors = []
    seen = set()
    for target in pool_info.get("targets", []):
        bname, burl, real_model, opts, err = resolve_route(cfg, target)
        if err or not burl:
            errors.append(f"{target}: {err or 'unavailable'}")
            continue
        key = (bname, real_model)
        if key in seen:
            continue
        seen.add(key)
        resolved.append((bname, burl, real_model, opts))
    return resolved, errors


def _resolve_pool_targets_with_meta(cfg, pool_info):
    resolved = []
    errors = []
    seen = set()
    for target in pool_info.get("targets", []):
        bname, burl, real_model, opts, err = resolve_route(cfg, target)
        if err or not burl:
            errors.append(f"{target}: {err or 'unavailable'}")
            continue
        key = (bname, real_model)
        if key in seen:
            continue
        seen.add(key)
        meta = infer_candidate_meta(cfg, target, bname, real_model, opts)
        resolved.append(((bname, burl, real_model, opts), meta))
    return resolved, errors


def rank_pool_locked(
    requested_model,
    strategy,
    cand_with_meta,
    req_info,
    aff_hit,
    orch_mode="parent-first",
    state=DEFAULT_STATE,
):
    """Rank pool candidates under state.state_lock. Caller MUST hold state.state_lock."""
    est_tokens = req_info.get("est_tokens", 0)
    has_tools = bool(req_info.get("has_tools", False))
    has_images = bool(req_info.get("has_images", False))
    intent = req_info.get("intent", "general")

    now = time.monotonic()
    reasons = {}
    sticky_target = None

    healthy = []
    cooling = []
    for idx, (cand, meta) in enumerate(cand_with_meta):
        bname = cand[0]
        until = state.unhealthy_until.get(bname, 0.0)
        if until > now:
            cooling.append((until, idx, cand, meta))
        else:
            if until:
                state.unhealthy_until.pop(bname, None)
            healthy.append((idx, cand, meta))

    ordered = []
    if healthy:
        offload_pool = (orch_mode == "offload") and any(item[2].get("node_role") == "child" for item in healthy)

        if strategy == "smart":
            eligible = healthy
            ctx_filtered = False
            ctx_soft_fallback = False
            tools_filtered = False
            vision_filtered = False

            if has_images:
                vision_ok = [item for item in eligible if item[2].get("has_vision")]
                if vision_ok:
                    if len(vision_ok) < len(eligible):
                        vision_filtered = True
                    eligible = vision_ok

            if has_tools:
                tool_ok = [item for item in eligible if item[2]["has_tools"]]
                if tool_ok:
                    if len(tool_ok) < len(eligible):
                        tools_filtered = True
                    eligible = tool_ok

            if est_tokens > 0:
                needed_ctx = est_tokens + 1024
                ctx_ok = [item for item in eligible if item[2]["num_ctx"] >= needed_ctx]
                if ctx_ok:
                    if len(ctx_ok) < len(eligible):
                        ctx_filtered = True
                    eligible = ctx_ok
                else:
                    max_ctx = max(item[2]["num_ctx"] for item in eligible)
                    eligible = [item for item in eligible if item[2]["num_ctx"] == max_ctx]
                    ctx_filtered = True
                    ctx_soft_fallback = True

            offload_eligible = (orch_mode == "offload") and any(
                item[2].get("node_role") == "child" for item in eligible
            )
            scored = []
            for idx_i, cand_i, meta_i in eligible:
                bn, _, rm, _ = cand_i
                inflight = state.in_flight.get(bn, 0)
                max_conc = meta_i["max_concurrency"]
                loaded = state.vram_loaded.get(bn) or set()
                speed_cost = candidate_speed_cost(bn, rm, state=state)
                nrole = meta_i.get("node_role", "child")

                score = 0.0
                tags = [f"smart:{intent}"]
                if vision_filtered:
                    tags.append("vision")
                if ctx_filtered:
                    tags.append(f"ctx-max={meta_i['num_ctx']}" if ctx_soft_fallback else f"ctx>={meta_i['num_ctx']}")
                if tools_filtered:
                    tags.append("tools")
                if not has_images and meta_i.get("tier") == "vision":
                    score -= 25.0
                    tags.append("vision-standby")

                is_kv_hit = aff_hit is not None and aff_hit == (bn, rm)
                if is_kv_hit and not (offload_eligible and nrole == "parent"):
                    score += 50.0
                    tags.append("kv-hit")
                    if inflight >= max_conc:
                        sticky_target = (bn, max_conc)

                warm_hit = is_model_warm(loaded, rm)
                if not warm_hit and meta_i.get("num_ctx"):
                    warm_hit = is_model_warm(loaded, baked_ctx_model_name(rm, meta_i["num_ctx"]))
                if warm_hit:
                    score += 25.0
                    tags.append("warm")
                elif loaded and meta_i["vram_constrained"]:
                    score -= 30.0
                    tags.append("swap-pen")

                score += _intent_fit_bonus(intent, has_tools, meta_i)

                if offload_eligible:
                    if nrole == "child":
                        score += 60.0
                        tags.append("offload:child")
                    else:
                        score -= 60.0
                        tags.append("parent-reserve")
                elif orch_mode == "parent-first":
                    if nrole == "parent" and intent in ("trivial", "general"):
                        score += 6.0
                        tags.append("parent")
                    elif nrole == "child" and intent == "deep" and meta_i["tier"] == "deep":
                        score += 6.0
                        tags.append("child-delegate")

                score -= inflight * 35.0
                if inflight >= max_conc:
                    score -= 60.0
                    tags.append("busy")
                score -= min(18.0, speed_cost * 1.5)

                reasons[(bn, rm)] = "+".join(tags)
                scored.append((score, -idx_i, cand_i))

            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            ordered = [item[2] for item in scored]

            ordered_keys = {(c[0], c[2]) for c in ordered}
            for _, cand_i, _ in healthy:
                k = (cand_i[0], cand_i[2])
                if k not in ordered_keys:
                    reasons[k] = "smart-fallback"
                    ordered.append(cand_i)

        elif strategy == "least-busy":
            keyed = []
            for idx_i, cand_i, meta_i in healthy:
                bn, _, rm, _ = cand_i
                inflight = state.in_flight.get(bn, 0)
                saturated = 1 if inflight >= meta_i["max_concurrency"] else 0
                nrole = meta_i.get("node_role", "child")
                role_rank = (0 if nrole == "child" else 1) if offload_pool else 0
                is_kv_hit = aff_hit == (bn, rm)
                kv_bonus = 0 if (is_kv_hit and not saturated) else 1
                tag = "least-busy+kv-hit" if kv_bonus == 0 else "least-busy"
                if offload_pool:
                    tag += "+offload" if nrole == "child" else "+parent-reserve"
                reasons[(bn, rm)] = tag
                if is_kv_hit and saturated and not (offload_pool and nrole == "parent"):
                    sticky_target = (bn, meta_i["max_concurrency"])
                keyed.append(((role_rank, saturated, kv_bonus, inflight, idx_i), cand_i))
            keyed.sort(key=lambda x: x[0])
            ordered = [item[1] for item in keyed]

        elif strategy == "fastest":
            keyed = []
            for idx_i, cand_i, meta_i in healthy:
                bn, _, rm, _ = cand_i
                inflight = state.in_flight.get(bn, 0)
                saturated = 1 if inflight >= meta_i["max_concurrency"] else 0
                nrole = meta_i.get("node_role", "child")
                role_rank = (0 if nrole == "child" else 1) if offload_pool else 0
                speed_cost = candidate_speed_cost(bn, rm, state=state)
                loaded_f = state.vram_loaded.get(bn) or set()
                warm_f = is_model_warm(loaded_f, rm) or (
                    bool(meta_i.get("num_ctx")) and is_model_warm(loaded_f, baked_ctx_model_name(rm, meta_i["num_ctx"]))
                )
                warm_bonus = -4.0 if warm_f else 0.0
                is_kv_hit = aff_hit == (bn, rm)
                kv_bonus = -2.5 if is_kv_hit else 0.0
                if is_kv_hit and saturated and not (offload_pool and nrole == "parent"):
                    sticky_target = (bn, meta_i["max_concurrency"])
                tag = "fastest"
                if kv_bonus < 0:
                    tag += "+kv-hit"
                if warm_bonus < 0:
                    tag += "+warm"
                if offload_pool:
                    tag += "+offload" if nrole == "child" else "+parent-reserve"
                reasons[(bn, rm)] = tag
                keyed.append(((role_rank, saturated, inflight, speed_cost + warm_bonus + kv_bonus, idx_i), cand_i))
            keyed.sort(key=lambda x: x[0])
            ordered = [item[1] for item in keyed]

        elif strategy == "round-robin":
            if offload_pool:
                children = [item for item in healthy if item[2].get("node_role") == "child"]
                parents = [item for item in healthy if item[2].get("node_role") != "child"]
                pos = state.rr_counters.get(requested_model, 0) % len(children)
                state.rr_counters[requested_model] = pos + 1
                rotated = children[pos:] + children[:pos]
                ordered = [item[1] for item in rotated] + [item[1] for item in parents]
                for _, cand_i, _ in rotated:
                    reasons[(cand_i[0], cand_i[2])] = "round-robin+offload"
                for _, cand_i, _ in parents:
                    reasons[(cand_i[0], cand_i[2])] = "round-robin+parent-reserve"
            else:
                pos = state.rr_counters.get(requested_model, 0) % len(healthy)
                state.rr_counters[requested_model] = pos + 1
                rotated = healthy[pos:] + healthy[:pos]
                ordered = [item[1] for item in rotated]
                for _, cand_i, _ in rotated:
                    reasons[(cand_i[0], cand_i[2])] = "round-robin"

        else:  # failover (saturation-aware: spills to next healthy idle target before queuing)
            keyed = []
            for idx_i, cand_i, meta_i in healthy:
                bn, _, rm, _ = cand_i
                inflight = state.in_flight.get(bn, 0)
                saturated = 1 if inflight >= meta_i["max_concurrency"] else 0
                nrole = meta_i.get("node_role", "child")
                role_rank = (0 if nrole == "child" else 1) if offload_pool else 0
                tag = "failover"
                if offload_pool:
                    tag += "+offload" if nrole == "child" else "+parent-reserve"
                if saturated:
                    tag += "+busy"
                reasons[(bn, rm)] = tag
                keyed.append(((role_rank, saturated, idx_i), cand_i))
            keyed.sort(key=lambda x: x[0])
            ordered = [item[1] for item in keyed]

    if cooling:
        cooling.sort(key=lambda item: (item[0], item[1]))
        for _, _, cand_i, _ in cooling:
            reasons[(cand_i[0], cand_i[2])] = "cooldown-fallback"
            ordered.append(cand_i)

    return ordered, reasons, sticky_target


def resolve_candidates_detailed(cfg, requested_model, req_info=None, state=DEFAULT_STATE):
    """Resolve a requested model into an ordered list of candidate routes plus routing metadata."""
    pools = cfg.get("pools", {})
    if requested_model in pools:
        pool_info = pools[requested_model]
        strategy = pool_info.get("strategy", "least-busy")
        if strategy not in VALID_POOL_STRATEGIES:
            strategy = "least-busy"

        cand_with_meta, errors = _resolve_pool_targets_with_meta(cfg, pool_info)
        if not cand_with_meta:
            detail = "; ".join(errors) if errors else "no targets configured"
            return [], requested_model, {}, None, f"Pool '{requested_model}' has no enabled targets ({detail})"

        req_info = req_info or {}
        prefix_hash = req_info.get("prefix_hash")
        aff_hit = lookup_prefix_affinity(prefix_hash, state=state) if prefix_hash else None
        orch_mode = get_orchestration_mode(cfg)

        with state.state_lock:
            ordered, reasons, sticky_target = rank_pool_locked(
                requested_model, strategy, cand_with_meta, req_info, aff_hit, orch_mode=orch_mode, state=state
            )
        return ordered, requested_model, reasons, sticky_target, None

    bname, burl, real_model, default_opts, err = resolve_route(cfg, requested_model)
    if err or not burl:
        return [], None, {}, None, err or "Backend unavailable"
    return [(bname, burl, real_model, default_opts)], None, {(bname, real_model): "direct"}, None, None


def resolve_candidates(cfg, requested_model, req_info=None, state=DEFAULT_STATE):
    ordered, pool_name, _, _, err = resolve_candidates_detailed(cfg, requested_model, req_info=req_info, state=state)
    return ordered, pool_name, err


def resolve_and_acquire_first(cfg, requested_model, req_info=None, state=DEFAULT_STATE):
    """
    Atomically resolve candidates, wait briefly on KV-sticky or cluster-wide saturation,
    and acquire an in-flight slot for candidates[0] under state.state_lock.
    """
    pools = cfg.get("pools", {})
    if requested_model not in pools:
        bname, burl, real_model, default_opts, err = resolve_route(cfg, requested_model)
        if err or not burl:
            return [], None, {}, False, err or "Backend unavailable"
        acquire_backend(bname, state=state)
        return [(bname, burl, real_model, default_opts)], None, {(bname, real_model): "direct"}, False, None

    pool_info = pools[requested_model]
    strategy = pool_info.get("strategy", "least-busy")
    if strategy not in VALID_POOL_STRATEGIES:
        strategy = "least-busy"

    cand_with_meta, errors = _resolve_pool_targets_with_meta(cfg, pool_info)
    if not cand_with_meta:
        detail = "; ".join(errors) if errors else "no targets configured"
        return [], requested_model, {}, False, f"Pool '{requested_model}' has no enabled targets ({detail})"

    req_info = req_info or {}
    prefix_hash = req_info.get("prefix_hash")
    aff_hit = lookup_prefix_affinity(prefix_hash, state=state) if prefix_hash else None
    orch_mode = get_orchestration_mode(cfg)
    wait_budget = rt_attr("STICKY_WAIT_SECONDS", STICKY_WAIT_SECONDS)
    max_conc_by_b = {cand[0]: meta["max_concurrency"] for cand, meta in cand_with_meta}

    sticky_waited = False
    with state.state_lock:
        ordered, reasons, sticky_target = rank_pool_locked(
            requested_model, strategy, cand_with_meta, req_info, aff_hit, orch_mode=orch_mode, state=state
        )
        if sticky_target is not None and wait_budget > 0:
            st_backend, st_max_conc = sticky_target
            deadline = time.monotonic() + wait_budget
            st_failed = False
            did_wait = False
            while state.in_flight.get(st_backend, 0) >= st_max_conc:
                if state.unhealthy_until.get(st_backend, 0.0) > time.monotonic():
                    st_failed = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                did_wait = True
                state.slot_cond.wait(timeout=remaining)
            if did_wait or st_failed:
                sticky_waited = (not st_failed) and (state.in_flight.get(st_backend, 0) < st_max_conc)
                ordered, reasons, _ = rank_pool_locked(
                    requested_model, strategy, cand_with_meta, req_info, aff_hit, orch_mode=orch_mode, state=state
                )
        elif ordered and wait_budget > 0:
            # Cluster-wide saturation backpressure: if every healthy target is busy, wait briefly
            # for whichever GPU finishes first so we avoid unnecessary VRAM swap queueing.
            now = time.monotonic()
            healthy_bs = [c[0] for c in ordered if state.unhealthy_until.get(c[0], 0.0) <= now]
            if healthy_bs and all(state.in_flight.get(b, 0) >= max_conc_by_b.get(b, 1) for b in healthy_bs):
                deadline = time.monotonic() + wait_budget
                did_wait = False
                while True:
                    now_wait = time.monotonic()
                    still_healthy = [
                        b for b in healthy_bs if state.unhealthy_until.get(b, 0.0) <= now_wait
                    ]
                    if not still_healthy or not all(
                        state.in_flight.get(b, 0) >= max_conc_by_b.get(b, 1) for b in still_healthy
                    ):
                        break
                    remaining = deadline - now_wait
                    if remaining <= 0:
                        break
                    did_wait = True
                    state.slot_cond.wait(timeout=remaining)
                if did_wait:
                    ordered, reasons, _ = rank_pool_locked(
                        requested_model, strategy, cand_with_meta, req_info, aff_hit, orch_mode=orch_mode, state=state
                    )
        if ordered:
            first_b = ordered[0][0]
            state.in_flight[first_b] = state.in_flight.get(first_b, 0) + 1
    return ordered, requested_model, reasons, sticky_waited, None


def maybe_promote_v1_baked_model(bname, real_model, default_opts, state=DEFAULT_STATE):
    """
    On OpenAI `/v1/*` endpoints (where Ollama ignores `options.num_ctx`), automatically promote
    an unbaked base model tag (e.g. `qwen3:8b`) to its installed baked variant (`qwen3:8b-16k`)
    when the role requests `options.num_ctx` and that baked variant is known to exist on `bname`.
    """
    if not default_opts or not default_opts.get("num_ctx"):
        return real_model
    try:
        ctx = int(default_opts["num_ctx"])
    except (TypeError, ValueError):
        return real_model
    baked_cand = baked_ctx_model_name(real_model, ctx)
    if baked_cand == real_model:
        return real_model
    with state.state_lock:
        installed = state.installed_models.get(bname)
        warm = state.vram_loaded.get(bname)
        for pool_set in (installed, warm):
            if pool_set and is_model_warm(pool_set, baked_cand):
                return baked_cand
    return real_model
