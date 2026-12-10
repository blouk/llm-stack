"""OpenCode provider configuration, 7-agent wiring, hybrid mode, and status CLI commands."""

import copy
import json
import os
import shutil
import subprocess
import sys

from .core import atomic_write_text, is_enabled, load_config, router_is_up, router_url
from .opencode_templates import (
    default_opencode_permissions as _default_opencode_permissions,
    render_opencode_agents as _render_opencode_agents,
    render_opencode_commands as _render_opencode_commands,
    render_opencode_skill as _render_opencode_skill,
)
from .registry import resolve_target_meta as _resolve_target_meta


def _default_opencode_dir(custom_dir=None):
    if custom_dir:
        return os.path.abspath(os.path.expanduser(custom_dir))
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = os.path.expanduser(xdg) if xdg else os.path.expanduser("~/.config")
    return os.path.join(base, "opencode")


def _build_opencode_models(cfg):
    """Build OpenCode provider model definitions for enabled pools and roles."""
    models = {}
    pools, roles, backends = cfg.get("pools", {}), cfg.get("roles", {}), cfg.get("backends", {})

    for pname, pinfo in pools.items():
        targets = pinfo.get("targets", [])
        ctxs = [ctx for t in targets for _, _, ctx, en in (_resolve_target_meta(cfg, t),) if en]
        if not ctxs:
            continue
        strategy = pinfo.get("strategy", "least-busy")
        pool_ctx = max(ctxs) if strategy == "smart" else min(ctxs)
        models[pname] = {
            "name": f"[pool:{strategy}] {', '.join(targets)}",
            "limit": {"context": pool_ctx, "output": min(4096, max(1024, pool_ctx // 2))},
        }

    for rname, rinfo in roles.items():
        bname, model_name = rinfo.get("backend"), rinfo.get("model")
        binfo = backends.get(bname) if bname else None
        if not (binfo and model_name and is_enabled(binfo)):
            continue
        ctx = int(rinfo.get("options", {}).get("num_ctx", 8192))
        models[rname] = {
            "name": f"[{bname}] {model_name}",
            "limit": {"context": ctx, "output": min(4096, max(1024, ctx // 2))},
        }
    return models


def _pick_first_available(candidates, available):
    for c in candidates:
        if c in available:
            return c
    return next(iter(available.keys()), None)


def _is_cloud_model(model_id):
    return isinstance(model_id, str) and "/" in model_id and not model_id.startswith("llm-stack/")


def _try_opencode_reload():
    oc_bin = shutil.which("opencode")
    if not oc_bin:
        return False
    try:
        proc = subprocess.run([oc_bin, "reload"], capture_output=True, text=True, timeout=4)
        return proc.returncode == 0
    except Exception:
        return False


def cmd_opencode_init(args):
    cfg = load_config()
    oc_dir = _default_opencode_dir(args.config_dir)
    oc_cfg_path = os.path.join(oc_dir, "opencode.json")
    agents_dir = os.path.join(oc_dir, "agents")
    commands_dir = os.path.join(oc_dir, "commands")
    skill_path = os.path.join(oc_dir, "skills", "llm-stack", "SKILL.md")

    models = _build_opencode_models(cfg)
    if not models:
        print("Error: no enabled roles or pools found in llm-stack config.")
        sys.exit(1)

    def _strip_provider(val):
        return val[len("llm-stack/") :] if isinstance(val, str) and val.startswith("llm-stack/") else val

    primary_model = _strip_provider(args.model) or _pick_first_available(
        ("auto", "auto-agent", "chat-general", "auto-code", "code-fast"), models
    )
    small_model = _strip_provider(args.small_model) or _pick_first_available(
        ("auto-fast", "auto-explore", "auto-agent", "chat-general"), models
    )
    plan_model = _strip_provider(args.plan_model) or _pick_first_available(
        ("auto-architect", "architect-14b", primary_model), models
    )
    coder_model = _pick_first_available(("auto-code", "code-fast", primary_model), models)
    explore_model = _pick_first_available(("auto-explore", "auto-code", "auto-fast", primary_model), models)
    compaction_model = _pick_first_available(("auto-compaction", "auto-architect", "auto-agent", primary_model), models)
    review_model = plan_model
    if models[review_model]["limit"]["context"] < 16384 and models[primary_model]["limit"]["context"] >= 16384:
        review_model = primary_model

    for label, choice in (("model", primary_model), ("small-model", small_model), ("plan-model", plan_model)):
        if choice not in models:
            print(f"Error: --{label} '{choice}' is not an enabled pool or role. Available: {', '.join(models.keys())}")
            sys.exit(1)

    existing = {}
    if os.path.exists(oc_cfg_path):
        try:
            with open(oc_cfg_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if not isinstance(existing, dict):
                print(f"Error: {oc_cfg_path} does not contain a JSON object.")
                sys.exit(1)
        except json.JSONDecodeError as exc:
            print(f"Error: could not parse existing {oc_cfg_path}: {exc}")
            print("Fix JSON syntax (or remove JSONC comments) before syncing.")
            sys.exit(1)

    oc_cfg = copy.deepcopy(existing)
    oc_cfg.setdefault("$schema", "https://opencode.ai/config.json")
    providers = dict(oc_cfg.get("provider", {})) if isinstance(oc_cfg.get("provider"), dict) else {}
    providers["llm-stack"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "llm-stack (multi-GPU router)",
        "options": {"baseURL": f"{router_url(cfg)}/v1", "apiKey": "local"},
        "models": models,
    }
    oc_cfg["provider"] = providers

    existing_primary = existing.get("model")
    auto_hybrid = (
        not args.keep_default_model
        and not getattr(args, "local_primary", False)
        and not args.model
        and (getattr(args, "hybrid", False) or _is_cloud_model(existing_primary))
    )

    if args.keep_default_model:
        mode_desc = "preserved (--keep-default-model)"
    elif auto_hybrid:
        oc_cfg["small_model"] = f"llm-stack/{small_model}"
        agents_cfg = dict(oc_cfg.get("agent", {})) if isinstance(oc_cfg.get("agent"), dict) else {}
        for cloud_owned in ("plan", "general"):
            sub_existing = agents_cfg.get(cloud_owned)
            if isinstance(sub_existing, dict) and str(sub_existing.get("model", "")).startswith("llm-stack/"):
                sub_copy = dict(sub_existing)
                sub_copy.pop("model", None)
                if sub_copy:
                    agents_cfg[cloud_owned] = sub_copy
                else:
                    agents_cfg.pop(cloud_owned, None)
        for ag_id, ag_model in (("explore", explore_model), ("summary", small_model)):
            sub_cfg = dict(agents_cfg.get(ag_id, {})) if isinstance(agents_cfg.get(ag_id), dict) else {}
            sub_cfg["model"] = f"llm-stack/{ag_model}"
            agents_cfg[ag_id] = sub_cfg
        if models[compaction_model]["limit"]["context"] >= 16384:
            comp_cfg = dict(agents_cfg.get("compaction", {})) if isinstance(agents_cfg.get("compaction"), dict) else {}
            comp_cfg["model"] = f"llm-stack/{compaction_model}"
            agents_cfg["compaction"] = comp_cfg
        oc_cfg["agent"] = agents_cfg
        mode_desc = f"hybrid (primary={existing_primary or '(unset)'}, explore={explore_model}, small={small_model})"
        if isinstance(existing_primary, str) and existing_primary.startswith("llm-stack/"):
            print(
                f"[warn] --hybrid enabled, but existing primary 'model' is still '{existing_primary}'. "
                "Set a cloud primary model in opencode.json or pass --local-primary."
            )
    else:
        oc_cfg["model"] = f"llm-stack/{primary_model}"
        oc_cfg["small_model"] = f"llm-stack/{small_model}"
        agents_cfg = dict(oc_cfg.get("agent", {})) if isinstance(oc_cfg.get("agent"), dict) else {}
        plan_cfg = dict(agents_cfg.get("plan", {})) if isinstance(agents_cfg.get("plan"), dict) else {}
        plan_cfg["model"] = f"llm-stack/{plan_model}"
        if not getattr(args, "no_permissions", False):
            plan_cfg.setdefault("permission", {"edit": "deny"})
        agents_cfg["plan"] = plan_cfg
        for ag_id, ag_model in (
            ("explore", explore_model),
            ("general", coder_model),
            ("compaction", compaction_model),
            ("summary", small_model),
        ):
            sub_cfg = dict(agents_cfg.get(ag_id, {})) if isinstance(agents_cfg.get(ag_id), dict) else {}
            sub_cfg["model"] = f"llm-stack/{ag_model}"
            agents_cfg[ag_id] = sub_cfg
        oc_cfg["agent"] = agents_cfg
        mode_desc = "local"

    permissions_status = "preserved"
    if not getattr(args, "no_permissions", False):
        has_existing_perms = "permission" in oc_cfg or "permissions" in oc_cfg
        if getattr(args, "reset_permissions", False) or not has_existing_perms:
            oc_cfg.pop("permissions", None)
            oc_cfg["permission"] = _default_opencode_permissions()
            permissions_status = "installed"
        elif isinstance(oc_cfg.get("permission"), dict):
            bash_p = oc_cfg["permission"].get("bash")
            if isinstance(bash_p, dict) and "llm-stack review*" in bash_p and "llm-stack stats*" not in bash_p:
                bash_p["llm-stack stats*"] = "allow"
                permissions_status = "migrated"
    else:
        permissions_status = "skipped"

    agent_files = _render_opencode_agents(plan_model, coder_model, primary_review=review_model)
    command_files = _render_opencode_commands()
    skill_content = _render_opencode_skill(cfg)

    if args.dry_run:
        print(f"[dry-run] Target OpenCode directory: {oc_dir}")
        print(f"[dry-run] Mode: {mode_desc}")
        print(f"[dry-run] Would write {oc_cfg_path}:")
        print(json.dumps(oc_cfg, indent=2, ensure_ascii=False))
        if not args.no_agents:
            print(f"[dry-run] Would write agents in {agents_dir}: {', '.join(sorted(agent_files.keys()))}")
        if not getattr(args, "no_commands", False):
            print(f"[dry-run] Would write slash commands in {commands_dir}: {', '.join(sorted(command_files.keys()))}")
        if not args.no_skill:
            print(f"[dry-run] Would write skill: {skill_path}")
        return

    os.makedirs(oc_dir, exist_ok=True)
    if os.path.exists(oc_cfg_path):
        orig_backup = oc_cfg_path + ".orig.bak"
        if not os.path.exists(orig_backup):
            shutil.copyfile(oc_cfg_path, orig_backup)
        backup_path = oc_cfg_path + ".bak"
        shutil.copyfile(oc_cfg_path, backup_path)
        print(f"[opencode] Backed up existing config to {backup_path}")

    atomic_write_text(oc_cfg_path, json.dumps(oc_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[opencode] Updated {oc_cfg_path}")
    print(f"  Provider baseURL : {router_url(cfg)}/v1 ({len(models)} models/pools)")
    if mode_desc == "local":
        print(f"  Default model    : llm-stack/{primary_model}")
        print(f"  Small / title    : llm-stack/{small_model}")
        print(f"  Plan agent       : llm-stack/{plan_model}")
        print(f"  Explore agent    : llm-stack/{explore_model}")
        print(f"  General agent    : llm-stack/{coder_model}")
        print(f"  Compaction agent : llm-stack/{compaction_model}")
        print(f"  Review agent     : llm-stack/{review_model} (read-only Tab agent)")
        primary_ctx = models[primary_model]["limit"]["context"]
        if primary_ctx < 16384:
            print(
                f"  Warning          : '{primary_model}' context limit is {primary_ctx} (< 16384); "
                "OpenCode agent loops may silently truncate context and hallucinate."
            )
    else:
        print(f"  Model mode       : {mode_desc}")

    perm_msgs = {
        "installed": "  Permissions      : safe defaults installed (edit=ask, bash=ask, git push=deny)",
        "migrated": "  Permissions      : preserved existing rules (added 'llm-stack stats*: allow')",
        "skipped": "  Permissions      : skipped (--no-permissions)",
        "preserved": "  Permissions      : preserved existing rules (use --reset-permissions to overwrite)",
    }
    print(perm_msgs[permissions_status])

    if not args.no_agents:
        os.makedirs(agents_dir, exist_ok=True)
        for fname, content in agent_files.items():
            atomic_write_text(os.path.join(agents_dir, fname), content, encoding="utf-8")
        print(f"[opencode] Installed agents in {agents_dir}: {', '.join(sorted(agent_files.keys()))}")

    if not getattr(args, "no_commands", False):
        os.makedirs(commands_dir, exist_ok=True)
        for fname, content in command_files.items():
            atomic_write_text(os.path.join(commands_dir, fname), content, encoding="utf-8")
        print(f"[opencode] Installed slash commands in {commands_dir}: {', '.join('/' + k[:-3] for k in sorted(command_files.keys()))}")

    if not args.no_skill:
        atomic_write_text(skill_path, skill_content, encoding="utf-8")
        print(f"[opencode] Installed global skill: {skill_path}")

    if not getattr(args, "no_reload", False) and _try_opencode_reload():
        print("[opencode] Reloaded live OpenCode server config.")

    print("\nTip: Press Tab in OpenCode to switch to the read-only 'review' agent, or run '/review' / '/stack'.")


def cmd_opencode_status(args):
    cfg = load_config()
    rurl = router_url(cfg)
    oc_dir = _default_opencode_dir(args.config_dir)
    oc_cfg_path = os.path.join(oc_dir, "opencode.json")
    agents_dir = os.path.join(oc_dir, "agents")
    commands_dir = os.path.join(oc_dir, "commands")
    skill_path = os.path.join(oc_dir, "skills", "llm-stack", "SKILL.md")

    print("=== OPENCODE INTEGRATION STATUS ===")
    print(f"Config dir : {oc_dir}")
    print(f"Router API : {rurl} ({'UP' if router_is_up(rurl) else 'DOWN'})")

    if os.path.exists(oc_cfg_path):
        try:
            with open(oc_cfg_path, "r", encoding="utf-8") as f:
                oc_cfg = json.load(f)
            prov = (oc_cfg.get("provider") or {}).get("llm-stack")
            if prov:
                base_url = (prov.get("options") or {}).get("baseURL", "-")
                n_models = len(prov.get("models") or {})
                url_match = "OK" if base_url == f"{rurl}/v1" else f"MISMATCH (expected {rurl}/v1)"
                print(f"opencode.json : PRESENT | provider.llm-stack = {base_url} [{url_match}] ({n_models} models)")
                print(f"  model       : {oc_cfg.get('model', '(unset)')}")
                print(f"  small_model : {oc_cfg.get('small_model', '(unset)')}")
                ag = oc_cfg.get("agent") or {}
                for ag_id in ("plan", "explore", "general", "compaction", "summary"):
                    ag_m = (ag.get(ag_id) or {}).get("model")
                    if ag_m:
                        print(f"  agent.{ag_id:10s}: {ag_m}")
                perms = oc_cfg.get("permission") or oc_cfg.get("permissions")
                print(
                    "  permissions : CONFIGURED"
                    if perms
                    else "  permissions : UNCONFIGURED (run 'llm-stack opencode sync' to install safe defaults)"
                )
            else:
                print("opencode.json : PRESENT (provider 'llm-stack' not configured; run 'llm-stack opencode init')")
        except Exception as exc:
            print(f"opencode.json : ERROR ({exc})")
    else:
        print("opencode.json : MISSING (run 'llm-stack opencode init')")

    expected_agents = ("review.md", "llm-architect.md", "llm-coder.md", "llm-reviewer.md")
    present_agents = [a for a in expected_agents if os.path.exists(os.path.join(agents_dir, a))]
    print(f"Agents        : {len(present_agents)}/{len(expected_agents)} ({', '.join(present_agents) if present_agents else 'none'})")
    expected_cmds = ("review.md", "stack.md")
    present_cmds = [c for c in expected_cmds if os.path.exists(os.path.join(commands_dir, c))]
    print(f"Slash cmds    : {len(present_cmds)}/{len(expected_cmds)} ({', '.join('/' + c[:-3] for c in present_cmds) if present_cmds else 'none'})")
    print(f"Global skill  : {'INSTALLED' if os.path.exists(skill_path) else 'MISSING'} ({skill_path})")


def cmd_opencode_wrapper():
    cfg = load_config()
    rurl = router_url(cfg)
    print(
        "# Add this function to ~/.bashrc or ~/.zshrc to auto-start llm-stack\n"
        "# whenever you open OpenCode (works identically in WSL and over SSH):\n"
        "opencode() {\n"
        f"  curl -sf {rurl}/stats >/dev/null 2>&1 || llm-stack start\n"
        '  command opencode "$@"\n'
        "}"
    )
