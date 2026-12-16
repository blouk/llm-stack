#!/usr/bin/env python3
"""
Unified CLI entry point for llm-stack:
- Lifecycle management: start | stop | restart | status | stats | logs
- Dynamic machine management: node list|add|remove|enable|disable
- Dynamic role, pool & model management: role, pool, model list|sync-ctx
- Client integrations: opencode init|sync|status|wrapper
- Usage & workflows: warmup | test | ask | delegate | review | fix
"""

import argparse
import time

from llm_stack.autoconfig import cmd_auto, cmd_sync
from llm_stack.chat import cmd_ask, cmd_delegate, cmd_test, cmd_warmup
from llm_stack.core import VALID_ENGINES, VALID_ORCHESTRATION_MODES, VALID_POOL_STRATEGIES
from llm_stack.fix import cmd_fix
from llm_stack.nodes import (
    cmd_doctor,
    cmd_logs,
    cmd_mode,
    cmd_model_list,
    cmd_model_sync_ctx,
    cmd_node_add,
    cmd_node_direct,
    cmd_node_list,
    cmd_node_remove,
    cmd_node_toggle,
    cmd_pool_add,
    cmd_pool_list,
    cmd_pool_remove,
    cmd_role_add,
    cmd_role_list,
    cmd_role_remove,
    cmd_start,
    cmd_stats,
    cmd_status,
    cmd_stop,
)
from llm_stack.opencode import (
    cmd_opencode_init,
    cmd_opencode_launch,
    cmd_opencode_prepare,
    cmd_opencode_status,
    cmd_opencode_wrapper,
)
from llm_stack.provision import cmd_node_provision
from llm_stack.review import cmd_review
from llm_stack.upgrade import cmd_upgrade


def build_parser():
    p = argparse.ArgumentParser(
        prog="llm-stack",
        description="Manage a multi-machine Ollama stack with a unified OpenAI + Ollama router.",
    )
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("start", help="Start all enabled nodes and the unified router")
    sub.add_parser("stop", help="Stop router, all managed SSH tunnels, and local Ollama")
    sub.add_parser("restart", help="Restart the full stack")
    sub.add_parser("status", help="Show node status, GPU/VRAM usage, and roles")
    p_stats = sub.add_parser("stats", help="Show router runtime metrics, warm VRAM models, and recent routed requests")
    p_stats.add_argument("-n", "--limit", type=int, default=15, help="Max recent requests to display (default: 15)")
    p_stats.add_argument("--json", action="store_true", help="Output raw JSON from /stats")
    p_doc = sub.add_parser("doctor", help="Audit Ollama engine optimizations (Flash Attention, KV q8_0, num_ctx) and smart pools")
    p_doc.add_argument("--fix", action="store_true", help="Interactively apply missing Ollama systemd drop-ins on remote SSH nodes")
    p_mode = sub.add_parser("mode", help="Inspect or switch parent/child orchestration mode (parent-first | offload)")
    p_mode.add_argument(
        "orchestration_mode",
        nargs="?",
        choices=VALID_ORCHESTRATION_MODES,
        help="parent-first (interactive loop on parent, delegate heavy tasks) or offload (free parent GPU, route to children)",
    )
    sub.add_parser("logs", help="Show recent log entries")

    p_auto = sub.add_parser("auto", help="Probe node hardware/models and recommend or apply Zero-Swap roles & smart pools")
    p_auto.add_argument("--apply", action="store_true", help="Write recommended roles, backend tuning, and pools to config.json")
    p_auto.add_argument("--replace", action="store_true", help="Replace existing roles/pools instead of merging")
    p_auto.add_argument("--multi-model", action="store_true", help="Expose multiple roles per GPU instead of Zero-Swap pinning")
    p_auto.add_argument("--bench", action="store_true", help="Run a quick 12-token speed probe per node to rank pools")

    p_sync = sub.add_parser("sync", help="One-command sync: optional --auto -> bake num_ctx -> sync & reload OpenCode")
    p_sync.add_argument("--auto", action="store_true", help="Also run hardware/model auto-configuration before syncing")
    p_sync.add_argument("--replace", action="store_true", help="With --auto, replace existing roles/pools instead of merging")
    p_sync.add_argument("--multi-model", action="store_true", help="With --auto, expose multiple roles per GPU instead of Zero-Swap")
    p_sync.add_argument("--bench", action="store_true", help="With --auto, run a quick speed probe per node")
    p_sync.add_argument("--no-ctx", action="store_true", help="Skip baking num_ctx Ollama model variants")
    p_sync.add_argument("--no-opencode", action="store_true", help="Skip syncing OpenCode configuration")
    p_sync.add_argument("--config-dir", help="Custom OpenCode config directory")
    p_sync.add_argument("--hybrid", action="store_true", help="Sync OpenCode in hybrid mode (keep cloud primary)")
    p_sync.add_argument("--local-primary", action="store_true", help="Force llm-stack as OpenCode primary model")
    p_sync.add_argument("--keep-default-model", action="store_true", help="Do not modify OpenCode default model")
    p_sync.add_argument("--no-reload", action="store_true", help="Skip calling 'opencode reload' after syncing")
    p_sync.add_argument("--dry-run", action="store_true", help="Preview changes without modifying models or configs")

    p_upg = sub.add_parser(
        "upgrade",
        help="Discover stronger hardware-fitted LLMs on ollama.com, pull, smoke-test (tools + VRAM), and promote",
    )
    p_upg.add_argument("--check", action="store_true", help="Only check for stronger models without pulling")
    p_upg.add_argument("--yes", "-y", action="store_true", help="Pull, smoke-test, and promote without interactive prompt")
    p_upg.add_argument("--node", help="Restrict upgrade check/install to a single node name")
    p_upg.add_argument("--prune", action="store_true", help="Delete superseded models after verified promotion")
    p_upg.add_argument("--min-free-gb", type=float, default=None, help="Minimum free disk space (GB) to keep after pull (default: 15)")
    p_upg.add_argument("--offline", action="store_true", help="Use curated local catalog only without querying ollama.com")
    p_upg.add_argument("--force", action="store_true", help="Clear previous failed-candidate cooldowns before checking")
    p_upg.add_argument("--background", action="store_true", help=argparse.SUPPRESS)

    p_warm = sub.add_parser("warmup", help="Preload roles into memory")
    p_warm.add_argument("roles", nargs="*")

    p_test = sub.add_parser("test", help="Run timed tok/s benchmarks through the unified router")
    p_test.add_argument("roles", nargs="*")

    p_ask = sub.add_parser("ask", help="Ask a prompt (optionally prefixed with a role, pool, or <node>/<model>)")
    p_ask.add_argument("prompt", nargs="*", help="[role|pool] <prompt...> (defaults to auto; also reads piped stdin)")

    p_del = sub.add_parser("delegate", help="Multi-agent workflow (auto-architect -> auto-code)")
    p_del.add_argument("task", nargs="+")

    p_rev = sub.add_parser(
        "review",
        help="Smart parallel multi-GPU code review (auto-detects diff/branch/commit/files)",
    )
    p_rev.add_argument("files", nargs="*", help="File(s), dir(s), git branch/commit/range, or '-' for stdin (omit for auto-git)")
    p_rev.add_argument("--fast", action="store_true", help="Fast single-GPU review on primary node")
    p_rev.add_argument("--deep", action="store_true", help="Prefer larger models (14B+/30B MoE) even if slower")
    p_rev.add_argument("--diff", action="store_true", help="Force reviewing current uncommitted git diff")
    p_rev.add_argument("--branch", help="Force git diff against a base branch/ref (git diff <ref>...HEAD)")
    p_rev.add_argument("--commit", help="Force reviewing a specific git commit patch (git show <rev>)")
    p_rev.add_argument("--ext", nargs="+", help="Filter directory files by extension (e.g. --ext py sh)")
    p_rev.add_argument(
        "--synth-role",
        help="Force a specific role or <node>/<model> for final ground-truth synthesis (e.g. laptop-deep, architect-14b)",
    )
    p_rev.add_argument("--no-static", action="store_true", help="Disable static analysis pre-pass (ast/ruff/shellcheck/json)")
    p_rev.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Target characters per review chunk (default: auto-sized from active reviewers' num_ctx)",
    )
    p_rev.add_argument(
        "--max-chunks",
        type=int,
        default=24,
        help="Maximum number of chunks to dispatch in chunked mode (0 = unlimited, default: 24)",
    )
    p_rev.add_argument(
        "--no-chunk",
        action="store_true",
        help="Disable automatic chunking and truncate/skip to a single prompt",
    )
    p_rev.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Legacy alias for --chunk-size (or single-prompt budget with --no-chunk)",
    )
    p_rev.add_argument("--list-files", action="store_true", help="Preview matched files and chunk plan without calling models")
    p_rev.add_argument("--roles", nargs="+", help="Force specific roles or <node>/<model> targets")
    p_rev.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per review (default: unlimited)")
    p_rev.add_argument("--focus", default="", help="Extra review instructions or focus area")
    p_rev.add_argument("--raw", action="store_true", help="Also print each node's raw review")
    p_rev.add_argument("--no-synth", action="store_true", help="Skip merged synthesis")
    p_rev.add_argument("--think", action="store_true", help="Enable extended thinking on reasoning models (needs larger --max-tokens)")
    p_rev.add_argument("--save", help="Save the review report to a Markdown file")

    p_fix = sub.add_parser(
        "fix",
        help="Generate safe SEARCH/REPLACE fixes from the last review (or --from / --instruction) with diff preview",
    )
    p_fix.add_argument("files", nargs="*", help="File(s), directory(ies), or a saved review report (defaults to last review targets)")
    p_fix.add_argument("--from", dest="from_file", help="Path to a saved review file (or '-' for stdin; defaults to last review)")
    p_fix.add_argument("--instruction", "-i", default="", help="Direct fix instruction (optional if using a review)")
    p_fix.add_argument("--role", help="Force a specific role or <node>/<model> (default: auto-selected coder)")
    p_fix.add_argument("--deep", action="store_true", help="Prefer larger models (14B+) when auto-selecting")
    p_fix.add_argument("--ext", nargs="+", help="Filter directory files by extension (e.g. --ext py)")
    p_fix.add_argument("--max-chars", type=int, default=40000, help="Max file size in characters (default: 40000)")
    p_fix.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per file (default: unlimited)")
    p_fix.add_argument("--dry-run", action="store_true", help="Preview diffs only without modifying files")
    p_fix.add_argument("--patch", help="Write unified diff to a patch file (compatible with git apply)")
    p_fix.add_argument("--yes", "-y", action="store_true", help="Apply edits without interactive confirmation")
    p_fix.add_argument("--force", action="store_true", help="Allow --yes even if syntax validation warns")
    p_fix.add_argument("--raw", action="store_true", help="Print raw model output if no SEARCH/REPLACE blocks matched")

    p_node = sub.add_parser("node", help="Add, remove, enable, or disable machines")
    nsub = p_node.add_subparsers(dest="node_cmd")

    nsub.add_parser("list", help="List all configured machines")

    p_nadd = nsub.add_parser("add", help="Add a new machine (via SSH tunnel or direct HTTP URL)")
    p_nadd.add_argument("name", help="Short machine name (e.g. gpu2, mac, server)")
    p_nadd.add_argument("--ssh", help="~/.ssh/config alias or user@host (creates an SSH tunnel)")
    p_nadd.add_argument("--ssh-port", type=int, help="SSH port if different from 22")
    p_nadd.add_argument("--remote-port", type=int, default=11434, help="Remote Ollama port (default: 11434)")
    p_nadd.add_argument("--local-port", type=int, help="Local tunnel port (default: auto >= 11435)")
    p_nadd.add_argument("--url", help="Direct HTTP URL (e.g. http://192.168.1.50:11434 or :8080 for llama-server)")
    p_nadd.add_argument("--ssh-host", help="Optional SSH alias alongside --url so hardware/disk/doctor probes still work")
    p_nadd.add_argument("--engine", choices=VALID_ENGINES, default="ollama", help="Backend inference engine: ollama (default) or llama.cpp")
    p_nadd.add_argument("--desc", default="", help="Human-readable machine description")
    p_nadd.add_argument("--replace", action="store_true", help="Overwrite if the node already exists")
    p_nadd.add_argument("--connect", action="store_true", help="Open tunnel even if router is stopped")
    p_nadd.add_argument("--auto", action="store_true", help="Automatically probe, configure roles/pools, bake num_ctx, and sync OpenCode")

    p_ndir = nsub.add_parser(
        "direct",
        help="Migrate an SSH-tunneled node to direct LAN HTTP with strict firewall filtering (keeps ssh_host for probes)",
    )
    p_ndir.add_argument("name", help="Name of the existing remote node (e.g. lou, nwi-laptop)")
    p_ndir.add_argument("--ip", help="Override remote LAN/WireGuard IP (default: auto-resolved from ssh_host)")
    p_ndir.add_argument("--port", type=int, help="Remote Ollama/llama-server port (default: node's remote_port or 11434)")
    p_ndir.add_argument("--allow-ip", help="Parent IP allowed through remote firewall (default: auto-detected local route IP)")
    p_ndir.add_argument("--vulkan", action="store_true", help="Enable OLLAMA_VULKAN=1 for AMD GPU acceleration")
    p_ndir.add_argument("--skip-remote", action="store_true", help="Only update config.json without modifying remote systemd/firewall")
    p_ndir.add_argument("--dry-run", action="store_true", help="Print the remote setup command and config changes without applying")

    p_nprov = nsub.add_parser(
        "provision",
        help="Auto-install & configure llama-server or Ollama on a remote machine over SSH from this host",
    )
    p_nprov.add_argument("name", help="Node name (existing node like lou/nwi-laptop, or a new machine name)")
    p_nprov.add_argument("--ssh", help="SSH alias or user@host (optional if node already exists with ssh_host)")
    p_nprov.add_argument("--ssh-port", type=int, help="SSH port if different from 22")
    p_nprov.add_argument("--engine", choices=VALID_ENGINES, default="llama.cpp", help="Engine to install: llama.cpp (default) or ollama")
    p_nprov.add_argument("--tier", choices=("agent", "coder", "deep", "fast"), help="Override auto-detected hardware tier")
    p_nprov.add_argument("--hf", help="Override Hugging Face GGUF for llama.cpp (e.g. unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M)")
    p_nprov.add_argument("--alias", help="Override served model alias for llama.cpp")
    p_nprov.add_argument("--ctx", type=int, help="Override context window (-c) for llama.cpp")
    p_nprov.add_argument("--model", help="Override Ollama model to pull when --engine ollama")
    p_nprov.add_argument("--ip", help="Override remote LAN/VPN IP")
    p_nprov.add_argument("--port", type=int, help="Remote server port (default: 8080 for llama.cpp, 11434 for ollama)")
    p_nprov.add_argument("--allow-ip", help="Parent IP allowed through remote firewall (default: auto-detected)")
    p_nprov.add_argument("--vulkan", action="store_true", help="Force Vulkan acceleration on AMD nodes")
    p_nprov.add_argument("--rebuild", action="store_true", help="Force rebuilding llama-server even if already installed")
    p_nprov.add_argument("--keep-ollama", action="store_true", help="Do not disable Ollama when provisioning llama.cpp")
    p_nprov.add_argument("--no-sync", action="store_true", help="Skip automatic OpenCode re-sync after provisioning")
    p_nprov.add_argument("--dry-run", action="store_true", help="Probe remote hardware and preview the full provisioning script")

    p_nrm = nsub.add_parser("remove", help="Remove a machine and close its tunnel")
    p_nrm.add_argument("name", help="Name of the machine to remove")
    p_nrm.add_argument("--keep-roles", action="store_true", help="Keep roles pointing to this machine")
    p_nrm.add_argument("--force", action="store_true", help="Allow removing the parent node (e.g. 'local')")

    p_nen = nsub.add_parser("enable", help="Re-enable a disabled machine")
    p_nen.add_argument("name")

    p_ndis = nsub.add_parser("disable", help="Temporarily disable a machine (keeps config)")
    p_ndis.add_argument("name")

    p_role = sub.add_parser("role", help="Manage role aliases (e.g. code-fast, architect-14b)")
    rsub = p_role.add_subparsers(dest="role_cmd")

    rsub.add_parser("list", help="List all roles")

    p_radd = rsub.add_parser("add", help="Add or update a role")
    p_radd.add_argument("role", help="Role name (e.g. chat-mac, big-32b)")
    p_radd.add_argument("node", help="Target machine name (e.g. local, gpu2, laptop)")
    p_radd.add_argument("model", help="Exact Ollama model name on that machine")
    p_radd.add_argument("--ctx", type=int, default=8192, help="Default num_ctx context length (default: 8192)")
    p_radd.add_argument("--desc", default="", help="Role description")

    p_rrm = rsub.add_parser("remove", help="Remove a role")
    p_rrm.add_argument("role")

    p_pool = sub.add_parser("pool", help="Manage load-balanced pools with automatic failover")
    psub = p_pool.add_subparsers(dest="pool_cmd")

    psub.add_parser("list", help="List all configured pools")

    p_padd = psub.add_parser("add", help="Add or update a load-balanced pool")
    p_padd.add_argument("pool", help="Pool name (e.g. auto-code, auto-fast)")
    p_padd.add_argument("targets", nargs="+", help="Ordered list of role names or <node>/<model> targets")
    p_padd.add_argument(
        "--strategy",
        choices=VALID_POOL_STRATEGIES,
        default="least-busy",
        help="Routing strategy: least-busy (default), round-robin, failover, fastest, or smart",
    )
    p_padd.add_argument("--desc", default="", help="Pool description")

    p_prm = psub.add_parser("remove", help="Remove a pool")
    p_prm.add_argument("pool")

    p_mod = sub.add_parser("model", help="Inspect installed models and bake num_ctx variants for /v1 clients")
    msub = p_mod.add_subparsers(dest="model_cmd")
    msub.add_parser("list", help="List installed models and baked num_ctx per online node")
    p_msync = msub.add_parser("sync-ctx", help="Create baked Ollama model variants matching each role's options.num_ctx")
    p_msync.add_argument("--role", help="Only sync a single role")
    p_msync.add_argument("--update-config", action="store_true", help="Update config.json roles to point to baked variants")
    p_msync.add_argument("--dry-run", action="store_true", help="Preview model creations without calling /api/create")

    p_oc = sub.add_parser("opencode", help="Configure OpenCode to use llm-stack (provider, subagents, global skill)")
    osub = p_oc.add_subparsers(dest="opencode_cmd")

    for oc_alias in ("init", "sync"):
        p_oi = osub.add_parser(
            oc_alias,
            help="Install or sync OpenCode provider config, subagents, and global skill",
        )
        p_oi.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")
        p_oi.add_argument("--model", help="Override default primary model/pool under llm-stack")
        p_oi.add_argument("--small-model", help="Override small_model/pool under llm-stack")
        p_oi.add_argument("--plan-model", help="Override agent.plan model/pool under llm-stack")
        mode_grp = p_oi.add_mutually_exclusive_group()
        mode_grp.add_argument(
            "--keep-default-model",
            action="store_true",
            help="Only register provider/agents/commands/skill without changing default model or small_model",
        )
        mode_grp.add_argument(
            "--hybrid",
            action="store_true",
            help="Hybrid mode: keep primary cloud model, offload small_model/titles, subagents & /review to llm-stack",
        )
        mode_grp.add_argument(
            "--local-primary",
            action="store_true",
            help="Force llm-stack as primary model even if a cloud model is already configured",
        )
        p_oi.add_argument("--no-agents", action="store_true", help="Skip installing Markdown agents")
        p_oi.add_argument("--no-commands", action="store_true", help="Skip installing OpenCode slash commands (/review, /stack)")
        p_oi.add_argument("--no-skill", action="store_true", help="Skip installing the global llm-stack skill")
        p_oi.add_argument("--no-reload", action="store_true", help="Skip calling 'opencode reload' after syncing")
        perm_grp = p_oi.add_mutually_exclusive_group()
        perm_grp.add_argument(
            "--no-permissions",
            action="store_true",
            help="Skip installing safe default permission rules in opencode.json",
        )
        perm_grp.add_argument(
            "--reset-permissions",
            action="store_true",
            help="Overwrite existing permission rules in opencode.json with safe defaults",
        )
        p_oi.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")

    p_os = osub.add_parser("status", help="Check OpenCode integration status")
    p_os.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")

    p_op = osub.add_parser(
        "prepare",
        help="Wake online machines, optimize Zero-Swap pools for available GPUs, and sync OpenCode",
    )
    p_op.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")
    p_op.add_argument("--force", action="store_true", help="Force re-sync even if online topology is unchanged")
    p_op.add_argument("--quiet", "-q", action="store_true", help="Suppress status banner output")
    p_op.add_argument("--no-upgrade", action="store_true", help="Skip triggering background auto-upgrade check")
    p_op.add_argument("--no-reload", action="store_true", help="Skip calling 'opencode reload'")

    p_ol = osub.add_parser(
        "launch",
        help="Prepare the strongest available multi-machine config and launch OpenCode directly",
    )
    p_ol.add_argument("--config-dir", help="OpenCode config directory (default: ~/.config/opencode)")
    p_ol.add_argument("--force", action="store_true", help="Force re-sync even if online topology is unchanged")
    p_ol.add_argument("--quiet", "-q", action="store_true", help="Suppress status banner output")
    p_ol.add_argument("--no-upgrade", action="store_true", help="Skip triggering background auto-upgrade check")
    p_ol.add_argument("opencode_args", nargs=argparse.REMAINDER, help="Arguments forwarded to 'opencode'")

    osub.add_parser("wrapper", help="Print a bash/zsh wrapper function that dynamically optimizes llm-stack before opencode")

    return p


def _missing_subcommand(parser, cmd_name):
    try:
        parser.parse_args([cmd_name, "--help"])
    except SystemExit:
        pass
    sys.exit(2)


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.cmd == "start":
            cmd_start()
        elif args.cmd == "stop":
            cmd_stop()
        elif args.cmd == "restart":
            cmd_stop()
            time.sleep(0.8)
            cmd_start()
        elif args.cmd == "status":
            cmd_status()
        elif args.cmd == "stats":
            cmd_stats(args)
        elif args.cmd == "doctor":
            cmd_doctor(fix=getattr(args, "fix", False))
        elif args.cmd == "mode":
            cmd_mode(args.orchestration_mode)
        elif args.cmd == "auto":
            if not cmd_auto(args):
                sys.exit(1)
        elif args.cmd == "sync":
            if not cmd_sync(args):
                sys.exit(1)
        elif args.cmd == "upgrade":
            if not cmd_upgrade(args):
                sys.exit(1)
        elif args.cmd == "logs":
            cmd_logs()
        elif args.cmd == "warmup":
            cmd_warmup(args.roles)
        elif args.cmd == "test":
            cmd_test(args.roles)
        elif args.cmd == "ask":
            cmd_ask(args.prompt)
        elif args.cmd == "delegate":
            cmd_delegate(args.task)
        elif args.cmd == "review":
            cmd_review(args)
        elif args.cmd == "fix":
            cmd_fix(args)
        elif args.cmd == "node":
            if args.node_cmd == "list":
                cmd_node_list()
            elif args.node_cmd == "add":
                cmd_node_add(args)
            elif args.node_cmd == "direct":
                cmd_node_direct(args)
            elif args.node_cmd == "provision":
                cmd_node_provision(args)
            elif args.node_cmd == "remove":
                cmd_node_remove(args)
            elif args.node_cmd == "enable":
                cmd_node_toggle(args.name, True)
            elif args.node_cmd == "disable":
                cmd_node_toggle(args.name, False)
            else:
                _missing_subcommand(parser, "node")
        elif args.cmd == "role":
            if args.role_cmd == "list":
                cmd_role_list()
            elif args.role_cmd == "add":
                cmd_role_add(args)
            elif args.role_cmd == "remove":
                cmd_role_remove(args)
            else:
                _missing_subcommand(parser, "role")
        elif args.cmd == "pool":
            if args.pool_cmd == "list":
                cmd_pool_list()
            elif args.pool_cmd == "add":
                cmd_pool_add(args)
            elif args.pool_cmd == "remove":
                cmd_pool_remove(args)
            else:
                _missing_subcommand(parser, "pool")
        elif args.cmd == "model":
            if args.model_cmd == "list":
                cmd_model_list()
            elif args.model_cmd == "sync-ctx":
                cmd_model_sync_ctx(args)
            else:
                _missing_subcommand(parser, "model")
        elif args.cmd == "opencode":
            if args.opencode_cmd in ("init", "sync"):
                cmd_opencode_init(args)
            elif args.opencode_cmd == "status":
                cmd_opencode_status(args)
            elif args.opencode_cmd == "prepare":
                cmd_opencode_prepare(args)
            elif args.opencode_cmd == "launch":
                cmd_opencode_launch(args)
            elif args.opencode_cmd == "wrapper":
                cmd_opencode_wrapper()
            else:
                _missing_subcommand(parser, "opencode")
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print(file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
