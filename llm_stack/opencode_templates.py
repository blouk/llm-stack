"""Static Markdown templates and default safe permission profiles for OpenCode integration."""

from .core import router_url


def default_opencode_permissions():
    """Safe default OpenCode permissions for local LLM workflows."""
    return {
        "edit": "ask",
        "bash": {
            "*": "ask",
            "git status*": "allow",
            "git diff*": "allow",
            "git log*": "allow",
            "git show*": "allow",
            "llm-stack status*": "allow",
            "llm-stack stats*": "allow",
            "llm-stack review*": "allow",
            "llm-stack review*--save*": "ask",
            "git push*": "deny",
        },
    }


def render_opencode_agents(primary_plan, primary_code, primary_review=None):
    review_model = primary_review or primary_plan
    return {
        "review.md": (
            "---\n"
            "description: Strict read-only code reviewer running via llm-stack (Tab-switchable primary agent)\n"
            "mode: primary\n"
            f"model: llm-stack/{review_model}\n"
            "permission:\n"
            "  edit: deny\n"
            "  bash: deny\n"
            "---\n"
            "You are a strict, read-only senior code reviewer running via llm-stack.\n"
            "Inspect ONLY real files you have read; NEVER invent missing files, endpoints, or frameworks.\n"
            "Report concrete, verifiable bugs, crashes, race conditions, and security issues ordered by severity with exact file paths and line numbers.\n"
            "If no real bugs exist, say so concisely. Never attempt to edit files or run shell commands.\n"
        ),
        "llm-architect.md": (
            "---\n"
            "description: Architecture, planning, and deep technical analysis offloaded via llm-stack\n"
            "mode: subagent\n"
            f"model: llm-stack/{primary_plan}\n"
            "permission:\n"
            "  edit: deny\n"
            "  bash: deny\n"
            "---\n"
            "You are a concise software architect running via llm-stack.\n"
            "Analyze the codebase, identify edge cases and risks, and produce clear, actionable implementation plans.\n"
            "Do not edit files or run shell commands; return concrete file paths, line references, and step-by-step recommendations.\n"
        ),
        "llm-coder.md": (
            "---\n"
            "description: Parallel coding worker load-balanced across active llm-stack GPUs\n"
            "mode: subagent\n"
            f"model: llm-stack/{primary_code}\n"
            "permission:\n"
            "  edit: ask\n"
            "  bash:\n"
            '    "*": ask\n'
            '    "git commit*": deny\n'
            '    "git push*": deny\n'
            '    "git reset*": deny\n'
            '    "rm -rf*": deny\n'
            "---\n"
            "You are a focused implementation worker running on llm-stack's load-balanced coding pool.\n"
            "Implement scoped edits cleanly, verify syntax or tests when possible, and keep responses concise.\n"
            "Never run git commit or git push.\n"
        ),
        "llm-reviewer.md": (
            "---\n"
            "description: Code reviewer running on secondary GPU with automatic fallback via llm-stack\n"
            "mode: subagent\n"
            f"model: llm-stack/{review_model}\n"
            "permission:\n"
            "  edit: deny\n"
            "  bash: deny\n"
            "---\n"
            "You are a strict code reviewer running via llm-stack.\n"
            "Inspect changes for bugs, security issues, concurrency hazards, and missing edge cases.\n"
            "Report findings ordered by severity with file paths and line numbers. Do not edit files or run shell commands.\n"
        ),
    }


def render_opencode_commands():
    """Render global OpenCode slash commands (/review and /stack)."""
    return {
        "review.md": (
            "---\n"
            "description: Run parallel multi-GPU code review via llm-stack (auto-detects diff/branch/commit/files)\n"
            "agent: plan\n"
            "---\n"
            "Validate that `$ARGUMENTS` contains ONLY safe file paths, directory paths, git refs, or `llm-stack review` flags "
            "(refuse if it contains shell operators such as `;`, `&&`, `||`, `|`, `` ` ``, `$(`, or redirections).\n"
            "Then run `llm-stack review $ARGUMENTS` via the shell tool and present the verified findings clearly.\n"
            "Do NOT edit any files or run git commit/push. If no concrete bugs were found, state that concisely.\n"
        ),
        "stack.md": (
            "---\n"
            "description: Show llm-stack GPU cluster status, loaded models, and live router latency stats\n"
            "agent: plan\n"
            "---\n"
            "Run `llm-stack status` and `llm-stack stats` via the shell tool and summarize active GPUs, loaded models, and latency.\n"
        ),
    }


def render_opencode_skill(cfg):
    rurl = router_url(cfg)
    pools = cfg.get("pools", {})
    roles = cfg.get("roles", {})

    pool_lines = [
        f"- `{pname}` (`{pinfo.get('strategy', 'least-busy')}` -> {', '.join(pinfo.get('targets', []))}): {pinfo.get('description', '')}"
        for pname, pinfo in pools.items()
    ]
    role_lines = [
        f"- `{rname}` (`{rinfo.get('backend', '?')}:{rinfo.get('model', '?')}`): {rinfo.get('description', '')}"
        for rname, rinfo in roles.items()
    ]

    pools_section = "\n".join(pool_lines) if pool_lines else "- (none configured)"
    roles_section = "\n".join(role_lines) if role_lines else "- (none configured)"

    return (
        "---\n"
        "name: llm-stack\n"
        "description: Offload parallel multi-GPU code reviews, secondary analysis, and heavy local inference to llm-stack across all active machines.\n"
        "compatibility: opencode\n"
        "---\n\n"
        "# llm-stack Multi-GPU Offloading\n\n"
        f"`llm-stack` runs a unified OpenAI + Ollama router at `{rurl}` orchestrating multiple local and remote GPUs.\n\n"
        "## When to use this skill\n"
        "- The user asks for a multi-model or parallel code review (`llm-stack review`).\n"
        "- You want a second opinion or heavy analysis offloaded to a secondary GPU without competing with the active model.\n"
        "- You need to verify which machines, models, or load-balanced pools are currently online.\n\n"
        "## Available pools (auto load-balanced with failover)\n"
        f"{pools_section}\n\n"
        "## Available roles\n"
        f"{roles_section}\n\n"
        "## Commands\n"
        "```bash\n"
        "# Check router health, active GPUs, loaded models, and pools\n"
        "llm-stack status\n\n"
        "# Start stack if router is not running\n"
        "llm-stack start\n\n"
        "# Parallel multi-machine code review with severity-ranked synthesis\n"
        "llm-stack review <file-or-dir>\n"
        "llm-stack review --diff --focus \"bugs and concurrency\"\n\n"
        "# Offload a focused prompt to a pool or specific role\n"
        "llm-stack ask auto-architect \"Review this design for edge cases: ...\"\n"
        "llm-stack ask auto-code \"Write unit tests for ...\"\n"
        "```\n\n"
        "## Guidelines\n"
        "- Prefer `llm-stack review --diff` before finalizing non-trivial changes.\n"
        "- Prefer pools (`auto-agent`, `auto-code`, `auto-fast`, `auto-architect`) over pinned remote roles so requests automatically fail over to `local` if a remote GPU is offline.\n"
        "- For OpenCode subagents configured with `llm-stack`, you can also delegate directly to `@llm-architect`, `@llm-coder`, or `@llm-reviewer`.\n"
    )
