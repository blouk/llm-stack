# llm-stack

Zero-dependency multi-machine **Ollama** router and CLI (Python 3 stdlib only).

Turn multiple local, SSH, or LAN machines into **one unified OpenAI (`/v1`) + Ollama (`/api`) endpoint** at `http://127.0.0.1:11400`, with role routing, latency-aware pools, automatic failover, SSH tunnel auto-reconnect, OpenCode integration, and parallel multi-GPU code reviews.

```text
OpenCode / Continue / Cline / curl / CLI
                 │
                 ▼
   llm-stack router (127.0.0.1:11400)
     ├── local      -> RTX 3060 Ti  (127.0.0.1:11434)
     ├── gpu2 (SSH) -> RX 5600 XT   (127.0.0.1:11435 -> ssh gpu2:11434)
     └── laptop     -> iGPU + RAM   (127.0.0.1:11436 -> ssh laptop:11434)
```

---

## 1. Quick Start

```bash
# Install the CLI into your PATH
chmod +x llm-stack router.py cli.py
ln -sf "$(pwd)/llm-stack" ~/.local/bin/llm-stack

# Start with local Ollama + router
llm-stack start

# Add a remote GPU over an encrypted SSH tunnel (hot-reload, no restart needed)
llm-stack node add gpu2 --ssh user@192.168.1.50 --desc "Secondary Linux GPU"

# Define roles and a load-balanced pool with automatic failover
llm-stack role add code-fast local qwen2.5-coder:7b --ctx 16384
llm-stack role add gpu2-7b   gpu2  qwen2.5-coder:7b --ctx 8192
llm-stack pool add auto-code code-fast gpu2-7b --strategy fastest

# Check everything is online
llm-stack status
```

> `config.json`, `run/`, and `logs/` are gitignored so personal hostnames and runtime files are never committed.

---

## 2. Real-World Workflows

### Review changes before committing (and apply safe fixes)

```bash
# 1. Review your current git diff with a specific focus
llm-stack review --diff --focus "race conditions and error handling"

# Or review a full feature branch or a single commit
llm-stack review --branch main
llm-stack review --commit HEAD~1

# 2. Preview safe SEARCH/REPLACE fixes from the saved review (run/last-review.md)
llm-stack fix --dry-run

# 3. Export a git-apply patch or apply interactively with syntax checks
llm-stack fix --patch fixes.patch
llm-stack fix
```

Before calling any LLM, `llm-stack review` automatically runs local static checks (`ast.parse`, `json.loads`, `bash -n`, plus `ruff` and `shellcheck` if installed) and injects those verified diagnostics into the review.

---

### Full-repo multi-GPU chunked code review

Large files and directories are automatically split along function/class boundaries (with line overlap and AST symbol outlines), distributed via dynamic work-stealing across all online GPUs, and verified against verbatim code excerpts during synthesis:

```bash
# Preview the chunk plan before running any model
llm-stack review . --list-files

# Run across all active GPUs (fast GPUs automatically rescue slow stragglers)
llm-stack review .

# Fast 7B scan across GPUs + stronger model for final ground-truth synthesis
llm-stack review . --synth-role architect-14b
```

Example output:

```text
=== DYNAMIC REVIEW (3 active nodes | CHUNKED (14 chunks @ 17076 chars)) ===
Dispatching 14 chunks across 3 node(s) (dynamic work-stealing)...
  [1/14]  [OK] local (code-fast) | cli.py (lines 1-397)  | 6 tok @ 84.3 tok/s (2.5s)
  ...
  [13/14] [OK] local (code-fast) | cli.py (lines 388-758) [rescued from lou] | 6 tok @ 86.3 tok/s (2.1s)
  [14/14] [OK] local (code-fast) | cli.py (lines 749-1046) [rescued from nwi-laptop] | 6 tok @ 85.3 tok/s (2.1s)

================ CHUNKED SYNTHESIS (via local / code-fast) ================
No concrete bugs were found.
```

---

### Connect OpenCode (with real `num_ctx` and safe permissions)

Ollama ignores `options.num_ctx` on its OpenAI `/v1/chat/completions` endpoint. Bake your configured context sizes into lightweight Ollama model aliases first (zero duplicate weights on disk), then initialize OpenCode:

```bash
# 1. Bake each role's num_ctx into Ollama variants and update config.json
llm-stack model sync-ctx --dry-run
llm-stack model sync-ctx --update-config

# 2. Configure ~/.config/opencode/opencode.json, subagents, and global skill
llm-stack opencode init
llm-stack opencode status
```

`llm-stack opencode init` installs safe defaults out of the box:
- Main agent: `edit: ask`, `bash: ask` (read-only `git status/diff/log` allowed), **`git push*: deny`**.
- `@llm-reviewer` & `@llm-architect`: strictly read-only (`edit: deny`, `bash: deny`).
- `@llm-coder`: `edit: ask`, `git commit*/push*/reset*` denied.
- Use `--keep-default-model` if you want to keep a cloud model as your primary OpenCode orchestrator and only offload subagents to `llm-stack`.

---

### Call from any OpenAI client, Python SDK, or `curl`

Point any OpenAI-compatible tool (Continue, Cline, Roo Code, Open WebUI, OpenAI SDK) to `http://127.0.0.1:11400/v1` with any non-empty API key (e.g. `local`):

```bash
# Route through a load-balanced pool
curl -s http://127.0.0.1:11400/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto-code",
    "messages": [{"role": "user", "content": "Write a Python retry decorator with exponential backoff"}]
  }' | jq -r '.choices[0].message.content'
```

You can pass any **pool** (`auto-code`), **role** (`code-fast`), or **explicit `<node>/<model>`** (`gpu2/qwen2.5-coder:14b`) as `"model"`.

---

### Monitor live latency and cluster health

```bash
llm-stack status    # Online nodes, loaded VRAM models, roles, and pools
llm-stack stats     # Live EMA TTFT/latency, request/error counts, and recent routed calls
llm-stack test      # Run tok/s benchmarks through the router
```

Example `llm-stack stats` output:

```text
=== LLM STACK ROUTER STATS (uptime 01:12:04) ===
--- Backends ---
  NODE           STATE    INFL   REQS  ERRS  EMA_TTFT   EMA_LAT  LAST MODEL
  local          ON          0     42     0     0.18s     1.92s  qwen2.5-coder:7b-16k
  lou            ON          0      7     0     1.40s     9.85s  qwen2.5-coder:14b-8k
  nwi-laptop     ON          0      3     1     2.10s    18.40s  glm-4.7-flash:16k
```

The router also runs a background SSH watchdog (configurable via `LLM_STACK_WATCHDOG_INTERVAL`, default `30s`) that automatically reopens dropped SSH tunnels after sleep or network blips (using `autossh` if installed).

---

## 3. Command Reference

| Group | Commands |
| --- | --- |
| **Lifecycle** | `start`, `stop`, `restart`, `status`, `stats [-n N] [--json]`, `logs`, `warmup`, `test` |
| **Nodes** | `node list`, `node add <name> (--ssh <host> \| --url <http>)`, `node enable\|disable\|remove <name>` |
| **Roles** | `role list`, `role add <role> <node> <model> [--ctx N]`, `role remove <role>` |
| **Pools** | `pool list`, `pool add <pool> <targets...> [--strategy least-busy\|fastest\|failover\|round-robin]`, `pool remove <pool>` |
| **Models** | `model list`, `model sync-ctx [--role R] [--dry-run] [--update-config]` |
| **OpenCode** | `opencode init\|sync [--keep-default-model] [--reset-permissions] [--dry-run]`, `opencode status`, `opencode wrapper` |
| **Workflows** | `ask <role> <prompt>`, `review <paths...> [--diff\|--branch\|--commit] [--deep] [--synth-role R] [--list-files]`, `fix [paths\|report] [--dry-run\|--patch]`, `delegate <task>` |

---

## 4. Architecture & Tests

```text
router.py            # Multi-machine OpenAI (/v1) + Ollama (/api) HTTP router, metrics & SSH watchdog
cli.py               # CLI entry point and argument parser
llm_stack/
  core.py            # Config, HTTP helpers, port finder, PID reuse guard
  nodes.py           # Lifecycle, node/role/pool CRUD, model sync-ctx, stats & logs
  opencode.py        # OpenCode provider, safe permissions, subagents & global skill
  chat.py            # Streaming chat, warmup, benchmark, ask & delegate
  review.py          # Chunked multi-GPU review, AST outlines, static pre-pass & ground-truth synthesis
  fix.py             # Safe SEARCH/REPLACE fixer with syntax checks & diff preview
tests/               # Zero-dependency stdlib unittest suite
```

Run the unit test suite (zero external dependencies):

```bash
python3 -m unittest discover -s tests -v
```
