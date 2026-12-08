# llm-stack

Zero-dependency multi-machine **Ollama** router and CLI (Python 3 stdlib only) exposing a single unified endpoint compatible with both the **OpenAI API (`/v1`)** and the **Ollama API (`/api`)**.

Orchestrate multiple local and remote Ollama instances (via encrypted SSH tunnels or direct LAN HTTP endpoints), route requests by role, and run dynamic parallel multi-machine code reviews.

## Features

- **Unified API endpoint** on `http://127.0.0.1:11400` with full streaming (SSE & NDJSON), compatible with OpenAI clients (Continue, Cline, Roo Code, Open WebUI, OpenAI SDK) and native Ollama clients.
- **Role-based, pool-based & explicit routing**: call logical roles (`code-fast`, `chat-general`, `architect-14b`, …), load-balanced pools with automatic failover (`auto-agent`, `auto-code`, `auto-fast`, …), or target any backend directly with `<node>/<model>`.
- **OpenCode integration** (`llm-stack opencode init`): automatically configures OpenCode with a unified `llm-stack` provider, safe default permissions (`edit: ask`, `bash: ask`, `git push: deny`), load-balanced defaults (`model`, `small_model`, `agent.plan`), Markdown subagents (`@llm-architect`, `@llm-coder`, `@llm-reviewer`), and a global skill.
- **Dynamic hot-plug node management**: add, disable, re-enable, or remove machines without restarting the router, with automatic local port allocation for SSH tunnels.
- **Dynamic parallel multi-machine code review** (`llm-stack review`): automatically discovers all online machines, assigns complementary review lenses in parallel across available GPUs, and synthesizes a unified severity-ranked report using the fastest responsive node.
- **Zero external dependencies**: requires only Python 3 standard library, `ssh`, and `ollama`.

## Installation

```bash
chmod +x llm-stack router.py cli.py
ln -sf "$(pwd)/llm-stack" ~/.local/bin/llm-stack
cp config.example.json config.json   # edit manually, or use `llm-stack node add`
```

> **Note:** `config.json`, `run/`, and `logs/` are listed in `.gitignore` to ensure that personal hostnames, IP addresses, runtime states, and configuration files are never committed to the repository.

## Usage

### Stack lifecycle
```bash
llm-stack start          # Start local Ollama + enabled SSH tunnels + unified router (:11400)
llm-stack status         # Show node status, installed models, VRAM allocation, and roles
llm-stack stats          # Show live router metrics (EMA TTFT/latency, errors, recent routed requests)
llm-stack test           # Run tok/s benchmarks across active machines via the router
llm-stack warmup         # Preload default (or specified) roles into GPU memory
llm-stack stop           # Stop router, all managed SSH tunnels, and local Ollama
llm-stack restart        # Restart the full stack
llm-stack logs           # Show recent logs
```

### Manage machines dynamically (hot-reload, no router restart)
```bash
llm-stack node list

# Add a remote machine over an encrypted SSH tunnel (auto-assigns local port >= 11435)
llm-stack node add gpu2 --ssh user@192.168.1.50 --desc "Remote Linux GPU"
llm-stack node add mac --ssh mac-alias --ssh-port 2222 --desc "Mac Studio"

# Add a direct LAN HTTP endpoint (no SSH tunnel)
llm-stack node add lan1 --url http://192.168.1.60:11434 --desc "LAN Ollama"

# Temporarily disable / re-enable a machine (closes/reopens its tunnel, keeps config)
llm-stack node disable gpu2
llm-stack node enable gpu2

# Permanently remove a machine (closes its tunnel and cleans up associated roles)
llm-stack node remove gpu2
```

### Manage roles
```bash
llm-stack role list
llm-stack role add architect-14b gpu2 qwen2.5-coder:14b --ctx 8192
llm-stack role remove architect-14b
```

### Manage load-balanced pools (with automatic failover)
```bash
llm-stack pool list

# Least-busy (default): prefers first idle target, spills concurrent requests to other GPUs, auto-failover if a node is offline
llm-stack pool add auto-code code-fast lou-7b --strategy least-busy

# Failover: always prefers the first healthy target, falls back seamlessly if unreachable
llm-stack pool add auto-fast lou-fast chat-general --strategy failover

# Fastest: prefers idle backends with the lowest observed EMA latency
llm-stack pool add auto-fast-smart code-fast lou-7b --strategy fastest

# Round-robin: distributes requests evenly across healthy targets
llm-stack pool add auto-rr code-fast lou-7b --strategy round-robin

llm-stack pool remove auto-rr
```

### Manage models & baked context lengths (for `/v1` OpenAI clients)
```bash
llm-stack model list                                # List installed models and baked num_ctx per online node
llm-stack model sync-ctx --dry-run                  # Preview baked num_ctx variants for configured roles
llm-stack model sync-ctx --update-config            # Create baked variants via /api/create and update config.json
```

### OpenCode integration (WSL & SSH)
```bash
# Install/sync ~/.config/opencode/opencode.json, subagents, and global skill
llm-stack opencode init

# Preview without writing files
llm-stack opencode init --dry-run

# Keep your existing default OpenCode model (only add llm-stack provider, subagents, and skill)
llm-stack opencode init --keep-default-model

# Verify installation and router sync
llm-stack opencode status

# Print a bash/zsh wrapper that auto-starts llm-stack whenever you open OpenCode
llm-stack opencode wrapper
```

### Direct prompts, parallel code review & multi-agent delegation
```bash
# Query a role or <node>/<model> directly with live streaming
llm-stack ask code-fast "Write a bash incremental backup script"

# Dynamic parallel review across all currently online machines + merged synthesis
# Large files/directories are automatically split into overlapping line-aligned chunks
# and distributed dynamically across all active GPUs (auto-saved to run/last-review.md)
llm-stack review router.py
llm-stack review router.py --save review.md
llm-stack review . --ext py                      # review a whole folder (respects .gitignore)
llm-stack review ~/git/llm-stack --list-files    # preview matched files and chunk plan
llm-stack review cli.py --chunk-size 16000       # tune per-chunk budget (default: auto from num_ctx)
llm-stack review . --max-chunks 0                # lift the default 24-chunk safety cap
llm-stack review router.py --deep                # prefer larger models (14B+)
llm-stack review . --synth-role nwi-glm          # scan chunks fast on 7B, synthesize with a stronger model
llm-stack review --diff --focus "concurrency and error handling"
llm-stack review --branch main                   # review diff against a base branch (git diff main...HEAD)
llm-stack review --commit HEAD~1                 # review a specific commit patch
llm-stack review router.py --no-static           # skip static analysis pre-pass (ast/ruff/shellcheck/json)
llm-stack review router.py --raw                 # also print each machine's raw review
llm-stack review router.py --roles code-fast lou-7b

# Apply safe SEARCH/REPLACE fixes with syntax checks and colored diff preview
llm-stack fix                                    # auto-uses run/last-review.md and its targets
llm-stack fix run/last-review.md                 # same: detects saved review report automatically
llm-stack fix router.py                          # fix a specific file using run/last-review.md
llm-stack fix router.py --from review.md --dry-run
llm-stack fix router.py --patch fix.patch        # export a `git apply`-compatible patch
llm-stack fix router.py -i "Handle JSONDecodeError cleanly in load_config"

# Two-stage delegation demo (architect-14b plans -> code-fast implements)
llm-stack delegate "Create a FastAPI todo list API backed by SQLite"
```

## Client configuration

- **OpenAI-compatible base URL**: `http://127.0.0.1:11400/v1` (API key: any non-empty string, e.g. `local`)
- **Native Ollama base URL**: `http://127.0.0.1:11400`
- **Model names**: any configured pool (`auto-agent`, `auto-code`, …), role (`code-fast`, `architect-14b`, …), or `<node>/<model>`.
- **Router observability**: `GET /health` and `GET /stats` expose live backend latency metrics, cooldowns, and recent routed requests.

## Running unit tests

```bash
python3 -m unittest discover -s tests -v
```
