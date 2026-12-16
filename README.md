# llm-stack

Zero-dependency multi-machine **Ollama + llama.cpp (`llama-server`)** router and CLI (Python 3 stdlib only).

Turn multiple local, direct-LAN HTTP, or SSH machines into **one unified OpenAI (`/v1`) + Ollama (`/api`) endpoint** at `http://127.0.0.1:11400`, with role routing, latency-aware pools, multimodal vision routing, autonomous model upgrades, SSH tunnel auto-reconnect, dynamic OpenCode integration, and parallel multi-GPU code reviews.

> **Step-by-step setup guides:**
> - [Remote Machine Setup Guide (LAN HTTP, AMD Vulkan / CUDA GPU Acceleration & Firewall)](docs/REMOTE_SETUP.md)
> - [Using `llama-server` (`llama.cpp`) with Speculative Decoding & Mixed Clusters](docs/LLAMA_SERVER.md)

```text
OpenCode / Continue / Cline / curl / CLI
                 │
                 ▼
   llm-stack router (127.0.0.1:11400) [parent orchestrator]
     ├── local  [parent] -> RTX 3060 Ti  (127.0.0.1:11434)
     ├── gpu2   [child]  -> RX 5600 XT   (127.0.0.1:11435 -> ssh gpu2:11434)
     └── laptop [child]  -> iGPU + RAM   (127.0.0.1:11436 -> ssh laptop:11434)
```

---

## 1. Quick Start

```bash
# Install the CLI into your PATH
chmod +x llm-stack router.py cli.py
ln -sf "$(pwd)/llm-stack" ~/.local/bin/llm-stack

# Start local Ollama + router
llm-stack start

# Add a remote GPU over SSH and auto-configure roles, pools, num_ctx & OpenCode in one step
llm-stack node add gpu2 --ssh user@192.168.1.50 --auto

# Or inspect hardware + recommended roles/pools at any time
llm-stack auto            # preview detected GPU/VRAM/RAM, model capabilities & recommended pools
llm-stack sync --auto     # apply auto-config -> bake num_ctx -> sync & reload OpenCode

# Check everything is online
llm-stack status
```

> `config.json`, `run/`, and `logs/` are gitignored so personal hostnames and runtime files are never committed.

---

## 2. Real-World Workflows

### Review changes before committing (zero flags required)

```bash
# 1. Zero-arg review: auto-detects uncommitted diff -> feature branch diff -> latest commit
llm-stack review

# Or pass a branch, commit, file, or folder directly (type auto-detected)
llm-stack review main               # git diff main...HEAD
llm-stack review HEAD~1             # patch for commit HEAD~1
llm-stack review router.py --fast   # single-GPU fast pass
llm-stack review router.py --deep   # 14B+/30B MoE deep pass

# 2. Preview or apply safe SEARCH/REPLACE fixes from run/last-review.md
llm-stack fix --dry-run
llm-stack fix --patch fixes.patch
llm-stack fix

# Quick zero-role prompts (also supports piped stdin)
llm-stack ask "Write a Python retry decorator with exponential backoff"
git diff | llm-stack ask "Write a concise commit message for this diff"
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
  [13/14] [OK] local (code-fast) | cli.py (lines 388-758) [rescued from gpu2] | 6 tok @ 86.3 tok/s (2.1s)
  [14/14] [OK] local (code-fast) | cli.py (lines 749-1046) [rescued from laptop] | 6 tok @ 85.3 tok/s (2.1s)

================ CHUNKED SYNTHESIS (via local / code-fast) ================
No concrete bugs were found.
```

---

### Connect OpenCode (Zero-Swap 7-Agent Routing, `llm-stack/auto`, Tab `Review` & `/review`)

Ollama ignores `options.num_ctx` on its OpenAI `/v1/chat/completions` endpoint. One command probes your GPUs, applies **Zero-Swap** model pinning (1 resident warm model per constrained GPU), bakes `num_ctx`, wires all 7 native OpenCode v2 agents, and hot-reloads OpenCode:

```bash
llm-stack sync --auto
llm-stack doctor        # audit Flash Attention, q8_0 KV cache, baked num_ctx & smart pools
llm-stack doctor --fix  # apply the Ollama systemd drop-in over SSH automatically
```

What gets configured in `~/.config/opencode/`:
- **Smart meta-router (`llm-stack/auto`)**: scores every request in `< 1 ms` using **KV-cache prefix affinity** (2 s sticky wait before spillover), **live `/api/ps` warm VRAM tracking** (with swap penalty), **hard `num_ctx` & `tools` filtering**, and **intent fit**.
- **7 specialized OpenCode v2 agents**: `build` (`auto`), `plan` (`auto-architect`, read-only), `review` (Tab-switchable primary agent, read-only), `explore` (`auto-explore` on secondary GPU), `general` (`auto-code`), `compaction` (`auto-compaction` on high-RAM 16k+ node), and `summary` / `title` (`auto-fast`).
- **Safe permissions & slash commands**: `edit: ask`, `bash: ask`, **`git push*: deny`**, plus `/review [target]` and `/stack`.
- **Automatic Hybrid mode**: if `opencode.json` already uses a cloud primary model (Claude/Gemini/GPT), `llm-stack opencode sync` preserves it automatically and offloads `title`, `summary`, `explore`, `compaction`, `@llm-*` subagents, and `/review` to your local GPUs (pass `--local-primary` to force 100% local).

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

### Monitor live latency, cluster health & parent/child orchestration mode

```bash
llm-stack status             # Hierarchical parent/child status, loaded VRAM models, roles & pools
llm-stack stats              # Live EMA TTFT/latency, orchestration mode, roles & recent calls
llm-stack mode               # Inspect current parent/child orchestration mode
llm-stack mode parent-first  # Default: interactive loop on parent, delegate deep/review/compaction to children
llm-stack mode offload       # Hot-reload: parent orchestrates only, prioritize healthy children (frees parent GPU)
llm-stack test               # Run tok/s benchmarks through the router
```

Example `llm-stack stats` output:

```text
=== LLM STACK ROUTER STATS (uptime 01:12:04 | mode: parent-first | KV sessions: 3) ===
--- Backends ---
  NODE         ROLE   STATE      SLOT  REQS ERRS    TTFT     LAT  WARM VRAM
  local        parent ON          0/1    42    0   0.36s   1.92s  qwen3:8b-16k
  gpu2         child  ON          0/1     7    0   1.40s   9.85s  qwen3-coder:30b-16k
  laptop       child  CD(10.0s)   0/1     3    0   2.10s  18.40s  -
```

The router also runs a background SSH watchdog (configurable via `LLM_STACK_WATCHDOG_INTERVAL`, default `30s`) that automatically reopens dropped SSH tunnels after sleep or network blips (using `autossh` if installed).

---

## 3. Command Reference

| Group | Commands |
| --- | --- |
| **Lifecycle** | `start`, `stop`, `restart`, `status`, `stats [-n N] [--json]`, `mode [parent-first\|offload]`, `doctor [--fix]`, `logs`, `warmup`, `test` |
| **Auto & Sync** | `auto [--apply] [--replace] [--multi-model] [--bench]`, `sync [--auto] [--hybrid\|--local-primary] [--dry-run]`, `upgrade [--check\|--yes] [--prune] [--node N]` |
| **Nodes** | `node list`, `node add <name> (--ssh <host> \| --url <http> [--ssh-host H]) [--engine ollama\|llama.cpp] [--auto]`, `node provision <name> [--engine llama.cpp\|ollama]`, `node direct <name> [--vulkan]`, `node enable\|disable\|remove <name>` |
| **Roles** | `role list`, `role add <role> <node> <model> [--ctx N]`, `role remove <role>` |
| **Pools** | `pool list`, `pool add <pool> <targets...> [--strategy smart\|least-busy\|fastest\|failover\|round-robin]`, `pool remove <pool>` |
| **Models** | `model list`, `model sync-ctx [--role R] [--dry-run] [--update-config]` |
| **OpenCode** | `opencode init\|sync [--hybrid\|--local-primary\|--reset-permissions] [--dry-run]`, `opencode prepare\|launch`, `opencode status`, `opencode wrapper` |
| **Workflows** | `ask [role\|pool] <prompt>` (or stdin), `review [file\|dir\|branch\|commit] [--fast\|--deep\|--synth-role R]`, `fix [paths\|report]`, `delegate <task>` |

---

## 4. Architecture & Tests

```text
router.py                # Daemon entrypoint & public facade for the unified HTTP router
cli.py                   # CLI entry point and argument parser
llm_stack/
  core.py                # Config, atomic persistence, topology helpers & shared re-exports
  http_client.py         # Proxy-safe loopback HTTP & socket-cancellable JSON client
  process.py             # PID liveness, /proc reuse guard, SSH tunnel command & log rotation
  model_catalog.py       # Unified model tags, capabilities/tiers, baked Modelfile params & routes
  router/                # Modular HTTP router (state, 5 pool strategies, monitors, stream_relay, proxy)
  lifecycle.py           # Parallel backend/router start/stop & orchestration mode switching
  registry.py            # Node/role/pool CRUD & baked num_ctx/num_batch Modelfile sync
  doctor.py              # Cluster status, live router stats, logs & interactive doctor --fix
  probe.py               # SSH/local hardware probing & Ollama model inspection/micro-bench
  autoconfig.py          # Zero-Swap & Multi-Model cluster planner + one-command sync
  upgrade.py             # Autonomous ollama.com catalog discovery, safe pull, tools/VRAM smoke-test & rollback
  opencode.py            # OpenCode provider, 7-agent wiring, dynamic prepare/launch, hybrid mode & live badges
  chat.py                # Streaming chat, warmup, benchmark, ask & delegate
  review/                # Modular multi-GPU review (discovery, chunking, static_check, executor, synthesis, runner)
  patcher.py             # 3-tier SEARCH/REPLACE patch engine, syntax checks & large-file line windowing
  fix.py                 # Safe interactive/patch fix workflow with failover & diff preview
docs/                    # Easy step-by-step remote machine (LAN/Vulkan/CUDA) & llama-server guides
tests/                   # Zero-dependency stdlib unittest suite (140+ tests)
```

Run the unit test suite (zero external dependencies):

```bash
python3 -m unittest discover -s tests -v
```
