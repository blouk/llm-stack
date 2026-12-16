# Using `llama-server` (`llama.cpp`) with `llm-stack`

`llm-stack` supports **mixing Ollama and `llama-server` (`llama.cpp`) backends in the same cluster**.

### Why use `llama-server` on a node?
- **Speculative Decoding (`-md`)**: pair a tiny draft model (0.5B–1.7B) with an 8B–30B target model for **+30% to +80% higher `tok/s`** with mathematically identical output quality.
- **Exact GPU/CPU & KV Cache control**: explicit `-ngl`, `--tensor-split`, `-fa on`, `-ctk q8_0 -ctv q8_0`, and `--cache-reuse` prefix caching.
- **Continuous Batching (`-np 2`)**: true parallel request slots on 16+ GB GPUs.
- **Zero protocol friction**: `llm-stack` routes `/v1/chat/completions` natively AND automatically bridges Ollama `/api/chat` requests (`llm-stack ask`, `review`, `fix`, `test`) to `llama-server`.

---

## Quickest Setup — 1 Command from Your Local Machine (Recommended)

You do **not** need to log into your remote machines manually. From your parent PC (`BLOUK-DESKTOP`), run:

```bash
# Preview hardware detection, chosen GGUF model, systemd unit & firewall rule first
llm-stack node provision lou --engine llama.cpp --dry-run

# Auto-install, build Vulkan/CUDA llama-server, create systemd service, lock firewall, and register in config.json
llm-stack node provision lou --engine llama.cpp
llm-stack node provision nwi-laptop --engine llama.cpp

# Optional: override the model (e.g. Gemma 4 26B multimodal MoE on nwi-laptop)
llm-stack node provision nwi-laptop --engine llama.cpp \
  --hf unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M \
  --alias gemma4:26b
```

What `llm-stack node provision` automates over SSH:
1. Probes the remote GPU, VRAM, and RAM (`nvidia-smi` / DRM / `/proc/meminfo`).
2. Installs build dependencies (`apt` / `pacman` / `dnf`) and builds `llama-server` with `-DGGML_CUDA=ON` (NVIDIA) or `-DGGML_VULKAN=ON` (AMD/Intel).
3. Disables `ollama.service` on that worker so both engines don't fight over VRAM (pass `--keep-ollama` to keep it).
4. Creates and starts `/etc/systemd/system/llama-server.service` with optimal `-c`, `-b`, `-fa on`, `q8_0` KV cache, `--jinja`, and `--cache-reuse 256`.
5. Locks down `ufw`/`firewalld` so port `8080` only accepts traffic from your parent PC's IP.
6. Registers the node in `config.json` as direct LAN HTTP (`engine: "llama.cpp"`) while preserving `ssh_host`.

---

## Manual Setup (If You Prefer Step-by-Step Control)

## Step 1 — Install `llama-server`

### Option A — Prebuilt Releases (Fastest)
Download the latest Linux release from the official `ggml-org/llama.cpp` GitHub releases page (choose **CUDA** for NVIDIA or **Vulkan** for AMD GPUs/APUs) and place `llama-server` in `/usr/local/bin/`.

### Option B — Build from Source (3 Commands)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# For NVIDIA CUDA:
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# OR for AMD Discrete GPU / AMD Ryzen APU (Vulkan):
# cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-server -j "$(nproc)"
sudo cp build/bin/llama-server /usr/local/bin/
```

Verify installation:
```bash
llama-server --version
```

---

## Step 2 — Run `llama-server` as a `systemd` Service

`llama-server` can download GGUF models automatically from Hugging Face using `-hf <org>/<repo>:<quant>` (cached in `~/.cache/llama.cpp`).

### Template A — NVIDIA 8 GB VRAM (`local`, RTX 3060 Ti) with Speculative Decoding

Create `/etc/systemd/system/llama-server.service`:
```ini
[Unit]
Description=llama.cpp inference server (CUDA)
After=network-online.target

[Service]
Type=simple
User=blouk
ExecStart=/usr/local/bin/llama-server \
  -hf unsloth/Qwen3-8B-GGUF:Q4_K_M \
  -hfd unsloth/Qwen3-0.6B-GGUF:Q8_0 \
  --alias qwen3:8b-16k \
  --host 127.0.0.1 \
  --port 8080 \
  -ngl 99 \
  -c 16384 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --cache-reuse 256
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

> **Note:** `-hfd` loads a tiny 0.6B draft model (~650 MB VRAM) for speculative decoding. If you run a tight 9B multimodal model (`Qwen3.5-9B`) on 8 GB VRAM, omit `-hfd` to preserve VRAM headroom.

### Template B — AMD 6 GB VRAM Vulkan + 32 GB RAM (`lou`, RX 5600 XT)

For a fast **100% VRAM 7B coder** (or hybrid 30B MoE):
```ini
[Unit]
Description=llama.cpp inference server (AMD Vulkan)
After=network-online.target

[Service]
Type=simple
User=youruser
ExecStart=/usr/local/bin/llama-server \
  -hf bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M \
  --alias qwen2.5-coder:7b-8k \
  --host 0.0.0.0 \
  --port 8080 \
  -ngl 99 \
  -c 8192 \
  -b 128 -ub 128 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --cache-reuse 256
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

### Template C — AMD APU 29 GB RAM (`nwi-laptop`, HawkPoint2, 30B MoE)

```ini
[Unit]
Description=llama.cpp inference server (AMD APU Vulkan MoE)
After=network-online.target

[Service]
Type=simple
User=youruser
Environment=GGML_VK_PREFER_HOST_MEMORY=1
ExecStart=/usr/local/bin/llama-server \
  -hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M \
  --alias qwen3-coder:30b-16k \
  --host 0.0.0.0 \
  --port 8080 \
  -ngl auto \
  --cpu-moe \
  -c 16384 \
  -b 256 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --cache-reuse 256
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable & start the service, and restrict port `8080` to your parent PC on remote machines:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server

# On remote machines only (replace <PARENT_IP>):
sudo ufw allow from <PARENT_IP> to any port 8080 proto tcp
sudo ufw deny 8080/tcp
```

---

## Step 3 — Register the `llama-server` Node in `llm-stack`

From your **parent PC**, register the node with `--engine llama.cpp` (keep `--ssh-host` so hardware & disk probes still work!):

```bash
# Example: add a remote llama-server node over direct LAN HTTP
llm-stack node add lou \
  --url http://192.168.129.210:8080 \
  --ssh-host lou \
  --engine llama.cpp \
  --desc "Lou llama-server (RX 5600 XT 6 GB Vulkan + 32 GB RAM)" \
  --replace \
  --auto
```

Or add a local `llama-server` node alongside Ollama:
```bash
llm-stack node add local-llama \
  --url http://127.0.0.1:8080 \
  --engine llama.cpp \
  --desc "Local llama-server CUDA + speculative decoding" \
  --auto
```

Verify everything is green:
```bash
llm-stack status
llm-stack doctor
llm-stack test
```

### What Works Automatically with `engine: "llama.cpp"`
- **OpenCode & `/v1/chat/completions`**: native pass-through with full streaming, tools, and vision.
- **CLI workflows (`ask`, `review`, `fix`, `test`)**: `llm-stack` transparently translates `/api/chat` ↔ `/v1/chat/completions` (both streaming NDJSON and non-streaming JSON with `tok/s` timings).
- **Smart router (`auto`)**: `vram_poller` polls `/v1/models` and treats `llama-server`'s resident model as permanently `warm` (zero cold-load penalty).
- **Auto-config & OpenCode prepare**: reads `n_ctx` from `/props` and model metadata from `/v1/models` automatically.
