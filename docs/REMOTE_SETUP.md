# Remote Machine Setup Guide (LAN HTTP, GPU Acceleration & SSH)

This guide walks you step-by-step through turning any second Linux PC or laptop into a fast, secure GPU/RAM worker for `llm-stack`.

```text
  Parent PC (BLOUK-DESKTOP — RTX 3060 Ti 8 GB)
    └── llm-stack router (127.0.0.1:11400)
          ├── local      -> http://127.0.0.1:11434        (CUDA, parent)
          ├── lou        -> http://192.168.129.210:11434  (Direct LAN HTTP + firewall, AMD Vulkan)
          └── nwi-laptop -> http://192.168.129.209:11434  (Direct LAN HTTP + firewall, AMD HawkPoint2 iGPU)
```

> **Fastest Path (1 Command from Your Parent PC):**
> If you can already SSH to the remote Linux machine, you don't need to configure it manually — run:
> ```bash
> # Auto-provision llama-server (detects GPU/VRAM/RAM, builds CUDA/Vulkan, installs systemd, locks firewall, updates config)
> llm-stack node provision lou --engine llama.cpp
> llm-stack node provision nwi-laptop --engine llama.cpp
>
> # Or auto-provision a brand-new machine with Ollama + Vulkan + direct LAN HTTP
> llm-stack node provision gpu3 --ssh user@192.168.129.220 --engine ollama
>
> # Preview everything first without touching the remote machine:
> llm-stack node provision lou --engine llama.cpp --dry-run
> ```
>
> **Direct LAN HTTP vs SSH Tunnel:**
> - **On a home LAN or WireGuard/Tailscale VPN (Recommended):** Use **Direct LAN HTTP** (`type: "http"`) with a firewall rule allowing **only** your parent PC's IP. It eliminates SSH TCP-over-TCP jitter, head-of-line blocking on Wi-Fi, and 5-minute reconnect backoffs. Keeping `ssh_host` in `config.json` still allows `llm-stack auto`, `doctor --fix`, and `upgrade` to inspect hardware and disk space over SSH.
> - **Over untrusted Wi-Fi or public internet:** Use an **SSH tunnel** (`--ssh <alias>`).

---

## Step 1 — Install Ollama on the Remote Machine

Run these commands **on the remote machine** (`lou`, `nwi-laptop`, etc.):

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Verify systemd service is running
systemctl status ollama --no-pager
```

Make sure you can SSH passwordlessly from your parent PC to the remote machine (add an entry in `~/.ssh/config` on the parent PC):

```sshconfig
Host lou
  HostName 192.168.129.210
  User youruser

Host nwi-laptop
  HostName 192.168.129.209
  User youruser
```

Test it from the parent PC:
```bash
ssh lou hostname
```

---

## Step 2 — Enable Real GPU Acceleration (Especially on AMD!)

If an AMD discrete GPU (e.g., RX 5600 XT) or AMD Ryzen APU/iGPU (e.g., HawkPoint2 Radeon 780M/760M) silently falls back to CPU-only, a 7B model can take **100+ seconds** instead of **2–4 seconds**.

### A. NVIDIA GPU (CUDA)
1. Ensure `nvidia-smi` works on the machine.
2. Ollama uses CUDA automatically.

### B. AMD Discrete GPU (RX 5600 XT / RDNA1) or AMD Ryzen iGPU (HawkPoint2 / Radeon 780M / 760M)

Run **on the AMD remote machine**:

```bash
# 1. Install Vulkan runtime drivers (Debian/Ubuntu)
sudo apt update && sudo apt install -y mesa-vulkan-drivers vulkan-tools
# (Arch/Manjaro: sudo pacman -S vulkan-radeon vulkan-tools)
# (Fedora:       sudo dnf install mesa-vulkan-drivers vulkan-tools)

# 2. Grant the ollama service user GPU device permissions
sudo usermod -aG render,video ollama

# 3. Verify Vulkan sees your AMD GPU
vulkaninfo --summary | grep -E "deviceName|driverName"
```

> **AMD Laptop / APU BIOS Tip (`nwi-laptop`):**
> On Ryzen APUs with 29–32 GB RAM, check your BIOS/UEFI for **UMA Frame Buffer Size** (or **iGPU Memory**). Setting it to `Auto` or `4G`/`8G` (and ensuring the kernel allows GTT unified memory allocation) lets Vulkan allocate unified RAM cleanly.

### C. Apply Optimal Ollama Engine Flags (All Machines — Local & Remote)

From your **parent PC**, run:
```bash
llm-stack doctor --fix
```

This installs `/etc/systemd/system/ollama.service.d/llm-stack.conf` with:
```ini
[Service]
Environment=OLLAMA_FLASH_ATTENTION=1
Environment=OLLAMA_KV_CACHE_TYPE=q8_0
Environment=OLLAMA_KEEP_ALIVE=30m
Environment=OLLAMA_MAX_LOADED_MODELS=1
Environment=OLLAMA_VULKAN=1        # Added automatically on AMD nodes
```

### D. Verify 100% GPU Offload (Never Guess!)

Run a quick prompt and check `llm-stack status` (or `ollama ps` on the remote machine):
```text
Loaded in memory : qwen2.5-coder:7b-8k (5.2 GB total, 5.2 GB VRAM = 100% GPU)
```
If it says **`0% GPU`** or **`100% CPU`**, check:
1. `OLLAMA_VULKAN=1` is present in `systemctl show ollama -p Environment`.
2. `groups ollama` includes both `render` and `video`.
3. Restart Ollama: `sudo systemctl restart ollama`.

---

## Step 3 — Connect the Remote Machine to `llm-stack`

### Option A — Migrate an Existing SSH Node to Direct LAN HTTP (1 Command, Recommended)

If you already added `lou` or `nwi-laptop` over SSH, migrate them to fast direct LAN HTTP + strict firewall in one command:

```bash
# Preview the exact remote systemd + firewall changes first
llm-stack node direct lou --dry-run

# Apply directly (auto-detects LAN IPs, enables OLLAMA_VULKAN=1 on AMD, restricts port 11434 to parent IP)
llm-stack node direct lou
llm-stack node direct nwi-laptop
```

What `llm-stack node direct` does automatically:
1. Configures `OLLAMA_HOST=0.0.0.0:11434` + Flash Attention + `q8_0` KV cache (+ `OLLAMA_VULKAN=1` on AMD).
2. Configures `ufw` or `firewalld` so port `11434` accepts traffic **only from your parent PC's IP** and blocks everyone else on the LAN.
3. Stops the old SSH tunnel and switches `config.json` to `type: "http"` while **keeping `ssh_host`** so hardware probing, disk checks, and `doctor --fix` keep working seamlessly.

### Option B — Add a Brand-New Direct LAN HTTP Machine

On the remote machine, expose Ollama on LAN with a strict firewall rule (replace `<PARENT_IP>` with your parent PC's LAN IP):
```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/llm-stack.conf >/dev/null <<'EOF'
[Service]
Environment=OLLAMA_HOST=0.0.0.0:11434
Environment=OLLAMA_FLASH_ATTENTION=1
Environment=OLLAMA_KV_CACHE_TYPE=q8_0
Environment=OLLAMA_KEEP_ALIVE=30m
Environment=OLLAMA_MAX_LOADED_MODELS=1
# Uncomment the next line on AMD GPUs / APUs:
# Environment=OLLAMA_VULKAN=1
EOF
sudo systemctl daemon-reload && sudo systemctl restart ollama

# Firewall (Ubuntu/Debian ufw): allow ONLY parent PC
sudo ufw allow from <PARENT_IP> to any port 11434 proto tcp
sudo ufw deny 11434/tcp
```

Then register it from the **parent PC**:
```bash
llm-stack node add gpu2 \
  --url http://192.168.129.210:11434 \
  --ssh-host gpu2 \
  --desc "RX 5600 XT 6 GB Vulkan + 32 GB RAM" \
  --auto
```

### Option C — Add a Remote Machine Over SSH Tunnel (Untrusted Networks)

```bash
llm-stack node add remote-box --ssh user@host.example.com --auto
```

---

## Step 4 — Recommended Models by Hardware Class

Pull models matched to each machine's memory budget (avoid ultra-low quants like `IQ2`/`IQ3_XXS` for coding & tool calling — stick to `Q4_K_M` defaults):

| Machine Hardware | Recommended Model(s) | Role in `llm-stack` | Why |
| :--- | :--- | :--- | :--- |
| **8 GB VRAM NVIDIA** (`local`, RTX 3060 Ti) | `qwen3.5:9b` *(native vision + tools)* or `qwen3:8b` | Primary `agent` (`16k` ctx) | 100% CUDA VRAM, zero-swap, handles text + tools (+ pasted screenshots with `qwen3.5:9b`) |
| **6 GB VRAM AMD + 32 GB RAM** (`lou`, RX 5600 XT) | `qwen2.5-coder:7b` *(100% VRAM)* + `qwen3-coder:30b` *(fallback deep)* | `coder` / `explore` / `fast` (or `deep` when laptop is off) | Fast 7B stays 100% in 6 GB VRAM (`num_batch=128`); 30B MoE Q4_K_M steps in automatically if laptop is offline |
| **29–32 GB RAM APU Laptop** (`nwi-laptop`, HawkPoint2) | `glm-4.7-flash` or `gemma4:26b` *(vision + tools MoE)* | `deep` / `architect` / `compaction` (`16k` ctx) | Sparse MoE (only ~3–4B active params/token) gives fast decode on unified RAM while keeping 16k+ context |
| **16–24 GB VRAM GPU** | `qwen3:14b`, `qwen3-coder:30b`, `gemma4:26b` | `agent` + `deep` (`32k` ctx, `max_concurrency=2`) | Comfortable headroom for large context and parallel slots |

Install models on each machine, then run:
```bash
llm-stack restart
llm-stack opencode prepare --force
llm-stack doctor
```

---

## Step 5 — Auto-Optimize Every Time You Open OpenCode

Add this function to `~/.bashrc` or `~/.zshrc` (from `llm-stack opencode wrapper`):

```bash
opencode() {
  llm-stack opencode prepare
  command opencode "$@"
}
```

Whenever you type `opencode`:
1. `llm-stack` wakes all available machines and detects which ones are online right now.
2. It dynamically picks the strongest Zero-Swap configuration for the online machines (1, 2, or 3+ PCs).
3. It updates OpenCode's live status bar badge (`[2/3 online: local, nwi-laptop]`).
4. In `"auto_upgrade": "auto"` mode, it checks once every 24h in the background for stronger hardware-fitted models, smoke-tests tool calling & VRAM residency, and rolls back automatically if a model spills VRAM.

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `llm-stack doctor` shows `FA=(unset)` on `local` | Local Ollama is managed by `systemd`, not `llm-stack start` | Run `llm-stack doctor --fix` |
| Remote AMD node takes 60–300s for a 7B model | Running CPU-only (`0% GPU` in `llm-stack status`) | Set `OLLAMA_VULKAN=1`, add `ollama` to `render`/`video` groups, restart Ollama |
| `Error: Multimodal data provided...` in OpenCode | No vision-capable model installed on online machines | Run `ollama pull qwen3.5:9b` (or `qwen3-vl:8b`), then `llm-stack opencode prepare --force` |
| Direct LAN node shows `DOWN` after `node direct` | Firewall blocking port `11434` or wrong IP | Check `sudo ufw status` on remote machine and verify `curl http://<remote-ip>:11434/api/version` from parent PC |
