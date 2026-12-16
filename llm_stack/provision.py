"""One-command remote node auto-provisioning for Ollama and llama-server (llama.cpp) over SSH."""

import shlex
import subprocess
import sys

from .core import (
    NAME_RE,
    VALID_ENGINES,
    get_node_role,
    http_is_up,
    load_config,
    save_config,
)
from .lifecycle import _nodes_attr, stop_backend
from .probe import probe_node_hardware
from .registry import _detect_local_ip_for_target, _resolve_ssh_hostname, build_direct_lan_script


def select_llama_cpp_profile(
    hw,
    tier_override=None,
    hf_override=None,
    alias_override=None,
    ctx_override=None,
    force_vulkan=False,
):
    """
    Pick hardware-optimal llama-server build backend, Hugging Face GGUF model, alias,
    context window, batch size, and optional speculative draft model from probed hardware.
    """
    vendor = str((hw or {}).get("gpu_vendor") or "cpu").lower()
    vram = float((hw or {}).get("vram_gb") or 0.0)
    ram = float((hw or {}).get("ram_gb") or 0.0)

    if vendor == "nvidia" and vram >= 3.0:
        build_backend = "cuda"
    elif force_vulkan or (vendor in ("amd", "intel") and vram >= 3.0):
        build_backend = "vulkan"
    else:
        # APUs with tiny BIOS UMA carve-outs (<3 GB VRAM, e.g. 1 GB HawkPoint2) frequently hit
        # Mesa RADV GTT ErrorDeviceLost on 18 GB+ MoE models; native AVX-512/AVX2 CPU runs
        # 3B-active MoE models reliably and fast in unified DDR5 RAM (opt into Vulkan with --vulkan).
        build_backend = "cpu"

    tier = (tier_override or "").strip().lower()
    if not tier:
        if vram >= 14.0:
            tier = "deep"
        elif vram >= 7.5:
            tier = "agent"
        elif vram >= 5.0:
            tier = "coder"
        elif ram >= 24.0:
            tier = "deep"
        else:
            tier = "fast"

    # Choose best hardware-fitted GGUF (Q4_K_M) + tuned flags
    draft_hf = None
    slots = 1
    cpu_moe = False
    vk_prefer_host = (build_backend == "vulkan") and (vram < 3.0)
    if tier == "deep" and vram >= 14.0:
        hf = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M" if (vram >= 20.0 or ram >= 24.0) else "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q4_K_M"
        alias = "qwen3-coder:30b-16k" if "30B" in hf else "qwen2.5-coder:14b-16k"
        ctx = 32768 if vram >= 20.0 else 16384
        batch = 512
        slots = 2 if vram >= 15.0 else 1
    elif tier == "deep" and ram >= 24.0:
        hf = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"
        alias = "qwen3-coder:30b-16k"
        ctx = 16384
        batch = 128 if (3.0 <= vram <= 6.5) else 256
        # Keep sparse MoE expert weights in system RAM while accelerating attention + KV cache on GPU;
        # prevents Vulkan/RADV GTT OOM (ErrorDeviceLost) on 1 GB UMA APUs and 6 GB discrete GPUs.
        cpu_moe = build_backend != "cpu"
    elif tier == "agent" and vram >= 7.5:
        hf = "unsloth/Qwen3-8B-GGUF:Q4_K_M"
        alias = "qwen3:8b-16k"
        ctx = 16384
        batch = 512
        if build_backend == "cuda":
            draft_hf = "unsloth/Qwen3-0.6B-GGUF:Q8_0"
    elif tier == "coder" and vram >= 5.0:
        hf = "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M"
        alias = "qwen2.5-coder:7b-8k"
        ctx = 8192 if vram <= 6.5 else 16384
        batch = 128 if vram <= 6.5 else 256
    else:
        hf = "unsloth/Qwen3-4B-GGUF:Q4_K_M"
        alias = "qwen3:4b-8k"
        ctx = 8192
        batch = 128

    if hf_override:
        hf = hf_override.strip()
        if not alias_override:
            alias = hf.split("/")[-1].lower().replace("-gguf", "")
    if alias_override:
        alias = alias_override.strip()
    if ctx_override:
        ctx = int(ctx_override)

    # Use `-ngl auto` on GPU backends so llama-server's common_fit_params never crashes with
    # Vulkan/CUDA OOM (ErrorDeviceLost) when VRAM/GTT is tighter than expected.
    ngl = "auto" if build_backend != "cpu" else "0"

    return {
        "build_backend": build_backend,
        "tier": tier,
        "hf": hf,
        "draft_hf": draft_hf,
        "alias": alias,
        "ctx": ctx,
        "batch": batch,
        "slots": slots,
        "ngl": ngl,
        "cpu_moe": cpu_moe,
        "vk_prefer_host": vk_prefer_host,
    }


def _firewall_snippet(port, allow_ip):
    if not allow_ip:
        return f"echo '[info] No parent IP detected; ensure TCP port {int(port)} is restricted on your LAN.'"
    return (
        "if command -v ufw >/dev/null 2>&1 && sudo ufw status 2>/dev/null | grep -qi active; then "
        f"sudo ufw delete allow {int(port)}/tcp >/dev/null 2>&1 || true; "
        f"sudo ufw allow from {shlex.quote(allow_ip)} to any port {int(port)} proto tcp && "
        f"sudo ufw deny {int(port)}/tcp; "
        "elif command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then "
        f"sudo firewall-cmd --permanent --add-rich-rule='rule family=\"ipv4\" source address=\"{allow_ip}\" port port=\"{int(port)}\" protocol=\"tcp\" accept' && "
        "sudo firewall-cmd --reload; "
        f"else echo '[info] No active ufw/firewalld detected; ensure TCP port {int(port)} is restricted to {allow_ip} on your LAN.'; fi"
    )


def build_llama_cpp_provision_script(profile, port=8080, allow_ip=None, rebuild=False, stop_ollama=True):
    """Build a self-contained idempotent bash script to install/build llama-server, configure systemd, and lock down firewall."""
    backend = profile["build_backend"]
    cmake_flag = {
        "cuda": "-DGGML_CUDA=ON",
        "vulkan": "-DGGML_VULKAN=ON",
        "cpu": "",
    }.get(backend, "")

    apt_gpu = "mesa-vulkan-drivers libvulkan-dev glslc vulkan-tools" if backend == "vulkan" else ""
    pac_gpu = "vulkan-radeon vulkan-headers shaderc vulkan-tools" if backend == "vulkan" else ""
    dnf_gpu = "mesa-vulkan-drivers vulkan-loader-devel glslc vulkan-tools" if backend == "vulkan" else ""

    exec_parts = [
        "/usr/local/bin/llama-server",
        f"-hf {shlex.quote(profile['hf'])}",
    ]
    if profile.get("draft_hf"):
        exec_parts.append(f"-hfd {shlex.quote(profile['draft_hf'])}")
    exec_parts += [
        f"--alias {shlex.quote(profile['alias'])}",
        "--host 0.0.0.0",
        f"--port {int(port)}",
        f"-ngl {profile['ngl']}",
        f"-c {int(profile['ctx'])}",
        f"-b {int(profile['batch'])} -ub {int(profile['batch'])}",
        "-fa on",
        "-ctk q8_0 -ctv q8_0",
        "--jinja",
        "--cache-reuse 256",
    ]
    if profile.get("cpu_moe"):
        exec_parts.append("--cpu-moe")
    if int(profile.get("slots", 1)) > 1:
        exec_parts.append(f"-np {int(profile['slots'])}")
    exec_cmd = " ".join(exec_parts)

    build_guard = "true" if rebuild else '[ ! -x /usr/local/bin/llama-server ]'
    clean_build_line = '  rm -rf "$HOME/llama.cpp/build"' if rebuild else "  true"
    stop_ollama_line = "sudo systemctl disable --now ollama 2>/dev/null || true" if stop_ollama else "true"
    gpu_group_line = (
        'sudo usermod -aG render,video "$USER" 2>/dev/null || true' if backend == "vulkan" else "true"
    )
    supp_groups_line = "SupplementaryGroups=render video" if backend == "vulkan" else ""
    fw_line = _firewall_snippet(port, allow_ip)

    unit_lines = [
        "[Unit]",
        "Description=llama-server managed by llm-stack",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        "User=${RUN_USER}",
    ]
    if supp_groups_line:
        unit_lines.append(supp_groups_line)
    if profile.get("vk_prefer_host"):
        unit_lines.append("Environment=GGML_VK_PREFER_HOST_MEMORY=1")
    unit_lines += [
        f"ExecStart={exec_cmd}",
        "Restart=on-failure",
        "RestartSec=3",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
    ]

    return "\n".join(
        [
            "set -euo pipefail",
            f'echo "[provision] Checking llama-server ({backend})..."',
            f"if {build_guard}; then",
            "  if command -v apt-get >/dev/null 2>&1; then",
            f"    sudo apt-get update && sudo apt-get install -y git cmake build-essential libcurl4-openssl-dev libssl-dev {apt_gpu}".strip(),
            "  elif command -v pacman >/dev/null 2>&1; then",
            f"    sudo pacman -Sy --noconfirm --needed git cmake base-devel curl openssl {pac_gpu}".strip(),
            "  elif command -v dnf >/dev/null 2>&1; then",
            f"    sudo dnf install -y git cmake gcc-c++ libcurl-devel openssl-devel {dnf_gpu}".strip(),
            "  fi",
            '  if [ -d "$HOME/llama.cpp/.git" ]; then git -C "$HOME/llama.cpp" pull --ff-only || true; '
            'else git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$HOME/llama.cpp"; fi',
            clean_build_line,
            f'  cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" {cmake_flag} '
            "-DLLAMA_CURL=ON -DLLAMA_OPENSSL=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release",
            '  cmake --build "$HOME/llama.cpp/build" --target llama-server -j "$(nproc)"',
            '  sudo install -m 0755 "$HOME/llama.cpp/build/bin/llama-server" /usr/local/bin/llama-server',
            "fi",
            gpu_group_line,
            stop_ollama_line,
            'RUN_USER="$USER"',
            "sudo tee /etc/systemd/system/llama-server.service >/dev/null <<EOF",
            *unit_lines,
            "EOF",
            "sudo systemctl daemon-reload",
            "sudo systemctl enable llama-server",
            "sudo systemctl restart llama-server",
            fw_line,
            'echo "[provision] llama-server is running on port ' + str(int(port)) + '"',
        ]
    )


def build_ollama_provision_script(port=11434, allow_ip=None, max_models=1, enable_vulkan=False, pull_model=None):
    """Build an idempotent bash script to install Ollama, enable GPU/LAN flags, set firewall, and optionally pull a model."""
    lan_cfg = build_direct_lan_script(port, allow_ip=allow_ip, max_models=max_models, enable_vulkan=enable_vulkan)
    lines = [
        "set -euo pipefail",
        "if ! command -v ollama >/dev/null 2>&1; then curl -fsSL https://ollama.com/install.sh | sh; fi",
        "if getent passwd ollama >/dev/null 2>&1; then sudo usermod -aG render,video ollama 2>/dev/null || true; fi",
        lan_cfg,
    ]
    if pull_model:
        lines.append(f"ollama pull {shlex.quote(pull_model)}")
    return "\n".join(lines)


def cmd_node_provision(args):
    """Auto-configure a remote machine over SSH (install engine, tune GPU, lock firewall, register direct LAN HTTP)."""
    cfg = _nodes_attr("load_config", load_config)()
    name = args.name.lower()
    if not NAME_RE.match(name):
        print(f"Error: invalid node name '{name}' (allowed: a-z, 0-9, -, _).")
        sys.exit(1)

    engine = str(getattr(args, "engine", None) or "llama.cpp").strip().lower()
    if engine not in VALID_ENGINES:
        print(f"Error: invalid engine '{engine}'. Choose from: {', '.join(VALID_ENGINES)}")
        sys.exit(1)

    backends = cfg.setdefault("backends", {})
    existing = backends.get(name) or {}
    if existing.get("type") == "local":
        print(f"Error: '{name}' is the local backend; provisioning targets remote SSH machines.")
        sys.exit(1)

    ssh_host = (getattr(args, "ssh", None) or existing.get("ssh_host") or "").strip()
    if not ssh_host:
        print(f"Error: node '{name}' has no SSH host. Pass --ssh <alias-or-user@host>.")
        sys.exit(1)
    if ssh_host.startswith("-"):
        print(f"Error: invalid SSH host '{ssh_host}'.")
        sys.exit(1)
    ssh_port = getattr(args, "ssh_port", None) or existing.get("ssh_port")

    probe_target = {"type": "ssh", "ssh_host": ssh_host}
    if ssh_port:
        probe_target["ssh_port"] = int(ssh_port)

    print(f"=== REMOTE AUTO-PROVISIONING ({name} via SSH {ssh_host}) ===")
    print("  Probing remote hardware over SSH...", flush=True)
    hw = probe_node_hardware(probe_target)
    gpu_s = hw.get("gpu") or "CPU only"
    vram_s = f"{hw.get('vram_gb', 0.0):.1f} GB VRAM" if hw.get("vram_gb") else "no dedicated VRAM"
    ram_s = f"{hw.get('ram_gb', 0.0):.1f} GB RAM" if hw.get("ram_gb") else "RAM unknown"
    print(f"  Hardware      : {gpu_s} | {vram_s} | {ram_s} (vendor={hw.get('gpu_vendor')})")

    target_ip = (getattr(args, "ip", None) or _resolve_ssh_hostname(ssh_host, ssh_port)).strip()
    allow_ip = (getattr(args, "allow_ip", None) or _detect_local_ip_for_target(target_ip) or "").strip()
    default_port = 8080 if engine == "llama.cpp" else 11434
    port = int(getattr(args, "port", None) or default_port)
    new_url = f"http://{target_ip}:{port}"

    if engine == "llama.cpp":
        profile = select_llama_cpp_profile(
            hw,
            tier_override=getattr(args, "tier", None),
            hf_override=getattr(args, "hf", None),
            alias_override=getattr(args, "alias", None),
            ctx_override=getattr(args, "ctx", None),
            force_vulkan=bool(getattr(args, "vulkan", False)),
        )
        script = build_llama_cpp_provision_script(
            profile,
            port=port,
            allow_ip=allow_ip or None,
            rebuild=bool(getattr(args, "rebuild", False)),
            stop_ollama=not bool(getattr(args, "keep_ollama", False)),
        )
        desc = f"{name} llama-server ({gpu_s} + {hw.get('ram_gb', 0.0):.0f} GB RAM)"
        print(f"  Engine        : llama.cpp ({profile['build_backend']})")
        print(f"  Model         : {profile['hf']} (alias={profile['alias']}, ctx={profile['ctx']}, batch={profile['batch']})")
        if profile.get("draft_hf"):
            print(f"  Draft model   : {profile['draft_hf']} (speculative decoding)")
    else:
        is_amd = hw.get("gpu_vendor") == "amd" or bool(getattr(args, "vulkan", False))
        vram = float(hw.get("vram_gb") or 0.0)
        ram = float(hw.get("ram_gb") or 0.0)
        max_models = 2 if vram >= 15.0 else 1
        pull_model = getattr(args, "model", None)
        if not pull_model:
            if vram >= 14.0:
                pull_model = "qwen3:14b"
            elif vram >= 7.5:
                pull_model = "qwen3.5:9b"
            elif vram >= 5.0:
                pull_model = "qwen2.5-coder:7b"
            elif ram >= 24.0:
                pull_model = "glm-4.7-flash"
            else:
                pull_model = "qwen3:4b"
        script = build_ollama_provision_script(
            port=port,
            allow_ip=allow_ip or None,
            max_models=max_models,
            enable_vulkan=is_amd,
            pull_model=pull_model,
        )
        desc = f"{name} Ollama LAN ({gpu_s} + {ram:.0f} GB RAM)"
        print(f"  Engine        : ollama ({'Vulkan AMD' if is_amd else hw.get('gpu_vendor', 'auto')})")
        print(f"  Model         : {pull_model}")

    print(f"  Direct URL    : {new_url}")
    print(f"  Firewall allow: {allow_ip or '(not auto-detected; pass --allow-ip)'}")

    if getattr(args, "dry_run", False):
        print("\n--- [dry-run] Remote provisioning script ---")
        print(script)
        print(f"\n[dry-run] Would register '{name}' -> type=http, engine={engine}, url={new_url}, ssh_host={ssh_host}")
        return True

    cmd = ["ssh", "-t"]
    if ssh_port:
        cmd += ["-p", str(int(ssh_port))]
    cmd += ["--", ssh_host, f"bash -lc {shlex.quote(script)}"]
    print(f"\n[{name}] Running automated setup on {ssh_host} (sudo password may be requested)...", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"[{name}] ERROR: remote provisioning failed (exit {proc.returncode}). Config not modified.")
        sys.exit(1)

    if existing.get("type") == "ssh":
        _nodes_attr("stop_backend", stop_backend)(name, existing)

    node_role = get_node_role(cfg, name, existing) if existing else "child"
    entry = {
        "type": "http",
        "node_role": node_role,
        "enabled": True,
        "url": new_url,
        "ssh_host": ssh_host,
        "description": existing.get("description") or desc,
        "max_concurrency": 2 if float(hw.get("vram_gb") or 0.0) >= 15.0 else 1,
        "vram_constrained": float(hw.get("vram_gb") or 0.0) < 15.0,
    }
    if ssh_port:
        entry["ssh_port"] = int(ssh_port)
    if engine != "ollama":
        entry["engine"] = engine
    backends[name] = entry
    save_config(cfg)

    check_ep = f"{new_url}/v1/models" if engine == "llama.cpp" else f"{new_url}/api/version"
    up = _nodes_attr("http_is_up", http_is_up)(check_ep, timeout=5.0)
    print(f"\n[{name}] Provisioned & registered -> {new_url} (engine={engine}, status={'ONLINE' if up else 'STARTING — downloading model in systemd'})")
    if up and not getattr(args, "no_sync", False):
        from .opencode import prepare_opencode_for_available_machines

        print()
        prepare_opencode_for_available_machines(force=True, no_upgrade=True)
    else:
        print(f"  Tip: watch model download progress with: ssh {ssh_host} 'journalctl -u llama-server -f'")
        print("  Once ready, run: llm-stack opencode prepare --force")
    return True
