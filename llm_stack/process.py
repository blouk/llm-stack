"""Process liveness, /proc PID verification, SSH tunnel commands, and bounded log rotation."""

import os
import shutil
import signal
import time

DEFAULT_MAX_LOG_BYTES = 5 * 1024 * 1024


def rotate_log_if_needed(log_path, max_bytes=DEFAULT_MAX_LOG_BYTES):
    """Rotate log_path to '<log_path>.1' when it exceeds max_bytes to bound disk usage."""
    if max_bytes <= 0:
        return False
    try:
        if not os.path.isfile(log_path) or os.path.getsize(log_path) < max_bytes:
            return False
        os.replace(log_path, f"{log_path}.1")
        return True
    except OSError:
        return False


def build_ssh_tunnel_cmd(binfo):
    """
    Build an ssh (or opt-in autossh) port-forward command and environment for an SSH backend.
    Defaults to plain `ssh` so the router's exponential-backoff watchdog acts as the single supervisor
    without competing retry loops; set `use_autossh: true` or `LLM_STACK_USE_AUTOSSH=1` to opt into autossh.
    """
    ssh_host = (binfo.get("ssh_host") or "").strip()
    local_port = binfo.get("local_port")
    if not ssh_host or not local_port:
        raise ValueError("Missing ssh_host or local_port")
    if ssh_host.startswith("-"):
        raise ValueError(f"Invalid ssh_host '{ssh_host}': must not start with '-'")
    remote_port = int(binfo.get("remote_port", 11434))
    ssh_port = binfo.get("ssh_port")

    want_autossh = bool(binfo.get("use_autossh")) or (
        os.environ.get("LLM_STACK_USE_AUTOSSH", "").strip().lower() in ("1", "true", "yes")
    )
    autossh_bin = shutil.which("autossh") if want_autossh else None
    env = os.environ.copy()
    if autossh_bin:
        env["AUTOSSH_GATETIME"] = "0"
        cmd = [autossh_bin, "-M", "0", "-NT"]
        tool_lbl = "autossh"
    else:
        cmd = ["ssh", "-NT"]
        tool_lbl = "SSH"
    cmd += [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2",
    ]
    if ssh_port:
        cmd += ["-p", str(int(ssh_port))]
    cmd += ["-L", f"127.0.0.1:{int(local_port)}:127.0.0.1:{remote_port}", "--", ssh_host]
    return cmd, env, tool_lbl


def _is_zombie_pid(pid):
    """On Linux, return True if /proc/<pid>/stat indicates a zombie ('Z') process."""
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
            stat_txt = f.read()
        rparen = stat_txt.rfind(")")
        if rparen != -1:
            rest = stat_txt[rparen + 1 :].lstrip()
            if rest and rest[0] == "Z":
                return True
    except OSError:
        pass
    return False


def pid_alive(pid, is_zombie_fn=None):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    z_chk = is_zombie_fn or _is_zombie_pid
    return not z_chk(pid)


def _pid_matches_expected(pid, expected_substr):
    """On Linux, verify /proc/<pid>/cmdline executable matches the expected process to guard against PID reuse."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if not expected_substr:
        return True
    cmdline_path = f"/proc/{pid}/cmdline"
    try:
        with open(cmdline_path, "rb") as f:
            raw = f.read()
        parts = [p.decode("utf-8", errors="replace").lower() for p in raw.split(b"\x00") if p]
        if not parts:
            # Empty cmdline corresponds to kernel threads or zombie processes
            return False
        target = expected_substr.lower()
        exe_base = os.path.basename(parts[0])
        if target in exe_base:
            return True
        if exe_base.startswith("python"):
            # Skip interpreter flags, including two-token flags like `-W ignore` or `-X utf8`, and stop at `-c`/`-m`
            idx = 1
            while idx < len(parts):
                tok = parts[idx]
                if tok in ("-c", "-m"):
                    return False
                if tok in ("-w", "-x", "--check-hash-based-pycs"):
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                return target in tok
            return False
        for tok in parts[1:]:
            if not tok.startswith("-"):
                return target in tok
        return False
    except OSError:
        # Only fall back to permissive matching on non-Linux systems lacking /proc
        return not os.path.isdir("/proc")


def _infer_expected_process(pid_filename):
    if pid_filename.startswith("ollama-"):
        return "ollama"
    if pid_filename.startswith("tunnel-"):
        return "ssh"
    if pid_filename == "router.pid":
        return "router.py"
    return None


def read_pidfile_alive(run_dir, pid_filename, expected_substr=None, alive_fn=None, match_fn=None):
    """Return PID if pid_filename inside run_dir points to a live matching process; else None."""
    path = os.path.join(run_dir, pid_filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as pf:
            pid = int(pf.read().strip())
    except Exception:
        return None
    if pid <= 0:
        return None
    expected = expected_substr if expected_substr is not None else _infer_expected_process(pid_filename)
    chk_alive = alive_fn or pid_alive
    chk_match = match_fn or _pid_matches_expected
    if chk_alive(pid) and chk_match(pid, expected):
        return pid
    return None


def stop_pidfile(run_dir, label, pid_filename, expected_substr=None, alive_fn=None, match_fn=None):
    path = os.path.join(run_dir, pid_filename)
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as pf:
            pid = int(pf.read().strip())
    except Exception:
        pid = None
    if not isinstance(pid, int) or pid <= 0:
        try:
            os.remove(path)
        except OSError:
            pass
        return False

    expected = expected_substr if expected_substr is not None else _infer_expected_process(pid_filename)
    chk_alive = alive_fn or pid_alive
    chk_match = match_fn or _pid_matches_expected
    stopped = False
    if chk_alive(pid):
        if not chk_match(pid, expected):
            print(f"[{label}] Stale PID {pid} belongs to an unrelated process; removing pidfile only")
        else:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(10):
                    if not chk_alive(pid):
                        break
                    time.sleep(0.2)
                if chk_alive(pid) and chk_match(pid, expected):
                    os.kill(pid, signal.SIGKILL)
                stopped = True
                print(f"[{label}] Stopped (PID {pid})")
            except OSError:
                pass
    try:
        os.remove(path)
    except OSError:
        pass
    return stopped


def stop_matching_procs(label, argv_predicate, pass_pid=False):
    """Safely locate, SIGTERM, and wait for matching processes via /proc/<pid>/cmdline."""
    if not os.path.isdir("/proc"):
        return False
    my_pid = os.getpid()
    targets = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        matched = argv_predicate(pid, parts) if pass_pid else argv_predicate(parts)
        if matched:
            targets.append(pid)

    stopped = False
    signaled = []
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
            stopped = True
            print(f"[{label}] Stopped fallback process (PID {pid})")
        except OSError:
            pass

    if signaled:
        deadline = time.monotonic() + 2.0
        while signaled and time.monotonic() < deadline:
            signaled = [p for p in signaled if pid_alive(p)]
            if signaled:
                time.sleep(0.1)
        for pid in signaled:
            if pid_alive(p := pid):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
    return stopped
