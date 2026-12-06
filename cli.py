#!/usr/bin/env python3
"""
CLI unifie pour llm-stack :
- Gestion du cycle de vie : start | stop | restart | status | logs
- Gestion dynamique des machines : node list|add|remove|enable|disable
- Gestion dynamique des roles : role list|add|remove
- Usage & tests : warmup | test | ask | delegate
"""

import argparse
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

STACK_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("LLM_STACK_CONFIG", os.path.join(STACK_DIR, "config.json"))
EXAMPLE_CONFIG_PATH = os.path.join(STACK_DIR, "config.example.json")
RUN_DIR = os.path.join(STACK_DIR, "run")
LOG_DIR = os.path.join(STACK_DIR, "logs")
OLLAMA_BIN = (
    os.environ.get("OLLAMA_BIN")
    or shutil.which("ollama")
    or os.path.expanduser("~/.local/bin/ollama")
)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def ensure_dirs():
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def ensure_config():
    if not os.path.exists(CONFIG_PATH) and os.path.exists(EXAMPLE_CONFIG_PATH):
        shutil.copyfile(EXAMPLE_CONFIG_PATH, CONFIG_PATH)
        print(f"[init] {CONFIG_PATH} cree depuis {EXAMPLE_CONFIG_PATH}")


def load_config():
    ensure_config()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg):
    tmp_path = CONFIG_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, CONFIG_PATH)


def router_url(cfg):
    return f"http://{cfg.get('router_host', '127.0.0.1')}:{cfg.get('router_port', 11400)}"


def is_enabled(binfo):
    return binfo.get("enabled", True) is not False


def http_get_json(url, timeout=2.5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def http_is_up(url, timeout=1.5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def wait_http(url, max_tries=25, interval=0.5):
    for _ in range(max_tries):
        if http_is_up(url):
            return True
        time.sleep(interval)
    return False


def http_post_json(url, payload, timeout=300.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        backend = r.headers.get("X-LLM-Backend", "?")
        model = r.headers.get("X-LLM-Model", "?")
        body = json.loads(r.read().decode("utf-8"))
        return body, backend, model


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_pidfile(label, pid_filename):
    path = os.path.join(RUN_DIR, pid_filename)
    if not os.path.exists(path):
        return False
    try:
        pid = int(open(path, "r", encoding="utf-8").read().strip())
    except Exception:
        os.remove(path)
        return False

    stopped = False
    if pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(10):
                if not pid_alive(pid):
                    break
                time.sleep(0.2)
            if pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
            stopped = True
            print(f"[{label}] Arrete (PID {pid})")
        except OSError:
            pass
    try:
        os.remove(path)
    except OSError:
        pass
    return stopped


def find_free_local_port(cfg, start_port=11435):
    used = {int(cfg.get("router_port", 11400))}
    for b in cfg.get("backends", {}).values():
        for key in ("port", "local_port"):
            if key in b and b[key] is not None:
                used.add(int(b[key]))
        p = urllib.parse.urlparse(b.get("url", ""))
        if p.hostname in ("127.0.0.1", "localhost") and p.port:
            used.add(int(p.port))

    port = start_port
    while port < 65000:
        if port not in used:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        port += 1
    raise RuntimeError("Aucun port local libre trouve")


def start_backend(name, binfo):
    ensure_dirs()
    btype = binfo.get("type", "http")
    url = binfo["url"].rstrip("/")

    if not is_enabled(binfo):
        print(f"[{name}] Desactive (ignore)")
        return True

    if btype == "local":
        port = int(binfo.get("port", 11434))
        if http_is_up(f"{url}/api/version"):
            print(f"[{name}] Ollama local deja actif sur {url}")
            return True
        print(f"[{name}] Demarrage Ollama local sur 127.0.0.1:{port}...")
        env = os.environ.copy()
        env.update(
            {
                "OLLAMA_HOST": f"127.0.0.1:{port}",
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_KEEP_ALIVE": "15m",
                "OLLAMA_MAX_LOADED_MODELS": "2",
            }
        )
        log_path = os.path.join(LOG_DIR, f"ollama-{name}.log")
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                [OLLAMA_BIN, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, f"ollama-{name}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=30):
            print(f"[{name}] OK -> {url}")
            return True
        print(f"[{name}] ERREUR: Ollama ne repond pas (voir {log_path})")
        return False

    if btype == "ssh":
        if http_is_up(f"{url}/api/version"):
            print(f"[{name}] Tunnel SSH deja actif sur {url}")
            return True
        stop_pidfile(name, f"tunnel-{name}.pid")
        ssh_host = binfo["ssh_host"]
        local_port = int(binfo["local_port"])
        remote_port = int(binfo.get("remote_port", 11434))
        ssh_port = binfo.get("ssh_port")

        cmd = [
            "ssh",
            "-NT",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
        ]
        if ssh_port:
            cmd += ["-p", str(ssh_port)]
        cmd += ["-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}", ssh_host]

        print(f"[{name}] Ouverture tunnel SSH (127.0.0.1:{local_port} -> {ssh_host}:{remote_port})...")
        log_path = os.path.join(LOG_DIR, f"tunnel-{name}.log")
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        with open(os.path.join(RUN_DIR, f"tunnel-{name}.pid"), "w", encoding="utf-8") as pf:
            pf.write(str(proc.pid))
        if wait_http(f"{url}/api/version", max_tries=20):
            print(f"[{name}] OK -> {url} (via SSH {ssh_host})")
            return True
        print(f"[{name}] ATTENTION: tunnel ouvert mais service distant muet sur {url} (voir {log_path})")
        return False

    # type == "http"
    if http_is_up(f"{url}/api/tags") or http_is_up(f"{url}/v1/models"):
        print(f"[{name}] Endpoint HTTP direct joignable -> {url}")
        return True
    print(f"[{name}] ATTENTION: endpoint HTTP direct injoignable -> {url}")
    return False


def stop_backend(name, binfo):
    btype = binfo.get("type", "http")
    if btype == "local":
        stop_pidfile(name, f"ollama-{name}.pid")
        if name == "local":
            stop_pidfile(name, "ollama-local.pid")
    elif btype == "ssh":
        stopped = stop_pidfile(name, f"tunnel-{name}.pid")
        if not stopped and binfo.get("local_port"):
            pattern = f"127.0.0.1:{binfo['local_port']}:127.0.0.1:{binfo.get('remote_port', 11434)}"
            subprocess.run(["pkill", "-f", pattern], stderr=subprocess.DEVNULL)


def start_router(cfg):
    ensure_dirs()
    rurl = router_url(cfg)
    if http_is_up(f"{rurl}/health"):
        print(f"[router] Routeur deja actif sur {rurl}")
        return True
    print(f"[router] Demarrage du routeur unifie sur {rurl}...")
    log_path = os.path.join(LOG_DIR, "router.log")
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(STACK_DIR, "router.py")],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with open(os.path.join(RUN_DIR, "router.pid"), "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))
    if wait_http(f"{rurl}/health", max_tries=20):
        print(f"[router] OK -> {rurl} (OpenAI: /v1 | Ollama: /api)")
        return True
    print(f"[router] ERREUR: le routeur ne repond pas (voir {log_path})")
    return False


def cmd_start():
    cfg = load_config()
    for name, binfo in cfg.get("backends", {}).items():
        if is_enabled(binfo):
            start_backend(name, binfo)
    start_router(cfg)
    print()
    cmd_status()


def cmd_stop():
    cfg = load_config()
    if not stop_pidfile("router", "router.pid"):
        subprocess.run(
            ["pkill", "-f", os.path.join(STACK_DIR, "router.py")],
            stderr=subprocess.DEVNULL,
        )
    for name, binfo in cfg.get("backends", {}).items():
        stop_backend(name, binfo)
    for path in glob.glob(os.path.join(RUN_DIR, "tunnel-*.pid")):
        fname = os.path.basename(path)
        stop_pidfile(fname.replace(".pid", ""), fname)


def cmd_status():
    cfg = load_config()
    rurl = router_url(cfg)
    r_up = http_is_up(f"{rurl}/health")

    print("=== LLM STACK STATUS ===")
    print(f"Router API ({rurl}) : {'UP' if r_up else 'DOWN'}")
    print()

    for name, binfo in cfg.get("backends", {}).items():
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo["url"]
        desc = binfo.get("description", "")

        if not enabled:
            print(f"--- {name} [{btype} | DISABLED] ({url}) ---")
            if desc:
                print(f"  Info : {desc}")
            print("  (desactive)")
            continue

        tags = http_get_json(f"{url}/api/tags")
        ps = http_get_json(f"{url}/api/ps")
        up_lbl = "UP" if tags is not None else "DOWN"
        print(f"--- {name} [{btype} | {up_lbl}] ({url}) ---")
        if desc:
            print(f"  Info : {desc}")
        if tags is None:
            print("  (hors ligne)")
            continue
        names = [m["name"] for m in tags.get("models", [])]
        print(f"  Modeles installes ({len(names)}) : {', '.join(names) if names else 'aucun'}")
        loaded = (ps or {}).get("models", [])
        if loaded:
            for m in loaded:
                size_gb = m.get("size", 0) / (1024**3)
                vram_gb = m.get("size_vram", 0) / (1024**3)
                pct = (vram_gb / size_gb * 100) if size_gb > 0 else 0
                print(
                    f"  Charge en memoire : {m['name']} "
                    f"({size_gb:.1f} Go total, {vram_gb:.1f} Go VRAM = {pct:.0f}% GPU)"
                )
        else:
            print("  Charge en memoire : aucun (a froid)")

    print(f"\n--- Roles disponibles sur {rurl} ---")
    backends = cfg.get("backends", {})
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo["backend"]
        b_ok = bname in backends and is_enabled(backends[bname])
        flag = "" if b_ok else " [BACKEND DESACTIVE]"
        ctx = rinfo.get("options", {}).get("num_ctx", "-")
        print(f"  {rname:15s} -> {bname:10s} : {rinfo['model']} (ctx={ctx}){flag}")


# --- NODE MANAGEMENT ---

def cmd_node_list():
    cfg = load_config()
    print(f"{'NOM':14s} {'ETAT':10s} {'TYPE':6s} {'ONLINE':7s} {'ENDPOINT':26s} {'CIBLE / DESCRIPTION'}")
    print("-" * 95)
    for name, binfo in cfg.get("backends", {}).items():
        enabled = is_enabled(binfo)
        btype = binfo.get("type", "http")
        url = binfo["url"]
        if enabled:
            tags = http_get_json(f"{url}/api/tags")
            online = f"UP({len(tags.get('models', []))})" if tags is not None else "DOWN"
        else:
            online = "-"
        extra = ""
        if btype == "ssh":
            extra = f"ssh:{binfo.get('ssh_host')}:{binfo.get('remote_port', 11434)} "
        desc = binfo.get("description", "")
        print(
            f"{name:14s} {'enabled' if enabled else 'disabled':10s} {btype:6s} {online:7s} "
            f"{url:26s} {extra}{desc}"
        )


def cmd_node_add(args):
    cfg = load_config()
    name = args.name.lower()
    if not NAME_RE.match(name):
        print(f"Erreur: nom de machine invalide '{name}' (utiliser a-z, 0-9, -, _).")
        sys.exit(1)

    backends = cfg.setdefault("backends", {})
    if name in backends and not args.replace:
        print(f"Erreur: la machine '{name}' existe deja (utilisez --replace pour l'ecraser).")
        sys.exit(1)

    if bool(args.ssh) == bool(args.url):
        print("Erreur: specifiez exactement une option parmi --ssh <hote_ssh> OU --url <http://host:port>.")
        sys.exit(1)

    if args.ssh:
        local_port = args.local_port or find_free_local_port(cfg)
        entry = {
            "type": "ssh",
            "enabled": True,
            "ssh_host": args.ssh,
            "remote_port": args.remote_port,
            "local_port": local_port,
            "url": f"http://127.0.0.1:{local_port}",
            "description": args.desc or f"Machine distante via SSH ({args.ssh})",
        }
        if args.ssh_port:
            entry["ssh_port"] = args.ssh_port
    else:
        parsed = urllib.parse.urlparse(args.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            print(f"Erreur: URL invalide '{args.url}' (exemple: http://192.168.129.220:11434)")
            sys.exit(1)
        entry = {
            "type": "http",
            "enabled": True,
            "url": args.url.rstrip("/"),
            "description": args.desc or f"Endpoint HTTP direct ({args.url})",
        }

    backends[name] = entry
    save_config(cfg)
    print(f"Machine '{name}' ajoutee dans {CONFIG_PATH} -> {entry['url']}")

    if http_is_up(f"{router_url(cfg)}/health") or args.connect:
        ok = start_backend(name, entry)
        if ok:
            tags = http_get_json(f"{entry['url']}/api/tags")
            models = [m["name"] for m in (tags or {}).get("models", [])]
            if models:
                print(f"  Modeles detectes sur '{name}' : {', '.join(models)}")
                print(f"  Utilisable immediatement via '{name}/{models[0]}'")
                print(f"  Pour creer un role dedie : llm-stack role add mon-role {name} {models[0]}")


def cmd_node_remove(args):
    cfg = load_config()
    name = args.name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Erreur: machine '{name}' introuvable.")
        sys.exit(1)
    if name == "local" and not args.force:
        print("Erreur: utilisez 'llm-stack node disable local' ou ajoutez --force pour supprimer 'local'.")
        sys.exit(1)

    binfo = backends[name]
    stop_backend(name, binfo)
    del backends[name]

    removed_roles = []
    if not args.keep_roles:
        roles = cfg.get("roles", {})
        for rname in list(roles.keys()):
            if roles[rname].get("backend") == name:
                del roles[rname]
                removed_roles.append(rname)

    if cfg.get("default_backend") == name and backends:
        cfg["default_backend"] = next(iter(backends.keys()))

    save_config(cfg)
    print(f"Machine '{name}' retiree de {CONFIG_PATH}.")
    if removed_roles:
        print(f"Roles associes supprimes : {', '.join(removed_roles)}")


def cmd_node_toggle(name, enable):
    cfg = load_config()
    name = name.lower()
    backends = cfg.get("backends", {})
    if name not in backends:
        print(f"Erreur: machine '{name}' introuvable.")
        sys.exit(1)

    backends[name]["enabled"] = enable
    save_config(cfg)

    if enable:
        print(f"Machine '{name}' activee.")
        if http_is_up(f"{router_url(cfg)}/health"):
            start_backend(name, backends[name])
    else:
        stop_backend(name, backends[name])
        print(f"Machine '{name}' desactivee (configuration conservee).")


# --- ROLE MANAGEMENT ---

def cmd_role_list():
    cfg = load_config()
    backends = cfg.get("backends", {})
    print(f"{'ROLE':16s} {'MACHINE':12s} {'ETAT':10s} {'CTX':7s} {'MODELE'}")
    print("-" * 85)
    for rname, rinfo in cfg.get("roles", {}).items():
        bname = rinfo["backend"]
        binfo = backends.get(bname)
        state = "enabled" if (binfo and is_enabled(binfo)) else "disabled"
        ctx = str(rinfo.get("options", {}).get("num_ctx", "-"))
        print(f"{rname:16s} {bname:12s} {state:10s} {ctx:7s} {rinfo['model']}")


def cmd_role_add(args):
    cfg = load_config()
    rname = args.role.lower()
    bname = args.node.lower()
    if not NAME_RE.match(rname):
        print(f"Erreur: nom de role invalide '{rname}'.")
        sys.exit(1)
    if bname not in cfg.get("backends", {}):
        print(f"Erreur: machine '{bname}' inconnue. Machines configurees: {', '.join(cfg.get('backends', {}).keys())}")
        sys.exit(1)

    entry = {
        "backend": bname,
        "model": args.model,
        "description": args.desc or f"Role {rname} sur {bname} ({args.model})",
    }
    if args.ctx:
        entry["options"] = {"num_ctx": args.ctx}

    cfg.setdefault("roles", {})[rname] = entry
    save_config(cfg)
    print(f"Role '{rname}' configure -> {bname}:{args.model} (actif immediatement)")


def cmd_role_remove(args):
    cfg = load_config()
    rname = args.role.lower()
    roles = cfg.get("roles", {})
    if rname not in roles:
        print(f"Erreur: role '{rname}' introuvable.")
        sys.exit(1)
    del roles[rname]
    save_config(cfg)
    print(f"Role '{rname}' supprime.")


# --- BENCHMARK / CHAT / DELEGATE ---

def stream_chat(cfg, role, messages):
    rurl = router_url(cfg)
    data = json.dumps({"model": role, "messages": messages, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{rurl}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    full_text = []
    stats = {}
    with urllib.request.urlopen(req, timeout=600.0) as r:
        backend = r.headers.get("X-LLM-Backend", "?")
        model = r.headers.get("X-LLM-Model", "?")
        print(f"\033[2m[{role} -> {backend}:{model}]\033[0m", flush=True)
        for line in r:
            if not line.strip():
                continue
            chunk = json.loads(line.decode("utf-8"))
            content = chunk.get("message", {}).get("content", "")
            if content:
                sys.stdout.write(content)
                sys.stdout.flush()
                full_text.append(content)
            if chunk.get("done"):
                stats = chunk
        print()
    eval_count = stats.get("eval_count", 0)
    eval_ns = stats.get("eval_duration", 0)
    if eval_count and eval_ns:
        tps = eval_count / (eval_ns / 1e9)
        print(f"\033[2m({eval_count} tokens @ {tps:.1f} tok/s)\033[0m")
    return "".join(full_text)


def cmd_test(target_roles):
    cfg = load_config()
    rurl = router_url(cfg)
    backends = cfg.get("backends", {})
    roles = cfg.get("roles", {})

    if not target_roles:
        defaults = [
            r
            for r in ("code-fast", "lou-fast", "architect-14b")
            if r in roles and is_enabled(backends.get(roles[r]["backend"], {}))
        ]
        seen_backends = {roles[r]["backend"] for r in defaults}
        for rname, rinfo in roles.items():
            b = rinfo["backend"]
            if b not in seen_backends and b in backends and is_enabled(backends[b]):
                defaults.append(rname)
                seen_backends.add(b)
        target_roles = defaults

    prompt = "Reponds en exactement 2 phrases courtes en francais: qu'est-ce qu'un tunnel SSH ?"
    print(f"=== BENCHMARK ROUTEUR UNIFIE ({rurl}) ===\n")
    for role in target_roles:
        t0 = time.time()
        try:
            body, backend, model = http_post_json(
                f"{rurl}/api/chat",
                {
                    "model": role,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=240.0,
            )
            wall = time.time() - t0
            eval_c = body.get("eval_count", 0)
            eval_ns = body.get("eval_duration", 0)
            load_s = body.get("load_duration", 0) / 1e9
            tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
            ans = body.get("message", {}).get("content", "").strip().replace("\n", " ")
            print(f"[{role}] -> {backend}:{model}")
            print(f"  Vitesse : {tps:.1f} tok/s | Tokens : {eval_c} | Chargement : {load_s:.1f}s | Total : {wall:.1f}s")
            print(f"  Reponse : {ans[:180]}")
            print()
        except Exception as exc:
            print(f"[{role}] ERREUR : {exc}\n")

    print("--- Etat VRAM apres benchmark ---")
    for name, binfo in backends.items():
        if not is_enabled(binfo):
            continue
        ps = http_get_json(f"{binfo['url']}/api/ps")
        for m in (ps or {}).get("models", []):
            size_gb = m.get("size", 0) / (1024**3)
            vram_gb = m.get("size_vram", 0) / (1024**3)
            pct = (vram_gb / size_gb * 100) if size_gb > 0 else 0
            print(f"  {name:14s} | {m['name']:30s} | {vram_gb:.1f}/{size_gb:.1f} Go VRAM ({pct:.0f}% GPU)")


def cmd_warmup(roles):
    cfg = load_config()
    rurl = router_url(cfg)
    if not roles:
        roles = [r for r in ("code-fast", "lou-7b") if r in cfg.get("roles", {})]
    for role in roles:
        print(f"Prechargement de '{role}'...", flush=True)
        try:
            _, backend, model = http_post_json(
                f"{rurl}/api/generate",
                {"model": role, "prompt": "", "stream": False},
                timeout=180.0,
            )
            print(f"  OK -> {backend}:{model} charge en memoire.")
        except Exception as exc:
            print(f"  ERREUR sur {role}: {exc}")


def cmd_ask(role, prompt_parts):
    cfg = load_config()
    stream_chat(cfg, role, [{"role": "user", "content": " ".join(prompt_parts)}])


def cmd_delegate(task_parts):
    cfg = load_config()
    task = " ".join(task_parts)
    print("=== ETAPE 1 : Sous-agent Architecte 14B ===")
    plan = stream_chat(
        cfg,
        "architect-14b",
        [
            {
                "role": "system",
                "content": "Tu es un architecte logiciel concis. Produis un plan technique court (5 points max) et les cas limites a gerer, sans ecrire le code complet.",
            },
            {"role": "user", "content": task},
        ],
    )
    print("\n=== ETAPE 2 : Agent Code Rapide ===")
    stream_chat(
        cfg,
        "code-fast",
        [
            {
                "role": "system",
                "content": "Tu es un developpeur expert. Implemente proprement la tache en suivant exactement le plan d'architecture fourni.",
            },
            {
                "role": "user",
                "content": f"Tache:\n{task}\n\nPlan valide par l'architecte:\n{plan}\n\nEcris le code complet et propre.",
            },
        ],
    )


def cmd_logs():
    files = sorted(glob.glob(os.path.join(LOG_DIR, "*.log")))
    if not files:
        print("Aucun log.")
        return
    for fpath in files:
        print(f"=== {os.path.basename(fpath)} ===")
        try:
            lines = open(fpath, "r", encoding="utf-8", errors="replace").readlines()
            for line in lines[-20:]:
                sys.stdout.write(line)
        except Exception as exc:
            print(f"(erreur lecture: {exc})")
        print()


def build_parser():
    p = argparse.ArgumentParser(
        prog="llm-stack",
        description="Pilote une stack Ollama multi-machines avec routeur unifie (OpenAI + Ollama).",
    )
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("start", help="Demarre toutes les machines activees + routeur unifie")
    sub.add_parser("stop", help="Arrete le routeur, tous les tunnels SSH et Ollama local")
    sub.add_parser("restart", help="Redemarre toute la stack")
    sub.add_parser("status", help="Affiche l'etat des machines, GPU/VRAM et roles")
    sub.add_parser("logs", help="Affiche les derniers logs")

    p_warm = sub.add_parser("warmup", help="Precharge des roles en memoire")
    p_warm.add_argument("roles", nargs="*")

    p_test = sub.add_parser("test", help="Benchmark chronometre via le routeur unifie")
    p_test.add_argument("roles", nargs="*")

    p_ask = sub.add_parser("ask", help="Interroge directement un role ou node/modele")
    p_ask.add_argument("role")
    p_ask.add_argument("prompt", nargs="+")

    p_del = sub.add_parser("delegate", help="Demo multi-agents (architect-14b -> code-fast)")
    p_del.add_argument("task", nargs="+")

    p_node = sub.add_parser("node", help="Ajouter, retirer, activer ou desactiver une machine")
    nsub = p_node.add_subparsers(dest="node_cmd")

    nsub.add_parser("list", help="Liste toutes les machines configurees")

    p_nadd = nsub.add_parser("add", help="Ajoute une nouvelle machine (via SSH ou URL HTTP)")
    p_nadd.add_argument("name", help="Nom court de la machine (ex: gpu2, mac, serveur)")
    p_nadd.add_argument("--ssh", help="Alias ~/.ssh/config ou user@ip (cree un tunnel SSH)")
    p_nadd.add_argument("--ssh-port", type=int, help="Port SSH si different de 22")
    p_nadd.add_argument("--remote-port", type=int, default=11434, help="Port Ollama distant (defaut: 11434)")
    p_nadd.add_argument("--local-port", type=int, help="Port local du tunnel (defaut: auto >= 11435)")
    p_nadd.add_argument("--url", help="URL HTTP directe (ex: http://192.168.129.220:11434)")
    p_nadd.add_argument("--desc", default="", help="Description lisible de la machine")
    p_nadd.add_argument("--replace", action="store_true", help="Remplace si le nom existe deja")
    p_nadd.add_argument("--connect", action="store_true", help="Ouvre le tunnel meme si le routeur est arrete")

    p_nrm = nsub.add_parser("remove", help="Retire une machine et ferme son tunnel")
    p_nrm.add_argument("name", help="Nom de la machine a retirer")
    p_nrm.add_argument("--keep-roles", action="store_true", help="Conserver les roles qui pointaient dessus")
    p_nrm.add_argument("--force", action="store_true", help="Autoriser la suppression de 'local'")

    p_nen = nsub.add_parser("enable", help="Reactive une machine desactivee")
    p_nen.add_argument("name")

    p_ndis = nsub.add_parser("disable", help="Desactive temporairement une machine (sans la supprimer)")
    p_ndis.add_argument("name")

    p_role = sub.add_parser("role", help="Gerer les alias de roles (ex: code-fast, architect-14b)")
    rsub = p_role.add_subparsers(dest="role_cmd")

    rsub.add_parser("list", help="Liste tous les roles")

    p_radd = rsub.add_parser("add", help="Ajoute ou met a jour un role")
    p_radd.add_argument("role", help="Nom du role (ex: chat-mac, big-32b)")
    p_radd.add_argument("node", help="Nom de la machine cible (ex: local, lou, gpu2)")
    p_radd.add_argument("model", help="Nom exact du modele Ollama sur cette machine")
    p_radd.add_argument("--ctx", type=int, default=8192, help="Contexte par defaut num_ctx (defaut: 8192)")
    p_radd.add_argument("--desc", default="", help="Description du role")

    p_rrm = rsub.add_parser("remove", help="Supprime un role")
    p_rrm.add_argument("role")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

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
    elif args.cmd == "logs":
        cmd_logs()
    elif args.cmd == "warmup":
        cmd_warmup(args.roles)
    elif args.cmd == "test":
        cmd_test(args.roles)
    elif args.cmd == "ask":
        cmd_ask(args.role, args.prompt)
    elif args.cmd == "delegate":
        cmd_delegate(args.task)
    elif args.cmd == "node":
        if args.node_cmd == "list":
            cmd_node_list()
        elif args.node_cmd == "add":
            cmd_node_add(args)
        elif args.node_cmd == "remove":
            cmd_node_remove(args)
        elif args.node_cmd == "enable":
            cmd_node_toggle(args.name, True)
        elif args.node_cmd == "disable":
            cmd_node_toggle(args.name, False)
        else:
            parser.parse_args(["node", "--help"])
    elif args.cmd == "role":
        if args.role_cmd == "list":
            cmd_role_list()
        elif args.role_cmd == "add":
            cmd_role_add(args)
        elif args.role_cmd == "remove":
            cmd_role_remove(args)
        else:
            parser.parse_args(["role", "--help"])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
