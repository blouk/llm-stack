# llm-stack

Routeur unifié (compatible **OpenAI `/v1`** et **Ollama `/api`**) et outil CLI zéro-dépendance (Python 3 stdlib) pour orchestrer plusieurs instances **Ollama** sur une ou plusieurs machines (local, tunnels SSH chiffrés, ou endpoints HTTP LAN).

## Fonctionnalités

- **Point d'entrée unique** sur `http://127.0.0.1:11400` (streaming SSE/NDJSON, compatible Continue, Cline, Roo Code, Open WebUI, SDK OpenAI et clients Ollama).
- **Routage par rôles** (`code-fast`, `chat-general`, `architect-14b`, etc.) ou par préfixe explicite (`<machine>/<modele>`).
- **Gestion dynamique des machines à chaud** : ajout, désactivation/réactivation et suppression sans redémarrer le routeur, avec attribution automatique des ports locaux pour les tunnels SSH.
- **Zéro dépendance externe** : Python 3 standard + `ssh` + `ollama`.

## Installation

```bash
chmod +x llm-stack router.py cli.py
ln -sf "$(pwd)/llm-stack" ~/.local/bin/llm-stack
cp config.example.json config.json   # puis adaptez vos machines, ou utilisez `llm-stack node add`
```

*(Note : `config.json`, `run/` et `logs/` sont dans `.gitignore` pour ne jamais versionner vos hôtes/IP personnels ni l'état runtime.)*

## Utilisation

### Cycle de vie
```bash
llm-stack start          # Démarre Ollama local + tunnels SSH actifs + routeur :11400
llm-stack status         # État des machines, modèles installés et VRAM utilisée
llm-stack test           # Benchmark tok/s sur les machines actives
llm-stack warmup         # Précharge les modèles en mémoire
llm-stack stop           # Arrête proprement routeur, tunnels SSH et Ollama local
llm-stack logs           # Affiche les derniers logs
```

### Gérer les machines (à chaud)
```bash
llm-stack node list
llm-stack node add lou --ssh lou --desc "PC Linux RX 5600 XT"
llm-stack node add gpu2 --ssh user@192.168.1.50 --ssh-port 2222 --desc "Serveur distant"
llm-stack node add lan1 --url http://192.168.1.60:11434 --desc "Ollama LAN direct"

llm-stack node disable lou   # Ferme le tunnel sans supprimer la config
llm-stack node enable lou    # Réouvre le tunnel immédiatement
llm-stack node remove gpu2   # Ferme le tunnel et nettoie les rôles associés
```

### Gérer les rôles
```bash
llm-stack role list
llm-stack role add architect-14b lou qwen2.5-coder:14b --ctx 8192
llm-stack role remove architect-14b
```

### Appels directs & démo multi-agents
```bash
llm-stack ask code-fast "Ecris un script bash de backup"
llm-stack delegate "Creer une API FastAPI de todo list avec SQLite"
```

## Configuration des clients

- **API OpenAI compatible** : `http://127.0.0.1:11400/v1` (clé API : n'importe quelle chaîne, ex. `local`)
- **API Ollama** : `http://127.0.0.1:11400`
- **Modèles** : utilisez les noms de rôles (`code-fast`, `architect-14b`, …) ou `<machine>/<modele>`.
