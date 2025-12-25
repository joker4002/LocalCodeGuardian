# Local-Code-Guardian

[English](README.md) | [简体中文](README.zh-CN.md) | [Français](README.fr-FR.md)

Un système d’audit de code local, orienté « offline-first », avec indexation incrémentale (basée sur MD5) et recherche en mémoire, conçu pour des GPU grand public.

## Matériel cible

- GPU : NVIDIA RTX 3060 Laptop (6GB VRAM)
- RAM : 32GB

## État actuel de l’implémentation

- Backend FastAPI
  - `POST /audit` : audite un extrait de code avec, en option, un contexte de dépôt (RAG incrémental)
  - `GET /health` : métriques d’exécution (CPU/RAM/processus + GPU/VRAM quand NVML est disponible)
- Indexation incrémentale
  - détection de changements via MD5
  - seuls les fichiers nouveaux/modifiés sont ré-embeddés
  - manifest persisté dans `data/manifests/manifest.json`
- Stockage vectoriel
  - ChromaDB `PersistentClient` persiste sur disque (`data/chroma/`)
  - à l’exécution, un cache en mémoire (`VectorCache`) est chargé depuis Chroma pour réduire la latence
- Embeddings
  - `sentence-transformers/all-MiniLM-L6-v2`
  - GPU privilégié si `torch.cuda.is_available()`
- UI
  - frontend Streamlit
  - affiche le rapport + nuage de points Plotly via PCA(2D)
  - affiche l’utilisation CPU/RAM/GPU via `/health` et les temps de réponse (timings)

## Structure du projet

```
Local-Code-Guardian/
  backend/
    app/
      main.py
      api/
        routes_audit.py
        routes_health.py
      rag/
        embedder.py
        chroma_store.py
        retriever.py
      indexing/
        incremental_indexer.py
        manifest.py
        file_hashing.py
      analysis/
        pca.py
  frontend/
    streamlit_app.py
  data/
    chroma/
    manifests/
      manifest.json
  requirements.txt
```

## Prérequis

- Environnement conda (exemple : `local-code-guardian`)
- Python 3.10
- CUDA 12.1
- PyTorch 2.5.1 (build CUDA) déjà installé dans l’environnement
- Ollama installé (Windows supporté)

## Installer les dépendances Python

Dans l’environnement conda :

```powershell
python -m pip install -r requirements.txt
```

Note : `torch` n’est volontairement pas fixé dans `requirements.txt` afin d’éviter d’écraser votre installation PyTorch CUDA.

## Télécharger le modèle LLM (Ollama)

```powershell
ollama pull llama3:8b-instruct-q4_K_M
```

Vous pouvez surcharger le nom du modèle via `OLLAMA_MODEL`.

## Exécuter

### Démarrer le backend

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### Démarrer le frontend

```powershell
streamlit run frontend/streamlit_app.py
```

Ouvrez l’URL Streamlit affichée dans le terminal.

## Utilisation

- Dans la barre latérale Streamlit :
  - définir `Backend URL` (par défaut `http://localhost:8000`)
  - optionnel : définir `Git repo path` pour activer indexation incrémentale + recherche
  - coller du code puis cliquer sur `Audit`
- L’UI affichera :
  - le rapport d’audit
  - `timings` (index/retrieve/llm/total + HTTP RTT)
  - le nuage de points PCA (les vecteurs nouveaux/mis à jour sont mis en évidence)
  - les métriques CPU/RAM/GPU (rafraîchissement automatique)

## Endpoints backend

- `POST /audit`
  - corps : `{ "code": "...", "prompt": "...", "repo_path": "...", "top_k": 5 }`
  - retour : `{ report, retrieved, points, timings }`
- `GET /health`
  - retour : `{ status, cpu, ram, process, gpu }`

## Configuration

Variables d’environnement :

- `OLLAMA_BASE_URL` (défaut `http://localhost:11434/api`)
- `OLLAMA_MODEL` (défaut `llama3:8b-instruct-q4_K_M`)
- `OLLAMA_TIMEOUT_S` (défaut `600`)
- `OLLAMA_NUM_GPU` (optionnel, transmis aux options Ollama si défini)
- `CHROMA_PERSIST_DIR` (défaut `data/chroma`)
- `CHROMA_COLLECTION` (défaut `code`)
- `MANIFEST_PATH` (défaut `data/manifests/manifest.json`)
- `EMBEDDING_MODEL_NAME` (défaut `sentence-transformers/all-MiniLM-L6-v2`)

## Limitations connues (actuel)

- Chroma est utilisé pour la persistance ; la recherche s’effectue via un cache en mémoire chargé depuis Chroma.
- L’indexation embed actuellement des fichiers entiers (pas de découpage / chunking pour le moment).
- Le contrôle des couches GPU d’Ollama dépend des versions ; `OLLAMA_NUM_GPU` reste un paramètre optionnel.
