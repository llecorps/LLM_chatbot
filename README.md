# APD Analytics Chatbot 🌍

Chatbot analytique sur l'**Aide Publique au Développement française** (82 642
déclarations, 2018–2024). L'utilisateur pose une question en langage naturel ;
le LLM génère du code pandas, qui est exécuté dans une **sandbox**, puis un
second appel LLM rédige la réponse à partir du résultat calculé.

> « Quel pays a reçu le plus d'aide en 2023 ? » → code pandas → exécution
> sandboxée → graphique Plotly + réponse rédigée.

## Architecture

```
Streamlit (chat)
   │  POST /ask
   ▼
FastAPI (orchestration)
   │ 1. LLM codegen        modèle 7B local via API OpenAI-compatible
   │ 2. Validation AST     imports/dunders/I-O interdits
   │ 3. Sandbox subprocess python -I, env vide, builtins whitelist, timeout
   │    └─ auto-réparation : l'erreur d'exécution est renvoyée au LLM (1 retry)
   │ 4. LLM narration      réponse en français à partir du résultat
   ▼
réponse + code + table + figure Plotly
```

**Pourquoi l'API OpenAI-compatible ?** Le backend est codé contre `openai.OpenAI`
avec une `base_url` configurable : **Ollama** en local (macOS) et **vLLM** en
production (Linux + GPU) sans changer une ligne de code. Architecture full
on-premise : aucune donnée ne sort de l'infrastructure.

```bash
# dev local (défaut)
APD_LLM_BASE_URL=http://localhost:11434/v1   APD_LLM_MODEL=qwen2.5-coder:7b
# production vLLM
APD_LLM_BASE_URL=http://gpu-server:8000/v1   APD_LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
```

## Choix du modèle : benchmarké, pas deviné

`scripts/eval_codegen.py` exécute le pipeline complet sur un **golden set** de
6 questions dont les vérités terrain sont calculées en pandas (jamais par LLM),
puis vérifie le résultat produit :

| Modèle (7B, local) | Score | Échec typique |
|---|---|---|
| `qwen2.5-coder:7b` | **6/6** | — |
| `mistral:7b` (v0.3) | 4/6 | `max()` sur les lignes au lieu de `groupby().sum()` |

Deux pièges réels rencontrés et documentés :
- **Ollama tronque silencieusement** le prompt au-delà de `num_ctx` (4096 par
  défaut) — le schéma de données fait ~4 100 tokens. Lancer le serveur avec
  `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`.
- **Mistral 7B v0.3 a un in-context learning faible** : il produit le même
  code erroné même quand le few-shot contient la question identique. Un modèle
  spécialisé code de même taille règle le problème.

## Sécurité de la sandbox (défense en profondeur)

1. **Validation AST statique** ([backend/sandbox.py](backend/sandbox.py)) :
   imports, `while`, dunders, `open`/`eval`/`exec`/`getattr`…, méthodes
   pandas d'I/O (`to_csv`, `read_csv`, `df.query`, `pd.eval`…) → rejetés
   avant exécution.
2. **Subprocess jetable** ([backend/sandbox_runner.py](backend/sandbox_runner.py)) :
   `python -I` (mode isolé), environnement vide (aucun secret hérité),
   builtins restreints à une whitelist, re-validation AST.
3. **Timeout dur** : le subprocess est tué après 30 s.

Limites assumées (démo) : pas de cgroup/limite mémoire, pas de conteneur. En
production : gVisor/firejail ou un service d'exécution dédié.

## Lancer le projet

```bash
make install        # venv + dépendances
make model          # ollama pull des modèles (Ollama doit être installé)
OLLAMA_CONTEXT_LENGTH=16384 ollama serve   # contexte 16k obligatoire (cf. plus haut)
make api            # FastAPI sur http://127.0.0.1:8000
make ui             # Streamlit sur http://localhost:8501
make test           # tests de sécurité de la sandbox
make eval           # benchmark golden set mistral vs qwen
```

Le CSV `data/apd_clean_lle.csv` doit être présent (non versionné).

## Structure

```
backend/
  config.py          # pydantic-settings, surcharge par env APD_*
  data.py            # chargement CSV + schéma injecté dans le prompt + cache feather
  prompts.py         # prompts codegen / réparation / narration
  llm.py             # client OpenAI-compatible (Ollama ↔ vLLM)
  sandbox.py         # validation AST + lancement du subprocess
  sandbox_runner.py  # worker isolé (python -I, builtins whitelist)
  pipeline.py        # orchestration LLM → sandbox → LLM + auto-réparation
  main.py            # FastAPI : POST /ask, GET /health
frontend/app.py      # chat Streamlit (Plotly, code généré, timings)
tests/test_sandbox.py
```

## Ce que le projet démontre (LLMOps)

- **Prompt engineering** : schéma de données auto-généré (valeurs exactes des
  colonnes catégorielles) injecté dans le system prompt — indispensable pour
  un modèle 7B.
- **Génération de code contrôlée** : contrat `result`/`fig`, extraction de
  bloc ```python, température basse.
- **Sécurité d'exécution** : sandboxing multi-couches testé ([tests](tests/test_sandbox.py)).
- **Chaînage LLM → code → exécution → LLM** avec boucle d'auto-réparation.
- **Serveur LLM de production** : même backend sur Ollama (dev) et vLLM (prod).
- **Souveraineté** : 100 % on-premise, aucun appel à une API externe.
