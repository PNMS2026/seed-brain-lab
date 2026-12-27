# Seed Brain Lab

**Modular Continual-Learning, World-Modeling & Sparse Growth Research Framework**

Seed Brain Lab is an experimental AI research codebase structured around progressive training stages (Stages 0–7), portable **Brain Snapshots**, a live interactive browser sandbox, and automated Kaggle GPU sync.

> **Research Status:** Experimental continual-learning lab designed for reproducible local (`4 GB+` VRAM or CPU) and Kaggle (`T4 x2`) experiments.

---

## Highlights

- **Progressive Research Stages (0–7):**
  - `Stage 0` — Smoke test & portable `BrainSnapshot` save/restore
  - `Stage 1` — Baseline agent in 2D physics & puzzle environments
  - `Stage 2` — Predictive world model & world brain
  - `Stage 3` — Episodic/structured memory & anti-forgetting comparisons
  - `Stage 4` — Sparse modular growth vs. fixed baseline
  - `Stage 5` — Hierarchical planning brain vs. flat baseline
  - `Stage 6` — Multi-agent brain & environment dynamics
  - `Stage 7` — OS/sandbox skill-learning brain with multi-provider API router (Gemini / NVIDIA / OpenRouter)
- **Live Interactive Sandbox UI:** Built-in FastAPI + WebSocket viewer (`src/seed_brain/ui/`).
- **Kaggle GPU Runner Sync:** Packages clean source bundles via `kaggle/sync.py` (excluding secrets and local outputs).
- **Unit Test Suite:** 10 pytest modules covering snapshots, stages 1–7, Kaggle staging, and UI server endpoints.

---

## Quick Start

### 1. Install

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev,ui]"
```

### 2. Optional Environment Variables (Stage 7 API Router)

```bash
cp .env.example .env
# Fill in any providers you want to use (providers without keys are skipped automatically)
```

### 3. Run Tests

```bash
pytest -q
```

### 4. Run Stage 0 Smoke Test (Local)

```bash
python -m seed_brain.train.smoke --config configs/local_smoke.yaml
```

### 5. Launch the Interactive Sandbox UI

```bash
python -m seed_brain.ui --open
# Opens http://127.0.0.1:8765
```

### 6. Optional Kaggle GPU Sync

1. Place your Kaggle API credentials in your standard Kaggle config location (never inside this repo).
2. Edit `kaggle/kernel-metadata.json` and replace `your-kaggle-username` with your own Kaggle username.
3. Push & wait:
   ```bash
   python kaggle/sync.py push --wait
   ```

---

## Project Structure

```text
seed-brain-lab/
├── configs/              # Local & Kaggle YAML configs (Stages 0–7)
├── kaggle/               # Kernel metadata, entry script & bundle sync CLI
├── src/seed_brain/
│   ├── brain/            # Memory, world model, growth, hierarchy, snapshots, router
│   ├── train/            # Stage 0–7 training scripts
│   ├── ui/               # FastAPI + WebSocket live sandbox viewer
│   └── world/            # Physics2D, puzzles, regimes, multi-agent & sandbox envs
├── tests/                # Pytest suite (10 test files)
├── .env.example
└── pyproject.toml
```

---

## Publishing Ideas

- **Code:** GitHub (include a GIF of the Interactive Sandbox UI in this README)
- **Checkpoints & runs:** Kaggle Notebooks / Hugging Face Models (Brain Snapshots)
- **Community:** `r/MachineLearning`, `r/LocalLLaMA`, DEV.to engineering write-up

---

## License

MIT License — see [LICENSE](./LICENSE).
