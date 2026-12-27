<div align="center">

# 🧠 Seed Brain Lab

### Modular Continual-Learning, World-Modeling & Sparse Growth Research Framework

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Sandbox%20UI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Kaggle GPU](https://img.shields.io/badge/Kaggle-T4%20x2%20Sync-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](./LICENSE)

[![GitHub Stars](https://img.shields.io/github/stars/PNMS2026/seed-brain-lab?style=flat-square)](https://github.com/PNMS2026/seed-brain-lab/stargazers)
[![GitHub Issues](https://img.shields.io/github/issues/PNMS2026/seed-brain-lab?style=flat-square)](https://github.com/PNMS2026/seed-brain-lab/issues)
[![Last Commit](https://img.shields.io/github/last-commit/PNMS2026/seed-brain-lab?style=flat-square)](https://github.com/PNMS2026/seed-brain-lab/commits/main)

**Progressive Stages 0–7 • Portable Brain Snapshots • Anti-Forgetting Memory • Live WebSocket Sandbox • Multi-Provider LLM Router**

[Highlights](#-highlights) • [Architecture](#-architecture) • [Research Stages](#-research-stages-07) • [Quick Start](#-quick-start) • [Sandbox UI API](#-interactive-sandbox-ui--api) • [Kaggle Sync](#-kaggle-gpu-sync) • [Structure](#-project-structure)

</div>

---

> [!NOTE]
> **Experimental Research Codebase:** Seed Brain Lab explores continual learning, predictive world models, sparse modular growth, local plasticity, and multi-agent signaling. It is structured to iterate fast on a local GPU (`4 GB+` VRAM or CPU) and scale cleanly to remote Kaggle GPU sessions via portable **Brain Snapshots**.

---

## ✨ Highlights

| Capability | What It Implements | Core Modules |
| :--- | :--- | :--- |
| **Portable Living State** | Save & resume brain weights, memory, and state across local and cloud runs | `brain/snapshot.py` |
| **Object-Centric Perception** | Permutation-invariant entity and relation encoder | `brain/entities.py` |
| **World Model & Curiosity** | Latent predictive rollouts + learning-progress curiosity (anti-Noisy-TV) | `brain/world_model.py`, `brain/curiosity.py` |
| **Two-Speed Memory** | Fast surprise buffer + unsupervised perceptual-bucket reservoirs | `brain/memory.py` |
| **Self-Growing Sparse Cortex** | Neurogenesis, module protection, and dead-pathway pruning | `brain/growth.py`, `brain/modular_brain.py` |
| **Local Plasticity** | Bounded three-factor eligibility-trace plasticity & Oja-Hebbian updates | `brain/plasticity.py`, `brain/local_learning.py` |
| **Hierarchy & Self-Model** | Two-level temporal hierarchy, sleep skill compression & global workspace | `brain/hierarchy.py`, `brain/self_model.py` |
| **Multi-Agent Scaling** | Emergent discrete signaling + sharded sparse cortex (`250M+` config path) | `brain/multi_agent_brain.py`, `world/multi_agent.py` |
| **Executive OS Sandbox** | Immutable homeostatic drives, SkillVault & multi-provider API fallback | `brain/os_brain.py`, `brain/drives.py`, `brain/api_router.py` |
| **Live Browser Sandbox** | FastAPI + WebSocket viewer with hot-swappable stage presets | `ui/server.py`, `ui/session.py` |

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Env["Environments (src/seed_brain/world/)"]
        W1["physics2d.py & puzzles.py"]
        W2["regimes.py (A -> B -> C -> A)"]
        W3["multi_agent.py"]
        W4["ubuntu_sandbox.py"]
    end

    subgraph Brain["Modular Brain Stack (src/seed_brain/brain/)"]
        E["Entity Encoder"] --> WM["World Model & Curiosity"]
        E --> GC["Self-Growing Sparse Cortex"]
        GC <--> PL["3-Factor Plasticity & Local Learning"]
        WM --> HI["2-Level Hierarchy & Global Workspace"]
        GC --> HI
        HI <--> MEM["Two-Speed Episodic Memory"]
        DR["Immutable Homeostatic Drives"] --> HI
        HI --> RTR["Multi-API Router (Gemini / NVIDIA / OpenRouter)"]
        HI --> SNAP["Portable BrainSnapshot"]
    end

    subgraph Ops["Tooling & Observation"]
        UI["FastAPI + WebSocket Sandbox UI"]
        KG["Kaggle Runner Sync CLI"]
    end

    Env --> E
    HI --> Env
    SNAP <--> KG
    HI -. live state .-> UI
```

---

## 🧪 Research Stages (0–7)

Every stage includes dedicated runner code, YAML configurations (local + Kaggle variants where applicable), and pytest coverage.

| Stage | Focus | Entry Module | Local Config | Kaggle Config |
| :---: | :--- | :--- | :--- | :--- |
| **0** | GPU verification & `BrainSnapshot` round-trip smoke test | `seed_brain.train.smoke` | `configs/local_smoke.yaml` | `configs/kaggle_smoke.yaml` |
| **1** | Never-frozen Wake/Sleep life loop & object-centric baseline | `seed_brain.train.stage1` | `configs/stage1_local.yaml` | `configs/stage1_kaggle.yaml` |
| **2** | Latent World Model + learning-progress curiosity vs. reactive baseline | `seed_brain.train.stage2` | `configs/stage2_local.yaml` | `configs/stage2_kaggle.yaml` |
| **3** | Continual learning across sequential regimes (`A -> B -> C -> A`) | `seed_brain.train.stage3` | `configs/stage3_local.yaml` | `configs/stage3_kaggle.yaml` |
| **4** | Self-growing sparse modules + bounded three-factor local plasticity | `seed_brain.train.stage4` | `configs/stage4_local.yaml` | `configs/stage4_kaggle.yaml` |
| **5** | 2-level hierarchy, sleep skill compression, global workspace & self-model | `seed_brain.train.stage5` | `configs/stage5_local.yaml` | `configs/stage5_kaggle.yaml` |
| **6** | Multi-agent sandbox, emergent signaling & `250M+` sharded sparse scale | `seed_brain.train.stage6` | `configs/stage6_local.yaml` | `configs/stage6_kaggle.yaml` |
| **7** | Ubuntu sandbox, multi-API LLM router & continual skill discovery | `seed_brain.train.stage7` | `configs/stage7_sandbox.yaml` | — |

---

## 🚀 Quick Start

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/PNMS2026/seed-brain-lab.git
cd seed-brain-lab

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
```

### 2. Install Package + Optional Dev & UI Dependencies

```bash
pip install -e ".[dev,ui]"
```

> **Minimal install:** Omit `ui` (`pip install -e ".[dev]"`) if you only need core PyTorch training and tests.

### 3. Configure Optional API Keys (Stage 7 Router)

```bash
cp .env.example .env
```

| Variable | Provider | Behavior When Unset |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini | Automatically skipped by `MultiProviderRouter` |
| `NVIDIA_API_KEY` | NVIDIA NIM | Automatically skipped by `MultiProviderRouter` |
| `OPENROUTER_API_KEY` | OpenRouter | Automatically skipped by `MultiProviderRouter` |

### 4. Run the Test Suite

```bash
pytest -q
```

### 5. Run Stage 0 Smoke Test

```bash
python -m seed_brain.train.smoke --config configs/local_smoke.yaml
```

### 6. Launch the Live Interactive Sandbox UI

```bash
python -m seed_brain.ui --preset stage6_local --open
```

Opens **`http://127.0.0.1:8765`** in your default browser.

---

## 🖥 Interactive Sandbox UI & API

`seed_brain.ui` exposes a FastAPI server with real-time WebSocket updates:

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the interactive browser sandbox viewer (`ui/static/`) |
| `GET` | `/api/presets` | Lists available brain/stage presets |
| `GET` | `/api/state` | Returns the current simulation & brain snapshot state |
| `POST` | `/api/preset/{preset_id}` | Hot-switches the active preset (`stage4_local`, `stage5_local`, `stage6_local`, etc.) |
| `WS` | `/ws` | Real-time state streaming to the frontend |

**CLI Options (`python -m seed_brain.ui`):**
- `--preset` — Preset ID (default: `stage6_local`)
- `--host` — Bind address (default: `127.0.0.1`)
- `--port` — Port number (default: `8765`)
- `--device` — Compute device (`auto`, `cpu`, `cuda`)
- `--open` — Automatically launch your web browser

---

## ☁️ Kaggle GPU Sync

`kaggle/sync.py` builds a self-contained, base64-packed `tar.gz` runner bundle inside `kaggle/.staging/` (gitignored) containing `src/seed_brain`, `configs/`, and `kaggle/train_entry.py` — **automatically excluding `.env`, `kaggle.json`, `__pycache__`, and `experiments/`**.

1. Install & authenticate the Kaggle CLI using your personal Kaggle config location (**never** commit `kaggle.json`).
2. Update `kaggle/kernel-metadata.json` and replace `your-kaggle-username` with your own Kaggle handle.
3. Push & wait for execution:
   ```bash
   python kaggle/sync.py push --wait
   ```

> [!TIP]
> The bundle extraction test in `tests/test_kaggle_sync.py` verifies that secrets and local `experiments/` artifacts can never sneak into the uploaded Kaggle runner bundle.

---

## 📁 Project Structure

<details>
<summary><b>Click to expand full repository tree</b></summary>

```text
seed-brain-lab/
├── configs/                          # 15 local & Kaggle YAML configs (Stages 0–7)
├── kaggle/
│   ├── kernel-metadata.json          # Template Kaggle T4 kernel definition
│   ├── sync.py                       # Safe bundle packer & Kaggle CLI wrapper
│   └── train_entry.py                # Remote training entrypoint
├── src/seed_brain/
│   ├── brain/                        # 19 cognitive, memory, growth & routing modules
│   │   ├── api_router.py             # Gemini / NVIDIA / OpenRouter 429 fallback router
│   │   ├── baseline_agent.py         # Stage 1 actor-critic baseline
│   │   ├── curiosity.py              # Learning-progress curiosity (anti-Noisy-TV)
│   │   ├── drives.py                 # Immutable homeostatic drives
│   │   ├── entities.py               # Permutation-invariant object encoder
│   │   ├── growth.py                 # Neurogenesis, protection & pruning
│   │   ├── hierarchical_brain.py     # Stage 5 integrated hierarchical brain
│   │   ├── hierarchy.py              # Two-level temporal hierarchy & compression
│   │   ├── local_learning.py         # Predictive coding & Oja-Hebbian layers
│   │   ├── memory.py                 # Two-speed episodic memory reservoirs
│   │   ├── modular_brain.py          # Stage 4 growing sparse brain
│   │   ├── multi_agent_brain.py      # Stage 6 multi-agent sharded sparse brain
│   │   ├── os_brain.py               # Stage 7 executive OS brain
│   │   ├── plasticity.py             # Bounded three-factor eligibility traces
│   │   ├── self_model.py             # Global workspace & calibrated self-model
│   │   ├── smoke_net.py              # Minimal Stage 0 verification network
│   │   ├── snapshot.py               # Portable BrainSnapshot serializer
│   │   ├── world_brain.py            # Stage 2 world-model brain
│   │   └── world_model.py            # Latent forward model & imagination rollouts
│   ├── train/                        # smoke.py + stage1.py ... stage7.py
│   ├── ui/                           # FastAPI + WebSocket viewer + static frontend
│   ├── world/                        # physics2d, puzzles, regimes, multi_agent, ubuntu_sandbox
│   └── config.py
├── tests/                            # 10 pytest suites (stages 1–7, snapshots, sync, UI)
├── .env.example
├── .gitignore
├── LICENSE
└── pyproject.toml
```

</details>

---

## 🗺 Roadmap

- [ ] Add recorded GIF / video walkthrough of the Live Sandbox UI
- [ ] Publish reproducible Stage 0–6 benchmark tables and learning curves
- [ ] Upload sample portable `BrainSnapshot` checkpoints to Hugging Face / Kaggle
- [ ] Add GitHub Actions CI running `pytest -q` across Python 3.11+

---

## 🤝 Contributing & Security

Contributions, bug reports, and architecture discussions are welcome via [Issues](https://github.com/PNMS2026/seed-brain-lab/issues) and Pull Requests.
Never commit `.env`, `kaggle.json`, `.pt` checkpoints, or personal experiment logs.

## 📄 License

Released under the [MIT License](./LICENSE).

---

<div align="center">

Built by **[PNMS2026](https://github.com/PNMS2026)** • Explore more: [AI Arena](https://github.com/PNMS2026/ai-arena) • [PatternX](https://github.com/PNMS2026/patternx) • [CosmoGen AI](https://github.com/PNMS2026/cosmogen-ai) • [Sentinel AI Auditor](https://github.com/PNMS2026/sentinel-ai-auditor)

</div>
