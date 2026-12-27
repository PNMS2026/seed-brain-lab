"""Live Interactive Sandbox Viewer (FastAPI + WebSocket + HTML5 Canvas)."""

from seed_brain.ui.server import create_app
from seed_brain.ui.session import REPO_ROOT, SandboxSession, discover_presets

__all__ = ["REPO_ROOT", "SandboxSession", "create_app", "discover_presets"]
