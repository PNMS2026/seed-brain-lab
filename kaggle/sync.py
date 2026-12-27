"""Package src/seed_brain + configs and push/poll/pull Kaggle GPU runs via Kaggle CLI."""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = REPO_ROOT / "kaggle"
STAGING_DIR = KAGGLE_DIR / ".staging"
EXPERIMENTS_DIR = REPO_ROOT / "experiments" / "kaggle_runs"


def _build_bundle_archive() -> str:
    """Create a base64-encoded tar.gz containing src/seed_brain, configs, and train_entry.py."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_dir in ("src/seed_brain", "configs"):
            base = REPO_ROOT / rel_dir
            for item in sorted(base.rglob("*")):
                if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
                    tar.add(item, arcname=item.relative_to(REPO_ROOT).as_posix())
        entry = KAGGLE_DIR / "train_entry.py"
        tar.add(entry, arcname=entry.relative_to(REPO_ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stage_kernel_bundle(
    config_rel_path: str,
    stage: str | None = None,
    slug: str | None = None,
    title: str | None = None,
) -> tuple[Path, str]:
    """Generate self-contained runner_bundle.py and metadata inside kaggle/.staging."""
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    meta_src = KAGGLE_DIR / "kernel-metadata.json"
    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    if slug:
        meta["id"] = slug
    if title:
        meta["title"] = title
    resolved_slug = str(meta["id"])
    (STAGING_DIR / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    archive_b64 = _build_bundle_archive()
    stage_args = f', "--stage", {stage!r}' if stage else ""
    runner_code = f'''"""Auto-generated self-contained Kaggle runner bundle."""
import base64
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ARCHIVE_B64 = "{archive_b64}"
WORK_DIR = Path(tempfile.gettempdir()) / "_seed_brain_repo"
WORK_DIR.mkdir(parents=True, exist_ok=True)

with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARCHIVE_B64)), mode="r:gz") as tar:
    tar.extractall(WORK_DIR, filter="data")

env = os.environ.copy()
src_path = str(WORK_DIR / "src")
env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env else "")

config_file = str(WORK_DIR / {config_rel_path!r})
cmd = [sys.executable, str(WORK_DIR / "kaggle" / "train_entry.py"), "--config", config_file{stage_args}]
subprocess.run(cmd, env=env, check=True)
'''
    (STAGING_DIR / "runner_bundle.py").write_text(runner_code, encoding="utf-8")
    return STAGING_DIR, resolved_slug


def _run_kaggle(args: list[str], quiet: bool = False) -> subprocess.CompletedProcess[str]:
    """Run kaggle CLI via current Python interpreter without exposing credentials."""
    cmd = [sys.executable, "-m", "kaggle", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if not quiet:
        if res.stdout:
            print(res.stdout.strip(), flush=True)
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr, flush=True)
    return res


def wait_and_pull(slug: str, poll_seconds: int, timeout_seconds: int) -> None:
    """Poll Kaggle kernel status until completion or error, then download outputs."""
    deadline = time.monotonic() + timeout_seconds
    last_status = ""
    while time.monotonic() < deadline:
        status_res = _run_kaggle(["kernels", "status", slug], quiet=True)
        line = (status_res.stdout or status_res.stderr or "").strip().splitlines()[-1:]
        status_text = line[0] if line else ""
        if status_text != last_status:
            print(status_text, flush=True)
            last_status = status_text
        lowered = status_text.lower()
        if "complete" in lowered:
            pull_kernel(slug)
            return
        if "error" in lowered or "cancel" in lowered:
            pull_kernel(slug)
            raise SystemExit(f"Kaggle kernel ended with non-complete status for {slug}")
        time.sleep(poll_seconds)

    raise SystemExit(f"Timed out after {timeout_seconds}s waiting for {slug}")


def push_kernel(
    config_rel_path: str,
    wait: bool,
    poll_seconds: int,
    timeout_seconds: int,
    stage: str | None = None,
    slug: str | None = None,
    title: str | None = None,
) -> None:
    staging_dir, resolved_slug = stage_kernel_bundle(
        config_rel_path, stage=stage, slug=slug, title=title
    )
    res = _run_kaggle(["kernels", "push", "-p", str(staging_dir)])
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    if wait:
        wait_and_pull(resolved_slug, poll_seconds, timeout_seconds)


def pull_kernel(slug: str) -> None:
    out_dir = EXPERIMENTS_DIR / slug.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    res = _run_kaggle(["kernels", "output", slug, "-p", str(out_dir)])
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    print(f"Pulled Kaggle outputs into {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage Kaggle GPU kernel runs for Seed Brain.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_push = sub.add_parser("push", help="Stage bundle and push kernel to Kaggle.")
    p_push.add_argument("--config", default="configs/kaggle_smoke.yaml")
    p_push.add_argument(
        "--stage", default=None, choices=["auto", "smoke", "stage3", "stage4", "stage5", "stage6", "stage7"]
    )
    p_push.add_argument("--slug", default=None)
    p_push.add_argument("--title", default=None)
    p_push.add_argument("--wait", action="store_true")
    p_push.add_argument("--poll-seconds", type=int, default=15)
    p_push.add_argument("--timeout-seconds", type=int, default=7200)

    p_wait = sub.add_parser("wait", help="Wait for an already-pushed kernel and pull outputs.")
    p_wait.add_argument("--slug", default=None)
    p_wait.add_argument("--poll-seconds", type=int, default=20)
    p_wait.add_argument("--timeout-seconds", type=int, default=7200)

    p_status = sub.add_parser("status", help="Check status of kernel.")
    p_status.add_argument("--slug", default=None)

    p_pull = sub.add_parser("pull", help="Download kernel outputs.")
    p_pull.add_argument("--slug", default=None)

    args = parser.parse_args()
    default_slug = json.loads((KAGGLE_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]

    if args.command == "push":
        push_kernel(
            args.config,
            args.wait,
            args.poll_seconds,
            args.timeout_seconds,
            stage=args.stage,
            slug=args.slug,
            title=args.title,
        )
    elif args.command == "wait":
        wait_and_pull(args.slug or default_slug, args.poll_seconds, args.timeout_seconds)
    elif args.command == "status":
        _run_kaggle(["kernels", "status", args.slug or default_slug])
    elif args.command == "pull":
        pull_kernel(args.slug or default_slug)


if __name__ == "__main__":
    main()
