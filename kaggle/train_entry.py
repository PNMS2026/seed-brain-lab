"""Remote Kaggle entrypoint executed inside /kaggle/working."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from seed_brain.config import gpu_inventory, load_smoke_config
from seed_brain.train.smoke import run_smoke
from seed_brain.train.stage3 import load_stage3_config, run_stage3
from seed_brain.train.stage4 import load_stage4_config, run_stage4
from seed_brain.train.stage5 import load_stage5_config, run_stage5
from seed_brain.train.stage6 import load_stage6_config, run_stage6
from seed_brain.train.stage7 import load_stage7_config, run_stage7


def verify_multi_gpu_ping_pong() -> dict[str, object]:
    """Verify tensor transfer across all visible GPUs (e.g. Kaggle T4 x2)."""
    count = torch.cuda.device_count()
    if count < 2:
        return {"multi_gpu_checked": False, "gpu_count": count}

    a = torch.randn(64, 64, device="cuda:0")
    b = a.to("cuda:1")
    c = (b @ b.T).to("cuda:0")
    return {
        "multi_gpu_checked": True,
        "gpu_count": count,
        "checksum": float(c.sum().item()),
    }


def _infer_stage(config_path: str, explicit_stage: str) -> str:
    if explicit_stage != "auto":
        return explicit_stage
    stem = Path(config_path).stem.lower()
    if "stage7" in stem:
        return "stage7"
    if "stage6" in stem:
        return "stage6"
    if "stage5" in stem:
        return "stage5"
    if "stage4" in stem:
        return "stage4"
    if "stage3" in stem:
        return "stage3"
    return "smoke"


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle GPU runner entrypoint for Seed Brain.")
    parser.add_argument("--config", type=str, default="configs/kaggle_smoke.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="auto",
        choices=["auto", "smoke", "stage3", "stage4", "stage5", "stage6", "stage7"],
    )
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    stage = _infer_stage(args.config, args.stage)

    if stage == "stage7":
        cfg7 = load_stage7_config(args.config)
        metrics = run_stage7(cfg7)
        out_dir = Path(cfg7.snapshot_dir)
    elif stage == "stage6":
        cfg6 = load_stage6_config(args.config)
        metrics = run_stage6(cfg6, resume_from=args.resume_from)
        out_dir = Path(cfg6.snapshot_dir)
    elif stage == "stage5":
        cfg5 = load_stage5_config(args.config)
        metrics = run_stage5(cfg5)
        out_dir = Path(cfg5.snapshot_dir)
    elif stage == "stage4":
        cfg4 = load_stage4_config(args.config)
        metrics = run_stage4(cfg4)
        out_dir = Path(cfg4.snapshot_dir)
    elif stage == "stage3":
        cfg3 = load_stage3_config(args.config)
        metrics = run_stage3(cfg3)
        out_dir = Path(cfg3.snapshot_dir)
    else:
        cfg0 = load_smoke_config(args.config)
        metrics = run_smoke(cfg0)
        metrics["gpus"] = gpu_inventory()
        out_dir = Path(cfg0.snapshot_dir)

    metrics["multi_gpu"] = verify_multi_gpu_ping_pong()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
