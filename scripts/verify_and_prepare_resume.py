#!/usr/bin/env python3
"""
Lightweight checkpoint checker for resuming training safely.
Checks for non-empty checkpoint files/directories and prints the latest one
for a given run (or summarizes all runs).
"""

import argparse
import re
from pathlib import Path
from typing import Optional

CKPT_EXTS = {".pt", ".pth", ".bin", ".safetensors", ".ckpt"}
SKIP_NAMES = {"log.csv", "wandb", ".done", "verified_resume_manifest.json"}


def step_num(path: Path) -> int:
    nums = re.findall(r"(\d+)", path.name)
    return int(nums[-1]) if nums else -1


def is_non_empty_ckpt(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        files = [f for f in path.rglob("*") if f.is_file()]
        return bool(files) and all(f.stat().st_size > 0 for f in files) and any(
            f.suffix.lower() in CKPT_EXTS for f in files
        )
    return False


def latest_ckpt(run_dir: Path) -> Optional[Path]:
    if not run_dir.is_dir():
        return None
    candidates = [
        p for p in run_dir.iterdir()
        if p.name not in SKIP_NAMES and not p.name.startswith(".") and is_non_empty_ckpt(p)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (step_num(p), p.name))


def main() -> None:
    parser = argparse.ArgumentParser(description="Find latest non-empty checkpoint.")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--run-prefix", default="350m_fineweb2_multi_")
    parser.add_argument("--run-name", default=None, help="If set, print only the latest checkpoint path for this run")
    args = parser.parse_args()

    root = Path(args.ckpt_dir)
    if args.run_name:
        ckpt = latest_ckpt(root / args.run_name)
        if ckpt:
            print(ckpt)
        return

    if not root.exists():
        print(f"Directory not found: {root}")
        return

    for run_dir in sorted(root.iterdir()):
        if run_dir.is_dir() and run_dir.name.startswith(args.run_prefix):
            done = (run_dir / ".done").exists()
            ckpt = latest_ckpt(run_dir)
            status = "DONE" if done else (f"CKPT={ckpt.name}" if ckpt else "NONE")
            print(f"{run_dir.name}: {status}")


if __name__ == "__main__":
    main()
