#!/usr/bin/env python3
"""Run the local Non-Top-1-Privacy-Transfer train deployment stage from a source checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from non_top_1_privacy_transfer.training.distill_cells import main

if __name__ == "__main__":
    main(deploy=True)
