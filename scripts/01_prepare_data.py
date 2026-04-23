"""Stage 01 — build the UK feature cube and write it to outputs/data/uk_cube.npz.

Run:
    python scripts/01_prepare_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running scripts/ directly without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG
from src.data_loader import build_feature_cube, save_cube
from src.utils import get_logger, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CFG.cube_npz,
                        help="Output .npz path (default: %(default)s)")
    args = parser.parse_args()

    log = get_logger("01_prepare_data")
    set_seed(CFG.seed)

    X, y, mask, meta = build_feature_cube(CFG)
    save_cube(X, y, mask, meta, args.out)
    log.info("Wrote %s  (X=%s, y=%s, land pixels=%d)",
             args.out, X.shape, y.shape, int(mask.sum()))


if __name__ == "__main__":
    main()
