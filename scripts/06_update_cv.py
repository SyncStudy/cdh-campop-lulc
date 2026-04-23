"""Stage 06 — rewrite the project bullet of Dequn_Teng_CV_CDH_CAMPOP.docx in place.

Reads outputs/reports/final_metrics.json and replaces the existing
"Map- and Image-Based Document Analysis Pipeline" project block
with a description of this concrete, reproducible project and its
measured results.

Run after 05_evaluate.py. Idempotent (it only touches the three paragraphs
that form the target project block).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG
from src.utils import get_logger

DEFAULT_CV = Path("/Volumes/Crucial/Geo/cdh_ml/Dequn_Teng_CV_CDH_CAMPOP.docx")


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_bullets(metrics: dict) -> tuple[str, str, list[str]]:
    """Return (heading_line, subtitle, bullet_list) for the replacement project block.

    Reports the *best* of the three models as the lead figure and the CNN vs. RF
    comparison as the second figure — so the block reads honestly whichever
    happens to win on the held-out spatial test blocks.
    """
    u  = metrics["unet"]
    rf = metrics["random_forest"]
    # Pick the strongest configuration to lead with.
    ranked = sorted(metrics.items(), key=lambda kv: kv[1]["macro_f1"], reverse=True)
    (best_name, best) = ranked[0]
    pretty = {"random_forest": "Random Forest",
              "hist_gradient_boosting": "HistGradientBoosting",
              "unet": "U-Net (depth-3 CNN)"}

    heading = (
        "Map-Based Semantic Segmentation of Land Cover from Geospatial Rasters "
        "(Computer Vision, Geospatial ML)\t2026"
    )
    subtitle = (
        "Self-directed portfolio project built to mirror the CDH/CAMPOP map-extraction brief "
        "— full reproducible source, figures and tests available on request."
    )
    bullets = [
        (
            "Built an end-to-end Python + PyTorch pipeline that treats a stack of "
            "1 km global land-surface rasters (topography, canopy height, soil, land-cover "
            "context; 12 channels) as a multi-channel image and predicts plant-functional-type "
            "class per pixel over Great Britain, Ireland and the surrounding shelf "
            "(≈2.4 M cells, ≈670 k labelled land pixels)."
        ),
        (
            "Implemented geospatial preprocessing in xarray: NetCDF-4 ingestion, lat/lon "
            "cropping, depth-weighted collapse of 6-layer SoilGrids variables, and circular "
            "decomposition of aspect into sin/cos. Compared a depth-3 U-Net semantic-segmentation "
            "model against pixel-wise Random Forest and HistGradientBoosting baselines on an "
            "identical spatial-block train/val/test split (avoiding spatial-autocorrelation leakage)."
        ),
        (
            f"On held-out spatial blocks the strongest model was {pretty[best_name]}: overall "
            f"pixel accuracy {_fmt_pct(best['overall_accuracy'])}, macro-F1 {best['macro_f1']:.3f}, "
            f"mean IoU {best['macro_iou']:.3f}. Honest side-by-side reporting of all three models "
            f"(U-Net acc {_fmt_pct(u['overall_accuracy'])}, RF acc {_fmt_pct(rf['overall_accuracy'])}) "
            "is published alongside confusion matrices, per-class IoU tables, training curves, "
            "unit tests, and a deterministic six-stage pipeline that regenerates every figure "
            "from the raw NetCDFs."
        ),
    ]
    return heading, subtitle, bullets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", type=Path, default=DEFAULT_CV)
    parser.add_argument("--metrics", type=Path,
                        default=CFG.reports_dir / "final_metrics.json")
    args = parser.parse_args()

    log = get_logger("06_update_cv")

    metrics = json.loads(args.metrics.read_text())
    heading_line, subtitle, bullets = build_bullets(metrics)

    doc = Document(args.cv)

    # ---- locate the project heading paragraph ---------------------------
    # Idempotent: match either the pre-update placeholder or the already-updated heading.
    HEAD_MARKERS = (
        "Map- and Image-Based Document Analysis Pipeline (Computer Vision)",
        "Map-Based Semantic Segmentation of Land Cover from Geospatial Rasters",
    )
    head_idx = None
    for i, p in enumerate(doc.paragraphs):
        if any(m in p.text for m in HEAD_MARKERS):
            head_idx = i
            break
    if head_idx is None:
        raise SystemExit("Could not find the target project heading to replace.")

    # The project block is: heading + subtitle + 3 list-paragraph bullets.
    block_para_indices = [head_idx, head_idx + 1, head_idx + 2, head_idx + 3, head_idx + 4]
    assert all(idx < len(doc.paragraphs) for idx in block_para_indices), \
        "Project block is shorter than expected in the CV."

    # Sanity check — paragraphs 2..4 of the block should be list items
    for idx in block_para_indices[2:]:
        if "List" not in (doc.paragraphs[idx].style.name or ""):
            log.warning("Paragraph %d style=%r — not a List Paragraph; will still replace.",
                        idx, doc.paragraphs[idx].style.name)

    # Replace the text of each paragraph in place, preserving style/format.
    replacements = [heading_line, subtitle] + bullets
    for idx, new_text in zip(block_para_indices, replacements):
        para = doc.paragraphs[idx]
        # Clear runs, keep formatting of the first
        for r in list(para.runs):
            r.text = ""
        if para.runs:
            para.runs[0].text = new_text
        else:
            para.add_run(new_text)

    # ---- Tweak the PROFILE paragraph to reference this concrete project ---
    PROFILE_MARK = "PhD candidate in Engineering at the University of Cambridge"
    for para in doc.paragraphs:
        if para.text.startswith(PROFILE_MARK):
            new_profile = (
                "PhD candidate in Engineering at the University of Cambridge (Institute for "
                "Manufacturing) with an undergraduate background in Computer Science and "
                "Electrical Engineering (First-class honours, top 1%). I build and ship applied "
                "machine learning systems, with particular strength in computer vision, "
                "multimodal pipelines, and geospatial data engineering in Python. I have just "
                "completed a self-directed, reproducible semantic-segmentation pipeline over "
                "1 km geospatial rasters of the UK — directly analogous to the CDH/CAMPOP "
                "map-extraction brief — and I work to tight deadlines with a high degree of "
                "independence, moving from prototype to reproducible workflow. I am based in "
                "Cambridge and available immediately for the 16-week CDH/CAMPOP post."
            )
            for r in list(para.runs):
                r.text = ""
            if para.runs:
                para.runs[0].text = new_profile
            else:
                para.add_run(new_profile)
            break

    # ---- Update the first appendix project link to match this project -----
    APPENDIX_MARK = "Repository: github.com/SyncStudy/[map-extraction-repo]"
    for para in doc.paragraphs:
        if para.text.startswith(APPENDIX_MARK):
            new_desc = (
                "Repository: github.com/SyncStudy/[cdh-campop-lulc-repo] — the reproducible "
                "PyTorch semantic-segmentation pipeline described above: NetCDF ingestion, "
                "xarray-based geospatial preprocessing, U-Net training with spatial-block "
                "cross-validation, and classical-ML baselines, orchestrated by six numbered "
                "Python scripts with unit tests."
            )
            for r in list(para.runs):
                r.text = ""
            if para.runs:
                para.runs[0].text = new_desc
            else:
                para.add_run(new_desc)
            break

    doc.save(args.cv)
    log.info("Rewrote CV project block + profile + appendix link in %s", args.cv)
    log.info("U-Net metrics used: acc=%.3f  macro-F1=%.3f  mIoU=%.3f",
             metrics["unet"]["overall_accuracy"],
             metrics["unet"]["macro_f1"],
             metrics["unet"]["macro_iou"])


if __name__ == "__main__":
    main()
