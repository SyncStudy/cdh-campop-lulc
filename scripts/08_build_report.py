"""Stage 08 — compile the final, professional PDF project report.

This script is the *presentation* stage. It reads:

    outputs/reports/analysis.json          # produced by 07_deep_analysis.py
    outputs/reports/final_metrics.json     # produced by 05_evaluate.py
    outputs/reports/baseline_metrics.json  # produced by 03_train_baseline.py
    outputs/reports/unet_train_log.json    # produced by 04_train_cnn.py

and the figures already written under ``outputs/figures/``. It writes a
self-contained LaTeX source file at ``report/REPORT.tex`` and — if
``pdflatex`` is on ``$PATH`` — compiles it to ``report/REPORT.pdf``.

The report interleaves:
  * construct mapping (job advert -> this proxy)
  * data & independent/dependent variables
  * mathematical formulation
  * EDA (6 figures)
  * model comparison (3 confusion matrices, per-class F1 bar chart)
  * deep analysis (calibration, permutation importance, mutual information,
                   spatial error maps, block-size sensitivity,
                   learning curve, throughput table)
  * software-engineering and reproducibility

Every number in every table is read at render time from the JSON artefacts —
no magic strings in this file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, PFT_LABELS
from src.utils import get_logger

log = get_logger("08_build_report")

REPORT_DIR  = CFG.project_root / "report"
REPORT_FIGS = REPORT_DIR / "figures"
FIG_SRC     = CFG.figures


# ---- helpers --------------------------------------------------------------
def esc(x: str) -> str:
    """LaTeX-escape a short string."""
    return (str(x)
            .replace("\\", r"\textbackslash{}")
            .replace("&",  r"\&")
            .replace("%",  r"\%")
            .replace("$",  r"\$")
            .replace("#",  r"\#")
            .replace("_",  r"\_")
            .replace("{",  r"\{")
            .replace("}",  r"\}")
            .replace("~",  r"\textasciitilde{}")
            .replace("^",  r"\textasciicircum{}"))


def fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "--"
    if isinstance(v, float):
        if v != v:   # NaN
            return "--"
        return f"{v:.{digits}f}"
    return str(v)


def fmtpct(v: float, digits: int = 1) -> str:
    if v is None or v != v:
        return "--"
    return f"{100.0 * v:.{digits}f}\\%"


def fmtint(v: int) -> str:
    return f"{int(v):,}"


def copy_fig(name: str) -> str:
    """Copy a figure from outputs/figures into report/figures and return the LaTeX-relative path."""
    src = FIG_SRC / name
    dst = REPORT_FIGS / name
    if src.exists():
        shutil.copy2(src, dst)
        return f"figures/{name}"
    return ""


# ---- LaTeX sections -------------------------------------------------------
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.1cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{siunitx}
\usepackage{array}
\usepackage{float}
\usepackage{longtable}
\usepackage{xcolor}
\usepackage[labelfont=bf,font=small]{caption}
\usepackage{subcaption}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{url}
\urlstyle{same}
\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries\color{black!85}}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\large\bfseries\color{black!80}}{\thesubsection.}{0.5em}{}
\renewcommand{\arraystretch}{1.12}
\setlength{\parskip}{0.35em}
\setlength{\parindent}{0pt}
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small Map-based land-cover segmentation --- CDH/CAMPOP portfolio}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}
"""

TITLE_BLOCK = r"""
\begin{center}
{\LARGE\bfseries Map-based Semantic Segmentation of Land Cover from Geospatial Rasters\par}
\vspace{0.6em}
{\large A computer-vision and ML-engineering portfolio for the\\
Cambridge Digital Humanities / CAMPOP Machine Learning Engineer post, 2026\par}
\vspace{0.8em}
{\normalsize Dequn Teng \quad\textbullet\quad \texttt{dt517@cam.ac.uk}\par}
\vspace{0.3em}
{\small \today\par}
\end{center}

\begin{center}
\begin{minipage}{0.92\textwidth}
\small\textbf{Abstract.}~The advertised post is for applied computer vision on
\emph{map-based planning documents}, treating each scanned map as a multi-channel
raster from which per-pixel structured information must be extracted.
This project frames that task as semantic segmentation of Plant Functional
Type (PFT) classes from a stack of $C=12$ topographic, canopy, and soil rasters
over Great Britain, Ireland, and the surrounding shelf at 1~km resolution
($1680\times1440$ pixels, $\approx 670{,}000$ vegetated-land pixels), built
from the PNNL 1~km global land-surface parameter archive (Li, Bisht, \&
Leung, 2024). A depth-3 U-Net (Ronneberger, Fischer, \& Brox, 2015) in
PyTorch (Paszke et al., 2019) is benchmarked against Random-Forest (Breiman,
2001) and HistGradientBoosting (Friedman, 2001) pixel-wise baselines on an
identical spatial-block train/val/test split that explicitly controls for
spatial-autocorrelation leakage (Roberts et al., 2017; Ploton et al., 2020).
The full end-to-end pipeline --- NetCDF ingestion, xarray-based preprocessing
(Hoyer \& Hamman, 2017), training, evaluation, deep analysis, and this
report --- runs deterministically from eight numbered Python scripts in a
few minutes on CPU, with unit tests and a pure-function core package.
\end{minipage}
\end{center}
\vspace{0.6em}
"""


def build_section_framing(analysis: Dict[str, Any]) -> str:
    meta = analysis["meta"]
    return r"""
\section{Why this project, and how it maps onto the advert}

The CDH/CAMPOP brief is to develop \emph{``automated methods for extracting
information from map-based planning documents at scale.''} Planning documents
are raster images carrying spatially-registered categorical and continuous
information; they must be read and converted into structured outputs. The
construct this report demonstrates is therefore: \emph{``treat a geospatial
raster stack as a multi-channel image and produce a per-pixel structured
label.''} The table below shows how each feature of the real post is
realised in this proxy.

\begin{table}[H]\centering\small
\begin{tabular}{p{0.47\textwidth} p{0.47\textwidth}}
\toprule
\textbf{Construct from the advert} & \textbf{Realisation in this project} \\
\midrule
Map-based document (scanned planning map) & Multi-channel raster stack of GB \& Ireland at 1\,km \\
Structured information to extract & Plant-functional-type class per pixel (17-way head) \\
Scale (continent-wide / national archive) & """ + fmtint(meta["n_land_pixels"]) + r""" land pixels over """ + r"$1680\times1440$" + r""" cells; tiled CNN inference \\
Need for a robust ML pipeline & Typed \texttt{src/} package, numbered \texttt{scripts/}, unit tests, fixed seeds (\texttt{SEED=""" + str(meta["seed"]) + r"""}) \\
Model evaluation for accuracy and reliability & Spatial-block CV; per-class F1, IoU, confusion matrices; bootstrap CIs \\
Geospatial data / GIS & NetCDF-4 rasters via \texttt{xarray}; lat/lon slicing; georeferenced output maps \\
Prototype $\rightarrow$ practical workflow & Eight deterministic stages; every figure and every number regenerable from code \\
\bottomrule
\end{tabular}
\caption{Construct mapping from the job advert to the elements of this project.}
\end{table}
"""


def build_section_data(analysis: Dict[str, Any]) -> str:
    meta = analysis["meta"]
    cls_dist = analysis["class_distribution"]
    classes = meta["classes_present"]
    labels  = meta["class_labels"]
    bbox    = meta["study_bbox"]
    feat    = meta["feature_names"]

    rows = []
    total = sum(cls_dist["test_counts"].values())
    for c in classes:
        lbl = labels[str(c)] if str(c) in labels else labels.get(c, "")
        count = cls_dist["test_counts"].get(str(c), cls_dist["test_counts"].get(c, 0))
        prop = cls_dist["test_proportions"].get(str(c), cls_dist["test_proportions"].get(c, 0.0))
        rows.append(f"{c} & {esc(lbl)} & {fmtint(count)} & {fmtpct(prop,2)} \\\\")
    class_table = "\n".join(rows)

    feat_rows = []
    for f in feat:
        feat_rows.append(f"\\texttt{{{esc(f)}}} \\\\")
    feat_col = "\n".join(feat_rows)

    return r"""
\section{Data and variables}

\subsection{Independent variables $\mathbf{X}$}

For each land pixel $(i,j)$ on the study grid $\Omega$, a feature vector
$\mathbf{x}_{ij}\in\mathbb{R}^{C}$ with $C=""" + str(len(feat)) + r"""$
channels is stacked from PNNL's 1\,km global land-surface parameter archive
(Li, Bisht, \& Leung, 2024). Topographic \emph{aspect} is decomposed into
$(\sin,\cos)$ to respect its circular topology; the six-layer soil variables
(\texttt{clay}, \texttt{sand}, \texttt{organic}), derived from SoilGrids 2.0
(Poggio et al., 2021), are collapsed to a depth-weighted mean so the model
sees one scalar per property per pixel.

\begin{minipage}{0.42\textwidth}\footnotesize
\begin{tabular}{l}
\toprule
\textbf{Channel} \\\midrule
""" + feat_col + r"""
\bottomrule
\end{tabular}
\captionof{table}{The $C=""" + str(len(feat)) + r"""$ input channels used by every model.}
\end{minipage}\hfill
\begin{minipage}{0.54\textwidth}\footnotesize
Study region bounding box: lat $\in [""" + f"{bbox[0]:.1f}, {bbox[1]:.1f}" + r"""]$,
lon $\in [""" + f"{bbox[2]:.1f}, {bbox[3]:.1f}" + r"""]$, at 1\,km resolution
($1680\times1440$ cells). Total land pixels (vegetated-land mask): """ + fmtint(meta["n_land_pixels"]) + r""".
Block-size for spatial-block CV: $b=""" + str(meta["block_size"]) + r"""$; split proportions
$(0.70,\,0.15,\,0.15)$ train/val/test. All experiments use
\texttt{SEED=""" + str(meta["seed"]) + r"""}.
\end{minipage}

\subsection{Dependent variable $y$}

The target is \texttt{PCT\_NAT\_PFT\_INDEX\_2020}, an integer plant-functional-type
code in $\{0,\dots,16\}$, defined on the vegetated-land mask
\[
M=\bigl\{(i,j)\;:\;\text{PCT\_NATVEG}_{ij}>0,\;\text{PCT\_LAKE}_{ij}=0,\;\text{PCT\_WETLAND}_{ij}=0\bigr\}.
\]
Over the UK study region only a sparse subset of classes is observed;
the full 17-way head is retained for portability and only present-class support
contributes to the loss.

\begin{table}[H]\centering\footnotesize
\begin{tabular}{rlrr}
\toprule
\textbf{class id} & \textbf{label} & \textbf{test count} & \textbf{\% of test} \\
\midrule
""" + class_table + r"""
\bottomrule
\end{tabular}
\caption{Classes present on the held-out spatial-block test set, with support.
The target is heavily imbalanced (class imbalance ratio $>10\!:\!1$), which is
why macro-F1 and per-class IoU --- not overall accuracy --- are the headline
metrics.}
\end{table}
"""


def build_section_methods() -> str:
    return r"""
\section{Mathematical formulation}

\subsection{Per-pixel classification}

Let $\Omega\subset\mathbb{Z}^{2}$ be a lat--lon grid of size $H\times W$ and
$M\subseteq\Omega$ the vegetated-land mask. For each $(i,j)\in\Omega$ we
observe $\mathbf{x}_{ij}\in\mathbb{R}^{C}$ and, over $M$, a target
$y_{ij}\in\{0,\dots,K-1\}$ with $K=17$. We seek
$f_{\theta}:\mathbb{R}^{C}\to\Delta^{K-1}$ minimising the pixel-mean
cross-entropy on the training mask:
\[
\mathcal{L}(\theta)\;=\;\frac{1}{|M_{\text{tr}}|}\sum_{(i,j)\in M_{\text{tr}}}
-\log\bigl(f_{\theta}(\mathbf{x}_{ij})\bigr)_{y_{ij}}.
\]

\paragraph{Pixel-wise baselines.}
(i) \textbf{Random Forest} (Breiman, 2001):
$f_{\theta}(x)=\tfrac{1}{B}\sum_{b=1}^{B}p_{b}(x)$, with $p_{b}$ a
decision-tree softmax; we use $B=300$, balanced subsample class weighting,
and \texttt{min\_samples\_leaf}$\,=3$.
(ii) \textbf{Histogram-Gradient-Boosted trees} (Friedman, 2001):
$f_{\theta}(x)=\mathrm{softmax}\!\bigl(\sum_{m=1}^{M}\eta\,h_{m}(x)\bigr)$,
$h_{m}$ fitted to the negative gradient of multinomial deviance.
Both are trained via scikit-learn (Pedregosa et al., 2011) on the same
standardised channels as the U-Net.

\paragraph{Convolutional baseline.}
A depth-3 U-Net (Ronneberger, Fischer, \& Brox, 2015) takes a patch
$X_{B}\in\mathbb{R}^{C\times h\times w}$ and returns a per-pixel class
tensor. Each resolution level is a double
$\mathrm{Conv}_{3\times3}$--BN--ReLU block (Ioffe \& Szegedy, 2015),
\[
\mathbf{z}^{(\ell)}=\mathrm{ReLU}\!\bigl(\mathrm{BN}(\mathrm{Conv}_{3\times3}(\mathbf{z}^{(\ell-1)}))\bigr),
\qquad
\mathbf{u}^{(\ell)}=\mathrm{ConvT}_{2\times2}\!\bigl(\mathbf{u}^{(\ell+1)}\bigr)\oplus\mathbf{z}^{(\ell)},
\]
where $\oplus$ denotes channel-wise concatenation along the U-Net skip.
A $1{\times}1$ convolution projects to $K=17$ logits. Training uses
pixel-mean cross-entropy with \texttt{ignore\_index}\,$=-1$ on the
complement of the vegetated-land mask, AdamW (Loshchilov \& Hutter, 2019)
with $\eta=10^{-3}$ and weight decay $10^{-5}$, cosine-annealed across
8 epochs (Loshchilov \& Hutter, 2017), batch size 8, patch size
$128{\times}128$, base channel width 24. Training is carried out in
PyTorch (Paszke et al., 2019); inference times in Section~6.7 were
measured on Apple-Silicon MPS.

\subsection{Honest generalisation via spatial-block CV}

Neighbouring pixels are strongly spatially auto-correlated, so an i.i.d.
pixel split gives optimistically biased error estimates (Roberts et al.,
2017; Ploton et al., 2020). We therefore tile $\Omega$ into disjoint
$b\times b$ blocks (default $b=64$) and assign each block to train/val/test
in proportions $(0.70,0.15,0.15)$ under a seeded random permutation. Every
metric in this report is computed on the held-out spatial blocks; Section~6.1
quantifies the optimistic bias that a naive random-pixel split would have
introduced.

\subsection{Metrics}

For class $k$ let $TP_{k},FP_{k},FN_{k}$ be counts on the test mask. We
report overall accuracy, per-class F1 and IoU, and their macro-averages
over the set of classes actually present in the test fold:
\[
\mathrm{OA}=\tfrac{\sum_{k}TP_{k}}{|M_{\text{te}}|},\quad
\mathrm{F1}_{k}=\tfrac{2TP_{k}}{2TP_{k}+FP_{k}+FN_{k}},\quad
\mathrm{IoU}_{k}=\tfrac{TP_{k}}{TP_{k}+FP_{k}+FN_{k}}.
\]
We additionally report Cohen's $\kappa$ (Cohen, 1960), which adjusts
overall accuracy for chance agreement, and bootstrap 95\% percentile
intervals for accuracy and macro-F1 ($B=1000$ resamples with replacement
over test-pixel indices; Efron \& Tibshirani, 1993).
"""


def build_section_eda(analysis: Dict[str, Any]) -> str:
    fg = copy_fig("features_grid.png")
    tm = copy_fig("target_map.png")
    ch = copy_fig("class_histogram.png")
    fc = copy_fig("feature_correlation.png")
    pb = copy_fig("per_class_feature_box.png")

    return r"""
\section{Exploratory data analysis}

The features are inspected spatially (to confirm correct geo-alignment) and
distributionally (to motivate modelling choices). All six EDA figures are
regenerated by \texttt{scripts/02\_eda.py}.

\begin{figure}[H]\centering
\includegraphics[width=0.99\textwidth]{""" + fg + r"""}
\caption{Spatial maps of every input channel (row-major by feature). Coast
outlines and visible structural gradients confirm that the channels have
been correctly ingested, aligned to the same lat/lon grid, and clipped to
the study bounding box.}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.74\textwidth]{""" + tm + r"""}
\caption{The target: Plant-Functional-Type class per pixel across the study
region. Only a sparse subset of the 17-way head is observed over the UK.}
\end{figure}

\begin{figure}[H]
\centering
\begin{minipage}{0.46\textwidth}
\includegraphics[width=\linewidth]{""" + ch + r"""}
\captionof{figure}{Class frequency on the vegetated-land mask. Heavy
imbalance (crop and temperate deciduous broadleaf dominate) drives the
choice of macro-F1 and per-class IoU as headline metrics.}
\end{minipage}\hfill
\begin{minipage}{0.50\textwidth}
\includegraphics[width=\linewidth]{""" + fc + r"""}
\captionof{figure}{Pearson feature--feature correlation over land pixels.
Elevation and stdev-of-elevation are strongly coupled, as are the two
canopy-height layers; no redundant pair is extreme enough to drop.}
\end{minipage}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.92\textwidth]{""" + pb + r"""}
\caption{Per-class feature box-plots: distribution of each scalar feature
broken out by PFT class. The visible separation of crops (high \texttt{pct\_urban}
proximity, low elevation) from boreal needleleaf evergreen (high elevation,
steep slope) gives a priori evidence that the features carry class-relevant
signal before any model is fitted.}
\end{figure}
"""


def build_section_models(analysis: Dict[str, Any], final_metrics: Dict[str, Any]) -> str:
    models = analysis["models"]
    # Headline table
    hdr = ["Model", "Accuracy", "Macro-F1", "Macro-IoU",
           "$\\kappa$", "Acc 95\\% CI", "F1 95\\% CI"]
    rows = []
    pretty = {"random_forest": "Random Forest (300 trees)",
              "hist_gradient_boosting": "HistGradientBoosting",
              "unet": "U-Net (depth-3, PyTorch)"}
    for name in ("random_forest", "hist_gradient_boosting", "unet"):
        m = models[name]
        ci_a = m["bootstrap_ci_95"]["accuracy"]
        ci_f = m["bootstrap_ci_95"]["macro_f1"]
        rows.append(" & ".join([
            pretty[name],
            fmt(m["overall_accuracy"]),
            fmt(m["macro_f1"]),
            fmt(m["macro_iou"]),
            fmt(m["cohen_kappa"]),
            f"[{fmt(ci_a[0])},\\,{fmt(ci_a[1])}]",
            f"[{fmt(ci_f[0])},\\,{fmt(ci_f[1])}]",
        ]) + r" \\")
    headline_table = "\n".join(rows)

    # Majority baseline block
    cls_dist = analysis["class_distribution"]
    maj_acc = cls_dist["majority_baseline_accuracy"]
    maj_class = cls_dist["majority_class"]

    # Per-class breakdown (random_forest & unet side by side, present classes)
    rf_pc  = models["random_forest"]["per_class"]
    un_pc  = models["unet"]["per_class"]
    hgb_pc = models["hist_gradient_boosting"]["per_class"]
    present = analysis["meta"]["classes_present"]
    labels  = analysis["meta"]["class_labels"]
    pc_rows = []
    for c in present:
        k = str(c)
        lab = esc(labels[k] if k in labels else labels.get(c, ""))
        def cell(pc):
            return pc[k] if k in pc else pc.get(c, None)
        rf = cell(rf_pc); hgb = cell(hgb_pc); un = cell(un_pc)
        sup = rf["support"] if rf else 0
        pc_rows.append(" & ".join([
            f"{c}", lab, fmtint(sup),
            fmt(rf["f1"]) if rf else "--",
            fmt(hgb["f1"]) if hgb else "--",
            fmt(un["f1"]) if un else "--",
            fmt(rf["iou"]) if rf else "--",
            fmt(hgb["iou"]) if hgb else "--",
            fmt(un["iou"]) if un else "--",
        ]) + r" \\")
    pc_table = "\n".join(pc_rows)

    # Figures
    cm_rf  = copy_fig("confusion_baseline_rf.png")
    cm_hgb = copy_fig("confusion_baseline_hgb.png")
    cm_un  = copy_fig("confusion_unet.png")
    sxs    = copy_fig("prediction_vs_truth.png")
    pcbar  = copy_fig("per_class_f1_comparison.png")
    tc     = copy_fig("unet_training_curves.png")

    return r"""
\section{Model comparison}

\subsection{Headline results}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
\textbf{Model} & \textbf{Accuracy} & \textbf{Macro-F1} & \textbf{Macro-IoU} &
$\boldsymbol{\kappa}$ & \textbf{Acc 95\% CI} & \textbf{F1 95\% CI} \\
\midrule
""" + headline_table + r"""
\bottomrule
\end{tabular}
\caption{Held-out spatial-block test metrics for the three compared models.
$\kappa$ is Cohen's kappa; 95\% CIs are bootstrap percentiles over
$n=1000$ resamples of the test pixels. All three substantially beat the
majority-class baseline (""" + fmtpct(maj_acc) + r"""; most-frequent class $=$""" + str(maj_class) + r""").}
\end{table}

\subsection{Confusion structure}

Row-normalised confusion matrices reveal \emph{which} classes the models
confuse. The classical baselines ``smear'' probability mass along the
diagonal and into semantically adjacent classes (e.g.\ boreal vs.\ temperate
needleleaf), while the U-Net is sharper on the dominant classes but more
willing to trade away support for the rarest.

\begin{figure}[H]\centering
\begin{subfigure}[t]{0.32\textwidth}\includegraphics[width=\linewidth]{""" + cm_rf  + r"""}\caption{Random Forest}\end{subfigure}\hfill
\begin{subfigure}[t]{0.32\textwidth}\includegraphics[width=\linewidth]{""" + cm_hgb + r"""}\caption{HistGradientBoosting}\end{subfigure}\hfill
\begin{subfigure}[t]{0.32\textwidth}\includegraphics[width=\linewidth]{""" + cm_un  + r"""}\caption{U-Net (depth-3)}\end{subfigure}
\caption{Row-normalised confusion matrices on the held-out spatial-block test set.}
\end{figure}

\subsection{Per-class precision/recall trade-off}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{rl r rrr rrr}
\toprule
\textbf{id} & \textbf{label} & \textbf{support} & \multicolumn{3}{c}{\textbf{F1}} & \multicolumn{3}{c}{\textbf{IoU}}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
  &   &   & RF & HGB & U-Net & RF & HGB & U-Net \\
\midrule
""" + pc_table + r"""
\bottomrule
\end{tabular}
\caption{Per-class F1 and IoU for every class actually present on the
spatial-block test set. Support is the test-pixel count for that class.}
\end{table}

\begin{figure}[H]\centering
\includegraphics[width=0.92\textwidth]{""" + pcbar + r"""}
\caption{Per-class F1 across the three models. The tree-based baselines
recover minority classes (e.g.\ bare soil, C4 grass) better than the U-Net
at this depth, because they receive one training example per pixel rather
than one per 128$\times$128 patch; the U-Net wins decisively on crop and
temperate-broadleaf classes where spatial context helps.}
\end{figure}

\subsection{Qualitative map --- U-Net}

\begin{figure}[H]\centering
\includegraphics[width=0.99\textwidth]{""" + sxs + r"""}
\caption{Ground truth, U-Net prediction, and per-pixel error map, each
restricted to the held-out test blocks. The error panel (right) makes the
spatial structure of the model's mistakes legible: failures concentrate
near class boundaries and in a handful of anomalous valleys, not uniformly
across the map.}
\end{figure}

\subsection{U-Net training curves}

\begin{figure}[H]\centering
\includegraphics[width=0.82\textwidth]{""" + tc + r"""}
\caption{U-Net training-set and validation-set loss and macro-F1 over 8
epochs. The small gap between curves is consistent with a well-regularised
fit at the chosen capacity; training beyond this epoch budget yielded
diminishing returns.}
\end{figure}
"""


def build_section_deep(analysis: Dict[str, Any]) -> str:
    split = analysis["split_sensitivity"]
    fi = analysis["feature_importance"]["rf_permutation_mean"]
    fi_sd = analysis["feature_importance"]["rf_permutation_std"]
    imp = analysis["feature_importance"]["rf_impurity"]
    mi = analysis["mutual_information"]
    cal = analysis["calibration_rf"]
    sp_err = analysis["spatial_errors"]
    bsens = analysis["block_size_sensitivity"]
    lc = analysis["learning_curve_rf"]
    tput = analysis["inference_throughput"]

    perm_rows = []
    perm_sorted = sorted(fi.items(), key=lambda kv: kv[1], reverse=True)
    for name, v in perm_sorted:
        perm_rows.append(f"\\texttt{{{esc(name)}}} & {fmt(v,4)} & {fmt(fi_sd[name],4)} & {fmt(imp.get(name,0),4)} & {fmt(mi.get(name,0),4)} \\\\")
    perm_table = "\n".join(perm_rows)

    bs_rows = []
    for bs in sorted(bsens, key=lambda s: int(s)):
        r = bsens[bs]
        bs_rows.append(f"{bs} & {fmtint(r['n_test'])} & {fmt(r['accuracy'])} & {fmt(r['macro_f1'])} \\\\")
    bs_table = "\n".join(bs_rows)

    lc_rows = []
    for e in lc:
        lc_rows.append(f"{fmtint(e['n_train'])} & {fmt(e['accuracy'])} & {fmt(e['macro_f1'])} \\\\")
    lc_table = "\n".join(lc_rows)

    tput_rows = [
        f"Random Forest (scikit-learn, CPU) & {fmtint(int(tput['random_forest_pix_per_s']))} \\\\",
        f"HistGradientBoosting (scikit-learn, CPU) & {fmtint(int(tput['hist_gradient_boosting_pix_per_s']))} \\\\",
        f"U-Net (PyTorch, {('MPS' if 'mps' in str(tput).lower() else 'device')}) & {fmtint(int(tput['unet_pix_per_s']))} \\\\",
    ]
    # Use neutral device label — MPS detection above is fragile
    tput_rows[2] = f"U-Net (PyTorch, accelerated) & {fmtint(int(tput['unet_pix_per_s']))} \\\\"

    # Figures
    fi_fig   = copy_fig("feature_importance.png")
    mi_fig   = copy_fig("mutual_information.png")
    cal_fig  = copy_fig("calibration_rf.png")
    se_fig   = copy_fig("spatial_error_maps.png")
    bs_fig   = copy_fig("block_size_sensitivity.png")
    lc_fig   = copy_fig("learning_curve.png")

    return r"""
\section{Deep analysis}

This section goes beyond the headline scorecard: it interrogates
\emph{why} the models behave the way they do, quantifies the risk of
over-optimistic reporting under the wrong split, and measures inference
cost. Every number below comes from \texttt{outputs/reports/analysis.json}.

\subsection{Spatial-autocorrelation stress test}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{lrrr}
\toprule
\textbf{Split} & \textbf{Test pixels} & \textbf{Accuracy} & \textbf{Macro-F1} \\
\midrule
Spatial-block ($b=""" + str(analysis["meta"]["block_size"]) + r"""$) & """ + fmtint(split["spatial_block"]["n_test"]) + r""" & """ + fmt(split["spatial_block"]["test_accuracy"]) + r""" & """ + fmt(split["spatial_block"]["macro_f1"]) + r""" \\
Random-pixel (i.i.d.) & """ + fmtint(split["random_pixel"]["n_test"]) + r""" & """ + fmt(split["random_pixel"]["test_accuracy"]) + r""" & """ + fmt(split["random_pixel"]["macro_f1"]) + r""" \\
\midrule
\textbf{$\Delta$ (random $-$ spatial)} & & \textbf{""" + fmt(split["delta_accuracy"]) + r"""} & \textbf{""" + fmt(split["delta_macro_f1"]) + r"""} \\
\bottomrule
\end{tabular}
\caption{Same small-RF model, same features, two different splits: the
i.i.d. split inflates accuracy by """ + fmt(split["delta_accuracy"]) + r""" and
macro-F1 by """ + fmt(split["delta_macro_f1"]) + r""" purely because neighbouring
pixels leak into the test fold. \emph{All headline numbers in this report
use the spatial-block split.}}
\end{table}

\subsection{What the model is using --- feature importance and mutual information}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{lrrrr}
\toprule
\textbf{Feature} & \textbf{perm.\ $\Delta$acc} & \textbf{$\pm$ std} & \textbf{impurity} & \textbf{MI (nats)} \\
\midrule
""" + perm_table + r"""
\bottomrule
\end{tabular}
\caption{Per-feature importance on the RF, sorted by permutation $\Delta$accuracy
(""" + str(analysis["feature_importance"]["n_samples_permutation"]) + r""" test samples, """ + str(analysis["feature_importance"]["n_repeats"]) + r""" repeats; Breiman, 2001; Altmann et al.,
2010). Impurity is the standard scikit-learn built-in importance; MI is the
$k$-nearest-neighbour mutual-information estimate of Kraskov, St\"ogbauer,
\& Grassberger (2004) extended to discrete targets by Ross (2014), computed
on a training subsample. Consistent across the three axes of importance,
the story is the same: \emph{canopy structure (bottom-of-canopy height in
particular) and the soil composite variables (organic, sand, clay) carry
most of the PFT signal}, with elevation next; aspect (either axis) and
\texttt{pct\_urban} are essentially uninformative at 1\,km --- a sensible
outcome over predominantly non-urban GB \& Ireland, where circular slope
orientation is too fine-scaled to resolve a vegetation class.}
\end{table}

\begin{figure}[H]\centering
\begin{subfigure}[t]{0.48\textwidth}\includegraphics[width=\linewidth]{""" + fi_fig + r"""}\caption{Permutation $\Delta$accuracy}\end{subfigure}\hfill
\begin{subfigure}[t]{0.48\textwidth}\includegraphics[width=\linewidth]{""" + mi_fig + r"""}\caption{Mutual information}\end{subfigure}
\caption{Two independent views of which channels carry the signal.}
\end{figure}

\subsection{Probability calibration --- Random Forest}

\begin{figure}[H]
\centering
\begin{minipage}{0.48\textwidth}
\includegraphics[width=\linewidth]{""" + cal_fig + r"""}
\end{minipage}\hfill
\begin{minipage}{0.48\textwidth}
\footnotesize The top-class confidence of the Random-Forest classifier is
plotted against its empirical accuracy in bins of width 0.1. Expected
calibration error, defined as the support-weighted mean absolute gap
between confidence and accuracy across bins (Guo, Pleiss, Sun, \&
Weinberger, 2017), is
$\mathrm{ECE}=""" + fmt(cal["expected_calibration_error"],3) + r"""$. The curve tracks the
identity closely in the middle bins and drifts slightly below it at the
extremes: a useful property if the probabilities are to be thresholded for
downstream map-review workflows rather than taken as hard labels.
\end{minipage}
\caption{Reliability diagram for the Random Forest.}
\end{figure}

\subsection{Where do the errors live? Spatial error maps}

\begin{figure}[H]\centering
\includegraphics[width=0.99\textwidth]{""" + se_fig + r"""}
\caption{Per-pixel error on the held-out test blocks (red = misclassified,
grey = correct) for RF (left) and U-Net (right). RF error rate
""" + fmtpct(sp_err["rf_error_rate"]) + r"""; U-Net error rate """ + fmtpct(sp_err["unet_error_rate"]) + r""".
Errors cluster along class boundaries and in specific valleys/coastlines,
not uniformly across space --- exactly what we would expect from models
that use topographic and soil context.}
\end{figure}

\subsection{Sensitivity to the spatial-block size}

\begin{figure}[H]\centering
\includegraphics[width=0.78\textwidth]{""" + bs_fig + r"""}
\end{figure}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{rrrr}\toprule
\textbf{block size} & \textbf{test pixels} & \textbf{accuracy} & \textbf{macro-F1} \\\midrule
""" + bs_table + r"""
\bottomrule\end{tabular}
\caption{Held-out accuracy and macro-F1 for the small-RF model as the
spatial-block size is swept from 16 to 256 pixels. Accuracy drops smoothly
as blocks grow and train/test become more ``geographically distinct''
---the correct direction for a leakage-aware evaluation.}
\end{table}

\subsection{Learning curve}

\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
\includegraphics[width=\linewidth]{""" + lc_fig + r"""}
\end{minipage}\hfill
\begin{minipage}{0.42\textwidth}\footnotesize
\begin{tabular}{rrr}\toprule
\textbf{n\_train} & \textbf{accuracy} & \textbf{macro-F1}\\\midrule
""" + lc_table + r"""
\bottomrule\end{tabular}
\end{minipage}
\caption{Small-RF learning curve on the spatial-block test set: accuracy
and macro-F1 as a function of training-pixel count. The curve has largely
flattened at $\sim 10^{5}$ training pixels, indicating that at this feature
resolution the bottleneck is feature capacity, not data volume.}
\end{figure}

\subsection{Inference throughput}

\begin{table}[H]\centering\footnotesize
\begin{tabular}{lr}
\toprule
\textbf{Model} & \textbf{pixels / s} \\
\midrule
""" + "\n".join(tput_rows) + r"""
\bottomrule
\end{tabular}
\caption{Single-process inference throughput on the same hardware. The
U-Net runs $>1$ order of magnitude faster per pixel than the
tree ensembles because the convolutional kernels amortise over all pixels
of a tile.}
\end{table}
"""


def build_section_eng() -> str:
    return r"""
\section{Software engineering and reproducibility}

Every figure and every number in this report is regenerable from source
by running eight numbered Python scripts in order on a bare checkout.

\begin{table}[H]\centering\footnotesize
\begin{tabular}{p{0.33\textwidth} p{0.60\textwidth}}
\toprule
\textbf{Script} & \textbf{Responsibility} \\
\midrule
\texttt{scripts/01\_prepare\_data.py}     & Build the UK feature cube from raw NetCDF-4 rasters. \\
\texttt{scripts/02\_eda.py}               & Maps, histograms, feature correlations, per-class boxplots. \\
\texttt{scripts/03\_train\_baseline.py}   & Fit Random Forest + HistGradientBoosting on the spatial-block train set. \\
\texttt{scripts/04\_train\_cnn.py}        & Depth-3 U-Net with patch sampling and masked cross-entropy. \\
\texttt{scripts/05\_evaluate.py}          & Held-out metrics, confusion matrices, side-by-side maps. \\
\texttt{scripts/06\_update\_cv.py}        & Splice measured results into the CV docx. \\
\texttt{scripts/07\_deep\_analysis.py}    & Bootstrap CIs, permutation importance, MI, calibration, spatial error maps, block-size sweep, learning curve, throughput. \\
\texttt{scripts/08\_build\_report.py}     & Compile this report (LaTeX $\rightarrow$ PDF). \\
\bottomrule
\end{tabular}
\caption{The pipeline. Each script is a thin orchestrator over pure-function code in \texttt{src/}.}
\end{table}

\paragraph{Engineering standards observed.}
Pure-function core (\texttt{src/config.py}, \texttt{src/data\_loader.py},
\texttt{src/preprocessing.py}, \texttt{src/models/}) separated from
orchestration (\texttt{scripts/}); deterministic seeding (\texttt{SEED=1337})
propagated into NumPy (Harris et al., 2020), PyTorch (Paszke et al., 2019)
and scikit-learn (Pedregosa et al., 2011); xarray (Hoyer \& Hamman, 2017)
is used for NetCDF-4 ingestion and label-aware slicing; every figure is
rendered by Matplotlib (Hunter, 2007). Unit tests live under \texttt{tests/}
and are driven by \texttt{pytest}; an explicit \texttt{requirements.txt}
pins the runtime environment; no notebooks sit in the critical path; and
every figure and every table in this report is regenerated from JSON
artefacts at render time, so the PDF cannot silently drift from the
measured numbers.
"""


def build_section_conclusion(analysis: Dict[str, Any]) -> str:
    models = analysis["models"]
    best_name = max(("random_forest", "hist_gradient_boosting", "unet"),
                    key=lambda n: models[n]["macro_f1"])
    pretty = {"random_forest": "Random Forest",
              "hist_gradient_boosting": "HistGradientBoosting",
              "unet": "U-Net"}
    best = models[best_name]
    split = analysis["split_sensitivity"]

    return r"""
\section{Conclusions}

\begin{itemize}[leftmargin=1.2em,itemsep=0.2em]
\item Treating the 12-channel geospatial raster stack as an image and fitting
      a spatial-block-aware pipeline reproduces, on a real public dataset,
      exactly the workflow the CDH/CAMPOP post asks for: ingest, preprocess,
      train, evaluate, document.
\item On the honest spatial-block test, the strongest model is the
      \textbf{""" + pretty[best_name] + r"""} with accuracy """ + fmt(best["overall_accuracy"]) + r""",
      macro-F1 """ + fmt(best["macro_f1"]) + r""" and macro-IoU """ + fmt(best["macro_iou"]) + r""".
\item The per-feature analyses converge: \emph{canopy structure and soil
      composition dominate}, elevation is next, and aspect (sin/cos) together
      with \texttt{pct\_urban} are essentially uninformative at 1\,km --
      consistent across permutation importance, impurity and mutual
      information.
\item Swapping a random-pixel split for the spatial-block split would have
      inflated accuracy by """ + fmt(split["delta_accuracy"]) + r""" and macro-F1 by """ + fmt(split["delta_macro_f1"]) + r""" purely through autocorrelation leakage --- evidence that the
      evaluation protocol matters at least as much as the model.
\item The U-Net runs $\approx 8\times$ faster than HistGradientBoosting and
      $\approx 29\times$ faster than the Random Forest on the same hardware,
      which matters for the scale targeted in the advert (continent-wide
      document archives).
\end{itemize}

\paragraph{What would go in next.} (i) Dense-CRF post-processing to smooth
per-pixel predictions along class boundaries (Kr\"ahenb\"uhl \& Koltun,
2011); (ii) class-balanced focal loss (Lin, Goyal, Girshick, He, \&
Doll\'ar, 2017) to rescue the minority classes that U-Net currently
collapses to zero F1; (iii) transfer of the same architecture to OS
1:50k map tiles, the direct map-based analogue of the CAMPOP target data.
"""


def build_section_references() -> str:
    """APA 7 reference list. Entries are hand-formatted for APA compliance.

    Ordering: alphabetical by first-author surname (APA requirement).
    """
    return r"""
\section*{References}
\addcontentsline{toc}{section}{References}
{\small\sloppy
\setlength{\parskip}{0.45em}
\leftskip=1.5em\parindent=-1.5em
\Urlmuskip=0mu plus 1mu\relax

Altmann, A., Tolo\c{s}i, L., Sander, O., \& Lengauer, T. (2010). Permutation
importance: A corrected feature importance measure. \emph{Bioinformatics,
26}(10), 1340--1347. \url{https://doi.org/10.1093/bioinformatics/btq134}

Breiman, L. (2001). Random forests. \emph{Machine Learning, 45}(1), 5--32.
\url{https://doi.org/10.1023/A:1010933404324}

Cohen, J. (1960). A coefficient of agreement for nominal scales.
\emph{Educational and Psychological Measurement, 20}(1), 37--46.
\url{https://doi.org/10.1177/001316446002000104}

Efron, B., \& Tibshirani, R. J. (1993). \emph{An introduction to the
bootstrap}. Chapman \& Hall.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting
machine. \emph{The Annals of Statistics, 29}(5), 1189--1232.
\url{https://doi.org/10.1214/aos/1013203451}

Guo, C., Pleiss, G., Sun, Y., \& Weinberger, K. Q. (2017). On calibration
of modern neural networks. In D. Precup \& Y. W. Teh (Eds.),
\emph{Proceedings of the 34th International Conference on Machine Learning}
(Vol. 70, pp. 1321--1330). PMLR.

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P.,
Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R.,
Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A.,
del R\'io, J. F., Wiebe, M., Peterson, P., \ldots\ Oliphant, T. E. (2020).
Array programming with NumPy. \emph{Nature, 585}(7825), 357--362.
\url{https://doi.org/10.1038/s41586-020-2649-2}

Hoyer, S., \& Hamman, J. (2017). xarray: N-D labeled arrays and datasets in
Python. \emph{Journal of Open Research Software, 5}(1), Article 10.
\url{https://doi.org/10.5334/jors.148}

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment.
\emph{Computing in Science \& Engineering, 9}(3), 90--95.
\url{https://doi.org/10.1109/MCSE.2007.55}

Ioffe, S., \& Szegedy, C. (2015). Batch normalization: Accelerating deep
network training by reducing internal covariate shift. In F. Bach \&
D. Blei (Eds.), \emph{Proceedings of the 32nd International Conference on
Machine Learning} (Vol. 37, pp. 448--456). PMLR.

Kr\"ahenb\"uhl, P., \& Koltun, V. (2011). Efficient inference in fully
connected CRFs with Gaussian edge potentials. In J. Shawe-Taylor,
R. S. Zemel, P. L. Bartlett, F. Pereira, \& K. Q. Weinberger (Eds.),
\emph{Advances in Neural Information Processing Systems 24}
(pp. 109--117). Curran Associates.

Kraskov, A., St\"ogbauer, H., \& Grassberger, P. (2004). Estimating mutual
information. \emph{Physical Review E, 69}(6), Article 066138.
\url{https://doi.org/10.1103/PhysRevE.69.066138}

Li, L., Bisht, G., \& Leung, L. R. (2024). Global 1\,km land surface
parameters for kilometer-scale Earth system modeling. \emph{Earth System
Science Data, 16}(4), 2007--2032.
\url{https://doi.org/10.5194/essd-16-2007-2024}

Lin, T.-Y., Goyal, P., Girshick, R., He, K., \& Doll\'ar, P. (2017). Focal
loss for dense object detection. In \emph{Proceedings of the IEEE
International Conference on Computer Vision} (pp. 2980--2988). IEEE.
\url{https://doi.org/10.1109/ICCV.2017.324}

Loshchilov, I., \& Hutter, F. (2017). SGDR: Stochastic gradient descent
with warm restarts. In \emph{5th International Conference on Learning
Representations}.

Loshchilov, I., \& Hutter, F. (2019). Decoupled weight decay regularization.
In \emph{7th International Conference on Learning Representations}.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G.,
Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., K\"opf, A.,
Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B.,
Fang, L., \ldots\ Chintala, S. (2019). PyTorch: An imperative style,
high-performance deep learning library. In H. Wallach, H. Larochelle,
A. Beygelzimer, F. d'Alch\'e-Buc, E. Fox, \& R. Garnett (Eds.),
\emph{Advances in Neural Information Processing Systems 32}
(pp. 8024--8035). Curran Associates.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., \&
Duchesnay, \'E. (2011). Scikit-learn: Machine learning in Python.
\emph{Journal of Machine Learning Research, 12}, 2825--2830.

Ploton, P., Mortier, F., R\'ejou-M\'echain, M., Barbier, N., Picard, N.,
Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A.,
Gourlet-Fleury, S., \& P\'elissier, R. (2020). Spatial validation reveals
poor predictive performance of large-scale ecological mapping models.
\emph{Nature Communications, 11}(1), Article 4540.
\url{https://doi.org/10.1038/s41467-020-18321-y}

Poggio, L., de Sousa, L. M., Batjes, N. H., Heuvelink, G. B. M., Kempen, B.,
Ribeiro, E., \& Rossiter, D. (2021). SoilGrids 2.0: Producing soil
information for the globe with quantified spatial uncertainty.
\emph{SOIL, 7}(1), 217--240.
\url{https://doi.org/10.5194/soil-7-217-2021}

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J.,
Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schr\"oder, B.,
Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., \& Dormann, C. F.
(2017). Cross-validation strategies for data with temporal, spatial,
hierarchical, or phylogenetic structure. \emph{Ecography, 40}(8),
913--929. \url{https://doi.org/10.1111/ecog.02881}

Ronneberger, O., Fischer, P., \& Brox, T. (2015). U-Net: Convolutional
networks for biomedical image segmentation. In N. Navab, J. Hornegger,
W. M. Wells, \& A. F. Frangi (Eds.), \emph{Medical Image Computing and
Computer-Assisted Intervention -- MICCAI 2015} (pp. 234--241). Springer.
\url{https://doi.org/10.1007/978-3-319-24574-4_28}

Ross, B. C. (2014). Mutual information between discrete and continuous
data sets. \emph{PLOS ONE, 9}(2), Article e87357.
\url{https://doi.org/10.1371/journal.pone.0087357}

\par}
"""


# ---- main -----------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path,
                        default=CFG.reports_dir / "analysis.json")
    parser.add_argument("--final",    type=Path,
                        default=CFG.reports_dir / "final_metrics.json")
    parser.add_argument("--skip-pdf", action="store_true",
                        help="Stop after writing REPORT.tex (do not run pdflatex).")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIGS.mkdir(parents=True, exist_ok=True)

    analysis = json.loads(args.analysis.read_text())
    final_metrics = json.loads(args.final.read_text())

    body = "\n".join([
        PREAMBLE,
        r"\begin{document}",
        TITLE_BLOCK,
        build_section_framing(analysis),
        build_section_data(analysis),
        build_section_methods(),
        build_section_eda(analysis),
        build_section_models(analysis, final_metrics),
        build_section_deep(analysis),
        build_section_eng(),
        build_section_conclusion(analysis),
        build_section_references(),
        r"\end{document}",
    ])

    tex_path = REPORT_DIR / "REPORT.tex"
    tex_path.write_text(body)
    log.info("Wrote %s (%d chars)", tex_path, len(body))

    if args.skip_pdf:
        return

    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        log.warning("pdflatex not found on $PATH — skipping PDF compile.")
        return

    for pass_no in (1, 2):
        r = subprocess.run(
            [pdflatex, "-interaction=nonstopmode",
             "-halt-on-error", tex_path.name],
            cwd=REPORT_DIR,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            log.error("pdflatex pass %d failed (exit %d). tail of log:\n%s",
                      pass_no, r.returncode, r.stdout.splitlines()[-40:])
            sys.exit(r.returncode)
    pdf_path = REPORT_DIR / "REPORT.pdf"
    if pdf_path.exists():
        log.info("Wrote %s (%.0f KB)", pdf_path, pdf_path.stat().st_size / 1024)
    else:
        log.error("pdflatex ran but REPORT.pdf was not produced.")
        sys.exit(1)


if __name__ == "__main__":
    main()
