"""
=============================================================================
THESIS CONFIGURATION - shared paths, output folders and figure export
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
    One place for everything the Python substeps (7 to 12) and the
    sensitivity analysis must agree on:
      * the project folder and the input folders;
      * one results folder per substep, so every output can be traced to the
        method that produced it;
      * the figure export rule: every figure is written as a 600-dpi PNG and a
        vector PDF in its substep's Results folder, and the same two files are
        copied to Writing/Figures/<substep folder>/ for the manuscript.

    No script defines its own project path. By default the project folder
    is the parent of the folder that contains this file; to run the pipeline
    elsewhere, set the environment variable THESIS_ROOT to the project folder
    instead of editing the scripts.

SOFTWARE
    All scripts run in the conda environment thesis_geospatial, installed from
    environment.yml:  conda env create --file environment.yml

RESULTS LAYOUT
    Results/
      S07_Driver_screening/      Screening/ (Pearson, VIF) and Normalization/
      S08_Transition_potential/  Random Forest model, potential surface, tests
      S09_CA_Markov_calibration/ back-cast calibration, validation, benchmarks
      S10_Forecast/              projections to 2030, 2035 and 2040
      S11_Scenarios/             six strategies and the parameter sweep
      S12_Plan_assessment/       growth quantification and PDOT/PUGS overlay
      Sensitivity_analysis/      one-at-a-time sensitivity (not a substep)
    Each holds Tables/, Figures/, Report/ and, where relevant, Rasters/.

FIGURE CONVENTIONS (journal and thesis use)
    * PNG at 600 dpi for the manuscript; PDF with embedded TrueType fonts
      (editable text) for print and journal submission.
    * No figure-level title: the caption in the manuscript carries it. Panel
      titles inside multi-panel figures are kept.
    * White background, sans-serif type.
=============================================================================
"""
import csv
import os
import shutil
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# SECTION 1 - PROJECT FOLDERS
# =============================================================================

# The project folder holds Data/, Results/ and Writing/. It defaults to the
# folder above the one containing this file (the repository root, or the
# thesis folder when the scripts sit in <thesis>/Scripts), and can be set
# explicitly with the THESIS_ROOT environment variable.
PROJECT_ROOT = Path(os.environ.get("THESIS_ROOT",
                                   Path(__file__).resolve().parent.parent))

RASTER_DIR   = PROJECT_ROOT / "Data" / "Processed_Raster"
GDB_PATH     = PROJECT_ROOT / "Data" / "Raw_data" / "Thesis_geodatabase.gdb"

# Outputs go to Results/ and figure copies to Writing/Figures/. Override with
# THESIS_RESULTS / THESIS_FIGURES (folder names under the project folder) to
# write elsewhere, for example to keep a second run apart from the first.
RESULTS_ROOT = PROJECT_ROOT / os.environ.get("THESIS_RESULTS", "Results")
WRITING_FIGURES_ROOT = PROJECT_ROOT / "Writing" / os.environ.get(
    "THESIS_FIGURES", "Figures")

SUBSTEP_FOLDERS = {
    7:  "S07_Driver_screening",
    8:  "S08_Transition_potential",
    9:  "S09_CA_Markov_calibration",
    10: "S10_Forecast",
    11: "S11_Scenarios",
    12: "S12_Plan_assessment",
    "sensitivity": "Sensitivity_analysis",
}


def results_dir(substep):
    """Results folder of a substep (7-12) or of the sensitivity analysis."""
    return RESULTS_ROOT / SUBSTEP_FOLDERS[substep]


# Hand-offs between substeps: each script reads its predecessors from here.
SCREENING_DIR    = results_dir(7) / "Screening"
NORMALIZATION_DIR = results_dir(7) / "Normalization"
NORM_DIR         = NORMALIZATION_DIR / "Rasters"
MODEL_PATH       = results_dir(8) / "Model" / "rf_model.joblib"
FORECAST_RASTERS = results_dir(10) / "Rasters"
SCENARIO_RASTERS = results_dir(11) / "Rasters"
SCENARIO_TABLES  = results_dir(11) / "Tables"

# =============================================================================
# SECTION 1B - SHARED INPUTS
# =============================================================================

# Population totals for the DEMAND side (quantity only). One file for every
# script, so the substeps cannot drift apart. The series is the INEC Revision
# 2024 estimates and projections for Guayaquil canton, one consistent source
# for every year 2010-2035 (census counts are NOT mixed in, because INEC's
# estimates correct the census for omission and the two are not comparable).
# Years after the last published year are extrapolated by the scripts and
# flagged as derived.
POPULATION_CSV = Path(__file__).resolve().parent / "population_totals.csv"


def load_population_totals(path=POPULATION_CSV):
    """{year: population} for every published year in population_totals.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["year"]): int(r["population"]) for r in csv.DictReader(f)}


def extrapolate_population(totals, year, span=5):
    """Geometric continuation of the last published `span`-year growth ratio.

    With the INEC series ending in 2035 this gives 2040 = P2035 x
    (P2035 / P2030), the same rule used in the thesis. Mutates and returns
    the dict.
    """
    last = max(totals)
    if year in totals or year < last:
        return totals
    ratio = totals[last] / totals[last - span]
    totals[year] = int(round(totals[last] * ratio ** ((year - last) / span)))
    return totals


# Rasters that define the STUDY AREA without being Random Forest predictors.
# A cell is in the study area only where each listed raster holds one of the
# listed classes. Flood susceptibility is not a predictor, but it still
# defines which cells the model covers: cells without a flood class are
# outside the study area, so the candidate pool and every count match the
# thesis.
STUDY_AREA_RASTERS = {"Flood_susceptibility": (1, 2, 3, 4, 5)}


def study_area_mask(raster_dir, shape):
    """True where every STUDY_AREA_RASTERS layer holds a listed class."""
    import rasterio
    mask = np.ones(shape, dtype=bool)
    for stem, classes in STUDY_AREA_RASTERS.items():
        with rasterio.open(Path(raster_dir) / f"{stem}.tif") as src:
            a = src.read(1).astype(np.float64)
            nodata = src.nodata
        if a.shape != tuple(shape):
            raise ValueError(f"{stem}: shape {a.shape} differs from the model grid {shape}")
        ok = np.isfinite(a)
        if nodata is not None and np.isfinite(nodata):
            ok &= (a != nodata)
        cls = np.rint(np.where(ok, a, 0)).astype(np.int64)
        mask &= ok & np.isin(cls, classes)
    return mask


# =============================================================================
# SECTION 2 - FIGURE EXPORT
# =============================================================================

FIGURE_DPI = 600
KEEP_FIGURE_TITLE = False      # captions carry the title in the manuscript

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,        # TrueType in the PDF: text stays editable
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": FIGURE_DPI,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.unicode_minus": False,
})


def writing_copy_dir(base):
    """Writing/Figures/<substep folder>/ for a figure saved under Results/."""
    try:
        rel = Path(base).resolve().relative_to(RESULTS_ROOT.resolve())
    except ValueError:
        return None
    return WRITING_FIGURES_ROOT / rel.parts[0]


def save_fig(fig, base, copy_to_writing=True):
    """Write a figure as 600-dpi PNG and vector PDF, then mirror both files.

    `base` is the path without extension, normally Results/<substep>/Figures/
    <name>. The figure is closed afterwards. Returns the two file names.
    """
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    if not KEEP_FIGURE_TITLE and getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    png, pdf = base.with_suffix(".png"), base.with_suffix(".pdf")
    fig.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if copy_to_writing:
        dest = writing_copy_dir(base)
        if dest is not None:
            dest.mkdir(parents=True, exist_ok=True)
            for f in (png, pdf):
                shutil.copy2(f, dest / f.name)
    return [png.name, pdf.name]
