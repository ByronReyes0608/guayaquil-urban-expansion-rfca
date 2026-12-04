"""
=============================================================================
SUBSTEP 8 - TRANSITION POTENTIAL (RANDOM FOREST)
Training and spatial validation, potential surface, temporal transfer
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
  Learns WHERE non-urban land is likely to become urban, from the expansion
  that actually happened between 2010 and 2020, applies that model to current
  (2025) conditions to produce the transition-potential surface the cellular
  automaton allocates onto, and then tests whether the model generalises to a
  period it never saw.

  Training, prediction and temporal validation share this one script, so the
  feature stack used for validation is assembled by exactly the same code as
  the one used for training.

EXECUTION ORDER
      conda activate thesis_geospatial
      python s7_driver_screening.py     # must run first (normalized drivers)
      python s8_RF_transition_potential.py  # this script
  Optional switches:
      --skip-temporal     skip the temporal transfer test
      --input / --norm / --output   override the default folders

INPUT DATASETS
  Results/S07_Driver_screening/Normalization/Rasters/<driver>_normalized.tif
        the normalized static predictors and the period-matched nighttime
        lights, produced by Substep 7.
  Data/Processed_Raster/
        distance_urban_<year>.tif     raw, period-matched
        Population_<year>.tif         raw, period-matched
        binary_urban_<year>.tif       baseline urban extent (a CONSTRAINT)
        Planning_restriction_areas.tif, Environmental_restriction_areas.tif
                                      hard constraints
        expansion_<t1>_<t2>.tif       the dependent variable

OUTPUTS   Results/S08_Transition_potential/
      Model/    rf_model.joblib  (fitted model + the exact feature order)
      Rasters/  transition_potential_<PREDICT_YEAR>.tif   0-1, NoData -9999
                temporal_agreement_<t1>_<t2>.tif          hit / miss / false alarm
      Tables/   cross-validation and classification metrics, Gini and
                permutation importance, temporal-transfer metrics
                (.xlsx + academic .docx + .csv)
      Figures/  ROC (spatial CV), confusion matrix, both importance plots,
                potential map, temporal ROC, agreement map (600 dpi png + pdf)
      Report/   text report + run log

PREDICTORS vs CONSTRAINTS - the distinction matters
  PREDICTORS  are the features the model learns from.
  CONSTRAINTS are hard masks removed from the candidate pool BEFORE the model
              is consulted: existing urban extent, planning restrictions and
              environmental restrictions. They are never predictors - a cell
              inside them cannot urbanise at all, which is not something to be
              learned from data.

TEMPORAL MATCHING - the defence against leakage
  Three predictors change over time and are matched to the period modelled, so
  the 2010->2020 model never sees information from after 2020:
        distance-to-urban   distance_urban_2010 / _2020 / _2025   (raw)
        nighttime lights    night_lights_2012 / _2020 / _2025     (normalized)
        population          Population_2010 / Population_2022      (raw)
  The remaining predictors are treated as quasi-static structural conditions.
  Distance-to-urban and population stay RAW on purpose: a tree split is
  scale-invariant, and the CA loop recomputes distance-to-urban in metres every
  simulated year, so raw units keep training and simulation consistent.

SPATIAL CROSS-VALIDATION
  Urban cells are spatially autocorrelated, so a random train/test split leaks
  neighbours across the fold boundary and reports an optimistic score. Folds
  are therefore built from BLOCK_SIZE_M blocks (StratifiedGroupKFold), forcing
  the model to generalise across space rather than interpolate within it.

VALIDATION AT TWO LEVELS
  ROC-AUC         threshold-free: how well the surface RANKS cells.
  Figure of Merit allocates the OBSERVED quantity of change to the highest
                  potential cells, then FoM = Hits / (Hits + Misses + False
                  alarms). Unlike overall accuracy it ignores the vast
                  correctly-unchanged background, which would otherwise make
                  any model look excellent in a mostly-static landscape.
  This validates the POTENTIAL SURFACE. Substep 9 separately validates the full
  CA-Markov simulation: a model can rank cells well and still simulate a bad
  map, so both levels are needed.

SOFTWARE
  Conda environment thesis_geospatial (environment.yml): Python 3.14
  with numpy, pandas, scikit-learn, joblib, rasterio, gdal, matplotlib,
  openpyxl and python-docx. Folders and figure export come from
  thesis_config.py.

REPRODUCIBILITY
  Every path, year, threshold and hyper-parameter is a named constant in the
  CONFIGURATION section. RANDOM_SEED fixes the sample draw, the CV shuffling,
  the forest and the permutation importance, so repeated runs reproduce
  identical models, tables and figures.
=============================================================================
"""

import argparse
import datetime as dt
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
# The parallel workers of cross-validation and permutation importance are new
# processes that do not inherit the filter above; they read this variable.
os.environ.setdefault("PYTHONWARNINGS", "ignore")


def _configure_gdal_env():
    """Point GDAL/PROJ at the active conda environment and quiet the
    'Cannot find gdalvrt.xsd (GDAL_DATA is not defined)' warning. Real errors
    still raise as Python exceptions."""
    prefixes = [p for p in (sys.prefix, os.environ.get("CONDA_PREFIX")) if p]
    for var, sub in (("GDAL_DATA", "gdal"), ("PROJ_DATA", "proj"), ("PROJ_LIB", "proj")):
        if os.environ.get(var):
            continue
        for prefix in prefixes:
            for cand in (os.path.join(prefix, "Library", "share", sub),
                         os.path.join(prefix, "share", sub)):
                if os.path.isdir(cand):
                    os.environ[var] = cand
                    break
            if os.environ.get(var):
                break
    try:
        from osgeo import gdal
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        gdal.UseExceptions()
    except Exception:
        pass


_configure_gdal_env()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_config import (RASTER_DIR, NORM_DIR, results_dir, study_area_mask,
                           save_fig as _export_fig)
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                     cross_val_score)

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

# Folders come from thesis_config.py (one definition for every substep).

OUTPUT_ROOT = results_dir(8)        # Results/S08_Transition_potential

# --- Temporal design -------------------------------------------------------
TRAIN_BASELINE_YEAR = 2010                   # predictors describe this year
TRAIN_EXPANSION     = "expansion_2010_2020"  # what became urban (the target)
VAL_BASELINE_YEAR   = 2020                   # unseen period, for transfer test
VAL_EXPANSION       = "expansion_2020_2025"
PREDICT_YEAR        = 2025                   # baseline of the delivered surface

# --- Predictors ------------------------------------------------------------
# Quasi-static drivers retained by the Substep 7 screen. Read from NORM_DIR as
# "<stem>_normalized.tif". ORDER IS LOAD-BEARING: the same order is rebuilt for
# validation and prediction, and a mismatch aborts the run.
STATIC_PREDICTORS = [
    "Distance_main_roads",
    "Distance_secondary_roads",
    "Distance_first_order_centrality",
    "Distance_major_urban_equipment",
    "Distance_populated_settlements",
    "Distance_planned_expansion",
    "Binary_planning_priority",
    "Distance_protected_areas",
    "DEM_elevation",
    "DEM_slope",
    # Flood_susceptibility is not a predictor: it is a scenario rule and an
    # exposure overlay. It still defines
    # the study area through thesis_config.STUDY_AREA_RASTERS.
]

# Period-matched dynamic drivers, keyed by the baseline year of the period.
DISTANCE_URBAN_BY_BASELINE = {2010: "distance_urban_2010",
                              2020: "distance_urban_2020",
                              2025: "distance_urban_2025"}      # RAW
NIGHTLIGHT_BY_BASELINE     = {2010: "night_lights_2012",         # nearest obs.
                              2020: "night_lights_2020",
                              2025: "night_lights_2025"}         # NORMALIZED
POPULATION_BY_BASELINE     = {2010: "Population_2010",
                              2020: "Population_2022",           # nearest census
                              2025: "Population_2022"}           # RAW

# Feature labels used in the model (stable across periods).
FEATURE_DISTANCE_URBAN = "Distance_urban"
FEATURE_NIGHTLIGHTS    = "Nighttime_lights"
FEATURE_POPULATION     = "Population"

# --- Constraints (hard masks, 1 = excluded from the candidate pool) ---------
URBAN_BASELINE_PREFIX   = "binary_urban"     # binary_urban_<year>.tif
CONSTRAINT_RESTRICTIONS = ["Planning_restriction_areas",
                           "Environmental_restriction_areas"]

# --- Sampling --------------------------------------------------------------
SAMPLE_RATIO  = 1.0        # negatives drawn per positive (1.0 = balanced 1:1)
MAX_POSITIVES = 50_000     # cap on positives; all are used when fewer exist
RANDOM_SEED   = 42         # fixes sampling, CV shuffling, forest, permutations

# --- Spatial block cross-validation ----------------------------------------
# The study area is tiled into square blocks of this size in map units (metres).
# Whole blocks stay together in a fold, so neighbouring cells cannot leak across
# the split. Larger blocks give a more conservative, more honest estimate.
BLOCK_SIZE_M = 5000
N_FOLDS      = 5

# --- Random Forest hyper-parameters ----------------------------------------
RF_PARAMS = dict(
    n_estimators=500,
    max_features="sqrt",
    min_samples_leaf=5,
    class_weight="balanced",
    oob_score=True,
    n_jobs=-1,
    random_state=RANDOM_SEED,
)
PERMUTATION_REPEATS = 20          # repeats for permutation importance
PERMUTATION_SCORING = "roc_auc"
MODEL_COMPRESS = 3                # joblib compression level for the saved model

# --- Raster conventions ----------------------------------------------------
SENTINEL_THRESHOLD = 1e15         # |v| >= this is an undeclared NoData sentinel
POTENTIAL_NODATA   = -9999.0      # NoData of the delivered potential surface

# Cells scored per prediction batch. Bounds peak memory when the fitted forest
# is applied to the multi-million-cell candidate pool; results are unaffected.
PREDICT_CHUNK_CELLS = 500_000

# --- Figure styling (kept identical across every thesis script) -------------
INK, MUTED, GRID = "#222222", "#6b7280", "#e5e7eb"
C_PRIMARY, C_SECOND, C_ACCENT = "#2b6cb0", "#2e8b57", "#d9691e"
C_HIT, C_MISS, C_FALSE = "#2e8b57", "#c0392b", "#e0a526"
SEQ_POTENTIAL = LinearSegmentedColormap.from_list(
    "pot", ["#f7f6f2", "#f3c88f", "#d9691e", "#8c2d12"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.8, "axes.titlesize": 12,
                     "axes.titleweight": "bold"})

# =============================================================================
# SECTION 2 - LOGGING AND EXPORT HELPERS
# =============================================================================

LOG_LINES = []


def out(text=""):
    """Print to the console and keep the line for the saved run log."""
    print(text)
    LOG_LINES.append(text)


def separator(char="=", width=72):
    out(char * width)


def section(title):
    separator()
    out(f"  {title}")
    separator()


def save_fig(fig, base):
    """600-dpi PNG and vector PDF in Results, mirrored to Writing/Figures.
    Delegates to thesis_config.save_fig so every substep exports alike."""
    return _export_fig(fig, base)


def fmt_cell(v, nd=3):
    """Blank for NA, 'inf' for infinities, thousands separators otherwise."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    if isinstance(v, float):
        if np.isinf(v):
            return "inf"
        return f"{v:,.{nd}f}" if abs(v) < 1000 else f"{v:,.1f}"
    return str(v)


def academic_rules(table, thick=12, thin=6):
    """Booktabs rules on a python-docx table: a thick rule at the top, a thin
    rule under the header, a thick rule at the bottom, and nothing else - the
    convention used by most journals."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def edge(tag, sz):
        e = OxmlElement(f"w:{tag}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        return e

    n = len(table.rows)
    for i, row in enumerate(table.rows):
        top = thick if i == 0 else None
        bottom = thick if i == n - 1 else (thin if i == 0 else None)
        if top is None and bottom is None:
            continue
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(old)
            b = OxmlElement("w:tcBorders")
            if top:
                b.append(edge("top", top))
            if bottom:
                b.append(edge("bottom", bottom))
            tcPr.append(b)


def write_docx(path, tables, landscape=True, font_pt=9):
    """Write a Word file of academic (booktabs) tables: [(caption, DataFrame)]."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt
    doc = Document()
    doc.styles["Normal"].font.size = Pt(font_pt)
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for caption, df in tables:
        doc.add_paragraph().add_run(caption).bold = True
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.autofit = True
        for j, c in enumerate(df.columns):
            cell = t.rows[0].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(c))
            r.bold = True
            r.font.size = Pt(font_pt - 1)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = ""
                cells[j].paragraphs[0].add_run(fmt_cell(v)).font.size = Pt(font_pt - 1)
        academic_rules(t)
        doc.add_paragraph()
    doc.save(path)


# =============================================================================
# SECTION 3 - DATA LOADING
# =============================================================================

def read_clean(path, as_int=False):
    """Read band 1 and mask every invalid cell to NaN.

    Invalid means: non-finite, equal to the declared NoData, an undeclared
    sentinel (|v| >= SENTINEL_THRESHOLD, e.g. the int64 minimum some exports
    carry), or negative. Substep 7 applied the identical rule, so the model sees
    exactly the cells the screen and the normalization saw.

    Returns float32 to keep the 14-layer stack within memory; the conversion is
    applied after masking, so the values are identical to a float64 pipeline.
    With as_int=True the layer is returned as an integer mask with NaN -> 0,
    which is what the binary constraint layers need.
    """
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float64)
        profile, nodata = src.profile, src.nodata

    mask = ~np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        mask |= (data == nodata)
    mask |= (np.abs(data) >= SENTINEL_THRESHOLD)
    mask |= (data < 0)
    data[mask] = np.nan

    if as_int:
        return np.where(np.isnan(data), 0, np.rint(data)).astype(np.int32), profile
    return data.astype(np.float32), profile


def find_norm(stem, norm_dir):
    """Locate a Substep 7 normalized predictor."""
    p = norm_dir / f"{stem}_normalized.tif"
    if not p.exists():
        raise FileNotFoundError(
            f"Normalized predictor not found: {p}\n"
            f"      Run s7_driver_screening.py first.")
    return p


def find_raw(stem, raster_dir):
    """Locate a raw raster in the processed-raster folder."""
    for ext in (".tif", ".tiff"):
        p = raster_dir / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Raster not found in {raster_dir}: {stem}")


def build_predictor_stack(baseline_year, raster_dir, norm_dir, verbose=True):
    """Assemble the feature stack for one baseline year.

    The order is fixed: the static normalized predictors, then the three
    period-matched drivers. Every caller (training, prediction, validation)
    goes through this one function, so the order can never diverge.

    Returns (feature_names, stack[n_features, rows, cols], profile, valid_mask)
    where valid_mask is True only where EVERY feature is finite.
    """
    # Build the ordered list of (label, file) before reading anything, so the
    # stack can be preallocated and each layer released as soon as it is copied
    # in. Stacking a list of 14 full-grid arrays would hold two full copies at
    # once (~1.3 GB here); preallocating halves the peak without changing a
    # single value.
    du_stem = DISTANCE_URBAN_BY_BASELINE[baseline_year]
    nl_stem = NIGHTLIGHT_BY_BASELINE[baseline_year]
    pop_stem = POPULATION_BY_BASELINE[baseline_year]
    plan = [(stem, find_norm(stem, norm_dir)) for stem in STATIC_PREDICTORS]
    plan += [
        # period-matched distance-to-urban (RAW - the RF is scale-invariant and
        # the CA recomputes this layer in metres every simulated year)
        (FEATURE_DISTANCE_URBAN, find_raw(du_stem, raster_dir)),
        # period-matched nighttime lights (NORMALIZED by Substep 7)
        (FEATURE_NIGHTLIGHTS, find_norm(nl_stem, norm_dir)),
        # period-matched population (RAW)
        (FEATURE_POPULATION, find_raw(pop_stem, raster_dir)),
    ]

    feature_names = [label for label, _ in plan]
    stack = None
    ref_profile = ref_shape = None
    for i, (label, path) in enumerate(plan):
        data, profile = read_clean(path)
        if stack is None:
            ref_profile, ref_shape = profile, data.shape
            stack = np.empty((len(plan),) + ref_shape, dtype=np.float32)
        elif data.shape != ref_shape:
            raise ValueError(f"Shape mismatch: {label} {data.shape} vs {ref_shape}")
        stack[i] = data
        del data

    if verbose:
        out(f"  Period-matched for baseline {baseline_year}: "
            f"{du_stem} | {nl_stem} | {pop_stem}")

    # Valid only where EVERY feature is finite. Accumulated layer by layer to
    # avoid materialising a full-stack boolean array.
    valid_mask = np.ones(ref_shape, dtype=bool)
    for i in range(stack.shape[0]):
        valid_mask &= np.isfinite(stack[i])
    # Study-area layers that are not predictors (flood susceptibility).
    valid_mask &= study_area_mask(raster_dir, ref_shape)
    return feature_names, stack, ref_profile, valid_mask


def build_constraint_mask(baseline_year, raster_dir):
    """True where a cell CANNOT become newly urban.

    Three hard constraints: it is already urban at the baseline, it falls in a
    planning restriction, or it falls in an environmental restriction. These
    are masks, never predictors - the model is only ever asked about land that
    is actually available.
    """
    urban, _ = read_clean(
        find_raw(f"{URBAN_BASELINE_PREFIX}_{baseline_year}", raster_dir), as_int=True)
    excluded = (urban == 1)
    for stem in CONSTRAINT_RESTRICTIONS:
        r, _ = read_clean(find_raw(stem, raster_dir), as_int=True)
        excluded |= (r == 1)
    return excluded


def build_target(expansion_stem, raster_dir):
    """The dependent variable: 1 where a cell became urban during the period."""
    exp, _ = read_clean(find_raw(expansion_stem, raster_dir), as_int=True)
    return (exp == 1).astype(np.int8)


# =============================================================================
# SECTION 4 - SAMPLING AND SPATIAL BLOCKS
# =============================================================================

def compute_block_groups(flat_idx, n_cols, block_size_px):
    """Map each sampled cell to a square spatial block ID.

    Cells sharing a block share a group, so StratifiedGroupKFold keeps them on
    the same side of every split and neighbouring cells cannot leak between
    train and test.
    """
    rows = flat_idx // n_cols
    cols = flat_idx % n_cols
    block_row = rows // block_size_px
    block_col = cols // block_size_px
    n_block_cols = (n_cols // block_size_px) + 1
    return (block_row * n_block_cols + block_col).astype(np.int64)


def draw_balanced_sample(pos_mask, neg_mask, rng):
    """Draw a class-balanced sample of cells.

    Expansion is rare, so an unbalanced sample would let the forest score well
    by predicting "no change" everywhere. Positives are capped at
    MAX_POSITIVES and an equal number (SAMPLE_RATIO) of negatives is drawn.
    """
    pos_idx = np.flatnonzero(pos_mask.ravel())
    neg_idx = np.flatnonzero(neg_mask.ravel())
    if len(pos_idx) > MAX_POSITIVES:
        pos_idx = rng.choice(pos_idx, MAX_POSITIVES, replace=False)
    n_neg = min(len(neg_idx), int(len(pos_idx) * SAMPLE_RATIO))
    neg_idx = rng.choice(neg_idx, n_neg, replace=False)
    sample_idx = np.concatenate([pos_idx, neg_idx])
    y = np.concatenate([np.ones(len(pos_idx), np.int8),
                        np.zeros(len(neg_idx), np.int8)])
    return sample_idx, y, len(pos_idx), len(neg_idx)


def predict_candidates(rf, stack, cand_idx, chunk=PREDICT_CHUNK_CELLS):
    """Score candidate cells with the fitted forest, in bounded chunks.

    The candidate pool runs to several million cells. Materialising the whole
    feature matrix at once - and letting the forest parallelise across it - is
    what exhausts memory on a modest machine. Chunking changes nothing
    numerically (the forest is deterministic and every cell is scored
    independently); it only bounds the peak allocation.
    """
    flat = stack.reshape(stack.shape[0], -1)
    proba = np.empty(len(cand_idx), dtype=np.float32)
    for start in range(0, len(cand_idx), chunk):
        sl = cand_idx[start:start + chunk]
        proba[start:start + len(sl)] = rf.predict_proba(flat[:, sl].T)[:, 1]
    return proba


def figure_of_merit(proba, actual):
    """Quantity-matched Figure of Merit (Pontius et al.).

    The OBSERVED number of changed cells is allocated to the highest-potential
    cells, so the model is judged on WHERE it puts change, not on how much.
    FoM = Hits / (Hits + Misses + False alarms); the correctly-unchanged
    background is excluded, which overall accuracy would otherwise dominate.
    """
    n_obs = int(actual.sum())
    order = np.argsort(proba)[::-1]
    pred_change = np.zeros(len(proba), dtype=bool)
    pred_change[order[:n_obs]] = True
    hits = int(np.sum(pred_change & actual))
    misses = int(np.sum(~pred_change & actual))
    false_alarms = int(np.sum(pred_change & ~actual))
    fom = 100.0 * hits / (hits + misses + false_alarms)
    hit_rate = 100.0 * hits / n_obs if n_obs else np.nan
    return dict(n_obs=n_obs, pred_change=pred_change, hits=hits, misses=misses,
                false_alarms=false_alarms, fom=fom, hit_rate=hit_rate)


# =============================================================================
# SECTION 5 - TRAINING AND SPATIAL VALIDATION
# =============================================================================

def train_and_validate(raster_dir, norm_dir):
    """Assemble training data, fit the forest, and score it with spatial CV."""
    section("TRAINING DATA AND SPATIAL CROSS-VALIDATION")
    out(f"  Training period: {TRAIN_BASELINE_YEAR} -> target {TRAIN_EXPANSION}")

    feat_names, stack, ref_profile, valid_mask = build_predictor_stack(
        TRAIN_BASELINE_YEAR, raster_dir, norm_dir)
    out(f"  Predictors ({len(feat_names)}): {', '.join(feat_names)}")

    excluded = build_constraint_mask(TRAIN_BASELINE_YEAR, raster_dir)
    target = build_target(TRAIN_EXPANSION, raster_dir)

    eligible = valid_mask & (~excluded)
    out(f"  Valid-predictor cells   : {int(valid_mask.sum()):,}")
    out(f"  Excluded by constraints : {int(excluded.sum()):,}")
    out(f"  Eligible candidate cells: {int(eligible.sum()):,}")

    pos_mask = eligible & (target == 1)
    neg_mask = eligible & (target == 0)
    n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())
    if n_pos == 0:
        sys.exit("  X  No positive samples - check the expansion layer and masks.")
    out(f"  Positives (expanded)    : {n_pos:,}")
    out(f"  Negatives (no change)   : {n_neg:,}")
    out(f"  Class imbalance         : 1 : {n_neg / n_pos:.1f}")

    # ---- balanced sample -------------------------------------------------
    rng = np.random.default_rng(RANDOM_SEED)
    sample_idx, y, n_pos_s, n_neg_s = draw_balanced_sample(pos_mask, neg_mask, rng)
    X = stack.reshape(len(feat_names), -1)[:, sample_idx].T
    out(f"  Sampled: {n_pos_s:,} positives + {n_neg_s:,} negatives = {len(y):,}")

    # ---- spatial blocks ---------------------------------------------------
    n_cols = stack.shape[2]
    pixel_res = abs(ref_profile["transform"].a)
    block_px = max(1, int(round(BLOCK_SIZE_M / pixel_res)))
    groups = compute_block_groups(sample_idx, n_cols, block_px)
    n_blocks = len(np.unique(groups))
    out(f"  Spatial blocks: {BLOCK_SIZE_M} m ({block_px} px) -> {n_blocks} blocks")
    if n_blocks < N_FOLDS * 2:
        out(f"  !  Only {n_blocks} blocks for {N_FOLDS}-fold CV - consider a "
            f"smaller BLOCK_SIZE_M.")

    del stack  # the full grid is no longer needed; prediction reloads it

    # ---- spatial CV + final fit ------------------------------------------
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                random_state=RANDOM_SEED)
    rf = RandomForestClassifier(**RF_PARAMS)

    cv_auc = cross_val_score(rf, X, y, cv=sgkf, groups=groups,
                             scoring="roc_auc", n_jobs=-1)
    out(f"  {N_FOLDS}-fold spatial CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

    # Out-of-fold probability for every sample: each cell is scored by a model
    # that never saw its spatial block, giving full-coverage honest metrics.
    proba_oof = cross_val_predict(rf, X, y, cv=sgkf, groups=groups,
                                  method="predict_proba", n_jobs=-1)[:, 1]

    rf.fit(X, y)   # final model on all sampled data (importance + prediction)
    out(f"  Final forest: {RF_PARAMS['n_estimators']} trees | "
        f"OOB score {rf.oob_score_:.4f}")

    return dict(rf=rf, X=X, y=y, feat_names=feat_names, cv_auc=cv_auc,
                proba_oof=proba_oof, n_pos=n_pos, n_neg=n_neg,
                n_pos_s=n_pos_s, n_neg_s=n_neg_s, n_blocks=n_blocks,
                block_px=block_px, eligible=int(eligible.sum()))


def evaluate_out_of_fold(y, proba_oof):
    """Score the pooled out-of-fold predictions at Youden's optimal threshold.

    A fixed 0.5 cut-off is arbitrary for a ranking surface; Youden's J
    (max TPR - FPR) picks the operating point that best separates the classes.
    """
    fpr, tpr, thr = roc_curve(y, proba_oof)
    auc = roc_auc_score(y, proba_oof)
    best_i = int(np.argmax(tpr - fpr))
    best_thr = float(thr[best_i])
    y_pred = (proba_oof >= best_thr).astype(np.int8)
    return dict(fpr=fpr, tpr=tpr, auc=auc, best_i=best_i, best_thr=best_thr,
                y_pred=y_pred,
                accuracy=accuracy_score(y, y_pred),
                precision=precision_score(y, y_pred),
                recall=recall_score(y, y_pred),
                f1=f1_score(y, y_pred),
                cm=confusion_matrix(y, y_pred),
                report=classification_report(y, y_pred,
                                             target_names=["No change", "Expanded"]))


def compute_importances(rf, X, y, feat_names):
    """Gini importance plus permutation importance.

    Gini importance is biased towards high-cardinality continuous predictors,
    so permutation importance (the drop in ROC-AUC when a predictor is
    shuffled) is reported alongside it as the more trustworthy ranking.
    """
    gini = pd.DataFrame({"Driver": feat_names,
                         "Gini importance": rf.feature_importances_}) \
        .sort_values("Gini importance", ascending=False).reset_index(drop=True)

    perm = permutation_importance(rf, X, y, n_repeats=PERMUTATION_REPEATS,
                                  random_state=RANDOM_SEED,
                                  scoring=PERMUTATION_SCORING, n_jobs=-1)
    perm_df = pd.DataFrame({"Driver": feat_names,
                            "Permutation importance": perm.importances_mean,
                            "SD": perm.importances_std}) \
        .sort_values("Permutation importance", ascending=False).reset_index(drop=True)
    return gini, perm_df


# =============================================================================
# SECTION 6 - TRANSITION POTENTIAL SURFACE
# =============================================================================

def build_potential_surface(rf, feat_names, raster_dir, norm_dir, out_rasters):
    """Apply the fitted model to PREDICT_YEAR conditions.

    Output encoding:
        candidate cells      -> RF probability (0-1)
        constrained in-study -> 0    (known, but no transition potential)
        outside the canton   -> NoData
    """
    section(f"TRANSITION POTENTIAL SURFACE ({PREDICT_YEAR})")
    names_p, stack_p, profile_p, valid_p = build_predictor_stack(
        PREDICT_YEAR, raster_dir, norm_dir)
    if names_p != feat_names:
        sys.exit(f"  X  Feature order mismatch at prediction time.\n"
                 f"      trained: {feat_names}\n      now    : {names_p}")

    excluded_p = build_constraint_mask(PREDICT_YEAR, raster_dir)
    candidate = valid_p & (~excluded_p)
    cand_idx = np.flatnonzero(candidate.ravel())
    out(f"  Candidate cells at {PREDICT_YEAR}: {len(cand_idx):,}")

    proba = predict_candidates(rf, stack_p, cand_idx)
    del stack_p

    potential = np.full(valid_p.shape, POTENTIAL_NODATA, dtype=np.float32)
    potential[valid_p | excluded_p] = 0.0          # every cell we know about
    potential.ravel()[cand_idx] = proba

    prof = profile_p.copy()
    prof.update(dtype="float32", count=1, nodata=POTENTIAL_NODATA, compress="lzw")
    path = out_rasters / f"transition_potential_{PREDICT_YEAR}.tif"
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(potential, 1)
    out(f"  Saved: {path.name}  "
        f"(mean potential over candidates = {proba.mean():.3f})")
    return potential, proba


# =============================================================================
# SECTION 7 - TEMPORAL TRANSFER VALIDATION
# =============================================================================

def temporal_transfer(rf, feat_names, raster_dir, norm_dir, out_rasters):
    """Apply the 2010->2020 model to the unseen VAL period and score it."""
    section(f"TEMPORAL TRANSFER VALIDATION "
            f"({VAL_BASELINE_YEAR} -> {VAL_EXPANSION.split('_')[-1]})")

    names_v, stack_v, profile_v, valid_v = build_predictor_stack(
        VAL_BASELINE_YEAR, raster_dir, norm_dir)
    if names_v != feat_names:
        sys.exit("  X  Feature order mismatch between training and validation.")
    out("  Feature order matches the trained model")

    excluded_v = build_constraint_mask(VAL_BASELINE_YEAR, raster_dir)
    target_v = build_target(VAL_EXPANSION, raster_dir)
    candidate = valid_v & (~excluded_v)
    cand_idx = np.flatnonzero(candidate.ravel())

    proba = predict_candidates(rf, stack_v, cand_idx)
    del stack_v

    actual = (target_v.ravel()[cand_idx] == 1)
    if int(actual.sum()) == 0:
        sys.exit("  X  No observed expansion among candidates - check the layers.")

    auc = roc_auc_score(actual.astype(int), proba)
    fom = figure_of_merit(proba, actual)
    fpr, tpr, _ = roc_curve(actual.astype(int), proba)

    out(f"  Candidate cells      : {len(cand_idx):,}")
    out(f"  Observed new urban   : {fom['n_obs']:,}")
    out(f"  Temporal ROC-AUC     : {auc:.4f}")
    out(f"  Hits / Misses / False: {fom['hits']:,} / {fom['misses']:,} / "
        f"{fom['false_alarms']:,}")
    out(f"  Hit rate             : {fom['hit_rate']:.1f}%")
    out(f"  Figure of Merit      : {fom['fom']:.1f}%")

    # Agreement map: 1 hit, 2 miss, 3 false alarm, 0 background
    agree = np.zeros(candidate.size, dtype=np.int32)
    pc = fom["pred_change"]
    agree[cand_idx[pc & actual]] = 1
    agree[cand_idx[~pc & actual]] = 2
    agree[cand_idx[pc & ~actual]] = 3
    agree = agree.reshape(candidate.shape)

    prof = profile_v.copy()
    prof.update(dtype="int32", count=1, nodata=0, compress="lzw")
    tag = f"{VAL_BASELINE_YEAR}_{VAL_EXPANSION.split('_')[-1]}"
    with rasterio.open(out_rasters / f"temporal_agreement_{tag}.tif", "w", **prof) as dst:
        dst.write(agree, 1)

    return dict(auc=auc, fpr=fpr, tpr=tpr, agree=agree,
                n_cand=len(cand_idx), tag=tag, **
                {k: v for k, v in fom.items() if k != "pred_change"})


# =============================================================================
# SECTION 8 - FIGURES
# =============================================================================

def fig_roc_spatial(ev, base):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(ev["fpr"], ev["tpr"], lw=2, color=C_PRIMARY,
            label=f"Spatial out-of-fold (AUC = {ev['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="Random")
    ax.scatter([ev["fpr"][ev["best_i"]]], [ev["tpr"][ev["best_i"]]], s=45,
               color=C_ACCENT, zorder=5,
               label=f"Youden threshold = {ev['best_thr']:.2f}")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC - Random Forest transition model (spatial CV)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return save_fig(fig, base)


def fig_confusion(ev, base):
    cm = ev["cm"]
    pct = cm / cm.sum() * 100
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(pct, cmap=SEQ_POTENTIAL, vmin=0, vmax=max(60, pct.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.1f}%", ha="center", va="center",
                    fontsize=10, color="white" if pct[i, j] > 35 else INK)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No change", "Expanded"]); ax.set_yticklabels(["No change", "Expanded"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Observed")
    ax.set_title(f"Confusion matrix - spatial out-of-fold\n(threshold = {ev['best_thr']:.2f})",
                 loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return save_fig(fig, base)


def fig_importance(gini, perm, base):
    """Gini and permutation importance side by side, sharing the driver order."""
    order = perm["Driver"].tolist()
    g = gini.set_index("Driver").loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, max(4.2, 0.42 * len(order) + 1.4)),
                             sharey=True, gridspec_kw={"wspace": 0.08})
    ys = np.arange(len(order))[::-1]
    axes[0].barh(ys, perm["Permutation importance"], height=0.62, color=C_PRIMARY,
                 xerr=perm["SD"], error_kw=dict(ecolor=MUTED, lw=0.8))
    axes[0].set_title("Permutation importance (drop in ROC-AUC)", fontsize=10.5, loc="left")
    axes[1].barh(ys, g["Gini importance"], height=0.62, color=C_SECOND)
    axes[1].set_title("Gini importance", fontsize=10.5, loc="left")
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(ys); axes[0].set_yticklabels(order, fontsize=9)
    fig.suptitle("Driver importance in the transition model", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    return save_fig(fig, base)


def fig_potential(potential, base):
    disp = potential.copy()
    disp[disp == POTENTIAL_NODATA] = np.nan
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    im = ax.imshow(disp, cmap=SEQ_POTENTIAL, vmin=0, vmax=1, interpolation="nearest")
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Transition potential (0-1)", fontsize=9)
    ax.set_title(f"Urban transition potential, {PREDICT_YEAR}\n"
                 "Random Forest, hard constraints applied", loc="left", fontsize=11.5)
    ax.axis("off")
    return save_fig(fig, base)


def fig_temporal(tv, base):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.plot(tv["fpr"], tv["tpr"], lw=2, color=C_PRIMARY,
            label=f"Temporal transfer (AUC = {tv['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="Random")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"Temporal transfer ROC ({tv['tag'].replace('_', '-')})",
                 loc="left", fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    disp = tv["agree"].astype(float)
    disp[disp == 0] = np.nan
    ax.imshow(disp, cmap=ListedColormap([C_HIT, C_MISS, C_FALSE]),
              vmin=1, vmax=3, interpolation="nearest")
    ax.set_title(f"Allocation agreement (FoM = {tv['fom']:.1f}%)", loc="left", fontsize=11)
    ax.axis("off")
    ax.legend(handles=[Patch(facecolor=C_HIT, label=f"Hit ({tv['hits']:,})"),
                       Patch(facecolor=C_MISS, label=f"Miss ({tv['misses']:,})"),
                       Patch(facecolor=C_FALSE, label=f"False alarm ({tv['false_alarms']:,})")],
              loc="lower center", ncol=3, frameon=False, fontsize=8.5,
              bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Temporal transfer validation of the transition model",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    return save_fig(fig, base)


# =============================================================================
# SECTION 9 - ENTRY POINT
# =============================================================================

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Substep 8 - Random Forest transition potential: training and "
                    "spatial validation, potential surface, temporal transfer.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR,
                    help="folder with the raw processed rasters")
    ap.add_argument("--norm", type=Path, default=NORM_DIR,
                    help="folder with the Substep 7 normalized drivers")
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT,
                    help="where this script writes its Results tree")
    ap.add_argument("--skip-temporal", action="store_true",
                    help="skip the temporal transfer test")
    args = ap.parse_args()

    separator("*")
    out("  SUBSTEP 8 - TRANSITION POTENTIAL (RANDOM FOREST)")
    out("  Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador")
    separator("*")

    M, Rr, T, F, Rp = (args.output / d for d in
                       ("Model", "Rasters", "Tables", "Figures", "Report"))
    for d in (M, Rr, T, F, Rp):
        d.mkdir(parents=True, exist_ok=True)

    # ---- training and spatial validation -----------------------------------
    fit = train_and_validate(args.input, args.norm)
    rf, feat_names = fit["rf"], fit["feat_names"]

    ev = evaluate_out_of_fold(fit["y"], fit["proba_oof"])
    out(f"  Pooled out-of-fold ROC-AUC: {ev['auc']:.4f}")
    out(f"  Youden threshold: {ev['best_thr']:.3f} | accuracy {ev['accuracy']:.4f} | "
        f"precision {ev['precision']:.4f} | recall {ev['recall']:.4f} | "
        f"F1 {ev['f1']:.4f}")

    out("\n  Computing permutation importance "
        f"({PERMUTATION_REPEATS} repeats)...")
    gini, perm = compute_importances(rf, fit["X"], fit["y"], feat_names)
    out(perm.round(4).to_string(index=False))

    # compress=3 keeps the archive small enough to live in a supplementary
    # repository; joblib.load restores an identical estimator.
    joblib.dump({"model": rf, "features": feat_names},
                M / "rf_model.joblib", compress=MODEL_COMPRESS)
    size_mb = (M / "rf_model.joblib").stat().st_size / 1e6
    out(f"\n  Saved model: rf_model.joblib ({size_mb:.1f} MB)")

    # ---- transition potential surface --------------------------------------
    potential, proba_pred = build_potential_surface(
        rf, feat_names, args.input, args.norm, Rr)

    # ---- temporal transfer validation --------------------------------------
    tv = None
    if not args.skip_temporal:
        tv = temporal_transfer(rf, feat_names, args.input, args.norm, Rr)

    # ---- Tables ----------------------------------------------------------
    section("EXPORT - TABLES AND FIGURES")
    cv_tbl = pd.DataFrame({
        "Fold": [f"Fold {i + 1}" for i in range(len(fit["cv_auc"]))] + ["Mean", "SD"],
        "Spatial CV ROC-AUC": [round(float(a), 4) for a in fit["cv_auc"]]
                              + [round(float(fit["cv_auc"].mean()), 4),
                                 round(float(fit["cv_auc"].std()), 4)],
    })
    metrics_tbl = pd.DataFrame([
        ("Eligible candidate cells (training)", f"{fit['eligible']:,}"),
        ("Observed expansion cells", f"{fit['n_pos']:,}"),
        ("Sampled positives / negatives", f"{fit['n_pos_s']:,} / {fit['n_neg_s']:,}"),
        ("Predictors", len(feat_names)),
        ("Spatial block size (m)", BLOCK_SIZE_M),
        ("Spatial blocks with samples", fit["n_blocks"]),
        ("Cross-validation folds", N_FOLDS),
        ("Trees", RF_PARAMS["n_estimators"]),
        ("OOB score", round(rf.oob_score_, 4)),
        (f"{N_FOLDS}-fold spatial CV ROC-AUC",
         f"{fit['cv_auc'].mean():.4f} +/- {fit['cv_auc'].std():.4f}"),
        ("Pooled out-of-fold ROC-AUC", round(ev["auc"], 4)),
        ("Youden optimal threshold", round(ev["best_thr"], 3)),
        ("Accuracy", round(ev["accuracy"], 4)),
        ("Precision", round(ev["precision"], 4)),
        ("Recall", round(ev["recall"], 4)),
        ("F1 score", round(ev["f1"], 4)),
        ("Random seed", RANDOM_SEED),
    ], columns=["Item", "Value"])

    imp_tbl = perm.merge(gini, on="Driver")
    tables_xlsx = {"Model_metrics": metrics_tbl, "Spatial_CV": cv_tbl,
                   "Importance": imp_tbl}
    docx_tables = [
        ("Table 8.1. Random Forest transition model - configuration and "
         "spatial cross-validation metrics.", metrics_tbl),
        ("Table 8.2. Spatial block cross-validation, per fold.", cv_tbl),
        ("Table 8.3. Driver importance (permutation and Gini).", imp_tbl.round(4)),
    ]

    if tv is not None:
        temporal_tbl = pd.DataFrame([
            ("Validation period", tv["tag"].replace("_", " -> ")),
            ("Candidate cells", f"{tv['n_cand']:,}"),
            ("Observed new-urban cells", f"{tv['n_obs']:,}"),
            ("Temporal-transfer ROC-AUC", round(tv["auc"], 4)),
            ("Hits", f"{tv['hits']:,}"),
            ("Misses", f"{tv['misses']:,}"),
            ("False alarms", f"{tv['false_alarms']:,}"),
            ("Hit rate (%)", round(tv["hit_rate"], 1)),
            ("Figure of Merit (%)", round(tv["fom"], 1)),
        ], columns=["Item", "Value"])
        tables_xlsx["Temporal_transfer"] = temporal_tbl
        docx_tables.append(
            ("Table 8.4. Temporal transfer validation of the transition model.",
             temporal_tbl))

    with pd.ExcelWriter(T / "Transition_potential_Tables.xlsx", engine="openpyxl") as xw:
        for name, df in tables_xlsx.items():
            df.to_excel(xw, sheet_name=name, index=False)
    for i, (name, df) in enumerate(tables_xlsx.items(), start=1):
        df.to_csv(T / f"Table8_{i}_{name}.csv", index=False)
    write_docx(T / "Transition_potential_Tables.docx", docx_tables)
    out(f"  Saved tables -> {T}")

    # ---- Figures ---------------------------------------------------------
    figs = []
    figs += fig_roc_spatial(ev, F / "Fig8_1_roc_spatial_cv")
    figs += fig_confusion(ev, F / "Fig8_2_confusion_matrix")
    figs += fig_importance(gini, perm, F / "Fig8_3_driver_importance")
    figs += fig_potential(potential, F / f"Fig8_4_transition_potential_{PREDICT_YEAR}")
    if tv is not None:
        figs += fig_temporal(tv, F / "Fig8_5_temporal_transfer")
    out(f"  Saved figures -> {', '.join(figs)}")

    # ---- Report ----------------------------------------------------------
    lines = ["SUBSTEP 8 - TRANSITION POTENTIAL (RANDOM FOREST) - REPORT", "=" * 64,
             f"Run: {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Training   : {TRAIN_BASELINE_YEAR} -> {TRAIN_EXPANSION}",
             f"Prediction : {PREDICT_YEAR}",
             f"Predictors ({len(feat_names)}): {', '.join(feat_names)}",
             f"Constraints: {URBAN_BASELINE_PREFIX}_<year>, "
             f"{', '.join(CONSTRAINT_RESTRICTIONS)}",
             f"Random seed: {RANDOM_SEED}", "",
             f"OOB score                      : {rf.oob_score_:.4f}",
             f"{N_FOLDS}-fold spatial CV ROC-AUC      : "
             f"{fit['cv_auc'].mean():.4f} +/- {fit['cv_auc'].std():.4f}",
             f"Pooled out-of-fold ROC-AUC     : {ev['auc']:.4f}",
             f"Youden threshold               : {ev['best_thr']:.3f}",
             f"Accuracy / Precision / Recall / F1 : "
             f"{ev['accuracy']:.4f} / {ev['precision']:.4f} / "
             f"{ev['recall']:.4f} / {ev['f1']:.4f}", "",
             "Permutation importance (descending):"]
    lines += [f"  {r['Driver']:<34} {r['Permutation importance']:.4f}"
              for _, r in perm.iterrows()]
    if tv is not None:
        lines += ["", f"Temporal transfer ({tv['tag'].replace('_', ' -> ')}):",
                  f"  ROC-AUC         : {tv['auc']:.4f}",
                  f"  Hits/Misses/FA  : {tv['hits']:,} / {tv['misses']:,} / "
                  f"{tv['false_alarms']:,}",
                  f"  Hit rate        : {tv['hit_rate']:.1f}%",
                  f"  Figure of Merit : {tv['fom']:.1f}%", "",
                  "INTERPRETATION:",
                  "  An AUC that holds near the spatial-CV value indicates the model",
                  "  transfers across time. Urban-expansion FoM is typically 15-35%",
                  "  in the literature (Pontius et al.); values in that range indicate",
                  "  a usable allocation model."]
    lines += ["", "NEXT: Substep 9 - CA-Markov calibration and simulation validation,",
              f"  using Rasters/transition_potential_{PREDICT_YEAR}.tif."]
    (Rp / "transition_potential_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (Rp / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    out(f"  Saved report -> {Rp / 'transition_potential_report.txt'}")

    separator()
    out("  SUBSTEP 8 COMPLETE.")
    separator()


if __name__ == "__main__":
    main()
