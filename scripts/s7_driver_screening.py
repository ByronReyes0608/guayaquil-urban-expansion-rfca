"""
=============================================================================
SUBSTEP 7 - DRIVER SCREENING
Multicollinearity screening (A) and normalization to 0-1 suitability (B)
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
  Decides which candidate drivers enter the urban-expansion model, and puts the
  survivors on one comparable scale with an explicit direction. Two drivers that
  carry the same spatial information inflate each other's apparent importance
  and make the Random Forest's variable ranking unreadable, so redundancy is
  removed BEFORE anything is trained (Phase A). What survives is then rescaled
  to 0-1, where 1 always means "more suitable for urban development" (Phase B).

EXECUTION ORDER (one command runs both phases end to end)
      conda activate thesis_geospatial
      python s7_driver_screening.py
  Optional switches (not extra runs):
      --list-only        print the candidate selection and stop (dry run)
      --input  <folder>  read rasters from somewhere else
      --screen-output <folder>  write the Phase A results somewhere else
      --norm-output <folder>    write the Phase B results somewhere else
      --skip-screening   reuse an existing Phase A hand-off and run Phase B only

INPUT DATASETS
  Data/Processed_Raster/*.tif   every candidate driver raster, all sharing the
                                reference grid (EPSG:32717, 30 m, 4063 x 2792).
                                Families that differ only by year are collapsed
                                to the latest year; two-year names (expansion_*)
                                are the dependent variable and never drivers.

OUTPUTS
  Results/S07_Driver_screening/Screening/    Phase A
      Tables/   candidate inventory, descriptive stats, flagged pairs, VIF and
                decision table, pruning log, full r / rho matrices
                (.xlsx workbook + academic .docx + one .csv each)
      Figures/  correlation heatmap, VIF before/after, clustering dendrogram,
                Spearman appendix  (600 dpi .png + vector .pdf)
      Report/   text report incl. a draft methods paragraph, and the run log
      Handoff/  retained_drivers.json / .csv  -> consumed by Phase B and Substep 8
  Results/S07_Driver_screening/Normalization/        Phase B
      Rasters/  <driver>_normalized.tif   float32, 0-1, NoData -9999
      Previews/ per-driver preview .png
      Figures/  normalized_drivers_overview (.png + .pdf)
      Tables/   normalization summary (.xlsx + academic .docx + .csv)
      Report/   text report + run log

METHOD - PHASE A (screening)
  1. Consistency check - CRS, pixel size, shape and grid origin must be
     identical; otherwise the run STOPS (misaligned cells give meaningless r).
  2. Valid cells = finite, not NoData, not an undeclared sentinel (|v| >= 1e15)
     and not negative. Phase A and Phase B apply the same rule, so both see
     exactly the same cells. Only cells valid in EVERY raster are used.
  3. SAMPLE_SIZE cells sampled at random under RANDOM_SEED, the same cells for
     every driver, so the matrix is computable on an 11.3-million-cell grid.
  4. Pearson r decides (|r| > CORR_THRESHOLD = redundant); Spearman rho is
     reported as a robustness check because distance surfaces are heavily skewed.
  5. VIF per driver from the diagonal of the INVERSE correlation matrix, i.e.
     the VIF of a regression WITH an intercept. A pivoted QR first isolates the
     largest linearly independent column set, so perfect collinearity is
     reported as infinite instead of making every VIF undefined. Nominal
     rasters are expanded to class indicators and scored with the generalized
     VIF (Fox & Monette 1992) on the ordinary VIF scale.
  6. Transparent pruning PROPOSAL: repeatedly take the most correlated flagged
     pair and drop the member with the higher mean |r| to the rest, then drop
     any driver still at VIF >= VIF_THRESHOLD_HIGH. FORCE_KEEP / FORCE_DROP
     impose interpretability decisions. The final choice remains the author's.

METHOD - PHASE B (normalization)
  Direction is a modelling decision, declared per driver in DRIVER_RULES, not
  something the data can decide:
      inverse         near / low value  = suitable  -> 1 near, 0 far
      direct          far / high value  = suitable  -> 1 far,  0 near
      binary          already 0/1, passed through   (1 = suitable)
      binary_inverse  already 0/1, flipped          (1 = restricted -> 0)
      categorical     explicit class-to-score map (see CLASS_MAPS)
  Drivers listed in RAW_DRIVERS are reported but NOT rescaled: a tree split is
  scale-invariant and the CA loop recomputes distance-to-urban in metres every
  simulated year, so feeding them raw is what keeps training and simulation
  consistent. Period-matched historical years listed in PERIOD_MATCHED_EXTRA
  are normalized as well, because Substep 8 needs the matching earlier year of a
  dynamic driver to avoid temporal leakage. The years of a dynamic driver share
  one scale (SHARED_SCALE_GROUPS), so a value means the same thing in training
  and in prediction.

DESIGN NOTES
  * Flood susceptibility is not a candidate predictor (ASSESSMENT_PATTERNS);
    it is a scenario rule, an exposure overlay and a study-area layer.
  * Night-time lights 2012, 2020 and 2025 are scaled on one pooled range.

SOFTWARE
  Conda environment thesis_geospatial (environment.yml): Python 3.14
  with numpy, pandas, scipy, rasterio, gdal, matplotlib, openpyxl and
  python-docx. Folders and figure export come from thesis_config.py.

REPRODUCIBILITY
  Every path, threshold and rule is a named constant in the CONFIGURATION
  section below; nothing is hard-coded further down. The cell sample is drawn
  under RANDOM_SEED, so repeated runs reproduce identical tables and figures.
=============================================================================
"""

import argparse
import datetime as dt
import json
import os
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path


def _configure_gdal_env():
    """Point GDAL/PROJ at the conda environment's data files.

    Sets GDAL_DATA and PROJ_DATA from the active environment before rasterio is
    imported and quiets GDAL's own warnings. Real errors still raise Python
    exceptions.
    """
    prefixes = [p for p in (sys.prefix, os.environ.get("CONDA_PREFIX")) if p]
    targets = {"GDAL_DATA": ("gdal",), "PROJ_DATA": ("proj",), "PROJ_LIB": ("proj",)}
    for var, (sub,) in targets.items():
        if os.environ.get(var):
            continue
        for prefix in prefixes:
            for cand in (os.path.join(prefix, "Library", "share", sub),  # Windows conda
                         os.path.join(prefix, "share", sub)):            # Unix conda
                if os.path.isdir(cand):
                    os.environ[var] = cand
                    break
            if os.environ.get(var):
                break
    try:                                   # silence GDAL's own warnings
        from osgeo import gdal
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        gdal.UseExceptions()               # real errors still raise
    except Exception:
        pass


_configure_gdal_env()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_config import (RASTER_DIR, SCREENING_DIR, NORMALIZATION_DIR,
                           save_fig as _export_fig)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

# Folders come from thesis_config.py (one definition for every substep).
INPUT_DIR    = RASTER_DIR
OUTPUT_ROOT  = SCREENING_DIR        # Results/S07_Driver_screening/Screening

CORR_THRESHOLD     = 0.80      # |r| above this = redundant pair
VERY_STRONG        = 0.90      # label only
VIF_THRESHOLD_WARN = 5
VIF_THRESHOLD_HIGH = 10

SAMPLE_SIZE = 500_000
SEED        = 42

# Same cell-validity rule in Phase A (screening) and Phase B (normalization)
SENTINEL_THRESHOLD = 1e15
NEGATIVE_AS_NODATA = True

# Raster typing
MAX_DISCRETE_CLASSES = 12      # integer raster with <= this many values = discrete
NOMINAL_PATTERNS     = ("land_cover", "landcover", "land_use", "landuse", "lulc")
# Rasters dropped from the screen entirely, as {regex on stem: reason}. The
# binary_urban maps are the base built-up state (the mask / model target), not
# predictors; distance_urban_<year> carries the built-up signal instead.
EXCLUDE_PATTERNS = {
    r"^binary_urban": "base built-up state (mask / target), not a predictor",
}

# Drivers reserved as SCENARIO LEVERS, not Random Forest predictors. Distance to
# the water, sewage and electricity networks steers growth in the infrastructure
# scenarios; it is a single ~2020-2026 survey snapshot, not matched to the
# 2010-2020 training window, so it would risk temporal leakage as a predictor.
# Kept out of the screen, but recorded in the inventory as levers so the
# decision is on the record.
LEVER_PATTERNS = [r"^Distance_water", r"^Distance_sewage", r"^Distance_electricit"]

# ASSESSMENT LAYERS: kept out of the screen and out of the Random Forest by
# author decision, but still used downstream. Flood susceptibility is a
# scenario rule (Environmental strategy) and an exposure overlay (Substep 12,
# sensitivity analysis). As a predictor its "not assessed" class (82.9% of the
# 2025 urban land) could not be separated from the high class, and the
# exposure results would be partly circular. It still defines the study area
# (thesis_config.STUDY_AREA_RASTERS), so the modelled cells are unchanged.
ASSESSMENT_PATTERNS = [r"^Flood_susceptibility"]

# Class-to-score recoding applied BEFORE correlation so the screen tests what
# the model will actually use. Phase B reuses it as CLASS_MAPS. Flood is an
# assessment layer (ASSESSMENT_PATTERNS), so this map is not applied in the
# screen; it is kept so that a run that admits flood as a candidate scores it
# by class.
SCORE_MAPS = {
    "flood_susceptibility": {1: 0.00, 2: 0.40, 3: 0.75, 4: 0.00, 5: 1.00},
}

# Interpretability decisions (stems, case-insensitive; use the exact stem,
# i.e. with the year, for a dated driver). Never auto-dropped / always dropped.
#   distance_urban_2025 is force-kept: distance-to-built-up is the driver the
#   Random Forest consumes raw and the CA loop recomputes every simulated year,
#   so it must stay in the model even if it correlates with another driver. If a
#   redundant pair involves it, its partner is dropped instead. Built with
#   a Euclidean distance transform of binary_urban_<year>.tif (period-matched;
#   latest year = current conditions).
#   night_lights_2025 is force-kept by author decision: VIIRS radiance is retained
#   as an economic-activity proxy.
#   Distance_first_order_centrality is force-kept: its pair with Distance_ports
#   (r = 0.953) is decided by mean |r| to the other drivers, which tie at two
#   decimals (0.26 vs 0.26), so forcing it fixes the predictor set instead of
#   leaving it to a tie-break.
FORCE_KEEP = ["distance_urban_2025", "night_lights_2025",
              "Distance_first_order_centrality"]
FORCE_DROP = []

RASTER_SUFFIXES = (".tif", ".tiff", ".img", ".asc")

# Thesis figure palette: one neutral, two poles for polarity, three VIF states
C_NEG, C_MID, C_POS = "#2b6cb0", "#f1f1ee", "#d9691e"
C_OK, C_WARN, C_HIGH = "#5f7f9f", "#e0a526", "#c0392b"
C_INK, C_MUTED = "#222222", "#6b7280"
DIVERGING = LinearSegmentedColormap.from_list("thesis_div", [C_NEG, C_MID, C_POS])

YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

# =============================================================================
# CONSOLE / LOG
# =============================================================================

LOG_LINES = []


def out(text=""):
    print(text)
    LOG_LINES.append(text)


def separator(char="=", width=72):
    out(char * width)


def section(title):
    separator()
    out(f"  {title}")
    separator()


# =============================================================================
# STEP 0 - DISCOVERY AND LATEST-YEAR SELECTION
# =============================================================================

def parse_name(stem):
    """Returns (family key, [years]) - the year token is removed from the name."""
    years = [int(m.group(1)) for m in YEAR_RE.finditer(stem)]
    base = YEAR_RE.sub("", stem)
    base = re.sub(r"[_\-\s]+", "_", base).strip("_")
    return base, years


def build_inventory(input_dir):
    paths = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in RASTER_SUFFIXES)
    rows = []
    for p in paths:
        family, years = parse_name(p.stem)
        status, note = "Candidate", ""
        excl = next((why for pat, why in EXCLUDE_PATTERNS.items() if re.search(pat, p.stem, re.I)), None)
        if excl:
            status, note = "Excluded", excl
        elif any(re.search(pat, p.stem, re.I) for pat in LEVER_PATTERNS):
            status, note = "Lever", "utility network - scenario lever, not a predictor"
        elif any(re.search(pat, p.stem, re.I) for pat in ASSESSMENT_PATTERNS):
            status, note = "Assessment", ("hazard layer - scenario rule and exposure "
                                          "overlay, not a predictor (author decision)")
        elif len(years) >= 2:
            status, note = "Excluded", "period layer (two years in name): dependent variable, not a driver"
        rows.append({"Raster": p.stem, "Family": family, "Year": years[0] if len(years) == 1 else None,
                     "Status": status, "Note": note, "Path": str(p)})
    inv = pd.DataFrame(rows)
    if inv.empty:
        return inv

    # latest year per family (only among rasters that carry exactly one year)
    cand = inv[(inv.Status == "Candidate") & inv.Year.notna()].copy()
    cand["fam_key"] = cand.Family.str.lower()
    for _, grp in cand.groupby("fam_key"):
        if len(grp) < 2:
            continue
        latest = grp.Year.max()
        keep = grp[grp.Year == latest].Raster.tolist()
        for i in grp.index[grp.Year < latest]:
            inv.loc[i, "Status"] = "Superseded"
            inv.loc[i, "Note"] = f"older year; latest is {int(latest)} ({keep[0]})"
    return inv


# =============================================================================
# STEP 1 - CONSISTENCY
# =============================================================================

def check_consistency(paths):
    section("STEP 1 - RASTER CONSISTENCY CHECK")
    rows, ref, problems_all = [], None, []
    for p in paths:
        with rasterio.open(p) as src:
            crs, t = src.crs, src.transform
            shape = (src.height, src.width)
            b = src.bounds
            row = {"Raster": p.stem, "CRS": crs.to_string() if crs else "None",
                   "Pixel_X": round(src.res[0], 6), "Pixel_Y": round(src.res[1], 6),
                   "Width": shape[1], "Height": shape[0],
                   "Left": round(b.left, 3), "Bottom": round(b.bottom, 3),
                   "Right": round(b.right, 3), "Top": round(b.top, 3),
                   "NoData": src.nodata, "Dtype": src.dtypes[0]}
        problems = []
        if ref is None:
            ref = (crs, t, shape, p.stem)
            out(f"\n  Reference raster: {p.stem}")
            out(f"    CRS {row['CRS']} | {shape[0]} rows x {shape[1]} cols | pixel {row['Pixel_X']} m\n")
        else:
            if crs != ref[0]:
                problems.append("CRS")
            if shape != ref[2]:
                problems.append("shape")
            if not np.allclose(tuple(t)[:6], tuple(ref[1])[:6], atol=1e-6, rtol=0):
                problems.append("pixel size / grid origin")
        row["Consistent"] = "Yes" if not problems else "NO: " + ", ".join(problems)
        if problems:
            problems_all.append(f"  X  {p.stem}: {', '.join(problems)} differ from {ref[3]}")
        rows.append(row)
    meta = pd.DataFrame(rows)
    if problems_all:
        out("  X  INCONSISTENT RASTERS - the analysis would compare misaligned cells:\n")
        for line in problems_all:
            out(line)
    else:
        out(f"  OK  All {len(paths)} candidate rasters share CRS, pixel size, shape and grid origin.\n")
    return meta, not problems_all


# =============================================================================
# STEP 2 - VALID-CELL MASK, TYPING, SAMPLING
# =============================================================================

def read_band(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float64), src.nodata, src.dtypes[0]


def scan_rasters(paths):
    """Pass 1: validity mask and variable type of every raster."""
    infos, masks, n_invalid = {}, {}, None
    for p in paths:
        data, nd, dtype = read_band(p)
        inv = ~np.isfinite(data)
        notes = []
        if nd is not None and np.isfinite(nd):
            inv |= (data == nd)
        inv |= (np.abs(data) >= SENTINEL_THRESHOLD)
        if nd is None and dtype == "uint8" and (data == 255).any():
            inv |= (data == 255)
            notes.append("255 treated as NoData")
        if NEGATIVE_AS_NODATA:
            inv |= (data < 0)

        valid = data[~inv]
        if valid.size == 0:
            sys.exit(f"  X  {p.stem}: no valid cells after masking.")
        sub = valid if valid.size <= 1_000_000 else valid[:: valid.size // 1_000_000]
        uniq = np.unique(sub)
        is_int = bool(np.all(sub == np.rint(sub)))
        name_l = p.stem.lower()
        nominal_hit = any(k in name_l for k in NOMINAL_PATTERNS)

        if any(name_l.startswith(k) for k in SCORE_MAPS):
            kind = "ordinal (scored)"
        elif len(uniq) <= 2:
            kind = "binary"
        elif nominal_hit and is_int and len(uniq) <= 20:
            kind = "nominal"
        elif is_int and len(uniq) <= MAX_DISCRETE_CLASSES:
            kind = "ordinal"
            notes.append(f"{len(uniq)} integer classes analysed as ordinal codes; "
                         "add to NOMINAL_PATTERNS if the classes are unordered")
        else:
            kind = "continuous"
        if nominal_hit and kind != "nominal" and kind != "binary":
            notes.append("name looks nominal but raster is not a small integer raster")

        infos[p.stem] = {"kind": kind, "dtype": dtype, "nodata": nd, "valid": int(valid.size),
                         "coverage": valid.size / data.size, "n_unique": int(len(uniq)),
                         "classes": [int(u) for u in uniq] if len(uniq) <= 20 and is_int else None,
                         "notes": "; ".join(notes)}
        masks[p.stem] = inv
        n_invalid = inv.astype(np.uint8) if n_invalid is None else n_invalid + inv
        out(f"  {p.stem:<45} {kind:<17} valid {100 * valid.size / data.size:5.1f}%"
            + (f"   [{'; '.join(notes)}]" if notes else ""))

    only_one = (n_invalid == 1)
    for stem, inv in masks.items():
        infos[stem]["unique_loss"] = int((inv & only_one).sum())
    common_valid = ~(n_invalid > 0)
    return infos, common_valid


def load_sample(paths, infos, idx):
    """Pass 2: values of every driver at the sampled cells."""
    cols, blocks, ref_cols = {}, {}, {}
    for p in paths:
        name, info = p.stem, infos[p.stem]
        data, _, _ = read_band(p)
        v = data.ravel()[idx]
        if info["kind"] == "ordinal (scored)":
            key = [k for k in SCORE_MAPS if name.lower().startswith(k)][0]
            scored = np.full(v.shape, np.nan)
            for cls, score in SCORE_MAPS[key].items():
                scored[np.rint(v) == cls] = score
            v = scored
        if info["kind"] == "nominal":
            codes = np.rint(v).astype(int)
            classes, counts = np.unique(codes, return_counts=True)
            names = []
            for c in classes:
                col = f"{name} [class {c}]"
                cols[col] = (codes == c).astype(np.float64)
                names.append(col)
            blocks[name] = names
            ref_cols[name] = names[int(np.argmax(counts))]   # most frequent = reference
        else:
            cols[name] = v
            blocks[name] = [name]
    df = pd.DataFrame(cols)
    n_before = len(df)
    df = df.dropna()
    if len(df) < n_before:
        out(f"  !  {n_before - len(df):,} sampled cells dropped (class not in SCORE_MAPS).")

    zero = [c for c in df.columns if df[c].std() == 0]
    zero_vars = []
    if zero:
        df = df.drop(columns=zero)
        for v in list(blocks):
            blocks[v] = [c for c in blocks[v] if c in df.columns]
            if not blocks[v]:
                zero_vars.append(v)
                del blocks[v]
        for v in zero_vars:
            out(f"  !  '{v}' is constant over the sampled cells - excluded.")
    return df, blocks, ref_cols, zero_vars


# =============================================================================
# STEP 3-4 - CORRELATION AND VIF
# =============================================================================

def best_pair(M, blocks, a, b):
    """Column pair (one per variable) with the largest |value|; returns signed value."""
    sub = M.loc[blocks[a], blocks[b]]
    arr = sub.abs().values
    i, j = np.unravel_index(int(np.nanargmax(arr)), arr.shape)
    return sub.index[i], sub.columns[j], float(sub.iloc[i, j])


def variable_level(M, blocks, variables):
    A = pd.DataFrame(0.0, index=variables, columns=variables)
    for a, b in combinations(variables, 2):
        A.loc[a, b] = A.loc[b, a] = abs(best_pair(M, blocks, a, b)[2])
    return A


def pivoted_qr_r(A):
    """R factor and column order of a QR factorization with column pivoting.

    Householder QR with Businger-Golub pivoting (the method of LAPACK dgeqp3),
    written in NumPy so that the screen does not depend on the LAPACK build of
    the installation. The matrix is the small driver correlation matrix.
    """
    A = np.array(A, dtype=np.float64, copy=True)
    m, n = A.shape
    piv = np.arange(n)
    norms = np.sum(A * A, axis=0)
    for k in range(min(m, n)):
        j = k + int(np.argmax(norms[k:]))
        if j != k:
            A[:, [k, j]] = A[:, [j, k]]
            piv[[k, j]] = piv[[j, k]]
            norms[[k, j]] = norms[[j, k]]
        x = A[k:, k]
        alpha = float(np.sqrt(np.sum(x * x)))
        if alpha > 0:
            v = x.copy()
            v[0] += np.copysign(alpha, x[0]) if x[0] != 0 else alpha
            v /= np.sqrt(np.sum(v * v))
            A[k:, k:] -= 2.0 * np.outer(v, v @ A[k:, k:])
        norms[k + 1:] = np.sum(A[k + 1:, k + 1:] ** 2, axis=0)
    return np.triu(A[:min(m, n), :]), piv


def gauss_jordan_inverse(A):
    """Inverse of a small square matrix by Gauss-Jordan elimination with partial
    pivoting, in plain NumPy array arithmetic.

    Used instead of numpy.linalg.inv for the same reason as pivoted_qr_r. The
    correlation matrix is at most a few dozen columns wide, so the elimination
    is fast and exact.
    """
    A = np.array(A, dtype=np.float64, copy=True)
    n = A.shape[0]
    aug = np.hstack([A, np.eye(n)])
    for k in range(n):
        p = k + int(np.argmax(np.abs(aug[k:, k])))
        if aug[p, k] == 0.0:
            raise np.linalg.LinAlgError("singular matrix")
        if p != k:
            aug[[k, p]] = aug[[p, k]]
        aug[k] /= aug[k, k]
        f = aug[:, k].copy()
        f[k] = 0.0
        aug -= np.outer(f, aug[k])
    return aug[:, n:]


def vif_table(R, blocks, ref_cols, variables):
    """VIF per driver from the correlation matrix, robust to perfect collinearity.

    VIF of a column = the diagonal of the inverse correlation matrix. When two
    (or more) columns are perfectly correlated the matrix is singular and the
    inverse does not exist, so a pivoted QR first isolates the largest set of
    linearly independent columns; VIF is computed exactly on that set, and any
    column left out (a perfect duplicate) is reported as infinite. A nominal
    driver's class indicators are combined on the VIF scale (geometric mean,
    i.e. the generalized VIF of Fox & Monette 1992).
    """
    cols_by_var = {v: [c for c in blocks[v] if c != ref_cols.get(v)] for v in variables}
    all_cols = [c for v in variables for c in cols_by_var[v]]
    M = np.array(R.loc[all_cols, all_cols].values, dtype=np.float64)

    Rfac, piv = pivoted_qr_r(M)
    diag = np.abs(np.diag(Rfac))
    tol = diag[0] * 1e-10 if diag.size else 0.0
    rank = int((diag > tol).sum())
    indep = sorted(piv[:rank])
    vif_col = {c: np.inf for c in all_cols}
    if indep:
        Minv = gauss_jordan_inverse(M[np.ix_(indep, indep)])
        for k, j in enumerate(indep):
            vif_col[all_cols[j]] = float(max(Minv[k, k], 1.0))

    result = {}
    for v in variables:
        vals = [vif_col[c] for c in cols_by_var[v]]
        if any(not np.isfinite(x) for x in vals):
            result[v] = np.inf
        else:
            result[v] = float(np.exp(np.mean(np.log(vals))))   # = VIF when one column
    return pd.Series(result)


def vif_status(v):
    if v < VIF_THRESHOLD_WARN:
        return "Acceptable"
    if v < VIF_THRESHOLD_HIGH:
        return "Moderate concern"
    return "Problematic"


# =============================================================================
# STEP 5 - PRUNING PROPOSAL
# =============================================================================

def propose_selection(variables, A, R, blocks, ref_cols, keep_set, drop_set):
    S = [v for v in variables if v.lower() not in drop_set]
    log, conflicts = [], []
    for v in variables:
        if v.lower() in drop_set:
            log.append({"Action": "Drop", "Variable": v, "Partner": "", "Criterion": "FORCE_DROP",
                        "Value": np.nan, "Detail": "dropped by author rule"})
    while True:
        pairs = sorted(((A.loc[a, b], a, b) for a, b in combinations(S, 2)
                        if A.loc[a, b] > CORR_THRESHOLD), reverse=True)
        acted = False
        for r, a, b in pairs:
            cand = [x for x in (a, b) if x.lower() not in keep_set]
            if not cand:
                if (a, b) not in conflicts:
                    conflicts.append((a, b))
                continue
            if len(cand) == 1:
                drop, why = cand[0], "partner protected by FORCE_KEEP"
            else:
                ma = A.loc[a, [x for x in S if x != a]].mean()
                mb = A.loc[b, [x for x in S if x != b]].mean()
                if abs(ma - mb) > 1e-9:
                    drop = a if ma > mb else b
                    why = f"higher mean |r| to the other drivers ({max(ma, mb):.2f} vs {min(ma, mb):.2f})"
                else:
                    vf = vif_table(R, blocks, ref_cols, S)
                    drop = a if vf[a] >= vf[b] else b
                    why = "equal mean |r|; higher VIF"
            partner = b if drop == a else a
            S.remove(drop)
            log.append({"Action": "Drop", "Variable": drop, "Partner": partner,
                        "Criterion": "Pearson |r|", "Value": round(float(r), 3), "Detail": why})
            acted = True
            break
        if acted:
            continue
        vf = vif_table(R, blocks, ref_cols, S) if len(S) > 1 else pd.Series(dtype=float)
        bad = {v: x for v, x in vf.items() if x >= VIF_THRESHOLD_HIGH and v.lower() not in keep_set}
        if not bad:
            break
        drop = max(bad, key=bad.get)
        S.remove(drop)
        log.append({"Action": "Drop", "Variable": drop, "Partner": "", "Criterion": "VIF",
                    "Value": round(float(bad[drop]), 2),
                    "Detail": f"highest VIF >= {VIF_THRESHOLD_HIGH} after pair removal"})
    log = pd.DataFrame(log, columns=["Action", "Variable", "Partner", "Criterion", "Value", "Detail"])
    log.insert(0, "Step", range(1, len(log) + 1))
    return S, log, conflicts


# =============================================================================
# FIGURES
# =============================================================================

def save_fig(fig, base):
    """600-dpi PNG and vector PDF in Results, mirrored to Writing/Figures.
    Delegates to thesis_config.save_fig so every substep exports alike."""
    return _export_fig(fig, base)


def heatmap(M, blocks, order_vars, flagged_cols, title, subtitle, base, label):
    cols = [c for v in order_vars for c in blocks[v]]
    M = M.loc[cols, cols]
    n = len(cols)
    side = min(16.0, max(7.5, 0.36 * n + 3.2))
    fig, ax = plt.subplots(figsize=(side, side * 0.92))
    masked = np.ma.masked_where(np.triu(np.ones((n, n), bool), k=1), M.values)
    im = ax.imshow(masked, cmap=DIVERGING, vmin=-1, vmax=1)
    fs = max(4.5, min(8.5, 150 / n))
    for i in range(n):
        for j in range(i + 1):
            val = M.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=fs,
                    color="white" if abs(val) > 0.62 else C_INK)
    pos = {c: k for k, c in enumerate(cols)}
    for c1, c2 in flagged_cols:
        i, j = max(pos[c1], pos[c2]), min(pos[c1], pos[c2])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", lw=1.8))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=max(6, fs + 1))
    ax.set_yticklabels(cols, fontsize=max(6, fs + 1))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
    cb.set_label(label, fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title(f"{title}\n", fontsize=12, loc="left", color=C_INK, fontweight="bold")
    ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=9, color=C_MUTED, va="bottom")
    return save_fig(fig, base)


def vif_figure(vif0, vif1, base):
    order = vif0.replace(np.inf, 1e18).sort_values(ascending=True).index.tolist()  # barh draws bottom-up
    finite = pd.concat([vif0, vif1]).replace([np.inf, -np.inf], np.nan).dropna()
    vmax = float(finite.max()) if len(finite) else 10.0
    extreme = bool(np.isinf(vif0).any() or np.isinf(vif1).any() or vmax > 1e4)
    use_log = vmax > 30 or extreme
    cap = max(vmax * 1.25, VIF_THRESHOLD_HIGH * 2)          # inf / off-scale bars drawn here
    xhi = cap * (4 if use_log else 1.15)
    fig, axes = plt.subplots(1, 2, figsize=(11, max(4.5, 0.40 * len(order) + 1.8)),
                             sharey=True, gridspec_kw={"wspace": 0.08})
    panels = [(vif0, "Before pruning (all candidates)"), (vif1, "After pruning (retained set)")]
    for ax, (vals, ttl) in zip(axes, panels):
        ys = [k for k, v in enumerate(order) if v in vals.index]
        raw = [vals[order[k]] for k in ys]
        xs = [cap if (not np.isfinite(x) or x >= cap) else max(x, 1.0 if use_log else 0.0) for x in raw]
        colors = [C_OK if (np.isfinite(x) and x < VIF_THRESHOLD_WARN)
                  else C_WARN if (np.isfinite(x) and x < VIF_THRESHOLD_HIGH) else C_HIGH for x in raw]
        ax.barh(ys, xs, height=0.62, color=colors, clip_on=True)
        for k, x, r in zip(ys, xs, raw):
            lab = "∞" if not np.isfinite(r) else (f">{cap:.0f}" if r >= cap else f"{r:.1f}")
            tx = min(x * (1.06 if use_log else 1) + (0 if use_log else xhi * 0.01), xhi * 0.97)
            ax.text(tx, k, lab, va="center", ha="left", fontsize=8, color=C_INK, clip_on=True)
        for thr, c in ((VIF_THRESHOLD_WARN, C_WARN), (VIF_THRESHOLD_HIGH, C_HIGH)):
            ax.axvline(thr, color=c, ls="--", lw=1.2)
            ax.text(thr, len(order) - 0.3, f" {thr}", color=c, fontsize=8, va="bottom", clip_on=True)
        ax.set_xscale("log" if use_log else "linear")
        ax.set_xlim(1 if use_log else 0, xhi)
        ax.set_title(ttl, fontsize=10.5, loc="left", color=C_INK)
        ax.set_xlabel("VIF" + (" (log scale; ∞ = perfect collinearity)" if use_log else ""), fontsize=9)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=8.5)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (C_OK, C_WARN, C_HIGH)]
    fig.legend(handles, [f"< {VIF_THRESHOLD_WARN} acceptable",
                         f"{VIF_THRESHOLD_WARN}-{VIF_THRESHOLD_HIGH} moderate concern",
                         f">= {VIF_THRESHOLD_HIGH} problematic"],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Variance inflation factor of the candidate drivers", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=C_INK)
    return save_fig(fig, base)


def dendrogram_figure(A, base):
    variables = A.index.tolist()
    D = (1 - A.values).clip(min=0)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.32 * len(variables) + 1.5)))
    dendrogram(Z, labels=variables, orientation="left", ax=ax,
               link_color_func=lambda k: "#44546a", leaf_font_size=8.5)
    cut = 1 - CORR_THRESHOLD
    ax.axvline(cut, color=C_HIGH, ls="--", lw=1.2)
    ax.text(cut, 1.005, f" |r| = {CORR_THRESHOLD:.2f}", color=C_HIGH, fontsize=8.5,
            transform=ax.get_xaxis_transform(), va="bottom")
    ax.set_xlabel("Distance = 1 - max |Pearson r|  (average linkage)", fontsize=9)
    ax.set_title("Hierarchical clustering of the candidate drivers\n"
                 "Drivers joined to the left of the dashed line exceed the correlation threshold",
                 fontsize=11, loc="left", color=C_INK)
    ax.grid(axis="x", color="#e5e7eb", lw=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    return save_fig(fig, base), leaves_list(Z)


# =============================================================================
# TABLE EXPORT
# =============================================================================

def style_workbook(path, matrix_sheets):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = load_workbook(path)
    head = PatternFill("solid", fgColor="1F3864")
    hot = PatternFill("solid", fgColor="F8CBAD")
    for ws in wb.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = head
            c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "B2" if ws.title in matrix_sheets else "A2"
        for i, col in enumerate(ws.columns, 1):
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 60)
        if ws.title in matrix_sheets:
            for row in ws.iter_rows(min_row=2, min_col=2):
                for c in row:
                    if isinstance(c.value, (int, float)):
                        c.number_format = "0.00"
                        if abs(c.value) > CORR_THRESHOLD and abs(c.value) < 0.9999:
                            c.fill = hot
    wb.save(path)


def _academic_rules(table, thick=12, thin=6):
    """Booktabs-style horizontal rules only: a thick rule at the top, a thin rule
    under the header, a thick rule at the bottom, and no other borders."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def edge(tag, sz):
        e = OxmlElement(f"w:{tag}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))          # eighths of a point: 12 = 1.5 pt, 6 = 0.75 pt
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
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


def write_docx(path, tables):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt
    doc = Document()
    doc.styles["Normal"].font.size = Pt(8)
    sec = doc.sections[0]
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
            r.font.size = Pt(8)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = ""
                cells[j].paragraphs[0].add_run(fmt(v)).font.size = Pt(8)
        _academic_rules(t)          # top rule, header rule, bottom rule only
        doc.add_paragraph()
    doc.save(path)


def fmt(v):
    if v is None:
        return ""
    try:
        if pd.isna(v):        # catches NaN and pandas NA (e.g. blank Year)
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(v, float):
        return "inf" if np.isinf(v) else (f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.1f}")
    return str(v)


# =============================================================================
# MAIN
# =============================================================================

def phase_a_screening(in_dir, out_root, list_only=False):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    T, F, R_, H = (out_root / d for d in ("Tables", "Figures", "Report", "Handoff"))

    out("*" * 72)
    out("  MULTICOLLINEARITY ANALYSIS - URBAN EXPANSION DRIVERS")
    out("  Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador")
    out("*" * 72)

    if not in_dir.exists():
        sys.exit(f"  X  Input folder not found: {in_dir}")

    # ---- Step 0: discovery ---------------------------------------------------
    section("STEP 0 - CANDIDATE SELECTION (latest year per raster family)")
    inv = build_inventory(in_dir)
    if inv.empty:
        sys.exit(f"  X  No rasters {RASTER_SUFFIXES} in {in_dir}")
    for status in ("Candidate", "Lever", "Assessment", "Superseded", "Excluded"):
        sub = inv[inv.Status == status]
        out(f"\n  {status.upper()} ({len(sub)})")
        for _, r in sub.iterrows():
            out(f"    {r.Raster:<45} {r.Note}")
    cand = inv[inv.Status == "Candidate"].reset_index(drop=True)
    out(f"\n  {len(cand)} candidate drivers will be analysed.\n")
    if list_only:
        return
    if len(cand) < 2:
        sys.exit("  X  Need at least two candidate rasters.")
    paths = [Path(p) for p in cand.Path]

    for d in (T, F, R_, H):
        d.mkdir(parents=True, exist_ok=True)

    # ---- Step 1 ---------------------------------------------------------------
    meta, ok = check_consistency(paths)
    meta.to_csv(T / "Table7_A3_raster_metadata.csv", index=False)
    if not ok:
        sys.exit("  Fix the mismatches above (e.g. QGIS Align Raster), then re-run.")

    # ---- Step 2 ---------------------------------------------------------------
    section("STEP 2 - VALID CELLS, VARIABLE TYPES AND SAMPLE")
    infos, common_valid = scan_rasters(paths)
    n_common, n_total = int(common_valid.sum()), common_valid.size
    out(f"\n  Cells valid in ALL rasters: {n_common:,} of {n_total:,} ({100 * n_common / n_total:.1f}%)")
    worst = sorted(infos.items(), key=lambda kv: -kv[1]["unique_loss"])[:3]
    for stem, i in worst:
        if i["unique_loss"] > 0.02 * n_total:
            out(f"  !  '{stem}' alone removes {i['unique_loss']:,} cells ({100 * i['unique_loss'] / n_total:.1f}%) "
                "from the common area - check its extent/NoData.")
    rng = np.random.default_rng(SEED)
    flat = np.flatnonzero(common_valid.ravel())
    idx = np.sort(rng.choice(flat, SAMPLE_SIZE, replace=False)) if flat.size > SAMPLE_SIZE else flat
    out(f"  Sample: {len(idx):,} cells (seed {SEED})\n")
    df, blocks, ref_cols, zero_vars = load_sample(paths, infos, idx)
    variables = list(blocks)
    out(f"  Drivers entering the screen: {len(variables)} ({df.shape[1]} columns incl. class dummies)\n")

    # ---- Step 3 ---------------------------------------------------------------
    section("STEP 3 - CORRELATION (Pearson decides, Spearman checks)")
    Rp = df.corr(method="pearson")
    Rs = df.rank().corr(method="pearson")        # Spearman
    Ap = variable_level(Rp, blocks, variables)

    pair_rows, flagged_cols, flagged_vars = [], [], []
    for a, b in combinations(variables, 2):
        c1, c2, rp = best_pair(Rp, blocks, a, b)
        s1, s2, rs = best_pair(Rs, blocks, a, b)
        fp, fs = abs(rp) > CORR_THRESHOLD, abs(rs) > CORR_THRESHOLD
        if fp or fs:
            u1, u2 = (c1, c2) if fp else (s1, s2)
            sev = "Very strong" if max(abs(rp), abs(rs)) > VERY_STRONG else "Strong"
            pair_rows.append({"Driver_1": u1, "Driver_2": u2,
                              "Pearson_r": round(float(Rp.loc[u1, u2]), 3),
                              "Spearman_rho": round(float(Rs.loc[u1, u2]), 3),
                              "Flagged_by": "Pearson + Spearman" if fp and fs else "Pearson" if fp else "Spearman only",
                              "Severity": sev, "Used_for_pruning": "Yes" if fp else "No (information)"})
            if fp:
                flagged_cols.append((c1, c2)); flagged_vars.append((a, b))
    pairs = pd.DataFrame(pair_rows, columns=["Driver_1", "Driver_2", "Pearson_r", "Spearman_rho",
                                             "Flagged_by", "Severity", "Used_for_pruning"])
    if len(pairs):
        pairs = pairs.reindex(pairs.Pearson_r.abs().sort_values(ascending=False).index).reset_index(drop=True)
        out(pairs.to_string(index=False))
    else:
        out(f"  OK  No pair exceeds |r| > {CORR_THRESHOLD}.")
    out("")

    # ---- Step 4 ---------------------------------------------------------------
    section("STEP 4 - VARIANCE INFLATION FACTOR")
    vif0 = vif_table(Rp, blocks, ref_cols, variables)
    out(vif0.sort_values(ascending=False).round(2).to_string())
    out("")

    # ---- Step 5 ---------------------------------------------------------------
    section("STEP 5 - PRUNING PROPOSAL")
    low = lambda L: {x.lower() for x in L}
    unknown = [x for x in FORCE_KEEP + FORCE_DROP if x.lower() not in {v.lower() for v in variables}]
    if unknown:
        out(f"  !  FORCE_KEEP/FORCE_DROP names not among the candidates: {unknown}")
    S, plog, conflicts = propose_selection(variables, Ap, Rp, blocks, ref_cols, low(FORCE_KEEP), low(FORCE_DROP))
    vif1 = vif_table(Rp, blocks, ref_cols, S) if len(S) > 1 else pd.Series({S[0]: 1.0})
    out(plog.to_string(index=False) if len(plog) else "  No driver needs to be removed.")
    out("")

    # decision table
    drop_info = {r.Variable: r for r in plog.itertuples()}
    kept_over = {}
    for r in plog.itertuples():
        if r.Partner and r.Partner in S:
            kept_over.setdefault(r.Partner, []).append(f"{r.Variable} (|r|={r.Value:.2f})")
    stem_path = dict(zip(cand.Raster, cand.Path))
    drows = []
    for v in variables:
        i = infos[v]
        if v in drop_info:
            d = drop_info[v]
            dec = "Drop"
            if d.Criterion == "FORCE_DROP":
                reason = "Dropped by author rule (FORCE_DROP)"
            elif d.Criterion == "Pearson |r|":
                reason = f"|r| = {d.Value:.2f} with {d.Partner}; {d.Detail}"
            else:
                reason = f"VIF = {d.Value:.1f} >= {VIF_THRESHOLD_HIGH} after pair removal"
            vf = np.nan
        else:
            vf = float(vif1[v])
            conflict = [p for p in conflicts if v in p]
            if conflict:
                dec, reason = "Review", "Pearson-redundant with " + ", ".join(
                    (b if a == v else a) for a, b in conflict) + " but both protected by FORCE_KEEP"
            elif vf >= VIF_THRESHOLD_WARN:
                dec, reason = "Review", f"VIF = {vf:.1f} in the retained set (>= {VIF_THRESHOLD_WARN})"
            else:
                dec = "Retain"
                reason = ("Kept in preference to " + "; ".join(kept_over[v])) if v in kept_over \
                    else "No redundancy detected"
        drows.append({"Driver": v, "Type": i["kind"], "VIF_initial": round(float(vif0[v]), 2),
                      "Status_initial": vif_status(vif0[v]),
                      "VIF_final": round(vf, 2) if not np.isnan(vf) else np.nan,
                      "Decision": dec, "Reason": reason})
    decision = pd.DataFrame(drows).sort_values(["Decision", "VIF_initial"], ascending=[True, False]).reset_index(drop=True)
    decision["Decision"] = pd.Categorical(decision.Decision, ["Retain", "Review", "Drop"], ordered=True)
    decision = decision.sort_values(["Decision", "Driver"]).reset_index(drop=True)
    decision["Decision"] = decision.Decision.astype(str)
    retained = decision[decision.Decision != "Drop"].Driver.tolist()
    dropped = decision[decision.Decision == "Drop"].Driver.tolist()
    reviewed = decision[decision.Decision == "Review"].Driver.tolist()
    max_r_final = max((Ap.loc[a, b] for a, b in combinations(retained, 2)), default=0.0)
    max_vif_final = float(vif1.replace(np.inf, np.nan).max())
    out(f"  RETAIN {len(retained) - len(reviewed)} | REVIEW {len(reviewed)} | DROP {len(dropped)}")
    out(f"  Retained set: max |r| = {max_r_final:.3f}, max VIF = {max_vif_final:.2f}\n")

    # ---- Tables ---------------------------------------------------------------
    section("TABLES")
    inv_tab = inv.drop(columns="Path").copy()
    inv_tab["Type"] = inv_tab.Raster.map(lambda r: infos[r]["kind"] if r in infos else "")
    inv_tab["Valid_cells_pct"] = inv_tab.Raster.map(lambda r: round(100 * infos[r]["coverage"], 1) if r in infos else np.nan)
    inv_tab["Year"] = inv_tab.Year.astype("Int64")
    inv_tab = inv_tab[["Raster", "Family", "Year", "Status", "Type", "Valid_cells_pct", "Note"]]

    st_rows = []
    for v in variables:
        i = infos[v]
        if i["kind"] == "nominal":
            share = df[blocks[v]].mean()
            st_rows.append({"Driver": v, "Type": "nominal", "Min": np.nan, "Mean": np.nan, "SD": np.nan, "Max": np.nan,
                            "Classes": "; ".join(f"{c.split('[class ')[1][:-1]}: {100 * s:.1f}%" for c, s in share.items())})
        else:
            x = df[v]
            st_rows.append({"Driver": v, "Type": i["kind"], "Min": x.min(), "Mean": x.mean(), "SD": x.std(),
                            "Max": x.max(), "Classes": ""})
    stats = pd.DataFrame(st_rows)

    summary = pd.DataFrame([
        ("Rasters found in folder", len(inv)),
        ("Superseded (older year of a family)", int((inv.Status == "Superseded").sum())),
        ("Reserved as scenario levers (utilities)", int((inv.Status == "Lever").sum())),
        ("Assessment layers, not predictors (flood)", int((inv.Status == "Assessment").sum())),
        ("Excluded (period layers / user rule)", int((inv.Status == "Excluded").sum())),
        ("Candidate drivers analysed", len(variables)),
        ("Cells valid in all rasters", n_common),
        ("Sample size", len(idx)),
        ("Random seed", SEED),
        ("Correlation threshold |r|", CORR_THRESHOLD),
        ("Variable pairs flagged (Pearson)", len(flagged_vars)),
        ("VIF >= 5 before pruning", int((vif0 >= VIF_THRESHOLD_WARN).sum())),
        ("VIF >= 10 before pruning", int((vif0 >= VIF_THRESHOLD_HIGH).sum())),
        ("Drivers retained", len(retained) - len(reviewed)),
        ("Drivers to review", len(reviewed)),
        ("Drivers dropped", len(dropped)),
        ("Max |r| in retained set", round(max_r_final, 3)),
        ("Max VIF in retained set", round(max_vif_final, 2)),
    ], columns=["Item", "Value"])

    sheets = {
        "Summary": summary, "T1_Inventory": inv_tab, "T2_Descriptive": stats,
        "T3_Flagged_pairs": pairs, "T4_VIF_decision": decision, "T5_Pruning_log": plog,
        "A1_Pearson": Rp.round(4), "A2_Spearman": Rs.round(4), "A3_Raster_metadata": meta,
    }
    xlsx = T / "Multicollinearity_Tables.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name, index=name.startswith("A1") or name.startswith("A2"), inf_rep="inf")
    style_workbook(xlsx, {"A1_Pearson", "A2_Spearman"})
    csv_names = {"Summary": "Table7_0_summary", "T1_Inventory": "Table7_1_candidate_inventory",
                 "T2_Descriptive": "Table7_2_descriptive_statistics", "T3_Flagged_pairs": "Table7_3_flagged_pairs",
                 "T4_VIF_decision": "Table7_4_VIF_and_decision", "T5_Pruning_log": "Table7_5_pruning_log",
                 "A1_Pearson": "Table7_A1_pearson_matrix", "A2_Spearman": "Table7_A2_spearman_matrix"}
    for k, name in csv_names.items():
        sheets[k].to_csv(T / f"{name}.csv", index=k.startswith("A1") or k.startswith("A2"))
    out(f"  Saved: {xlsx.name} + {len(csv_names)} CSV files")
    try:
        fixed = lambda d: d.round(3)
        write_docx(T / "Multicollinearity_Tables.docx", [
            ("Table 7.1. Candidate driver rasters and latest-year selection.", inv_tab),
            ("Table 7.2. Descriptive statistics of the candidate drivers (sampled cells).", fixed(stats)),
            ("Table 7.3. Driver pairs exceeding the correlation threshold.", pairs),
            ("Table 7.4. VIF and screening decision per driver.", decision),
            ("Table 7.5. Pruning log.", plog)])
        out("  Saved: Multicollinearity_Tables.docx")
    except Exception as e:
        out(f"  !  .docx not written ({e}); the .xlsx/.csv tables are complete.")

    # ---- Figures --------------------------------------------------------------
    section("FIGURES")
    dend_files, leaves = dendrogram_figure(Ap, F / "Fig7_3_dendrogram")
    order_vars = [variables[k] for k in leaves]
    sub = f"{len(idx):,} sampled cells | black outline = |r| > {CORR_THRESHOLD:.2f}"
    f1 = heatmap(Rp, blocks, order_vars, flagged_cols, "Pearson correlation of the candidate drivers",
                 sub, F / "Fig7_1_pearson_heatmap", "Pearson r")
    f2 = vif_figure(vif0, vif1, F / "Fig7_2_vif_before_after")
    flagged_s = [(r.Driver_1, r.Driver_2) for r in pairs.itertuples() if r.Flagged_by != "Pearson"]
    f4 = heatmap(Rs, blocks, order_vars, flagged_s + flagged_cols if False else
                 [(r.Driver_1, r.Driver_2) for r in pairs.itertuples() if abs(r.Spearman_rho) > CORR_THRESHOLD],
                 "Spearman rank correlation of the candidate drivers",
                 f"{len(idx):,} sampled cells | black outline = |rho| > {CORR_THRESHOLD:.2f}",
                 F / "Fig7_A1_spearman_heatmap", "Spearman rho")
    for f in f1 + f2 + dend_files + f4:
        out(f"  Saved: {f}")

    # ---- Handoff --------------------------------------------------------------
    hand_rows = []
    for r in decision.itertuples():
        hand_rows.append({"driver": r.Driver, "decision": r.Decision, "type": r.Type,
                          "source_file": stem_path.get(r.Driver, ""), "vif_final": None if pd.isna(r.VIF_final) else r.VIF_final,
                          "reason": r.Reason})
    # nominal drivers keep their raster stem; dummies never appear here
    pd.DataFrame(hand_rows).to_csv(H / "retained_drivers.csv", index=False)
    with open(H / "retained_drivers.json", "w", encoding="utf-8") as f:
        json.dump({
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "input_folder": str(in_dir),
            "thresholds": {"abs_r": CORR_THRESHOLD, "vif_warn": VIF_THRESHOLD_WARN, "vif_high": VIF_THRESHOLD_HIGH},
            "retained": [r for r in hand_rows if r["decision"] == "Retain"],
            "review": [r for r in hand_rows if r["decision"] == "Review"],
            "dropped": [r for r in hand_rows if r["decision"] == "Drop"],
            "superseded_older_years": inv[inv.Status == "Superseded"].Raster.tolist(),
            "scenario_levers": inv[inv.Status == "Lever"].Raster.tolist(),
            "assessment_layers": inv[inv.Status == "Assessment"].Raster.tolist(),
            "excluded": inv[inv.Status == "Excluded"][["Raster", "Note"]].to_dict("records"),
        }, f, indent=2)
    out("  Saved: Handoff/retained_drivers.json / .csv")

    # ---- Report ---------------------------------------------------------------
    n_cand = len(variables)
    methods = (
        f"Multicollinearity among the {n_cand} candidate drivers was assessed on {len(idx):,} cells drawn at random "
        f"(seed {SEED}) from the {n_common:,} cells that were valid in every raster. Where a driver was available "
        f"for several years, the most recent layer was used. Pairwise Pearson correlation coefficients were computed "
        f"and pairs with |r| > {CORR_THRESHOLD:.2f} were treated as redundant ({len(flagged_vars)} pairs found); "
        f"Spearman rank correlation was computed as a robustness check. Variance inflation factors (VIF) were "
        f"computed from the inverse correlation matrix, with values of {VIF_THRESHOLD_WARN} and "
        f"{VIF_THRESHOLD_HIGH} taken as thresholds of moderate and serious concern; nominal rasters were expanded "
        f"into class indicators and assessed with the generalized VIF. Within each redundant pair the driver with "
        f"the higher mean absolute correlation to the remaining drivers was removed, and drivers still at "
        f"VIF >= {VIF_THRESHOLD_HIGH} were removed iteratively. {len(dropped)} drivers were removed, leaving "
        f"{len(retained)} with a maximum |r| of {max_r_final:.2f} and a maximum VIF of {max_vif_final:.2f}."
    )
    lines = ["MULTICOLLINEARITY ANALYSIS - DRIVER SELECTION REPORT", "=" * 70,
             f"Run            : {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Input folder   : {in_dir}", f"Output folder  : {out_root}",
             f"Candidates     : {n_cand}   Sample: {len(idx):,}   Seed: {SEED}",
             f"Thresholds     : |r| > {CORR_THRESHOLD}; VIF warn >= {VIF_THRESHOLD_WARN}, high >= {VIF_THRESHOLD_HIGH}",
             "", "RETAINED:"] + [f"  + {d}" for d in decision[decision.Decision == "Retain"].Driver] + \
            ["", "REVIEW (retained, needs a decision):"] + ([f"  ? {d}" for d in reviewed] or ["  none"]) + \
            ["", "DROPPED:"] + ([f"  - {r.Driver}: {r.Reason}" for r in decision.itertuples() if r.Decision == "Drop"] or ["  none"]) + \
            ["", "RESERVED AS SCENARIO LEVERS (not predictors):"] + ([f"  {r}" for r in inv[inv.Status == 'Lever'].Raster] or ["  none"]) + \
            ["", "SUPERSEDED (older years not used):"] + ([f"  {r}" for r in inv[inv.Status == 'Superseded'].Raster] or ["  none"]) + \
            ["", "EXCLUDED:"] + ([f"  {r.Raster}: {r.Note}" for r in inv[inv.Status == 'Excluded'].itertuples()] or ["  none"]) + \
            ["", "DRAFT METHODS PARAGRAPH:", methods, "",
             "The pruning is a proposal. Impose your own interpretability decisions with FORCE_KEEP / FORCE_DROP and re-run."]
    (R_ / "driver_selection_report.txt").write_text("\n".join(lines), encoding="utf-8")
    out("  Saved: Report/driver_selection_report.txt")

    separator()
    out("  ANALYSIS COMPLETE")
    separator()
    out(f"\n  All outputs: {out_root}")
    out("  NEXT: review Report/driver_selection_report.txt and Handoff/retained_drivers.csv,")
    out("  then run Phase B (normalization) on the retained drivers.")
    (R_ / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    return retained



# =============================================================================
# PHASE B - CONFIGURATION (normalization)
# =============================================================================

# Where Phase B writes. Phase A writes to OUTPUT_ROOT (Results/S07_Driver_screening/Screening).
NORM_OUTPUT_ROOT = NORMALIZATION_DIR   # Results/S07_Driver_screening/Normalization

# NoData written into the normalized rasters. Deliberately NEGATIVE: every
# downstream mask in this pipeline treats negatives as invalid, so a normalized
# driver can never be mistaken for a legitimate 0-1 suitability value.
NORM_NODATA = -9999.0

# Drivers fed to the Random Forest in their RAW units, never rescaled.
# A tree split is scale-invariant, and the CA loop recomputes distance-to-urban
# in metres every simulated year, so keeping these raw is what makes training
# and simulation consistent with each other.
RAW_DRIVERS = {"distance_urban_2025", "Population_2022"}

# Direction + thematic category for every driver Phase A can retain.
#   (method, category);  methods are described in the module docstring.
DRIVER_RULES = {
    # Accessibility - closer to the road network is more suitable
    "Distance_main_roads"            : ("inverse", "Accessibility"),
    "Distance_secondary_roads"       : ("inverse", "Accessibility"),
    # Economic - closer to a centrality, or brighter at night, is more suitable
    "Distance_first_order_centrality": ("inverse", "Economic"),
    "Distance_ports"                 : ("inverse", "Economic"),   # if ever retained
    "night_lights_2025"              : ("direct",  "Economic"),
    # Urban structure - closer to the existing city is more suitable
    "distance_urban_2025"            : ("inverse", "Urban structure"),   # RAW
    "Distance_major_urban_equipment" : ("inverse", "Urban structure"),
    "Distance_populated_settlements" : ("inverse", "Urban structure"),
    # Planning
    "Distance_planned_expansion"     : ("inverse",        "Planning"),
    "Binary_planning_priority"       : ("binary",         "Planning"),
    "Planning_restriction_areas"     : ("binary_inverse", "Planning"),
    # Socioeconomic
    "Population_2022"                : ("direct", "Socioeconomic"),      # RAW
    # Environment - farther from protected land is more suitable
    "Distance_protected_areas"       : ("direct",         "Environment"),
    "Environmental_restriction_areas": ("binary_inverse", "Environment"),
    "Flood_susceptibility"           : ("categorical",    "Environment"),
    # Topography - flatter and lower is more suitable
    "DEM_elevation"                  : ("inverse", "Topography"),
    "DEM_slope"                      : ("inverse", "Topography"),
}

# Earlier years of a DYNAMIC driver, normalized even though Phase A screens only
# the latest year. Substep 8 trains on 2010->2020 and must read the matching
# earlier year, otherwise the model would see post-2020 information (leakage).
PERIOD_MATCHED_EXTRA = {
    "night_lights_2012": ("direct", "Economic"),
    "night_lights_2020": ("direct", "Economic"),
}

# Drivers whose years must share ONE scale. Min-max scaling each year on its
# own range maps the same radiance to different values in training (2012) and
# prediction (2025): the 2012 maximum is 97.9 and the 2025 maximum 201.4.
# The members of a group are therefore scaled on the pooled minimum and
# maximum of all their years, so a value means the same radiance in every
# period.
SHARED_SCALE_GROUPS = {
    "night_lights": ["night_lights_2012", "night_lights_2020", "night_lights_2025"],
}

# Ordinal flood reclass -> suitability. Single source of truth shared with the
# Phase A screen, so both phases score the flood classes identically.
# Classes absent from the map become NoData (class 0 is background).
CLASS_MAPS = {"Flood_susceptibility": SCORE_MAPS["flood_susceptibility"]}

# Suitability ramp: 0 = unsuitable (red) -> 1 = suitable (green)
SUIT = LinearSegmentedColormap.from_list("suit", ["#c0392b", "#f4e8c1", "#2e8b57"])


# =============================================================================
# PHASE B - CORE
# =============================================================================

def nodata_mask_of(data, nodata):
    """True where a cell is invalid. Identical rule to Phase A, so the screen
    and the normalization operate on exactly the same cells."""
    m = ~np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        m |= (data == nodata)
    m |= (np.abs(data) >= SENTINEL_THRESHOLD)
    if NEGATIVE_AS_NODATA:
        m |= (data < 0)
    return m


def normalize_array(data, nodata_mask, method, class_map=None, fixed_range=None):
    """Rescale one driver to 0-1 with its declared direction applied.

    Returns (normalized array with NaN outside the valid mask, original min,
    original max). Min-max is computed over valid cells only, so a sentinel or
    a NoData value can never stretch the scale. `fixed_range` = (min, max)
    imposes a shared scale (SHARED_SCALE_GROUPS) instead of the layer's own.
    """
    result = np.full(data.shape, np.nan, dtype=np.float32)
    valid = ~nodata_mask
    values = data[valid].astype(np.float64)

    if method == "binary":
        result[valid] = np.clip(values, 0, 1).astype(np.float32)
        return result, float(values.min()), float(values.max())

    if method == "binary_inverse":
        # Restriction layer: 1 = restricted -> 0 suitable; 0 = free -> 1
        result[valid] = (1.0 - np.clip(values, 0, 1)).astype(np.float32)
        return result, float(values.min()), float(values.max())

    if method == "categorical":
        # Explicit lookup; rounding makes it robust to float-coded class rasters
        rounded = np.rint(data).astype(np.int64)
        present = np.unique(rounded[valid])
        for cls, score in class_map.items():
            result[valid & (rounded == int(cls))] = score
        unmapped = [int(c) for c in present if int(c) not in class_map]
        if unmapped:
            out(f"      !  classes present but not in CLASS_MAPS (set to NoData): {unmapped}")
        return result, float(present.min()), float(present.max())

    vmin, vmax = (values.min(), values.max()) if fixed_range is None else fixed_range
    rng = vmax - vmin
    if rng == 0:
        result[valid] = 0.5          # a constant driver carries no information
    elif method == "inverse":
        result[valid] = (1.0 - (values - vmin) / rng).astype(np.float32)
    else:                            # direct
        result[valid] = ((values - vmin) / rng).astype(np.float32)
    return result, vmin, vmax


def save_normalized_raster(arr, profile, path):
    """Write a 0-1 driver as float32 with a NEGATIVE NoData (-9999), which the
    downstream masks treat as invalid along with any other negative value."""
    prof = profile.copy()
    prof.update(dtype="float32", count=1, nodata=NORM_NODATA, compress="lzw")
    a = arr.copy()
    a[np.isnan(a)] = NORM_NODATA
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a.astype(np.float32), 1)


def preview_png(arr, name, method, path):
    """Small per-driver preview so the direction can be eyeballed at a glance."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(arr, cmap=SUIT, vmin=0, vmax=1, interpolation="nearest")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Suitability (0-1)", fontsize=8)
    ax.set_title(f"{name}\n({method})", fontsize=9)
    ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def phase_b_normalization(in_dir, out_root, retained):
    """Rescale the retained drivers (plus the period-matched earlier years).

    `retained` is the list Phase A returns, so the two phases cannot drift.
    """
    separator("*")
    out("  PHASE B - DRIVER NORMALIZATION")
    separator("*")

    # Drivers to process: everything Phase A kept that has a declared direction,
    # followed by the earlier years Substep 8 needs for temporal matching.
    missing_rule = [d for d in retained if d not in DRIVER_RULES]
    if missing_rule:
        out(f"  !  retained but no DRIVER_RULES entry (skipped): {missing_rule}")
    plan = [(d, *DRIVER_RULES[d]) for d in retained if d in DRIVER_RULES]
    plan += [(d, m, c) for d, (m, c) in PERIOD_MATCHED_EXTRA.items()]

    Rr, Pv, F, T, Rp = (out_root / d for d in
                        ("Rasters", "Previews", "Figures", "Tables", "Report"))
    for d in (Rr, Pv, F, T, Rp):
        d.mkdir(parents=True, exist_ok=True)

    out("\n  PLAN")
    out(f"  {'Driver':<34}{'Method':<16}{'Category':<18}Role")
    out("  " + "-" * 78)
    for d, method, cat in plan:
        role = "RAW (not normalized)" if d in RAW_DRIVERS else "normalized"
        flag = "" if (in_dir / f"{d}.tif").exists() else "  [X FILE NOT FOUND]"
        out(f"  {d:<34}{method:<16}{cat:<18}{role}{flag}")

    # Pooled ranges for the shared-scale groups (read once, before scaling).
    shared_range = {}
    for grp, members in SHARED_SCALE_GROUPS.items():
        lo, hi = np.inf, -np.inf
        for m in members:
            src_m = in_dir / f"{m}.tif"
            if not src_m.exists():
                continue
            with rasterio.open(src_m) as s_m:
                a = s_m.read(1).astype(np.float64)
                v = a[~nodata_mask_of(a, s_m.nodata)]
            if v.size:
                lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
        if np.isfinite(lo) and np.isfinite(hi):
            for m in members:
                shared_range[m] = (lo, hi)
            out(f"  Shared scale '{grp}': [{lo:.2f}, {hi:.2f}] for {', '.join(members)}")

    out("\n  NORMALIZING")
    rows = []
    for d, method, cat in plan:
        src = in_dir / f"{d}.tif"
        if not src.exists():
            out(f"  X  {d}: file not found, skipped.")
            continue
        with rasterio.open(src) as s:
            data = s.read(1).astype(np.float64)
            profile, nodata = s.profile, s.nodata
        mask = nodata_mask_of(data, nodata)

        if d in RAW_DRIVERS:
            v = data[~mask]
            rows.append({"Driver": d, "Category": cat, "Method": method, "Role": "raw",
                         "Original_min": round(float(v.min()), 3),
                         "Original_max": round(float(v.max()), 3),
                         "Norm_min": np.nan, "Norm_max": np.nan, "Norm_mean": np.nan,
                         "Output_file": "(consumed raw by the Random Forest)"})
            out(f"  --  {d}: RAW, not normalized  (range [{v.min():.2f}, {v.max():.2f}])")
            continue

        cmap = CLASS_MAPS.get(d) if method == "categorical" else None
        norm, vmin, vmax = normalize_array(data, mask, method, cmap,
                                           fixed_range=shared_range.get(d))
        valid = norm[~np.isnan(norm)]
        out_r = Rr / f"{d}_normalized.tif"
        save_normalized_raster(norm, profile, out_r)
        preview_png(norm, d, method, Pv / f"{d}_preview.png")
        rows.append({"Driver": d, "Category": cat, "Method": method, "Role": "normalized",
                     "Original_min": round(float(vmin), 3), "Original_max": round(float(vmax), 3),
                     "Norm_min": round(float(valid.min()), 3),
                     "Norm_max": round(float(valid.max()), 3),
                     "Norm_mean": round(float(valid.mean()), 3),
                     "Scale": "shared across years" if d in shared_range else "own range",
                     "Output_file": out_r.name})
        out(f"  OK  {d:<34} {method:<14} [{vmin:.2f} -> {vmax:.2f}]  mean={valid.mean():.3f}")

    summary = pd.DataFrame(rows)
    n_norm = int((summary.Role == "normalized").sum())
    n_raw = int((summary.Role == "raw").sum())

    # ---- tables -------------------------------------------------------------
    summary.to_csv(T / "normalization_summary.csv", index=False)
    with pd.ExcelWriter(T / "normalization_summary.xlsx", engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Normalization", index=False)
    write_docx(T / "Normalization_Tables.docx",
               [("Table 7.6. Driver normalization summary (method, direction and range).",
                 summary.drop(columns="Output_file"))])
    out(f"\n  Saved tables -> {T}")

    # ---- overview figure (normalized drivers only) --------------------------
    norm_rows = [r for r in rows if r["Role"] == "normalized"]
    ncols = 4
    nrows = (len(norm_rows) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.3, nrows * 3.0))
    axes = np.atleast_1d(axes).flatten()
    im = None
    for ax, r in zip(axes, norm_rows):
        with rasterio.open(Rr / r["Output_file"]) as s:
            d = s.read(1).astype(np.float32)
            d[d == s.nodata] = np.nan
        im = ax.imshow(d, cmap=SUIT, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{r['Driver']}\n({r['Method']})", fontsize=7.5)
        ax.axis("off")
    for ax in axes[len(norm_rows):]:
        ax.axis("off")
    cax = fig.add_axes([0.25, -0.02, 0.5, 0.015])
    fig.colorbar(im, cax=cax, orientation="horizontal").set_label(
        "Suitability (0 = unsuitable, 1 = suitable)", fontsize=9)
    fig.suptitle("Normalized urban-suitability drivers", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    files = save_fig(fig, F / "normalized_drivers_overview")
    out(f"  Saved figure -> {', '.join(files)}")

    # ---- report -------------------------------------------------------------
    lines = ["DRIVER NORMALIZATION (PHASE B) - REPORT", "=" * 60,
             f"Run: {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Input: {in_dir}", f"Output: {out_root}",
             f"Normalized drivers: {n_norm} | consumed raw: {n_raw}", "",
             "Normalized (0-1, direction applied):"]
    lines += [f"  {r['Driver']:<34} {r['Method']:<14} {r['Category']}"
              for r in rows if r["Role"] == "normalized"]
    lines += ["", "Consumed raw by the Random Forest (not rescaled):"]
    lines += [f"  {r['Driver']:<34} {r['Category']}" for r in rows if r["Role"] == "raw"]
    lines += ["", "NEXT: Substep 8 (transition potential). Point NORM_DIR at",
              f"  {Rr}",
              "and read the RAW drivers from Data/Processed_Raster."]
    (Rp / "normalization_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (Rp / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    out(f"  Saved report -> {Rp / 'normalization_report.txt'}")
    out(f"\n  PHASE B COMPLETE - {n_norm} normalized rasters + {n_raw} raw drivers.")
    return summary


# =============================================================================
# ENTRY POINT - Phase A then Phase B, in one run
# =============================================================================

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Substep 7 - driver evaluation: multicollinearity screening "
                    "then normalization to a 0-1 suitability scale.")
    ap.add_argument("--input", type=Path, default=INPUT_DIR,
                    help="folder holding the candidate driver rasters")
    ap.add_argument("--screen-output", type=Path, default=OUTPUT_ROOT,
                    help="where Phase A writes (default Results/S07_Driver_screening/Screening)")
    ap.add_argument("--norm-output", type=Path, default=NORM_OUTPUT_ROOT,
                    help="where Phase B writes (default Results/S07_Driver_screening/Normalization)")
    ap.add_argument("--list-only", action="store_true",
                    help="print the candidate selection and stop (dry run)")
    ap.add_argument("--skip-screening", action="store_true",
                    help="reuse the existing Phase A hand-off and run Phase B only")
    args = ap.parse_args()

    if args.skip_screening:
        handoff = args.screen_output / "Handoff" / "retained_drivers.json"
        if not handoff.exists():
            sys.exit(f"  X  --skip-screening needs an existing hand-off: {handoff}")
        payload = json.loads(handoff.read_text(encoding="utf-8"))
        retained = [r["driver"] for r in payload.get("retained", [])]
        out(f"  Reusing Phase A hand-off: {len(retained)} retained drivers")
    else:
        retained = phase_a_screening(args.input, args.screen_output,
                                     list_only=args.list_only)
        if args.list_only or retained is None:
            return

    phase_b_normalization(args.input, args.norm_output, retained)

    separator()
    out("  SUBSTEP 7 COMPLETE - driver evaluation finished.")
    separator()
    out(f"  Screening : {args.screen_output}")
    out(f"  Normalized: {args.norm_output}")
    out("  NEXT: Substep 8 - Random Forest transition potential.")


if __name__ == "__main__":
    main()
