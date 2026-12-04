"""
=============================================================================
SUBSTEP 9 - CA-MARKOV CALIBRATION AND SIMULATION VALIDATION
Demand calibration and annual allocation, back-cast validation
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
  Turns the Random Forest transition potential into an actual simulated city.
  The Markov side fixes HOW MUCH land converts, the cellular automaton fixes
  WHERE it goes, and the whole assembled machine is then scored by simulating
  a period whose outcome is already known.

  The script also EXPORTS the simulation engine: Substeps 10 and 11 and the
  sensitivity analysis import `simulate_period` and its helpers from this
  module, so the forecast runs the very loop that was validated here -
  identical by construction rather than by two copies staying in agreement.

EXECUTION ORDER
      conda activate thesis_geospatial
      python s7_driver_screening.py
      python s8_RF_transition_potential.py
      python s9_CA_markov_calibration.py     # this script
      python s10_forecast.py
  Optional switches: --input / --norm / --model / --output

INPUT DATASETS
  Results/S08_Transition_potential/Model/rf_model.joblib   fitted model + feature order
  Results/S07_Driver_screening/Normalization/Rasters/      normalized static
                                                           drivers and
                                                           period-matched lights
  Data/Processed_Raster/
        binary_urban_<year>.tif        observed urban extent (baseline + truth)
        Population_<year>.tif          raw, period-matched
        Planning_restriction_areas.tif, Environmental_restriction_areas.tif

OUTPUTS   Results/S09_CA_Markov_calibration/
      Rasters/  simulated_urban_<TARGET_YEAR>.tif      simulated extent
                ca_markov_agreement_<...>.tif          hit / miss / false alarm
      Tables/   calibration parameters, validation metrics, annual allocation
                (.xlsx + academic .docx + .csv)
      Figures/  agreement map, simulated-vs-observed comparison, allocation
                trajectory (600 dpi png + vector pdf)
      Report/   text report + run log

THE TWO HALVES OF A CA-MARKOV MODEL
  QUANTITY   (how much land converts) comes from the Markov side: the observed
             annual non-urban -> urban transition rate.
  ALLOCATION (where it goes) comes from the CA side: the RF transition
             potential, modulated by a neighbourhood factor, over a candidate
             pool that the hard constraints have already been removed from.

WHY THE LOOP IS ANNUAL AND DYNAMIC
  Distance-to-urban is recomputed every simulated year and the RF potential is
  rebuilt from it, so newly urbanised cells raise the attractiveness of their
  surroundings the following year. A single-shot allocation cannot produce that
  feedback and would under-represent the edge growth that has dominated
  Guayaquil since 2020.

THE NEIGHBOURHOOD FACTOR
      combined = potential * (NBR_BASE + (1 - NBR_BASE) * neighbour_fraction)
  NBR_BASE is the floor a cell with no urban neighbours still receives. At 0,
  growth could only ever occur adjacent to existing development; at 0.20 some
  leapfrog remains possible, which matches the observed record.

WHY THE CALIBRATION WINDOW ENDS WHERE THE SIMULATION BEGINS
  The Markov rate is measured on CALIB_YEAR_1 -> CALIB_YEAR_2 and the
  simulation runs BASELINE_YEAR -> TARGET_YEAR. The calibration interval sits
  entirely OUTSIDE the window being simulated, so the model is never handed the
  answer it is being scored on.

SCENARIO LEVERS ARE OFF HERE, ON PURPOSE
  A back-cast has to reproduce what actually happened, and no new planning or
  infrastructure policy was in force over the simulated window. Applying a
  lever would turn the validation into a counterfactual and the accuracy
  figures would mean nothing.

METRICS
  Overall Accuracy  agreement over the whole study area. Runs very high in any
                    mostly-static landscape and must never be reported alone.
  Kappa             agreement corrected for what chance alone would achieve.
  Figure of Merit   restricted to NEW growth inside the candidate area, the
                    only part the model actually had to get right.

SOFTWARE
  Conda environment thesis_geospatial (environment.yml): Python 3.14
  with numpy, scipy, pandas, scikit-learn, joblib, rasterio, gdal, matplotlib,
  openpyxl and python-docx. Folders and figure export come from
  thesis_config.py.

REPRODUCIBILITY
  Every path, year and CA parameter is a named constant in the CONFIGURATION
  section. The allocation is deterministic (a rank of the combined surface),
  so no random seed is required; the only stochastic component of the pipeline
  is the forest, whose seed is fixed in Substep 8.
=============================================================================
"""

import argparse
import datetime as dt
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def _configure_gdal_env():
    """Point GDAL/PROJ at the active conda environment and quiet the
    'GDAL_DATA is not defined' warning. Real errors still raise."""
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
from thesis_config import (RASTER_DIR, NORM_DIR, MODEL_PATH, results_dir,
                           study_area_mask, save_fig as _export_fig)
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt, uniform_filter
from sklearn.metrics import accuracy_score, cohen_kappa_score

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

# Folders come from thesis_config.py. They are re-exported from here because
# s10, s11, s12 and the sensitivity analysis import them from this module.

OUTPUT_ROOT = results_dir(9)        # Results/S09_CA_Markov_calibration

# --- Simulation window -----------------------------------------------------
BASELINE_YEAR = 2020     # the simulation starts from this observed extent
TARGET_YEAR   = 2025     # and runs forward to here, where truth is known
CALIB_YEAR_1  = 2010     # Markov calibration interval start (outside the
CALIB_YEAR_2  = 2020     # simulated window, so the answer is never handed over)

# --- Predictors (MUST match the Substep 8 training order exactly) ------------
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
NIGHTLIGHT_BY_BASELINE = {2010: "night_lights_2012", 2020: "night_lights_2020",
                          2025: "night_lights_2025"}
POPULATION_BY_BASELINE = {2010: "Population_2010", 2020: "Population_2022",
                          2025: "Population_2022"}

# Feature labels appended after the static block, in this order.
FEATURE_DISTANCE_URBAN = "Distance_urban"
FEATURE_NIGHTLIGHTS    = "Nighttime_lights"
FEATURE_POPULATION     = "Population"

# --- Constraints -----------------------------------------------------------
URBAN_BASELINE_PREFIX   = "binary_urban"
CONSTRAINT_RESTRICTIONS = ["Planning_restriction_areas",
                           "Environmental_restriction_areas"]

# --- Null benchmarks -------------------------------------------------------
# A simulated map scored only against the observed map cannot show that the
# model adds anything: in a mostly static landscape almost any allocation
# scores well. The nulls receive the SAME initial map, the SAME candidate pool
# and the SAME quantity, so the only thing that differs is where the cells go.
BENCHMARK_DRAWS = 5        # random draws averaged for the random null
BENCHMARK_SEED  = 42       # fixes those draws

# --- Cellular automaton parameters -----------------------------------------
NEIGHBORHOOD_SIZE = 3      # 3x3 Moore neighbourhood
NBR_BASE          = 0.20   # floor for a cell with no urban neighbour
PREDICT_CHUNK_CELLS = 500_000   # bounds memory when scoring the candidate pool

# --- Raster conventions ----------------------------------------------------
SENTINEL_THRESHOLD = 1e15
SIM_NODATA         = 255

# --- Figure styling (identical across every thesis script) -----------------
INK, MUTED, GRID = "#222222", "#6b7280", "#e5e7eb"
C_PERSIST, C_NEW, C_HIT, C_MISS, C_FALSE = "#9aa7b1", "#c0392b", "#2e8b57", "#c0392b", "#e0a526"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.8, "axes.titlesize": 12,
                     "axes.titleweight": "bold"})

LOG_LINES = []


# =============================================================================
# SECTION 2 - LOGGING AND EXPORT HELPERS
# =============================================================================

def out(text=""):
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
    """Booktabs rules: thick top, thin under the header, thick bottom."""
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
# SECTION 3 - DATA LOADING AND MASKS
# =============================================================================

def read_clean(path, as_int=False):
    """Read band 1 and mask every invalid cell (non-finite, NoData, undeclared
    sentinel, negative) to NaN - the identical rule used in Substeps 7 and 8, so
    every stage of the pipeline sees the same cells."""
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
    p = norm_dir / f"{stem}_normalized.tif"
    if not p.exists():
        raise FileNotFoundError(f"Normalized predictor not found: {p}\n"
                                f"      Run s7_driver_screening.py first.")
    return p


def find_raw(stem, raster_dir):
    for ext in (".tif", ".tiff"):
        p = raster_dir / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Raster not found in {raster_dir}: {stem}")


def build_restriction_mask(shape, raster_dir):
    """Restrictions only - this does NOT exclude existing urban land.

    Used to measure the historical transition RATE over the full urbanisable
    landscape; excluding the baseline urban extent here would wrongly remove
    the very cells that transitioned.
    """
    restriction = np.zeros(shape, dtype=bool)
    for stem in CONSTRAINT_RESTRICTIONS:
        r, _ = read_clean(find_raw(stem, raster_dir), as_int=True)
        restriction |= (r == 1)
    return restriction


def base_candidate_static(valid, raster_dir):
    """Urbanisable land ignoring urban status: valid AND not restricted."""
    return valid & (~build_restriction_mask(valid.shape, raster_dir))


def load_static(baseline_year, raster_dir, norm_dir):
    """Load the static predictors plus the period-matched population and
    nighttime-lights layers for a given baseline year.

    Returns feats, static_stack, night_layer, pop_layer, profile, valid, pixel_res
    """
    stems = list(STATIC_PREDICTORS)
    static_stack = None
    ref_profile = ref_shape = None
    for i, stem in enumerate(stems):
        data, profile = read_clean(find_norm(stem, norm_dir))
        if static_stack is None:
            ref_profile, ref_shape = profile, data.shape
            static_stack = np.empty((len(stems),) + ref_shape, dtype=np.float32)
        elif data.shape != ref_shape:
            raise ValueError(f"Shape mismatch: {stem}")
        static_stack[i] = data
        del data

    pop_stem = POPULATION_BY_BASELINE[baseline_year]
    nl_stem = NIGHTLIGHT_BY_BASELINE[baseline_year]
    pop_layer, _ = read_clean(find_raw(pop_stem, raster_dir))
    night_layer, _ = read_clean(find_norm(nl_stem, norm_dir))
    pixel_res = abs(ref_profile["transform"].a)

    valid = np.ones(ref_shape, dtype=bool)
    for i in range(static_stack.shape[0]):
        valid &= np.isfinite(static_stack[i])
    valid &= np.isfinite(pop_layer) & np.isfinite(night_layer)
    # Study-area layers that are not predictors (flood susceptibility), so the
    # modelled cells match Substep 8 and the thesis run.
    valid &= study_area_mask(raster_dir, ref_shape)

    out(f"  Static predictors loaded for baseline {baseline_year}")
    out(f"    Population   : {pop_stem}")
    out(f"    Night lights : {nl_stem}")
    return stems, static_stack, night_layer, pop_layer, ref_profile, valid, pixel_res


# =============================================================================
# SECTION 4 - SIMULATION ENGINE  (imported by Substeps 10 and 11)
# =============================================================================

def dynamic_distance(sim_urban, pixel_res):
    """Distance in metres from every cell to the nearest CURRENTLY simulated
    urban cell. Recomputed each simulated year so that new development makes
    its surroundings more attractive in the following year."""
    dist_px = distance_transform_edt(~sim_urban)   # EDT measures distance to zeros
    return (dist_px * pixel_res).astype(np.float32)


def make_feature_names(static_feats):
    """The model's feature order: the static block, then the three
    period-matched drivers. Kept in one place so every caller agrees."""
    return list(static_feats) + [FEATURE_DISTANCE_URBAN, FEATURE_NIGHTLIGHTS,
                                 FEATURE_POPULATION]


def allocate_work_stack(static_stack, night_layer, pop_layer):
    """Preallocate the feature stack used every simulated year.

    The static block, nighttime lights and population never change during a
    simulation, so they are written once; only the distance layer is refreshed
    each year. Rebuilding the whole stack annually (as a list + np.stack would)
    allocates a fresh full-grid copy every iteration for no numerical gain.
    """
    n_static = static_stack.shape[0]
    work = np.empty((n_static + 3,) + static_stack.shape[1:], dtype=np.float32)
    work[:n_static] = static_stack
    work[n_static + 1] = night_layer      # slot n_static is the dynamic distance
    work[n_static + 2] = pop_layer
    return work, n_static


def assemble_potential(rf, train_feats, feats, work, candidate,
                       chunk=PREDICT_CHUNK_CELLS):
    """RF transition potential for the current simulated conditions.

    Only candidate cells are scored - every other cell has zero potential by
    construction, because the constraints already removed it from the pool.
    Scoring happens in bounded chunks purely to cap memory; the forest is
    deterministic, so the values are unaffected.
    """
    if feats != train_feats:
        raise ValueError(f"Feature order mismatch:\n  model: {train_feats}\n"
                         f"  here : {feats}")
    flat = work.reshape(work.shape[0], -1)
    cand_idx = np.flatnonzero(candidate.ravel())
    proba = np.empty(len(cand_idx), dtype=np.float32)
    for start in range(0, len(cand_idx), chunk):
        sl = cand_idx[start:start + chunk]
        proba[start:start + len(sl)] = rf.predict_proba(flat[:, sl].T)[:, 1]
    potential = np.zeros(candidate.shape, dtype=np.float32)
    potential.ravel()[cand_idx] = np.clip(proba, 0, 1)
    return potential


def simulate_period(rf, train_feats, static_feats, static_stack, *,
                    night_layer, pop_layer, base_cand, sim_urban,
                    n_new, n_years, pixel_res, verbose=True):
    """Allocate n_new cells over n_years, one simulated year at a time.

    Each year: distance-to-urban is recomputed from the current simulated
    extent, the RF potential is rebuilt from it, the neighbourhood factor is
    applied, and the highest-scoring cells are urbanised. The candidate pool
    depletes as land is consumed.

    This is the SINGLE implementation of the loop. Substep 10 imports it, so the
    forecast and this validation share one engine by construction; Substep 11
    and the sensitivity analysis reuse its components.

    Returns (sim_urban, annual_log) where annual_log records the cells added
    and the remaining pool for each simulated year.
    """
    feats = make_feature_names(static_feats)
    work, n_static = allocate_work_stack(static_stack, night_layer, pop_layer)

    remaining = int(n_new)
    per_year = int(np.ceil(n_new / max(n_years, 1)))
    annual_log = []

    for yr in range(n_years):
        if remaining <= 0:
            break
        candidate = base_cand & (~sim_urban)

        work[n_static] = dynamic_distance(sim_urban, pixel_res)      # DYNAMIC
        potential = assemble_potential(rf, train_feats, feats, work, candidate)

        # Neighbourhood factor: a cell surrounded by urban land is far more
        # likely to convert, but NBR_BASE keeps some leapfrog possible.
        nbr_frac = uniform_filter(sim_urban.astype(np.float32),
                                  size=NEIGHBORHOOD_SIZE, mode="constant")
        combined = potential * (NBR_BASE + (1.0 - NBR_BASE) * nbr_frac)
        combined[~candidate] = -1.0        # never pick a non-candidate

        k = int(min(per_year, remaining, int(candidate.sum())))
        if k <= 0:
            break
        top_idx = np.argpartition(combined.ravel(), -k)[-k:]
        sim_urban.ravel()[top_idx] = True
        remaining -= k

        pool_left = int((base_cand & ~sim_urban).sum())
        annual_log.append({"Simulated year": yr + 1, "Cells added": k,
                           "Cumulative allocated": int(n_new - remaining),
                           "Candidate pool remaining": pool_left})
        if verbose:
            out(f"    Year {yr + 1}/{n_years}: +{k:,} cells "
                f"(allocated {n_new - remaining:,}/{n_new:,}, pool {pool_left:,})")

    return sim_urban, annual_log


# =============================================================================
# SECTION 5 - DEMAND CALIBRATION (the Markov half)
# =============================================================================

def markov_annual_rate(y1, y2, valid, raster_dir, verbose=True):
    """Annual non-urban -> urban transition probability over y1 -> y2.

    Measured across the full urbanisable landscape rather than a baseline
    candidate pool, because a pool defined at y1 would exclude exactly the
    cells that went on to transition. The interval probability is converted to
    an annual rate with a compound (not linear) discount, which is what makes
    the quantity consistent when the loop steps year by year.
    """
    b1, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{y1}", raster_dir), as_int=True)
    b2, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{y2}", raster_dir), as_int=True)
    urbanizable = valid & base_candidate_static(valid, raster_dir) & (b1 == 0)
    transitioned = urbanizable & (b2 == 1)

    n_urb, n_trans = int(urbanizable.sum()), int(transitioned.sum())
    interval_p = n_trans / max(n_urb, 1)
    annual = 1.0 - (1.0 - interval_p) ** (1.0 / (y2 - y1))

    if verbose:
        out(f"  Markov calibration {y1}->{y2}")
        out(f"    Urbanizable cells : {n_urb:,}")
        out(f"    Transitioned      : {n_trans:,}")
        out(f"    Interval P = {interval_p:.5f} -> annual rate = {annual:.5f}")
    return annual, n_urb, n_trans, interval_p


def cells_per_person(y1, y2, pop_totals, valid, raster_dir, verbose=True):
    """Historical new-urban cells per additional resident (land-per-capita).

    The demand calibration for the population narrative, measured over the
    urbanisable landscape so that growth into restricted land is not credited
    to the population relationship. Defined here, beside the Markov rate,
    because Substep 10 and the Substep 11 scenario runner must both calibrate demand
    from exactly the same measurement.
    """
    b1, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{y1}", raster_dir), as_int=True)
    b2, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{y2}", raster_dir), as_int=True)
    urbanisable = base_candidate_static(valid, raster_dir)
    new_cells = int(np.sum((b1 == 0) & (b2 == 1) & urbanisable))
    dpop = pop_totals[y2] - pop_totals[y1]
    cpp = new_cells / dpop
    if verbose:
        out(f"  Land-per-capita {y1}->{y2}: {new_cells:,} new cells / "
            f"{dpop:,} people = {cpp:.5f} cells/person")
    return cpp, new_cells, dpop


# =============================================================================
# SECTION 6 - VALIDATION (the back-cast score)
# =============================================================================

def validate(sim_urban, baseline_urban, candidate, valid, raster_dir):
    """Score the simulated TARGET_YEAR map against the observed one."""
    actual_raw, _ = read_clean(
        find_raw(f"{URBAN_BASELINE_PREFIX}_{TARGET_YEAR}", raster_dir), as_int=True)
    actual = (actual_raw == 1)

    # Whole-map agreement across the valid study area
    sim_v = sim_urban[valid].astype(int)
    act_v = actual[valid].astype(int)
    oa = accuracy_score(act_v, sim_v)
    kappa = cohen_kappa_score(act_v, sim_v)

    # Change-focused Figure of Merit: NEW growth only, inside the candidate area
    ref_change = actual & (~baseline_urban) & candidate
    sim_change = sim_urban & (~baseline_urban) & candidate
    hits = int(np.sum(ref_change & sim_change))
    misses = int(np.sum(ref_change & ~sim_change))
    false_alarms = int(np.sum(sim_change & ~ref_change))
    fom = 100.0 * hits / max(hits + misses + false_alarms, 1)

    out(f"  Overall accuracy (whole map): {oa:.4f}")
    out(f"  Kappa                       : {kappa:.4f}")
    out(f"  Change hits / misses / false: {hits:,} / {misses:,} / {false_alarms:,}")
    out(f"  Figure of Merit (change)    : {fom:.1f}%")

    agree = np.zeros(valid.shape, dtype=np.int32)
    agree[ref_change & sim_change] = 1
    agree[ref_change & ~sim_change] = 2
    agree[sim_change & ~ref_change] = 3

    return dict(oa=oa, kappa=kappa, hits=hits, misses=misses,
                false_alarms=false_alarms, fom=fom, agree=agree, actual=actual)


# =============================================================================
# SECTION 6B - NULL BENCHMARKS
# =============================================================================
# Hypothesis RH1 asks whether the hybrid model locates growth better than
# proximity to the existing edge. Answering it needs allocations of the SAME
# quantity into the SAME candidate pool, so that quantity disagreement is zero
# by construction and the whole difference is locational. Three nulls are
# scored: random allocation, the nearest-edge ranking, and (added December
# 2026) a proximity CA that runs the hybrid's own loop with a distance-only
# potential - the strongest of the three, because it shares everything with
# the hybrid except the Random Forest.


def change_metrics(sim_urban, baseline_urban, candidate, actual, label):
    """Hits, misses, false alarms and the agreement budget for one allocation.

    Quantity disagreement is |F - M|, the part of the error explained purely by
    simulating a different AMOUNT of change; allocation disagreement is the
    remainder, 2*min(F, M), which is the part explained by putting the right
    amount in the wrong place (Pontius and Millones, 2011). The two sum to
    F + M, so an allocation given the observed quantity has zero quantity
    disagreement and its whole error is locational.
    """
    ref_change = actual & (~baseline_urban) & candidate
    sim_change = sim_urban & (~baseline_urban) & candidate
    hits = int(np.sum(ref_change & sim_change))
    misses = int(np.sum(ref_change & ~sim_change))
    false_alarms = int(np.sum(sim_change & ~ref_change))
    denom = hits + misses + false_alarms
    return dict(
        allocation=label,
        allocated=hits + false_alarms,
        hits=hits, misses=misses, false_alarms=false_alarms,
        fom=100.0 * hits / max(denom, 1),
        quantity_disagreement=abs(false_alarms - misses),
        allocation_disagreement=2 * min(false_alarms, misses),
    )


def allocate_nearest_edge(base_cand, baseline_urban, n_new, pixel_res, rng):
    """Proximity null: convert the n_new candidate cells closest to the edge.

    This is the benchmark RH1 is tested against. It uses no predictor, no
    forest and no neighbourhood rule - only distance to the baseline urban
    extent - so beating it is the minimum evidence that the transition model
    contributes locational information of its own.

    Distances on a 30 m grid take few distinct values (30, 42.4, 60 m ...), so
    many cells tie at the cut-off distance: in the 2020-2025 test every one of
    the 20,971 cells at 30 m ties, and the quantity is drawn from among them.
    Ties are therefore broken at random (rng), and run_benchmarks averages
    several draws, as it does for the random null. Leaving the choice to
    np.argpartition would pick the tied cells by their position in the array,
    which differs between platforms and has no spatial meaning.
    """
    candidate = base_cand & (~baseline_urban)
    dist = dynamic_distance(baseline_urban, pixel_res)
    cand_idx = np.flatnonzero(candidate.ravel())
    k = int(min(n_new, cand_idx.size))
    d = dist.ravel()[cand_idx]
    order = np.lexsort((rng.random(cand_idx.size), d))   # distance, then random
    chosen = cand_idx[order[:k]]
    sim = baseline_urban.copy()
    sim.ravel()[chosen] = True
    return sim


def allocate_proximity_ca(base_cand, baseline_urban, n_new, n_years, pixel_res, rng):
    """Stronger proximity null: the hybrid's own CA loop without the forest.

    The nearest-edge null ranks cells by distance alone and draws at random
    among the ~21,000 cells tied at 30 m, so it ignores how much urban land
    surrounds a cell. This benchmark gives proximity every advantage the
    hybrid model has except the Random Forest: the same annual loop, the same
    yearly quota, distance-to-urban recomputed every simulated year, and the
    same neighbourhood factor (NEIGHBORHOOD_SIZE, NBR_BASE). Only the
    potential differs - a monotone function of distance to the current urban
    edge, 1 / (1 + d / cell size), instead of the RF probability. Cells still
    tied on distance and neighbourhood are ordered at random (rng).

    Beating it is therefore evidence that the forest adds locational skill
    beyond proximity and neighbourhood, which is what RH1 asks.
    """
    sim = baseline_urban.copy()
    remaining = int(n_new)
    per_year = int(np.ceil(n_new / max(n_years, 1)))
    for _ in range(n_years):
        if remaining <= 0:
            break
        candidate = base_cand & (~sim)
        cand_idx = np.flatnonzero(candidate.ravel())
        k = int(min(per_year, remaining, cand_idx.size))
        if k <= 0:
            break
        dist = dynamic_distance(sim, pixel_res)
        potential = 1.0 / (1.0 + dist / pixel_res)
        nbr_frac = uniform_filter(sim.astype(np.float32),
                                  size=NEIGHBORHOOD_SIZE, mode="constant")
        combined = potential * (NBR_BASE + (1.0 - NBR_BASE) * nbr_frac)
        score = combined.ravel()[cand_idx]
        order = np.lexsort((rng.random(cand_idx.size), -score))  # score, then random
        sim.ravel()[cand_idx[order[:k]]] = True
        remaining -= k
    return sim


def allocate_random(base_cand, baseline_urban, n_new, rng):
    """Chance null: convert n_new candidate cells drawn uniformly at random."""
    candidate = base_cand & (~baseline_urban)
    cand_idx = np.flatnonzero(candidate.ravel())
    k = int(min(n_new, cand_idx.size))
    chosen = rng.choice(cand_idx, k, replace=False)
    sim = baseline_urban.copy()
    sim.ravel()[chosen] = True
    return sim


def pattern_metrics(start_urban, end_urban, valid, pixel_res):
    """Expansion type and urban form of one map pair, for pattern validation.

    New cells are classed by their urban neighbours on the START map, with the
    rule of Section 4.2 (5-8 infill, 1-4 edge expansion, 0 leapfrog), and the
    END map is described by its patch count (eight-cell connectivity) and its
    landscape shape index (Equation 4.2, 0.25 E / sqrt(A)). The same function
    is applied to the observed and to the simulated 2025 maps, so differences
    reflect the allocation, not the processing.
    """
    from scipy.ndimage import convolve, label as ndi_label
    k = np.ones((3, 3), dtype=np.int16)
    k[1, 1] = 0
    nb = convolve(start_urban.astype(np.int16), k, mode="constant")
    new = end_urban & ~start_urban & valid
    n = int(new.sum())
    b = end_urban & valid
    e = int(np.sum((b[:, :-1] != b[:, 1:]) & valid[:, :-1] & valid[:, 1:]))
    e += int(np.sum((b[:-1, :] != b[1:, :]) & valid[:-1, :] & valid[1:, :]))
    area_m2 = float(b.sum()) * pixel_res ** 2
    pct = (lambda m: round(100.0 * int((new & m).sum()) / n, 1)) if n else (lambda m: np.nan)
    return {"New urban cells": n,
            "Infill (%)": pct(nb >= 5),
            "Edge expansion (%)": pct((nb >= 1) & (nb <= 4)),
            "Leapfrog (%)": pct(nb == 0),
            "Urban patches, end map": int(ndi_label(b, structure=np.ones((3, 3)))[1]),
            "Landscape shape index, end map": round(0.25 * e * pixel_res / np.sqrt(area_m2), 2)}


def run_benchmarks(rf, train_feats, static_feats, static_stack, night_layer,
                   pop_layer, base_cand, baseline_urban, candidate, actual,
                   pixel_res, n_years, n_observed, n_estimated):
    """Score the model and the nulls, at the observed and estimated quantities.

    Two quantities are reported because they answer different questions. At the
    OBSERVED quantity the comparison is purely locational and is the test of
    RH1. At the ESTIMATED quantity the model carries its own demand error as
    well, which is the honest score for the complete forecasting procedure.
    """
    rows = []
    rng = np.random.default_rng(BENCHMARK_SEED)

    out(f"  Observed candidate-pool conversions : {n_observed:,}")
    out(f"  Quantity the calibrated demand asked: {n_estimated:,}")

    # --- quantity-controlled model run (the RH1 test) ----------------------
    out("\n  Quantity-controlled simulation (observed quantity)")
    sim_qc, _ = simulate_period(
        rf, train_feats, static_feats, static_stack,
        night_layer=night_layer, pop_layer=pop_layer, base_cand=base_cand,
        sim_urban=baseline_urban.copy(), n_new=n_observed, n_years=n_years,
        pixel_res=pixel_res, verbose=False)
    rows.append(change_metrics(sim_qc, baseline_urban, candidate, actual,
                               "Hybrid RF-CA (observed quantity)"))

    # --- stronger proximity null: same CA loop, distance-only potential ----
    out("  Proximity CA null (distance-only potential, same CA loop)")
    prox_rng = np.random.default_rng(BENCHMARK_SEED)
    prox_draws = [change_metrics(
        allocate_proximity_ca(base_cand, baseline_urban, n_observed, n_years,
                              pixel_res, prox_rng),
        baseline_urban, candidate, actual, "prox") for _ in range(BENCHMARK_DRAWS)]
    rows.append({k: (float(np.mean([d[k] for d in prox_draws])) if k != "allocation"
                     else f"Proximity CA null, mean of {BENCHMARK_DRAWS} tie-breaks "
                          f"(observed quantity)")
                 for k in prox_draws[0]})

    # --- the nearest-edge and random nulls at the same quantity -------------
    def mean_of(draws, label):
        return {k: (float(np.mean([d[k] for d in draws])) if k != "allocation"
                    else label) for k in draws[0]}

    edge_rng = np.random.default_rng(BENCHMARK_SEED)
    rows.append(mean_of([change_metrics(
        allocate_nearest_edge(base_cand, baseline_urban, n_observed, pixel_res, edge_rng),
        baseline_urban, candidate, actual, "edge") for _ in range(BENCHMARK_DRAWS)],
        f"Nearest-edge null, mean of {BENCHMARK_DRAWS} tie-breaks (observed quantity)"))

    draws = [change_metrics(
        allocate_random(base_cand, baseline_urban, n_observed, rng),
        baseline_urban, candidate, actual, "random") for _ in range(BENCHMARK_DRAWS)]
    mean_row = {k: (float(np.mean([d[k] for d in draws])) if k != "allocation"
                    else f"Random null, mean of {BENCHMARK_DRAWS} (observed quantity)")
                for k in draws[0]}
    rows.append(mean_row)

    # --- the nearest-edge null at the model's own estimated quantity -------
    rows.append(mean_of([change_metrics(
        allocate_nearest_edge(base_cand, baseline_urban, n_estimated, pixel_res, edge_rng),
        baseline_urban, candidate, actual, "edge") for _ in range(BENCHMARK_DRAWS)],
        f"Nearest-edge null, mean of {BENCHMARK_DRAWS} tie-breaks (estimated quantity)"))

    for r in rows:
        out(f"    {r['allocation']:<46s} FoM {r['fom']:5.2f}%  "
            f"(H {int(r['hits']):,} / M {int(r['misses']):,} / F {int(r['false_alarms']):,})")
    return pd.DataFrame(rows), sim_qc


# =============================================================================
# SECTION 7 - FIGURES
# =============================================================================

def fig_agreement(metrics, base):
    disp = metrics["agree"].astype(float)
    disp[disp == 0] = np.nan
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.imshow(disp, cmap=ListedColormap([C_HIT, C_MISS, C_FALSE]), vmin=1, vmax=3,
              interpolation="nearest")
    ax.set_title(f"CA-Markov back-cast agreement, {BASELINE_YEAR}-{TARGET_YEAR}\n"
                 f"Kappa = {metrics['kappa']:.3f} | Figure of Merit = {metrics['fom']:.1f}%",
                 loc="left", fontsize=11.5)
    ax.axis("off")
    ax.legend(handles=[Patch(facecolor=C_HIT, label=f"Hit ({metrics['hits']:,})"),
                       Patch(facecolor=C_MISS, label=f"Miss ({metrics['misses']:,})"),
                       Patch(facecolor=C_FALSE,
                             label=f"False alarm ({metrics['false_alarms']:,})")],
              loc="lower center", ncol=3, frameon=False, fontsize=9,
              bbox_to_anchor=(0.5, -0.04))
    return save_fig(fig, base)


def fig_sim_vs_observed(sim_urban, actual, baseline_urban, base):
    """Simulated and observed extents side by side, new growth highlighted."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    for ax, (layer, title) in zip(axes, [(sim_urban, f"Simulated {TARGET_YEAR}"),
                                         (actual, f"Observed {TARGET_YEAR}")]):
        img = np.full(layer.shape, np.nan)
        img[baseline_urban] = 0                      # the city at the baseline
        img[layer & ~baseline_urban] = 1             # new growth
        ax.imshow(img, cmap=ListedColormap([C_PERSIST, C_NEW]), vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=C_PERSIST, label=f"Urban at {BASELINE_YEAR}"),
                        Patch(facecolor=C_NEW, label=f"New urban by {TARGET_YEAR}")],
               loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Simulated versus observed urban extent", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    return save_fig(fig, base)


def fig_benchmarks(bench_df, base):
    """Figure of Merit for the model and the three nulls, same quantity."""
    d = bench_df.iloc[::-1]
    labels = [a.replace(" (", "\n(") for a in d["allocation"]]
    colors = [C_HIT if "Hybrid" in a else "#2b6cb0" if "Proximity CA" in a
              else C_FALSE if "Nearest" in a else C_PERSIST
              for a in d["allocation"]]
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(d) + 1.8))
    bars = ax.barh(np.arange(len(d)), d["fom"], 0.58, color=colors)
    ax.bar_label(bars, fmt="%.2f%%", fontsize=9, padding=3, color=MUTED)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Figure of Merit (%)", color=MUTED)
    ax.set_xlim(0, max(d["fom"]) * 1.25)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Locational skill against the null benchmarks\n"
                 f"{BASELINE_YEAR}-{TARGET_YEAR}, identical candidate pool",
                 loc="left", fontsize=11.5)
    fig.tight_layout()
    return save_fig(fig, base)


def fig_allocation(annual_df, base):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.bar(annual_df["Simulated year"], annual_df["Cells added"], 0.6, color=C_NEW)
    for _, r in annual_df.iterrows():
        ax.text(r["Simulated year"], r["Cells added"], f"{int(r['Cells added']):,}",
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xlabel("Simulated year"); ax.set_ylabel("Cells urbanised")
    ax.set_xticks(annual_df["Simulated year"])
    ax.set_title("Annual allocation during the back-cast", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return save_fig(fig, base)


# =============================================================================
# SECTION 8 - ENTRY POINT
# =============================================================================

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Substep 9 - CA-Markov demand calibration, dynamic annual "
                    "simulation and back-cast validation.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR)
    ap.add_argument("--norm", type=Path, default=NORM_DIR)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args()

    separator("*")
    out("  SUBSTEP 9 - CA-MARKOV CALIBRATION AND VALIDATION")
    out(f"  Simulate {BASELINE_YEAR} -> {TARGET_YEAR} "
        f"(calibrated on {CALIB_YEAR_1}->{CALIB_YEAR_2})")
    separator("*")

    if not args.model.exists():
        sys.exit(f"  X  Trained model not found: {args.model}\n"
                 f"      Run s8_RF_transition_potential.py first.")
    Rr, T, F, Rp = (args.output / d for d in ("Rasters", "Tables", "Figures", "Report"))
    for d in (Rr, T, F, Rp):
        d.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(args.model)
    rf, train_feats = bundle["model"], bundle["features"]

    # ---- static inputs at the simulation baseline -------------------------
    section("LOAD STATIC INPUTS")
    (static_feats, static_stack, night_layer, pop_layer,
     ref_profile, valid, pixel_res) = load_static(BASELINE_YEAR, args.input, args.norm)
    base_cand = base_candidate_static(valid, args.input)
    out(f"  Pixel size {pixel_res:.0f} m | valid study cells {int(valid.sum()):,}")
    out(f"  Urbanisable (unrestricted) cells: {int(base_cand.sum()):,}")

    # ---- demand calibration ------------------------------------------------
    section("DEMAND CALIBRATION (MARKOV)")
    annual_rate, n_urb, n_trans, interval_p = markov_annual_rate(
        CALIB_YEAR_1, CALIB_YEAR_2, valid, args.input)

    base_raw, _ = read_clean(
        find_raw(f"{URBAN_BASELINE_PREFIX}_{BASELINE_YEAR}", args.input), as_int=True)
    baseline_urban = (base_raw == 1)
    candidate_baseline = base_cand & (~baseline_urban)
    out(f"  Baseline {BASELINE_YEAR} urban cells : {int(baseline_urban.sum()):,}")
    out(f"  Candidate cells at baseline  : {int(candidate_baseline.sum()):,}")

    # Total quantity for the whole window; the loop then spreads it annually.
    n_years = TARGET_YEAR - BASELINE_YEAR
    window_p = 1.0 - (1.0 - annual_rate) ** n_years
    n_new = int(round(window_p * int(candidate_baseline.sum())))
    out(f"  {n_years}-year transition probability: {window_p:.5f}")
    out(f"  Quantity to allocate          : {n_new:,} cells")

    # ---- dynamic annual simulation -----------------------------------------
    section("DYNAMIC ANNUAL SIMULATION")
    sim_urban, annual_log = simulate_period(
        rf, train_feats, static_feats, static_stack,
        night_layer=night_layer, pop_layer=pop_layer,
        base_cand=base_cand, sim_urban=baseline_urban.copy(),
        n_new=n_new, n_years=n_years, pixel_res=pixel_res)
    out(f"  Simulated {TARGET_YEAR} urban cells: {int(sim_urban.sum()):,} "
        f"(+{int(sim_urban.sum() - baseline_urban.sum()):,})")

    prof = ref_profile.copy()
    prof.update(dtype="int32", count=1, nodata=SIM_NODATA, compress="lzw")
    sim_path = Rr / f"simulated_urban_{TARGET_YEAR}.tif"
    with rasterio.open(sim_path, "w", **prof) as dst:
        dst.write(sim_urban.astype(np.int32), 1)
    out(f"  Saved: {sim_path.name}")

    # ---- validation --------------------------------------------------------
    section("VALIDATION - SIMULATED VERSUS OBSERVED")
    metrics = validate(sim_urban, baseline_urban, candidate_baseline, valid, args.input)
    prof.update(nodata=0)
    tag = f"{BASELINE_YEAR}_{TARGET_YEAR}"
    with rasterio.open(Rr / f"ca_markov_agreement_{tag}.tif", "w", **prof) as dst:
        dst.write(metrics["agree"], 1)

    # ---- null benchmarks ---------------------------------------------------
    section("NULL BENCHMARKS - IS THE MODEL BETTER THAN PROXIMITY?")
    n_observed = metrics["hits"] + metrics["misses"]
    bench_df, sim_qc = run_benchmarks(
        rf, train_feats, static_feats, static_stack, night_layer, pop_layer,
        base_cand, baseline_urban, candidate_baseline, metrics["actual"],
        pixel_res, n_years, n_observed, n_new)
    with rasterio.open(Rr / f"simulated_urban_{TARGET_YEAR}_quantity_controlled.tif",
                       "w", **prof) as dst:
        dst.write(sim_qc.astype(np.int32), 1)

    section("PATTERN VALIDATION - EXPANSION TYPE AND URBAN FORM")
    pattern_tbl = pd.DataFrame([
        {"Map": f"Observed {TARGET_YEAR}",
         **pattern_metrics(baseline_urban, metrics["actual"], valid, pixel_res)},
        {"Map": f"Simulated {TARGET_YEAR}, calibrated quantity",
         **pattern_metrics(baseline_urban, sim_urban, valid, pixel_res)},
        {"Map": f"Simulated {TARGET_YEAR}, observed quantity",
         **pattern_metrics(baseline_urban, sim_qc, valid, pixel_res)},
        {"Map": f"Observed {BASELINE_YEAR} (start map)",
         **pattern_metrics(baseline_urban, baseline_urban, valid, pixel_res)},
    ])
    out(pattern_tbl.to_string(index=False))

    # ---- tables -----------------------------------------------------------
    section("EXPORT - TABLES AND FIGURES")
    cell_ha = (pixel_res ** 2) / 1e4
    calib_tbl = pd.DataFrame([
        ("Calibration interval", f"{CALIB_YEAR_1}-{CALIB_YEAR_2}"),
        ("Urbanizable cells in the interval", f"{n_urb:,}"),
        ("Observed transitions", f"{n_trans:,}"),
        ("Interval transition probability", round(interval_p, 5)),
        ("Annual transition rate", round(annual_rate, 5)),
        ("Simulation window", f"{BASELINE_YEAR}-{TARGET_YEAR} ({n_years} years)"),
        (f"Urban cells at {BASELINE_YEAR}", f"{int(baseline_urban.sum()):,}"),
        ("Candidate cells at baseline", f"{int(candidate_baseline.sum()):,}"),
        ("Window transition probability", round(window_p, 5)),
        ("Quantity allocated (cells)", f"{n_new:,}"),
        ("Quantity allocated (ha)", round(n_new * cell_ha, 1)),
        ("CA neighbourhood", f"{NEIGHBORHOOD_SIZE}x{NEIGHBORHOOD_SIZE}"),
        ("Neighbourhood base weight", NBR_BASE),
    ], columns=["Parameter", "Value"])

    valid_tbl = pd.DataFrame([
        ("Overall accuracy (whole map)", round(metrics["oa"], 4)),
        ("Kappa", round(metrics["kappa"], 4)),
        ("Change hits", f"{metrics['hits']:,}"),
        ("Change misses", f"{metrics['misses']:,}"),
        ("Change false alarms", f"{metrics['false_alarms']:,}"),
        ("Figure of Merit (%)", round(metrics["fom"], 1)),
        (f"Simulated urban cells {TARGET_YEAR}", f"{int(sim_urban.sum()):,}"),
        (f"Observed urban cells {TARGET_YEAR}", f"{int(metrics['actual'].sum()):,}"),
    ], columns=["Metric", "Value"])

    bench_out = bench_df.rename(columns={
        "allocation": "Allocation", "allocated": "Cells allocated",
        "hits": "Hits", "misses": "Misses", "false_alarms": "False alarms",
        "fom": "Figure of Merit (%)",
        "quantity_disagreement": "Quantity disagreement (cells)",
        "allocation_disagreement": "Allocation disagreement (cells)"}).round(2)

    annual_df = pd.DataFrame(annual_log)
    with pd.ExcelWriter(T / "CA_Markov_Tables.xlsx", engine="openpyxl") as xw:
        calib_tbl.to_excel(xw, sheet_name="Calibration", index=False)
        valid_tbl.to_excel(xw, sheet_name="Validation", index=False)
        bench_out.to_excel(xw, sheet_name="Benchmarks", index=False)
        annual_df.to_excel(xw, sheet_name="Annual_allocation", index=False)
        pattern_tbl.to_excel(xw, sheet_name="Pattern_validation", index=False)
    calib_tbl.to_csv(T / "Table9_1_calibration.csv", index=False)
    valid_tbl.to_csv(T / "Table9_3_validation.csv", index=False)
    bench_out.to_csv(T / "Table9_4_null_benchmarks.csv", index=False)
    annual_df.to_csv(T / "Table9_2_annual_allocation.csv", index=False)
    pattern_tbl.to_csv(T / "Table9_5_pattern_validation.csv", index=False)
    write_docx(T / "CA_Markov_Tables.docx", [
        ("Table 9.1. CA-Markov demand calibration and simulation parameters.", calib_tbl),
        ("Table 9.2. Annual allocation during the simulated window.", annual_df),
        ("Table 9.3. Back-cast validation of the CA-Markov simulation.", valid_tbl),
        ("Table 9.4. Locational skill against the null benchmarks, at the "
         "observed and the calibrated quantity of change.", bench_out),
        ("Table 9.5. Expansion type and urban form of the observed and simulated "
         f"{TARGET_YEAR} maps (all new cells are classed against the {BASELINE_YEAR} map).",
         pattern_tbl),
    ])
    out(f"  Saved tables -> {T}")

    figs = []
    figs += fig_agreement(metrics, F / f"Fig9_2_agreement_{tag}")
    figs += fig_sim_vs_observed(sim_urban, metrics["actual"], baseline_urban,
                                F / f"Fig9_3_simulated_vs_observed_{tag}")
    figs += fig_allocation(annual_df, F / "Fig9_1_annual_allocation")
    figs += fig_benchmarks(bench_df, F / "Fig9_4_null_benchmarks")
    out(f"  Saved figures -> {', '.join(figs)}")

    # ---- report -----------------------------------------------------------
    lines = ["SUBSTEP 9 - CA-MARKOV CALIBRATION AND VALIDATION - REPORT", "=" * 64,
             f"Run: {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Baseline year      : {BASELINE_YEAR}",
             f"Target year        : {TARGET_YEAR}",
             f"Markov calibration : {CALIB_YEAR_1} -> {CALIB_YEAR_2}",
             f"Annual rate        : {annual_rate:.5f}",
             f"Quantity allocated : {n_new:,} cells over {n_years} simulated years",
             f"Simulated urban    : {int(sim_urban.sum()):,} cells", "",
             "Simulation engine (exported to Substep 10, so the forecast runs the",
             "identical loop):",
             "  - RF transition potential rebuilt every simulated year",
             "  - distance-to-urban recomputed every simulated year",
             "  - demand allocated year by year against a depleting pool",
             f"  - CA neighbourhood {NEIGHBORHOOD_SIZE}x{NEIGHBORHOOD_SIZE}, "
             f"base weight {NBR_BASE}", "",
             "Static inputs held constant during the simulation:",
             f"  Population   : {POPULATION_BY_BASELINE[BASELINE_YEAR]}",
             f"  Night lights : {NIGHTLIGHT_BY_BASELINE[BASELINE_YEAR]}", "",
             "VALIDATION (simulated vs observed):",
             f"  Overall accuracy : {metrics['oa']:.4f}",
             f"  Kappa            : {metrics['kappa']:.4f}",
             f"  Hits/Misses/FA   : {metrics['hits']:,} / {metrics['misses']:,} / "
             f"{metrics['false_alarms']:,}",
             f"  Figure of Merit  : {metrics['fom']:.1f}%", "",
             "Scenario levers were OFF for this back-cast on purpose: no new",
             "policy was in force over the simulated window, so applying one",
             "would make the accuracy figures meaningless.", "",
             "NEXT: Substep 10 - forecast to the planning horizons."]
    (Rp / "ca_markov_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (Rp / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    out(f"  Saved report -> {Rp / 'ca_markov_report.txt'}")

    separator()
    out("  SUBSTEP 9 COMPLETE.")
    separator()


if __name__ == "__main__":
    main()
