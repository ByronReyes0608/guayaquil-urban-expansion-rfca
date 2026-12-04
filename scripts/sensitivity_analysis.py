"""
=============================================================================
ONE-AT-A-TIME (OAT) SENSITIVITY ANALYSIS
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================

PURPOSE
    Substep 11 asked what each planning strategy would do. This script asks
    whether any of those answers depend on the modelling choices that were made
    along the way. From a fixed baseline configuration, ONE factor is varied at
    a time across a plausible range while everything else is held constant, and
    a full battery of output metrics is recorded for each run.

    The question is not "what is the right value" but "does the CONCLUSION
    survive the range of defensible values".

    Factor E3 (the random seed) is what makes the rest readable: it measures
    the spread produced by re-seeding the identical model, which is the
    smallest difference this experiment can resolve. Any factor whose effect is
    smaller than the seed spread has not been shown to have an effect at all.

REQUIRED INPUT DATASETS
    Data/Processed_Raster/           binary_urban_{2000..2025}.tif,
                                     expansion_2010_2020.tif,
                                     expansion_2020_2025.tif,
                                     distance_urban_{2010,2020,2025}.tif,
                                     Population_{2010,2022}.tif,
                                     Planning_restriction_areas.tif,
                                     Environmental_restriction_areas.tif,
                                     Flood_susceptibility.tif
    Results/S07_Driver_screening/Normalization/Rasters/
                                     the normalized static predictors and
                                     night_lights_{2012,2020,2025} (Substep 7)

    NOTE: no trained model file is required. Every "model"-kind factor retrains
    the forest from scratch, which is the point - a sensitivity analysis that
    reused one fitted model could not test the model's own settings.

EXPECTED OUTPUTS            (Results/Sensitivity_analysis/)
    Tables/     sensitivity_results.csv        one row per run, all metrics
                sensitivity_summary.csv        one row per factor, with ranges
                sensitivity_tables.docx        academic (booktabs) tables
    Figures/    fig_tornado_area_markov, fig_tornado_area_population,
                fig_tornado_fom, fig_relocation, fig_flood_exposure,
                fig_elasticity, fig_by_factor
                (each as 600-dpi PNG + vector PDF)
    Report/     sensitivity_report.txt, run_log.txt

SOFTWARE
    Conda environment thesis_geospatial (environment.yml): Python 3.14
    with numpy, pandas, scipy, rasterio, scikit-learn, matplotlib and
    python-docx.
    s8_RF_transition_potential.py  - the training definition, imported
    s9_CA_markov_calibration.py    - the simulation engine, imported
    thesis_config.py               - folders and figure export

EXECUTION ORDER
    Needs only the Substep 7 outputs and the code of Substeps 8 and 9, so it
    can run at any point after s7_driver_screening.py; it does not read the
    outputs of Substeps 10 to 12.

    It is the most expensive script: it re-executes the pipeline once per
    factor level, so it is run deliberately rather than as part of a routine
    rebuild. Progress is checkpointed after every run: the script can be
    stopped and restarted without losing work.

FACTORS            (baseline value in brackets)
    A1  CA neighbourhood window   3x3 [base], 5x5
    A2  CA neighbourhood base     0.10, 0.20 [base], 0.30
    B1  Markov calibration window 2015-2025, 2020-2025 [base], 2010-2025
    B2  Land-per-capita window    derived from the years that have BOTH a
                                  published population total and an urban
                                  raster; skipped if fewer than two exist
    C1  Top static driver         include [base], exclude
                                  (Distance_major_urban_equipment)
    C2  Road access driver        include [base], exclude
                                  (Distance_main_roads)
    D   Spatial-CV block size     1 km, 5 km [base], 10 km
    E1  Forest size               200, 500 [base], 800 trees
    E2  Minimum leaf size         3, 5 [base], 10 samples
    E3  Random seed               42 [base], 7, 2024        <- the noise floor

WHAT EACH FACTOR CAN ACTUALLY MOVE
    The 2040 area is set entirely by the demand calculation (Markov: rate x
    pool; Population: population change x land-per-capita). Neither formula
    involves the forest, the neighbourhood or the cross-validation block size,
    so a 0% area swing for those factors is STRUCTURAL and is not evidence of
    robustness. What they move is WHERE the growth is allocated, which is why
    relocation, Jaccard overlap, Figure of Merit, flood exposure and morphology
    are recorded alongside the area.

Run:  python sensitivity_analysis.py
      python sensitivity_analysis.py --report-only   (rebuild outputs)
      python sensitivity_analysis.py --no-rf-factors (skip E1/E2)
=============================================================================
"""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.ndimage import label as ndi_label
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, cohen_kappa_score

# The training definition comes from Substep 8 and the simulation engine from
# Substep 9, so a sensitivity run cannot silently differ from the pipeline it is
# meant to be testing. sys.path is extended first because IDE launchers do not
# always leave the script's own folder importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from thesis_config import (study_area_mask, load_population_totals,
                           extrapolate_population)
from s8_RF_transition_potential import (
    build_constraint_mask,          # urban + planning + environmental masks
    RF_PARAMS, SAMPLE_RATIO, MAX_POSITIVES, N_FOLDS,
    TRAIN_BASELINE_YEAR, TRAIN_EXPANSION,
)
from s9_CA_markov_calibration import (
    # data loading and masks
    read_clean, find_raw, find_norm, base_candidate_static,
    # demand calibration
    markov_annual_rate, cells_per_person,
    # configuration shared with the validated pipeline
    STATIC_PREDICTORS, URBAN_BASELINE_PREFIX,
    NIGHTLIGHT_BY_BASELINE, POPULATION_BY_BASELINE,
    FEATURE_DISTANCE_URBAN, FEATURE_NIGHTLIGHTS, FEATURE_POPULATION,
    RASTER_DIR, NORM_DIR, results_dir,
    # logging, styling and export helpers
    out, separator, section, save_fig, write_docx, LOG_LINES,
    plt, INK, MUTED, GRID,
)

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

OUTPUT_ROOT = results_dir("sensitivity")   # Results/Sensitivity_analysis

# --- Temporal setup (mirrors Substeps 8-10 exactly) ----------------------------
VAL_BASELINE      = 2020     # CA-Markov validation simulates from here
VAL_TARGET        = 2025     # ...to here, where the truth is known
FORECAST_BASELINE = 2025     # the forecast starts from the latest observation
HORIZONS          = [2030, 2035, 2040]

# Urban rasters available to define a calibration window.
AVAILABLE_URBAN_YEARS = [2000, 2005, 2010, 2015, 2020, 2025]

# Population totals: INEC Revision 2024 estimates and projections, every year
# 2010-2035 (population_totals.csv, shared with every script); 2040 continues
# the 2030->2035 growth ratio. With the published 2015 and 2020 values the B2
# windows (2010-, 2015- and 2020-2025) need no interpolation.
POPULATION_TOTALS = extrapolate_population(load_population_totals(), 2040)

# --- Flood susceptibility: an OUTPUT layer here, not a lever ----------------
# This scores WHERE the model puts growth relative to flood hazard. The
# layer is NOT a Random Forest predictor, so the metric is
# not circular; the script still checks the predictor list and would report it
# if flood were re-admitted.
FLOOD_RASTER = "Flood_susceptibility"

# CLASS SEMANTICS - the raster is ORDINAL and the codes RUN BACKWARDS relative
# to severity: 1 = Alta (high), 2 = Media, higher codes = safer. A LOWER code
# therefore means MORE dangerous land.
#
# Taking the top quartile of raster VALUES as "high susceptibility" would
# therefore report the safest land as the most flood-prone. The classes are
# named explicitly and then CHECKED against the file.
FLOOD_CLASS_HIGH   = 1       # "Alta"
FLOOD_CLASS_MEDIUM = 2       # "Media"
FLOOD_HIGH_CLASSES = [FLOOD_CLASS_HIGH]     # drives the headline column
# Severity score for the mean-exposure metric, so HIGHER = WORSE and the number
# reads in the intuitive direction. None derives it from the classes actually
# present: severity(c) = max_class + 1 - c, which inverts the ordinal so that
# class 1 scores highest. Auto-derivation matters because this raster carries
# more than three classes; a hand-written {1:3, 2:2, 3:1} map would lump the
# rest at the floor and register no change when growth moved between them.
FLOOD_SEVERITY = None

# --- Results schema ---------------------------------------------------------
# A checkpoint is reused only if it was written with the same results schema,
# so a stale row can never merge with new ones. The version changes whenever
# the meaning or the name of a results column changes.
RESULTS_SCHEMA_VERSION = 4          # v4: swings/elasticities on new growth
BASELINE_CACHE_VERSION = 4          # v4: no flood predictor, INEC population

# Columns whose absence means the cache predates the current schema.
REQUIRED_RESULT_COLUMNS = [
    "mk_flood_severity", "mk_flood_highmed_pct", "pop_flood_severity",
    "flood_null_highmed_pct", "mk_lsi", "conv_total_unallocated",
    "elast_markov", "elast_pop", "new_2040_markov_ha", "new_2040_pop_ha",
]

# --- Baseline configuration (every factor perturbs exactly one of these) ----
BASE = dict(
    static_predictors   = list(STATIC_PREDICTORS),
    nbr_size            = 3,
    nbr_base            = 0.20,
    markov_calib        = (2020, 2025),
    pop_calib           = (2010, 2025),
    block_size_m        = 5000,
    # The Random Forest hyperparameters are part of the config rather than
    # module constants, so E1/E2/E3 can perturb them like any other factor.
    rf_n_estimators     = int(RF_PARAMS["n_estimators"]),
    rf_min_samples_leaf = int(RF_PARAMS["min_samples_leaf"]),
    rf_seed             = int(RF_PARAMS["random_state"]),
)

# Forest settings that are genuinely fixed across every run.
RF_FIXED = dict(max_features=RF_PARAMS["max_features"],
                class_weight=RF_PARAMS["class_weight"],
                oob_score=RF_PARAMS["oob_score"],
                n_jobs=RF_PARAMS["n_jobs"])

# --- Driver leave-one-out targets -------------------------------------------
# The Substep 7 screen already removed the correlated BRT and
# industrial/commercial layers, so the driver factors are leave-one-out tests
# on the drivers that carry the most weight in Substep 8's permutation
# importance: Distance_major_urban_equipment (the largest static contribution)
# and Distance_main_roads (the largest of the road-access drivers).
DRIVER_LOO = {
    "C1_top_driver":  "Distance_major_urban_equipment",
    "C2_road_access": "Distance_main_roads",
}

# --- Figure palette (shared with the other substeps) ------------------------
C_MODE = {"markov": "#16365c", "population": "#2e8b57"}
C_BAD, C_WARN, C_NEUTRAL = "#c0392b", "#e0a526", "#9aa7b1"

_FLOOD = {}     # lazy cache: data, nulls, severity map, predictor flag


# =============================================================================
# SECTION 2 - FACTOR GRID
# =============================================================================


def percapita_windows():
    """Land-per-capita windows that can actually be measured.

    The calibration needs BOTH a published population total and an urban
    raster at each endpoint, so the testable windows are the pairs drawn from
    the intersection of the two series. With the INEC annual series
    that intersection is small, and if it yields fewer than two windows the
    factor is not testable and is dropped rather than faked - interpolating a
    population figure the thesis does not publish would invent the very input
    whose influence the factor claims to measure.
    """
    years = sorted(set(POPULATION_TOTALS) & set(AVAILABLE_URBAN_YEARS))
    end = max(years) if years else None
    wins = [(y, end) for y in years if y < end]
    return wins, years


def build_factor_grid(include_rf_hyperparams=True, include_seed=True):
    """Assemble the factor grid, dropping any factor that is not testable.

    kind: "model" -> the forest must be retrained (drivers, block size, forest
                     hyperparameters, seed)
          "sim"   -> reuse the baseline forest; rerun the CA validation and
                     the forecast only
    """
    factors = {
        "A1_neighbourhood": ("nbr_size", [3, 5], 3, "sim"),
        "A2_base_weight":   ("nbr_base", [0.10, 0.20, 0.30], 0.20, "sim"),
    }

    # B1 - Markov window. Every window ends at the latest observed urban year.
    mk_wins = [(y, max(AVAILABLE_URBAN_YEARS)) for y in (2015, 2020, 2010)
               if y in AVAILABLE_URBAN_YEARS]
    if len(mk_wins) >= 2:
        factors["B1_markov_window"] = ("markov_calib", mk_wins,
                                       BASE["markov_calib"], "sim")

    # B2 - land-per-capita window, only if more than one can be measured.
    pc_wins, pc_years = percapita_windows()
    if len(pc_wins) >= 2:
        base_pc = BASE["pop_calib"] if BASE["pop_calib"] in pc_wins else pc_wins[0]
        factors["B2_percapita_window"] = ("pop_calib", pc_wins, base_pc, "sim")
    else:
        out("  NOTE: factor B2 (land-per-capita window) is NOT TESTABLE and has")
        out("        been dropped. The calibration needs a published population")
        out("        total AND an urban raster at both endpoints, and those two")
        out(f"        series intersect only at {pc_years}, which yields "
            f"{len(pc_wins)} window(s).")
        out("        Add a population total for another urban-map year to")
        out("        POPULATION_TOTALS (Section 1) to make the factor testable.")

    for name, driver in DRIVER_LOO.items():
        if driver in BASE["static_predictors"]:
            factors[name] = ("static_predictors", ["include", "exclude"],
                             "include", "model")

    factors["D_block_size"] = ("block_size_m", [1000, 5000, 10000], 5000, "model")

    # The forest hyperparameters. n_estimators is expected to show almost no
    # effect - more trees reduce variance, not bias, and 500 is already past the
    # plateau at this sample size. A ~0% swing for E1 is the ANSWER, not a null
    # result: it demonstrates the forest has converged. E2 (leaf size) controls
    # how finely the model partitions the feature space and is the
    # hyperparameter that can genuinely move the result.
    if include_rf_hyperparams:
        factors["E1_forest_size"] = ("rf_n_estimators", [200, 500, 800], 500, "model")
        factors["E2_leaf_size"] = ("rf_min_samples_leaf", [3, 5, 10], 5, "model")

    # E3 - the NOISE FLOOR. Every stochastic element of the pipeline is seeded:
    # the forest's bootstrap and feature sampling, the training-cell draw and
    # the cross-validation fold assignment all derive from rf_seed, and the CA
    # allocator is deterministic. The pipeline is therefore REPRODUCIBLE but not
    # seed-INDEPENDENT: a different seed gives a different realisation. E3
    # measures exactly that spread at the baseline configuration, and any factor
    # that moves an output less than E3 does has not been shown to move it at
    # all. This is a cheap substitute for full replication (2 runs rather than
    # 80+) and assumes the noise floor is roughly constant across the factor
    # space, which must be stated as a limitation.
    if include_seed:
        factors["E3_random_seed"] = ("rf_seed", [42, 7, 2024], 42, "model")

    return factors


def apply_driver_variant(base_list, factor, value):
    """Leave-one-out on the factor's target driver; 'include' is the baseline."""
    s = list(base_list)
    if value == "exclude":
        target = DRIVER_LOO[factor]
        s = [d for d in s if d != target]
    return s


def validation_calib_window(tested_window):
    """Map a tested FORECAST Markov window to a leakage-free VALIDATION window.

    The validation window must END at VAL_BASELINE and never touch the
    VAL_BASELINE->VAL_TARGET period being scored. It preserves the SPAN of the
    tested window, shifted back to end at VAL_BASELINE and snapped to the
    nearest available urban year:

        forecast 2015-2025 (10 yr) -> validation ~2010-2020 -> 2010-2020
        forecast 2020-2025 ( 5 yr) -> validation ~2015-2020 -> 2015-2020
        forecast 2010-2025 (15 yr) -> validation ~2005-2020 -> 2005-2020

    So a longer forecast window is paired with a longer validation window, and
    the tested calibration period genuinely influences BOTH the forecast and
    the validation metrics.
    """
    span = tested_window[1] - tested_window[0]
    cands = [y for y in AVAILABLE_URBAN_YEARS if y < VAL_BASELINE]
    start = min(cands, key=lambda y: abs(y - (VAL_BASELINE - span)))
    return (start, VAL_BASELINE)


def config_label(value):
    return f"{value[0]}-{value[1]}" if isinstance(value, tuple) else str(value)


def make_config(factors, factor, value):
    """A full config dict with exactly one factor set to `value`."""
    cfg = deepcopy(BASE)
    key, _, _, kind = factors[factor]
    if key == "static_predictors":
        cfg["static_predictors"] = apply_driver_variant(
            BASE["static_predictors"], factor, value)
    else:
        cfg[key] = value
    return cfg, kind


def is_base_model(cfg):
    """True when this config trains the IDENTICAL forest to the baseline.

    Lets the baseline row of every "model" factor reuse the cached baseline
    forest instead of retraining the same thing once per factor.
    """
    return (list(cfg["static_predictors"]) == list(BASE["static_predictors"])
            and cfg["block_size_m"] == BASE["block_size_m"]
            and cfg["rf_n_estimators"] == BASE["rf_n_estimators"]
            and cfg["rf_min_samples_leaf"] == BASE["rf_min_samples_leaf"]
            and cfg["rf_seed"] == BASE["rf_seed"])


# =============================================================================
# SECTION 3 - ELASTICITY
# =============================================================================
# S = (dO/O) / (dP/P): the % change in output per % change in parameter.
#
# 1. A RATIO SCALE IS REQUIRED. The formula needs dP/P, so the parameter must
#    have a meaningful zero and meaningful ratios. That holds for the
#    neighbourhood size and base, the block size and the forest
#    hyperparameters. It does NOT hold for the driver leave-one-outs or the
#    seed: "exclude" is not a number and "twice as much exclude" is
#    meaningless. For those, elasticity is NaN and the % change is the correct
#    statistic. Encoding categories as 0/1/2 to force an elasticity would
#    produce a number that changes if the categories are reordered - which is
#    not a measurement.
#
# 2. CALIBRATION WINDOWS are parameterised by their SPAN IN YEARS. That is a
#    defensible ratio-scale reading of "how much history the calibration uses"
#    and must be stated as an interpretation, not taken as given.
#
# 3. The ARC (midpoint) form is used rather than the point form, because the
#    point form S = (dO/O1)/(dP/P1) is asymmetric: it gives a different answer
#    depending on which value is called the baseline. The arc form is symmetric
#    and is the standard choice when a parameter is sampled at a few discrete
#    points rather than perturbed infinitesimally.


def param_numeric(factor, value):
    """Ratio-scale value of the parameter, or NaN where elasticity is undefined."""
    if factor == "A1_neighbourhood":
        return float(value)                       # cells
    if factor == "A2_base_weight":
        return float(value)                       # weight
    if factor in ("B1_markov_window", "B2_percapita_window"):
        return float(value[1] - value[0])         # span, years
    if factor == "D_block_size":
        return float(value)                       # metres
    if factor == "E1_forest_size":
        return float(value)                       # trees
    if factor == "E2_leaf_size":
        return float(value)                       # samples
    return np.nan                                 # driver LOO, seed


def arc_elasticity(o_base, o_var, p_base, p_var):
    """Arc (midpoint) elasticity; NaN when undefined."""
    vals = [o_base, o_var, p_base, p_var]
    if any(v is None or (isinstance(v, float) and not np.isfinite(v)) for v in vals):
        return np.nan
    o_mid, p_mid = (o_base + o_var) / 2.0, (p_base + p_var) / 2.0
    if o_mid == 0 or p_mid == 0:
        return np.nan
    d_p = (p_var - p_base) / p_mid
    if d_p == 0:                                  # the baseline row
        return np.nan
    return float(((o_var - o_base) / o_mid) / d_p)


# =============================================================================
# SECTION 4 - OUTPUT METRICS
# =============================================================================


def flood_setup(valid, base_cand, static_predictors, raster_dir):
    """Verify the flood class codes and compute the random-allocation null.

    NO THRESHOLD IS DERIVED FROM THE DATA. "High susceptibility" is the named
    class FLOOD_HIGH_CLASSES, not a quantile; the classes are asserted here and
    then CHECKED against what is actually in the file.

    The null is the share of CANDIDATE cells in the high class(es) - not 25%,
    and not the study-area share. Growth can only land on candidate cells, so
    the candidate pool is what an unbiased allocator would sample from. A run
    whose new growth exceeds this null is steering development ONTO flood-prone
    land; below it, away from it. Without the null the exposure percentage is
    uninterpretable.
    """
    flood, _ = read_clean(find_raw(FLOOD_RASTER, raster_dir))
    flood = np.asarray(flood, dtype=np.float32)
    if flood.shape != valid.shape:
        raise ValueError(f"Flood raster shape {flood.shape} != model grid "
                         f"{valid.shape}. Align it to the driver grid first.")
    _FLOOD["data"] = flood

    v = flood[valid]
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("Flood raster has no valid cells inside the study area.")

    present = np.unique(v)
    if present.size > 12 or not np.allclose(present, np.round(present)):
        raise ValueError(
            f"Flood raster looks CONTINUOUS ({present.size} distinct values), but "
            f"this script is configured for ORDINAL CLASSES (1 = Alta, 2 = Media). "
            f"Point FLOOD_RASTER at the classed raster, or rewrite flood_setup "
            f"and flood_exposure for a continuous index. Refusing to guess - "
            f"guessing here inverts the metric.")
    out(f"    Classes present in the study area: {[int(c) for c in present]}")
    for c in FLOOD_HIGH_CLASSES + [FLOOD_CLASS_MEDIUM]:
        if c not in present:
            out(f"    !  class {c} is NOT present - check the codes against the "
                f"raster legend before trusting the metric.")
    # Class shares, so an inverted legend is visible at a glance rather than
    # buried inside one summary number.
    for c in present:
        tag = ("HIGH/Alta" if c == FLOOD_CLASS_HIGH else
               "MEDIUM/Media" if c == FLOOD_CLASS_MEDIUM else "lower")
        out(f"      class {int(c)} ({tag}): {100.0 * float((v == c).mean()):5.1f}% "
            f"of the study area")

    cand = flood[base_cand]
    cand = cand[np.isfinite(cand)]
    _FLOOD["null_pct"] = (float(100.0 * np.isin(cand, FLOOD_HIGH_CLASSES).mean())
                          if cand.size else np.nan)
    _FLOOD["null_highmed_pct"] = (
        float(100.0 * np.isin(cand, [FLOOD_CLASS_HIGH, FLOOD_CLASS_MEDIUM]).mean())
        if cand.size else np.nan)
    out(f"    Random-allocation null: {_FLOOD['null_pct']:.1f}% of candidate cells "
        f"are class {FLOOD_HIGH_CLASSES} (high)")
    out(f"    Random-allocation null: {_FLOOD['null_highmed_pct']:.1f}% are class "
        f"[1, 2] (high or medium)")

    if FLOOD_SEVERITY is None:
        mx = float(present.max())
        sev_map = {float(c): mx + 1.0 - float(c) for c in present}
    else:
        sev_map = {float(k): float(v) for k, v in FLOOD_SEVERITY.items()}
    _FLOOD["severity_map"] = sev_map
    out("    Severity map (higher = worse): "
        + ", ".join(f"class {int(c)}->{s:g}" for c, s in sorted(sev_map.items())))

    is_pred = any("flood" in str(d).lower() for d in static_predictors)
    _FLOOD["is_predictor"] = is_pred
    if is_pred:
        out("    !  the flood layer is ALSO a model predictor, so this exposure")
        out("       metric is partly circular. Report it, and state that in the")
        out("       thesis rather than leaving it to be discovered.")


def flood_exposure(sim_map, baseline_urban, valid):
    """Flood exposure of the cells a run NEWLY urbanised.

    Reported as CLASS SHARES, which need no assumption beyond the legend, plus
    a severity mean that is explicitly re-scaled so HIGHER = WORSE (the raw
    class code runs the other way and must never be averaged directly).
    """
    flood = _FLOOD["data"]
    new = sim_map & (~baseline_urban) & valid
    f = flood[new]
    f = f[np.isfinite(f)]
    if f.size == 0:
        return dict(flood_severity_mean=np.nan, flood_high_pct=np.nan,
                    flood_highmed_pct=np.nan, flood_high_excess_pp=np.nan,
                    flood_highmed_excess_pp=np.nan, flood_new_cells=0)

    high_pct = float(100.0 * np.isin(f, FLOOD_HIGH_CLASSES).mean())
    hm_pct = float(100.0 * np.isin(f, [FLOOD_CLASS_HIGH, FLOOD_CLASS_MEDIUM]).mean())

    sev_map = _FLOOD["severity_map"]
    sev = np.full(f.shape, np.nan, dtype=np.float64)
    for c, sv in sev_map.items():
        sev[f == c] = sv
    unmapped = ~np.isfinite(sev)
    if unmapped.any():
        sev[unmapped] = min(sev_map.values()) - 1.0

    return dict(
        flood_severity_mean=round(float(sev.mean()), 4),
        flood_high_pct=round(high_pct, 2),
        flood_highmed_pct=round(hm_pct, 2),
        # Excess over the random-allocation null, in percentage points:
        # above 0 = growth steered ONTO flood-prone land, below 0 = away.
        flood_high_excess_pp=round(high_pct - _FLOOD["null_pct"], 2),
        flood_highmed_excess_pp=round(hm_pct - _FLOOD["null_highmed_pct"], 2),
        flood_new_cells=int(new.sum()),
    )


def landscape_metrics(binary, valid, pixel_res, prefix=""):
    """Fragmentation metrics of the simulated 2040 landscape.

    Two runs can produce the SAME 2040 area and the SAME Figure of Merit while
    building either a compact city or a scatter of fragments. Fragmentation is
    the sprawl question this thesis is about, so morphology is an output rather
    than a footnote. Computed natively with scipy.ndimage (8-connected
    patches); edges are counted on 4-connectivity inside the valid mask, so the
    study-area boundary is not counted as urban edge.
    """
    b = binary & valid
    cell_ha = (pixel_res ** 2) / 10_000.0
    area_ha_landscape = float(valid.sum()) * cell_ha
    nan_out = {f"{prefix}n_patches": 0, f"{prefix}patch_density": np.nan,
               f"{prefix}lpi_pct": np.nan, f"{prefix}mean_patch_ha": np.nan,
               f"{prefix}edge_density": np.nan, f"{prefix}lsi": np.nan}
    if not b.any() or area_ha_landscape == 0:
        return nan_out

    lab, n_patches = ndi_label(b, structure=np.ones((3, 3), dtype=np.int8))
    if n_patches == 0:
        return nan_out
    sizes = np.bincount(lab.ravel())[1:]
    class_ha = float(sizes.sum()) * cell_ha

    e = int(np.sum((b[:, :-1] != b[:, 1:]) & valid[:, :-1] & valid[:, 1:]))
    e += int(np.sum((b[:-1, :] != b[1:, :]) & valid[:-1, :] & valid[1:, :]))
    edge_m = float(e) * pixel_res
    area_m2 = class_ha * 10_000.0

    return {
        f"{prefix}n_patches": int(n_patches),
        f"{prefix}patch_density": round(100.0 * n_patches / area_ha_landscape, 4),
        f"{prefix}lpi_pct": round(100.0 * float(sizes.max()) * cell_ha / area_ha_landscape, 4),
        f"{prefix}mean_patch_ha": round(class_ha / n_patches, 4),
        f"{prefix}edge_density": round(edge_m / area_ha_landscape, 4),
        f"{prefix}lsi": round(0.25 * edge_m / np.sqrt(area_m2), 4) if area_m2 > 0 else np.nan,
    }


def spatial_similarity(map_var, map_base, baseline_urban, valid):
    """How much a run's 2040 forecast differs SPATIALLY from the baseline.

    For factors that leave the total quantity unchanged (neighbourhood size and
    base, driver selection, block size, forest settings), the two maps contain
    the same NUMBER of urban cells, so every difference is pure relocation.
    These metrics therefore capture exactly what the 2040-area metric
    structurally cannot.

      agreement_pct   share of study-area cells with the same class
      kappa_vs_base   chance-corrected agreement between the two 2040 maps
      jaccard_growth  intersection over union of the NEW-GROWTH footprints
                      (1.0 = identical allocation, 0.0 = disjoint)
      relocated_cells baseline new-growth cells this run did NOT reproduce
      relocated_pct   the same, as a share of the baseline's new growth
    """
    a, b = map_var[valid], map_base[valid]
    agreement = float((a == b).mean() * 100.0)
    kappa = float(cohen_kappa_score(b.astype(int), a.astype(int)))

    g_var = map_var & (~baseline_urban)
    g_base = map_base & (~baseline_urban)
    inter = int((g_var & g_base).sum())
    union = int((g_var | g_base).sum())
    n_base = int(g_base.sum())
    only_base = int((g_base & ~g_var).sum())
    only_var = int((g_var & ~g_base).sum())

    return dict(
        agreement_pct=round(agreement, 4),
        kappa_vs_base=round(kappa, 4),
        jaccard_growth=round(inter / union, 4) if union else np.nan,
        relocated_cells=only_base,
        relocated_pct=round(100.0 * only_base / n_base, 2) if n_base else np.nan,
        only_in_variant=only_var,
    )


# =============================================================================
# SECTION 5 - PIPELINE PIECES
# =============================================================================


def build_predictor_stack(baseline_year, static_predictors, raster_dir, norm_dir):
    """Assemble the feature stack for one baseline year and driver set.

    Mirrors s9.load_static but with a CONFIGURABLE driver list, which is
    what the C factors need. Row order is
    [ *static_predictors, Distance_urban, Nighttime_lights, Population ]
    and must match the order the forest was trained on.
    """
    stack = None
    ref_profile = ref_shape = None
    for i, stem in enumerate(static_predictors):
        data, profile = read_clean(find_norm(stem, norm_dir))
        if stack is None:
            ref_profile, ref_shape = profile, data.shape
            stack = np.empty((len(static_predictors) + 3,) + ref_shape, dtype=np.float32)
        elif data.shape != ref_shape:
            raise ValueError(f"Shape mismatch: {stem}")
        stack[i] = data
        del data

    n = len(static_predictors)
    dist_stem = f"distance_urban_{baseline_year}"
    stack[n], _ = read_clean(find_raw(dist_stem, raster_dir))
    stack[n + 1], _ = read_clean(find_norm(NIGHTLIGHT_BY_BASELINE[baseline_year], norm_dir))
    stack[n + 2], _ = read_clean(find_raw(POPULATION_BY_BASELINE[baseline_year], raster_dir))

    valid = np.ones(ref_shape, dtype=bool)
    for i in range(stack.shape[0]):
        valid &= np.isfinite(stack[i])
    # Study-area layers that are not predictors (flood susceptibility), as in
    # Substeps 8 and 9.
    valid &= study_area_mask(raster_dir, ref_shape)

    feats = (list(static_predictors)
             + [FEATURE_DISTANCE_URBAN, FEATURE_NIGHTLIGHTS, FEATURE_POPULATION])
    return feats, stack, ref_profile, valid


def load_static_for(baseline_year, static_predictors, raster_dir, norm_dir):
    """Split the stack into the static block plus the two held-constant layers.

    Returns (static_feats, static_stack, night, pop, ref_profile, valid,
    pixel_res). The distance layer is omitted because the simulation rebuilds
    it every year.
    """
    _, stack, ref_profile, valid = build_predictor_stack(
        baseline_year, static_predictors, raster_dir, norm_dir)
    n = len(static_predictors)
    return (list(static_predictors), stack[:n], stack[n + 1], stack[n + 2],
            ref_profile, valid, abs(ref_profile["transform"].a))


def compute_block_groups(flat_idx, n_cols, block_size_px):
    """Spatial block id for each sampled cell, for grouped cross-validation."""
    rows, cols = flat_idx // n_cols, flat_idx % n_cols
    br, bc = rows // block_size_px, cols // block_size_px
    return (br * ((n_cols // block_size_px) + 1) + bc).astype(np.int64)


def rf_params_for(cfg):
    """Forest kwargs for one run config."""
    return dict(RF_FIXED,
                n_estimators=int(cfg["rf_n_estimators"]),
                min_samples_leaf=int(cfg["rf_min_samples_leaf"]),
                random_state=int(cfg["rf_seed"]))


def train_rf(cfg, raster_dir, norm_dir, verbose=False):
    """Train the forest and return (rf, feats, cv_auc_mean, cv_auc_sd).

    Takes the FULL config, so the driver set, the block size, the forest
    hyperparameters and the seed all flow from one place. Every stochastic step
    - the training-cell draw, the fold assignment and the forest itself - is
    driven by cfg["rf_seed"], so a run is exactly reproducible and E3 perturbs
    all of them together.

    NOTE: auc_sd is the standard deviation across spatial-CV FOLDS, which
    measures spatial transferability (does the model hold up in held-out
    blocks?) and NOT model stochasticity. The seed-to-seed spread is a
    different quantity, measured by factor E3. The two must not be conflated.
    """
    seed = int(cfg["rf_seed"])
    feats, stack, ref_profile, valid = build_predictor_stack(
        TRAIN_BASELINE_YEAR, cfg["static_predictors"], raster_dir, norm_dir)
    excluded = build_constraint_mask(TRAIN_BASELINE_YEAR, raster_dir)
    exp, _ = read_clean(find_raw(TRAIN_EXPANSION, raster_dir), as_int=True)

    eligible = valid & (~excluded)
    pos = eligible & (exp == 1)
    neg = eligible & (exp != 1)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(pos.ravel())
    neg_idx = np.flatnonzero(neg.ravel())
    if len(pos_idx) > MAX_POSITIVES:
        pos_idx = rng.choice(pos_idx, MAX_POSITIVES, replace=False)
    neg_idx = rng.choice(neg_idx, min(len(neg_idx), int(len(pos_idx) * SAMPLE_RATIO)),
                         replace=False)

    sample_idx = np.concatenate([pos_idx, neg_idx])
    y = np.concatenate([np.ones(len(pos_idx), np.int8), np.zeros(len(neg_idx), np.int8)])
    X = stack.reshape(len(feats), -1)[:, sample_idx].T

    pixel_res = abs(ref_profile["transform"].a)
    block_px = max(1, int(round(cfg["block_size_m"] / pixel_res)))
    groups = compute_block_groups(sample_idx, stack.shape[2], block_px)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    rf = RandomForestClassifier(**rf_params_for(cfg))
    cv_auc = cross_val_score(rf, X, y, cv=sgkf, groups=groups,
                             scoring="roc_auc", n_jobs=-1)
    rf.fit(X, y)

    if verbose:
        out(f"        spatial-CV AUC = {cv_auc.mean():.4f} +/- {cv_auc.std():.4f} | "
            f"{len(feats)} features | block {cfg['block_size_m']} m | "
            f"{cfg['rf_n_estimators']} trees | leaf {cfg['rf_min_samples_leaf']} | "
            f"seed {seed}")
    return rf, feats, float(cv_auc.mean()), float(cv_auc.std())


def simulate(rf, train_feats, static_feats, static_stack, night, pop,
             base_cand, sim_urban, n_new, n_years, pixel_res,
             nbr_size, nbr_base):
    """The dynamic annual loop with a CONFIGURABLE neighbourhood.

    s9.simulate_period fixes the neighbourhood size and base at module
    level; factors A1 and A2 must vary them per run, so the same logic is
    inlined here with both as arguments. Everything else - the yearly distance
    rebuild, the chunked potential, the neighbourhood factor and the top-k
    allocation - is identical.

    Returns (sim_urban, log) where the log is an allocation ledger. Without it
    the loop could exit with demand still outstanding - because the candidate
    pool ran dry or the years ran out - and the shortfall would vanish silently
    into a smaller 2040 area with no error and no warning.

      requested   cells the demand model asked for
      allocated   cells the automaton actually converted
      unallocated the shortfall (MUST be 0 for a run to be trustworthy)
      iterations  annual steps that allocated something
      exhausted   True if the candidate pool ran dry before demand was met
    """
    from s9_CA_markov_calibration import (dynamic_distance, assemble_potential)

    feats = (list(static_feats)
             + [FEATURE_DISTANCE_URBAN, FEATURE_NIGHTLIGHTS, FEATURE_POPULATION])
    if feats != train_feats:
        raise ValueError(f"Feature order mismatch:\n  model: {train_feats}\n"
                         f"  here : {feats}")

    n_static = len(static_feats)
    work = np.empty((n_static + 3,) + static_stack.shape[1:], dtype=np.float32)
    work[:n_static] = static_stack
    work[n_static + 1] = night
    work[n_static + 2] = pop

    requested = remaining = int(n_new)
    per_year = int(np.ceil(n_new / max(n_years, 1)))
    iterations, exhausted, per_year_alloc = 0, False, []

    for _ in range(n_years):
        if remaining <= 0:
            break
        candidate = base_cand & (~sim_urban)
        n_cand = int(candidate.sum())
        if n_cand == 0:
            exhausted = True
            break

        work[n_static] = dynamic_distance(sim_urban, pixel_res)
        potential = assemble_potential(rf, train_feats, feats, work, candidate)

        nbr = uniform_filter(sim_urban.astype(np.float32), size=nbr_size,
                             mode="constant")
        combined = potential * (nbr_base + (1.0 - nbr_base) * nbr)
        combined[~candidate] = -1.0

        k = int(min(per_year, remaining, n_cand))
        if k <= 0:
            exhausted = True
            break
        top = np.argpartition(combined.ravel(), -k)[-k:]
        sim_urban.ravel()[top] = True
        remaining -= k
        iterations += 1
        per_year_alloc.append(k)
        if k < min(per_year, requested):          # the pool limited this step
            exhausted = True

    log = dict(requested=requested, allocated=requested - remaining,
               unallocated=int(max(remaining, 0)), iterations=iterations,
               exhausted=bool(exhausted), per_year=per_year_alloc)
    if log["unallocated"] > 0:
        out(f"        !  CONVERGENCE: {log['unallocated']:,} of {requested:,} cells "
            f"({100 * log['unallocated'] / max(requested, 1):.1f}%) could NOT be "
            f"allocated ("
            f"{'candidate pool exhausted' if exhausted else 'ran out of years'})")
    return sim_urban, log


def run_validation(rf, feats, cfg, raster_dir, norm_dir):
    """Simulate VAL_BASELINE -> VAL_TARGET and score it against the truth.

    The predictor stack is always built from cfg["static_predictors"], the
    run's actual driver list, so the feature order matches `feats` for every
    factor - baseline and driver variant alike.
    """
    (static_feats, static_stack, night, pop,
     _, valid, pixel_res) = load_static_for(VAL_BASELINE, cfg["static_predictors"],
                                            raster_dir, norm_dir)
    base_cand = base_candidate_static(valid, raster_dir)
    b_raw, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{VAL_BASELINE}",
                                   raster_dir), as_int=True)
    baseline_urban = (b_raw == 1)
    candidate = base_cand & (~baseline_urban)

    # Demand: the Markov rate calibrated on a leakage-free window that matches
    # the tested forecast window's span but ENDS at VAL_BASELINE, so factor B1
    # influences the validation metrics too without ever touching the target.
    vcal1, vcal2 = validation_calib_window(cfg["markov_calib"])
    annual, _, _, _ = markov_annual_rate(vcal1, vcal2, valid, raster_dir, verbose=False)
    T = VAL_TARGET - VAL_BASELINE
    n_new = int(round((1 - (1 - annual) ** T) * int(candidate.sum())))

    sim, log = simulate(rf, feats, static_feats, static_stack, night, pop,
                        base_cand, baseline_urban.copy(), n_new, T, pixel_res,
                        cfg["nbr_size"], cfg["nbr_base"])

    actual_raw, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{VAL_TARGET}",
                                        raster_dir), as_int=True)
    actual = (actual_raw == 1)
    oa = accuracy_score(actual[valid].astype(int), sim[valid].astype(int))
    kappa = cohen_kappa_score(actual[valid].astype(int), sim[valid].astype(int))
    ref_ch = actual & (~baseline_urban) & candidate
    sim_ch = sim & (~baseline_urban) & candidate
    hits = int(np.sum(ref_ch & sim_ch))
    misses = int(np.sum(ref_ch & ~sim_ch))
    fa = int(np.sum(sim_ch & ~ref_ch))

    return dict(oa=oa, kappa=kappa,
                fom=100.0 * hits / max(hits + misses + fa, 1),
                vcalib=f"{vcal1}-{vcal2}",
                conv_requested=log["requested"], conv_allocated=log["allocated"],
                conv_unallocated=log["unallocated"], conv_iterations=log["iterations"])


def run_forecast(rf, feats, cfg, raster_dir, norm_dir):
    """Forecast to 2040 under BOTH demand narratives, returning areas and maps.

    The maps are needed so each run can be compared SPATIALLY against the
    baseline run: when a factor leaves the quantity unchanged, every difference
    between the maps is pure relocation of the same growth.
    """
    (static_feats, static_stack, night, pop,
     _, valid, pixel_res) = load_static_for(FORECAST_BASELINE, cfg["static_predictors"],
                                            raster_dir, norm_dir)
    base_cand = base_candidate_static(valid, raster_dir)
    b_raw, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{FORECAST_BASELINE}",
                                   raster_dir), as_int=True)
    baseline_urban = (b_raw == 1)
    cell_ha = (pixel_res ** 2) / 10_000.0
    periods = list(zip([FORECAST_BASELINE] + HORIZONS[:-1], HORIZONS))

    # --- Markov demand: the observed rate applied to the depleting pool -----
    annual, _, _, _ = markov_annual_rate(*cfg["markov_calib"], valid, raster_dir,
                                         verbose=False)
    sim_m, logs_m = baseline_urban.copy(), []
    for y0, y1 in periods:
        n_years = y1 - y0
        cand_now = int((base_cand & (~sim_m)).sum())
        n_new = int(round((1 - (1 - annual) ** n_years) * cand_now))
        sim_m, lg = simulate(rf, feats, static_feats, static_stack, night, pop,
                             base_cand, sim_m, n_new, n_years, pixel_res,
                             cfg["nbr_size"], cfg["nbr_base"])
        logs_m.append(lg)

    # --- Population demand: land-per-capita times the head-count increase ---
    cpp, _, _ = cells_per_person(*cfg["pop_calib"], POPULATION_TOTALS, valid,
                                 raster_dir, verbose=False)
    sim_p, logs_p = baseline_urban.copy(), []
    for y0, y1 in periods:
        n_years = y1 - y0
        n_new = int(round((POPULATION_TOTALS[y1] - POPULATION_TOTALS[y0]) * cpp))
        sim_p, lg = simulate(rf, feats, static_feats, static_stack, night, pop,
                             base_cand, sim_p, n_new, n_years, pixel_res,
                             cfg["nbr_size"], cfg["nbr_base"])
        logs_p.append(lg)

    return dict(markov_ha=int(sim_m.sum()) * cell_ha,
                population_ha=int(sim_p.sum()) * cell_ha,
                baseline_ha=int(baseline_urban.sum()) * cell_ha,
                markov_map=sim_m, population_map=sim_p,
                baseline_urban=baseline_urban, valid=valid,
                pixel_res=pixel_res, base_cand=base_cand,
                conv_markov=aggregate_logs(logs_m),
                conv_pop=aggregate_logs(logs_p))


def aggregate_logs(logs):
    """Collapse the per-period allocation ledgers into one run-level summary."""
    return dict(requested=sum(l["requested"] for l in logs),
                allocated=sum(l["allocated"] for l in logs),
                unallocated=sum(l["unallocated"] for l in logs),
                iterations=sum(l["iterations"] for l in logs),
                exhausted=any(l["exhausted"] for l in logs))


# =============================================================================
# SECTION 6 - CHECKPOINTING
# =============================================================================


def checkpoint_version(df):
    if "schema_version" not in df.columns or len(df) == 0:
        return 1                      # pre-versioning caches are v1 by definition
    try:
        return int(df["schema_version"].iloc[0])
    except (TypeError, ValueError):
        return 1


def load_checkpoint(partial_csv, cache_dir):
    """Return (done_rows, done_keys) from a previous partial run.

    Refuses a cache written by an incompatible schema instead of resuming into
    it. Factor and value are read as text, so a label such as "3" still
    matches the resume key written by config_label().
    """
    if not partial_csv.exists():
        return [], set()
    df = pd.read_csv(partial_csv, dtype={"factor": str, "value": str})
    ver = checkpoint_version(df)
    missing = [c for c in REQUIRED_RESULT_COLUMNS if c not in df.columns]

    if ver != RESULTS_SCHEMA_VERSION or missing:
        stale = cache_dir / f"partial_results_v{ver}_stale.csv"
        try:
            partial_csv.replace(stale)
        except OSError:
            stale = None
        out()
        out("  " + "!" * 68)
        out(f"  STALE CHECKPOINT IGNORED - written by schema v{ver}, this script "
            f"is v{RESULTS_SCHEMA_VERSION}")
        if missing:
            out(f"  missing columns: {', '.join(missing[:4])}"
                + (f" (+{len(missing) - 4} more)" if len(missing) > 4 else ""))
        out("  Those rows were produced by code that means something different by")
        out("  the same column names, so reusing them would mix incomparable runs")
        out("  in one table.")
        if stale is not None:
            out(f"  The old file is kept as: {stale.name}")
        out("  " + "!" * 68)
        out()
        return [], set()

    rows = df.to_dict("records")
    keys = {f"{r['factor']}|{r['value']}" for r in rows}
    out(f"  RESUME: {len(rows)} completed run(s) in {partial_csv.name} "
        f"(schema v{ver}) - skipping them.")
    out(f"          Delete {cache_dir} to force a clean rerun.")
    return rows, keys


def append_checkpoint(row, partial_csv):
    """Append one completed run immediately, so a crash costs one run, not all."""
    pd.DataFrame([row]).to_csv(partial_csv, mode="a",
                               header=not partial_csv.exists(), index=False)


def baseline_from_cache(npz, meta_json):
    """Reload the global baseline maps, which every other run is measured against.

    Versioned separately from the results schema and deliberately so: the maps
    are simulation OUTPUT, so they stay valid when only the way results are
    MEASURED changes, and reusing them saves the most expensive single run.
    """
    if not (npz.exists() and meta_json.exists()):
        return None
    meta = json.loads(meta_json.read_text())
    if meta.get("cache_version") != BASELINE_CACHE_VERSION:
        out(f"  Baseline map cache is v{meta.get('cache_version')}, this script is "
            f"v{BASELINE_CACHE_VERSION} - recomputing the baseline run.")
        return None
    z = np.load(npz)
    out("  RESUME: baseline maps loaded from cache (skipping the baseline run).")
    return dict(markov_map=z["markov_map"], population_map=z["population_map"],
                baseline_urban=z["baseline_urban"], valid=z["valid"],
                base_cand=z["base_cand"], meta=meta)


def cache_baseline(base_fc, base_val, npz, meta_json, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz,
                        markov_map=base_fc["markov_map"],
                        population_map=base_fc["population_map"],
                        baseline_urban=base_fc["baseline_urban"],
                        valid=base_fc["valid"],
                        base_cand=base_fc["base_cand"])
    meta_json.write_text(json.dumps(dict(
        cache_version=BASELINE_CACHE_VERSION,
        markov_ha=base_fc["markov_ha"], population_ha=base_fc["population_ha"],
        pixel_res=base_fc["pixel_res"], baseline_ha=base_fc["baseline_ha"],
        val=base_val,
        conv_markov=base_fc["conv_markov"], conv_pop=base_fc["conv_pop"],
    ), default=str, indent=2))


# =============================================================================
# SECTION 7 - SUMMARY AND VERDICT
# =============================================================================


def noise_floor(df):
    """The E3 seed spread: the smallest difference this experiment can resolve."""
    if "E3_random_seed" not in set(df["factor"]):
        return None
    g = df[df.factor == "E3_random_seed"]
    nb = g[~g.is_baseline]
    return dict(
        area_pct=100.0 * (g["new_2040_markov_ha"].max() - g["new_2040_markov_ha"].min())
        / max(g["new_2040_markov_ha"].mean(), 1e-9),
        fom=float(g["fom_pct"].max() - g["fom_pct"].min()),
        kappa=float(g["kappa"].max() - g["kappa"].min()),
        reloc=float(max(nb["mk_relocated_pct"].max(), nb["pop_relocated_pct"].max()))
        if len(nb) else np.nan,
    )


def verdict(g, floor):
    """SIGNAL versus noise, judged against the seed floor.

    This is the point of the whole E3 factor. Without it a reader ranks the
    factors by swing and discusses the top few - but a factor that moves an
    output LESS than re-seeding the same model does has not been distinguished
    from stochastic noise and must not be ranked at all.
    """
    if floor is None:
        return "? (no E3)"
    nb = g[~g.is_baseline]
    if len(nb) == 0:
        return "-"
    # E3 IS the floor: it cannot clear itself, and calling it "noise" invites
    # the misreading that the seed does not matter. It is the reference.
    if str(g["factor"].iloc[0]) == "E3_random_seed":
        return "= THE FLOOR"
    # Swings on NEW growth, the quantity a factor can actually move.
    mk = 100 * (g["new_2040_markov_ha"].max() - g["new_2040_markov_ha"].min()) \
        / max(g["new_2040_markov_ha"].mean(), 1e-9)
    pp = 100 * (g["new_2040_pop_ha"].max() - g["new_2040_pop_ha"].min()) \
        / max(g["new_2040_pop_ha"].mean(), 1e-9)
    rl = float(max(nb["mk_relocated_pct"].max(), nb["pop_relocated_pct"].max()))
    fo = float(g["fom_pct"].max() - g["fom_pct"].min())
    hits = []
    if max(mk, pp) > max(floor["area_pct"], 1e-9):
        hits.append("area")
    if np.isfinite(floor["reloc"]) and rl > floor["reloc"]:
        hits.append("relocation")
    if fo > floor["fom"]:
        hits.append("FoM")
    return "SIGNAL: " + " + ".join(hits) if hits else "noise"


def build_summary(df, factors, tbl_dir):
    """One row per factor: the ranges, the elasticity and the verdict."""
    floor = noise_floor(df)
    recs = []
    for factor, g in df.groupby("factor"):
        base_row = g[g.is_baseline].iloc[0]
        kind = base_row["kind"]
        bm, bp = base_row["area_2040_markov_ha"], base_row["area_2040_pop_ha"]
        m_min, m_max = g["area_2040_markov_ha"].min(), g["area_2040_markov_ha"].max()
        p_min, p_max = g["area_2040_pop_ha"].min(), g["area_2040_pop_ha"].max()

        def abs_max(col):
            v = g[col].dropna()
            return float(v.iloc[v.abs().values.argmax()]) if len(v) else np.nan

        el_mk, el_pop = abs_max("elast_markov"), abs_max("elast_pop")
        el_fom, el_fl = abs_max("elast_fom"), abs_max("elast_flood")
        is_categorical = not np.isfinite(g["param_numeric"]).any()

        # Which demand mode does this factor ACTUALLY move? The headline
        # elasticity follows the factor, not a fixed mode. Reporting only the
        # Markov elasticity is a real reporting trap: a land-per-capita factor
        # moves the POPULATION area substantially while its Markov elasticity
        # is structurally zero, so a Markov-only summary would show 0.0 for one
        # of the largest drivers in the analysis and make it look inert.
        # Swing = range of the 2040 area across the values tested, as a share
        # of the baseline's NEW growth (2040 minus 2025). Dividing by the total
        # 2040 area would include the ~21,000 ha already urban in 2025 and
        # shrink every effect about tenfold; that total-area swing is kept in
        # *_swing_total_pct for reference only.
        bm_new = bm - base_row["area_2025_ha"]
        bp_new = bp - base_row["area_2025_ha"]
        mk_swing = 100 * (m_max - m_min) / bm_new if bm_new else np.nan
        pp_swing = 100 * (p_max - p_min) / bp_new if bp_new else np.nan
        mk_swing_total = 100 * (m_max - m_min) / bm if bm else np.nan
        pp_swing_total = 100 * (p_max - p_min) / bp if bp else np.nan
        if (mk_swing or 0) <= 1e-9 and (pp_swing or 0) <= 1e-9:
            prim_mode, el_prim = "none (cannot move area)", np.nan
        elif pp_swing > mk_swing:
            prim_mode, el_prim = "population", el_pop
        else:
            prim_mode, el_prim = "markov", el_mk

        cat = lambda v: ("n/a (categorical)" if is_categorical
                         else (round(v, 3) if np.isfinite(v) else np.nan))

        recs.append(dict(
            factor=factor, kind=kind, baseline_value=base_row["value"],
            values_tested="; ".join(g["value"].astype(str)),
            markov_2040_range_ha=f"{m_min:,.0f}-{m_max:,.0f}",
            markov_swing_pct=round(mk_swing, 2),
            markov_swing_total_pct=round(mk_swing_total, 2),
            pop_2040_range_ha=f"{p_min:,.0f}-{p_max:,.0f}",
            pop_swing_pct=round(pp_swing, 2),
            pop_swing_total_pct=round(pp_swing_total, 2),
            elasticity_markov=cat(el_mk), elasticity_pop=cat(el_pop),
            primary_area_mode=prim_mode, elasticity_area=cat(el_prim),
            elasticity_fom=cat(el_fom), elasticity_flood=cat(el_fl),
            mk_relocated_max_pct=round(g["mk_relocated_pct"].max(), 2),
            pop_relocated_max_pct=round(g["pop_relocated_pct"].max(), 2),
            mk_jaccard_min=round(g["mk_jaccard_growth"].min(), 3),
            pop_jaccard_min=round(g["pop_jaccard_growth"].min(), 3),
            flood_severity_range=f"{g['mk_flood_severity'].min():.3f}-"
                                 f"{g['mk_flood_severity'].max():.3f}",
            flood_high_pct_range=f"{g['mk_flood_high_pct'].min():.1f}-"
                                 f"{g['mk_flood_high_pct'].max():.1f}",
            flood_highmed_pct_range=f"{g['mk_flood_highmed_pct'].min():.1f}-"
                                    f"{g['mk_flood_highmed_pct'].max():.1f}",
            lpi_range=f"{g['mk_lpi_pct'].min():.2f}-{g['mk_lpi_pct'].max():.2f}",
            lsi_range=f"{g['mk_lsi'].min():.3f}-{g['mk_lsi'].max():.3f}",
            patch_density_range=f"{g['mk_patch_density'].min():.3f}-"
                                f"{g['mk_patch_density'].max():.3f}",
            fom_range=f"{g['fom_pct'].min():.1f}-{g['fom_pct'].max():.1f}",
            kappa_range=f"{g['kappa'].min():.3f}-{g['kappa'].max():.3f}",
            auc_range=(f"{g['spatial_cv_auc'].min():.3f}-{g['spatial_cv_auc'].max():.3f}"
                       if kind == "model" else "unchanged (forest not retrained)"),
            unallocated_max=int(g["conv_total_unallocated"].max()),
            verdict=verdict(g, floor),
        ))

    s = pd.DataFrame(recs)
    order = {f: i for i, f in enumerate(factors)}
    s["_max_swing"] = s[["markov_swing_pct", "pop_swing_pct"]].max(axis=1)
    s["_o"] = s["factor"].map(order)
    s = (s.sort_values(["_max_swing", "_o"], ascending=[False, True])
          .drop(columns=["_max_swing", "_o"]).reset_index(drop=True))
    s.to_csv(tbl_dir / "sensitivity_summary.csv", index=False)
    out("  Saved: sensitivity_summary.csv")
    return s


# =============================================================================
# SECTION 8 - FIGURES
# =============================================================================


def _style(ax, xlabel=None, ylabel=None, title=None, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    if title:
        ax.set_title(title, color=INK)
    return ax


def fig_tornado(df, col, title, xlabel, base, fig_dir):
    """Percentage change in one output, per factor, ordered by magnitude."""
    recs = []
    for factor, g in df.groupby("factor"):
        b = g[g.is_baseline]
        if b.empty or not np.isfinite(b[col].iloc[0]) or b[col].iloc[0] == 0:
            continue
        b = b[col].iloc[0]
        nb = g[~g.is_baseline][col].dropna()
        if nb.empty:
            continue
        lo, hi = 100 * (nb.min() - b) / b, 100 * (nb.max() - b) / b
        recs.append((factor, lo, hi, max(abs(lo), abs(hi))))
    if not recs:
        out(f"  Skipped: {base} (no comparable runs)")
        return []
    recs.sort(key=lambda r: r[3])
    y = np.arange(len(recs))

    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.52 * len(recs) + 1.6)))
    for i, (_, lo, hi, _) in enumerate(recs):
        ax.barh(i, hi - lo, left=lo, height=0.52,
                color=C_MODE["markov"] if max(abs(lo), abs(hi)) > 1 else C_NEUTRAL)
        if abs(hi - lo) > 1e-9:
            ax.text(hi + 0.2, i, f"{lo:+.1f} to {hi:+.1f}%", va="center",
                    fontsize=7.5, color=MUTED)
        else:
            ax.text(0.2, i, "no change (structural)", va="center",
                    fontsize=7.5, color=MUTED)
    ax.axvline(0, color=INK, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in recs], fontsize=8.5)
    _style(ax, xlabel, None, title)
    fig.tight_layout()
    return save_fig(fig, fig_dir / base)


def fig_relocation(df, fig_dir):
    """How much does each factor MOVE the growth, holding the quantity fixed?

    The companion to the area tornado: factors such as the neighbourhood size
    and the driver selection cannot change the 2040 TOTAL, which the demand
    calculation fixes, but they do change where the growth lands.
    """
    recs = []
    for factor, g in df.groupby("factor"):
        nb = g[~g.is_baseline]
        if nb.empty:
            continue
        recs.append((factor, nb["mk_relocated_pct"].max(),
                     nb["pop_relocated_pct"].max()))
    if not recs:
        out("  Skipped: fig_relocation")
        return []
    recs.sort(key=lambda r: max(r[1], r[2]))
    y = np.arange(len(recs))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.58 * len(recs) + 1.6)))
    b1 = ax.barh(y - h / 2, [r[1] for r in recs], h, label="Markov demand",
                 color=C_MODE["markov"])
    b2 = ax.barh(y + h / 2, [r[2] for r in recs], h, label="Population demand",
                 color=C_MODE["population"])
    ax.bar_label(b1, fmt="%.1f%%", fontsize=7, padding=2, color=MUTED)
    ax.bar_label(b2, fmt="%.1f%%", fontsize=7, padding=2, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in recs], fontsize=8.5)
    _style(ax, "Maximum share of the baseline's new-growth cells relocated (%)",
           None, "Spatial sensitivity - how much each factor moves the growth")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_relocation")


def fig_flood_exposure(df, fig_dir):
    """Flood exposure of newly urbanised cells, against the random null."""
    g = df.sort_values(["factor", "value"])
    labels = [f"{r.factor.split('_')[0]}={r.value}" for _, r in g.iterrows()]
    x = np.arange(len(labels))
    null_h = g["flood_null_pct"].iloc[0]
    null_hm = g["flood_null_highmed_pct"].iloc[0]

    fig, ax = plt.subplots(figsize=(max(9, 0.42 * len(labels) + 3), 5.0))
    ax.bar(x - 0.2, g["mk_flood_high_pct"], 0.38, label="Class 1 (Alta)", color=C_BAD)
    ax.bar(x + 0.2, g["mk_flood_highmed_pct"], 0.38, label="Class 1 + 2 (Alta + Media)",
           color=C_WARN)
    ax.axhline(null_h, color=C_BAD, linestyle="--", linewidth=1.2,
               label=f"Random null, class 1 ({null_h:.1f}%)")
    ax.axhline(null_hm, color=C_WARN, linestyle="--", linewidth=1.2,
               label=f"Random null, class 1 + 2 ({null_hm:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    _style(ax, None, "Share of newly urbanised cells (%)",
           "Flood exposure of new growth, against a random-allocation null",
           axis="y")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_flood_exposure")


def fig_elasticity(df, fig_dir):
    """Arc elasticity per factor; categorical factors are shown as not applicable."""
    recs = []
    for factor, g in df.groupby("factor"):
        if not np.isfinite(g["param_numeric"]).any():
            recs.append((factor, np.nan, np.nan))
            continue

        def abs_max(col):
            v = g[col].dropna()
            return float(v.iloc[v.abs().values.argmax()]) if len(v) else np.nan

        recs.append((factor, abs_max("elast_markov"), abs_max("elast_pop")))
    recs.sort(key=lambda r: max(abs(np.nan_to_num(r[1])), abs(np.nan_to_num(r[2]))))
    y = np.arange(len(recs))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.58 * len(recs) + 1.6)))
    ax.barh(y - h / 2, [0 if not np.isfinite(r[1] or np.nan) else r[1] for r in recs],
            h, label="2040 area, Markov demand", color=C_MODE["markov"])
    ax.barh(y + h / 2, [0 if not np.isfinite(r[2] or np.nan) else r[2] for r in recs],
            h, label="2040 area, population demand", color=C_MODE["population"])
    for i, (_, a, b) in enumerate(recs):
        if not np.isfinite(a or np.nan) and not np.isfinite(b or np.nan):
            ax.text(0.01, i, "  not applicable (categorical factor)", va="center",
                    fontsize=7.5, color=MUTED)
    ax.axvline(0, color=INK, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in recs], fontsize=8.5)
    _style(ax, "Arc elasticity (% change in output per % change in parameter)",
           None, "Elasticity of the 2040 area to each ratio-scale factor")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_elasticity")


def fig_by_factor(df, fig_dir):
    """One panel per factor: the four headline outputs across its tested values."""
    factors = list(dict.fromkeys(df["factor"]))
    n = len(factors)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 3.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, factor in zip(axes, factors):
        g = df[df.factor == factor]
        x = np.arange(len(g))
        ax.plot(x, g["fom_pct"], "o-", color=C_MODE["markov"], linewidth=2,
                markersize=5, label="Figure of Merit (%)")
        ax.plot(x, g["kappa"] * 100, "s--", color=C_MODE["population"],
                linewidth=1.6, markersize=4, label="Kappa x 100")
        ax.set_xticks(x)
        ax.set_xticklabels(g["value"].astype(str), fontsize=7.5, rotation=20)
        _style(ax, None, None, factor, axis="y")
        ax.title.set_fontsize(9.5)
        ax.legend(frameon=False, fontsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Validation performance across each factor's tested values",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_by_factor")


# =============================================================================
# SECTION 9 - TABLES AND REPORT
# =============================================================================


def tbl_factor_design(factors):
    rows = []
    for name, (key, values, base_value, kind) in factors.items():
        rows.append({
            "Factor": name,
            "Configuration key": key,
            "Values tested": "; ".join(config_label(v) for v in values),
            "Baseline": config_label(base_value),
            "Kind": "retrains the forest" if kind == "model" else "simulation only",
            "Elasticity": ("ratio scale" if np.isfinite(param_numeric(name, values[0]))
                           else "categorical (not applicable)"),
        })
    return pd.DataFrame(rows)


def tbl_summary(s):
    cols = {"factor": "Factor", "kind": "Kind", "values_tested": "Values tested",
            "markov_2040_range_ha": "2040 area, Markov (ha)",
            "markov_swing_pct": "Swing, share of new growth (%)",
            "pop_2040_range_ha": "2040 area, population (ha)",
            "pop_swing_pct": "Swing, share of new growth (%)",
            "mk_relocated_max_pct": "Relocated, max (%)",
            "fom_range": "Figure of Merit (%)",
            "kappa_range": "Kappa", "auc_range": "Spatial-CV AUC",
            "verdict": "Verdict vs seed floor"}
    return s[list(cols)].rename(columns=cols)


def tbl_elasticity(s):
    cols = {"factor": "Factor", "primary_area_mode": "Mode it can move",
            "elasticity_markov": "Elasticity, Markov new growth",
            "elasticity_pop": "Elasticity, population new growth",
            "elasticity_fom": "Elasticity, Figure of Merit",
            "elasticity_flood": "Elasticity, flood exposure"}
    return s[list(cols)].rename(columns=cols)


def tbl_morphology(s):
    cols = {"factor": "Factor", "lsi_range": "LSI",
            "patch_density_range": "Patch density", "lpi_range": "LPI (%)",
            "flood_high_pct_range": "Flood class 1 (%)",
            "flood_highmed_pct_range": "Flood class 1 + 2 (%)",
            "flood_severity_range": "Flood severity",
            "unallocated_max": "Unallocated cells, max"}
    return s[list(cols)].rename(columns=cols)


def tbl_runs(df):
    cols = {"factor": "Factor", "value": "Value", "is_baseline": "Baseline",
            "spatial_cv_auc": "Spatial-CV AUC", "kappa": "Kappa",
            "fom_pct": "Figure of Merit (%)",
            "area_2040_markov_ha": "2040 area, Markov (ha)",
            "area_2040_pop_ha": "2040 area, population (ha)",
            "mk_relocated_pct": "Relocated (%)",
            "mk_jaccard_growth": "Jaccard",
            "mk_flood_high_pct": "Flood class 1 (%)",
            "mk_lsi": "LSI", "conv_total_unallocated": "Unallocated"}
    present = {k: v for k, v in cols.items() if k in df.columns}
    return df[list(present)].rename(columns=present)


def fmt_text_table(headers, rows):
    hdr = [str(h) for h in headers]
    body = [[str(c) for c in r] for r in rows]
    if not body:
        return []
    w = [max(len(hdr[i]), *(len(r[i]) for r in body)) for i in range(len(hdr))]
    lines = ["  ".join(hdr[i].ljust(w[i]) if i == 0 else hdr[i].rjust(w[i])
                       for i in range(len(hdr))),
             "  ".join("-" * w[i] for i in range(len(hdr)))]
    for r in body:
        lines.append("  ".join(r[i].ljust(w[i]) if i == 0 else r[i].rjust(w[i])
                               for i in range(len(hdr))))
    return lines


def write_report(df, s, factors, report_dir):
    floor = noise_floor(df)
    L = ["ONE-AT-A-TIME SENSITIVITY ANALYSIS: SUMMARY REPORT", "=" * 70,
         "Method: one factor is varied at a time from a fixed baseline; all",
         "others are held constant. The question is not which value is right but",
         "whether the CONCLUSION survives the range of defensible values.",
         "",
         f"Runs completed      : {len(df)} across {df['factor'].nunique()} factors",
         f"Forecast baseline   : {FORECAST_BASELINE} -> {HORIZONS}",
         f"Validation window   : {VAL_BASELINE} -> {VAL_TARGET}",
         f"Results schema      : v{RESULTS_SCHEMA_VERSION}",
         "",
         "WHAT EACH FACTOR CAN ACTUALLY AFFECT", "-" * 70,
         "The 2040 urban AREA is set entirely by the demand calculation:",
         "    Markov      annual rate(markov_calib) x candidate pool",
         "    Population  population change x land-per-capita(pop_calib)",
         "Neither formula involves the Random Forest, the neighbourhood, or the",
         "cross-validation block size. Those factors therefore CANNOT change the",
         "total area, and a 0% area swing for them is STRUCTURAL rather than",
         "evidence of robustness. Area swings and elasticities are measured on",
         "NEW growth (2040 area minus the 2025 urban area), not on the total",
         "area, which the existing city would dilute about tenfold.",
         "What these factors change is WHERE growth is allocated,",
         "which is captured by:",
         "    RELOCATED %      share of the baseline's new-growth cells that the",
         "                     run placed somewhere else (the quantity is fixed,",
         "                     so this is pure relocation)",
         "    JACCARD          overlap of the new-growth footprints",
         "                     (1.0 = identical allocation, 0.0 = disjoint)",
         "    FIGURE OF MERIT  agreement with the OBSERVED "
         f"{VAL_BASELINE}-{VAL_TARGET} change",
         "    FLOOD EXPOSURE   susceptibility of the cells newly urbanised",
         "    MORPHOLOGY       LSI, LPI and patch density of the 2040 city",
         "",
         "So each factor must be read against the metric it can actually move:",
         "    2040 area          <- the calibration windows only",
         "    Relocation / FoM   <- neighbourhood, driver selection, forest",
         "    Flood / morphology <- any factor that moves the allocation",
         "    Spatial-CV AUC     <- driver selection, block size, forest settings",
         "",
         "Validation calibration windows are span-matched to each tested Markov",
         f"window but shifted to end at {VAL_BASELINE} (nearest available urban",
         "year), so the tested window influences BOTH the forecast and the",
         f"validation with no leakage of the {VAL_BASELINE}-{VAL_TARGET} target.",
         ""]

    if floor is not None:
        L += ["THE NOISE FLOOR (factor E3, random seed)", "-" * 70,
              "Re-seeding the identical model changes the result, because the",
              "training-cell draw, the fold assignment and the forest's own",
              "sampling are all stochastic. The spread this produces is the",
              "smallest difference the experiment can resolve:",
              "",
              f"    2040 area        {floor['area_pct']:.3f} %",
              f"    Figure of Merit  {floor['fom']:.2f} percentage points",
              f"    Kappa            {floor['kappa']:.4f}",
              f"    Relocation       {floor['reloc']:.2f} %"
              if np.isfinite(floor["reloc"]) else "    Relocation       n/a",
              "",
              "A factor that moves an output by less than this has NOT been shown",
              "to move it at all. The Verdict column applies that test; a factor",
              "marked 'noise' must not be ranked or discussed as influential,",
              "however large its swing looks next to the others.",
              "",
              "This is a cheap substitute for full replication (2 extra runs",
              "rather than 80+) and assumes the noise floor is roughly constant",
              "across the factor space, which must be stated as a limitation.", ""]
    else:
        L += ["THE NOISE FLOOR", "-" * 70,
              "Factor E3 was not run, so there is no noise floor and no factor's",
              "effect can be separated from stochastic variation. Re-run with the",
              "seed factor enabled before ranking the factors.", ""]

    L += ["FACTOR RANKING (largest area swing first)", "-" * 70]
    L += fmt_text_table(
        ["FACTOR", "KIND", "MARKOV %", "POP %", "RELOC %", "FoM RANGE", "VERDICT"],
        [[r.factor, "model" if r.kind == "model" else "sim",
          f"{r.markov_swing_pct:.2f}", f"{r.pop_swing_pct:.2f}",
          f"{r.mk_relocated_max_pct:.2f}", r.fom_range, r.verdict]
         for _, r in s.iterrows()])

    L += ["", "ELASTICITY", "-" * 70,
          "Arc (midpoint) elasticity: the % change in the output per % change in",
          "the parameter. The arc form is used because the point form is",
          "asymmetric - it gives a different answer depending on which value is",
          "called the baseline.",
          "",
          "Elasticity is reported ONLY for factors on a ratio scale. It is left",
          "undefined for the driver leave-one-outs and the seed, where dP/P has",
          "no meaning: 'exclude' is not a number. Encoding categories as 0/1/2 to",
          "force an elasticity would produce a value that changes when the",
          "categories are reordered, which is not a measurement.",
          "",
          "Calibration windows are parameterised by their SPAN IN YEARS. That is",
          "a defensible ratio-scale reading of how much history the calibration",
          "uses, and it is an interpretation rather than a given.", ""]
    L += fmt_text_table(
        ["FACTOR", "MODE IT MOVES", "E(MARKOV)", "E(POP)", "E(FoM)", "E(FLOOD)"],
        [[r.factor, r.primary_area_mode, str(r.elasticity_markov),
          str(r.elasticity_pop), str(r.elasticity_fom), str(r.elasticity_flood)]
         for _, r in s.iterrows()])

    L += ["", "FLOOD EXPOSURE", "-" * 70,
          "Reported against a random-allocation null: the share of CANDIDATE",
          "cells in the high class. Growth can only land on candidate cells, so",
          "that pool is what an unbiased allocator would sample from. A value",
          "above the null means growth is being steered ONTO flood-prone land,",
          "which is the only reading that carries information; the raw percentage",
          "alone is uninterpretable.",
          "",
          f"    Null, class 1        {df['flood_null_pct'].iloc[0]:.2f} %",
          f"    Null, class 1 and 2  {df['flood_null_highmed_pct'].iloc[0]:.2f} %",
          ""]
    if bool(df["flood_is_predictor"].iloc[0]):
        L += ["    The flood layer is ALSO a model predictor, so this metric is",
              "    partly circular: the model was told where the hazard is and is",
              "    then scored on where it put growth relative to it. Report the",
              "    numbers, and state the circularity in the thesis.", ""]

    L += ["CONVERGENCE", "-" * 70,
          "Every run reports an allocation ledger. A non-zero 'unallocated' count",
          "means the demand could not be placed - the candidate pool ran dry or",
          "the years ran out - and such a run's 2040 area is not comparable with",
          "the others.",
          ""]
    bad = df[df["conv_total_unallocated"] > 0]
    if bad.empty:
        L += ["    All runs allocated their full demand (unallocated = 0).", ""]
    else:
        L += [f"    {len(bad)} run(s) did NOT allocate the full demand:", ""]
        L += fmt_text_table(["FACTOR", "VALUE", "UNALLOCATED CELLS"],
                            [[r.factor, r.value, f"{int(r.conv_total_unallocated):,}"]
                             for _, r in bad.iterrows()])
        L += [""]

    L += ["FACTOR DESIGN", "-" * 70]
    for name, (key, values, base_value, kind) in factors.items():
        L += [f"{name}",
              f"    key       : {key}",
              f"    values    : {'; '.join(config_label(v) for v in values)}",
              f"    baseline  : {config_label(base_value)}",
              "    kind      : "
              + ("retrains the forest" if kind == "model" else "simulation only")]
        if name in DRIVER_LOO:
            L += [f"    driver    : {DRIVER_LOO[name]} (leave-one-out)"]
        L += [""]

    L += ["RESULTS - FULL DETAIL", "-" * 70]
    for factor, g in df.groupby("factor", sort=False):
        L.append(f"[{factor}]")
        for _, r in g.iterrows():
            L += [f"  {r['value']}" + ("   (baseline)" if r["is_baseline"] else ""),
                  f"      Kappa {r['kappa']:.4f} | Figure of Merit {r['fom_pct']:.2f}% | "
                  f"overall accuracy {r['overall_acc']:.4f}",
                  f"      2040 area: Markov {r['area_2040_markov_ha']:,.0f} ha | "
                  f"population {r['area_2040_pop_ha']:,.0f} ha",
                  f"      vs baseline: relocated {r['mk_relocated_pct']}% (Markov), "
                  f"{r['pop_relocated_pct']}% (population) | "
                  f"Jaccard {r['mk_jaccard_growth']}",
                  f"      flood: class 1 {r['mk_flood_high_pct']}% "
                  f"({r['mk_flood_excess_pp']:+.2f} pp vs null) | class 1+2 "
                  f"{r['mk_flood_highmed_pct']}% "
                  f"({r['mk_flood_highmed_excess_pp']:+.2f} pp)",
                  f"      morphology: LSI {r['mk_lsi']} | patches "
                  f"{int(r['mk_n_patches']):,} | LPI {r['mk_lpi_pct']}%",
                  f"      validation calibration window: {r['val_calib']}", ""]

    L += ["INTERPRETATION NOTES", "-" * 70,
          "* A 0% area swing is not robustness unless the factor could have moved",
          "  the area in the first place. Check the mode column before reading it",
          "  as a result.",
          "* The forest size (E1) is expected to show almost no effect: more trees",
          "  reduce variance, not bias, and the baseline is already past the",
          "  plateau at this sample size. That is the ANSWER - the forest has",
          "  converged - and not a null result.",
          "* The spatial-CV AUC standard deviation measures transferability across",
          "  held-out blocks, not model stochasticity. Seed-to-seed spread is",
          "  factor E3 and the two must not be conflated.",
          "* Driver factors are leave-one-outs on the retained predictor set. The",
          "  choice between correlated drivers was made upstream by the Substep 7",
          "  multicollinearity screen, and the evidence for it belongs in the",
          "  Substep 7 correlation and VIF tables rather than here.",
          "* The one-at-a-time design measures each factor at the baseline point",
          "  only. It cannot detect interactions between factors, which would",
          "  require a full factorial or a variance-based global method, and that",
          "  limitation must be stated."]
    (report_dir / "sensitivity_report.txt").write_text("\n".join(L), encoding="utf-8")
    out("  Saved: sensitivity_report.txt")


def write_outputs(df, factors, tbl_dir, fig_dir, report_dir):
    """Build every table, figure and report from a completed results frame."""
    order = {f: i for i, f in enumerate(factors)}
    df = (df.assign(_o=df["factor"].map(order))
            .sort_values("_o", kind="stable").drop(columns="_o")
            .reset_index(drop=True))
    df.to_csv(tbl_dir / "sensitivity_results.csv", index=False)
    out(f"  Saved: sensitivity_results.csv  ({len(df)} runs)")

    s = build_summary(df, factors, tbl_dir)

    for names in (
        fig_tornado(df, "area_2040_markov_ha",
                    "Sensitivity of the 2040 urban area (Markov demand)",
                    "Change in the 2040 urban area versus the baseline (%)",
                    "fig_tornado_area_markov", fig_dir),
        fig_tornado(df, "area_2040_pop_ha",
                    "Sensitivity of the 2040 urban area (population demand)",
                    "Change in the 2040 urban area versus the baseline (%)",
                    "fig_tornado_area_population", fig_dir),
        fig_tornado(df, "fom_pct",
                    "Sensitivity of the validation Figure of Merit",
                    "Change in the Figure of Merit versus the baseline (%)",
                    "fig_tornado_fom", fig_dir),
        fig_relocation(df, fig_dir),
        fig_flood_exposure(df, fig_dir),
        fig_elasticity(df, fig_dir),
        fig_by_factor(df, fig_dir),
    ):
        if names:
            out(f"  Saved: {names[0]}")

    write_docx(tbl_dir / "sensitivity_tables.docx", [
        ("Table SA.1  Sensitivity analysis factor design", tbl_factor_design(factors)),
        ("Table SA.2  Sensitivity of the model outputs to each factor, with the "
         "verdict against the random-seed noise floor", tbl_summary(s)),
        ("Table SA.3  Arc elasticity of the model outputs to each ratio-scale "
         "factor", tbl_elasticity(s)),
        ("Table SA.4  Urban form and flood exposure across each factor's tested "
         "range", tbl_morphology(s)),
        ("Table SA.5  Complete sensitivity run record", tbl_runs(df)),
    ])
    out("  Saved: sensitivity_tables.docx")

    write_report(df, s, factors, report_dir)
    (report_dir / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


# =============================================================================
# SECTION 10 - MAIN
# =============================================================================


def main():
    ap = argparse.ArgumentParser(
        description="one-at-a-time sensitivity analysis.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR,
                    help="folder holding the raw processed rasters")
    ap.add_argument("--norm", type=Path, default=NORM_DIR,
                    help="folder holding the Substep 7 normalized predictors")
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT,
                    help="destination folder for all the sensitivity analysis outputs")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild tables, figures and the report from an existing "
                         "sensitivity_results.csv without simulating anything")
    ap.add_argument("--no-rf-factors", action="store_true",
                    help="skip factors E1 and E2 (forest hyperparameters)")
    ap.add_argument("--no-seed-factor", action="store_true",
                    help="skip factor E3; the noise floor is then unavailable")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore the checkpoint and rerun every factor level")
    args = ap.parse_args()

    tbl_dir, fig_dir, report_dir = (args.output / d
                                    for d in ("Tables", "Figures", "Report"))
    cache_dir = args.output / "_cache"
    for d in (tbl_dir, fig_dir, report_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    partial_csv = cache_dir / "partial_results.csv"
    baseline_npz = cache_dir / "baseline_maps.npz"
    baseline_json = cache_dir / "baseline_metrics.json"

    separator("*")
    out("  ONE-AT-A-TIME SENSITIVITY ANALYSIS")
    separator("*")
    out()

    factors = build_factor_grid(include_rf_hyperparams=not args.no_rf_factors,
                                include_seed=not args.no_seed_factor)

    # --- Report-only path: pure reporting, no simulation --------------------
    if args.report_only:
        src = tbl_dir / "sensitivity_results.csv"
        if not src.exists():
            sys.exit(f"  X  --report-only was given but {src} does not exist.")
        section(f"REPORT ONLY - rebuilding outputs from {src.name}")
        write_outputs(pd.read_csv(src), factors, tbl_dir, fig_dir, report_dir)
        separator()
        out(f"  OK  outputs rebuilt in: {args.output}")
        separator()
        return

    rows, done_keys = ([], set()) if args.no_resume else load_checkpoint(partial_csv,
                                                                        cache_dir)

    # --- The baseline forest, reused by every "sim" factor and by every
    #     baseline row of the "model" factors --------------------------------
    section("BASELINE MODEL")
    out("  Training the baseline forest (reused by the CA and demand factors)")
    base_cfg = deepcopy(BASE)
    base_rf, base_feats, base_auc, base_auc_sd = train_rf(
        base_cfg, args.input, args.norm, verbose=True)

    # --- The global baseline run, established ONCE --------------------------
    # Every factor's baseline row is by construction this same configuration,
    # so computing it once lets us reuse it instead of recomputing it per
    # factor, and lets its 2040 maps serve as the reference for every other
    # run's spatial-similarity metrics.
    section("GLOBAL BASELINE RUN")
    cached = baseline_from_cache(baseline_npz, baseline_json) if not args.no_resume else None
    if cached is not None:
        base_fc = dict(markov_map=cached["markov_map"].astype(bool),
                       population_map=cached["population_map"].astype(bool),
                       baseline_urban=cached["baseline_urban"].astype(bool),
                       valid=cached["valid"].astype(bool),
                       base_cand=cached["base_cand"].astype(bool),
                       markov_ha=cached["meta"]["markov_ha"],
                       population_ha=cached["meta"]["population_ha"],
                       pixel_res=cached["meta"]["pixel_res"],
                       baseline_ha=cached["meta"]["baseline_ha"],
                       conv_markov=cached["meta"]["conv_markov"],
                       conv_pop=cached["meta"]["conv_pop"])
        base_val = cached["meta"]["val"]
    else:
        out("  Running the global baseline (the reference for spatial similarity)")
        base_val = run_validation(base_rf, base_feats, base_cfg, args.input, args.norm)
        base_fc = run_forecast(base_rf, base_feats, base_cfg, args.input, args.norm)
        cache_baseline(base_fc, base_val, baseline_npz, baseline_json, cache_dir)

    baseline_maps = {"markov": base_fc["markov_map"],
                     "population": base_fc["population_map"]}
    baseline_urban = base_fc["baseline_urban"]
    baseline_valid = base_fc["valid"]
    pixel_res = base_fc["pixel_res"]
    out(f"  Baseline: Kappa {base_val['kappa']:.4f} | Figure of Merit "
        f"{base_val['fom']:.2f}% | Markov {base_fc['markov_ha']:,.0f} ha | "
        f"population {base_fc['population_ha']:,.0f} ha")
    out()

    # --- Flood setup: class check and the random-allocation null ------------
    section("FLOOD EXPOSURE SETUP")
    flood_setup(baseline_valid, base_fc["base_cand"], BASE["static_predictors"],
                args.input)
    base_flood_m = flood_exposure(baseline_maps["markov"], baseline_urban, baseline_valid)
    base_flood_p = flood_exposure(baseline_maps["population"], baseline_urban, baseline_valid)
    for mode, fl in (("Markov", base_flood_m), ("Population", base_flood_p)):
        out(f"    Baseline new growth [{mode}]: severity {fl['flood_severity_mean']} | "
            f"class 1 {fl['flood_high_pct']}% ({fl['flood_high_excess_pp']:+.2f} pp vs "
            f"null) | class 1+2 {fl['flood_highmed_pct']}% "
            f"({fl['flood_highmed_excess_pp']:+.2f} pp)")
    out()

    total_runs = sum(len(v[1]) for v in factors.values())
    out(f"  {total_runs} factor levels | {len(done_keys)} cached | "
        f"{total_runs - len(done_keys)} to run")
    out("  Every run is checkpointed immediately, so the script can be stopped")
    out("  and restarted without losing completed work.")
    out()

    # =========================== FACTOR LOOP ================================
    run_i = 0
    for factor, (key, values, base_value, kind) in factors.items():
        section(f"FACTOR {factor}   ({kind})")
        for value in values:
            run_i += 1
            cfg, _ = make_config(factors, factor, value)
            is_base = (value == base_value)
            lbl = config_label(value)
            rkey = f"{factor}|{lbl}"
            if rkey in done_keys:
                out(f"  [{run_i}/{total_runs}] {factor} = {lbl}   cached, skipped")
                continue
            out(f"  [{run_i}/{total_runs}] {factor} = {lbl}"
                + ("   (baseline)" if is_base else ""))

            # The baseline row of a "model" factor trains the SAME forest as
            # the cached baseline, so it is not retrained.
            if kind == "model" and not is_base_model(cfg):
                rf, feats, auc, auc_sd = train_rf(cfg, args.input, args.norm,
                                                  verbose=True)
            else:
                rf, feats, auc, auc_sd = base_rf, base_feats, base_auc, base_auc_sd

            if is_base:
                val, fc = base_val, base_fc
            else:
                val = run_validation(rf, feats, cfg, args.input, args.norm)
                fc = run_forecast(rf, feats, cfg, args.input, args.norm)

            sim_m = spatial_similarity(fc["markov_map"], baseline_maps["markov"],
                                       baseline_urban, baseline_valid)
            sim_p = spatial_similarity(fc["population_map"], baseline_maps["population"],
                                       baseline_urban, baseline_valid)
            fl_m = flood_exposure(fc["markov_map"], baseline_urban, baseline_valid)
            fl_p = flood_exposure(fc["population_map"], baseline_urban, baseline_valid)
            ls_m = landscape_metrics(fc["markov_map"], baseline_valid, pixel_res, "mk_")
            ls_p = landscape_metrics(fc["population_map"], baseline_valid, pixel_res, "pop_")

            p_base, p_var = param_numeric(factor, base_value), param_numeric(factor, value)
            # Elasticities on NEW growth (2040 area minus the 2025 urban area,
            # identical in every run). On the total area the existing city
            # dilutes every effect: a 25% change in new growth reads as ~2%.
            new = lambda f, k: f[k] - f["baseline_ha"]
            el_mk = arc_elasticity(new(base_fc, "markov_ha"), new(fc, "markov_ha"),
                                   p_base, p_var)
            el_pop = arc_elasticity(new(base_fc, "population_ha"),
                                    new(fc, "population_ha"), p_base, p_var)
            el_fom = arc_elasticity(base_val["fom"], val["fom"], p_base, p_var)
            # Elasticity is taken on the high-class SHARE, which is a genuine
            # ratio-scale output. The raw class code is ORDINAL: averaging it
            # and taking ratios of the average would be meaningless.
            el_fl = arc_elasticity(base_flood_m["flood_high_pct"],
                                   fl_m["flood_high_pct"], p_base, p_var)

            unalloc = (fc["conv_markov"]["unallocated"] + fc["conv_pop"]["unallocated"]
                       + val["conv_unallocated"])
            out(f"        Kappa {val['kappa']:.4f} | Figure of Merit {val['fom']:.2f}% "
                f"| Markov {fc['markov_ha']:,.0f} ha | population "
                f"{fc['population_ha']:,.0f} ha")
            out(f"        vs baseline: Markov {sim_m['relocated_pct']}% relocated "
                f"(J {sim_m['jaccard_growth']}) | population "
                f"{sim_p['relocated_pct']}% relocated (J {sim_p['jaccard_growth']})")
            out(f"        flood: class 1 {fl_m['flood_high_pct']}% "
                f"({fl_m['flood_high_excess_pp']:+.2f} pp vs null) | morphology: "
                f"LSI {ls_m['mk_lsi']}, {ls_m['mk_n_patches']:,} patches")
            out(f"        convergence: {unalloc:,} unallocated "
                f"{'OK' if unalloc == 0 else '!! see the warning above'}")

            el = lambda v: (round(v, 4) if np.isfinite(v) else np.nan)
            row = dict(
                factor=factor, value=lbl, is_baseline=is_base, kind=kind,
                schema_version=RESULTS_SCHEMA_VERSION, param_numeric=p_var,
                # AUC is only meaningful for factors that retrain the forest
                spatial_cv_auc=(round(auc, 4) if kind == "model" else np.nan),
                auc_sd=(round(auc_sd, 4) if kind == "model" else np.nan),
                kappa=round(val["kappa"], 4), fom_pct=round(val["fom"], 2),
                overall_acc=round(val["oa"], 4), val_calib=val["vcalib"],
                area_2040_markov_ha=round(fc["markov_ha"], 1),
                area_2040_pop_ha=round(fc["population_ha"], 1),
                area_2025_ha=round(fc["baseline_ha"], 1),
                new_2040_markov_ha=round(fc["markov_ha"] - fc["baseline_ha"], 1),
                new_2040_pop_ha=round(fc["population_ha"] - fc["baseline_ha"], 1),
                elast_markov=el(el_mk), elast_pop=el(el_pop),
                elast_fom=el(el_fom), elast_flood=el(el_fl),
                mk_agreement_pct=sim_m["agreement_pct"],
                mk_kappa_vs_base=sim_m["kappa_vs_base"],
                mk_jaccard_growth=sim_m["jaccard_growth"],
                mk_relocated_cells=sim_m["relocated_cells"],
                mk_relocated_pct=sim_m["relocated_pct"],
                pop_agreement_pct=sim_p["agreement_pct"],
                pop_kappa_vs_base=sim_p["kappa_vs_base"],
                pop_jaccard_growth=sim_p["jaccard_growth"],
                pop_relocated_cells=sim_p["relocated_cells"],
                pop_relocated_pct=sim_p["relocated_pct"],
                mk_flood_severity=fl_m["flood_severity_mean"],
                mk_flood_high_pct=fl_m["flood_high_pct"],
                mk_flood_excess_pp=fl_m["flood_high_excess_pp"],
                mk_flood_highmed_pct=fl_m["flood_highmed_pct"],
                mk_flood_highmed_excess_pp=fl_m["flood_highmed_excess_pp"],
                pop_flood_severity=fl_p["flood_severity_mean"],
                pop_flood_high_pct=fl_p["flood_high_pct"],
                pop_flood_excess_pp=fl_p["flood_high_excess_pp"],
                pop_flood_highmed_pct=fl_p["flood_highmed_pct"],
                pop_flood_highmed_excess_pp=fl_p["flood_highmed_excess_pp"],
                flood_null_pct=round(_FLOOD["null_pct"], 2),
                flood_null_highmed_pct=round(_FLOOD["null_highmed_pct"], 2),
                flood_high_classes=str(FLOOD_HIGH_CLASSES),
                flood_is_predictor=_FLOOD["is_predictor"],
                conv_val_unallocated=val["conv_unallocated"],
                conv_mk_requested=fc["conv_markov"]["requested"],
                conv_mk_allocated=fc["conv_markov"]["allocated"],
                conv_mk_unallocated=fc["conv_markov"]["unallocated"],
                conv_mk_iterations=fc["conv_markov"]["iterations"],
                conv_pop_requested=fc["conv_pop"]["requested"],
                conv_pop_allocated=fc["conv_pop"]["allocated"],
                conv_pop_unallocated=fc["conv_pop"]["unallocated"],
                conv_pop_iterations=fc["conv_pop"]["iterations"],
                conv_total_unallocated=unalloc,
            )
            row.update(ls_m)
            row.update(ls_p)
            rows.append(row)
            append_checkpoint(row, partial_csv)       # crash-safe
            out()

    # =========================== OUTPUTS ====================================
    section("TABLES, FIGURES AND REPORT")
    write_outputs(pd.DataFrame(rows), factors, tbl_dir, fig_dir, report_dir)

    separator()
    out("  OK  SENSITIVITY ANALYSIS COMPLETE - SENSITIVITY ANALYSIS")
    separator()
    out(f"\n  Outputs in: {args.output}\n")
    for sub in ("Tables", "Figures", "Report"):
        out(f"    {sub}/")
        for fp in sorted((args.output / sub).iterdir()):
            if fp.is_file():
                out(f"        {fp.name}")
    out()


if __name__ == "__main__":
    main()
