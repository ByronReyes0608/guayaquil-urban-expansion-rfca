"""
=============================================================================
SUBSTEP 11 - URBAN PLANNING SCENARIO ANALYSIS (CA-Markov, policy-constrained)
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================

PURPOSE
    Substeps 7-10 answered "where will Guayaquil expand if nothing changes?". Substep 11
    asks the planning question: "where would it expand under each policy
    strategy, and what would that cost or save?". Six strategies are simulated
    to 2040 with the SAME Random Forest transition potential and the SAME
    CA-Markov engine that Substep 9 validated; only the policy levers differ, so
    every difference between strategies is attributable to the policy and not
    to a different model.

    The script also answers the standard objection to scenario work - that the
    policy parameters are arbitrary - by (a) declaring the justification type of
    every parameter and refusing to run if a parameter claims a regulation it
    cannot cite, and (b) sweeping each contested parameter across its plausible
    range and reporting whether the conclusion survives the choice.

REQUIRED INPUT DATASETS
    Data/Processed_Raster/                       (raw rasters, 30 m, EPSG:32717)
        binary_urban_{2010,2020,2025}.tif        observed urban extent
        Planning_restriction_areas.tif           baseline restriction masks
        Environmental_restriction_areas.tif
        Binary_planning_priority.tif             PUGS expansion areas
        Flood_susceptibility.tif                 1 = Alta, 2 = Media
        DEM_slope.tif                            slope diagnostic / ceiling
        Distance_protected_areas.tif             ecological buffer lever
        Distance_BRT.tif                         transit catchment lever
        Distance_water_network.tif               serviceability levers
        Distance_sewage_network.tif
        Population_2022.tif, night_lights_2025.tif
    Results/S07_Driver_screening/Normalization/Rasters/               (Substep 7 output)
        <predictor>_normalized.tif               the 10 static predictors
    Results/S08_Transition_potential/Model/
        rf_model.joblib                          (Substep 8 output)

EXPECTED OUTPUTS            (Results/S11_Scenarios/)
    Rasters/    sim_<STRATEGY>_<mode>_2040.tif          simulated 2040 extent
                growth_phases_<STRATEGY>_<mode>.tif     1/2/3 = 2030/2035/2040
                diff_vs_BAU_<STRATEGY>_<mode>.tif       spatial redistribution
    Tables/     scenario_results.csv                    one row per run
                scenario_comparison_matrix.csv          main comparison table
                scenario_sweep.csv                      robustness runs
                scenario_tables.docx                    academic (booktabs) tables
    Figures/    fig_scenario_area, fig_scenario_indicators,
                fig_scenario_pugs_split, fig_scenario_urban_form,
                fig_scenario_redirection, fig_scenario_maps,
                fig_scenario_difference_maps, fig_scenario_sweep
                (each as 600-dpi PNG + vector PDF)
    Report/     scenario_report.txt, scenario_sweep_report.txt, run_log.txt

SOFTWARE
    Conda environment thesis_geospatial (environment.yml): Python 3.14
    with numpy, pandas, scipy, rasterio, scikit-learn, joblib, matplotlib and
    python-docx.
    s9_CA_markov_calibration.py  - the simulation engine, imported
    thesis_config.py             - folders and figure export

EXECUTION ORDER
    s7_driver_screening.py
      -> s8_RF_transition_potential.py
      -> s9_CA_markov_calibration.py        (validates the engine)
      -> s10_forecast.py                     (unconstrained forecast)
      -> s11_scenarios.py                     (THIS SCRIPT)
      -> s12_quantification_plan_assessment.py

WHY THE ENGINE IS IMPORTED RATHER THAN RE-IMPLEMENTED
    The scenario runs are only credible because they use the engine whose
    accuracy Substep 9 measured. Importing dynamic_distance, allocate_work_stack
    and assemble_potential makes that identity structural instead of a claim:
    the only difference from the validated loop is the scenario suitability
    weight and the per-strategy neighbourhood base, both of which are explicit
    arguments of simulate_period_scenario below.

RESUMING AN INTERRUPTED RUN
    The base strategies are written to disk BEFORE the parameter sweep starts,
    and every sweep run is checkpointed. Re-running the script resumes the
    sweep where it stopped; delete Results/S11_Scenarios/_cache to force a clean
    rerun.

Run:  python s11_scenarios.py
      python s11_scenarios.py --no-sweep          (base strategies only)
      python s11_scenarios.py --input D:\\rasters --output D:\\results
=============================================================================
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import joblib
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import label as ndi_label
from scipy.ndimage import uniform_filter

# The simulation engine, data loaders, demand calibration and export helpers
# all come from Substep 9, so the scenarios cannot silently diverge from the
# configuration that was validated. sys.path is extended first because IDE
# launchers do not always leave the script's own folder importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from thesis_config import load_population_totals
from s9_CA_markov_calibration import (
    # simulation engine - imported, never re-implemented
    dynamic_distance, make_feature_names, allocate_work_stack,
    assemble_potential,
    # data loading and masks
    read_clean, find_raw, base_candidate_static, load_static,
    # demand calibration
    markov_annual_rate, cells_per_person,
    # configuration shared with the validated run
    URBAN_BASELINE_PREFIX, NEIGHBORHOOD_SIZE, NBR_BASE,
    RASTER_DIR, NORM_DIR, MODEL_PATH, results_dir,
    # logging, styling and export helpers
    out, separator, section, save_fig, write_docx, LOG_LINES,
    plt, INK, MUTED, GRID,
)

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

OUTPUT_ROOT = results_dir(11)       # Results/S11_Scenarios

# --- Forecast window (identical to Substep 10, so the two are comparable) ------
BASELINE_YEAR = 2025                 # observed extent the scenarios start from
HORIZONS      = [2030, 2035, 2040]   # cascading periods: 25->30->35->40
MARKOV_CALIB  = (2020, 2025)         # most recent observed interval
POP_CALIB     = (2010, 2025)         # land-per-capita measurement interval

# Population: INEC Revision 2024 estimates and projections, every year
# 2010-2035, from population_totals.csv (shared with every script). 2040 is the
# only extrapolated figure: it continues the 2030->2035 growth ratio.
POPULATION_TOTALS = load_population_totals()

# --- Policy lever source rasters --------------------------------------------
FLOOD_RASTER           = "Flood_susceptibility"
FLOOD_CLASS_HIGH       = 1           # Alta  (the ordinal codes run BACKWARDS)
FLOOD_CLASS_MEDIUM     = 2           # Media
PLANNING_LIMIT_RASTER  = "Binary_planning_priority"     # 1 = inside PUGS
PROTECTED_DIST_RASTER  = "Distance_protected_areas"
SLOPE_RASTER           = "DEM_slope"
# Distance to major urban equipment is not part of the transit catchment: it
# is already a Random Forest predictor, so boosting it would count the same
# signal twice. The catchment is the BRT network only.
TOD_LAYERS             = ["Distance_BRT"]
TOD_CORE_M             = 500         # pedestrian catchment, full incentive
TOD_EXTENDED_M         = 800         # outer catchment, half the incentive
# Serviceable = within service_buffer_m of BOTH the water and the sewerage
# networks. The electricity layer is not used: it is the CELEC transmission
# network, not household supply, and with it 11,284,358 of 11,343,896 grid
# cells would fall "beyond ANY network", which would make the lever almost
# uniform and the strategy near-identical to BAU by construction.
SERVICE_NETWORKS       = ["water", "sewage"]
SERVICE_RASTERS        = {"water": "Distance_water_network.tif",
                          "sewage": "Distance_sewage_network.tif",
                          "electricity": "Distance_electricity_network.tif"}

# Slope units are NOT guessed. gdaldem and QGIS both default to DEGREES, but a
# raster can be produced in percent, and a "15" ceiling means a steep hillside
# in one and a gentle ramp in the other. Any scenario that sets slope_max is
# refused until this is declared; the startup diagnostic prints the evidence.
SLOPE_UNITS = None                   # "degrees" | "percent" | None

# --- Demand policy ----------------------------------------------------------
# IDENTICAL_DEMAND          False -> each strategy applies its own land-per-
#                           capita target, so 2040 areas differ and the land-
#                           sufficiency question becomes answerable. True ->
#                           every strategy receives BAU's demand, isolating the
#                           purely SPATIAL effect. Both configurations are
#                           defensible; they answer different questions and the
#                           thesis reports this one with the other as companion.
# APPLY_DENSIFICATION_TO_MARKOV   The Markov formula is rate x pool and has no
#                           per-person term, so a density target has no place in
#                           it. Off: applying it would be an extra assumption.
# MARKOV_DEMAND_FIXED_AT_BAU      Stops Markov's land-supply elasticity from
#                           making a protective strategy look effective merely
#                           because it left less land in the pool.
IDENTICAL_DEMAND              = False
APPLY_DENSIFICATION_TO_MARKOV = False
MARKOV_DEMAND_FIXED_AT_BAU    = True

MODES = ["markov", "population"]     # demand narratives run for every strategy

# --- Sweep / resume ---------------------------------------------------------
RUN_SWEEP = True                     # --no-sweep overrides
RESUME    = True                     # reuse checkpointed sweep runs

# --- Figure palette (shared with the other substeps) ------------------------
C_MODE    = {"markov": "#16365c", "population": "#2e8b57"}
C_GOOD, C_BAD, C_WARN = "#2e8b57", "#c0392b", "#e0a526"
C_EXISTING, C_NEW     = "#9aa7b1", "#c0392b"
C_ZONE = {"redir_floodhigh_delta_ha": ("Flood high", "#c0392b"),
          "redir_floodmed_delta_ha":  ("Flood medium", "#e0a526"),
          "redir_floodsafe_delta_ha": ("Safe land", "#2e8b57"),
          "redir_outpugs_delta_ha":   ("Outside PUGS", "#8a6212"),
          "redir_inpugs_delta_ha":    ("Inside PUGS", "#16365c")}

# =============================================================================
# SECTION 2 - SCENARIO DEFINITIONS
# =============================================================================
# Each entry is one planning strategy. `scenario_type` is the most important
# field in the dictionary and is reported in every table:
#
#   predictive    what happens if nothing changes            -> BAU only
#   normative     what happens IF the city meets this target -> COMPACT_*, TOD
#   intervention  what happens if this regulation is imposed -> ENVIRONMENTAL,
#                                                               INFRASTRUCTURE_LED
#
# Reading a normative scenario as a forecast inverts the meaning of every
# number below, which is why the type travels with the results rather than
# living only in the thesis text.
#
# LEVERS
#   planning_weight     suitability multiplier OUTSIDE the PUGS expansion
#                       areas. One continuous enforcement dial:
#                       1.00 = no policy | 0.30 = guided | 0.00 = strict
#                       (0.00 is applied as a true exclusion, see
#                       build_scenario_layers).
#   flood_high_exclude  prohibit development on flood class 1 (Alta).
#   flood_medium_weight suitability multiplier on flood class 2 (Media).
#   protected_buffer_m  no-build ring around protected areas.
#   slope_max           maximum buildable slope (None = disabled).
#   tod_boost           suitability multiplier inside the transit catchment.
#   nbr_base            neighbourhood floor: the share of its suitability an
#                       isolated cell keeps. Lower = growth hugs the edge.
#   cpp_multiplier      share of BAU's historical land-per-capita the strategy
#                       is assumed to need. A POLICY TARGET being tested.
#   service_buffer_m    radius treated as already served by the trunk networks.
#   service_weight      suitability multiplier beyond that radius.

SCENARIOS = {
    "BAU": dict(
        label="Business as Usual",
        scenario_type="predictive",
        planning_weight=1.00, flood_high_exclude=False, flood_medium_weight=1.00,
        protected_buffer_m=0, slope_max=None, tod_boost=1.00,
        nbr_base=NBR_BASE, cpp_multiplier=1.00,
        service_buffer_m=0, service_weight=1.00,
        description="Observed 2010-2025 behaviour extended to 2040 with no new "
                    "policy. The reference against which every other strategy "
                    "is measured, and the only genuinely predictive run."),

    "COMPACT_STRICT": dict(
        label="Compact Growth - strict enforcement",
        scenario_type="normative",
        planning_weight=0.00, flood_high_exclude=False, flood_medium_weight=1.00,
        protected_buffer_m=0, slope_max=None, tod_boost=1.00,
        nbr_base=0.10, cpp_multiplier=0.75,
        service_buffer_m=0, service_weight=1.00,
        description="Development confined to the PUGS expansion areas and "
                    "pulled hard towards the existing edge, with a 25% "
                    "densification target. An UPPER BOUND on what the "
                    "expansion limit could achieve under perfect compliance - "
                    "not a prediction that compliance will be perfect."),

    "COMPACT_GUIDED": dict(
        label="Compact Growth - guided enforcement",
        scenario_type="normative",
        planning_weight=0.30, flood_high_exclude=False, flood_medium_weight=1.00,
        protected_buffer_m=0, slope_max=None, tod_boost=1.00,
        nbr_base=0.10, cpp_multiplier=0.90,
        service_buffer_m=0, service_weight=1.00,
        description="The same policy with realistic leakage: land outside the "
                    "PUGS areas is strongly discouraged but still buildable, "
                    "which is how expansion limits behave where informal "
                    "settlement is common."),

    "ENVIRONMENTAL": dict(
        label="Environmental Protection",
        scenario_type="intervention",
        planning_weight=1.00, flood_high_exclude=True, flood_medium_weight=0.40,
        protected_buffer_m=500, slope_max=None, tod_boost=1.00,
        nbr_base=NBR_BASE, cpp_multiplier=1.00,
        service_buffer_m=0, service_weight=1.00,
        description="Hazard and ecological regulation without any compactness "
                    "policy: high flood-risk land prohibited, medium strongly "
                    "discouraged, a 500 m no-build ring around protected "
                    "areas. Tests regulation alone."),

    "TOD": dict(
        label="Transit-Oriented Development",
        scenario_type="normative",
        planning_weight=1.00, flood_high_exclude=False, flood_medium_weight=1.00,
        protected_buffer_m=0, slope_max=None, tod_boost=2.00,
        nbr_base=NBR_BASE, cpp_multiplier=0.85,
        service_buffer_m=0, service_weight=1.00,
        description="Growth incentivised inside the pedestrian catchment of "
                    "the BRT mass-transit corridors, "
                    "with a 15% densification target. An incentive strategy "
                    "rather than a restriction."),

    "INFRASTRUCTURE_LED": dict(
        label="Infrastructure-Led Growth",
        scenario_type="intervention",
        planning_weight=1.00, flood_high_exclude=False, flood_medium_weight=1.00,
        protected_buffer_m=0, slope_max=None, tod_boost=1.00,
        nbr_base=NBR_BASE, cpp_multiplier=1.00,
        service_buffer_m=500, service_weight=0.25,
        description="Growth steered onto land the water and sewerage "
                    "trunk networks both already reach. Land beyond "
                    "that radius stays buildable at a quarter of its "
                    "suitability, reflecting that extending a trunk main is "
                    "expensive rather than impossible."),
}

# =============================================================================
# SECTION 3 - PARAMETER JUSTIFICATION
# =============================================================================
# `type` declares what each value CLAIMS to be:
#   normative    a policy TARGET being tested. Needs a clear statement of the
#                policy, NOT an external source. The honest category for most.
#   regulation   claims to represent real law or norm. REQUIRES a source.
#   literature   claims an established standard.      REQUIRES a source.
#   calibrated   derived from this thesis's own analysis. Source = which one.
#
# check_parameter_justification() refuses to run a scenario that uses an
# unsourced regulation/literature parameter, rather than let an invented
# justification reach the thesis. To satisfy it, either cite the norm (PUGS,
# LOOTUGS, COOTAD, MAATE) or retype the parameter as normative and defend it
# as a target being tested - which is a legitimate choice.

PARAMETER_JUSTIFICATION = {
    "planning_weight": dict(
        value="0.00 (strict) / 0.30 (guided)", type="normative", source="",
        statement="Enforcement strength of the PUGS expansion limit. Not an "
                  "estimate of actual compliance: the sweep runs 0.00-0.50 and "
                  "reports whether the conclusion depends on the value.",
        swept=True),
    "cpp_multiplier": dict(
        value="BAU 1.00 | Guided 0.90 | TOD 0.85 | Compact 0.75 | Environmental 1.00",
        type="normative", source="",
        statement="Land-per-capita by strategy: the share of BAU's historical "
                  "land consumption per person that each strategy is assumed "
                  "to need. These are POLICY TARGETS being tested, not "
                  "forecasts of achievable density, so they require a clear "
                  "statement of the policy rather than an external source - "
                  "nobody must prove a 25% densification target is realistic "
                  "in order to ask what would happen if it were met. "
                  "IMPORTANT: with IDENTICAL_DEMAND = False these values DRIVE "
                  "the headline 2040 areas, so the land saved by each strategy "
                  "is exactly what was assumed of it, scaled by population "
                  "growth. Report the sweep, and never present the land saving "
                  "as a modelled result.",
        swept=True),
    "service_buffer_m": dict(
        value="500", type="normative", source="",
        statement="The radius within which land is treated as already "
                  "serviceable by the existing trunk networks. A POLICY TARGET "
                  "being tested, not a claim about connection standards. If "
                  "Interagua or the PUGS define a servicing radius, retype "
                  "this to 'regulation' and cite it.",
        swept=True),
    "service_weight": dict(
        value="0.25", type="normative", source="",
        statement="How strongly development beyond the serviceable radius is "
                  "discouraged. Not an exclusion: unserviced land remains "
                  "buildable at a quarter of its unconstrained suitability, "
                  "which reflects that extending a trunk main is expensive "
                  "rather than impossible. Swept alongside service_buffer_m.",
        swept=True),
    "flood_medium_weight": dict(
        value="0.40", type="normative", source="",
        statement="Strong discouragement of development on medium flood-risk "
                  "land while still permitting it where no alternative "
                  "exists. Swept 0.20-0.60.",
        swept=True),
    "flood_high_exclude": dict(
        value="True", type="normative", source="",
        statement="A prohibition on developing high flood-susceptibility "
                  "(class 1 / Alta) land, TESTED AS A POLICY TARGET rather "
                  "than asserted as existing regulation. If a municipal or "
                  "national norm does prohibit it, retype this to "
                  "'regulation' and cite the norm - the claim becomes stronger.",
        swept=False),
    "protected_buffer_m": dict(
        value="500", type="normative", source="",
        statement="A no-build ring around protected areas, TESTED AS A POLICY "
                  "TARGET rather than asserted as existing regulation. This is "
                  "the normative parameter that most drives the results, so "
                  "the 250-1000 m sweep must be reported alongside the "
                  "headline value, and 500 m must not be described as a "
                  "standard unless a norm is cited.",
        swept=True),
    "slope_max": dict(
        value="None (disabled - see slope_diagnostic)", type="normative", source="",
        statement="Maximum buildable slope. DELIBERATELY DISABLED. The startup "
                  "diagnostic reports what share of the study area any "
                  "candidate threshold would actually exclude; in a flat delta "
                  "city that share is negligible, so a slope ceiling cannot "
                  "function as a policy lever. Reporting that measurement is a "
                  "better answer to 'why no slope scenario?' than a scenario "
                  "that does nothing. If enabled, SLOPE_UNITS must be set and "
                  "the threshold sourced.",
        swept=False),
    "nbr_base": dict(
        value="0.10 (compact) / 0.20 (BAU)", type="calibrated",
        source="Sensitivity analysis factor A2, which tested 0.10/0.20/0.30 as "
               "the literature-standard range; 0.10 is the tested lower bound.",
        statement="Adjacency preference: isolated cells retain only 10% of "
                  "their suitability, so growth hugs the existing edge.",
        swept=False),
    "TOD_CORE_M / TOD_EXTENDED_M": dict(
        value="500 m / 800 m", type="normative", source="",
        statement="Pedestrian catchment radii defining the transit-oriented "
                  "zone, TESTED AS A POLICY TARGET. Unlike the other "
                  "parameters here, 500/800 m does have a genuine basis in the "
                  "TOD literature and in transit-agency practice; typing it as "
                  "normative is the conservative choice, and citing a standard "
                  "TOD reference would strengthen the thesis at no cost.",
        swept=False),
    "tod_boost": dict(
        value="2.00", type="normative", source="",
        statement="Strength of the incentive inside the transit catchment. No "
                  "external basis; swept 1.5-3.0.",
        swept=True),
}


def check_parameter_justification():
    """Refuse to run if a scenario uses a regulation/literature parameter whose
    source is still blank.

    Deliberately a hard stop. The objection this answers is that the parameters
    look arbitrary; the failure mode is filling the table with plausible
    sentences that cite nothing. A parameter that CLAIMS to represent a
    regulation must name it.
    """
    needs_source = {"regulation", "literature"}
    used = {}
    for key, scn in SCENARIOS.items():
        if scn["flood_high_exclude"]:             used.setdefault("flood_high_exclude", []).append(key)
        if scn.get("protected_buffer_m", 0) > 0:  used.setdefault("protected_buffer_m", []).append(key)
        if scn.get("slope_max") is not None:      used.setdefault("slope_max", []).append(key)
        if scn.get("tod_boost", 1.0) != 1.0:      used.setdefault("TOD_CORE_M / TOD_EXTENDED_M", []).append(key)
        if scn.get("service_buffer_m", 0) > 0:    used.setdefault("service_buffer_m", []).append(key)
        if scn.get("service_weight", 1.0) != 1.0: used.setdefault("service_weight", []).append(key)

    problems = []
    for param, scns in used.items():
        j = PARAMETER_JUSTIFICATION.get(param)
        if j and j["type"] in needs_source and not j["source"].strip():
            problems.append(f"    {param}  (type={j['type']}, used by {', '.join(scns)})")
    if problems:
        out("\n  X  UNSOURCED REGULATION/LITERATURE PARAMETERS:\n")
        out("\n".join(problems))
        out("\n     Either cite the actual source (PUGS / LOOTUGS / COOTAD /")
        out("     MAATE / a TOD reference), or change 'type' to 'normative' and")
        out("     defend the value as a policy target being tested.")
        out("\n     Refusing to run: a fabricated justification is worse than no run.\n")
        sys.exit(1)


# --- Sweep definitions -------------------------------------------------------
# Answers "why 0.30 and not 0.50?" by not answering it: run the range and show
# whether the ranking is invariant. Each entry perturbs ONE parameter of ONE
# strategy, so a swept run is identical to its base run in every other respect.

SWEEPS = {
    "planning_weight": dict(
        scenario="COMPACT_GUIDED", param="planning_weight",
        values=[0.00, 0.05, 0.15, 0.30, 0.50],
        note="0.00 = strict enforcement, 0.30 = guided, 0.05 = the 'tiny "
             "leakage' case. One dial, five points."),
    "flood_medium_weight": dict(
        scenario="ENVIRONMENTAL", param="flood_medium_weight",
        values=[0.20, 0.40, 0.60],
        note="Discouragement strength on medium flood-risk land."),
    "protected_buffer_m": dict(
        scenario="ENVIRONMENTAL", param="protected_buffer_m",
        values=[250, 500, 1000],
        note="Ecological buffer width - the lever that most drives the "
             "Environmental result."),
    "tod_boost": dict(
        scenario="TOD", param="tod_boost",
        values=[1.5, 2.0, 3.0],
        note="Incentive strength inside the transit catchment."),
}
CPP_SWEEP = [0.65, 0.75, 0.85, 0.90]     # densification target

# =============================================================================
# SECTION 4 - POPULATION PROJECTION
# =============================================================================


def derive_population_2040(totals):
    """Extend the thesis projection one period beyond its last published year.

    The INEC series ends in 2035. 2040 continues the observed 2030->2035
    growth ratio, which reproduces the 2040 figure reported in the thesis; no
    other year is extrapolated. Mutates and returns the dict so that every
    consumer sees one projection.
    """
    ratio = totals[2035] / totals[2030]
    totals[2040] = int(round(totals[2035] * ratio))
    return totals


# =============================================================================
# SECTION 5 - SCENARIO LAYER CONSTRUCTION
# =============================================================================


def slope_diagnostic(raster_dir):
    """Print the slope distribution so the raster's UNITS can be identified,
    and measure how much land any candidate ceiling would actually exclude.

    In a flat delta city that share is negligible, which is why no strategy
    sets slope_max: reporting the measurement is a stronger answer to "why is
    there no slope scenario?" than adding a scenario that does nothing.
    """
    try:
        slope, _ = read_clean(find_raw(SLOPE_RASTER, raster_dir))
    except Exception as exc:
        out(f"    Slope: could NOT read {SLOPE_RASTER} ({exc})")
        return None
    v = slope[np.isfinite(slope)]
    if v.size == 0:
        out("    Slope: no valid cells")
        return None

    qs = np.percentile(v, [50, 75, 90, 95, 99])
    out(f"    Slope distribution: min {v.min():.2f} | median {qs[0]:.2f} | "
        f"p90 {qs[2]:.2f} | p99 {qs[4]:.2f} | max {v.max():.2f}")
    out("    Share of the study area a ceiling would exclude:")
    for thr in (10, 15, 20, 25, 30):
        out(f"        > {thr:>2}  ->  {100.0 * float((v > thr).mean()):5.2f} %")
    if float((v > 15).mean()) < 0.02:
        out("    NOTE: under 2% of the study area exceeds 15. On this terrain a")
        out("          slope ceiling is not a meaningful policy lever. Slope is")
        out("          also already a Random Forest predictor, so the model")
        out("          reproduces steep-land avoidance without an explicit rule.")
    if SLOPE_UNITS is None:
        out("    SLOPE_UNITS is not declared. The distribution alone does not")
        out("          settle it - these values are plausible as degrees OR as")
        out("          percent. Any scenario setting slope_max will be refused.")
    else:
        out(f"    Slope units declared as {SLOPE_UNITS}")
    return slope


def build_scenario_layers(scn, shape, raster_dir):
    """Translate one strategy's levers into two rasters.

    Returns (extra_exclusion, weight) where

      extra_exclusion : bool, True = additionally excluded ON TOP of the
                        baseline restriction and urban masks that every run
                        shares (including BAU).
      weight          : float32 multiplier on the Random Forest potential;
                        1.0 is neutral, penalties compound multiplicatively,
                        and values above 1 are incentives. Only the RATIO
                        between cells matters, because the allocator ranks.
    """
    extra_exclusion = np.zeros(shape, dtype=bool)
    weight = np.ones(shape, dtype=np.float32)

    # --- Flood susceptibility -----------------------------------------------
    if scn["flood_high_exclude"] or scn["flood_medium_weight"] != 1.0:
        flood, _ = read_clean(find_raw(FLOOD_RASTER, raster_dir), as_int=True)
        if scn["flood_high_exclude"]:
            m = (flood == FLOOD_CLASS_HIGH)
            extra_exclusion |= m
            out(f"      Flood class {FLOOD_CLASS_HIGH} (Alta) EXCLUDED: {int(m.sum()):,} cells")
        if scn["flood_medium_weight"] != 1.0:
            m = (flood == FLOOD_CLASS_MEDIUM)
            weight[m] *= scn["flood_medium_weight"]
            out(f"      Flood class {FLOOD_CLASS_MEDIUM} (Media) weighted "
                f"x{scn['flood_medium_weight']:.2f}: {int(m.sum()):,} cells")

    # --- PUGS expansion areas: one continuous enforcement dial ---------------
    # Strict enforcement (weight 0) is applied as an exclusion rather than a
    # zero weight so that the reported urbanisable pool counts only land the
    # allocator can actually use; a zero-weight cell would sit in the pool
    # forever and inflate it with land that can never be built.
    if scn["planning_weight"] < 1.0:
        pp, _ = read_clean(find_raw(PLANNING_LIMIT_RASTER, raster_dir), as_int=True)
        outside = (pp != 1)
        if scn["planning_weight"] <= 0.0:
            extra_exclusion |= outside
            out(f"      Outside PUGS EXCLUDED: {int(outside.sum()):,} cells")
        else:
            weight[outside] *= scn["planning_weight"]
            out(f"      Outside PUGS weighted x{scn['planning_weight']:.2f}: "
                f"{int(outside.sum()):,} cells")

    # --- Protected-area buffer ----------------------------------------------
    if scn.get("protected_buffer_m", 0) > 0:
        dist, _ = read_clean(find_raw(PROTECTED_DIST_RASTER, raster_dir))
        buf = np.isfinite(dist) & (dist < scn["protected_buffer_m"])
        extra_exclusion |= buf
        out(f"      Protected-area buffer {scn['protected_buffer_m']} m EXCLUDED: "
            f"{int(buf.sum()):,} cells")

    # --- Slope ceiling ------------------------------------------------------
    if scn.get("slope_max") is not None:
        if SLOPE_UNITS is None:
            raise ValueError(
                "slope_max is set but SLOPE_UNITS is None. A threshold of "
                f"{scn['slope_max']} means a steep hillside in degrees and a "
                "gentle ramp in percent - the script will not guess which land "
                "to protect. Check the startup slope diagnostic, declare "
                "SLOPE_UNITS, and cite the norm the threshold comes from.")
        slope, _ = read_clean(find_raw(SLOPE_RASTER, raster_dir))
        m = np.isfinite(slope) & (slope > scn["slope_max"])
        extra_exclusion |= m
        out(f"      Slope > {scn['slope_max']} {SLOPE_UNITS} EXCLUDED: "
            f"{int(m.sum()):,} cells")

    # --- Transit catchment incentive ----------------------------------------
    if scn.get("tod_boost", 1.0) != 1.0:
        core = np.zeros(shape, dtype=bool)
        ext = np.zeros(shape, dtype=bool)
        for stem in TOD_LAYERS:
            d, _ = read_clean(find_raw(stem, raster_dir))
            ok = np.isfinite(d)
            core |= ok & (d <= TOD_CORE_M)
            ext |= ok & (d > TOD_CORE_M) & (d <= TOD_EXTENDED_M)
        ext &= ~core
        b_core = scn["tod_boost"]
        b_ext = 1.0 + (b_core - 1.0) * 0.5      # outer catchment: half the boost
        weight[core] *= b_core
        weight[ext] *= b_ext
        out(f"      TOD core <= {TOD_CORE_M} m boosted x{b_core:.2f}: {int(core.sum()):,} cells")
        out(f"      TOD outer <= {TOD_EXTENDED_M} m boosted x{b_ext:.2f}: {int(ext.sum()):,} cells")

    # --- Infrastructure serviceability --------------------------------------
    # Land beyond service_buffer_m of either required network (water, sewerage)
    # needs a trunk main extended before it can be built on, a real public cost.
    if scn.get("service_buffer_m", 0) > 0 and scn.get("service_weight", 1.0) != 1.0:
        unserviceable = np.zeros(shape, dtype=bool)
        for net in SERVICE_NETWORKS:
            d, _ = read_clean(raster_dir / SERVICE_RASTERS[net])
            near = np.isfinite(d) & (d <= scn["service_buffer_m"])
            unserviceable |= ~near
        finite = np.zeros(shape, dtype=bool)
        for net in SERVICE_NETWORKS:
            d, _ = read_clean(raster_dir / SERVICE_RASTERS[net])
            finite |= np.isfinite(d)
        out(f"      Unserviceable share of mapped cells: "
            f"{100.0 * int((unserviceable & finite).sum()) / max(int(finite.sum()), 1):.1f}%")
        if scn["service_weight"] <= 0.0:
            extra_exclusion |= unserviceable
            out(f"      Beyond {scn['service_buffer_m']} m of the trunk networks "
                f"EXCLUDED: {int(unserviceable.sum()):,} cells")
        else:
            weight[unserviceable] *= scn["service_weight"]
            out(f"      Beyond {scn['service_buffer_m']} m of the trunk networks "
                f"x{scn['service_weight']:.2f}: {int(unserviceable.sum()):,} cells")

    return extra_exclusion, weight


# =============================================================================
# SECTION 6 - SCENARIO SIMULATION
# =============================================================================


def simulate_period_scenario(rf, train_feats, static_feats, static_stack, *,
                             night_layer, pop_layer, base_cand, sim_urban,
                             n_new, n_years, pixel_res, weight, nbr_base,
                             verbose=False):
    """Dynamic annual loop with a scenario suitability weight and a
    per-strategy neighbourhood base.

    Identical to the validated s9.simulate_period except that (a) the
    Random Forest potential is multiplied by `weight` before the neighbourhood
    factor is applied, and (b) `nbr_base` is a strategy lever rather than the
    module constant. Cells whose weighted score falls to zero are never
    allocated, so a weight of 0 behaves as a true exclusion.

    Returns (sim_urban, allocated, unmet).
    """
    feats = make_feature_names(static_feats)
    work, n_static = allocate_work_stack(static_stack, night_layer, pop_layer)

    remaining = int(n_new)
    per_year = int(np.ceil(n_new / max(n_years, 1)))
    allocated = 0

    for yr in range(n_years):
        if remaining <= 0:
            break
        candidate = base_cand & (~sim_urban)
        if not candidate.any():
            break

        work[n_static] = dynamic_distance(sim_urban, pixel_res)          # DYNAMIC
        potential = assemble_potential(rf, train_feats, feats, work, candidate)
        potential = potential * weight                                    # POLICY

        nbr_frac = uniform_filter(sim_urban.astype(np.float32),
                                  size=NEIGHBORHOOD_SIZE, mode="constant")
        combined = potential * (nbr_base + (1.0 - nbr_base) * nbr_frac)   # COMPACTNESS
        combined[~candidate] = -1.0

        k = int(min(per_year, remaining, int(candidate.sum())))
        if k <= 0:
            break
        top_idx = np.argpartition(combined.ravel(), -k)[-k:]
        top_idx = top_idx[combined.ravel()[top_idx] > 0]   # never allocate zero suitability
        if len(top_idx) == 0:
            break

        sim_urban.ravel()[top_idx] = True
        allocated += len(top_idx)
        remaining -= len(top_idx)

        if verbose:
            pool = int((base_cand & ~sim_urban).sum())
            out(f"        Year {yr + 1}/{n_years}: +{len(top_idx):,} (pool {pool:,})")

    return sim_urban, allocated, remaining


# =============================================================================
# SECTION 7 - INDICATORS
# =============================================================================


def growth_metrics(new_growth, flood, planning, cell_ha):
    """Where did the new growth land? Areas, shares, and a flood-exposure index.

    The flood raster is ORDINAL and its codes run BACKWARDS (1 = Alta = worst),
    so the exposure index deliberately re-maps them to high = 1.0, medium = 0.5
    and elsewhere = 0. The raw class code is never averaged.
    """
    n = int(new_growth.sum())
    high = int((new_growth & (flood == FLOOD_CLASS_HIGH)).sum())
    med = int((new_growth & (flood == FLOOD_CLASS_MEDIUM)).sum())
    inside = int((new_growth & (planning == 1)).sum())
    outside = n - inside
    pct = (lambda x: round(100.0 * x / n, 2)) if n else (lambda x: np.nan)

    return dict(
        growth_flood_high_ha=round(high * cell_ha, 1),
        growth_flood_medium_ha=round(med * cell_ha, 1),
        growth_flood_prone_ha=round((high + med) * cell_ha, 1),
        pct_growth_flood_high=pct(high),
        pct_growth_flood_medium=pct(med),
        pct_growth_flood_prone=pct(high + med),
        flood_exposure_index=round((1.0 * high + 0.5 * med) / n, 4) if n else np.nan,
        growth_inside_pugs_ha=round(inside * cell_ha, 1),
        growth_outside_pugs_ha=round(outside * cell_ha, 1),
        pct_growth_inside_pugs=pct(inside),
        pct_growth_outside_pugs=pct(outside),
        pugs_inside_outside_ratio=(round(inside / outside, 3) if outside
                                   else (np.inf if inside else np.nan)),
    )


def urban_form_metrics(sim_urban, valid, pixel_res):
    """Fragmentation metrics of the simulated 2040 landscape.

    Two strategies can produce the same 2040 area, the same share inside the
    PUGS areas and the same flood exposure while building either a coherent
    compact city or a scatter of fragments; these metrics measure that
    difference.

    Computed natively with scipy.ndimage (8-connected patches), so no external
    FRAGSTATS step or additional dependency is required.

      n_patches     discrete urban patches
      patch_density patches per 100 ha of study area    (higher = fragmented)
      lpi_pct       largest patch index, % of the study area in the single
                    biggest contiguous patch            (higher = one mass)
      mean_patch_ha mean patch size
      edge_density  metres of urban/non-urban edge per ha (higher = convoluted)
      lsi           landscape shape index, 0.25*E/sqrt(A); 1.0 = a perfect
                    compact square, larger = more irregular
    """
    b = sim_urban & valid
    cell_ha = (pixel_res ** 2) / 10_000.0
    area_ha_landscape = float(valid.sum()) * cell_ha
    nan_out = dict(n_patches=0, patch_density=np.nan, lpi_pct=np.nan,
                   mean_patch_ha=np.nan, edge_density=np.nan, lsi=np.nan)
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

    return dict(
        n_patches=int(n_patches),
        patch_density=round(100.0 * n_patches / area_ha_landscape, 4),
        lpi_pct=round(100.0 * float(sizes.max()) * cell_ha / area_ha_landscape, 4),
        mean_patch_ha=round(class_ha / n_patches, 4),
        edge_density=round(edge_m / area_ha_landscape, 4),
        lsi=round(0.25 * edge_m / np.sqrt(area_m2), 4) if area_m2 > 0 else np.nan,
    )


def growth_distance_metrics(new_growth, baseline_urban, pixel_res):
    """How far from the existing city did the new growth land?

    The most direct measure of leapfrog available, and the one a planner reads
    instantly: compact growth extends the edge (low mean distance), sprawl
    jumps (high mean, long tail). Reported alongside the patch metrics because
    the two answer different halves of "compact" - distance says how far the
    growth went, patch density says whether it stuck together when it got there.
    """
    nan_out = dict(mean_dist_from_city_m=np.nan, median_dist_from_city_m=np.nan,
                   p90_dist_from_city_m=np.nan, max_dist_from_city_m=np.nan,
                   pct_growth_within_1km=np.nan)
    if not new_growth.any():
        return nan_out
    d = dynamic_distance(baseline_urban, pixel_res)     # metres to the baseline city
    v = d[new_growth]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return nan_out
    return dict(
        mean_dist_from_city_m=round(float(v.mean()), 1),
        median_dist_from_city_m=round(float(np.median(v)), 1),
        p90_dist_from_city_m=round(float(np.percentile(v, 90)), 1),
        max_dist_from_city_m=round(float(v.max()), 1),
        pct_growth_within_1km=round(float(100.0 * (v <= 1000).mean()), 2),
    )


def redirection_matrix(bau_growth, scn_growth, zone, zone_names, cell_ha,
                       demand_equal=True):
    """How many hectares of growth did this strategy REDIRECT, and from where?

    Hectares moved between zones are a direct planning statement, more
    readable than a change in an exposure index.

    IT ONLY MEANS THAT IF DEMAND IS HELD EQUAL. Under identical demand the two
    runs place the same number of cells, so a deficit in one zone MUST reappear
    in another: the growth was moved. Once scenario-specific land-per-capita is
    switched on, a compact strategy places FEWER cells than BAU and the deltas
    stop summing to zero - a zone can lose hectares simply because less growth
    happened anywhere. Calling that "redirected" would credit densification as
    if it were relocation.

    So when demand differs this still returns the per-zone deltas (real and
    useful) but reports `redirected_ha` as NaN rather than a number that would
    be read as something it is not. The demand-normalised shares
    (pct_growth_flood_prone, pct_growth_inside_pugs) remain valid either way
    and are the right place to look for the spatial signal.

    `redirected_ha` is half the sum of |delta|, because every redirected
    hectare appears once as a loss and once as a gain.
    """
    out_d, deltas = {}, []
    bau_total = 0.0
    for code, name in zone_names.items():
        z = (zone == code)
        bau_ha = int((bau_growth & z).sum()) * cell_ha
        scn_ha = int((scn_growth & z).sum()) * cell_ha
        bau_total += bau_ha
        out_d[f"redir_{name}_bau_ha"] = round(bau_ha, 1)
        out_d[f"redir_{name}_scn_ha"] = round(scn_ha, 1)
        out_d[f"redir_{name}_delta_ha"] = round(scn_ha - bau_ha, 1)
        deltas.append(scn_ha - bau_ha)

    # The test is REALISED growth, not demand. Equal demand is not sufficient: a
    # strategy whose constraints leave it with unmet demand also places fewer
    # cells than BAU, and its deltas stop balancing for that reason instead.
    # Basing the check on the net delta catches both causes at once and is
    # self-verifying - if the growth really was only moved, the net is zero.
    net = float(np.sum(deltas))
    tol = max(1.0, 0.001 * bau_total)
    balanced = abs(net) <= tol
    out_d["net_growth_delta_ha"] = round(net, 1)
    out_d["redirected_ha"] = (round(0.5 * float(np.abs(deltas).sum()), 1)
                              if (demand_equal and balanced) else np.nan)
    out_d["redirection_valid"] = bool(demand_equal and balanced)
    return out_d


def build_zones(flood, planning):
    """Zone rasters for the redirection matrices."""
    flood_zone = np.full(flood.shape, 3, dtype=np.int8)      # 3 = safe / other
    flood_zone[flood == FLOOD_CLASS_MEDIUM] = 2
    flood_zone[flood == FLOOD_CLASS_HIGH] = 1
    pugs_zone = np.where(planning == 1, 1, 2).astype(np.int8)
    return (flood_zone, {1: "floodhigh", 2: "floodmed", 3: "floodsafe"},
            pugs_zone, {1: "inpugs", 2: "outpugs"})


def cagr(a1, a2, t):
    """Compound annual growth rate, in percent per year."""
    return ((a2 / a1) ** (1.0 / t) - 1.0) * 100.0


# =============================================================================
# SECTION 8 - RUN ORCHESTRATION
# =============================================================================


def load_checkpoint(partial_csv, cache_dir):
    """Reload completed runs so an interrupted sweep resumes.

    The key column is read as text, so a sweep label such as "0.30" still
    matches the key of the run that wrote it.
    """
    if not (RESUME and partial_csv.exists()):
        return [], set()
    df = pd.read_csv(partial_csv, dtype={"run_key": str})
    rows = df.to_dict("records")
    out(f"  RESUME: {len(rows)} completed run(s) found in {partial_csv.name}.")
    out(f"          Delete {cache_dir} to force a clean rerun.")
    return rows, {r["run_key"] for r in rows}


def save_checkpoint(rows, partial_csv, cache_dir):
    """Rewrite the whole partial file from the accumulated rows.

    Rewritten rather than appended, because swept runs carry a sweep_value
    column that the base runs do not.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(partial_csv, index=False)


def run_one(scn, ctx, *, fixed_markov=None, fixed_pop=None, mode="markov"):
    """Run ONE strategy under ONE demand narrative.

    Shared by the base strategies and the sweep, so a swept run is guaranteed
    identical to its base run except for the single perturbed parameter.
    """
    extra_excl, weight = build_scenario_layers(scn, ctx["valid"].shape, ctx["raster_dir"])
    scn_cand = ctx["baseline_cand"] & (~extra_excl)
    unbuilt = ~ctx["baseline_urban"]
    pct_pool = 100 * (scn_cand & unbuilt).sum() / max((ctx["baseline_cand"] & unbuilt).sum(), 1)

    sim_urban = ctx["baseline_urban"].copy()
    growth_phase = np.zeros(sim_urban.shape, dtype=np.int32)
    demands_used, unmet_total = [], 0

    for phase_i, (y0, y1) in enumerate(ctx["periods"], start=1):
        n_years = y1 - y0
        if mode == "markov":
            if MARKOV_DEMAND_FIXED_AT_BAU and fixed_markov is not None:
                n_new = fixed_markov[phase_i - 1]
            else:
                cand_now = int((scn_cand & (~sim_urban)).sum())
                proj_p = 1.0 - (1.0 - ctx["annual_rate"]) ** n_years
                n_new = int(round(proj_p * cand_now))
            # Densification has no home in the Markov formula (no per-person
            # term), so applying it here is an extra assumption - off by default.
            if APPLY_DENSIFICATION_TO_MARKOV:
                n_new = int(round(n_new * scn["cpp_multiplier"]))
        else:
            if IDENTICAL_DEMAND and fixed_pop is not None:
                n_new = fixed_pop[phase_i - 1]
            else:
                dpop = POPULATION_TOTALS[y1] - POPULATION_TOTALS[y0]
                mult = 1.0 if IDENTICAL_DEMAND else scn["cpp_multiplier"]
                n_new = int(round(dpop * ctx["cpp_base"] * mult))

        demands_used.append(n_new)
        before = sim_urban.copy()
        sim_urban, allocated, unmet = simulate_period_scenario(
            rf=ctx["rf"], train_feats=ctx["train_feats"],
            static_feats=ctx["static_feats"], static_stack=ctx["static_stack"],
            night_layer=ctx["night_layer"], pop_layer=ctx["pop_layer"],
            base_cand=scn_cand, sim_urban=sim_urban, n_new=n_new,
            n_years=n_years, pixel_res=ctx["pixel_res"],
            weight=weight, nbr_base=scn["nbr_base"],
        )
        unmet_total += unmet
        growth_phase[sim_urban & (~before)] = phase_i
        out(f"      {y0}->{y1}: demand {n_new:,} | allocated {allocated:,}"
            + (f" | UNMET {unmet:,}" if unmet else ""))

    return dict(sim_urban=sim_urban, growth_phase=growth_phase,
                demands=demands_used, unmet=unmet_total,
                scn_cand=scn_cand, pct_pool=pct_pool)


def score_run(scn_key, scn, mode, res, ctx, bau_growth=None):
    """Turn one finished run into a fully scored results row."""
    cell_ha = ctx["cell_ha"]
    sim_urban = res["sim_urban"]
    new_growth = sim_urban & (~ctx["baseline_urban"])
    area_2040 = int(sim_urban.sum()) * cell_ha
    growth_ha = int(new_growth.sum()) * cell_ha

    gm = growth_metrics(new_growth, ctx["flood_ref"], ctx["planning_ref"], cell_ha)
    uf = urban_form_metrics(sim_urban, ctx["valid"], ctx["pixel_res"])
    gd = growth_distance_metrics(new_growth, ctx["baseline_urban"], ctx["pixel_res"])
    pop_rate = cagr(POPULATION_TOTALS[BASELINE_YEAR], POPULATION_TOTALS[2040],
                    2040 - BASELINE_YEAR)
    land_rate = cagr(int(ctx["baseline_urban"].sum()) * cell_ha, area_2040,
                     2040 - BASELINE_YEAR)

    # Redirection versus BAU. The keys are always emitted, NaN-filled for
    # BAU, so every results row has the same columns.
    fz, fn, pz, pn = ctx["zones"]
    redir = {}
    for names in (fn, pn):
        for name in names.values():
            redir[f"redir_{name}_bau_ha"] = np.nan
            redir[f"redir_{name}_scn_ha"] = np.nan
            redir[f"redir_{name}_delta_ha"] = np.nan
    redir["redirected_ha"] = np.nan
    redir["redirected_flood_ha"] = np.nan
    redir["redirected_reserve_ha"] = np.nan
    redir["net_growth_delta_ha"] = np.nan
    redir["redirection_valid"] = False
    demand_equal = bool(IDENTICAL_DEMAND or scn["cpp_multiplier"] == 1.0
                        or mode == "markov")
    if bau_growth is not None and scn_key != "BAU":
        # Two zone sets, kept apart: the second call used to overwrite the
        # first one's redirected_ha, so only the reserve split was reported.
        rf_ = redirection_matrix(bau_growth, new_growth, fz, fn, cell_ha,
                                 demand_equal=demand_equal)
        rp_ = redirection_matrix(bau_growth, new_growth, pz, pn, cell_ha,
                                 demand_equal=demand_equal)
        redir.update(rf_)
        redir.update(rp_)                       # redirected_ha = reserve in/out split
        redir["redirected_flood_ha"] = rf_["redirected_ha"]
        redir["redirected_reserve_ha"] = rp_["redirected_ha"]

    # Density saving is only a SEPARATE number when demand was not varied.
    # Under scenario-specific demand the saving is already realised inside
    # area_2040_ha, so reporting it again as its own column would count the
    # same hectares twice and inflate the policy's apparent benefit.
    if IDENTICAL_DEMAND and mode == "population" and ctx.get("bau_pop_demand"):
        dens_saving = sum(ctx["bau_pop_demand"]) * (1 - scn["cpp_multiplier"]) * cell_ha
        dens_note = "hypothetical (demand held at BAU)"
    else:
        dens_saving = 0.0
        dens_note = ("realised in area_2040_ha" if scn["cpp_multiplier"] != 1.0
                     else "n/a (no densification target)")

    # Land sufficiency - the stated research objective: is there ENOUGH land?
    # Under identical demand this is the same for every strategy by
    # construction; it only becomes informative once demand varies.
    # Unbuilt cells this strategy may convert: its candidate mask minus the
    # cells already urban in 2025 (scn_cand itself still contains them).
    pool = int((res["scn_cand"] & ~ctx["baseline_urban"]).sum())
    demanded = int(sum(res["demands"]))
    pool_consumed_pct = 100.0 * demanded / max(pool, 1)
    headroom_cells = pool - demanded

    return dict(
        scenario=scn_key, label=scn["label"], scenario_type=scn["scenario_type"],
        mode=mode, planning_weight=scn["planning_weight"], nbr_base=scn["nbr_base"],
        cpp_multiplier=scn["cpp_multiplier"], tod_boost=scn.get("tod_boost", 1.0),
        flood_medium_weight=scn["flood_medium_weight"],
        protected_buffer_m=scn.get("protected_buffer_m", 0),
        slope_max=scn.get("slope_max"),
        urbanisable_cells=pool,
        urbanisable_pct_of_bau=round(res["pct_pool"], 1),
        area_2040_ha=round(area_2040, 1), new_growth_ha=round(growth_ha, 1),
        unmet_demand_cells=res["unmet"],
        unmet_demand_ha=round(res["unmet"] * cell_ha, 1),
        density_saving_ha=round(dens_saving, 1), density_saving_note=dens_note,
        demand_cells=demanded,
        pool_consumed_pct=round(pool_consumed_pct, 2),
        headroom_cells=headroom_cells,
        headroom_ha=round(headroom_cells * cell_ha, 1),
        land_sufficient=bool(res["unmet"] == 0),
        demand_equal_to_bau=demand_equal,
        land_rate_pct_yr=round(land_rate, 3), pop_rate_pct_yr=round(pop_rate, 3),
        lcrpgr=round(land_rate / pop_rate, 2) if pop_rate else np.nan,
        **gm, **uf, **gd, **redir,
    )


def add_analytic_cpp_sweep(sdf, cell_ha, bau_pop_demand):
    """Append the densification sweep when it can be done analytically.

    While IDENTICAL_DEMAND is True, cpp_multiplier never touches the
    allocation - it only scales a reported saving - so the sweep is arithmetic
    and free. Once scenario-specific demand is on, cpp changes n_new, which
    changes which cells are chosen, which changes every spatial metric; the
    analytic shortcut would then be quietly WRONG, so it is not used and the
    sweep is simulated instead.
    """
    if not bau_pop_demand or not IDENTICAL_DEMAND:
        return sdf
    total = sum(bau_pop_demand)
    recs = [dict(sweep="cpp_multiplier", sweep_value=m, mode="population",
                 scenario="COMPACT_*", label=f"densification x{m:.2f}",
                 scenario_type="normative",
                 density_saving_ha=round(total * (1 - m) * cell_ha, 1),
                 run_key=f"analytic|cpp|{m}")
            for m in CPP_SWEEP]
    return pd.concat([sdf, pd.DataFrame(recs)], ignore_index=True)


# =============================================================================
# SECTION 9 - FIGURES
# =============================================================================


def _style(ax, ylabel=None, title=None):
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, color=INK)
    return ax


def _scn_labels(scns):
    """Wrap strategy keys at the underscore so long names cannot collide."""
    return [s.replace("_", "\n") for s in scns]


def _scn_ticks(ax, scns, fontsize=7, rotate=True):
    """Label the strategy axis identically in every panel (wrapped and rotated)."""
    ax.set_xticks(np.arange(len(scns)))
    ax.set_xticklabels(_scn_labels(scns), fontsize=fontsize,
                       rotation=30 if rotate else 0,
                       ha="right" if rotate else "center")


def _mode_legend(fig, bottom=0.045):
    """One shared demand-mode legend below a multi-panel figure."""
    handles = [Patch(facecolor=C_MODE[m], label=f"{m} demand") for m in MODES]
    fig.legend(handles=handles, loc="lower center", ncol=len(MODES),
               frameon=False, fontsize=9)
    return bottom


def fig_area(df, fig_dir):
    scns = list(SCENARIOS.keys())
    x = np.arange(len(scns))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for i, mode in enumerate(MODES):
        vals = [df[(df.scenario == s) & (df["mode"] == mode)]["area_2040_ha"].iloc[0]
                for s in scns]
        b = ax.bar(x + (i - 0.5) * w, vals, w, label=f"{mode} demand",
                   color=C_MODE[mode])
        ax.bar_label(b, fmt="%.0f", fontsize=7.5, padding=2, color=MUTED)
    _scn_ticks(ax, scns, fontsize=8)
    ax.margins(y=0.12)
    _style(ax, "2040 urban area (ha)",
           f"Projected 2040 urban extent by planning strategy "
           f"(baseline {BASELINE_YEAR})")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_scenario_area")


def fig_indicators(df, fig_dir):
    """The three headline policy-effectiveness indicators."""
    scns = list(SCENARIOS.keys())
    panels = [("pct_growth_inside_pugs", "New growth inside PUGS areas (%)", "%.1f"),
              ("pct_growth_flood_prone", "New growth on flood-prone land (%)\n(high + medium)", "%.1f"),
              ("flood_exposure_index", "Mean flood-exposure index\n(high = 1.0, medium = 0.5)", "%.2f")]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (col, title, fmt) in zip(axes, panels):
        x = np.arange(len(scns))
        w = 0.38
        for i, mode in enumerate(MODES):
            vals = [df[(df.scenario == s) & (df["mode"] == mode)][col].iloc[0]
                    for s in scns]
            b = ax.bar(x + (i - 0.5) * w, vals, w, label=mode, color=C_MODE[mode])
            ax.bar_label(b, fmt=fmt, fontsize=6.5, padding=2, color=MUTED)
        _scn_ticks(ax, scns)
        ax.margins(y=0.16)                 # headroom for the value labels
        _style(ax, None, title)
        ax.title.set_fontsize(10)
    fig.suptitle("Policy effectiveness indicators", fontsize=12.5, color=INK,
                 fontweight="bold")
    bottom = _mode_legend(fig)
    fig.tight_layout(rect=[0, bottom, 1, 1])
    return save_fig(fig, fig_dir / "fig_scenario_indicators")


def fig_pugs_split(df, fig_dir):
    """Growth inside versus outside the planned expansion areas.

    The chart planners read first: how much of the projected expansion each
    strategy keeps inside the designated areas, and how much escapes.
    """
    scns = list(SCENARIOS.keys())
    fig, axes = plt.subplots(1, len(MODES), figsize=(7.2 * len(MODES), 5.0))
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, MODES):
        g = df[df["mode"] == mode].set_index("scenario")
        inside = [g.loc[s, "growth_inside_pugs_ha"] for s in scns]
        outside = [g.loc[s, "growth_outside_pugs_ha"] for s in scns]
        x = np.arange(len(scns))
        b1 = ax.bar(x, inside, 0.6, label="Inside PUGS", color=C_GOOD)
        b2 = ax.bar(x, outside, 0.6, bottom=inside, label="Outside PUGS", color=C_BAD)
        ax.bar_label(b1, fmt="%.0f", label_type="center", fontsize=7, color="white")
        ax.bar_label(b2, fmt="%.0f", label_type="center", fontsize=7, color="white")
        for xi, s in enumerate(scns):
            r = g.loc[s, "pugs_inside_outside_ratio"]
            tot = inside[xi] + outside[xi]
            txt = "all inside" if not np.isfinite(r) else f"ratio {r:.2f}"
            ax.text(xi, tot * 1.02, txt, ha="center", fontsize=7.5, color=MUTED)
        _scn_ticks(ax, scns)
        ax.margins(y=0.12)                 # headroom for the ratio annotations
        _style(ax, f"New growth {BASELINE_YEAR}-2040 (ha)", f"{mode} demand")
        ax.title.set_fontsize(10)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Development inside versus outside the planned expansion areas (PUGS)",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_scenario_pugs_split")


def fig_urban_form(df, fig_dir):
    """Compactness, measured rather than asserted.

    Two panels per row and two rows, so each chart stays legible at the width
    of a printed page.
    """
    scns = list(SCENARIOS.keys())
    panels = [("lsi", "Landscape shape index\n(1.0 = compact square; higher = irregular)", "%.2f"),
              ("patch_density", "Patch density\n(patches per 100 ha; higher = fragmented)", "%.3f"),
              ("lpi_pct", "Largest patch index (%)\n(higher = one dominant urban mass)", "%.2f"),
              ("mean_dist_from_city_m", f"Mean distance of new growth\nfrom the {BASELINE_YEAR} urban edge (m)", "%.0f")]
    fig, axes = plt.subplots(2, 2, figsize=(5.45, 5.2))
    for ax, (col, title, fmt) in zip(axes.ravel(), panels):
        x = np.arange(len(scns))
        w = 0.38
        for i, mode in enumerate(MODES):
            g = df[df["mode"] == mode].set_index("scenario")
            vals = [g.loc[s, col] if s in g.index else np.nan for s in scns]
            b = ax.bar(x + (i - 0.5) * w, vals, w, label=mode, color=C_MODE[mode])
            ax.bar_label(b, fmt=fmt, fontsize=5.5, padding=1.5, color=MUTED, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([STRATEGY_SHORT[s] for s in scns], fontsize=6,
                           rotation=30, ha="right")
        ax.tick_params(axis="y", labelsize=6)
        ax.margins(y=0.24)                 # headroom for the value labels
        _style(ax, None, title)
        ax.title.set_fontsize(7)
    fig.suptitle("Urban form - is the compact strategy actually compact?",
                 fontsize=12.5, color=INK, fontweight="bold")
    handles = [Patch(facecolor=C_MODE[m], label=f"{m.capitalize()} demand") for m in MODES]
    fig.legend(handles=handles, loc="lower center", ncol=len(MODES),
               frameon=False, fontsize=6.5)
    fig.tight_layout(rect=[0, 0.04, 1, 1], h_pad=1.2, w_pad=1.4)
    return save_fig(fig, fig_dir / "fig_scenario_urban_form")


def fig_redirection(df, fig_dir):
    """Hectares of growth moved between zones, relative to BAU."""
    others = [s for s in SCENARIOS if s != "BAU"]
    zones = [(c, *v) for c, v in C_ZONE.items()]
    if not any(z[0] in df.columns for z in zones):
        out("  Skipped: fig_scenario_redirection (no redirection columns)")
        return []
    fig, axes = plt.subplots(1, len(MODES), figsize=(7.8 * len(MODES), 5.2))
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, MODES):
        g = df[df["mode"] == mode].set_index("scenario")
        x = np.arange(len(others))
        w = 0.16
        for i, (col, name, color) in enumerate(zones):
            if col not in g.columns:
                continue
            vals = [g.loc[s, col] if s in g.index else np.nan for s in others]
            ax.bar(x + (i - 2) * w, vals, w, label=name, color=color)
        ax.axhline(0, color=INK, linewidth=1.0)
        _scn_ticks(ax, others)
        _style(ax, "Change in growth versus BAU (ha)", f"{mode} demand")
        ax.title.set_fontsize(10)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Where each strategy moves growth, relative to Business as Usual\n"
                 "negative = growth removed from that zone; positive = growth added",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout()
    return save_fig(fig, fig_dir / "fig_scenario_redirection")


STRATEGY_SHORT = {"BAU": "Business as usual", "COMPACT_STRICT": "Compact, strict",
                  "COMPACT_GUIDED": "Compact, guided", "ENVIRONMENTAL": "Environmental",
                  "TOD": "Transit-oriented", "INFRASTRUCTURE_LED": "Infrastructure-led"}


def fig_maps(sim_store, baseline_urban, fig_dir):
    """Simulated 2040 maps: three per row, four rows (two per demand mode).

    Sized to fill a printed page, so that each map is large enough to read.
    The canton is shaded light grey so the urban land stands out from the
    water and the land outside the study area.
    """
    scns = list(SCENARIOS.keys())
    try:
        b, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{BASELINE_YEAR}", RASTER_DIR))
        canton = np.isfinite(b)
    except Exception:
        canton = np.ones(baseline_urban.shape, dtype=bool)
    rows = [(m, scns[i:i + 3]) for m in MODES for i in (0, 3)]
    fig, axes = plt.subplots(len(rows), 3, figsize=(4.4, 8.15))
    cmap = ListedColormap(["#ffffff", "#e6e8eb", C_EXISTING, C_NEW])
    for r, (mode, group) in enumerate(rows):
        for c, scn in enumerate(group):
            ax = axes[r, c]
            sim, _ = sim_store[(scn, mode)]
            disp = np.where(canton, 1, 0).astype(np.int32)
            disp[baseline_urban] = 2
            disp[sim & (~baseline_urban)] = 3
            ax.imshow(disp, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_title(STRATEGY_SHORT[scn], fontsize=6.5, color=INK, pad=2)
            if c == 0:
                ax.text(-0.10, 0.5, f"{mode.capitalize()} demand", transform=ax.transAxes,
                        rotation=90, va="center", ha="center",
                        fontsize=6.5, color=INK, fontweight="bold")
    fig.legend(handles=[Patch(facecolor=C_EXISTING, label=f"Urban {BASELINE_YEAR}"),
                        Patch(facecolor=C_NEW, label="New growth to 2040"),
                        Patch(facecolor="#e6e8eb", label="Rest of the canton")],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5,
               handlelength=1.2, columnspacing=1.2)
    fig.suptitle("Simulated 2040 urban extent by planning strategy",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.995, top=0.975, bottom=0.03,
                        wspace=0.04, hspace=0.12)
    return save_fig(fig, fig_dir / "fig_scenario_maps")


def fig_difference_maps(sim_store, baseline_urban, ref_profile, fig_dir, raster_dir_out):
    """Difference maps versus BAU, plus the matching GeoTIFFs.

    Under identical demand the 'redirected to' and 'avoided' areas are two
    halves of one redistribution: growth pushed out of one place must reappear
    somewhere else. Under scenario-specific demand they need not balance, and
    the tables say so.
    """
    others = [s for s in SCENARIOS if s != "BAU"]
    fig, axes = plt.subplots(len(MODES), len(others),
                             figsize=(3.8 * len(others), 4.0 * len(MODES)))
    axes = np.atleast_2d(axes)
    cmap = ListedColormap(["#f7f7f7", "#dfe3e8", C_GOOD, C_BAD])
    prof = ref_profile.copy()
    prof.update(dtype=rasterio.int32, count=1, nodata=255, compress="lzw")

    for r, mode in enumerate(MODES):
        bau, _ = sim_store[("BAU", mode)]
        for c, scn in enumerate(others):
            ax = axes[r, c]
            sim, _ = sim_store[(scn, mode)]
            diff = np.zeros(sim.shape, dtype=np.int32)
            diff[baseline_urban] = 1                    # existing city
            diff[sim & ~bau & ~baseline_urban] = 2      # growth moved TO here
            diff[bau & ~sim & ~baseline_urban] = 3      # growth avoided here
            ax.imshow(diff, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            ax.axis("off")
            if r == 0:
                ax.set_title(SCENARIOS[scn]["label"].replace(" - ", "\n"),
                             fontsize=8.5, color=INK)
            if c == 0:
                ax.text(-0.06, 0.5, f"{mode} demand", transform=ax.transAxes,
                        rotation=90, va="center", ha="center",
                        fontsize=9.5, color=INK, fontweight="bold")
            with rasterio.open(raster_dir_out / f"diff_vs_BAU_{scn}_{mode}.tif",
                               "w", **prof) as dst:
                dst.write(diff, 1)

    fig.legend(handles=[Patch(facecolor=C_GOOD, label="Growth moved to here"),
                        Patch(facecolor=C_BAD, label="Growth avoided here"),
                        Patch(facecolor="#dfe3e8", label=f"Urban {BASELINE_YEAR}")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Spatial redistribution of growth, relative to Business as Usual",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    return save_fig(fig, fig_dir / "fig_scenario_difference_maps")


SWEEP_LABEL = {"planning_weight": "Weight outside the reserve (compact, guided)",
               "flood_medium_weight": "Weight on flood class 2 (environmental)",
               "protected_buffer_m": "Protected-area buffer, m (environmental)",
               "tod_boost": "Weight near transit (transit-oriented)"}


def fig_sweep(sdf, fig_dir):
    """Does the CONCLUSION depend on the parameter value?

    Flat lines mean the finding does not rest on the value chosen; a sloped
    line is a genuine conditionality that must be reported as one.

    Two columns of charts, so each stays legible on a printed page: the left
    column holds the first half of the swept parameters and the right column
    the second half, each parameter as a run of charts, one per indicator.
    An indicator that is zero in every run (unmet demand, here) is left out
    and reported in the log instead of being drawn as a flat line at zero.
    """
    from matplotlib.lines import Line2D
    sw = [s for s in sdf["sweep"].dropna().unique() if s and s != "cpp_multiplier"]
    if not sw:
        out("  Skipped: fig_scenario_sweep (no simulated sweep runs)")
        return []
    panels = [("pct_growth_inside_pugs", "Growth inside the reserve (%)"),
              ("pct_growth_flood_prone", "Growth on flood-prone land (%)"),
              ("lsi", "Landscape shape index"),
              ("unmet_demand_ha", "Unmet demand (ha)")]
    g_all = sdf[sdf["sweep"].isin(sw)]
    drawn = []
    for col, title in panels:
        if col in g_all.columns and g_all[col].fillna(0).abs().max() > 0:
            drawn.append((col, title))
        else:
            out(f"  fig_scenario_sweep: '{title}' is zero in every sweep run - not drawn")
    half = int(np.ceil(len(sw) / 2))
    columns = [sw[:half], sw[half:]]
    nd = len(drawn)
    ratios = []
    for k in range(half):
        ratios += [1.0] * nd + ([0.42] if k < half - 1 else [])
    fig = plt.figure(figsize=(5.45, 1.18 * half * nd + 0.9))
    gs = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, hspace=0.62,
                          wspace=0.26, left=0.085, right=0.985, top=0.955, bottom=0.07)
    for c, group in enumerate(columns):
        for k in range(half):
            for m, (col, title) in enumerate(drawn):
                ax = fig.add_subplot(gs[k * (nd + 1) + m, c])
                if k >= len(group):
                    ax.axis("off")
                    continue
                sname = group[k]
                g = sdf[sdf["sweep"] == sname]
                for mode in MODES:
                    gm = g[g["mode"] == mode].sort_values("sweep_value")
                    if gm.empty:
                        continue
                    ax.plot(gm["sweep_value"], gm[col], "o-", color=C_MODE[mode],
                            linewidth=1.4, markersize=3.2)
                ax.set_title(title, fontsize=7, color=INK, pad=2.5)
                ax.tick_params(labelsize=6, length=2)
                ax.grid(color=GRID, linewidth=0.6)
                ax.set_axisbelow(True)
                ax.margins(y=0.12)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if m == nd - 1:
                    ax.set_xlabel(SWEEP_LABEL.get(sname, sname), fontsize=6.5, color=INK,
                                  labelpad=2)
                if m == 0:
                    ax.text(-0.02, 1.36, SWEEP_LABEL.get(sname, sname),
                            transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                            color=INK, ha="left", va="bottom")
    handles = [Line2D([0], [0], color=C_MODE[m], marker="o", markersize=3.2,
                      linewidth=1.4, label=f"{m.capitalize()} demand") for m in MODES]
    fig.legend(handles=handles, loc="lower center", ncol=len(MODES), frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Parameter sweep - does the conclusion survive the parameter choice?",
                 fontsize=12.5, color=INK, fontweight="bold")
    return save_fig(fig, fig_dir / "fig_scenario_sweep")


# =============================================================================
# SECTION 10 - TABLES
# =============================================================================


def tbl_strategy_definitions():
    rows = []
    for k, sc in SCENARIOS.items():
        pw = sc["planning_weight"]
        rows.append({
            "Strategy": k,
            "Type": sc["scenario_type"],
            "PUGS enforcement": ("none" if pw >= 1.0 else
                                 "excluded outside" if pw <= 0.0 else
                                 f"x{pw:.2f} outside"),
            "Flood high": "excluded" if sc["flood_high_exclude"] else "permitted",
            "Flood medium": f"x{sc['flood_medium_weight']:.2f}",
            "Protected buffer (m)": sc.get("protected_buffer_m", 0),
            "Slope ceiling": (f"{sc['slope_max']} {SLOPE_UNITS}"
                              if sc.get("slope_max") is not None else "none"),
            "Transit boost": (f"x{sc['tod_boost']:.2f}"
                              if sc.get("tod_boost", 1.0) != 1.0 else "none"),
            "Service weight": (f"x{sc['service_weight']:.2f} beyond "
                               f"{sc['service_buffer_m']} m"
                               if sc.get("service_buffer_m", 0) > 0 else "none"),
            "Adjacency base": f"{sc['nbr_base']:.2f}",
            "Land per capita": f"x{sc['cpp_multiplier']:.2f}",
        })
    return pd.DataFrame(rows)


def tbl_land_sufficiency(df, mode):
    g = df[df["mode"] == mode]
    rows = []
    for _, r in g.iterrows():
        rows.append({
            "Strategy": r.scenario,
            "Land per capita": f"x{r.cpp_multiplier:.2f}",
            "Urbanisable pool (cells)": int(r.urbanisable_cells),
            "Demand (cells)": int(r.demand_cells),
            "Pool consumed (%)": r.pool_consumed_pct,
            "Headroom (ha)": r.headroom_ha,
            "2040 area (ha)": r.area_2040_ha,
            "Saved vs BAU (ha)": r.get("land_saved_vs_bau_ha", np.nan),
            "Sufficient": "Yes" if r.land_sufficient else "No",
        })
    return pd.DataFrame(rows)


def tbl_headline(df, mode):
    g = df[df["mode"] == mode]
    return pd.DataFrame([{
        "Strategy": r.scenario,
        "Type": r.scenario_type,
        "2040 area (ha)": r.area_2040_ha,
        "New growth (ha)": r.new_growth_ha,
        "Inside PUGS (%)": r.pct_growth_inside_pugs,
        "Outside PUGS (%)": r.pct_growth_outside_pugs,
        "Flood-prone (%)": r.pct_growth_flood_prone,
        "Flood index": r.flood_exposure_index,
        "LCRPGR": r.lcrpgr,
        "Unmet demand (ha)": r.unmet_demand_ha,
    } for _, r in g.iterrows()])


def tbl_urban_form(df, mode):
    g = df[df["mode"] == mode]
    return pd.DataFrame([{
        "Strategy": r.scenario,
        "LSI": r.lsi,
        "Patch density": r.patch_density,
        "LPI (%)": r.lpi_pct,
        "Patches": int(r.n_patches),
        "Mean patch (ha)": r.mean_patch_ha,
        "Mean distance (m)": r.mean_dist_from_city_m,
        "p90 distance (m)": r.p90_dist_from_city_m,
        "Within 1 km (%)": r.pct_growth_within_1km,
    } for _, r in g.iterrows()])


def tbl_redirection(df, mode):
    g = df[(df["mode"] == mode) & (df.scenario != "BAU")]
    if g.empty:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Strategy": r.scenario,
        "Flood high (ha)": r.get("redir_floodhigh_delta_ha", np.nan),
        "Flood medium (ha)": r.get("redir_floodmed_delta_ha", np.nan),
        "Safe land (ha)": r.get("redir_floodsafe_delta_ha", np.nan),
        "Inside PUGS (ha)": r.get("redir_inpugs_delta_ha", np.nan),
        "Outside PUGS (ha)": r.get("redir_outpugs_delta_ha", np.nan),
        "Net change (ha)": r.get("net_growth_delta_ha", np.nan),
        "Redirected (ha)": r.get("redirected_ha", np.nan),
    } for _, r in g.iterrows()])


def tbl_parameter_justification():
    return pd.DataFrame([{
        "Parameter": name,
        "Value": j["value"],
        "Justification type": j["type"],
        "Swept": "yes" if j["swept"] else "no",
        "Source": j["source"].strip() or ("not required (normative target)"
                                          if j["type"] == "normative"
                                          else "MISSING"),
    } for name, j in PARAMETER_JUSTIFICATION.items()])


def tbl_sweep_robustness(sdf):
    """One row per swept parameter and mode, reporting the SWING of each
    indicator across the parameter range. The swing is the result; the
    individual run values live in scenario_sweep.csv."""
    cols = [("pct_growth_inside_pugs", "Inside PUGS (%)"),
            ("pct_growth_flood_prone", "Flood-prone (%)"),
            ("lsi", "LSI"),
            ("mean_dist_from_city_m", "Mean distance (m)"),
            ("unmet_demand_ha", "Unmet demand (ha)")]
    rows = []
    for sname in [s for s in sdf["sweep"].dropna().unique()
                  if s and s != "cpp_multiplier"]:
        g = sdf[sdf["sweep"] == sname]
        vals = sorted(float(v) for v in g["sweep_value"].dropna().unique())
        for mode in MODES:
            gm = g[g["mode"] == mode]
            if gm.empty:
                continue
            rec = {"Parameter": sname,
                   "Range tested": ", ".join(f"{v:g}" for v in vals),
                   "Demand mode": mode}
            for col, name in cols:
                if col not in gm.columns or gm[col].isna().all():
                    rec[f"{name} swing"] = np.nan
                else:
                    rec[f"{name} swing"] = round(float(gm[col].max() - gm[col].min()), 3)
            rows.append(rec)
    return pd.DataFrame(rows)


def build_comparison_matrix(df, tbl_dir):
    """The main comparison table: every strategy, every mode, one row."""
    cols = [("scenario_type", "Type"), ("area_2040_ha", "2040 area (ha)"),
            ("new_growth_ha", "New growth (ha)"),
            ("pct_growth_inside_pugs", "Inside PUGS (%)"),
            ("pct_growth_flood_prone", "Flood-prone (%)"),
            ("flood_exposure_index", "Flood index"),
            ("lsi", "LSI"), ("patch_density", "Patch density"),
            ("mean_dist_from_city_m", "Mean distance (m)"),
            ("lcrpgr", "LCRPGR"), ("unmet_demand_ha", "Unmet (ha)"),
            ("redirected_ha", "Redirected (ha)"),
            ("density_saving_ha", "Density saving (ha)")]
    recs = []
    for mode in MODES:
        for s in SCENARIOS:
            r = df[(df.scenario == s) & (df["mode"] == mode)]
            if r.empty:
                continue
            r = r.iloc[0]
            rec = {"Scenario": s, "Mode": mode}
            for c, name in cols:
                rec[name] = r[c] if c in r.index else np.nan
            recs.append(rec)
    m = pd.DataFrame(recs)
    m.to_csv(tbl_dir / "scenario_comparison_matrix.csv", index=False)
    out("  Saved: scenario_comparison_matrix.csv")
    return m


# =============================================================================
# SECTION 11 - TEXT REPORT
# =============================================================================


def _fmt_table(headers, rows):
    """Fixed-width text table: first column left-aligned, the rest right."""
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


def _n(v, dp=2):
    try:
        f = float(v)
        return "n/a" if not np.isfinite(f) else f"{f:,.{dp}f}"
    except (TypeError, ValueError):
        return "n/a"


def _report_tables(df):
    """Three tables per demand mode, because they answer three different
    questions and merging them buries the important one."""
    L = []
    for mode in MODES:
        g = df[df["mode"] == mode]
        if g.empty:
            continue

        L += ["", "=" * 78,
              f"TABLE 1 [{mode}] - LAND SUFFICIENCY  (the research objective)", "-" * 78,
              "Is there enough land to accommodate projected population growth under",
              "each strategy, and does densification create headroom?",
              "",
              "POOL     land the strategy leaves urbanisable.",
              "DEMAND   cells it actually needs (its own land-per-capita applied).",
              "CONSUMED share of its OWN pool used by 2040.",
              "HEADROOM what remains afterwards.",
              "SUFFICIENT = No means the strategy physically could not place its demand.",
              "",
              "A strategy can be sufficient and still be in trouble: consuming ~90% of",
              "its own pool by 2040 means the plan expires with the horizon.", ""]
        t = []
        for _, r in g.iterrows():
            has = lambda c: c in r.index and pd.notna(r[c])
            t.append([r.scenario, f"{r.cpp_multiplier:.2f}",
                      f"{int(r.urbanisable_cells):,}",
                      f"{int(r['demand_cells']):,}" if has("demand_cells") else "n/a",
                      _n(r["pool_consumed_pct"]) if has("pool_consumed_pct") else "n/a",
                      _n(r["headroom_ha"], 0) if has("headroom_ha") else "n/a",
                      _n(r.area_2040_ha, 0),
                      _n(r["land_saved_vs_bau_ha"], 0) if has("land_saved_vs_bau_ha") else "n/a",
                      ("Yes" if r["land_sufficient"] else "NO") if has("land_sufficient") else "?"])
        L += _fmt_table(["SCENARIO", "cpp", "POOL cells", "DEMAND cells", "CONSUMED %",
                         "HEADROOM ha", "2040 ha", "SAVED vs BAU", "SUFFICIENT"], t)
        if mode == "markov" and not IDENTICAL_DEMAND:
            L += ["", "  NOTE: the Markov mode shows identical demand across strategies even",
                  "  with scenario-specific land-per-capita switched on. That is CORRECT:",
                  "  Markov projects land CONVERSION (rate x pool) and contains no",
                  "  per-person term for a density target to enter. The land-per-capita",
                  "  question is answerable only in the POPULATION mode."]

        L += ["", "=" * 78,
              f"TABLE 2 [{mode}] - HEADLINE COMPARISON", "-" * 78]
        L += (["Demand is IDENTICAL across strategies, so 2040 area and new growth are",
               "the same everywhere unless a constraint physically blocked allocation",
               "(then Unmet > 0). The policy signal is therefore NOT in the area - it is",
               "in the remaining columns.", ""]
              if IDENTICAL_DEMAND else
              ["Demand is SCENARIO-SPECIFIC in the population mode, so the 2040 areas",
               "differ by design: each strategy applies its own land-per-capita target.",
               "The land saved by a strategy is therefore exactly what was assumed of",
               "it, scaled by population growth - it is NOT a modelled finding. The",
               "modelled result is WHERE the growth went: the share columns.", ""])
        L += _fmt_table(
            ["SCENARIO", "TYPE", "2040 ha", "GROWTH ha", "inPUGS %", "outPUGS %",
             "FLOOD %", "FLOOD IDX", "LCRPGR", "UNMET ha"],
            [[r.scenario, r.scenario_type, _n(r.area_2040_ha, 0), _n(r.new_growth_ha, 0),
              _n(r.pct_growth_inside_pugs), _n(r.pct_growth_outside_pugs),
              _n(r.pct_growth_flood_prone), _n(r.flood_exposure_index, 3),
              _n(r.lcrpgr), _n(r.unmet_demand_ha, 0)]
             for _, r in g.iterrows()])

        L += ["", "=" * 78,
              f"TABLE 3 [{mode}] - URBAN FORM: IS 'COMPACT' ACTUALLY COMPACT?", "-" * 78,
              "The test of the word. A strategy can score 100% inside PUGS and still",
              "produce the most fragmented, most leapfrogged city in the study - high",
              "LSI, high patch density, growth kilometres from the existing edge. If",
              "that happens, COMPLIANT and COMPACT are not the same thing, and the",
              "strategy name must not be allowed to assert the conclusion.", ""]
        L += _fmt_table(
            ["SCENARIO", "LSI", "PATCH DENS", "LPI %", "PATCHES", "MEAN DIST m",
             "p90 DIST m", "<1km %"],
            [[r.scenario, _n(r.lsi), _n(r.patch_density, 4), _n(r.lpi_pct),
              _n(r.n_patches, 0), _n(r.mean_dist_from_city_m, 1),
              _n(r.p90_dist_from_city_m, 1), _n(r.pct_growth_within_1km, 1)]
             for _, r in g.iterrows()])

        others = g[g.scenario != "BAU"]
        if not others.empty and "redirected_ha" in others.columns:
            eq = (bool(others["redirection_valid"].all())
                  if "redirection_valid" in others.columns else True)
            L += ["", "=" * 78,
                  f"TABLE 4 [{mode}] - GROWTH DIFFERENCE vs BAU (ha)"
                  + ("   [= REDIRECTION]" if eq else "   [NOT redirection - see note]"),
                  "-" * 78]
            if not eq:
                L += ["!! Demand is NOT equal to BAU in this mode (scenario-specific",
                      "   land-per-capita is switched on), so these deltas do NOT sum to",
                      "   zero and are NOT redirected hectares. A zone can lose growth",
                      "   simply because less growth happened at all. The TOTAL is",
                      "   therefore NaN by design rather than a number that would be",
                      "   misread as relocation. For the spatial signal under varying",
                      "   demand use the SHARE columns (inPUGS %, FLOOD %) - shares are",
                      "   demand-independent and remain valid.", ""]
            else:
                L += ["Negative = growth REMOVED from that zone; positive = growth ADDED.",
                      "Each row sums to ~0 across the flood zones and across the PUGS",
                      "zones: that is what equal realised growth guarantees, and it is",
                      "the reason these are redirected hectares rather than merely absent",
                      "ones. TOTAL is half the sum of |delta|.", ""]
            L += _fmt_table(
                ["SCENARIO", "FLOOD HIGH", "FLOOD MED", "SAFE", "inPUGS", "outPUGS", "TOTAL"],
                [[r.scenario, _n(r.get("redir_floodhigh_delta_ha"), 0),
                  _n(r.get("redir_floodmed_delta_ha"), 0),
                  _n(r.get("redir_floodsafe_delta_ha"), 0),
                  _n(r.get("redir_inpugs_delta_ha"), 0),
                  _n(r.get("redir_outpugs_delta_ha"), 0),
                  _n(r.get("redirected_ha"), 0)]
                 for _, r in others.iterrows()])
    return L + [""]


def write_report(df, annual_rate, cpp_base, cell_ha, baseline_urban, report_dir):
    base_ha = int(baseline_urban.sum()) * cell_ha
    L = ["SUBSTEP 11 - CA-MARKOV SCENARIO ANALYSIS: URBAN PLANNING STRATEGIES", "=" * 70,
         f"Baseline year        : {BASELINE_YEAR}  ({base_ha:,.0f} ha urban)",
         f"Horizons             : {HORIZONS}",
         f"Markov annual rate   : {annual_rate:.5f}   (calibrated {MARKOV_CALIB[0]}-{MARKOV_CALIB[1]})",
         f"Land per capita      : {cpp_base:.5f} cells/person  (calibrated {POP_CALIB[0]}-{POP_CALIB[1]})",
         f"Cell area            : {cell_ha:.4f} ha",
         f"Population 2040      : {POPULATION_TOTALS[2040]:,} (extrapolated from the INEC series)",
         "",
         "SCENARIO TYPOLOGY - READ THIS FIRST", "-" * 70,
         "These are NOT six forecasts. Only BAU is predictive. Reading a normative",
         "scenario as a forecast is the most common misreading of a scenario",
         "chapter, and it inverts the meaning of every number below:",
         "",
         "  PREDICTIVE    what happens if nothing changes            -> BAU only",
         "  NORMATIVE     what happens IF the city meets this target -> COMPACT_*, TOD",
         "  INTERVENTION  what happens if this regulation is imposed -> ENVIRONMENTAL,",
         "                                                              INFRASTRUCTURE_LED",
         "",
         "This distinction also settles most of the parameter-justification",
         "question. A NORMATIVE parameter does not need a source proving it is",
         "true - it needs a clear statement of the policy being tested. Nobody has",
         "to justify that a 25% densification target is realistic in order to ask",
         "what would happen if it were met. Only the INTERVENTION parameters, which",
         "claim to represent real regulation, require external sources.", "",
         "PARAMETER JUSTIFICATION", "-" * 70]
    for name, j in PARAMETER_JUSTIFICATION.items():
        src = j["source"].strip() or ("(not required - normative target)"
                                      if j["type"] == "normative"
                                      else "*** MISSING - MUST BE FILLED IN ***")
        L += [f"{name}",
              f"    value      : {j['value']}",
              f"    type       : {j['type']}",
              f"    swept      : {'yes' if j['swept'] else 'no'}",
              f"    source     : {src}",
              f"    statement  : {j['statement']}", ""]

    L += ["  Parameters marked swept are NOT defended as point values. Their full",
          "  range is run and the invariance of the conclusion is reported in",
          "  scenario_sweep_report.txt. That is a measured result rather than an",
          "  assertion, and it is the correct answer to 'why 0.30?'.", "",
          "DEMAND POLICY", "-" * 70,
          f"Identical demand across strategies : {IDENTICAL_DEMAND}",
          "Land per capita by strategy        : "
          + " | ".join(f"{k} {v['cpp_multiplier']:.2f}" for k, v in SCENARIOS.items()),
          "",
          ("  SCENARIO-SPECIFIC DEMAND IS ON. Each strategy applies its own\n"
           "  land-per-capita assumption in the POPULATION mode, so the 2040 areas\n"
           "  differ and the land-sufficiency question (Table 1) becomes answerable.\n"
           "  The cost: the differences between strategies are no longer purely\n"
           "  spatial - they mix WHERE growth goes with HOW MUCH land was assumed\n"
           "  per person. The land saved by a strategy is exactly what was assumed\n"
           "  of it, scaled by population growth; it is NOT a modelled finding.\n"
           "  Run IDENTICAL_DEMAND = True as the companion configuration to isolate\n"
           "  the spatial effect, and report both."
           if not IDENTICAL_DEMAND else
           "  IDENTICAL DEMAND IS ON. Differences between strategies are purely\n"
           "  spatial. The land-sufficiency question cannot be answered in this\n"
           "  configuration - every strategy is handed the same demand, so the 2040\n"
           "  area is identical by construction. Run IDENTICAL_DEMAND = False as the\n"
           "  companion configuration to measure the land saved."),
          "",
          f"Markov demand fixed at the BAU sequence : {MARKOV_DEMAND_FIXED_AT_BAU}",
          "  (prevents Markov's land-supply elasticity from making a protective",
          "  strategy look effective merely because less land remains in its pool).",
          f"Densification applied to Markov demand  : {APPLY_DENSIFICATION_TO_MARKOV}",
          "  (the Markov formula has no per-person term, so a density target has no",
          "  place in it).", "",
          "Held CONSTANT across all runs: the Random Forest model, the baseline",
          "year, the horizons, the population projection, and the baseline planning",
          "and environmental restriction masks - which already exclude rivers,",
          "wetlands, mangroves, protected and agricultural land in EVERY strategy,",
          "including BAU. Only the policy levers differ.", "",
          "FLOOD IS NOT A PREDICTOR; SLOPE IS", "-" * 70,
          "Flood_susceptibility is not a Random Forest predictor, so flood",
          "exposure of simulated growth is an output of",
          "the other drivers and the Environmental lever acts on a model that was",
          "not told where the hazard is. DEM_slope is still a predictor, so a",
          "slope lever would be an INCREMENT over behaviour the model already",
          "reproduces, and slope indicators are not independent evidence.", "",
          "ENFORCEMENT IS ONE DIAL, NOT TWO SCENARIOS", "-" * 70,
          "COMPACT_STRICT (planning_weight 0.00) and COMPACT_GUIDED (0.30) are the",
          "same strategy at two points on a single enforcement dial. STRICT is an",
          "UPPER BOUND - the most the policy could achieve under perfect compliance",
          "- not a prediction that Guayaquil will comply perfectly. The sweep runs",
          "the dial from 0.00 to 0.50, which includes the small-leakage case (0.05)",
          "that informal settlement outside planning limits would produce in",
          "practice. Reporting the bound AND the leakage case is worth more than",
          "arguing about which single value is realistic.", "",
          "STRATEGY DEFINITIONS", "-" * 70]
    for k, sc in SCENARIOS.items():
        pw = sc["planning_weight"]
        pw_txt = ("no policy" if pw >= 1.0 else
                  "EXCLUDED outside PUGS (strict)" if pw <= 0.0 else
                  f"outside PUGS weighted x{pw:.2f} (guided)")
        L += [f"{k} - {sc['label']}   [{sc['scenario_type'].upper()}]",
              f"    {sc['description']}",
              f"    PUGS enforcement          : {pw_txt}",
              f"    Flood class 1 (Alta)      : {'EXCLUDED' if sc['flood_high_exclude'] else 'permitted'}",
              f"    Flood class 2 (Media)     : x{sc['flood_medium_weight']:.2f}",
              f"    Protected-area buffer     : {sc['protected_buffer_m']} m",
              "    Slope ceiling             : "
              + (f"{sc['slope_max']} {SLOPE_UNITS}" if sc.get("slope_max") is not None else "none"),
              "    Transit catchment boost   : "
              + (f"x{sc['tod_boost']:.2f} within {TOD_CORE_M} m / half that to {TOD_EXTENDED_M} m"
                 if sc.get("tod_boost", 1.0) != 1.0 else "none"),
              "    Serviceability            : "
              + (f"x{sc['service_weight']:.2f} beyond {sc['service_buffer_m']} m of the trunk networks"
                 if sc.get("service_buffer_m", 0) > 0 else "none"),
              f"    Adjacency base            : {sc['nbr_base']:.2f}"
              + ("  (stronger preference for adjacent development)"
                 if sc["nbr_base"] < NBR_BASE else ""),
              f"    Land-per-capita target    : x{sc['cpp_multiplier']:.2f}"
              + ("   [reported separately - not applied, IDENTICAL_DEMAND = True]"
                 if (IDENTICAL_DEMAND and sc["cpp_multiplier"] != 1.0) else ""), ""]

    L += _report_tables(df)

    L += ["RESULTS - FULL DETAIL", "-" * 70]
    for mode in MODES:
        L.append(f"[{mode.upper()} DEMAND]")
        for _, r in df[df["mode"] == mode].iterrows():
            L += [f"  {r['label']}   [{r['scenario_type']}]",
                  f"      Urbanisable land       : {r['urbanisable_cells']:,} cells "
                  f"({r['urbanisable_pct_of_bau']}% of BAU)",
                  f"      2040 urban             : {r['area_2040_ha']:,.0f} ha",
                  f"      New growth             : +{r['new_growth_ha']:,.0f} ha",
                  f"      Land saved vs BAU      : {r['land_saved_vs_bau_ha']:,.0f} ha",
                  f"      Unmet demand           : {r['unmet_demand_ha']:,.0f} ha",
                  f"      Growth inside PUGS     : {r['growth_inside_pugs_ha']:,.0f} ha "
                  f"({r['pct_growth_inside_pugs']}%) | outside {r['pct_growth_outside_pugs']}%"
                  f" | ratio {r['pugs_inside_outside_ratio']}",
                  f"      Growth flood-prone     : {r['growth_flood_prone_ha']:,.0f} ha "
                  f"({r['pct_growth_flood_prone']}%)  [high {r['pct_growth_flood_high']}% "
                  f"+ medium {r['pct_growth_flood_medium']}%]",
                  f"      Flood exposure index   : {r['flood_exposure_index']}",
                  f"      Urban form             : LSI {r['lsi']} | patch density "
                  f"{r['patch_density']} | LPI {r['lpi_pct']}% | patches {r['n_patches']:,}",
                  f"      Growth distance        : mean {r['mean_dist_from_city_m']} m | "
                  f"p90 {r['p90_dist_from_city_m']} m | within 1 km "
                  f"{r['pct_growth_within_1km']}%",
                  f"      LCRPGR                 : {r['lcrpgr']}"]
            if "redirected_ha" in r.index and pd.notna(r.get("redirected_ha")):
                L += [f"      Redirected vs BAU      : {r['redirected_ha']:,.0f} ha total",
                      f"          flood high {r.get('redir_floodhigh_delta_ha', np.nan):+,.0f} ha"
                      f" | flood medium {r.get('redir_floodmed_delta_ha', np.nan):+,.0f} ha"
                      f" | safe {r.get('redir_floodsafe_delta_ha', np.nan):+,.0f} ha",
                      f"          inside PUGS {r.get('redir_inpugs_delta_ha', np.nan):+,.0f} ha"
                      f" | outside PUGS {r.get('redir_outpugs_delta_ha', np.nan):+,.0f} ha"]
            if r["density_saving_ha"] > 0:
                L.append(f"      Density saving         : {r['density_saving_ha']:,.0f} ha "
                         f"if the x{r['cpp_multiplier']:.2f} target is met")
            L.append("")

    L += ["INTERPRETATION NOTES", "-" * 70,
          "* 'Unmet demand' is growth pressure the strategy's remaining land could",
          "  not absorb - evidence that protection DISPLACES rather than eliminates",
          "  demand. A large value under COMPACT_STRICT indicates the PUGS areas are",
          "  too small for the projected growth, which is itself a finding.",
          "* 'Redirected' hectares only mean redirection BECAUSE realised growth is",
          "  equal. Where it is not, the table reports the per-zone deltas and a NaN",
          "  total, and the demand-independent SHARE columns carry the signal.",
          "* URBAN FORM is the test of the word 'compact'. A strategy named Compact",
          "  Growth that does not lower LSI, patch density and mean distance from the",
          "  existing city has not produced compact growth, whatever its name and",
          "  whatever the share inside PUGS says.",
          "* The Compact strategies differ from BAU in the Markov mode through their",
          "  constraints and adjacency preference only: a land-conversion rate has no",
          "  per-person density knob.",
          "* The Random Forest model is identical in every run; strategies re-weight",
          "  its output rather than re-learning it."]
    (report_dir / "scenario_report.txt").write_text("\n".join(L), encoding="utf-8")
    out("  Saved: scenario_report.txt")


def write_sweep_report(sdf, report_dir):
    """Report the sweep as a robustness VERDICT, not a table of numbers."""
    L = ["SUBSTEP 11 - PARAMETER SWEEP: ROBUSTNESS OF THE SCENARIO CONCLUSIONS", "=" * 70,
         "The objection this answers: the policy parameters are subjective.",
         "This sweep does not defend the point values. It runs each parameter across",
         "its plausible range and reports how much the conclusion moves.",
         "",
         "A parameter whose sweep barely moves the indicators is NOT a weakness: it",
         "is a demonstration that the finding does not rest on that choice. A",
         "parameter whose sweep DOES move them must be reported as a genuine",
         "conditionality of the result - 'the compact strategy reduces flood",
         "exposure PROVIDED enforcement is stronger than X'.", ""]
    for sname in [s for s in sdf["sweep"].dropna().unique()
                  if s and s != "cpp_multiplier"]:
        g = sdf[sdf["sweep"] == sname]
        spec = SWEEPS.get(sname, {})
        vals = sorted(float(v) for v in g["sweep_value"].dropna().unique())
        L += [f"{sname}   (values: {', '.join(f'{v:g}' for v in vals)})", "-" * 70]
        if spec.get("note"):
            L += [f"  {spec['note']}"]
        for mode in MODES:
            gm = g[g["mode"] == mode]
            if gm.empty:
                continue

            def rng(col):
                if col not in gm.columns or gm[col].isna().all():
                    return "n/a"
                return (f"{gm[col].min():.2f} - {gm[col].max():.2f}"
                        f"  (swing {gm[col].max() - gm[col].min():.2f})")

            L += [f"  [{mode}]",
                  f"      inside PUGS %     : {rng('pct_growth_inside_pugs')}",
                  f"      flood-prone %     : {rng('pct_growth_flood_prone')}",
                  f"      LSI               : {rng('lsi')}",
                  f"      mean distance (m) : {rng('mean_dist_from_city_m')}",
                  f"      unmet demand (ha) : {rng('unmet_demand_ha')}"]
        L.append("")

    cg = sdf[sdf["sweep"] == "cpp_multiplier"]
    if not cg.empty:
        analytic = cg["run_key"].astype(str).str.startswith("analytic").any()
        L += ["cpp_multiplier - densification target", "-" * 70]
        if analytic:
            L += ["  ANALYTIC. Under IDENTICAL_DEMAND the densification target never",
                  "  touches the allocation; it only scales the reported demand-side",
                  "  saving, so it CANNOT affect any spatial result. That removes it",
                  "  from the arbitrary-parameter objection entirely.", ""]
            for _, r in cg.iterrows():
                L += [f"      x{r['sweep_value']:.2f}  ->  {r['density_saving_ha']:,.0f} ha saved"]
        else:
            L += ["  SIMULATED. With scenario-specific demand switched on, the target",
                  "  changes the quantity allocated, which changes which cells are",
                  "  chosen, which changes every spatial metric. The analytic shortcut",
                  "  would be wrong here, so each value was simulated.", ""]
            for _, r in cg.sort_values("sweep_value").iterrows():
                L += [f"      x{r['sweep_value']:.2f}  ->  2040 {r['area_2040_ha']:,.0f} ha | "
                      f"pool consumed {r['pool_consumed_pct']:.1f}% | "
                      f"inside PUGS {r['pct_growth_inside_pugs']}%"]
        L.append("")
    (report_dir / "scenario_sweep_report.txt").write_text("\n".join(L), encoding="utf-8")
    out("  Saved: scenario_sweep_report.txt")


# =============================================================================
# SECTION 12 - OUTPUT EMISSION
# =============================================================================
# Kept in two functions, one per phase, so that the base strategies produce a
# complete set of deliverables before the long sweep starts, and so that
# --figures-only can rebuild everything from the saved results without
# re-simulating a single year.


def emit_base_outputs(df, sim_store, baseline_urban, ref_profile, annual_rate,
                      cpp_base, cell_ha, raster_out, tbl_dir, fig_dir, report_dir):
    """Figures, tables and the report for the base strategies.

    Returns (docx_path, docx_tables) so the sweep phase can append its
    robustness table to the same document.
    """
    section("FIGURES AND TABLES  (base strategies)")
    for fn, a in ((fig_area, (df, fig_dir)), (fig_indicators, (df, fig_dir)),
                  (fig_pugs_split, (df, fig_dir)), (fig_urban_form, (df, fig_dir)),
                  (fig_redirection, (df, fig_dir))):
        names = fn(*a)
        if names:
            out(f"  Saved: {names[0]}")
    out(f"  Saved: {fig_maps(sim_store, baseline_urban, fig_dir)[0]}")
    out(f"  Saved: {fig_difference_maps(sim_store, baseline_urban, ref_profile, fig_dir, raster_out)[0]}")

    build_comparison_matrix(df, tbl_dir)

    docx_tables = [("Table 11.1  Planning strategy definitions and policy levers",
                    tbl_strategy_definitions())]
    for mode in MODES:
        docx_tables += [
            (f"Table 11.2 ({mode} demand)  Land sufficiency to 2040",
             tbl_land_sufficiency(df, mode)),
            (f"Table 11.3 ({mode} demand)  Headline comparison of planning strategies",
             tbl_headline(df, mode)),
            (f"Table 11.4 ({mode} demand)  Urban form of the simulated 2040 landscape",
             tbl_urban_form(df, mode)),
        ]
        rt = tbl_redirection(df, mode)
        if not rt.empty:
            docx_tables.append(
                (f"Table 11.5 ({mode} demand)  Growth difference relative to "
                 f"Business as Usual", rt))
    docx_tables.append(("Table 11.6  Policy parameter justification",
                        tbl_parameter_justification()))

    # Written now, and rewritten with the robustness table once the sweep
    # finishes. The sweep is the long part and may be interrupted; emitting the
    # document here means an interrupted run still leaves a complete set of
    # base-strategy tables rather than none.
    docx_path = tbl_dir / "scenario_tables.docx"
    write_docx(docx_path, docx_tables)
    out(f"  Saved: {docx_path.name}  (base strategies)")

    write_report(df, annual_rate, cpp_base, cell_ha, baseline_urban, report_dir)
    (report_dir / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    return docx_path, docx_tables


def emit_sweep_outputs(sweep_rows, docx_path, docx_tables, cell_ha,
                       bau_pop_demand, tbl_dir, fig_dir, report_dir):
    """Sweep CSV, figure, robustness report and the appended Word table."""
    sdf = add_analytic_cpp_sweep(pd.DataFrame(sweep_rows), cell_ha, bau_pop_demand)
    sdf.to_csv(tbl_dir / "scenario_sweep.csv", index=False)
    out(f"  Saved: scenario_sweep.csv  ({len(sdf)} runs)")
    names = fig_sweep(sdf, fig_dir)
    if names:
        out(f"  Saved: {names[0]}")
    write_sweep_report(sdf, report_dir)
    rob = tbl_sweep_robustness(sdf)
    if not rob.empty:
        docx_tables.append(
            ("Table 11.7  Robustness of the scenario conclusions to the policy "
             "parameter values (swing across the tested range)", rob))
        write_docx(docx_path, docx_tables)
        out(f"  Saved: {docx_path.name}  (base strategies + sweep robustness)")
    return sdf


def rebuild_from_saved(args, tbl_dir, fig_dir, report_dir):
    """Rebuild every figure, table and report from a completed run.

    Reads the saved results, the recorded calibration parameters and the
    simulated rasters, so a figure can be restyled for the thesis without
    repeating the simulation. Nothing is re-derived and no year is re-run.
    """
    res_csv = tbl_dir / "scenario_results.csv"
    par_json = tbl_dir / "run_parameters.json"
    for f in (res_csv, par_json):
        if not f.exists():
            sys.exit(f"  X  --figures-only needs {f}, which does not exist.\n"
                     f"      Run the full script once first.")

    df = pd.read_csv(res_csv)
    par = json.loads(par_json.read_text())
    raster_out = args.output / "Rasters"

    # Restore the projection the run actually used, including the derived 2040
    # figure, rather than re-deriving it: a rebuild must quote the same numbers
    # as the run it is rebuilding.
    POPULATION_TOTALS.update({int(k): int(v)
                              for k, v in par["population_totals"].items()})

    b_raw, ref_profile = read_clean(
        find_raw(f"{URBAN_BASELINE_PREFIX}_{par['baseline_year']}", args.input),
        as_int=True)
    baseline_urban = (b_raw == 1)

    sim_store = {}
    for scn in SCENARIOS:
        for mode in MODES:
            sim_p = raster_out / f"sim_{scn}_{mode}_2040.tif"
            gro_p = raster_out / f"growth_phases_{scn}_{mode}.tif"
            if not (sim_p.exists() and gro_p.exists()):
                sys.exit(f"  X  --figures-only needs {sim_p.name}, which is missing.")
            sim, _ = read_clean(sim_p, as_int=True)
            gro, _ = read_clean(gro_p, as_int=True)
            sim_store[(scn, mode)] = ((sim == 1), gro.astype(np.int32))
    out(f"  Loaded {len(df)} result rows and {len(sim_store)} simulated maps.")

    docx_path, docx_tables = emit_base_outputs(
        df, sim_store, baseline_urban, ref_profile, par["annual_rate"],
        par["cells_per_person"], par["cell_ha"], raster_out, tbl_dir, fig_dir,
        report_dir)

    sweep_csv = tbl_dir / "scenario_sweep.csv"
    if sweep_csv.exists():
        section("FIGURES AND TABLES  (parameter sweep)")
        sdf = pd.read_csv(sweep_csv, dtype={"run_key": str})
        # The analytic densification rows, when present, are already in the
        # saved file; passing no BAU demand stops them being appended twice.
        emit_sweep_outputs(sdf.to_dict("records"), docx_path, docx_tables,
                           par["cell_ha"], None, tbl_dir, fig_dir, report_dir)
    (report_dir / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


# =============================================================================
# SECTION 13 - MAIN
# =============================================================================


def main():
    ap = argparse.ArgumentParser(
        description="Substep 11 - CA-Markov urban planning scenario analysis.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR,
                    help="folder holding the raw processed rasters")
    ap.add_argument("--norm", type=Path, default=NORM_DIR,
                    help="folder holding the Substep 7 normalized predictors")
    ap.add_argument("--model", type=Path, default=MODEL_PATH,
                    help="trained Random Forest bundle from Substep 8")
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT,
                    help="destination folder for all Substep 11 outputs")
    ap.add_argument("--no-sweep", action="store_true",
                    help="run the base strategies only, skipping the sweep")
    ap.add_argument("--figures-only", action="store_true",
                    help="rebuild every figure, table and report from a "
                         "completed run, without simulating anything")
    args = ap.parse_args()

    run_sweep = RUN_SWEEP and not args.no_sweep

    separator("*")
    out("  SUBSTEP 11 - CA-MARKOV SCENARIO ANALYSIS: URBAN PLANNING STRATEGIES")
    out(f"  {len(SCENARIOS)} strategies x {len(MODES)} demand modes = "
        f"{len(SCENARIOS) * len(MODES)} base runs")
    out(f"  Baseline {BASELINE_YEAR} -> {HORIZONS}")
    out(f"  Identical demand across strategies: {IDENTICAL_DEMAND}")
    separator("*")
    out()

    check_parameter_justification()        # hard stop on an unsourced claim

    if not args.model.exists() and not args.figures_only:
        sys.exit(f"  X  Trained model not found: {args.model}\n"
                 f"      Run s8_RF_transition_potential.py first.")

    raster_out, tbl_dir, fig_dir, report_dir = (
        args.output / d for d in ("Rasters", "Tables", "Figures", "Report"))
    cache_dir = args.output / "_cache"
    for d in (raster_out, tbl_dir, fig_dir, report_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    partial_csv = cache_dir / "partial_runs.csv"

    # --- Rebuild-only path: pure reporting, no model and no simulation -----
    if args.figures_only:
        section("FIGURES ONLY - rebuilding outputs from the saved results")
        rebuild_from_saved(args, tbl_dir, fig_dir, report_dir)
        separator()
        out(f"  OK  outputs rebuilt in: {args.output}")
        separator()
        return

    bundle = joblib.load(args.model)
    rf, train_feats = bundle["model"], bundle["features"]

    # --- Static inputs, identical across every strategy ---------------------
    section("LOAD STATIC INPUTS  (identical across all strategies)")
    (static_feats, static_stack, night_layer, pop_layer,
     ref_profile, valid, pixel_res) = load_static(BASELINE_YEAR, args.input, args.norm)
    baseline_cand = base_candidate_static(valid, args.input)
    cell_ha = (pixel_res ** 2) / 10_000.0
    out(f"  Pixel {pixel_res:.0f} m | cell {cell_ha:.4f} ha | "
        f"BAU urbanisable {int(baseline_cand.sum()):,} cells")
    slope_diagnostic(args.input)
    out()

    # --- Demand calibration, identical across every strategy ----------------
    section("DEMAND CALIBRATION  (identical across all strategies)")
    derive_population_2040(POPULATION_TOTALS)
    out(f"  Population {BASELINE_YEAR}: {POPULATION_TOTALS[BASELINE_YEAR]:,}  ->  "
        f"2040: {POPULATION_TOTALS[2040]:,} (extrapolated from the INEC series)")
    annual_rate, _, _, _ = markov_annual_rate(*MARKOV_CALIB, valid, args.input)
    cpp_base, _, _ = cells_per_person(*POP_CALIB, POPULATION_TOTALS, valid, args.input)
    out()

    b_raw, _ = read_clean(find_raw(f"{URBAN_BASELINE_PREFIX}_{BASELINE_YEAR}",
                                   args.input), as_int=True)
    baseline_urban = (b_raw == 1)
    flood_ref, _ = read_clean(find_raw(FLOOD_RASTER, args.input), as_int=True)
    planning_ref, _ = read_clean(find_raw(PLANNING_LIMIT_RASTER, args.input), as_int=True)
    out(f"  Baseline {BASELINE_YEAR} urban: {int(baseline_urban.sum()):,} cells "
        f"({int(baseline_urban.sum()) * cell_ha:,.0f} ha)")
    out()

    ctx = dict(rf=rf, train_feats=train_feats, static_feats=static_feats,
               static_stack=static_stack, night_layer=night_layer,
               pop_layer=pop_layer, valid=valid, pixel_res=pixel_res,
               cell_ha=cell_ha, baseline_cand=baseline_cand,
               baseline_urban=baseline_urban, flood_ref=flood_ref,
               planning_ref=planning_ref, annual_rate=annual_rate,
               cpp_base=cpp_base, raster_dir=args.input,
               periods=list(zip([BASELINE_YEAR] + HORIZONS[:-1], HORIZONS)),
               zones=build_zones(flood_ref, planning_ref))

    # Load the checkpoint BEFORE the base loop. The base loop rewrites the
    # partial file on every run, so prior sweep rows must be carried forward
    # or the sweep would restart from the beginning.
    rows, sim_store = [], {}
    prior_rows, _ = load_checkpoint(partial_csv, cache_dir)
    sweep_done = [r for r in prior_rows if str(r.get("sweep", "")) not in ("", "nan")]
    if sweep_done:
        out(f"  RESUME: {len(sweep_done)} completed sweep run(s) carried forward.")
    out("  NOTE: the base strategies always re-run - they produce the BAU reference")
    out("        maps the redirection metrics and difference maps compare against.")
    out("        Resume protects the sweep, which is the expensive part.")
    out()

    bau_markov_demand = bau_pop_demand = None
    bau_growth = {}
    t_run = []

    # ========================= BASE STRATEGIES ==============================
    # These run FIRST and are written to disk BEFORE the sweep starts, so that
    # interrupting the sweep never costs the main results.
    order = ["BAU"] + [s for s in SCENARIOS if s != "BAU"]
    for scn_key in order:
        scn = SCENARIOS[scn_key]
        section(f"STRATEGY: {scn['label']}   [{scn['scenario_type'].upper()}]")
        for mode in MODES:
            out(f"    -- {scn['label']}  |  {mode} demand --")
            t0 = time.time()
            res = run_one(scn, ctx, fixed_markov=bau_markov_demand,
                          fixed_pop=bau_pop_demand, mode=mode)
            t_run.append(time.time() - t0)

            if scn_key == "BAU":
                if mode == "markov":
                    bau_markov_demand = res["demands"]
                else:
                    bau_pop_demand = res["demands"]
                    ctx["bau_pop_demand"] = bau_pop_demand
                bau_growth[mode] = res["sim_urban"] & (~baseline_urban)
                out(f"      (BAU {mode} demand captured: "
                    f"{[f'{d:,}' for d in res['demands']]})")

            row = score_run(scn_key, scn, mode, res, ctx,
                            bau_growth=bau_growth.get(mode))
            row["run_key"] = f"base|{scn_key}|{mode}"
            row["sweep"] = ""
            rows.append(row)
            save_checkpoint(rows + sweep_done, partial_csv, cache_dir)
            sim_store[(scn_key, mode)] = (res["sim_urban"].copy(),
                                          res["growth_phase"].copy())

            prof = ref_profile.copy()
            prof.update(dtype=rasterio.int32, count=1, nodata=255, compress="lzw")
            with rasterio.open(raster_out / f"sim_{scn_key}_{mode}_2040.tif",
                               "w", **prof) as dst:
                dst.write(res["sim_urban"].astype(np.int32), 1)
            with rasterio.open(raster_out / f"growth_phases_{scn_key}_{mode}.tif",
                               "w", **prof) as dst:
                dst.write(res["growth_phase"], 1)

            out(f"      2040 = {row['area_2040_ha']:,.0f} ha "
                f"(+{row['new_growth_ha']:,.0f} ha) | inside PUGS "
                f"{row['pct_growth_inside_pugs']}% | flood-prone "
                f"{row['pct_growth_flood_prone']}% | LSI {row['lsi']} | "
                f"mean distance {row['mean_dist_from_city_m']} m")
            out()

    df = pd.DataFrame(rows)
    df["land_saved_vs_bau_ha"] = np.nan
    for mode in MODES:
        bau_area = df[(df.scenario == "BAU") & (df["mode"] == mode)]["area_2040_ha"].iloc[0]
        m = (df["mode"] == mode)
        df.loc[m, "land_saved_vs_bau_ha"] = (bau_area - df.loc[m, "area_2040_ha"]).round(1)
    df.to_csv(tbl_dir / "scenario_results.csv", index=False)
    out(f"  Saved: scenario_results.csv  ({len(df)} runs)")
    out()

    # Provenance: the calibrated quantities every table and report quotes,
    # recorded so --figures-only can rebuild the outputs without re-deriving
    # them (and so the thesis can cite them without re-reading the log).
    (tbl_dir / "run_parameters.json").write_text(json.dumps(dict(
        baseline_year=BASELINE_YEAR, horizons=HORIZONS,
        markov_calib=list(MARKOV_CALIB), pop_calib=list(POP_CALIB),
        annual_rate=annual_rate, cells_per_person=cpp_base,
        cell_ha=cell_ha, pixel_res=pixel_res,
        baseline_urban_cells=int(baseline_urban.sum()),
        population_totals={str(k): v for k, v in sorted(POPULATION_TOTALS.items())},
        identical_demand=IDENTICAL_DEMAND,
        markov_demand_fixed_at_bau=MARKOV_DEMAND_FIXED_AT_BAU,
    ), indent=2), encoding="utf-8")

    docx_path, docx_tables = emit_base_outputs(
        df, sim_store, baseline_urban, ref_profile, annual_rate, cpp_base,
        cell_ha, raster_out, tbl_dir, fig_dir, report_dir)
    out()
    # =============================== SWEEP ==================================
    sweep_rows = list(sweep_done)
    if not run_sweep:
        out("  RUN_SWEEP is off - skipping the parameter sweep.")
        out("  WARNING: without it, every policy parameter is an undefended point")
        out("           value, and the choice of that value stands undefended.")
        out()
    else:
        n_sweep = sum(len(v["values"]) for v in SWEEPS.values()) * len(MODES)
        if not IDENTICAL_DEMAND:
            n_sweep += len(CPP_SWEEP)
        avg = float(np.mean(t_run)) if t_run else 0.0
        section("PARAMETER SWEEP")
        out(f"  {n_sweep} runs. Average base run took {avg / 60:.1f} min "
            f"-> estimated {n_sweep * avg / 3600:.1f} h.")
        out("  Base results are already on disk; this can be interrupted safely.")
        out("  Every run is checkpointed - restarting resumes where it stopped.")
        out()

        done_keys = {str(r["run_key"]) for r in sweep_rows}
        for sname, spec in SWEEPS.items():
            base_key = spec["scenario"]
            section(f"SWEEP: {base_key}.{spec['param']}  {spec['values']}")
            out(f"  {spec['note']}")
            out()
            for val in spec["values"]:
                scn = deepcopy(SCENARIOS[base_key])
                scn[spec["param"]] = val
                scn["label"] = f"{SCENARIOS[base_key]['label']} [{spec['param']}={val}]"
                for mode in MODES:
                    rkey = f"sweep|{sname}|{val}|{mode}"
                    if rkey in done_keys:
                        out(f"    {sname}={val} | {mode}   cached, skipped")
                        continue
                    out(f"    -- {sname} = {val}  |  {mode} demand --")
                    res = run_one(scn, ctx, fixed_markov=bau_markov_demand,
                                  fixed_pop=bau_pop_demand, mode=mode)
                    row = score_run(base_key, scn, mode, res, ctx,
                                    bau_growth=bau_growth.get(mode))
                    row["run_key"] = rkey
                    row["sweep"] = sname
                    row["sweep_value"] = val
                    sweep_rows.append(row)
                    save_checkpoint(rows + sweep_rows, partial_csv, cache_dir)
                    out(f"      inside PUGS {row['pct_growth_inside_pugs']}% | "
                        f"flood-prone {row['pct_growth_flood_prone']}% | "
                        f"LSI {row['lsi']} | unmet {row['unmet_demand_ha']:,.0f} ha")
                    out()

        # The densification sweep must be SIMULATED once demand varies, and in
        # the population mode only: the Markov formula has no per-person term,
        # so cpp cannot move it.
        if not IDENTICAL_DEMAND:
            section("SWEEP: COMPACT_STRICT.cpp_multiplier  (simulated)")
            out("  Densification changes the DEMAND here, so it changes the")
            out("  allocation too - the analytic shortcut no longer applies.")
            out()
            for val in CPP_SWEEP:
                scn = deepcopy(SCENARIOS["COMPACT_STRICT"])
                scn["cpp_multiplier"] = val
                scn["label"] = f"Compact Growth [cpp={val}]"
                rkey = f"sweep|cpp_multiplier|{val}|population"
                if rkey in done_keys:
                    out(f"    cpp={val} | population   cached, skipped")
                    continue
                out(f"    -- cpp_multiplier = {val}  |  population demand --")
                res = run_one(scn, ctx, fixed_markov=bau_markov_demand,
                              fixed_pop=bau_pop_demand, mode="population")
                row = score_run("COMPACT_STRICT", scn, "population", res, ctx,
                                bau_growth=bau_growth.get("population"))
                row["run_key"] = rkey
                row["sweep"] = "cpp_multiplier"
                row["sweep_value"] = val
                sweep_rows.append(row)
                save_checkpoint(rows + sweep_rows, partial_csv, cache_dir)
                out(f"      2040 {row['area_2040_ha']:,.0f} ha | pool consumed "
                    f"{row['pool_consumed_pct']:.1f}% | headroom "
                    f"{row['headroom_ha']:,.0f} ha | inside PUGS "
                    f"{row['pct_growth_inside_pugs']}%")
                out()

    if sweep_rows:
        emit_sweep_outputs(sweep_rows, docx_path, docx_tables, cell_ha,
                           bau_pop_demand, tbl_dir, fig_dir, report_dir)

    (report_dir / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")

    separator()
    out("  OK  SUBSTEP 11 COMPLETE - SCENARIO ANALYSIS")
    separator()
    out(f"\n  Outputs in: {args.output}\n")
    for sub in ("Rasters", "Tables", "Figures", "Report"):
        out(f"    {sub}/")
        for fp in sorted((args.output / sub).iterdir()):
            if fp.is_file():
                out(f"        {fp.name}")
    out()


if __name__ == "__main__":
    main()
