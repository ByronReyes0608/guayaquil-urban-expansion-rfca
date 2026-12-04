"""
=============================================================================
SUBSTEP 12 - QUANTIFICATION OF URBAN GROWTH AND ASSESSMENT AGAINST THE
             PDOT AND PUGS
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
    The closing substep. It puts the observed record, the four demand
    narratives of Substep 10 and the six strategies of Substep 11 on one set of
    comparable measures, and reads them against the municipal plans:

      1. LOCATION AGAINST A NULL. The share of new urban land inside the PUGS
         expansion reserve and on flood-prone land is compared with the share
         of the 2025 candidate pool each class occupies - what an allocation
         that ignored them would produce.
      2. LAND SUFFICIENCY. Usable reserve capacity (unbuilt, unrestricted land
         inside the reserve) against each scenario's requested demand, the land
         stock left in every PUGS soil sub-class, and that stock net of the
         hazards the plan regulates.
      3. CONFORMITY WITH THE LAND CLASSIFICATION. Growth by PUGS soil
         sub-class (urban consolidated, urban non-consolidated, urban
         protection, rural expansion reserve, rural production, rural
         protection, extractive), and the reserve broken down by territorial
         intervention polygon (PIT, Arts. 39-40) and by specific use.
      4. EXPOSURE TO REGULATED HAZARDS AND SERVICES. Flood class, the 100 m
         ceiling of Art. 167, the 30 % slope class of Art. 113.2, distance to
         the water and sewerage networks and to protected areas.
      5. LAND CONSUMPTION AGAINST POPULATION GROWTH. The ratio the PDOT cites
         through SDG indicator 11.3.1, for the observed record and for every
         projection period, with urban land per resident and land per
         additional resident. All three published forms of the ratio are
         computed because they give different numbers from the same inputs.
      6. REPORTING ZONES, PARISHES AND DIRECTION of growth (Section 4.8.3).

    The candidate pool is built with the loaders of Substep 9, so the plan
    overlay and the growth quantification use the model's own definition of
    available land.

REQUIRED INPUT DATASETS
    Data/Processed_Raster/                binary_urban_{2010,2020,2025},
                                          Binary_planning_priority,
                                          Flood_susceptibility, DEM_elevation,
                                          DEM_slope, Distance_water_network,
                                          Distance_sewage_network,
                                          Distance_protected_areas, both
                                          restriction masks, Population_2022
    Results/S07_Driver_screening/Normalization/Rasters/
                                          normalised predictors (valid mask)
    Results/S10_Forecast/Rasters/         sim_<mode>_<year>.tif,
                                          growth_phases_econ_{low,high}.tif
    Results/S10_Forecast/Tables/          Table10_2_period_allocation.csv
    Results/S11_Scenarios/Rasters/        growth_phases_<STRATEGY>_<mode>.tif
    Results/S11_Scenarios/Tables/         scenario_results.csv,
                                          run_parameters.json
    Data/Raw_data/Thesis_geodatabase.gdb  clip_SUBCLASIFICACION_DEL_SUELO,
                                          clip_USOS_ESPECIFICOS_SUELO_RURAL_DE_EXPANSION_URBANA,
                                          clip_LIMITE_POLITICO_ADMINISTRATIVO_Y_POBLACIÓN,
                                          clip_CENTRALIDAD_HISTÓRICA

EXPECTED OUTPUTS            (Results/S12_Plan_assessment/)
    Tables/   Table12_1 ... Table12_9 (.csv), Plan_assessment_Tables.xlsx,
              Plan_assessment_Tables.docx (booktabs, landscape)
    Figures/  Fig12_1 ... Fig12_6 (600-dpi PNG + vector PDF), also copied to
              Writing/Figures/S12_Plan_assessment/
    Report/   plan_assessment_report.txt, run_log.txt

SOFTWARE
    Conda environment thesis_geospatial (environment.yml): Python 3.14
    with numpy, pandas, rasterio, geopandas (pyogrio), scipy, matplotlib,
    python-docx and openpyxl.
    thesis_config.py             - folders and figure export
    s9_CA_markov_calibration.py  - loaders, masks and table export

EXECUTION ORDER
    s7_driver_screening.py -> s8_RF_transition_potential.py
      -> s9_CA_markov_calibration.py -> s10_forecast.py -> s11_scenarios.py
      -> s12_quantification_plan_assessment.py   (THIS SCRIPT)
    sensitivity_analysis.py is independent of this script.

INTERPRETATION RULES WRITTEN INTO THE OUTPUTS
    * Distance to planned expansion and the reserve indicator are model
      predictors, so reserve shares of simulated growth describe where the
      model places growth; they are not independent evidence of compliance.
      Flood susceptibility is not a predictor, so flood
      shares of simulated growth are an output of the other drivers.
    * Each reserve share is also compared with a distance-matched null
      (DIST_BINS_M), which controls for the reserve lying far from the edge.
    * The restriction masks remove rural production and protection land from
      the candidate pool, so simulated growth outside urban soil and the
      reserve is zero by construction. Only the observed record can show
      non-conforming growth.
    * In Markov mode every strategy has the same total demand, so its land
      consumption ratio is identical to BAU by construction. A spatial rule
      cannot change the ratio when demand is exogenous; only the
      population-driven mode, through its land-per-capita multiplier, can.
    * The VISOR reserve layer merges PIT G-04 and G-05 and labels G-09 and
      G-10 together as "G-08"; they are matched to the ordinance numbering by
      area (PIT_ORDINANCE below).

Run:  python s12_quantification_plan_assessment.py
=============================================================================
"""
import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thesis_config import (
    GDB_PATH, FORECAST_RASTERS, SCENARIO_RASTERS, SCENARIO_TABLES,
    results_dir, load_population_totals, extrapolate_population,
)
from s9_CA_markov_calibration import (
    read_clean, find_raw, base_candidate_static, load_static,
    build_restriction_mask, URBAN_BASELINE_PREFIX, RASTER_DIR, NORM_DIR,
    out, separator, section, save_fig, write_docx, LOG_LINES,
    plt, INK, GRID,
)

warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

OUTPUT_ROOT     = results_dir(12)                 # Results/S12_Plan_assessment
FORECAST_TABLES = results_dir(10) / "Tables"

BASELINE_YEAR  = 2025
TARGET_YEAR    = 2040
HORIZONS       = [2030, 2035, 2040]
OBSERVED_START = 2020          # most recent observed interval
HISTORIC_START = 2010          # longer observed interval

# Plan and hazard layers on the model grid
PLANNING_RESERVE_RASTER = "Binary_planning_priority"   # 1 = rural expansion reserve
FLOOD_RASTER            = "Flood_susceptibility"
FLOOD_CLASS_HIGH        = 1    # Alta  (the ordinal codes run backwards)
FLOOD_CLASS_MEDIUM      = 2    # Media
FLOOD_CLASS_NOT_ASSESSED = 4
CEILING_M        = 100.0       # Art. 167: no urbanisation above this elevation
SLOPE_30PCT_DEG  = 16.7        # Art. 113.2: 30 % slope, expressed in degrees
SERVICE_BUFFER_M = 500.0       # proximity to the water and sewerage networks
PROTECTED_BUFFERS_M = (250.0, 500.0)
SECTOR_RADIUS_KM = 45.0        # direction analysis: cells within this radius
# The electricity layer is the CELEC transmission network, not household
# supply (only ~19 % of 2025 urban land lies within 500 m of it), so it is not
# used as a service-proximity measure.

# PUGS soil sub-classification (VISOR attribute SUB_CLA) -> code, label
SUBCLASS = {"SUELO URBANO CONSOLIDADO":    (1, "Urban, consolidated"),
            "SUELO URBANO NO CONSOLIDADO": (2, "Urban, non-consolidated"),
            "SUELO URBANO DE PROTECCION":  (3, "Urban, protection"),
            "EXPANSION URBANA":            (4, "Rural, expansion reserve"),
            "SUELO RURAL DE PRODUCCIÓN":   (5, "Rural, production"),
            "SUELO RURAL DE PROTECCIÓN":   (6, "Rural, protection"),
            "SUELO RURAL EXTRACTIVO":      (7, "Rural, extractive")}
SUBCLASS_COLORS = {0: "#d9d9d9", 1: "#7f2704", 2: "#d94801", 3: "#fdae6b",
                   4: "#2171b5", 5: "#74c476", 6: "#238b45", 7: "#636363"}

# VISOR denomination + principal use -> PIT of Arts. 39-40 (matched on area)
PIT_ORDINANCE = {("PIT-REU-G-01", "INDUSTRIAL"):            "G-01 Industrial",
                 ("PIT-REU-G-02", "RESIDENCIAL"):           "G-02 Residential",
                 ("PIT-REU-G-03", "RESIDENCIAL"):           "G-03 Residential",
                 ("PIT-REU-G-04", "RESIDENCIAL"):           "G-04 + G-05 Residential",
                 ("PIT-REU-G-05", "RESIDENCIAL"):           "G-06 Residential",
                 ("PIT-REU-G-06", "PROTECCION DE RIESGOS"): "G-07 Canal Trasvase",
                 ("PIT-REU-G-07", "RESIDENCIAL"):           "G-08 Residential",
                 ("PIT-REU-G-08", "AGROPECUARIO"):          "G-09 Airport approach",
                 ("PIT-REU-G-08", "EQUIPAMIENTO"):          "G-10 Equipment",
                 ("PIT-REU-T-01", "RESIDENCIAL"):           "T-01 Tenguel residential"}

GDB_LAYERS = {"subclass": "clip_SUBCLASIFICACION_DEL_SUELO",
              "reserve_use": "clip_USOS_ESPECIFICOS_SUELO_RURAL_DE_EXPANSION_URBANA",
              "parishes": "clip_LIMITE_POLITICO_ADMINISTRATIVO_Y_POBLACIÓN",
              "centre": "clip_CENTRALIDAD_HISTÓRICA"}

STRATEGIES = ["BAU", "COMPACT_STRICT", "COMPACT_GUIDED", "ENVIRONMENTAL", "TOD",
              "INFRASTRUCTURE_LED"]
STRATEGY_LABEL = {"BAU": "BAU", "COMPACT_STRICT": "Compact, strict",
                  "COMPACT_GUIDED": "Compact, guided", "ENVIRONMENTAL": "Environmental",
                  "TOD": "Transit-oriented", "INFRASTRUCTURE_LED": "Infrastructure-led"}
SCENARIO_MODES = ["markov", "population"]

# Demand narratives of Substep 10 (raster stem -> label)
NARRATIVES = {"markov": "Markov", "population": "Population-driven",
              "econ_low": "Low demand bound", "econ_high": "High demand bound"}
NARRATIVE_COLORS = {"markov": "#16365c", "population": "#2e8b57",
                    "econ_low": "#b8860b", "econ_high": "#c0392b"}

# Population totals: INEC Revision 2024 series (population_totals.csv), every
# year 2010-2035; 2040 continues the 2030->2035 ratio. Overridden by the
# Substep 11 run record when it exists, so the two substeps cannot drift apart.
POPULATION_FALLBACK = extrapolate_population(load_population_totals(), TARGET_YEAR)

# Distance-matched null for the reserve share (RH2). The candidate-pool share
# ignores that growth concentrates next to the existing edge while most of the
# reserve lies far from it. This null asks what share of a series' growth would
# fall in the reserve if, at every distance from the urban edge at the start of
# the period, growth took reserve and non-reserve pool cells in proportion to
# their availability at that distance. Bins in metres (30 m cells: 30 = edge
# neighbour, 42.4 = diagonal neighbour).
DIST_BINS_M = [0, 31, 61, 91, 151, 301, 601, 1201, 2401, np.inf]

C_POOL, C_OBS, C_BAU, C_ALT = "#9aa7b1", "#222222", "#c0392b", "#16365c"


# =============================================================================
# SECTION 2 - MEASURES
# =============================================================================

def pct(mask, cond):
    """Share (%) of the cells of `mask` that satisfy `cond`."""
    n = int(mask.sum())
    return round(100.0 * float(np.sum(mask & cond)) / n, 2) if n else np.nan


def area_ha(mask, cell_ha):
    return round(float(mask.sum()) * cell_ha, 1)


def land_consumption(a1, a2, p1, p2, years):
    """Land consumption against population growth, in the three published forms.

      logarithmic   [ln(A2/A1)/t] / [ln(P2/P1)/t]        (reported in the text)
      SDG metadata  [((A2-A1)/A1)/t] / [ln(P2/P1)/t]     (UN-Habitat, 2025)
      CAGR ratio    ratio of the two compound annual growth rates

    A value above 1 means urban land grows faster than population, so land per
    resident rises. Also returns urban land per resident at both ends and the
    land added per additional resident over the interval.
    """
    if min(a1, a2, p1, p2) <= 0 or years <= 0:
        return {}
    lcr_ln = np.log(a2 / a1) / years
    pgr_ln = np.log(p2 / p1) / years
    lcr_sdg = ((a2 - a1) / a1) / years
    cagr = lambda x1, x2: (x2 / x1) ** (1.0 / years) - 1.0
    dp = p2 - p1
    return dict(
        land_rate_ln_pct=round(100 * lcr_ln, 3),
        pop_rate_ln_pct=round(100 * pgr_ln, 3),
        lcrpgr_log=round(lcr_ln / pgr_ln, 3) if pgr_ln else np.nan,
        lcrpgr_sdg=round(lcr_sdg / pgr_ln, 3) if pgr_ln else np.nan,
        lcrpgr_cagr=round(cagr(a1, a2) / cagr(p1, p2), 3) if cagr(p1, p2) else np.nan,
        m2_per_resident_start=round(a1 * 10_000 / p1, 1),
        m2_per_resident_end=round(a2 * 10_000 / p2, 1),
        m2_per_additional_resident=round((a2 - a1) * 10_000 / dp, 1) if dp else np.nan,
    )


def distance_matched_share(growth, d_start, pool_start, reserve):
    """Expected reserve share (%) of `growth` under the distance-matched null.

    For each distance bin b (distance to the urban edge at the start of the
    period): w_b = share of the growth cells in b, p_b = share of the pool
    cells in b that lie in the reserve. Expected share = sum_b w_b p_b.
    The 95% half-width treats the growth cells as independent draws within
    bins, sqrt(sum_b n_b p_b (1 - p_b)) / N, so it is optimistic under
    spatial autocorrelation and should be read as indicative, not as a test.
    Growth cells in bins with no pool cells are left out; `coverage` reports
    the share of growth used.
    Returns (expected_pct, half_width_pp, coverage_pct).
    """
    n_tot = int(growth.sum())
    if n_tot == 0:
        return np.nan, np.nan, np.nan
    gb = np.digitize(d_start[growth], DIST_BINS_M) - 1
    pb = np.digitize(d_start[pool_start], DIST_BINS_M) - 1
    pr = reserve[pool_start]
    exp_sum = var_sum = 0.0
    n_used = 0
    for b in range(len(DIST_BINS_M) - 1):
        n_b = int(np.sum(gb == b))
        in_b = pb == b
        m_b = int(in_b.sum())
        if n_b == 0 or m_b == 0:
            continue
        p_b = float(pr[in_b].mean())
        exp_sum += n_b * p_b
        var_sum += n_b * p_b * (1.0 - p_b)
        n_used += n_b
    if n_used == 0:
        return np.nan, np.nan, 0.0
    return (round(100.0 * exp_sum / n_used, 2),
            round(100.0 * 1.96 * np.sqrt(var_sum) / n_used, 2),
            round(100.0 * n_used / n_tot, 1))


def rasterize_layer(gdf, values, shape, transform):
    """Burn polygons onto the model grid; the cell centre decides membership."""
    from rasterio import features
    return features.rasterize(((g, int(v)) for g, v in zip(gdf.geometry, values)),
                              out_shape=shape, transform=transform, fill=0,
                              dtype="uint8")


# =============================================================================
# SECTION 3 - FIGURES  (journal widths: 7.5 in = two columns)
# =============================================================================

def _style(ax, xlabel=None, ylabel=None, title=None, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left", fontweight="bold")
    return ax


def fig_location_against_null(loc, fig_dir):
    """(a) reserve, (b) flood class 1, (c) flood class 1 or 2, against the null."""
    keep = ["2025 candidate pool (null)", "Observed growth 2010-2020",
            "Observed growth 2020-2025", "BAU, Markov demand, 2025-2040",
            "BAU, population demand, 2025-2040"]
    d = loc.set_index("Series").reindex(keep).dropna(how="all")
    short = ["Candidate pool, 2025 (null)", "Observed growth, 2010-2020",
             "Observed growth, 2020-2025", "BAU, Markov demand, 2025-2040",
             "BAU, population demand, 2025-2040"][:len(d)]
    colors = [C_POOL, "#6b7280", C_OBS, C_ALT, "#2e8b57"][:len(d)]
    panels = [("(a) Inside the expansion reserve", "inside_reserve"),
              ("(b) Flood susceptibility class 1", "flood_high"),
              ("(c) Flood susceptibility class 1 or 2", "flood_high_medium")]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0), sharey=False)
    for ax, (title, col) in zip(axes, panels):
        vals = d[col].values.astype(float)
        bars = ax.bar(np.arange(len(d)), vals, 0.7, color=colors, label=short)
        ax.bar_label(bars, fmt="%.1f", fontsize=6.5, padding=1.5, color=INK)
        ax.axhline(vals[0], color=C_POOL, linestyle="--", linewidth=0.9)
        if col == "inside_reserve" and "reserve_distance_null" in d:
            dn = d["reserve_distance_null"].values.astype(float)
            ax.scatter(np.arange(len(d)), dn, marker="_", s=260, linewidths=2.0,
                       color=INK, zorder=3, label="Distance-matched null")
            ax.text(0.98, 0.97, "\u2014 distance-matched null", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.3, color=INK)
        ax.set_xticks([])
        ax.margins(y=0.18)
        _style(ax, None, "Share of cells (%)" if col == "inside_reserve" else None, title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, short, ncol=3, fontsize=6.5, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.2, rect=[0, 0.12, 1, 1])
    return save_fig(fig, fig_dir / "Fig12_1_location_against_null")


def fig_soil_subclass(sub_tab, fig_dir, names):
    """Composition of each series by PUGS soil sub-class (100 % stacked bars)."""
    order = ["2025 candidate pool (null)", "Observed growth 2010-2020",
             "Observed growth 2020-2025"] + \
            [f"{STRATEGY_LABEL[s]}, Markov demand, 2025-2040" for s in STRATEGIES] + \
            ["BAU, population demand, 2025-2040"]
    d = sub_tab.set_index("Series").reindex(order).dropna(how="all")
    codes = [c for c in sorted(names) if f"{names[c]} (%)" in d.columns]
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    left = np.zeros(len(d))
    y = np.arange(len(d))[::-1]
    for c in codes:
        v = d[f"{names[c]} (%)"].fillna(0).values
        ax.barh(y, v, left=left, height=0.68, color=SUBCLASS_COLORS[c],
                label=names[c], edgecolor="white", linewidth=0.4)
        for yi, li, vi in zip(y, left, v):
            if vi >= 6:
                ax.text(li + vi / 2, yi, f"{vi:.0f}", ha="center", va="center",
                        fontsize=6.3, color="white" if c in (1, 2, 4, 6, 7) else INK)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace(", 2025-2040", "").replace(" (null)", " (null)")
                        for s in d.index], fontsize=7)
    ax.set_xlim(0, 100)
    _style(ax, "Share of cells in each PUGS soil sub-class (%)", None, None, grid_axis="x")
    ax.legend(ncol=4, fontsize=6.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.45, -0.16))
    fig.tight_layout()
    return save_fig(fig, fig_dir / "Fig12_2_growth_by_soil_subclass")


def fig_reserve_by_pit(pit_tab, fig_dir):
    """(a) usable reserve by PIT, (b) mean distance to the 2025 urban edge."""
    d = pit_tab.sort_values("Usable in 2025 (ha)", ascending=True)
    d = d[d["Mapped (ha)"] > 0]
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True,
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    a1.barh(y, d["Mapped (ha)"], height=0.7, color="#c6dbef", label="Mapped")
    a1.barh(y, d["Usable in 2025 (ha)"], height=0.7, color="#2171b5", label="Usable in 2025")
    a1.barh(y, d["Usable, flood class 1 (ha)"], height=0.35, color="#c0392b",
            label="Usable, flood class 1")
    a1.set_yticks(y)
    a1.set_yticklabels(d["PIT (Art. 39-40)"], fontsize=7)
    _style(a1, "Area (ha)", None, "(a) Reserve land by PIT", grid_axis="x")
    a1.legend(fontsize=6.5, frameon=False, loc="lower right")
    dist = d["Mean distance to 2025 urban edge (m)"].values / 1000.0
    a2.barh(y, dist, height=0.55, color="#6b7280")
    for yi, v in zip(y, dist):
        if np.isfinite(v):
            a2.text(v + 0.05, yi, f"{v:.1f}", va="center", fontsize=6.5, color=INK)
    _style(a2, "Mean distance of usable land to the 2025 urban edge (km)", None,
           "(b) Distance to the urban edge", grid_axis="x")
    fig.tight_layout(w_pad=1.0)
    return save_fig(fig, fig_dir / "Fig12_3_reserve_by_PIT")


def fig_land_stock(stock, demand, fig_dir):
    """Unbuilt candidate land by sub-class, gross and net of regulated hazards,
    against projected demand to 2040."""
    d = stock[stock["In the candidate pool (ha)"] >= 10].copy()
    x = np.arange(len(d))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(x - w / 2, d["In the candidate pool (ha)"], w, color="#9ecae1",
           label="Candidate land, 2025")
    ax.bar(x + w / 2, d["Pool net of flood 1, > 100 m and > 30% slope (ha)"], w,
           color="#2171b5", label="Net of flood class 1, > 100 m and > 30 % slope")
    styles = {"markov": ("-", NARRATIVE_COLORS["markov"]),
              "population": ("--", NARRATIVE_COLORS["population"]),
              "econ_high": (":", NARRATIVE_COLORS["econ_high"])}
    for k, (ls, col) in styles.items():
        if k in demand:
            ax.axhline(demand[k], color=col, linestyle=ls, linewidth=1.1,
                       label=f"Canton demand to 2040, {NARRATIVES[k]} ({demand[k]:,.0f} ha)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(", ", ",\n") for s in d["Sub-class"]], fontsize=7)
    _style(ax, None, "Area (ha)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    return save_fig(fig, fig_dir / "Fig12_4_land_stock_against_demand")


def fig_land_consumption_ratio(cons, fig_dir):
    """(a) annual land and population growth rates; (b) the ratio, with 1 marked."""
    obs = cons[cons["Series"] == "Observed"].iloc[0]
    periods = [f"{a}-{b}" for a, b in zip([BASELINE_YEAR] + HORIZONS[:-1], HORIZONS)]
    xlab = [f"{HISTORIC_START}-{BASELINE_YEAR}\n(observed)"] + periods
    x_obs, x_proj = 0, np.arange(1, len(periods) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.3))
    handles, labels = [], []

    ref = cons[(cons["Series"] == "Markov") & cons["Period"].isin(periods)]
    h, = a1.plot(x_proj, ref["pop_rate_ln_pct"], color=INK, linewidth=1.8, marker="s",
                 markersize=3.5)
    a1.plot([x_obs], [obs["pop_rate_ln_pct"]], color=INK, marker="s", markersize=3.5)
    handles.append(h); labels.append("Population growth (panel a)")
    for k, lab in NARRATIVES.items():
        d = cons[(cons["Series"] == lab) & cons["Period"].isin(periods)]
        h, = a1.plot(x_proj, d["land_rate_ln_pct"], color=NARRATIVE_COLORS[k], marker="o",
                     markersize=3.2, linewidth=1.2)
        a2.plot(x_proj, d["lcrpgr_log"], color=NARRATIVE_COLORS[k], marker="o",
                markersize=3.2, linewidth=1.2)
        handles.append(h); labels.append(f"{lab} demand")
    h, = a1.plot([x_obs], [obs["land_rate_ln_pct"]], color="#6b7280", marker="o",
                 markersize=4.5, linestyle="none")
    a2.plot([x_obs], [obs["lcrpgr_log"]], color="#6b7280", marker="o", markersize=4.5,
            linestyle="none")
    handles.append(h); labels.append("Observed urban land")

    for ax in (a1, a2):
        ax.axvline(0.5, color=GRID, linewidth=0.8)
        ax.set_xticks([x_obs, *x_proj])
        ax.set_xticklabels(xlab, fontsize=7)
    _style(a1, None, "Annual growth rate (%, logarithmic)",
           "(a) Urban land and population growth")
    top = max(2.0, float(np.nanmax(cons["lcrpgr_log"])) * 1.12)
    a2.axhspan(1, top, color="#fdecea", zorder=0)
    a2.axhline(1, color=C_BAU, linestyle="--", linewidth=0.9)
    a2.text(len(periods) + 0.4, top * 0.985, "Ratio > 1: urban land grows\nfaster than population",
            fontsize=6.3, color=C_BAU, ha="right", va="top")
    a2.set_ylim(0, top)
    _style(a2, None, "Land consumption rate / population growth rate",
           "(b) Ratio (SDG indicator 11.3.1)")
    fig.legend(handles, labels, ncol=3, fontsize=6.5, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.4, rect=[0, 0.12, 1, 1])
    return save_fig(fig, fig_dir / "Fig12_5_land_consumption_ratio")


def fig_land_per_resident(traj, fig_dir):
    """Urban land per resident, observed 2010-2025 and projected to 2040."""
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    o = traj[traj["Series"] == "Observed"]
    ax.plot(o["Year"], o["m2_per_resident"], color=INK, marker="s", markersize=3.5,
            linewidth=1.6, label="Observed")
    for k, lab in NARRATIVES.items():
        d = traj[traj["Series"] == lab]
        ax.plot(d["Year"], d["m2_per_resident"], color=NARRATIVE_COLORS[k],
                marker="o", markersize=3, linewidth=1.2, label=lab)
    base = float(o.loc[o["Year"] == BASELINE_YEAR, "m2_per_resident"].iloc[0])
    ax.axhline(base, color=GRID, linewidth=0.9, linestyle="--")
    ax.axvline(BASELINE_YEAR, color=GRID, linewidth=0.8)
    _style(ax, "Year", "Urban land per resident (m²)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=1)
    fig.tight_layout()
    return save_fig(fig, fig_dir / "Fig12_6_urban_land_per_resident")


# =============================================================================
# SECTION 4 - MAIN
# =============================================================================

def main():
    import geopandas as gpd
    import rasterio
    from scipy.ndimage import distance_transform_edt

    ap = argparse.ArgumentParser(
        description="Substep 12 - growth quantification and PDOT/PUGS assessment.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR)
    ap.add_argument("--norm", type=Path, default=NORM_DIR)
    ap.add_argument("--gdb", type=Path, default=GDB_PATH)
    ap.add_argument("--forecast", type=Path, default=FORECAST_RASTERS)
    ap.add_argument("--scenario-rasters", type=Path, default=SCENARIO_RASTERS)
    ap.add_argument("--scenario-tables", type=Path, default=SCENARIO_TABLES)
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args()

    separator("*")
    out("  SUBSTEP 12 - QUANTIFICATION OF URBAN GROWTH AND PLAN ASSESSMENT")
    separator("*")
    T, F, Rp = (args.output / d for d in ("Tables", "Figures", "Report"))
    for d in (T, F, Rp):
        d.mkdir(parents=True, exist_ok=True)

    # ---- 4.1 masks on the model grid ---------------------------------------
    section("LOAD MASKS AND PLAN LAYERS")
    *_, profile, valid, pixel_res = load_static(BASELINE_YEAR, args.input, args.norm)
    cell_ha = (pixel_res ** 2) / 1e4
    transform, shape = profile["transform"], valid.shape
    base = base_candidate_static(valid, args.input)        # valid and unrestricted
    restricted = build_restriction_mask(shape, args.input)

    def raster(stem, as_int=False):
        return read_clean(find_raw(stem, args.input), as_int=as_int)[0]

    urb = {y: raster(f"{URBAN_BASELINE_PREFIX}_{y}", True) == 1
           for y in (HISTORIC_START, OBSERVED_START, BASELINE_YEAR)}
    reserve = raster(PLANNING_RESERVE_RASTER, True) == 1
    flood = raster(FLOOD_RASTER, True)
    with rasterio.open(find_raw("DEM_elevation", args.input)) as src:  # may be < 0
        elev = src.read(1).astype(np.float64)
        if src.nodata is not None:
            elev[elev == src.nodata] = np.nan
    slope = raster("DEM_slope")
    d_water = raster("Distance_water_network")
    d_sewer = raster("Distance_sewage_network")
    d_prot = raster("Distance_protected_areas")

    pool = base & ~urb[BASELINE_YEAR]                      # the null
    obs = ~urb[OBSERVED_START] & urb[BASELINE_YEAR]
    obs10 = ~urb[HISTORIC_START] & urb[OBSERVED_START]
    usable_reserve = pool & reserve
    d_edge = distance_transform_edt(~urb[BASELINE_YEAR]) * pixel_res

    out(f"  Cell {cell_ha:.2f} ha | valid cells {int(valid.sum()):,}")
    out(f"  {BASELINE_YEAR} urban          : {int(urb[BASELINE_YEAR].sum()):,} cells "
        f"= {area_ha(urb[BASELINE_YEAR], cell_ha):,.1f} ha")
    out(f"  {BASELINE_YEAR} candidate pool : {int(pool.sum()):,} cells "
        f"= {area_ha(pool, cell_ha):,.1f} ha")
    out(f"  Usable reserve        : {int(usable_reserve.sum()):,} cells "
        f"= {area_ha(usable_reserve, cell_ha):,.1f} ha")

    # PUGS layers, burned onto the same grid (cell-centre rule)
    sub = gpd.read_file(args.gdb, layer=GDB_LAYERS["subclass"])
    unknown = sorted(set(sub.SUB_CLA) - set(SUBCLASS))
    if unknown:
        raise ValueError(f"Sub-classes not in SUBCLASS: {unknown}")
    subr = rasterize_layer(sub, [SUBCLASS[c][0] for c in sub.SUB_CLA], shape, transform)
    names = {0: "Unclassified"} | {v[0]: v[1] for v in SUBCLASS.values()}
    urban_soil = (subr == 1) | (subr == 2)

    reu = gpd.read_file(args.gdb, layer=GDB_LAYERS["reserve_use"])
    reu["pit"] = [PIT_ORDINANCE[(dn, u)] for dn, u in zip(reu.DENOMINACI, reu.USO_PRINCI)]
    pits = sorted(reu.pit.unique())
    usos = sorted(reu.USO_ESPECI.unique())
    pitr = rasterize_layer(reu, [pits.index(p) + 1 for p in reu.pit], shape, transform)
    usor = rasterize_layer(reu, [usos.index(u) + 1 for u in reu.USO_ESPECI], shape, transform)

    par = gpd.read_file(args.gdb, layer=GDB_LAYERS["parishes"])
    par["lab"] = par.DENOM_ADMI.str.strip() + " | " + par.CAT_ADMIN.str.strip()
    parr = rasterize_layer(par, range(1, len(par) + 1), shape, transform)
    centre = gpd.read_file(args.gdb, layer=GDB_LAYERS["centre"]).geometry.union_all().centroid
    rows_i, cols_i = np.indices(shape)
    X = transform.c + (cols_i + 0.5) * transform.a
    Y = transform.f + (rows_i + 0.5) * transform.e
    sector = (((np.degrees(np.arctan2(X - centre.x, Y - centre.y)) + 360) % 360
               + 22.5) // 45).astype(int) % 8
    km = np.hypot(X - centre.x, Y - centre.y) / 1000.0
    del rows_i, cols_i, X, Y
    out(f"  PUGS layers rasterised: {len(sub)} sub-class polygons, {len(reu)} reserve "
        f"polygons ({len(pits)} PIT), {len(par)} parishes")

    # ---- 4.2 series: observed record, narratives and strategies -------------
    section("SERIES")

    def growth_phases(path):
        return read_clean(path, as_int=True)[0]

    series = {"2025 candidate pool (null)": pool,
              "Urban land 2025": urb[BASELINE_YEAR],
              "Observed growth 2010-2020": obs10,
              "Observed growth 2020-2025": obs,
              "Observed growth 2020-2025, candidate pool only": obs & base,
              "Observed growth 2020-2025, ineligible land": obs & ~base}
    gp = {}
    for s in STRATEGIES:
        for m in SCENARIO_MODES:
            p = args.scenario_rasters / f"growth_phases_{s}_{m}.tif"
            if not p.exists():
                out(f"  !  missing {p.name} - run s11_scenarios.py first")
                continue
            gp[(s, m)] = growth_phases(p)
            mlab = "Markov" if m == "markov" else "population"
            series[f"{STRATEGY_LABEL[s]}, {mlab} demand, 2025-2040"] = gp[(s, m)] > 0
    if ("BAU", "markov") in gp:
        for i, lab in enumerate(("2025-2030", "2030-2035", "2035-2040"), start=1):
            series[f"BAU, Markov demand, {lab}"] = gp[("BAU", "markov")] == i
    for e in ("econ_low", "econ_high"):
        p = args.forecast / f"growth_phases_{e}.tif"
        if p.exists():
            series[f"BAU, {NARRATIVES[e].lower()}, 2025-2040"] = growth_phases(p) > 0
    for lab, m in series.items():
        out(f"  {lab:<52s} {int(m.sum()):>9,} cells")

    # ---- 4.3 Table 12.1: location against the null --------------------------
    section("TABLE 12.1 - LOCATION AGAINST THE NULL")
    rows = []
    for lab, m in series.items():
        if lab == "Urban land 2025":
            continue
        rows.append(dict(Series=lab, cells=int(m.sum()), area_ha=area_ha(m, cell_ha),
                         inside_reserve=pct(m, reserve),
                         flood_high=pct(m, flood == FLOOD_CLASS_HIGH),
                         flood_high_medium=pct(m, (flood == FLOOD_CLASS_HIGH) |
                                               (flood == FLOOD_CLASS_MEDIUM))))
    loc = pd.DataFrame(rows)
    for col in ("inside_reserve", "flood_high", "flood_high_medium"):
        loc[col + "_excess_pp"] = (loc[col] - loc.iloc[0][col]).round(2)

    # Distance-matched null for the reserve share (RH2): the start map of each
    # series sets the distances; the pool at that start is the comparison.
    d_start = {y: (distance_transform_edt(~urb[y]) * pixel_res).astype(np.float32)
               for y in (HISTORIC_START, OBSERVED_START, BASELINE_YEAR)}

    def start_year(label):
        if label.startswith(f"Observed growth {HISTORIC_START}"):
            return HISTORIC_START
        if label.startswith(f"Observed growth {OBSERVED_START}"):
            return OBSERVED_START
        return BASELINE_YEAR

    dn_exp, dn_hw, dn_cov = [], [], []
    for lab in loc["Series"]:
        if lab == "2025 candidate pool (null)":
            dn_exp.append(np.nan); dn_hw.append(np.nan); dn_cov.append(np.nan)
            continue
        y0 = start_year(lab)
        e, h, c = distance_matched_share(series[lab], d_start[y0],
                                         base & ~urb[y0], reserve)
        dn_exp.append(e); dn_hw.append(h); dn_cov.append(c)
    loc["reserve_distance_null"] = dn_exp
    loc["reserve_distance_null_95_pp"] = dn_hw
    loc["reserve_vs_distance_null_pp"] = (loc["inside_reserve"]
                                          - loc["reserve_distance_null"]).round(2)
    loc["distance_null_coverage_pct"] = dn_cov
    del d_start
    out(loc.to_string(index=False))

    # ---- 4.4 Table 12.2: reserve capacity and sufficiency -------------------
    section("TABLE 12.2 - RESERVE CAPACITY AND SUFFICIENCY")
    scen_path = args.scenario_tables / "scenario_results.csv"
    scen = pd.read_csv(scen_path) if scen_path.exists() else pd.DataFrame()
    reserve_ha = area_ha(usable_reserve, cell_ha)
    observed_pace = area_ha(obs, cell_ha) / (BASELINE_YEAR - OBSERVED_START)
    cap = []
    for _, r in scen.iterrows():
        dem = r.demand_cells * cell_ha
        cap.append(dict(Scenario=STRATEGY_LABEL.get(r.scenario, r.scenario),
                        Mode=r["mode"], demand_ha=round(dem, 1),
                        reserve_capacity_ha=reserve_ha,
                        demand_share_of_reserve_pct=round(100 * dem / reserve_ha, 1),
                        residual_reserve_ha=round(reserve_ha - dem, 1),
                        sufficient="Yes" if dem <= reserve_ha else "No",
                        unmet_demand_ha=r.unmet_demand_ha))
    alloc_path = FORECAST_TABLES / "Table10_2_period_allocation.csv"
    demand_2040 = {}
    if alloc_path.exists():
        alloc = pd.read_csv(alloc_path)
        label_to_key = {"Markov rate": "markov", "Population-driven": "population",
                        "Low demand bound": "econ_low", "High demand bound": "econ_high"}
        for lab, g in alloc.groupby("Demand mode"):
            k = label_to_key.get(lab)
            if k:
                demand_2040[k] = round(float(g["Demand (cells)"].sum()) * cell_ha, 1)
        for k in ("econ_low", "econ_high"):
            if k in demand_2040:
                dem = demand_2040[k]
                cap.append(dict(Scenario="BAU", Mode=NARRATIVES[k], demand_ha=dem,
                                reserve_capacity_ha=reserve_ha,
                                demand_share_of_reserve_pct=round(100 * dem / reserve_ha, 1),
                                residual_reserve_ha=round(reserve_ha - dem, 1),
                                sufficient="Yes" if dem <= reserve_ha else "No",
                                unmet_demand_ha=0.0))
    capacity = pd.DataFrame(cap)
    exhaustion = reserve_ha / observed_pace if observed_pace > 0 else np.nan
    out(f"  Usable reserve capacity : {reserve_ha:,.1f} ha")
    out(f"  Observed pace 2020-2025 : {observed_pace:,.1f} ha/yr -> illustrative "
        f"exhaustion in {exhaustion:,.0f} years")
    out(capacity.to_string(index=False))

    # ---- 4.5 Tables 12.3 and 12.4: soil sub-class, hazards, services --------
    section("TABLES 12.3-12.4 - SOIL SUB-CLASS, HAZARDS AND SERVICES")
    w500 = d_water <= SERVICE_BUFFER_M
    s500 = d_sewer <= SERVICE_BUFFER_M
    sub_rows, haz_rows = [], []
    for lab, m in series.items():
        r = {"Series": lab, "Cells": int(m.sum()), "Area (ha)": area_ha(m, cell_ha)}
        for c, nm in names.items():
            r[f"{nm} (%)"] = pct(m, subr == c)
        r["Urban soil, consolidated + non-consolidated (%)"] = pct(m, urban_soil)
        r["Urban soil + reserve (%)"] = pct(m, urban_soil | (subr == 4))
        r["Outside urban soil and reserve (%)"] = pct(m, ~(urban_soil | (subr == 4)))
        sub_rows.append(r)
        h = {"Series": lab, "Area (ha)": area_ha(m, cell_ha),
             "Above 100 m (ha)": area_ha(m & (elev > CEILING_M), cell_ha),
             "Above 100 m (%)": pct(m, elev > CEILING_M),
             "Slope > 30% (ha)": area_ha(m & (slope > SLOPE_30PCT_DEG), cell_ha),
             "Slope > 30% (%)": pct(m, slope > SLOPE_30PCT_DEG),
             "Flood class 1 (ha)": area_ha(m & (flood == FLOOD_CLASS_HIGH), cell_ha),
             "Flood class 1 (%)": pct(m, flood == FLOOD_CLASS_HIGH),
             "Flood not assessed, class 4 (%)": pct(m, flood == FLOOD_CLASS_NOT_ASSESSED),
             "Within 500 m of water network (%)": pct(m, w500),
             "Within 500 m of sewerage network (%)": pct(m, s500),
             "Beyond 500 m of both networks (%)": pct(m, ~(w500 | s500))}
        for b in PROTECTED_BUFFERS_M:
            h[f"Within {b:.0f} m of protected areas (%)"] = pct(m, d_prot <= b)
        h["In the restriction masks (%)"] = pct(m, restricted)
        haz_rows.append(h)
    sub_tab, haz_tab = pd.DataFrame(sub_rows), pd.DataFrame(haz_rows)
    out(sub_tab[["Series", "Urban soil, consolidated + non-consolidated (%)",
                 "Rural, expansion reserve (%)", "Outside urban soil and reserve (%)"]]
        .to_string(index=False))

    # ---- 4.6 Tables 12.5 and 12.6: reserve by PIT and by specific use -------
    section("TABLES 12.5-12.6 - RESERVE BY PIT AND BY SPECIFIC USE")

    def gp_ha(key, m):
        return area_ha(m & (gp[key] > 0), cell_ha) if key in gp else np.nan

    pit_rows = []
    for i, p in enumerate(pits, start=1):
        m = pitr == i
        u = m & pool
        pit_rows.append({
            "PIT (Art. 39-40)": p, "Mapped (ha)": area_ha(m, cell_ha),
            "Urban in 2025 (ha)": area_ha(m & urb[BASELINE_YEAR], cell_ha),
            "In restriction masks (ha)": area_ha(m & restricted, cell_ha),
            "Usable in 2025 (ha)": area_ha(u, cell_ha),
            "Usable, flood class 1 (ha)": area_ha(u & (flood == FLOOD_CLASS_HIGH), cell_ha),
            "Mean distance to 2025 urban edge (m)":
                round(float(d_edge[u].mean()), 0) if u.any() else np.nan,
            "Usable within 500 m of the edge (%)": pct(u, d_edge <= 500),
            "Usable within 500 m of water network (%)": pct(u, w500),
            "Usable within 500 m of sewerage network (%)": pct(u, s500),
            "Observed growth 2020-2025 (ha)": area_ha(m & obs, cell_ha),
            "BAU, Markov, to 2040 (ha)": gp_ha(("BAU", "markov"), m),
            "Compact guided, Markov (ha)": gp_ha(("COMPACT_GUIDED", "markov"), m),
            "Compact strict, Markov (ha)": gp_ha(("COMPACT_STRICT", "markov"), m)})
    pit_tab = pd.DataFrame(pit_rows)
    use_rows = []
    for i, u_ in enumerate(usos, start=1):
        m = usor == i
        use_rows.append({
            "Specific use (VISOR layer)": u_, "Mapped (ha)": area_ha(m, cell_ha),
            "Usable in 2025 (ha)": area_ha(m & pool, cell_ha),
            "Usable, flood class 1 (ha)": area_ha(m & pool & (flood == FLOOD_CLASS_HIGH), cell_ha),
            "Compact strict, Markov (ha)": gp_ha(("COMPACT_STRICT", "markov"), m),
            "Compact guided, Markov (ha)": gp_ha(("COMPACT_GUIDED", "markov"), m),
            "BAU, Markov (ha)": gp_ha(("BAU", "markov"), m)})
    use_tab = pd.DataFrame(use_rows)
    out(pit_tab[["PIT (Art. 39-40)", "Usable in 2025 (ha)",
                 "Mean distance to 2025 urban edge (m)"]].to_string(index=False))

    # ---- 4.7 Table 12.7: land stock by sub-class -----------------------------
    section("TABLE 12.7 - LAND STOCK BY SOIL SUB-CLASS")
    unsuitable = (flood == FLOOD_CLASS_HIGH) | (elev > CEILING_M) | (slope > SLOPE_30PCT_DEG)
    stock_rows = []
    for c, nm in names.items():
        if c == 0:
            continue
        m = subr == c
        mp = m & pool
        stock_rows.append({
            "Sub-class": nm, "Mapped on the model grid (ha)": area_ha(m, cell_ha),
            "Urban in 2025 (ha)": area_ha(m & urb[BASELINE_YEAR], cell_ha),
            "Not urban in 2025 (ha)": area_ha(m & ~urb[BASELINE_YEAR], cell_ha),
            "In the candidate pool (ha)": area_ha(mp, cell_ha),
            "Pool, flood class 1 (ha)": area_ha(mp & (flood == FLOOD_CLASS_HIGH), cell_ha),
            "Pool, above 100 m (ha)": area_ha(mp & (elev > CEILING_M), cell_ha),
            "Pool, slope > 30% (ha)": area_ha(mp & (slope > SLOPE_30PCT_DEG), cell_ha),
            "Pool net of flood 1, > 100 m and > 30% slope (ha)": area_ha(mp & ~unsuitable, cell_ha),
            "Pool, mean distance to the 2025 urban edge (m)":
                round(float(d_edge[mp].mean()), 0) if mp.any() else np.nan,
            "Pool within 500 m of water network (%)": pct(mp, w500),
            "Pool within 500 m of sewerage network (%)": pct(mp, s500)})
    stock = pd.DataFrame(stock_rows)
    out(stock[["Sub-class", "In the candidate pool (ha)",
               "Pool net of flood 1, > 100 m and > 30% slope (ha)"]].to_string(index=False))

    # ---- 4.8 Table 12.8: zones, parishes and direction -----------------------
    section("TABLE 12.8 - REPORTING ZONES, PARISHES AND DIRECTION")
    key = {"Observed 2010-2020": obs10, "Observed 2020-2025": obs}
    for s in STRATEGIES:
        if (s, "markov") in gp:
            key[f"{STRATEGY_LABEL[s]}, Markov"] = gp[(s, "markov")] > 0
    if ("BAU", "population") in gp:
        key["BAU, population"] = gp[("BAU", "population")] > 0
    key |= {"Candidate pool": pool, "Pool, urban soil": pool & urban_soil,
            "Usable reserve": usable_reserve}
    zones = sorted(par.DPA_DESPAR.str.strip().unique())
    zoner = np.zeros(shape, dtype="uint8")
    for pid, z in enumerate(par.DPA_DESPAR, start=1):
        zoner[parr == pid] = zones.index(z.strip()) + 1
    unit_rows = []
    for zi, z in enumerate(zones, start=1):
        unit_rows.append({"Unit": "Zone: " + z.title()} |
                         {k: pct(v, zoner == zi) for k, v in key.items()})
    for i, lab in enumerate(par.lab, start=1):
        unit_rows.append({"Unit": "Parish: " + lab} |
                         {k: pct(v, parr == i) for k, v in key.items()})
    unit_rows.append({"Unit": "Outside every parish polygon"} |
                     {k: pct(v, parr == 0) for k, v in key.items()})
    near = km <= SECTOR_RADIUS_KM
    for i, lab in enumerate(["N", "NE", "E", "SE", "S", "SW", "W", "NW"]):
        unit_rows.append({"Unit": f"Sector {lab} (within {SECTOR_RADIUS_KM:.0f} km of the historic centre)"} |
                         {k: pct(v & near, sector == i) for k, v in key.items()})
    unit_rows.append({"Unit": f"Mean distance from the historic centre, cells within "
                              f"{SECTOR_RADIUS_KM:.0f} km (km)"} |
                     {k: round(float(km[v & near].mean()), 1) if (v & near).any() else np.nan
                      for k, v in key.items()})
    units = pd.DataFrame(unit_rows)
    units = units[units.drop(columns="Unit").fillna(0).sum(axis=1) > 0]

    # ---- 4.9 Table 12.9: land consumption against population growth ---------
    section("TABLE 12.9 - LAND CONSUMPTION AGAINST POPULATION GROWTH")
    pop = dict(POPULATION_FALLBACK)
    par_path = args.scenario_tables / "run_parameters.json"
    if par_path.exists():
        pop.update({int(k): int(v) for k, v in
                    json.loads(par_path.read_text())["population_totals"].items()})
        out(f"  Population series read from {par_path.name}")
    a = {HISTORIC_START: area_ha(urb[HISTORIC_START], cell_ha),
         BASELINE_YEAR: area_ha(urb[BASELINE_YEAR], cell_ha)}
    cons = [dict(Series="Observed", Period=f"{HISTORIC_START}-{BASELINE_YEAR}",
                 Years=BASELINE_YEAR - HISTORIC_START,
                 area_start_ha=a[HISTORIC_START], area_end_ha=a[BASELINE_YEAR],
                 pop_start=pop[HISTORIC_START], pop_end=pop[BASELINE_YEAR],
                 **land_consumption(a[HISTORIC_START], a[BASELINE_YEAR],
                                    pop[HISTORIC_START], pop[BASELINE_YEAR],
                                    BASELINE_YEAR - HISTORIC_START))]
    traj = [dict(Series="Observed", Year=y, area_ha=a[y],
                 m2_per_resident=round(a[y] * 10_000 / pop[y], 1))
            for y in (HISTORIC_START, BASELINE_YEAR)]
    # narratives, period by period, from the Substep 10 maps
    for k, lab in NARRATIVES.items():
        areas = {BASELINE_YEAR: a[BASELINE_YEAR]}
        for yr in HORIZONS:
            p = args.forecast / f"sim_{k}_{yr}.tif"
            if p.exists():
                areas[yr] = area_ha(read_clean(p, as_int=True)[0] == 1, cell_ha)
        if len(areas) < len(HORIZONS) + 1:
            out(f"  !  {lab}: forecast maps incomplete - skipped")
            continue
        traj.append(dict(Series=lab, Year=BASELINE_YEAR, area_ha=a[BASELINE_YEAR],
                         m2_per_resident=round(a[BASELINE_YEAR] * 10_000 / pop[BASELINE_YEAR], 1)))
        steps = list(zip([BASELINE_YEAR] + HORIZONS[:-1], HORIZONS)) + [(BASELINE_YEAR, TARGET_YEAR)]
        for y1, y2 in steps:
            cons.append(dict(Series=lab, Period=f"{y1}-{y2}", Years=y2 - y1,
                             area_start_ha=areas[y1], area_end_ha=areas[y2],
                             pop_start=pop[y1], pop_end=pop[y2],
                             **land_consumption(areas[y1], areas[y2], pop[y1], pop[y2], y2 - y1)))
        for yr in HORIZONS:
            traj.append(dict(Series=lab, Year=yr, area_ha=areas[yr],
                             m2_per_resident=round(areas[yr] * 10_000 / pop[yr], 1)))
    # strategies, whole horizon (Markov mode equals BAU by construction)
    for (s, m), g in gp.items():
        a2 = round(a[BASELINE_YEAR] + float((g > 0).sum()) * cell_ha, 1)
        mlab = "Markov" if m == "markov" else "population"
        cons.append(dict(Series=f"{STRATEGY_LABEL[s]}, {mlab} demand",
                         Period=f"{BASELINE_YEAR}-{TARGET_YEAR}",
                         Years=TARGET_YEAR - BASELINE_YEAR,
                         area_start_ha=a[BASELINE_YEAR], area_end_ha=a2,
                         pop_start=pop[BASELINE_YEAR], pop_end=pop[TARGET_YEAR],
                         **land_consumption(a[BASELINE_YEAR], a2, pop[BASELINE_YEAR],
                                            pop[TARGET_YEAR], TARGET_YEAR - BASELINE_YEAR)))
    consumption = pd.DataFrame(cons)
    trajectory = pd.DataFrame(traj)
    out(consumption[["Series", "Period", "land_rate_ln_pct", "pop_rate_ln_pct",
                     "lcrpgr_log", "m2_per_resident_end",
                     "m2_per_additional_resident"]].to_string(index=False))

    # ---- 4.10 export -----------------------------------------------------------
    section("EXPORT - TABLES, FIGURES AND REPORT")
    loc_out = loc.rename(columns={
        "cells": "Cells", "area_ha": "Area (ha)", "inside_reserve": "Inside reserve (%)",
        "flood_high": "Flood class 1 (%)", "flood_high_medium": "Flood class 1 or 2 (%)",
        "inside_reserve_excess_pp": "Reserve, difference from null (pp)",
        "flood_high_excess_pp": "Flood 1, difference from null (pp)",
        "flood_high_medium_excess_pp": "Flood 1 or 2, difference from null (pp)",
        "reserve_distance_null": "Reserve, distance-matched null (%)",
        "reserve_distance_null_95_pp": "Distance-matched null, 95% half-width (pp)",
        "reserve_vs_distance_null_pp": "Reserve, difference from distance-matched null (pp)",
        "distance_null_coverage_pct": "Growth covered by the distance null (%)"})
    cap_out = capacity.rename(columns={
        "demand_ha": "Requested demand (ha)", "reserve_capacity_ha": "Usable reserve (ha)",
        "demand_share_of_reserve_pct": "Demand as share of reserve (%)",
        "residual_reserve_ha": "Reserve remaining (ha)", "sufficient": "Reserve sufficient",
        "unmet_demand_ha": "Unmet demand (ha)"})
    cons_out = consumption.rename(columns={
        "area_start_ha": "Urban area, start (ha)", "area_end_ha": "Urban area, end (ha)",
        "pop_start": "Population, start", "pop_end": "Population, end",
        "land_rate_ln_pct": "Land consumption rate (%/yr)",
        "pop_rate_ln_pct": "Population growth rate (%/yr)",
        "lcrpgr_log": "Ratio, logarithmic", "lcrpgr_sdg": "Ratio, SDG metadata form",
        "lcrpgr_cagr": "Ratio, CAGR form",
        "m2_per_resident_start": "Urban land per resident, start (m2)",
        "m2_per_resident_end": "Urban land per resident, end (m2)",
        "m2_per_additional_resident": "Land per additional resident (m2)"})
    tables = [
        ("Table12_1_location_against_null", "Location of new urban land against the "
         "2025 candidate-pool null.", loc_out),
        ("Table12_2_reserve_capacity", "Requested demand to 2040 against usable "
         "reserve capacity.", cap_out),
        ("Table12_3_growth_by_soil_subclass", "Urban growth by PUGS soil sub-class.",
         sub_tab),
        ("Table12_4_hazards_and_services", "Exposure of urban growth to regulated "
         "hazards and proximity to services.", haz_tab),
        ("Table12_5_reserve_by_PIT", "Rural expansion reserve by territorial "
         "intervention polygon (PIT, Arts. 39-40).", pit_tab),
        ("Table12_6_reserve_by_specific_use", "Rural expansion reserve by specific use.",
         use_tab),
        ("Table12_7_land_stock", "Land stock by PUGS soil sub-class in 2025, gross and "
         "net of regulated hazards.", stock),
        ("Table12_8_zones_parishes_direction", "Share of each series by reporting "
         "zone, parish and compass sector (%).", units),
        ("Table12_9_land_consumption", "Land consumption against population growth, "
         "observed and projected, in the three published forms of the ratio.", cons_out),
    ]
    for stem, _, df in tables:
        df.to_csv(T / f"{stem}.csv", index=False)
    trajectory.to_csv(T / "Table12_9b_urban_land_per_resident.csv", index=False)
    with pd.ExcelWriter(T / "Plan_assessment_Tables.xlsx", engine="openpyxl") as xw:
        for stem, _, df in tables:
            df.to_excel(xw, sheet_name=stem.split("_", 1)[1][:31], index=False)
        trajectory.to_excel(xw, sheet_name="9b_land_per_resident", index=False)
    write_docx(T / "Plan_assessment_Tables.docx",
               [(f"Table {stem[5:].split('_')[0].replace('12', '12.', 1)}. {cap}", df)
                for stem, cap, df in tables], landscape=True, font_pt=8)
    out(f"  Saved tables -> {T}")

    figs = fig_location_against_null(loc, F)
    figs += fig_soil_subclass(sub_tab, F, names)
    figs += fig_reserve_by_pit(pit_tab, F)
    figs += fig_land_stock(stock, demand_2040, F)
    figs += fig_land_consumption_ratio(consumption, F)
    figs += fig_land_per_resident(trajectory, F)
    out(f"  Saved figures -> {', '.join(figs)}")

    lines = ["SUBSTEP 12 - QUANTIFICATION OF URBAN GROWTH AND PLAN ASSESSMENT", "=" * 70,
             f"Run: {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Baseline {BASELINE_YEAR}, horizon {TARGET_YEAR}, cell {cell_ha:.2f} ha", "",
             "REFERENCE QUANTITIES", "-" * 70,
             f"  {BASELINE_YEAR} urban area          : {a[BASELINE_YEAR]:,.1f} ha",
             f"  {BASELINE_YEAR} candidate pool      : {area_ha(pool, cell_ha):,.1f} ha",
             f"  Usable reserve capacity    : {reserve_ha:,.1f} ha "
             f"({100 * reserve_ha / area_ha(pool, cell_ha):.1f}% of the pool)",
             f"  Observed pace 2020-2025    : {observed_pace:,.1f} ha/yr",
             f"  Illustrative exhaustion    : {exhaustion:,.0f} years at that pace", "",
             "READING RULES", "-" * 70,
             "  * Distance to planned expansion and the reserve indicator are model",
             "    predictors: the reserve shares of simulated growth describe the",
             "    model's allocation, not independent evidence. Flood",
             "    susceptibility is not a predictor.",
             "  * Distance-matched null: the reserve share expected if growth took",
             "    reserve and non-reserve pool cells in proportion to their",
             "    availability at each distance from the start-of-period edge.",
             "    Its 95% half-width assumes independent cells and is optimistic",
             "    under spatial autocorrelation; read it as indicative.",
             "  * The restriction masks remove rural production and protection land",
             "    from the candidate pool, so simulated growth outside urban soil",
             "    and the reserve is zero by construction.",
             "  * In Markov mode every strategy has BAU's demand, so its land",
             "    consumption ratio equals BAU's by construction.",
             "  * A ratio above 1 means urban land grows faster than population and",
             "    urban land per resident rises.", ""]
    for stem, cap, df in tables:
        lines += [cap.upper(), "-" * 70] + df.to_string(index=False).splitlines() + [""]
    (Rp / "plan_assessment_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (Rp / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    out(f"  Saved report -> {Rp}")
    separator()
    out("  SUBSTEP 12 COMPLETE.")
    separator()


if __name__ == "__main__":
    main()
