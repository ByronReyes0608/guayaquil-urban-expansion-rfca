"""
=============================================================================
SUBSTEP 10 - URBAN EXPANSION PROJECTIONS TO 2030, 2035 AND 2040
Projection to the planning horizons under three demand narratives
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador
Author: Byron Francisco Reyes Barzola - Hanyang University
=============================================================================
PURPOSE
  Projects Guayaquil's urban extent to 2030, 2035 and 2040 from the observed
  BASELINE_YEAR extent, using the same annual simulation loop that Substep 9
  validated. Horizons cascade: 2030 becomes the starting state for 2035, and
  2035 for 2040, so land consumed early is unavailable later.

  The simulation engine is IMPORTED from s9_CA_markov_calibration rather
  than re-implemented here. That is deliberate: the forecast must run the very
  loop whose accuracy was measured, with no architecture gap between what was
  validated and what is deployed.

EXECUTION ORDER
      conda activate thesis_geospatial
      python s7_driver_screening.py
      python s8_RF_transition_potential.py
      python s9_CA_markov_calibration.py
      python s10_forecast.py                 # this script
  s9_CA_markov_calibration.py must sit in the SAME folder as this script.
  Optional switches: --input / --norm / --model / --output

INPUT DATASETS
  Results/S08_Transition_potential/Model/rf_model.joblib   fitted model
  Results/S07_Driver_screening/Normalization/Rasters/      normalized drivers
  Data/Processed_Raster/binary_urban_<year>.tif            baseline + calibration
  Data/Processed_Raster/Population_<year>.tif              raw predictor
  population_totals.csv (via thesis_config)               INEC population series

OUTPUTS   Results/S10_Forecast/
      Rasters/  sim_<mode>_<year>.tif          cumulative urban extent
                growth_<mode>_<y0>_<y1>.tif    new growth in that period
                growth_phases_<mode>.tif       1/2/3 by horizon
      Tables/   demand parameters, per-period allocation, final areas
                (.xlsx + academic .docx + .csv)
      Figures/  demand-mode comparison, growth-phase maps, difference map
      Report/   text report + run log

THREE DEMAND NARRATIVES - one allocation, three answers to "how much"
  markov       the observed recent conversion rate continues.
  population   land-per-capita from the recent window applied to the INEC
               population projection.
  demand bounds  the Markov demand SCALED by an assumed VAB growth path, giving
               a low and a high demand bound (keys econ_low, econ_high). They
               are bounds on the quantity, not an economic model: no land-VAB
               relationship is estimated.

WHY THE DEMAND BOUNDS ARE A MULTIPLIER, NOT A SEPARATE CALCULATION
  Cantonal VAB is one value per year, so it can never place growth on the map -
  it can only say how much. Multiplying cells-per-dVAB by a compounding VAB
  projection also fails: nominal VAB more than doubles by 2040 at recent rates,
  which yields two to six times the Markov demand and swamps every other line.
  Instead the Markov demand is scaled by the cumulative dVAB a given CAGR
  implies, relative to the CAGR observed over the calibration window:

      multiplier(g) = [(1+g)^T - 1] / [(1+g_ref)^T - 1]

  The Markov estimate stays central and VAB only sets the WIDTH of the band.
  This is the same shape as cpp_multiplier in the scenario script - a
  multiplier on demand rather than a competing calculation.

DATA CAVEATS CARRIED FORWARD  (see the report this script writes)
  * All VAB figures are NOMINAL (BCE valores corrientes). VAB_REFERENCE_CAGR
    is the growth observed over 2020-2024(p), the most recent cantonal VAB
    published; it sets the width of the demand-bound band, not an elasticity.
  * POPULATION_TOTALS values marked DERIVED are interpolated or extrapolated
    from the official INEC series, not official figures themselves.
  * Nighttime lights and population are held at their baseline rasters for all
    horizons, because no future observations exist.

SOFTWARE
  Conda environment thesis_geospatial (environment.yml): Python 3.14
  with numpy, scipy, pandas, scikit-learn, joblib, rasterio, matplotlib,
  openpyxl and python-docx. The engine, loaders and export helpers come from
  s9_CA_markov_calibration.py, and the folders from thesis_config.py.

REPRODUCIBILITY
  Every path, horizon, population total and demand-bound assumption is a named
  constant in the CONFIGURATION section. The allocation is deterministic, so
  the forecast is exactly reproducible given the Substep 8 model.
=============================================================================
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

# The engine lives in the Substep 9 module next to this file. Python normally
# puts a script's own folder first on sys.path, but IDE launchers and wrapper
# shells do not always leave that intact, so it is inserted explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from thesis_config import load_population_totals, extrapolate_population
from s9_CA_markov_calibration import (
    # simulation engine - imported, never re-implemented
    simulate_period,
    # data loading and masks
    read_clean, find_raw, base_candidate_static, load_static,
    # demand calibration
    markov_annual_rate, cells_per_person,
    # configuration shared with the validated run
    URBAN_BASELINE_PREFIX, NEIGHBORHOOD_SIZE, NBR_BASE,
    POPULATION_BY_BASELINE, NIGHTLIGHT_BY_BASELINE,
    RASTER_DIR, NORM_DIR, MODEL_PATH, results_dir,
    # logging, styling and export helpers
    out, separator, section, save_fig, write_docx, LOG_LINES,
    plt, GRID,
)

# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================

OUTPUT_ROOT = results_dir(10)       # Results/S10_Forecast

BASELINE_YEAR = 2025                 # observed extent the forecast starts from
HORIZONS      = [2030, 2035, 2040]   # cascading planning horizons
MARKOV_CALIB  = (2020, 2025)         # recent rate - captures current momentum

# Land-per-capita window: 2010-2025, the longest window with an urban raster at
# both ends. The INEC series now gives every year, so the sensitivity analysis
# also tests 2015-2025 and 2020-2025 (factor B2).
POP_CALIB     = (2010, 2025)

# --- Population for the DEMAND side only -----------------------------------
# INEC Revision 2024 estimates and projections for every year 2010-2035, read
# from population_totals.csv (one file shared by every script). Census counts
# are not mixed in. The spatial RF predictor uses the municipal GIS raster
# (Population_2022); these totals only set QUANTITY. 2040 is extrapolated by
# derive_population_totals() with the 2030->2035 ratio (3,336,296).
POPULATION_TOTALS = load_population_totals()
DERIVED_POPULATION_YEARS = []        # filled in by derive_population_totals()

# --- Demand bounds (Markov demand scaled by cantonal VAB paths, BCE valores
# corrientes). Bounds on the quantity, not an economic model. -----------------
# The reference window ends in 2024 because that is the most recent cantonal
# VAB the Banco Central publishes: the definitive Cuentas Nacionales Anuales
# Regionales cover 2018-2023 and the provisional series extends only to 2024(p).
# The rate below is NOMINAL (valores corrientes). The reference makes the
# central case reduce to the Markov demand exactly.
VAB_REFERENCE_WINDOW = (2020, 2024)
VAB_REFERENCE_CAGR = 0.0506          # nominal VAB CAGR observed 2020-2024(p)
VAB_BAND = {
    "econ_low":  0.030,              # prolonged slowdown
    "econ_high": 0.070,              # sustained recovery
}

# Every demand mode the forecast runs, with its plotting colour. Declared once
# so the loops, the figures and the report cannot drift apart.
DEMAND_MODES = {
    "markov":     "#16365c",
    "population": "#2e7d4f",
    "econ_low":   "#8a6212",
    "econ_high":  "#8a3b2e",
}
MODE_LABELS = {"markov": "Markov rate", "population": "Population-driven",
               "econ_low": "Low demand bound", "econ_high": "High demand bound"}

SIM_NODATA = 255
PHASE_COLORS = ["#fde047", "#f97316", "#dc2626"]   # one per cascading horizon


# =============================================================================
# SECTION 2 - DEMAND CALIBRATION (forecast-specific)
# =============================================================================

def derive_population_totals():
    """Fill in the population totals the official series does not publish.

    BASELINE_YEAR is interpolated geometrically between the two official
    values that bracket it; the final horizon is a geometric continuation of
    the last published five-year ratio. Both are recorded in
    DERIVED_POPULATION_YEARS and flagged in the report, so no derived figure is
    ever mistaken for an official one.
    """
    if BASELINE_YEAR not in POPULATION_TOTALS:
        lower = max(y for y in POPULATION_TOTALS if y < BASELINE_YEAR)
        upper = min(y for y in POPULATION_TOTALS if y > BASELINE_YEAR)
        span = upper - lower
        ratio = (POPULATION_TOTALS[upper] / POPULATION_TOTALS[lower]) ** (1 / span)
        POPULATION_TOTALS[BASELINE_YEAR] = int(round(
            POPULATION_TOTALS[lower] * ratio ** (BASELINE_YEAR - lower)))
        DERIVED_POPULATION_YEARS.append(BASELINE_YEAR)
        out(f"  Population {BASELINE_YEAR} interpolated between {lower} and "
            f"{upper}: {POPULATION_TOTALS[BASELINE_YEAR]:,} (DERIVED)")

    for year in HORIZONS:
        if year in POPULATION_TOTALS:
            continue
        last = max(POPULATION_TOTALS)
        extrapolate_population(POPULATION_TOTALS, year)
        DERIVED_POPULATION_YEARS.append(year)
        out(f"  Population {year} extrapolated from the {last - 5}-{last} ratio: "
            f"{POPULATION_TOTALS[year]:,} (DERIVED)")


def vab_demand_multiplier(cagr, years, reference=VAB_REFERENCE_CAGR):
    """Scale factor applied to the Markov demand for an assumed VAB path."""
    ref = (1.0 + reference) ** years - 1.0
    return ((1.0 + cagr) ** years - 1.0) / ref


def period_demand(mode, n_years, horizon_year, candidate_now, annual_rate, cpp,
                  y0, y1):
    """Cells to allocate in one cascading period, under one demand narrative."""
    if mode == "markov":
        # Observed transition rate applied to the pool left after earlier
        # horizons consumed land.
        proj_p = 1.0 - (1.0 - annual_rate) ** n_years
        return int(round(proj_p * candidate_now))
    if mode == "population":
        # Land-per-capita times the projected head-count increase.
        dpop = POPULATION_TOTALS[y1] - POPULATION_TOTALS[y0]
        return int(round(dpop * cpp))
    # Demand bounds: the Markov quantity scaled by the VAB path. The horizon
    # length is measured from the forecast baseline, not from the start of this
    # period, so the multiplier compounds consistently as horizons cascade.
    proj_p = 1.0 - (1.0 - annual_rate) ** n_years
    mult = vab_demand_multiplier(VAB_BAND[mode], horizon_year - BASELINE_YEAR)
    return int(round(proj_p * candidate_now * mult))


# =============================================================================
# SECTION 3 - FIGURES
# =============================================================================

def fig_demand_comparison(results, cell_ha, base):
    years = [BASELINE_YEAR] + HORIZONS
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for mode, color in DEMAND_MODES.items():
        vals = [results[mode][y] * cell_ha / 100.0 for y in years]   # km2
        ax.plot(years, vals, "o-", color=color, lw=2, ms=5, label=MODE_LABELS[mode])
        ax.annotate(f"{vals[-1]:,.0f}", (years[-1], vals[-1]),
                    textcoords="offset points", xytext=(6, 0), fontsize=8.5,
                    color=color, va="center")
    ax.set_xlabel("Year"); ax.set_ylabel("Urban area (km2)")
    ax.set_xticks(years)
    ax.set_title("Projected urban extent under four demand narratives", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return save_fig(fig, base)


def fig_growth_phases(growth_phase, baseline_urban, mode, base):
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.imshow(np.where(baseline_urban, 1, np.nan), cmap=ListedColormap(["#c9ccd1"]),
              vmin=0, vmax=1, interpolation="nearest")
    disp = np.where(growth_phase > 0, growth_phase, np.nan)
    ax.imshow(disp, cmap=ListedColormap(PHASE_COLORS), vmin=1, vmax=len(HORIZONS),
              interpolation="nearest")
    ax.set_title(f"New-growth phases - {MODE_LABELS[mode]} demand", loc="left",
                 fontsize=11.5)
    ax.axis("off")
    periods = list(zip([BASELINE_YEAR] + HORIZONS[:-1], HORIZONS))
    handles = [Patch(facecolor="#c9ccd1", label=f"Urban {BASELINE_YEAR}")]
    handles += [Patch(facecolor=PHASE_COLORS[i], label=f"{y0}-{y1}")
                for i, (y0, y1) in enumerate(periods)]
    ax.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
              fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    return save_fig(fig, base)


def fig_difference_map(rasters_dir, final_year, base):
    """Where the population and Markov narratives disagree at the final horizon."""
    with rasterio.open(rasters_dir / f"sim_population_{final_year}.tif") as s:
        pop_map = s.read(1)
    with rasterio.open(rasters_dir / f"sim_markov_{final_year}.tif") as s:
        mar_map = s.read(1)
    diff = np.zeros(pop_map.shape, dtype=np.int32)
    diff[(pop_map == 1) & (mar_map == 0)] = 1
    diff[(mar_map == 1) & (pop_map == 0)] = 2
    disp = np.where(diff > 0, diff, np.nan)
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.imshow(disp, cmap=ListedColormap([DEMAND_MODES["population"],
                                         DEMAND_MODES["markov"]]),
              vmin=1, vmax=2, interpolation="nearest")
    ax.set_title(f"Where the demand narratives disagree, {final_year}", loc="left",
                 fontsize=11.5)
    ax.axis("off")
    ax.legend(handles=[
        Patch(facecolor=DEMAND_MODES["population"],
              label=f"Population only ({int((diff == 1).sum()):,} cells)"),
        Patch(facecolor=DEMAND_MODES["markov"],
              label=f"Markov only ({int((diff == 2).sum()):,} cells)")],
        loc="lower center", ncol=2, frameon=False, fontsize=9,
        bbox_to_anchor=(0.5, -0.04))
    return save_fig(fig, base)


# =============================================================================
# SECTION 4 - ENTRY POINT
# =============================================================================

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Substep 10 - forecast urban expansion to the planning "
                    "horizons under four demand narratives.")
    ap.add_argument("--input", type=Path, default=RASTER_DIR)
    ap.add_argument("--norm", type=Path, default=NORM_DIR)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args()

    separator("*")
    out("  SUBSTEP 10 - URBAN EXPANSION PROJECTIONS TO 2030, 2035 AND 2040")
    out(f"  Baseline {BASELINE_YEAR} -> horizons {HORIZONS}")
    separator("*")

    if not args.model.exists():
        sys.exit(f"  X  Trained model not found: {args.model}\n"
                 f"      Run s8_RF_transition_potential.py first.")
    Rr, T, F, Rp = (args.output / d for d in ("Rasters", "Tables", "Figures", "Report"))
    for d in (Rr, T, F, Rp):
        d.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(args.model)
    rf, train_feats = bundle["model"], bundle["features"]

    # ---- static inputs ----------------------------------------------------
    section("LOAD STATIC INPUTS")
    (static_feats, static_stack, night_layer, pop_layer,
     ref_profile, valid, pixel_res) = load_static(BASELINE_YEAR, args.input, args.norm)
    base_cand = base_candidate_static(valid, args.input)
    cell_ha = (pixel_res ** 2) / 1e4
    out(f"  Pixel size {pixel_res:.0f} m | valid study cells {int(valid.sum()):,}")
    out(f"  Urbanisable (unrestricted) cells: {int(base_cand.sum()):,}")

    # ---- demand calibration ----------------------------------------------
    section("DEMAND CALIBRATION")
    annual_rate, _, _, _ = markov_annual_rate(*MARKOV_CALIB, valid, args.input)
    derive_population_totals()
    cpp, cpp_cells, cpp_dpop = cells_per_person(
        *POP_CALIB, POPULATION_TOTALS, valid, args.input)

    base_raw, _ = read_clean(
        find_raw(f"{URBAN_BASELINE_PREFIX}_{BASELINE_YEAR}", args.input), as_int=True)
    baseline_urban = (base_raw == 1)
    out(f"  Baseline {BASELINE_YEAR} urban cells: {int(baseline_urban.sum()):,} "
        f"({int(baseline_urban.sum()) * cell_ha / 100:,.1f} km2)")

    # ---- run every demand narrative, cascading through the horizons -------
    periods = list(zip([BASELINE_YEAR] + HORIZONS[:-1], HORIZONS))
    results, forecast_log = {}, []

    for mode in DEMAND_MODES:
        section(f"FORECAST - {MODE_LABELS[mode].upper()} DEMAND")
        sim_urban = baseline_urban.copy()
        results[mode] = {BASELINE_YEAR: int(sim_urban.sum())}
        growth_phase = np.zeros(sim_urban.shape, dtype=np.int32)

        for phase_i, (y0, y1) in enumerate(periods, start=1):
            n_years = y1 - y0
            candidate_now = int((base_cand & (~sim_urban)).sum())   # depleting pool
            n_new = period_demand(mode, n_years, y1, candidate_now,
                                  annual_rate, cpp, y0, y1)

            before = sim_urban.copy()
            sim_urban, _ = simulate_period(
                rf, train_feats, static_feats, static_stack,
                night_layer=night_layer, pop_layer=pop_layer,
                base_cand=base_cand, sim_urban=sim_urban,
                n_new=n_new, n_years=n_years, pixel_res=pixel_res, verbose=False)

            new_growth = sim_urban & (~before)
            growth_phase[new_growth] = phase_i
            total, allocated = int(sim_urban.sum()), int(new_growth.sum())
            results[mode][y1] = total
            forecast_log.append({
                "Demand mode": MODE_LABELS[mode], "From": y0, "To": y1,
                "Years": n_years, "Candidate pool": candidate_now,
                "Demand (cells)": n_new, "Allocated (cells)": allocated,
                "Allocated (ha)": round(allocated * cell_ha, 1),
                "Total urban (cells)": total,
                "Total urban (km2)": round(total * cell_ha / 100, 2)})
            out(f"  {y0}->{y1} ({n_years} yr): pool={candidate_now:,} | "
                f"demand={n_new:,} | allocated={allocated:,} | "
                f"total={total:,} ({total * cell_ha / 100:,.1f} km2)")

            prof = ref_profile.copy()
            prof.update(dtype="int32", count=1, nodata=SIM_NODATA, compress="lzw")
            with rasterio.open(Rr / f"sim_{mode}_{y1}.tif", "w", **prof) as dst:
                dst.write(sim_urban.astype(np.int32), 1)
            with rasterio.open(Rr / f"growth_{mode}_{y0}_{y1}.tif", "w", **prof) as dst:
                dst.write(new_growth.astype(np.int32), 1)

        prof = ref_profile.copy()
        prof.update(dtype="int32", count=1, nodata=SIM_NODATA, compress="lzw")
        with rasterio.open(Rr / f"growth_phases_{mode}.tif", "w", **prof) as dst:
            dst.write(growth_phase, 1)
        fig_growth_phases(growth_phase, baseline_urban, mode,
                          F / f"Fig10_2_growth_phases_{mode}")

    # ---- tables -----------------------------------------------------------
    section("EXPORT - TABLES AND FIGURES")
    params_tbl = pd.DataFrame([
        ("Baseline year", BASELINE_YEAR),
        ("Horizons", ", ".join(str(h) for h in HORIZONS)),
        ("Markov calibration window", f"{MARKOV_CALIB[0]}-{MARKOV_CALIB[1]}"),
        ("Annual Markov transition rate", round(annual_rate, 5)),
        ("Land-per-capita window", f"{POP_CALIB[0]}-{POP_CALIB[1]}"),
        ("New cells in that window", f"{cpp_cells:,}"),
        ("Population increase in that window", f"{cpp_dpop:,}"),
        ("Land per capita (cells/person)", round(cpp, 5)),
        ("VAB reference window", f"{VAB_REFERENCE_WINDOW[0]}-{VAB_REFERENCE_WINDOW[1]}(p)"),
        ("VAB reference CAGR (nominal)", VAB_REFERENCE_CAGR),
        ("VAB CAGR, low / high demand bound",
         f"{VAB_BAND['econ_low']} / {VAB_BAND['econ_high']}"),
        ("CA neighbourhood", f"{NEIGHBORHOOD_SIZE}x{NEIGHBORHOOD_SIZE}"),
        ("Neighbourhood base weight", NBR_BASE),
        ("Cell area (ha)", round(cell_ha, 4)),
        ("Derived population years", ", ".join(str(y) for y in DERIVED_POPULATION_YEARS)
         or "none"),
    ], columns=["Parameter", "Value"])

    alloc_tbl = pd.DataFrame(forecast_log)

    summary_rows = []
    for mode in DEMAND_MODES:
        start, end = results[mode][BASELINE_YEAR], results[mode][HORIZONS[-1]]
        added = end - start
        span = HORIZONS[-1] - BASELINE_YEAR
        row = {"Demand mode": MODE_LABELS[mode]}
        for y in [BASELINE_YEAR] + HORIZONS:
            row[f"{y} (km2)"] = round(results[mode][y] * cell_ha / 100, 2)
        row["Total growth (km2)"] = round(added * cell_ha / 100, 2)
        row["Mean annual growth (ha/yr)"] = round(added * cell_ha / span, 1)
        row[f"Growth vs {BASELINE_YEAR} (%)"] = round(100 * added / start, 1)
        # Unbuilt candidate cells left in 2040: the 2025 candidate pool minus the
        # cells allocated by this narrative. (base_cand alone also contains the
        # cells that were already urban in 2025, so subtracting the total urban
        # area from it understated the remaining land.)
        row["Remaining developable (km2)"] = round(
            (int((base_cand & ~baseline_urban).sum()) - added) * cell_ha / 100, 1)
        summary_rows.append(row)
    summary_tbl = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(T / "Forecast_Tables.xlsx", engine="openpyxl") as xw:
        params_tbl.to_excel(xw, sheet_name="Demand_parameters", index=False)
        alloc_tbl.to_excel(xw, sheet_name="Period_allocation", index=False)
        summary_tbl.to_excel(xw, sheet_name="Horizon_summary", index=False)
    params_tbl.to_csv(T / "Table10_1_demand_parameters.csv", index=False)
    alloc_tbl.to_csv(T / "Table10_2_period_allocation.csv", index=False)
    summary_tbl.to_csv(T / "Table10_3_horizon_summary.csv", index=False)
    write_docx(T / "Forecast_Tables.docx", [
        ("Table 10.1. Forecast demand calibration and simulation parameters.", params_tbl),
        ("Table 10.2. Allocation per cascading period and demand narrative.", alloc_tbl),
        ("Table 10.3. Projected urban extent by horizon and demand narrative.", summary_tbl),
    ])
    out(f"  Saved tables -> {T}")

    figs = fig_demand_comparison(results, cell_ha, F / "Fig10_1_demand_comparison")
    figs += fig_difference_map(Rr, HORIZONS[-1], F / "Fig10_3_demand_difference")
    out(f"  Saved figures -> {', '.join(figs)} (+ per-mode growth-phase maps)")

    # ---- report -----------------------------------------------------------
    lines = ["SUBSTEP 10 - URBAN EXPANSION FORECAST - REPORT", "=" * 64,
             f"Run: {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"Baseline year : {BASELINE_YEAR}",
             f"Horizons      : {HORIZONS}", "",
             "Calibration:",
             f"  Markov interval     : {MARKOV_CALIB[0]} -> {MARKOV_CALIB[1]}",
             f"  Annual Markov rate  : {annual_rate:.5f}",
             f"  Land-per-capita     : {cpp:.5f} cells/person "
             f"({POP_CALIB[0]} -> {POP_CALIB[1]})",
             f"  Cell area           : {cell_ha:.4f} ha", "",
             "Projected urban extent (km2):"]
    for mode in DEMAND_MODES:
        vals = " | ".join(f"{y}: {results[mode][y] * cell_ha / 100:,.1f}"
                          for y in [BASELINE_YEAR] + HORIZONS)
        lines.append(f"  {MODE_LABELS[mode]:<18} {vals}")
    lines += ["", "Simulation assumptions:",
              "- The annual loop is IMPORTED from Substep 9, so the forecast runs the",
              "  engine whose accuracy was measured in the back-cast validation.",
              "- RF transition potential rebuilt every simulated year from a",
              "  dynamically recomputed distance-to-urban layer.",
              f"- CA neighbourhood {NEIGHBORHOOD_SIZE}x{NEIGHBORHOOD_SIZE}, "
              f"base weight {NBR_BASE}.",
              "- The candidate pool depletes as land is urbanised, and horizons",
              "  cascade, so land consumed early is unavailable later.",
              "- Planning and environmental constraints remain fixed.",
              f"- Population raster {POPULATION_BY_BASELINE[BASELINE_YEAR]} and night",
              f"  lights {NIGHTLIGHT_BY_BASELINE[BASELINE_YEAR]} are held constant for",
              "  all horizons: no future observations exist.", "",
              "DATA CAVEATS:",
              f"- The VAB reference CAGR ({VAB_REFERENCE_CAGR}) spans "
              f"{VAB_REFERENCE_WINDOW[0]}-{VAB_REFERENCE_WINDOW[1]}(p) because that is",
              "  the most recent cantonal VAB the Banco Central publishes (definitive",
              "  CNAR 2018-2023; provisional to 2024p). No 2025 cantonal VAB exists.",
              "  The rate is NOMINAL (valores corrientes): switch to the constant-price",
              "  series before reporting any elasticity.",
              "- Population totals: INEC Revision 2024 estimates and projections,",
              f"  every year 2010-2035 (population_totals.csv). Only "
              f"{DERIVED_POPULATION_YEARS or 'none'} is extrapolated here.",
              "- Land-per-capita is calibrated on 2010-2025.",
              "- The low and high demand bounds scale the Markov demand by assumed",
              "  VAB paths; they are bounds on quantity, not an economic model.", "",
              "NEXT: scenario analysis - vary the constraint masks and the",
              "per-capita / rate assumptions for the planning strategies."]
    (Rp / "forecast_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (Rp / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    out(f"  Saved report -> {Rp / 'forecast_report.txt'}")

    separator()
    out("  SUBSTEP 10 COMPLETE.")
    separator()


if __name__ == "__main__":
    main()
