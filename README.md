# Projecting urban expansion in Guayaquil, Ecuador, to 2040 with a hybrid Random Forest–CA-Markov model

Code for the MSc thesis *Projecting Urban Expansion to 2040 in Guayaquil, Ecuador, Using a Hybrid Random Forest–CA-Markov Model to Assess Municipal Land-Use and Territorial Planning Instruments* (Byron Francisco Reyes Barzola, MSc Global Smart City Engineering, Hanyang University ERICA, 2027).

The repository contains the Google Earth Engine script that downloads the raster data, the Python scripts that screen the drivers, fit the transition model, calibrate and validate the cellular automaton, project urban land to 2030, 2035 and 2040, simulate six planning strategies and assess the results against Guayaquil's Development and Territorial Planning Plan (PDOT) and Land Use and Management Plan (PUGS), and the shared configuration and software environment. The thesis describes the method of each script in Chapter 4; this repository holds the complete code.

---

## Contents

1. [What the model does](#what-the-model-does)
2. [Repository structure](#repository-structure)
3. [Workflow](#workflow)
4. [Installation](#installation)
5. [Input data](#input-data)
6. [Running the pipeline](#running-the-pipeline)
7. [Outputs](#outputs)
8. [Reproducibility](#reproducibility)
9. [Correspondence with the thesis](#correspondence-with-the-thesis)
10. [Limitations of use](#limitations-of-use)
11. [How to cite](#how-to-cite)
12. [Licence](#licence)

---

## What the model does

The model separates **how much** land becomes urban from **where** it becomes urban.

- **Transition potential (where).** A Random Forest classifier learns a relative transition potential (a ranking score, not a calibrated probability) for a non-urban 30 m cell to become urban between 2010 and 2020 from 13 predictors: 10 quasi-static drivers (road access, centrality, urban facilities, settlements, the PUGS expansion reserve, protected areas, elevation and slope) and three period-matched drivers (distance to urban land, nighttime lights and population density). It is evaluated by spatial-block cross-validation and by transfer to 2020–2025.
- **Quantity of change (how much).** Four demand narratives set the number of cells to convert in each period: a Markov rate calibrated on 2020–2025, a land-per-capita relationship applied to INEC population projections, and a low and a high demand bound that scale the Markov demand by assumed growth in cantonal gross value added.
- **Allocation.** A cellular automaton converts the requested cells year by year. Each year it recomputes distance to urban land, rescores the candidate cells with the forest, multiplies the score by a 3 × 3 neighbourhood term and urbanises the highest-scoring cells. Planning and environmental restriction masks exclude land from the candidate pool.
- **Validation.** The model is back-cast from 2020 to 2025 and scored with the Figure of Merit and the quantity and allocation disagreement measures, against a proximity-CA benchmark (the same neighbourhood rule and distance update without the Random Forest), a nearest-edge benchmark and a random benchmark that receive the same initial map, candidate pool and quantity.
- **Scenarios and plan assessment.** Six planning strategies (business as usual, strict and guided containment, environmental protection, transit-oriented and infrastructure-led growth) change only the allocation rules. The results are compared with the 2025 candidate pool, the PUGS soil sub-classes, the expansion reserve, flood, slope and elevation limits, service networks, reporting zones, and population growth.

Strategies other than business as usual are **conditional allocations** under stated rules. They are not forecasts and not estimates of the effect of policies as implemented.

## Repository structure

```
guayaquil-urban-expansion-rfca/
├── README.md                     this file
├── LICENSE                       MIT licence for the code
├── CITATION.cff                  citation metadata
├── environment.yml               conda environment (pinned versions)
├── environment.thesis.win-64.explicit.txt   exact builds used on Windows
├── gee/
│   └── guayaquil_gee_download.js Substep 1: raw raster download in Earth Engine
├── scripts/
│   ├── thesis_config.py          shared folders, population series, study area, figure export
│   ├── population_totals.csv     INEC population 2010-2035 (demand side), read by every script
│   ├── s7_driver_screening.py    Substep 7: driver screening and normalisation
│   ├── s8_RF_transition_potential.py   Substep 8: Random Forest transition potential
│   ├── s9_CA_markov_calibration.py     Substep 9: demand, CA allocation, back-cast, benchmarks
│   ├── s10_forecast.py           Substep 10: projections to 2030, 2035 and 2040
│   ├── s11_scenarios.py          Substep 11: six planning strategies and parameter sweep
│   ├── s12_quantification_plan_assessment.py   Substep 12: growth quantification and PDOT/PUGS assessment
│   └── sensitivity_analysis.py   one-at-a-time sensitivity analysis
├── docs/
│   ├── WORKFLOW.md               the twelve substeps, including the QGIS steps
│   └── DATA.md                   input files, sources, units and expected names
└── Data/
    └── README.md                 where to place the input data (not distributed)
```

## Workflow

| Substep | Tool | What it does | Code |
|---|---|---|---|
| 1 | Google Earth Engine | Download MapBiomas Ecuador Collection 4.0 land cover (2000–2025), Landsat reference composites with spectral indices (2005, 2015, 2025), FABDEM elevation and slope, and VIIRS nighttime lights (2012, 2020, 2025) | `gee/guayaquil_gee_download.js` |
| 2 | QGIS 4.0.2 | Clip, reproject and align land cover; reclassify to seven classes; binary urban maps | manual, see `docs/WORKFLOW.md` |
| 3 | QGIS 4.0.2 | Reference points sampled on the binary urban maps; confusion matrices and accuracy | manual |
| 4 | QGIS 4.0.2 | Change detection: urban gain, loss and persistence for 2000–2010, 2010–2020 and 2020–2025 | manual |
| 5 | QGIS 4.0.2 | Expansion type (infill, edge, leapfrog), urban form metrics and Getis–Ord Gi* hot spots | manual |
| 6 | QGIS 4.0.2 | Driver and constraint rasters on the 30 m model grid (distances, masks), alignment of all inputs | manual |
| 7 | Python | Correlation and VIF screening of the candidate drivers; 0–1 normalisation of the retained drivers | `s7_driver_screening.py` |
| 8 | Python | Random Forest training (2010–2020), spatial-block cross-validation, importance, transition potential for 2025, temporal transfer test | `s8_RF_transition_potential.py` |
| 9 | Python | Markov and land-per-capita demand calibration; annual CA allocation; 2020–2025 back-cast; proximity-CA, nearest-edge and random benchmarks | `s9_CA_markov_calibration.py` |
| 10 | Python | Projections to 2030, 2035 and 2040 under four demand narratives | `s10_forecast.py` |
| 11 | Python | Six planning strategies to 2040 under Markov and population-driven demand; parameter sweep | `s11_scenarios.py` |
| 12 | Python | Growth quantification and assessment against the PDOT and PUGS | `s12_quantification_plan_assessment.py` |
| – | Python | One-at-a-time sensitivity analysis judged against the random-seed noise floor | `sensitivity_analysis.py` |

`docs/WORKFLOW.md` describes each substep in detail, including the QGIS operations and the hand-offs between scripts.

## Installation

The scripts were run with Python 3.14 in a conda environment on Windows. Install [Miniforge](https://github.com/conda-forge/miniforge) or another conda distribution. Then clone the repository (or download it with **Code → Download ZIP**) and create the environment:

```bash
git clone https://github.com/ByronReyes0608/guayaquil-urban-expansion-rfca.git
cd guayaquil-urban-expansion-rfca
conda env create --file environment.yml
conda activate thesis_geospatial
```

`environment.yml` pins the package versions. To rebuild the exact Windows environment, use the explicit file instead:

```bash
conda create --name thesis_geospatial --file environment.thesis.win-64.explicit.txt
```

The explicit file also lists QGIS 4.2.3, which was installed in the environment but not used. The manual QGIS steps (Substeps 2 to 6) were carried out in desktop QGIS 4.0.2.

The Earth Engine script needs only a Google account registered for [Earth Engine](https://earthengine.google.com) and runs in the browser-based Code Editor.

## Input data

The input data are not distributed with this repository. They come from public sources (MapBiomas Ecuador, USGS Landsat, FABDEM, VIIRS, INEC, Banco Central del Ecuador) and from the municipal VISOR PUGS 2023–2027 viewer of the GAD Municipal de Guayaquil. `docs/DATA.md` lists every input file, its source, units and the exact name the scripts expect.

The scripts look for the data under a project folder with this layout:

```
<project>/
├── Data/
│   ├── Processed_Raster/          30 m rasters on the model grid (EPSG:32717)
│   └── Raw_data/
│       └── Thesis_geodatabase.gdb PUGS vector layers (used by Substep 12)
├── Results/                       created by the scripts (one folder per substep)
└── Writing/Figures/               figure copies, created by the scripts
```

By default `<project>` is the repository root (the folder above `scripts/`). To use data stored elsewhere, set the environment variable `THESIS_ROOT`:

```bash
# Windows (PowerShell)
$env:THESIS_ROOT = "D:\MasterThesis"
# macOS / Linux
export THESIS_ROOT=/path/to/MasterThesis
```

## Running the pipeline

1. **Substep 1.** Open `gee/guayaquil_gee_download.js` in the Earth Engine Code Editor, run it and start the export tasks. The GeoTIFFs are written to the Google Drive folder `GEE_Guayaquil_Thesis`.
2. **Substeps 2–6.** Prepare the rasters in QGIS as described in `docs/WORKFLOW.md` and save them to `Data/Processed_Raster/` with the names in `docs/DATA.md`.
3. **Substeps 7–12 and the sensitivity analysis.** Run the scripts in order from the `scripts/` folder. Each reads the outputs of the previous ones.

The scripts write to `Results/` and copy every figure to `Writing/Figures/`. Set `THESIS_RESULTS` or `THESIS_FIGURES` to use other folder names, for example to keep a second run apart from the first.

```bash
cd scripts
python s7_driver_screening.py
python s8_RF_transition_potential.py
python s9_CA_markov_calibration.py
python s10_forecast.py
python s11_scenarios.py
python s12_quantification_plan_assessment.py
python sensitivity_analysis.py
```

`s10_forecast.py`, `s11_scenarios.py`, `s12_quantification_plan_assessment.py` and `sensitivity_analysis.py` import the simulation engine and data loaders from `s9_CA_markov_calibration.py`, so the scripts must stay in the same folder. The parameter sweep in Substep 11 and the sensitivity analysis are the longest runs. Both save checkpoints and resume after an interruption.

Command-line options (each script also prints them with `--help`):

| Script | Option | Effect |
|---|---|---|
| `s7_driver_screening.py` | `--list-only` | List the candidate drivers and stop |
| | `--skip-screening` | Reuse the Phase A screen and run the normalisation only |
| | `--input`, `--screen-output`, `--norm-output` | Override the raster folder and the two output folders |
| `s8_RF_transition_potential.py` | `--skip-temporal` | Skip the 2020–2025 transfer test |
| | `--input`, `--norm`, `--output` | Override the raster, normalised-driver and output folders |
| `s9_CA_markov_calibration.py`, `s10_forecast.py` | `--input`, `--norm`, `--model`, `--output` | Override the input folders, the fitted forest and the output folder |
| `s11_scenarios.py` | `--no-sweep` | Run the six strategies without the parameter sweep |
| | `--figures-only` | Rebuild figures and tables from saved results |
| | `--input`, `--norm`, `--model`, `--output` | As for s9 |
| `s12_quantification_plan_assessment.py` | `--input`, `--norm`, `--gdb`, `--forecast`, `--scenario-rasters`, `--scenario-tables`, `--output` | Override the raster and normalised-driver folders, the PUGS geodatabase, the Substep 10 and 11 outputs and the output folder |
| `sensitivity_analysis.py` | `--report-only` | Rebuild the report from saved results |
| | `--no-resume` | Ignore checkpoints and rerun every factor |
| | `--no-rf-factors`, `--no-seed-factor` | Skip the factors that refit the forest, or the seed factor |
| | `--input`, `--norm`, `--output` | Override the input and output folders |

## Outputs

Each script writes to its own folder under `Results/`:

| Folder | Contents |
|---|---|
| `S07_Driver_screening/` | correlation and VIF tables, dendrogram, normalised driver rasters |
| `S08_Transition_potential/` | fitted forest (`Model/rf_model.joblib`), cross-validation and transfer scores, importance, transition-potential raster |
| `S09_CA_Markov_calibration/` | demand calibration, simulated 2025 map, agreement maps, benchmark and pattern-validation tables |
| `S10_Forecast/` | simulated maps for 2030, 2035 and 2040 by demand narrative, period allocation, demand tables |
| `S11_Scenarios/` | simulated 2040 maps by strategy, comparison tables, sweep results and robustness report |
| `S12_Plan_assessment/` | location against the candidate-pool null, reserve capacity, PUGS sub-class conformity, hazard and service tests, reporting zones, land consumption |
| `Sensitivity_analysis/` | factor runs, noise floor, verdicts, tornado and relocation figures |

Each folder holds `Tables/` (CSV, Excel and Word), `Figures/` (600-dpi PNG and vector PDF), `Report/` (a plain-text run log with the input folders, the settings and every completed step) and, where relevant, `Rasters/` (GeoTIFF on the model grid).

## Reproducibility

- **Random seed.** All stochastic steps (sampling, cross-validation folds, the forest, permutation importance, benchmark draws) use seed 42 unless a sensitivity factor changes it.
- **One engine.** The annual allocation loop and its components (transition potential, dynamic distance to urban land, neighbourhood term) are defined in `s9_CA_markov_calibration.py`. `s10_forecast.py` imports the loop unchanged. `s11_scenarios.py` and `sensitivity_analysis.py` use a variant of it, built from the same components, that adds the strategy weight and a variable neighbourhood. With neutral settings, `s11_scenarios.py` reproduces the Substep 10 maps for 2040 cell for cell.
- **Software versions.** `environment.yml` pins every package and `environment.thesis.win-64.explicit.txt` lists the exact builds. The run logs record the input folders, the settings and the operations completed, not the package versions.
- **Platform.** The thesis results were produced on Windows (win-64), except the nearest-edge benchmark with random tie-breaks and the pattern test of Substep 9, which were computed with the same package versions on Linux. The deterministic outputs of Substeps 8 to 10 were reproduced exactly on both platforms. Differences in floating-point libraries can occasionally change the order of cells with identical scores.
- **QGIS steps.** Substeps 2 to 6 were carried out interactively in QGIS. `docs/WORKFLOW.md` records the tools and settings used.

## Correspondence with the thesis

| Thesis | Repository |
|---|---|
| Section 3.2, Section 4.1 (Substep 1), Annexes A, B and D | `gee/guayaquil_gee_download.js` |
| Sections 3.5 and 4.2–4.3, Tables 5.1–5.5, Annexes C to I | QGIS Substeps 2–6 (`docs/WORKFLOW.md`) |
| Section 4.3, Table 4.1 | `scripts/s7_driver_screening.py` |
| Section 4.4, Table 4.2, Table 5.6 | `scripts/s8_RF_transition_potential.py` |
| Sections 4.5–4.7, Table 4.3, Table 5.7 | `scripts/s9_CA_markov_calibration.py` |
| Section 4.5, Tables 5.8–5.9, Annex J | `scripts/s10_forecast.py` |
| Section 4.8.1, Table 4.5, Tables 5.10–5.11 and 5.23, Annex K | `scripts/s11_scenarios.py` |
| Sections 4.8.2–4.8.3, Table 4.6, Tables 5.12–5.21 | `scripts/s12_quantification_plan_assessment.py` |
| Section 4.9, Table 5.22 | `scripts/sensitivity_analysis.py` |
| Section 4.9 | `scripts/thesis_config.py`, `environment.yml` |

## Limitations of use

The model was calibrated for Guayaquil canton with data for 2000–2025. Its relationships should not be applied to another city without recalibration. The 30 m allocations are suited to analysis by zone and spatial pattern, not to predicting the conversion of individual parcels. The thesis (Chapter 6) discusses the limitations of the data and the model, including the under-detection of sparse settlement in 30 m land-cover maps, the use of predictors recorded after the start of the training period, and the tendency of the allocation rule to favour growth next to existing urban land.

## How to cite

If you use this code, please cite the thesis and the repository:

> Reyes Barzola, B.F. (2027) *Projecting urban expansion to 2040 in Guayaquil, Ecuador, using a hybrid Random Forest–CA-Markov model to assess municipal land-use and territorial planning instruments*. MSc thesis. Hanyang University.

> Reyes Barzola, B.F. (2026) *guayaquil-urban-expansion-rfca: code for projecting urban expansion in Guayaquil, Ecuador, with a hybrid Random Forest–CA-Markov model* [Source code]. Version 1.0.0. Available at: https://github.com/ByronReyes0608/guayaquil-urban-expansion-rfca

Citation metadata are also given in `CITATION.cff`.

## Licence

The code is released under the MIT licence (`LICENSE`). The input data keep their own licences and are not redistributed here: MapBiomas Ecuador (CC BY 4.0), FABDEM (CC BY-NC-SA 4.0, so FABDEM-derived elevation and slope layers may not be redistributed under CC BY; rebuild them with `gee/guayaquil_gee_download.js`), Landsat (public domain, USGS) and the VIIRS composites (Earth Observation Group, Colorado School of Mines). The municipal planning and service layers belong to the GAD Municipal de Guayaquil and are obtained from its VISOR PUGS viewer. INEC population and Banco Central del Ecuador gross value added are public tables.

## Contact

Byron Francisco Reyes Barzola, MSc Global Smart City Engineering, Department of Smart City Engineering, Hanyang University ERICA, Ansan, Republic of Korea.
