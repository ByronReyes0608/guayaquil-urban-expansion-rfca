# Workflow

This document describes the twelve substeps of the thesis workflow in the order in which they are run, with the tools used, the inputs read, the outputs written and the section of the thesis that reports each step. Substep 1 runs in Google Earth Engine, Substeps 2 to 6 were carried out in QGIS 4.0.2, and Substeps 7 to 12 and the sensitivity analysis are Python scripts in `scripts/`.

All rasters share one model grid: WGS 84 / UTM zone 17S (EPSG:32717), 30 m cells, 2,792 columns by 4,063 rows, with 4,983,850 valid cells inside the cantonal mask (448,546.5 ha).

---

## Substep 1 – Raw data download (Google Earth Engine)

**Script:** `gee/guayaquil_gee_download.js`.

The script exports, on the common 30 m grid and over a rectangle containing the canton:

- MapBiomas Ecuador Collection 4.0 land cover for 2000, 2005, 2010, 2015, 2020 and 2025, with the original legend codes;
- May–November median composites of Landsat Collection 2 Level-2 surface reflectance for 2005, 2015 and 2025, with NDVI, NDBI, MNDWI and the bare-soil index, used as reference imagery for the accuracy assessment;
- FABDEM elevation and slope in degrees, computed from the elevation with `ee.Terrain.slope` on the study grid;
- VIIRS nighttime-light composites (April–December) for 2012, 2020 and 2025.

Apart from the spectral indices and the slope, the script only extracts and composites source data. Reclassification, binary urban maps and change maps are produced in QGIS (Substeps 2 and 4).

**Thesis:** Sections 3.2 and 4.1.

## Substep 2 – Land-cover preparation and binary urban maps (QGIS)

1. *Clip Raster by Mask Layer*: clip each MapBiomas raster to the cantonal boundary (VISOR layer *Límite Cantonal CONALI (Macro)*, which includes water bodies).
2. *Warp (Reproject)*: EPSG:32717, 30 m, nearest-neighbour resampling to keep the class codes, aligned to the model-grid origin.
3. *Reclassify by Table*: group the MapBiomas legend into the seven classes of thesis Table 3.2 (urban 24; water 33; agriculture and grassland 9, 11, 13, 21, 74; forest 3, 4; bare soil 23, 25, 30; mangroves 5; aquaculture 31).
4. *Raster Calculator*: binary urban map for each date (class 1 = 1, classes 2–7 = 0, NoData kept as NoData) → `binary_urban_<year>.tif`.

**Thesis:** Section 4.2, Table 3.2.

## Substep 3 – Accuracy of the urban maps (QGIS)

Reference points for 2005, 2015 and 2025 were interpreted on the Landsat composites and indices of Substep 1. *Sample Raster Values* extracted the mapped class at each point, and confusion matrices gave overall accuracy, Kappa, user's and producer's accuracy.

**Thesis:** Sections 3.2 and 4.2, Table 3.3.

## Substep 4 – Change detection (QGIS)

Pairwise comparison of the binary maps for 2000–2010, 2010–2020 and 2020–2025 (*Raster Calculator*) gives persistent urban, persistent non-urban, gain and loss. Gross expansion counts non-urban cells converted to urban; net change is gross expansion minus reversions. The gain maps are saved as `expansion_<y1>_<y2>.tif` and are the dependent variable of Substep 8.

**Thesis:** Section 4.2, Tables 5.1–5.2.

## Substep 5 – Expansion type, urban form and hot spots (QGIS)

- **Expansion type.** *GRASS r.neighbors* counts urban cells among the eight neighbours of each new urban cell on the start-of-interval map: 5–8 = infill, 1–4 = edge expansion, 0 = leapfrog.
- **Urban form.** *GRASS r.clump* identifies patches with eight-cell connectivity; patch count, mean patch size, largest patch index, patch density, edge density and landscape shape index (LSI = 0.25E/√A) are computed within the valid mask.
- **Hot spots.** Expansion intensity (ha/yr) is aggregated to 17 × 17-cell (510 m) squares, keeping the 17,607 squares with more than a quarter of their cells inside the canton. The *Hotspot Analysis* plugin computes Getis–Ord Gi* with a 750 m fixed distance band; |z| > 1.645, 1.960 and 2.576 mark nominal 90%, 95% and 99% hot or cold spots, without adjustment for multiple tests.

**Thesis:** Section 4.2, Tables 5.3–5.5, Figures 5.4–5.7.

## Substep 6 – Driver and constraint rasters (QGIS)

Municipal vector layers from the VISOR PUGS viewer (roads, transit, service networks, centralities, facilities, settlements, protected areas, rivers, PUGS zones) are reprojected from EPSG:3857 to EPSG:32717 and rasterised. *GDAL Proximity* gives Euclidean distance in metres. The FABDEM elevation and slope exported in Substep 1 are clipped to the canton. *Align Rasters* places every predictor and mask on the 30 m grid. Negative values in the Earth Engine exports (elevations down to about −5 m in estuarine cells and small negative radiances) do not occur in the processed rasters, whose minimum is 0. The planning restriction mask covers PUGS rural production and protection land; the environmental restriction mask covers mangroves, wetlands, conservation areas, waterways and parks. Distance to existing urban land (`distance_urban_<year>.tif`) is a Euclidean distance transform of each binary urban map.

**Thesis:** Sections 3.3, 3.5 and 4.3, Table 3.1.

## Substep 7 – Driver screening and normalisation (Python)

**Script:** `s7_driver_screening.py`.

- *Phase A, screening.* From the rasters in `Data/Processed_Raster/`, the latest year of each dated family is kept, binary urban and expansion maps are excluded, and the service networks are set aside as scenario levers, leaving 23 candidates. Pearson and Spearman correlations and variance inflation factors are computed on 500,000 valid cells (seed 42). Pairs with |r| > 0.80 are pruned one at a time; VIF ≥ 5 and ≥ 10 trigger review. Distance to urban land and 2025 nighttime lights are force-kept.
- *Phase B, normalisation.* Retained drivers are rescaled to 0–1 so that 1 always means more suitable (direct, inverse, binary and categorical rules); flood susceptibility is scored by class for use in the scenario rules. Distance to urban land and population enter the forest in raw units. The earlier years of nighttime lights (2012, 2020) are normalised for period matching on one pooled minimum and maximum shared with 2025, so a value means the same radiance in every period. Flood susceptibility is not a predictor: it is a scenario rule, an exposure overlay and a study-area layer (`thesis_config.STUDY_AREA_RASTERS`).

**Outputs:** `Results/S07_Driver_screening/Screening/` and `Normalization/Rasters/<driver>_normalized.tif`.
**Thesis:** Section 4.3, Table 4.1.

## Substep 8 – Random Forest transition potential (Python)

**Script:** `s8_RF_transition_potential.py`.

The forest (500 trees, `max_features="sqrt"`, minimum leaf size 5, balanced class weights) is trained on a 1:1 sample of up to 50,000 cells that became urban between 2010 and 2020 and the same number that did not, using 2010 predictors. Five-fold spatial-block cross-validation with 5 km blocks gives ROC-AUC and the confusion matrix at the Youden-optimal threshold. Gini and permutation importance (20 repeats) rank the predictors. The fitted model scores 2025 conditions to produce the transition-potential surface, and is applied without refitting to 2020 predictors to test transfer to 2020–2025.

**Outputs:** `Results/S08_Transition_potential/` (`Model/rf_model.joblib`, tables, figures, `transition_potential_2025.tif`).
**Thesis:** Section 4.4, Table 4.2, Table 5.6.

## Substep 9 – Demand calibration, CA allocation and back-cast (Python)

**Script:** `s9_CA_markov_calibration.py`.

- *Demand.* The annual Markov rate is the compound-discounted probability that urbanisable non-urban land converted over a calibration interval. The land-per-capita coefficient is new urban cells per additional resident.
- *Allocation.* Each simulated year the script recomputes distance to urban land, rescores candidate cells with the forest, multiplies the score by a 3 × 3 neighbourhood term with a floor of 0.20 for isolated cells, and urbanises the highest-scoring cells until the annual quota is met.
- *Validation.* The model is back-cast from 2020 to 2025 with demand calibrated on 2010–2020 and scored with the Figure of Merit and quantity and allocation disagreement. Three benchmarks receive the same map, pool and quantity, each averaged over five draws: a proximity CA that runs the same annual loop and neighbourhood rule with a potential based only on distance to the current urban edge; a nearest-edge ranking (random tie-breaks among equidistant cells); and random allocation. A pattern test compares the expansion types and urban form of the simulated and observed 2025 maps.

**Outputs:** `Results/S09_CA_Markov_calibration/`.
**Thesis:** Sections 4.5–4.7, Tables 4.3–4.4, Table 5.7.

## Substep 10 – Projections to 2030, 2035 and 2040 (Python)

**Script:** `s10_forecast.py`.

From the observed 2025 extent, the validated loop allocates demand in three cascading five-year periods under four narratives: Markov (rate calibrated on 2020–2025), population-driven (land per capita for 2010–2025 times the INEC population increase), and low and high demand bounds (Markov demand scaled by an assumed nominal growth of cantonal gross value added of 3.0% and 7.0% a year, relative to the 5.06% observed in 2020–2024; bounds on quantity, not an economic model). Population totals are the INEC Revision 2024 series for every year 2010–2035 (`scripts/population_totals.csv`), with 2040 extrapolated.

**Outputs:** `Results/S10_Forecast/`.
**Thesis:** Section 4.5, Tables 5.8–5.9.

## Substep 11 – Planning strategies (Python)

**Script:** `s11_scenarios.py`.

Six strategies are simulated to 2040 with the same forest and a variant of the Substep 9 loop that adds the strategy weight, under Markov and population-driven demand: business as usual; strict containment (growth only in the PUGS expansion reserve); guided containment (land outside the reserve weighted ×0.30); environmental protection (flood class 1 excluded, class 2 weighted ×0.40, 500 m buffer around protected areas); transit-oriented development (incentive within 500 m and 800 m of the BRT corridors); and infrastructure-led growth (land not within 500 m of both the water and the sewerage networks weighted ×0.25). Every parameter carries a declared justification type, and a sweep tests each contested parameter across its range.

**Outputs:** `Results/S11_Scenarios/`.
**Thesis:** Section 4.8.1, Table 4.5, Tables 5.10–5.11 and 5.23.

## Substep 12 – Growth quantification and plan assessment (Python)

**Script:** `s12_quantification_plan_assessment.py`.

Observed growth, the demand narratives and the strategies are compared on one set of measures: shares inside the expansion reserve and on flood classes against the 2025 candidate pool, and the reserve share against a distance-matched null that controls for distance to the urban edge at the start of each period; usable reserve capacity against each demand; land stock by PUGS soil sub-class; conformity with the sub-classes and the reserve's territorial intervention polygons (PIT) and designated uses; elevation above 100 m (Art. 167) and slope above 30% (Art. 113.2); distance to the water and sewerage networks and to protected areas; direction of growth; reporting zones; and land consumption relative to population growth.

**Outputs:** `Results/S12_Plan_assessment/`.
**Thesis:** Sections 4.8.2–4.8.3, Table 4.6, Tables 5.12–5.21.

## Sensitivity analysis (Python)

**Script:** `sensitivity_analysis.py`.

From a fixed baseline, one factor at a time is varied (calibration windows, neighbourhood size and floor, spatial block size, number of trees, minimum leaf size, leave-one-out of the two most important drivers, and the random seed). Each run records the back-cast scores, the 2040 extent under both demand narratives, the share of growth relocated relative to the baseline, flood exposure and urban form. The spread produced by re-seeding the same model defines the noise floor against which every other factor is judged.

**Outputs:** `Results/Sensitivity_analysis/`.
**Thesis:** Section 4.9, Table 5.22.
