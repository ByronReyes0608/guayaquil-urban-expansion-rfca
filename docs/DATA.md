# Input data

The input data are not distributed with this repository because of their size and because several sources set their own terms of use. This document lists every file the scripts read, its source and units, and the exact name the scripts expect. Thesis Table 3.1 gives the same inventory with the preparation of each layer.

All rasters in `Data/Processed_Raster/` must share the model grid: WGS 84 / UTM zone 17S (EPSG:32717), 30 m cells, 2,792 columns × 4,063 rows, upper-left corner (559350, 9783090). The Earth Engine exports use the same 30 m lattice over a rectangle one cell smaller on each side. Cells outside the canton or without a valid observation are NoData. Substep 7 checks the CRS, size and origin of every raster and stops if they differ; Substeps 8 to 12 check that the arrays have the same shape.

## Sources

| Source | Data | Access |
|---|---|---|
| MapBiomas Ecuador, Collection 4.0 | Annual land cover, 30 m, 1985–2025 | Earth Engine asset `projects/mapbiomas-public/assets/ecuador/lulc/collection4/mapbiomas_ecuador_collection4_coverage_v1`; https://ecuador.mapbiomas.org |
| USGS Landsat Collection 2 Level-2 | Surface reflectance (TM, ETM+, OLI) | Earth Engine collections `LANDSAT/LT05/C02/T1_L2`, `LE07`, `LC08`, `LC09` |
| FABDEM (Hawker et al., 2022) | Elevation with forests and buildings removed, ~30 m | Earth Engine collection `projects/sat-io/open-datasets/FABDEM` |
| VIIRS DNB monthly composites (VCMCFG) | Nighttime radiance, ~464 m | Earth Engine collection `NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG` |
| GAD Municipal de Guayaquil, VISOR PUGS 2023–2027 | Boundary, parishes, roads, transit, facilities, centralities, settlements, ports, service networks, protected areas, rivers and estuaries, flood susceptibility, PUGS soil sub-classes, expansion reserve and its uses | Municipal ArcGIS Online viewer (last update October 2025); layers exported and stored in `Thesis_geodatabase.gdb` |
| INEC | Census population 2010 and 2022 (sector level, spatial predictor); cantonal estimates and projections 2010–2035, Revision 2024 (demand) | https://www.ecuadorencifras.gob.ec |
| Banco Central del Ecuador | Cantonal gross value added, 2007–2024 (current prices), regional accounts retropolation bulletin | https://www.bce.fin.ec |

## `Data/Processed_Raster/`

### Land cover, urban extent and change (Substeps 2 and 4)

| File | Content | Values |
|---|---|---|
| `land_cover_2000.tif` … `land_cover_2020.tif`, `Land_cover_2025.tif` | Seven-class land cover (Table 3.2) | 1–7 |
| `binary_urban_2000.tif` … `binary_urban_2025.tif` (six dates) | Urban extent | 1 urban, 0 other mapped classes |
| `expansion_2000_2010.tif`, `expansion_2010_2020.tif`, `expansion_2020_2025.tif` | Non-urban → urban conversion | 1 conversion, 0 other valid cells |
| `distance_urban_2010.tif`, `distance_urban_2020.tif`, `distance_urban_2025.tif` | Euclidean distance to urban land | metres |

### Drivers (Substep 6)

| File | Content | Units |
|---|---|---|
| `Distance_main_roads.tif`, `Distance_secondary_roads.tif` | Road access | m |
| `Distance_BRT.tif`, `Distance_mass_transit_stations.tif`, `Distance_bus_stops.tif` | Transit access (BRT is a scenario lever, not a predictor) | m |
| `Distance_first_order_centrality.tif`, `Distance_second_order_centrality.tif` | Municipal centralities | m |
| `Distance_major_urban_equipment.tif` | Major urban facilities | m |
| `Distance_populated_settlements.tif` | Populated settlements | m |
| `Distance_industrial_commercial_areas.tif`, `Distance_ports.tif` | Economic land uses | m |
| `Distance_planned_expansion.tif` | PUGS rural expansion reserve | m |
| `Binary_planning_priority.tif` | Inside the expansion reserve | 1 inside, 0 outside |
| `Distance_protected_areas.tif`, `Distance_rivers.tif` | Protected areas; rivers and estuaries | m |
| `DEM_elevation.tif` | FABDEM elevation | m |
| `DEM_slope.tif` | Slope computed from FABDEM in Earth Engine (`ee.Terrain.slope`) | degrees |
| `Flood_susceptibility.tif` | Municipal flood susceptibility | 1 high, 2 medium, 3 low, 4 not assessed, 5 none |
| `night_lights_2012.tif`, `night_lights_2020.tif`, `night_lights_2025.tif` | VIIRS April–December radiance; Substep 7 rescales each year to its own range | nW cm⁻² sr⁻¹ |
| `Population_2010.tif`, `Population_2022.tif` | Census-sector population density | inhabitants km⁻² |

### Scenario levers and masks (Substep 6)

| File | Content | Values |
|---|---|---|
| `Distance_water_network.tif`, `Distance_sewage_network.tif`, `Distance_electricity_network.tif` | Trunk service networks (infrastructure-led strategy) | m |
| `Planning_restriction_areas.tif` | PUGS rural production and protection land | 1 excluded, 0 allowed |
| `Environmental_restriction_areas.tif` | Mangroves, wetlands, conservation areas, waterways and parks | 1 excluded, 0 allowed |

## `Data/Raw_data/Thesis_geodatabase.gdb`

File geodatabase read by Substep 12 with GeoPandas. Layers and fields used:

| Layer | Fields | Use |
|---|---|---|
| `clip_SUBCLASIFICACION_DEL_SUELO` | `SUB_CLA` | PUGS soil sub-classes |
| `clip_USOS_ESPECIFICOS_SUELO_RURAL_DE_EXPANSION_URBANA` | `DENOMINACI`, `USO_PRINCI`, `USO_ESPECI` | Reserve polygons (PIT) and designated uses |
| `clip_LIMITE_POLITICO_ADMINISTRATIVO_Y_POBLACIÓN` | `DENOM_ADMI`, `CAT_ADMIN` | Parishes and reporting zones |
| `clip_CENTRALIDAD_HISTÓRICA` | geometry | Historic centre, origin of the direction analysis |

## Values set in the scripts

Two demand inputs are entered directly in the scripts rather than read from files:

- **Population totals** for the demand side: INEC Revision 2024 estimates and projections for Guayaquil canton, every year 2010–2035, in `scripts/population_totals.csv` (2010 = 2,417,957; 2015 = 2,650,353; 2020 = 2,874,750; 2025 = 2,982,756; 2030 = 3,104,767; 2035 = 3,218,450). Census counts are not mixed in. The 2040 value (3,336,296) is extrapolated by continuing the 2030–2035 ratio (`thesis_config.extrapolate_population`), and every script reads the same file.
- **Cantonal gross value added**: nominal compound growth of 5.06% a year for 2020–2024, with a low band of 3.0% and a high band of 7.0% (`s10_forecast.py`).

Negative values in the Earth Engine exports (elevations down to about −5 m in estuarine cells and small negative radiances) do not occur in the processed rasters, whose minimum is 0. Substep 7 treats any negative value that remains as NoData (`NEGATIVE_AS_NODATA` in `s7_driver_screening.py`).
