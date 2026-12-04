/*
=============================================================================
SUBSTEP 1 - RAW DATA DOWNLOAD (GOOGLE EARTH ENGINE)
Thesis: Projecting Urban Expansion to 2040 in Guayaquil, Ecuador, Using a
        Hybrid Random Forest-CA-Markov Model to Assess Municipal Land-Use and
        Territorial Planning Instruments
Author: Byron Francisco Reyes Barzola - MSc Global Smart City Engineering,
        Hanyang University ERICA
Thesis Section 3.2 and Substep 1 of Chapter 4. Licence: MIT (see LICENSE).
=============================================================================

PURPOSE
  Downloads the raster data that the thesis obtained through Google Earth
  Engine (Section 3.2 and Section 4.1, Substep 1). The script extracts and
  composites source data; the only derived layers are the Landsat spectral
  indices and the FABDEM slope, both computed on the Earth Engine servers. It
  does NOT reclassify land cover, build binary urban maps or detect change:
  those steps were carried out in QGIS 4.0.2 (Substeps 2 to 6) and are
  described in Sections 4.2 to 4.4.

OUTPUTS (GeoTIFF, written to the Google Drive folder DRIVE_FOLDER)
  1. guayaquil_c4_original_codes_<year>.tif   2000, 2005, 2010, 2015, 2020,
       2025. MapBiomas Ecuador Collection 4.0 classification with the original
       legend codes (uint8; 255 = NoData).
  2. guayaquil_landsat_reference_indices_<year>.tif   2005, 2015, 2025.
       May-November median composite of Landsat Collection 2 Level-2 surface
       reflectance (blue, green, red, nir, swir1, swir2) with NDVI, NDBI, MNDWI
       and the bare-soil index (BSI); float32. Reference imagery for the
       accuracy assessment of the urban maps (Table 3.3).
  3. guayaquil_fabdem_elevation_m.tif   FABDEM terrain elevation (m); float32.
     guayaquil_fabdem_slope_degrees.tif   slope in degrees computed from the
       same elevation with ee.Terrain.slope; float32 (Table 3.1).
  4. guayaquil_viirs_apr_dec_<year>.tif   2012, 2020, 2025. VIIRS Day/Night
       Band monthly radiance, April-December mean weighted by the number of
       cloud-free observations, with that count as a quality band; float32.

GRID
  All exports share one grid: WGS 84 / UTM zone 17S (EPSG:32717), 30 m cells,
  over a rectangle that contains Guayaquil canton, aligned with the 30 m
  model grid (the model grid adds one cell on each side). Categorical data
  are exported without resampling of class codes (nearest neighbour).
  Exporting VIIRS (~464 m) and FABDEM (~30 m, geographic) on this grid does
  not add spatial detail. Clipping to the cantonal boundary, alignment checks
  and all other derived layers are done in QGIS.

EXECUTION
  Paste the script into the Earth Engine Code Editor
  (https://code.earthengine.google.com), press Run, then start each export
  from the Tasks tab. A Google account registered for Earth Engine is required.
  Expected run time: a few minutes per export task.

DATA SOURCES AND LICENCES
  MapBiomas Ecuador Collection 4.0 (CC BY 4.0)
    https://ecuador.mapbiomas.org
  Landsat Collection 2 Level-2 surface reflectance (USGS, public domain)
    https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products
  FABDEM, Hawker et al. (2022) (CC BY-NC-SA 4.0); Earth Engine copy
    from the awesome-gee-community-catalog (projects/sat-io)
    https://doi.org/10.5523/bris.25wfy0f9ukoge2gs7a5mqpq2j7
  VIIRS DNB monthly composites, VCMCFG (Earth Observation Group, Colorado
    School of Mines)
    https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_MONTHLY_V1_VCMCFG
=============================================================================
*/

// ===========================================================================
// SECTION 1 - SETTINGS AND STUDY GRID
// ===========================================================================

var DRIVE_FOLDER = 'GEE_Guayaquil_Thesis';
var CRS = 'EPSG:32717';                          // WGS 84 / UTM zone 17S
var GRID = [30, 0, 559380, 0, -30, 9783060];     // 30 m, model-grid lattice
var REGION = ee.Geometry.Rectangle(
  [559380, 9661230, 643080, 9783060], CRS, false // xmin, ymin, xmax, ymax
);

var MAP_YEARS = [2000, 2005, 2010, 2015, 2020, 2025];   // land-cover dates
var REFERENCE_YEARS = [2005, 2015, 2025];               // validation imagery
var VIIRS_YEARS = [2012, 2020, 2025];                   // nighttime lights
var NODATA_BYTE = 255;                                  // NoData for uint8

Map.centerObject(REGION, 9);
Map.addLayer(REGION, {color: 'yellow'}, 'Export rectangle', true);
print('Export rectangle (EPSG:32717)', REGION);
print('Export grid transform', GRID);

/**
 * Queues one GeoTIFF export on the common 30 m grid.
 * @param {ee.Image} image  Image to export.
 * @param {string} name     Task description and file name prefix.
 * @param {number|null} nodata  NoData value written to the file, or null.
 */
function exportToGrid(image, name, nodata) {
  var formatOptions = {cloudOptimized: true};
  if (nodata !== null) formatOptions.noData = nodata;
  Export.image.toDrive({
    image: image,
    description: name,
    folder: DRIVE_FOLDER,
    fileNamePrefix: name,
    region: REGION,
    crs: CRS,
    crsTransform: GRID,
    maxPixels: 1e13,
    fileFormat: 'GeoTIFF',
    formatOptions: formatOptions
  });
}

// ===========================================================================
// SECTION 2 - MAPBIOMAS ECUADOR COLLECTION 4.0 (ORIGINAL LEGEND CODES)
// ===========================================================================
// One band per year, named classification_<year>. Values are the official
// legend codes (for example 24 = urban infrastructure, 33 = river, lake or
// ocean). The seven-class grouping of Table 3.2, the binary urban maps and
// the expansion maps are produced later in QGIS (Section 4.2).

var MAPBIOMAS_ID =
  'projects/mapbiomas-public/assets/ecuador/lulc/collection4/' +
  'mapbiomas_ecuador_collection4_coverage_v1';
var mapbiomas = ee.Image(MAPBIOMAS_ID);
print('MapBiomas Collection 4.0 bands', mapbiomas.bandNames());

MAP_YEARS.forEach(function(year) {
  var codes = mapbiomas.select('classification_' + year)
    .rename('mapbiomas_code')
    .clip(REGION)
    .toByte();
  Map.addLayer(codes.randomVisualizer(), {},
    'MapBiomas original codes ' + year, year === 2025);
  exportToGrid(codes.unmask(NODATA_BYTE).toByte(),
    'guayaquil_c4_original_codes_' + year, NODATA_BYTE);
});

// ===========================================================================
// SECTION 3 - LANDSAT COLLECTION 2 LEVEL-2 REFERENCE COMPOSITES
// ===========================================================================
// Reference imagery for interpreting the validation points (Section 3.2).
// Scenes from May to November are cloud-masked with QA_PIXEL and QA_RADSAT,
// scaled to surface reflectance, and reduced to a per-pixel median.

var BANDS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
var BANDS_TM_ETM = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'];
var BANDS_OLI = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];

/**
 * Masks fill, dilated cloud, cirrus, cloud, cloud shadow, snow and saturated
 * pixels, renames the six reflective bands and applies the Collection 2
 * scale factor (0.0000275) and offset (-0.2).
 */
function maskAndScale(image, sourceBands) {
  var qa = image.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 0).eq(0)   // fill
    .and(qa.bitwiseAnd(1 << 1).eq(0))       // dilated cloud
    .and(qa.bitwiseAnd(1 << 2).eq(0))       // cirrus
    .and(qa.bitwiseAnd(1 << 3).eq(0))       // cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0))       // cloud shadow
    .and(qa.bitwiseAnd(1 << 5).eq(0))       // snow
    .and(image.select('QA_RADSAT').eq(0));  // no saturated band
  return image.updateMask(clear)
    .select(sourceBands, BANDS)
    .multiply(0.0000275).add(-0.2)
    .copyProperties(image, ['system:time_start']);
}

/**
 * Landsat scenes for one reference year, May to November inclusive.
 * 2005: Landsat 5 TM and Landsat 7 ETM+; 2015: Landsat 8 OLI;
 * 2025: Landsat 8 and 9 OLI.
 */
function scenesForYear(year) {
  var start = ee.Date.fromYMD(year, 5, 1);
  var end = ee.Date.fromYMD(year, 12, 1);   // exclusive end: includes November
  function sensor(collectionId, sourceBands) {
    return ee.ImageCollection(collectionId)
      .filterBounds(REGION)
      .filterDate(start, end)
      .filter(ee.Filter.lt('CLOUD_COVER', 80))
      .map(function(image) { return maskAndScale(image, sourceBands); });
  }
  if (year === 2005) {
    return sensor('LANDSAT/LT05/C02/T1_L2', BANDS_TM_ETM)
      .merge(sensor('LANDSAT/LE07/C02/T1_L2', BANDS_TM_ETM));
  }
  if (year === 2015) return sensor('LANDSAT/LC08/C02/T1_L2', BANDS_OLI);
  return sensor('LANDSAT/LC08/C02/T1_L2', BANDS_OLI)
    .merge(sensor('LANDSAT/LC09/C02/T1_L2', BANDS_OLI));
}

/**
 * Adds four spectral indices to a reflectance composite:
 *   NDVI  = (NIR - Red) / (NIR + Red)
 *   NDBI  = (SWIR1 - NIR) / (SWIR1 + NIR)
 *   MNDWI = (Green - SWIR1) / (Green + SWIR1)
 *   BSI   = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))
 * expression() is used instead of normalizedDifference(), which masks pixels
 * with negative reflectance.
 */
function addIndices(image) {
  var v = {
    b: image.select('blue'), g: image.select('green'),
    r: image.select('red'), n: image.select('nir'), s: image.select('swir1')
  };
  var ndvi = image.expression('(n - r) / (n + r)', v).rename('NDVI');
  var ndbi = image.expression('(s - n) / (s + n)', v).rename('NDBI');
  var mndwi = image.expression('(g - s) / (g + s)', v).rename('MNDWI');
  var bsi = image.expression('((s + r) - (n + b)) / ((s + r) + (n + b))', v)
    .rename('BSI');
  return image.addBands([ndvi, ndbi, mndwi, bsi]);
}

REFERENCE_YEARS.forEach(function(year) {
  var scenes = scenesForYear(year);
  print('Landsat scenes, May-November ' + year, scenes.size());
  var composite = addIndices(scenes.median()).clip(REGION).toFloat();
  Map.addLayer(composite,
    {bands: ['red', 'green', 'blue'], min: 0.03, max: 0.35, gamma: 1.2},
    'Landsat RGB reference ' + year, false);
  exportToGrid(composite, 'guayaquil_landsat_reference_indices_' + year, null);
});

// ===========================================================================
// SECTION 4 - FABDEM ELEVATION AND SLOPE
// ===========================================================================
// FABDEM is Copernicus GLO-30 with forest and building heights removed
// (Hawker et al., 2022). The mosaic is projected onto the study grid before
// the slope is computed, so elevation and slope share the same cells. Slope
// is in degrees (ee.Terrain.slope); it is computed before clipping so that
// cells on the edge of the rectangle keep their full neighbourhood.

var fabdemProjected = ee.ImageCollection('projects/sat-io/open-datasets/FABDEM')
  .filterBounds(REGION.buffer(1000))
  .mosaic()
  .select(0)
  .rename('elevation_m')
  .reproject({crs: CRS, crsTransform: GRID});
var elevation = fabdemProjected.clip(REGION).toFloat();
var slope = ee.Terrain.slope(fabdemProjected)
  .rename('slope_degrees')
  .clip(REGION)
  .toFloat();
Map.addLayer(elevation, {min: 0, max: 150}, 'FABDEM elevation', false);
Map.addLayer(slope, {min: 0, max: 30}, 'FABDEM slope', false);
exportToGrid(elevation, 'guayaquil_fabdem_elevation_m', null);
exportToGrid(slope, 'guayaquil_fabdem_slope_degrees', null);

// ===========================================================================
// SECTION 5 - VIIRS NIGHTTIME LIGHTS
// ===========================================================================
// The monthly VCMCFG series begins in April 2012, so every year uses April to
// December. Monthly average radiance (avg_rad) is weighted by the number of
// cloud-free observations (cf_cvg); months with no observation are excluded.
// Band 1: weighted mean radiance (nW cm-2 sr-1); band 2: total observations.

var viirsMonthly = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG');

VIIRS_YEARS.forEach(function(year) {
  var months = viirsMonthly.filterDate(
    ee.Date.fromYMD(year, 4, 1), ee.Date.fromYMD(year + 1, 1, 1));
  print('VIIRS monthly images, April-December ' + year, months.size());
  var sums = months.map(function(image) {
    var count = image.select('cf_cvg');
    var observed = count.gt(0);
    return image.select('avg_rad').updateMask(observed).multiply(count)
      .rename('radiance_times_count')
      .addBands(count.updateMask(observed).rename('cf_cvg_total'));
  }).sum();
  var observations = sums.select('cf_cvg_total');
  var radiance = sums.select('radiance_times_count')
    .divide(observations)
    .updateMask(observations.gt(0))
    .rename('viirs_radiance_nW_cm2_sr');
  var viirs = radiance.addBands(observations).clip(REGION).toFloat();
  Map.addLayer(radiance.clip(REGION),
    {min: 0, max: 30, palette: ['black', 'blue', 'yellow', 'white']},
    'VIIRS April-December ' + year, false);
  exportToGrid(viirs, 'guayaquil_viirs_apr_dec_' + year, null);
});
