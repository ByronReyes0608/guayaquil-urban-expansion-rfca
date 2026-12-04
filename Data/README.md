# Data folder

Place the input data here. This folder is excluded from version control, apart from this file.

```
Data/
├── Processed_Raster/          30 m rasters on the model grid (EPSG:32717)
└── Raw_data/
    └── Thesis_geodatabase.gdb PUGS vector layers used by Substep 12
```

The file names, sources and units the scripts expect are listed in `docs/DATA.md`. To keep the data elsewhere, set the environment variable `THESIS_ROOT` to the folder that contains `Data/` (see the main README).
