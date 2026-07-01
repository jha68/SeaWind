# GFS Point CSV Download

This downloader pulls a single GFS grid point from NCAR GDEX through the
THREDDS NetCDF Subset Service (NCSS). It does not download the full global
GRIB2 files.

Default point:

- Latitude: `35.7529`
- Longitude: `129.3590`
- Height: `100 m above ground`
- Nearest 0.25 degree GFS grid point observed in tests: `35.750, 129.250`

## Quick Smoke Test

```bash
python scripts/gdex_gfs_point_csv.py \
  --start-date 2023-01-01 \
  --end-date 2023-01-02 \
  --limit 2 \
  --output data/raw/gfs/gyeongju_gfs_sample.csv
```

## Full 2023 3-Hour File

```bash
python scripts/gdex_gfs_point_csv.py \
  --start-date 2023-01-01 \
  --end-date 2024-01-01 \
  --cycles 0,6,12,18 \
  --steps 0,3 \
  --workers 4 \
  --output data/raw/gfs/gyeongju_gfs_2023_3hour.csv
```

Expected rows: `365 days * 4 cycles * 2 forecast steps = 2920`.

The output CSV contains:

- GFS initialization time and forecast lead hour
- valid forecast time
- requested latitude/longitude
- nearest GFS grid latitude/longitude
- 100 m U/V wind components
- wind speed
- meteorological wind direction

## Timing Notes

GFS cycles initialize at `00`, `06`, `12`, and `18` UTC. Using `--steps 0,3`
with all four cycles creates valid times every three hours:

- `00Z` cycle: `f000`, `f003`
- `06Z` cycle: `f000`, `f003`
- `12Z` cycle: `f000`, `f003`
- `18Z` cycle: `f000`, `f003`

For this GDEX archive path, 2023 files are exposed at three-hour forecast
steps. Hourly 2023 GFS data requires a separate NOAA AWS byte-range GRIB
workflow against the `noaa-gfs-bdp-pds` archive.

## Data Storage

`data/raw/` is ignored by Git in this repository. Keep the generated CSV there
in Codespaces or move it to external storage before deleting the Codespace.
