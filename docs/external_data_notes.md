# External Data Notes

## A-grade datasets

| Priority | Dataset | Check status in repo | Key rule |
| --- | --- | --- | --- |
| 1 | KMA short forecast | `scripts/check_external_data.py kma-ultra-ncst`, `kma-ultra-fcst`, `kma-short`, `kma-fcst-version` | Use only issue times at or before D-1 14:00 KST. |
| 2 | KMA ASOS observations | `scripts/check_external_data.py kma-asos` | Use lag/rolling features only, never target-time observations. |
| 3 | KMA AWS observations | `scripts/check_external_data.py kma-aws` | Same leakage rule as ASOS. |
| 4 | KMA weather warnings | `scripts/check_external_data.py kma-warning` | Use warnings announced at or before D-1 14:00 KST. |
| 5 | NGII DEM | Manual download/source registration | Static terrain features. |
| 6 | SRTM 30m DEM | Manual download/source registration | Static terrain features. |
| 7 | Global Wind Atlas | Manual download/source registration | Long-term climatology only. |
| 8 | ESA WorldCover 10m | Manual download/source registration | Static land-cover/roughness proxy. |
| 9 | Korea land-cover map | Manual download/source registration | Check license and download scope before use. |

## B-grade datasets

| Priority | Dataset | Check status in repo | Key rule |
| --- | --- | --- | --- |
| 10 | KMA GDAPS/LDAPS/KIM/UM | Cataloged, APIHub integration pending | D-1 14:00 KST issue-time cutoff. |
| 11 | NOAA GEFS | `scripts/check_external_data.py noaa-gefs` | Prefer D-1 00UTC run. |
| 12 | NOAA/GDEX GFS | `scripts/check_external_data.py noaa-gfs`, `scripts/gdex_gfs_point_csv.py` | Prefer D-1 00UTC run for forecasts; use GDEX NCSS for historical one-point CSV extraction. |
| 13 | ECMWF Open Data IFS/AIFS | Catalog/manual integration pending | Rolling archive limits may prevent historical reproduction. |
| 14 | DWD ICON Global | `scripts/check_external_data.py dwd-icon` | Confirm Korea coverage and period availability. |
| 15 | KMA radiosonde / wind profiler | Catalog/manual integration pending | Observations only before D-1 14:00 KST. |

## Run evidence

Raw API check outputs are written to `data/raw/_checks/`.

Keep at least these fields when promoting a source into the feature pipeline:

- source name and provider
- endpoint or download URL
- auth key name, not the secret itself
- request parameters
- issue time or observation time
- download/check timestamp
- license or usage condition
- leakage cutoff decision
