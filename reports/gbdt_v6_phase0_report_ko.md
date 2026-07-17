# GBDT V6 Phase 0 외부데이터 감사 결과

- Local gate: **PASS**
- Submission gate: **BLOCKED**
- Phase 1 authorized: **True**
- Local eligible sources: `gefs, kma_safe, station_d2, ecmwf_det, ecmwf_thermo, ecmwf_enfo, terrain`

## 차단·보류 항목

- `station_mos`: `BLOCKED_MOS_CAUSALITY`

GEFS `cutoff -1h` 재선택은 원본 재구성 코드가 없어 `WARN_SENSITIVE`로 남겼다. Public 제출 적격성은 누락된 script, raw/source extract, license evidence가 복구될 때까지 부여하지 않는다.
