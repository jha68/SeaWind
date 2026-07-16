# External Data Modeling Plan — Open-Meteo Excluded

작성일: 2026-07-16
상태: 설계 확정, 실행 전
대상 대회 cutoff: 운영일 `D`의 `D-1 14:00 KST`
연결 계획: `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`

## 1. 목적과 범위

이 계획은 현재 workspace에 전달된 외부 데이터 중 대회 규칙과 cutoff를 소명할 수 있는 후보만 사용해 기존 GBDT 계열을 확장한다. 단순히 많은 열을 추가하지 않고, 각 source가 제공하는 독립 정보와 FiCR 개선 메커니즘을 분리해 검증한다.

사용 범위는 다음으로 고정한다.

- NOAA GEFS operational ensemble forecast
- KMA 단기예보 safe subset
- 태백 ASOS 216·도계 AWS 878의 D-2 관측 피처
- ASOS/AWS와 대회 LDAPS/GFS의 D-2 residual/MOS 피처
- ECMWF IFS deterministic·thermo·ENFO
- Copernicus DEM GLO-30과 ESA WorldCover 2021 v200

다음 데이터는 V6 전체 범위에서 제외한다.

- `open_meteo_d2_lag_wide.csv`
- Open-Meteo raw CSV 3개
- Open-Meteo에서 파생한 모든 열과 조합

Open-Meteo의 provenance가 나중에 보완되더라도 V6 catalog를 중간에 수정하지 않는다. 별도 계획 버전이나 후속 upgrade에서 새 lineage로 검토한다.

## 2. 규칙 적합성 계약

### 2.1 시간 계약

모든 dynamic feature는 다음을 만족해야 한다.

```text
source_available_kst_dtm < forecast_cutoff_kst_dtm
forecast_cutoff_kst_dtm = operational_day(D) - 1 day at 14:00 KST
```

현재 독립 재검산 결과는 다음과 같다.

| Source | 검사 단위 | cutoff 위반 | 최소 여유 |
|---|---:|---:|---:|
| KMA 단기예보 | 402,867 selected record | 0 | 3.00h |
| GEFS | 52,596 source object | 0 | 0.48h |
| ECMWF deterministic | 9,664 source object | 0 | 1.36h |
| ECMWF thermo | 9,664 source object | 0 | 1.36h |
| ECMWF ENFO | 9,664 source object | 0 | 1.38h |
| ASOS/AWS D-2 | 35,064 target hour | 0 | 4.00h |
| Station–NWP residual | 35,064 target hour | 0 | 1.00h |

GEFS는 최소 여유가 1시간보다 작은 source가 있으므로 기본 적격성과 별도로 `cutoff - 1h` safety-buffer 민감도를 계산한다. Buffer 적용 결과는 설명·위험 지표이며, 기존 strict cutoff 결과를 임의로 바꾸지 않는다.

### 2.2 공개성과 라이선스

- NOAA GEFS: NOAA/NODD 공개 데이터, 출처 기록과 비보증 문구 유지
- ECMWF: CC BY 4.0, ECMWF attribution과 변경 사실 표시
- KMA 단기예보·ASOS·AWS: 공공저작물 출처표시 제1유형, 기상청 출처 표시
- Copernicus DEM: GLO-30 user obligation에 따른 수정 데이터 고지
- ESA WorldCover: CC BY 4.0과 WorldCover 2021 attribution 적용

### 2.3 재현성 상태

현재 전달본의 최종 파일과 주요 hash는 정상이지만, 카탈로그가 참조하는 외부 데이터 관련 script 15개가 이 workspace에 없다. KMA 단기예보 원본 42개도 현재 전달 폴더에 없다.

따라서 candidate에는 다음 상태를 사용한다.

```text
ELIGIBLE_FOR_LOCAL_EXPERIMENT
ELIGIBLE_FOR_SUBMISSION
BLOCKED_PROVENANCE
BLOCKED_LEAKAGE
```

최종 feature·inventory·audit가 시간 계약을 통과하면 local experiment는 허용한다. 원본 또는 source extract, 수집 코드, 전처리 코드, 환경 lock, 라이선스 문서가 모두 확보돼야 submission 상태로 승격한다.

## 3. 공통 데이터 통합 계약

### 3.1 시간 정규화

- KMA·station CSV의 naive timestamp는 KST로 해석한다.
- GEFS·ECMWF의 timezone-aware `+09:00` timestamp는 `Asia/Seoul`로 변환한다.
- 모델 조인 키는 timezone을 제거한 KST `datetime64[ns]`로 통일한다.
- timezone을 제거하기 전에 UTC 변환만 수행하는 처리를 금지한다.

### 3.2 조인 무결성

Dynamic wide table은 `forecast_kst_dtm` 기준 one-to-one join만 허용한다.

```text
join 전 base row 수 = join 후 row 수
duplicate forecast_kst_dtm = 0
unexpected timestamp = 0
target order change = 0
```

Static terrain table은 아래 key로만 many-to-one lookup한다.

```text
turbine feature: turbine_id
sector feature: kpx_group + forecast_direction_sector + radius
```

Sector는 실제 관측 풍향이나 SCADA 풍향이 아니라 cutoff-safe NWP forecast direction으로 선택한다.

### 3.3 학습 금지 열

다음 열은 audit와 lineage에만 사용하고 모델 입력에서 제외한다.

- source URL, path, ETag, SHA256
- selected issue·available·cutoff datetime
- source status text
- target date 문자열
- file order와 source row number
- 모델이 실제값·residual·FiCR class를 직접 알게 하는 열

Availability flag, missing flag, interpolation interval 같은 수치형 품질 열은 사전에 동결된 allowlist에 포함된 경우만 사용한다.

## 4. Source별 feature block

### 4.1 GEFS

GEFS는 V6의 최우선 신규 정보원이다. 전체 2022~2025 calendar와 모든 그룹을 지원하고 결측이 없다.

세 block으로 분리한다.

#### `gefs_mean`

- 그룹별 ensemble-mean gust
- 10m·925hPa·850hPa U/V
- 각 level의 wind speed
- wind direction의 sin/cos
- 925–10m, 850–10m vector shear
- gust factor

#### `gefs_spread`

- gust spread
- 10m·925hPa·850hPa U/V spread
- component magnitude spread
- `spread / (mean_speed + epsilon)`

#### `gefs_cross_source`

- GEFS–GFS 10m U/V·speed 차이
- GEFS–LDAPS 10m U/V·speed 차이
- 세 source wind vector의 range와 표준편차
- source별 풍향 circular disagreement
- G1/G2/G3 공통 평균과 target-local 편차

1차 실험은 target별 동일 그룹 열만 사용한다. Shared-regime 실험에서만 세 그룹의 공통 평균과 편차를 허용한다.

### 4.2 KMA 단기예보 safe subset

우선 사용한다.

- 삼수동 east/north wind component
- filled east/north component
- component wind speed·speed cubed
- component direction sin/cos
- filled wind speed와 missing/source-code flag
- temperature, humidity, precipitation, precipitation probability

기본 제외한다.

- 철암동 raw wind direction과 raw sin/cos
- 철암동 raw speed-direction 기반 U/V
- issue·cutoff·target-date metadata
- 결측률이 2025 test에서 급증하는 raw 방향 열

철암동 component 기반 풍속·방향은 train/test completeness를 다시 통과하면 별도 `kma_cheoram_component` block으로만 연다.

### 4.3 ASOS/AWS D-2 compact context

362개 열을 전부 투입하지 않는다. 다음 compact block을 사용한다.

- D-2/D-3 같은 시각 wind speed·U/V·temperature·humidity
- 과거 window가 D-2 23:00에서 끝나는 roll24·roll72 mean/std
- last12-minus-prior12 trend
- ASOS–AWS wind vector disagreement
- history count와 missing rate
- ASOS local/sea-level pressure

AWS pressure는 표준 block에서 제외한다. ASOS/AWS QC unavailable을 0으로 대체하지 않는다.

### 4.4 Station–NWP residual/MOS

다음 정보만 compact block으로 사용한다.

- ASOS/AWS × LDAPS/GFS의 D-2/D-3 wind-speed·U/V residual
- roll24·roll72 residual mean/median/std
- current NWP에 적용한 roll24·roll72 corrected value
- corrected LDAPS–GFS disagreement
- history count·missing rate·history available flag

이 block은 기존 대회 GFS/LDAPS의 대체물이 아니라 과거 bias 상태를 표현하는 보정 context다.

### 4.5 ECMWF IFS·thermo·ENFO

V6 표준 계약에서는 G3 전용으로 사용한다.

#### `ecmwf_det_g3`

- 10m·925hPa·850hPa U/V
- level별 wind speed와 direction sin/cos
- vertical shear
- GFS/LDAPS/GEFS와의 vector disagreement

#### `ecmwf_thermo_g3`

- 2m temperature
- surface pressure
- 850hPa temperature·relative humidity
- density/stability proxy

#### `ecmwf_enfo_g3`

- control, perturbed member 1·2의 10m U/V
- member mean·range·std
- deterministic–member disagreement

ECMWF가 시작하는 `2023-01-20` 전 구간과 2023-05-06/07의 정확히 48시간은 결측과 availability flag를 유지한다. 성능 비교는 전체-window와 2023-01-20 이후 common-window control을 모두 기록한다.

### 4.6 DEM·WorldCover

정적 열을 그대로 반복 입력하는 대신 forecast와 interaction을 만든다.

- elevation·slope × forecast wind speed
- direction-sector exposure × forecast wind speed
- upwind elevation relief × forecast speed
- forest/built-up share × forecast direction
- hub height·rotor diameter × shear/density proxy

WorldCover는 categorical nearest-neighbor 결과만 사용한다. DEM은 DSM으로 표현하고 bare-earth DTM이라고 부르지 않는다.

## 5. 모델 활용 트랙

### Track A — Direct forecast augmentation

V3 family별 incumbent backbone과 weighting을 유지하고 외부 block만 추가한다.

- G2 LGB Mixed 존재와 현재 50% ensemble weight를 anchor로 유지
- G2 Cat A2.25 유지
- G3 XGB A2.75 유지
- global alpha fine sweep과 family removal은 재개하지 않음

LGB로 source block을 먼저 screen하고, 통과 block만 CatBoost/XGBoost에서 확인한다.

### Track B — External regime and uncertainty

다음 feature로 V5 hard-state·FiCR risk detectability를 다시 평가한다.

- GEFS spread
- GEFS/GFS/LDAPS disagreement
- ECMWF/GEFS disagreement
- vertical shear와 gust factor
- KMA/대회 NWP disagreement
- station residual state
- family prediction disagreement

V5/V5.1의 기존 detector를 그대로 재학습하지 않는다. External feature를 포함한 신규 lineage로 label·allowlist·nested evaluation을 다시 동결한다.

Detector는 diagnostic gate를 통과해야만 아래 구조의 capped correction으로 연결한다.

```text
final_prediction
  = clip(base_prediction
         + P(recoverable_failure | cutoff-safe external X)
           * bounded_delta(X),
         0,
         capacity)
```

## 6. Atomic screening 순서

Control은 외부 loader를 거치되 feature를 하나도 추가하지 않은 strict replay다.

| 순서 | Run ID | Target | 신규 block | 신규 forecast 학습 |
|---:|---|---|---|---:|
| 0 | `gbdt_v6_lgb_external_control` | G1/G2/G3 | 없음 | 1 |
| 1 | `gbdt_v6_lgb_gefs_mean` | G1/G2/G3 | GEFS mean | 1 |
| 2 | `gbdt_v6_lgb_gefs_mean_spread` | G1/G2/G3 | GEFS mean+spread | 1 |
| 3 | `gbdt_v6_lgb_gefs_disagreement` | G1/G2/G3 | GEFS full+cross-source | 1 |
| 4 | `gbdt_v6_lgb_kma_safe` | G1/G2/G3 | KMA safe | 1 |
| 5 | `gbdt_v6_lgb_station_d2` | G1/G2/G3 | station compact | 1 |
| 6 | `gbdt_v6_lgb_station_mos` | G1/G2/G3 | station residual/MOS | 1 |
| 7 | `gbdt_v6_lgb_terrain_direction` | G1/G2/G3 | terrain interaction | 1 |
| 8 | `gbdt_v6_lgb_g3_ecmwf_det` | G3 | ECMWF det | 1 |
| 9 | `gbdt_v6_lgb_g3_ecmwf_thermo` | G3 | det+thermo | 1 |
| 10 | `gbdt_v6_lgb_g3_ecmwf_enfo` | G3 | det+ENFO | 1 |

Control 실패 시 모든 후속 학습을 중단한다. 각 atomic 결과를 본 뒤 feature를 추가·삭제하지 않고 사전 동결된 block 단위로 비교한다.

## 7. 승격 기준

V5 metric 계약을 유지한다.

```text
robust_score_tolerance = -0.0005
mean_score_material_gain = +0.0003
ficr_material_gain = +0.0006
worst_target_score_tolerance = -0.0010
worst_hard_cohort_score_tolerance = -0.0020
prediction_volume_warning_fraction = 0.05
prediction_volume_block_fraction = 0.10
```

Atomic block은 다음 중 하나를 만족해야 survivor가 된다.

1. Nested/paired mean official total delta `>= +0.0003`
2. FiCR delta `>= +0.0006`이고 1-nMAE·robust guard 통과
3. 총점은 중립이지만 near-8 official rows의 FiCR class disagreement 또는 residual diversity가 material하고 후속 ensemble catalog에서 사전 정의된 역할이 있음

추가 guard:

- OOF 3개 fold 중 최소 2개에서 방향 일치
- G2 LGB anchor 악화 없음
- 2024-01 G1/G2와 official peak cohort guard 통과
- test missingness와 feature range가 historical contract 내에 있음
- prediction volume과 upper clipping frequency 정상
- source block의 provenance status가 submission 단계에서 `ELIGIBLE_FOR_SUBMISSION`

## 8. 필수 산출물

```text
configs/gbdt_v6_external_data_contract.json
configs/gbdt_v6_external_feature_blocks.json
reports/analysis_runs/gbdt_v6_external_source_audit.csv
reports/analysis_runs/gbdt_v6_external_join_audit.csv
reports/analysis_runs/gbdt_v6_external_drift_audit.csv
reports/analysis_runs/gbdt_v6_external_atomic_metrics.csv
reports/analysis_runs/gbdt_v6_external_family_diversity.csv
reports/analysis_runs/gbdt_v6_external_regime_detectability.csv
reports/gbdt_v6_external_candidate_catalog.json
```

모든 산출물은 input 파일 hash, feature block hash, OOF key fingerprint, code hash, git commit, software version을 기록한다.

## 9. 완료 정의

외부 데이터 활용 계획의 완료는 모든 데이터를 한 모델에 넣는 것이 아니다.

- 각 source의 독립적인 OOF 이득을 측정한다.
- GEFS mean과 spread의 역할을 분리한다.
- KMA·station·terrain이 GEFS와 중복인지 확인한다.
- ECMWF는 G3 common-window 효과를 분리한다.
- 직접 forecast 이득과 hard-regime detectability 이득을 구분한다.
- 규칙·provenance가 완성된 survivor만 V6 조합과 제출 단계로 전달한다.
