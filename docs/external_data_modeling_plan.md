# External Data Modeling Plan — Open-Meteo Excluded

작성일: 2026-07-16
상태: 검토 반영 완료, 실행 전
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

GEFS는 최소 여유가 1시간보다 작은 source가 있으므로 기본 적격성과 별도로 `cutoff - 1h` safety-buffer 민감도를 계산한다. 현재 선택 object를 단순히 결측 처리하지 않고, 유효 cutoff를 1시간 앞당긴 상태에서 source selection 전체를 다시 실행해 earlier issue fallback, feature 재생성, prediction·분포 변화를 측정한다.

1시간 미만 margin 자체는 대회 규칙 위반이나 자동 submission 차단 사유가 아니다. Submission 적격성은 strict cutoff 통과와 availability 증거 등급으로 결정한다.

```text
PROVIDER_OBJECT_TIMESTAMP 또는 IMMUTABLE_HISTORICAL_LOG
  + strict cutoff PASS
  -> provider-grade submission evidence

PROVIDER_DOCUMENTED_PUBLICATION_TIME 또는 PROVIDER_DOCUMENTED_RELEASE_SCHEDULE
  + 공식 문서·적용 version hash·보수적 공개 지연·strict cutoff PASS
  -> provider-grade submission evidence

UNVERIFIED_ASSUMED_DELAY 또는 ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE
  -> BLOCKED_PROVENANCE

effective availability >= official cutoff
  -> BLOCKED_LEAKAGE
```

KMA의 공식 발표시각은 `PROVIDER_DOCUMENTED_PUBLICATION_TIME`, ASOS/AWS의 공식 공개 스케줄로부터 계산한 availability는 `PROVIDER_DOCUMENTED_RELEASE_SCHEDULE`로 분류할 수 있다. 단순히 issue 열이 존재하거나 경험적 지연을 가정했다는 이유만으로 이 등급을 부여하지 않는다.

GEFS `cutoff - 1h` 민감도는 다음 기준으로 분류한다.

```text
PASS_STABLE
  = earlier-issue fallback unavailable row 0
  AND abs(official total delta) < 0.0003
  AND abs(FiCR delta) < 0.0006
  AND prediction-volume relative delta <= 0.05
  AND feature missingness absolute delta <= 0.01

WARN_SENSITIVE
  = strict cutoff와 provider-grade evidence는 통과하지만
    PASS_STABLE 조건 중 하나 이상을 만족하지 못함
```

`WARN_SENSITIVE`는 primary/final submission 후보가 아니다. Phase 6에서 PASS_STABLE 후보를 먼저 확인한 뒤 정보획득형 제출을 최대 1개만 허용하며, public 결과가 좋아도 provenance나 safety 상태를 사후 승격하지 않는다. Safety-buffer 결과가 strict cutoff 적격성을 덮어쓰지는 않는다.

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
BLOCKED_MOS_CAUSALITY
```

최종 feature·inventory·audit가 시간 계약을 통과하면 local experiment는 허용한다. 원본 또는 source extract, 수집 코드, 전처리 코드, 환경 lock, 라이선스 문서가 모두 확보돼야 submission 상태로 승격한다.

재현 패키지가 복구되면 source별로 연도 표본, 최소 cutoff-margin 날짜, missing/fallback 날짜, hard cohort 날짜, test 표본을 raw부터 feature까지 재생하는 spot reconstruction을 통과해야 한다. Target row에는 hash를 반복 저장하지 않고 `source_selection_id`를 두며, issue·valid·availability·raw object hash·processing version은 정규화된 source inventory에서 조회한다.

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

Sector는 실제 관측 풍향이나 SCADA 풍향이 아니라 cutoff-safe NWP forecast direction으로 선택한다. Phase 2 `terrain_direction`은 세 target의 incumbent schema에 공통으로 존재하는 `gfs_local_wd100_sin_dw`와 `gfs_local_wd100_cos_dw`만 사용한다. GEFS 풍향 sector는 GEFS와 terrain이 해당 target에서 모두 생존한 경우 Phase 3 combination에서만 허용한다.

### 3.3 학습 금지 열

다음 열은 audit와 lineage에만 사용하고 모델 입력에서 제외한다.

- source URL, path, ETag, SHA256
- selected issue·available·cutoff datetime
- source status text
- target date 문자열
- file order와 source row number
- 모델이 실제값·residual·FiCR class를 직접 알게 하는 열

Availability flag, missing flag, interpolation interval 같은 수치형 품질 열은 사전에 동결된 allowlist에 포함된 경우만 사용한다.

### 3.4 물리·source 구조 계약

Source별 U/V 부호, m/s 단위, pressure/height level, 풍향 convention을 feature contract에 기록한다. 다음 검사를 unit·reconciliation test로 고정한다.

- 내부에서 동일 U/V로 계산한 `sqrt(u² + v²)`는 absolute tolerance `1e-6 m/s` 이내에서 일치
- provider가 반올림해 제공한 speed와의 reconciliation은 `max(0.05 m/s, 1%)` 이내에서 일치
- 풍속 `>= 0.5 m/s`에서 direction→U/V→direction round trip circular error `<= 0.1°`
- `359°`/`1°` circular distance reconciliation
- calm wind의 방향·sin/cos 처리
- KMA east/north component 부호
- GEFS `gespr` component magnitude가 true member wind-speed spread가 아님을 보존

Drift audit은 값·결측뿐 아니라 statistic/product identifier, grid·coordinate hash, issue cycle, lead distribution, variable·unit roster, fallback 비율, 알려진 provider change point를 비교한다. V6 GEFS는 provider `geavg`/`gespr` aggregate product를 사용하므로 개별 ensemble member count·roster gate는 적용하지 않는다.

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

`spread / (mean_speed + epsilon)`는 mean 정보를 함께 쓰므로 Phase 2 standalone allowlist에서 제외하고 Phase 3 `gefs_mean+spread` 조합 interaction으로만 연다. Epsilon과 ratio clip도 해당 combination catalog에서 동결한다.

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

Historical residual은 관측시각 `t`와 같은 valid time의 NWP라는 이유만으로 허용하지 않는다. 현재 target과 같은 operational selection 정책을 적용해 `t`의 operational cutoff 전에 이용 가능했던 forecast만 사용한다. Audit에는 다음을 기록한다.

```text
observation_time
historical_forecast_issue
historical_forecast_available_at
historical_operational_cutoff
historical_forecast_product
historical_forecast_lead
window_end
current_forecast_cutoff
```

Historical residual 상태는 competition cutoff와 MOS 의미 계약을 분리한다.

```text
historical forecast availability >= current forecast cutoff
  -> BLOCKED_LEAKAGE

historical forecast availability < current forecast cutoff
AND historical forecast availability >= historical operational cutoff
  -> BLOCKED_MOS_CAUSALITY

analysis·reanalysis·reforecast의 생성·공개 시점 또는 product lineage 불명
  -> BLOCKED_PROVENANCE
```

`BLOCKED_MOS_CAUSALITY`는 대회 leakage라고 단정하지 않지만 operational bias persistence라는 block 의미를 훼손하므로 V6 station MOS 입력에서는 제외한다.

### 4.5 ECMWF IFS·thermo·ENFO

V6 표준 계약에서는 G3 전용으로 사용한다.

#### `ecmwf_det_g3`

- 10m·925hPa·850hPa U/V
- level별 wind speed와 direction sin/cos
- vertical shear
- incumbent GFS/LDAPS와의 vector disagreement

ECMWF–GEFS disagreement는 두 block이 해당 target에서 생존한 뒤 Phase 3 조합 또는 Track B에서만 사용한다.

#### `ecmwf_thermo_g3`

- 2m temperature
- surface pressure
- 850hPa temperature·relative humidity
- density/stability proxy

#### `ecmwf_enfo_g3`

- control, perturbed member 1·2의 10m U/V
- member mean·range·std

Deterministic–member disagreement는 `ecmwf_det_g3`와 `ecmwf_enfo_g3`가 모두 생존한 Phase 3 조합에서만 사용한다.

ECMWF가 시작하는 `2023-01-20` 전 구간과 2023-05-06/07의 정확히 48시간은 결측과 availability flag를 유지한다. G3 OOF validation은 이미 source 시작 뒤에 있으므로 validation row를 common window로 자른 결과는 descriptive로만 기록한다.

승격 근거는 다음 matched-training 비교다.

1. 전체 training row를 사용하는 base와, 동일 row에서 ECMWF 결측을 그대로 유지한 candidate
2. 해당 ECMWF block이 가용한 training row만 사용하는 matched base와, 정확히 같은 row에 ECMWF block을 추가한 matched candidate
3. Candidate의 availability flag 포함·제외 민감도

Matched base는 세 ECMWF block이 공유하는 availability mask가 동일할 때 재사용한다. 인위적 random masking은 필수 gate가 아니라 선택적 robustness 결과로만 기록한다. Standalone schema test는 `thermo` block에 deterministic·ENFO 열이 0개, `ENFO` block에 deterministic·thermo 열이 0개, `deterministic` block에 thermo·ENFO 열이 0개임을 확인한다. Join key와 사전 허용된 availability flag만 공통으로 둘 수 있다.

### 4.6 DEM·WorldCover

정적 열을 그대로 반복 입력하는 대신 forecast와 interaction을 만든다.

- elevation·slope × forecast wind speed
- direction-sector exposure × forecast wind speed
- upwind elevation relief × forecast speed
- forest/built-up share × forecast direction
- hub height·rotor diameter × shear/density proxy

WorldCover는 categorical nearest-neighbor 결과만 사용한다. DEM은 DSM으로 표현하고 bare-earth DTM이라고 부르지 않는다.

`terrain_direction` contract는 다음으로 고정한다.

- Direction: `degrees(atan2(gfs_local_wd100_sin_dw, gfs_local_wd100_cos_dw)) mod 360`
- Sector: 중심이 `0°, 22.5°, ..., 337.5°`인 16개 sector
- Boundary: 가장 가까운 두 sector center를 circular linear interpolation하며 정확한 중간점은 `0.5/0.5`; `360°`는 `0°`로 정규화
- Radius: `1000, 3000, 5000, 10000 m`
- Sector metric allowlist: upwind elevation-delta mean/p90, slope mean/p90, tree-cover fraction, built-up fraction
- Calm/ambiguous direction: `gfs_local_ws100_dw < 0.5 m/s` 또는 `sqrt(sin_dw² + cos_dw²) < 0.2`이면 directional lookup·interaction을 `NaN`으로 유지
- Directional metric 24개와 각각의 `gfs_local_ws100_dw` interaction 24개
- Turbine metadata는 `capacity_mw / group capacity_mw`로 group mean/std를 계산. Hub-height mean/std와 rotor-diameter mean/std는 `gfs_local_shear_100_80_dw`와 결합하고, DEM-elevation mean/std와 hub-height mean·rotor-diameter mean은 `gfs_local_air_density_proxy_dw`와 결합해 8개 열 생성
- 전체 `terrain_direction` block은 최대 56개 열

이 명세 밖의 direction source, hard sector lookup, radius, land-cover class, aggregation 또는 interaction은 새 block version 없이 추가하지 않는다.

## 5. 모델 활용 트랙

### Track A — Direct forecast augmentation

V3 family별 incumbent backbone과 weighting을 유지하고 외부 block만 추가한다.

- G2 LGB Mixed 존재와 현재 50% ensemble weight를 anchor로 유지
- G2 Cat A2.25 유지
- G3 XGB A2.75 유지
- global alpha fine sweep과 family removal은 재개하지 않음

LGB로 source block을 먼저 screen하고, 통과 block만 CatBoost/XGBoost에서 확인한다. 비교 anchor를 섞지 않도록 `configs/gbdt_v6_anchor_registry.json`에 다음 네 역할을 고정한다.

```text
atomic_anchor_by_target   # Phase 1~2 동일 target LGB component
family_anchor_by_target   # Phase 3 CatBoost/XGBoost incumbent
composition_anchor        # gbdt_weighted_ensemble_v3
team_benchmark            # metadata-only 문맥, 승격 판단 금지
```

모든 atomic 결과는 `delta_vs_atomic_anchor`와 incumbent ensemble의 동일 target LGB slot만 교체한 `delta_vs_composition_anchor`를 함께 기록한다. Component 승격은 해당 target guard를, portfolio 승격은 전체 portfolio guard를 사용한다.

### Track B — External regime and uncertainty

다음 feature로 V5 hard-state·FiCR risk detectability를 다시 평가한다.

- GEFS spread
- GEFS/GFS/LDAPS disagreement
- ECMWF/GEFS disagreement
- vertical shear와 gust factor
- KMA/대회 NWP disagreement
- station residual state
- family prediction disagreement

V5/V5.1의 기존 detector를 그대로 재학습하지 않는다. External feature를 포함한 신규 lineage로 label·allowlist·nested evaluation을 다시 동결한다. 각 external detector는 같은 label, fold, negative matching, operating budget을 사용하는 `V5 inference-safe only` detector와 paired comparison을 수행한다. Absolute gate뿐 아니라 incremental AUC·PR-AUC·top-budget FiCR-loss capture와 그 paired uncertainty가 양수여야 한다.

Paired uncertainty는 동일 held-out 날짜를 block으로 하는 `1,000`회 paired day-block bootstrap, seed `20260716`, percentile `95%` interval로 계산한다. Primary incremental metric의 lower bound가 `0`을 초과해야 한다.

Detector는 diagnostic gate를 통과해야만 아래 구조의 capped correction으로 연결한다.

```text
final_prediction
  = clip(base_prediction
         + P(recoverable_failure | cutoff-safe external X)
           * bounded_delta(X),
         0,
         capacity)
```

## 6. Atomic screening과 선택 격리

Control은 외부 loader를 거치되 feature를 하나도 추가하지 않은 strict replay다. Control parity는 최종 V3 ensemble이 아니라 anchor registry의 target별 LGB component를 기준으로 한다.

| 순서 | Run ID | Target | 신규 block | 신규 forecast 학습 |
|---:|---|---|---|---:|
| 0 | `gbdt_v6_lgb_external_control` | G1/G2/G3 | 없음 | 1 |
| 1 | `gbdt_v6_lgb_gefs_mean` | G1/G2/G3 | GEFS mean | 1 |
| 2 | `gbdt_v6_lgb_gefs_spread` | G1/G2/G3 | GEFS spread만 | 1 |
| 3 | `gbdt_v6_lgb_gefs_cross_source` | G1/G2/G3 | GEFS cross-source만 | 1 |
| 4 | `gbdt_v6_lgb_kma_safe` | G1/G2/G3 | KMA safe | 1 |
| 5 | `gbdt_v6_lgb_station_d2` | G1/G2/G3 | station compact | 1 |
| 6 | `gbdt_v6_lgb_station_mos` | G1/G2/G3 | station residual/MOS | 1 |
| 7 | `gbdt_v6_lgb_terrain_direction` | G1/G2/G3 | terrain interaction | 1 |
| 8 | `gbdt_v6_lgb_g3_ecmwf_det` | G3 | ECMWF det | 1 |
| 9 | `gbdt_v6_lgb_g3_ecmwf_thermo` | G3 | ECMWF thermo만 | 1 |
| 10 | `gbdt_v6_lgb_g3_ecmwf_enfo` | G3 | ECMWF ENFO만 | 1 |
| 11 | `gbdt_v6_lgb_g3_ecmwf_matched_control` | G3 | ECMWF 가용 training row의 base | 1 |

Control 실패 시 모든 후속 학습을 중단한다. 각 atomic candidate는 incumbent backbone에 해당 block 하나만 노출한다. 누적 GEFS·ECMWF 조합은 Phase 3에서 atomic survivor끼리만 실행한다.

Atomic 모델 fit은 모든 frozen fold에 대해 미리 수행할 수 있지만 selection interface는 outer label을 노출하지 않는다.

```text
F2 evaluation component set = F1 결과만으로 선택
F3 evaluation component set = F1+F2 결과만으로 선택
full-OOF refit                = test inference용, score는 descriptive only
```

Survivor 판정, target scope, family confirmation 대상, combination component는 모두 이 forward-nested 규칙을 따른다. Held-out label mutation test는 metrics뿐 아니라 survivor 목록, target scope, fitted artifact hash, outer prediction이 byte-identical인지 확인한다.

Independent block과 stage-adaptive selection policy의 근거를 구분한다.

```text
independent block:
  F2 = first held-out validation과 방향성 근거
  F3 = primary confirmatory estimate
  mean(F2, F3) = descriptive stability only

stage-adaptive selection policy:
  F2 = F1에서 선택한 policy의 held-out 결과
  F3 = F1+F2에서 선택한 policy의 held-out 결과
  F2+F3 = prequential policy evidence
```

F2 결과가 F3 component 선택에 사용된 뒤 동일 block의 F2+F3 평균을 독립 confirmation으로 부르지 않는다.

Family rescue는 사전 catalog의 최대 2개 slot만 허용한다. LGB material gain은 실패했지만 integrity guard를 통과하고 inner-history fixed-slot 또는 hard-cohort diversity evidence가 양수인 후보만 대상이며, 정성적인 물리 기대만으로 rescue를 열지 않는다.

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

승격 기본 단위는 run 전체가 아니라 `promotion_key = target + block_id`다. 한 run이 세 target을 학습해도 decision record는 target별로 분리한다. Source family는 `GEFS`, `KMA`, `station`, `terrain`, `ECMWF`로 고정하며 target×source family마다 `SURVIVE_DIRECT` 최대 1개와 `DIVERSITY_ONLY` 최대 1개만 허용한다. 여러 block이 통과하면 Phase 1 catalog의 primary metric, FiCR, 단순 block 순 tie-break로 F3 평가 전에 선택한다.

각 target×block은 다음을 만족해야 survivor가 된다.

1. F3 official total delta `>= +0.0003`
2. 또는 F3 FiCR delta `>= +0.0006`이고 1-nMAE·robust guard 통과
3. 또는 총점은 중립이지만 near-8 official rows의 FiCR class disagreement 또는 residual diversity가 material하고 F3 fixed-slot/blend delta가 양수이며 후속 ensemble catalog에서 사전 정의된 역할이 있음

Block-level `SURVIVE_DIRECT` 또는 `DIVERSITY_ONLY`는 F1로 F2 대상에 선택되고 F1+F2로 F3 대상에 다시 선택된 `promotion_key`에만 부여한다. F3에서 처음 선택된 block은 F3 outer 결과를 기록할 수 있지만 `EXPLORATORY_NEXT_LINEAGE`이며 V6 독립 block으로 승격하지 않는다. Stage별 component가 달라지는 composition은 개별 block이 아니라 selection-policy 단위로 별도 평가한다.

추가 guard:

- F2 primary delta 방향 양수와 F3 primary confirmation 통과; F1은 discovery evidence로만 사용
- F2+F3 평균과 robust 값은 independent block의 descriptive stability guard로만 사용
- 해당 target component guard와 fixed-slot portfolio guard 통과
- 2024-01 G1/G2와 official peak cohort guard 통과
- test missingness와 feature range가 historical contract 내에 있음
- prediction volume과 upper clipping frequency 정상
- untouched target prediction byte parity
- source block의 provenance status가 submission 단계에서 `ELIGIBLE_FOR_SUBMISSION`

Decision record에는 최소한 다음을 저장한다.

```text
promotion_key
component_delta
portfolio_slot_delta
fold_direction
FiCR_delta
one_minus_nMAE_delta
hard_cohort_delta
diversity_role
promotion_state
```

## 8. 필수 산출물

```text
configs/gbdt_v6_artifact_manifest.json
configs/gbdt_v6_external_data_contract.json
configs/gbdt_v6_external_feature_blocks.json
configs/gbdt_v6_anchor_registry.json
configs/gbdt_v6_candidate_catalog.json
configs/gbdt_v6_composition_catalog.json
configs/gbdt_v6_stage_f2_catalog.json
configs/gbdt_v6_stage_f3_catalog.json
reports/analysis_runs/gbdt_v6_external_source_audit.csv
reports/analysis_runs/gbdt_v6_external_join_audit.csv
reports/analysis_runs/gbdt_v6_external_drift_audit.csv
reports/analysis_runs/gbdt_v6_external_safety_sensitivity.csv
reports/analysis_runs/gbdt_v6_external_block_schema_audit.csv
reports/analysis_runs/gbdt_v6_external_atomic_metrics.csv
reports/analysis_runs/gbdt_v6_external_stage_selections.csv
reports/analysis_runs/gbdt_v6_external_ecmwf_training_sensitivity.csv
reports/analysis_runs/gbdt_v6_external_family_confirmation.csv
reports/analysis_runs/gbdt_v6_external_regime_detectability.csv
reports/analysis_runs/gbdt_v6_external_nested_composition.csv
reports/analysis_runs/gbdt_v6_external_confirmatory_results.csv
reports/gbdt_v6_candidate_decisions.json
reports/gbdt_v6_composition_decisions.json
reports/submissions/gbdt_v6_submission_registry.csv
reports/submissions/gbdt_v6_submission_registry.json
```

`configs/*catalog.json`은 실행 전 동결된 입력이고 `reports/*decisions.json`은 평가 결과다. 같은 catalog 이름을 config와 report에서 다른 의미로 사용하지 않는다. 모든 산출물은 input 파일 hash, feature block hash, candidate/composition catalog hash, OOF key fingerprint, code hash, git commit, software version을 기록한다.

## 9. 완료 정의

외부 데이터 활용 계획의 완료는 모든 데이터를 한 모델에 넣는 것이 아니다.

- 각 source의 독립적인 OOF 이득을 측정한다.
- GEFS mean과 spread의 역할을 분리한다.
- KMA·station·terrain이 GEFS와 중복인지 확인한다.
- ECMWF는 full-history와 matched-training 효과 및 availability flag 민감도를 분리한다.
- Target×block component 이득과 fixed-slot portfolio 이득을 분리한다.
- Forward outer label이 component 선택에 사용되지 않았음을 mutation test로 증명한다.
- 직접 forecast 이득과 hard-regime detectability 이득을 구분한다.
- 규칙·provenance가 완성된 survivor만 V6 조합과 제출 단계로 전달한다.
