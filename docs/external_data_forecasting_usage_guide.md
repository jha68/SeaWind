# `external_data`의 LDAPS/GFS·SCADA 보완 활용 가이드

작성 기준일: 2026-07-15 KST

대상: `external_data/`를 전달받아 기존 LDAPS/GFS 예보와 학습기간 SCADA를 보완하려는 팀원

## 1. 이 문서의 목적

이 문서는 외부 데이터의 수집 이력이나 모델 성능을 설명하지 않는다. 각 데이터를 다음 관점에서 어떻게 써야 하는지만 정리한다.

- LDAPS/GFS가 제공하지 못하는 독립 예보, ensemble, 국지 관측, 지형·물리 정보를 무엇으로 보완할지
- 학습기간에만 존재하는 SCADA의 운전 상태를 평가기간에도 이용 가능한 forecast-time proxy로 어떻게 연결할지
- 어떤 키와 시점으로 결합해야 누수가 없는지
- 어떤 열은 피처이고 어떤 열은 audit metadata인지
- 결측, 풍향, 고풍속, source disagreement를 어떻게 해석해야 하는지

파일 자체의 스키마·인코딩·품질 상세는 `docs/external_data_usage_guide.md`와 데이터 카탈로그를 함께 본다.

## 2. 기존 데이터의 역할과 빈틈

| 기존 데이터 | 강점 | 외부 데이터로 메울 빈틈 |
|---|---|---|
| LDAPS | 약 1.5 km, 16개 격자의 국지 예보와 10 m·50 m 바람, 온습도 등 | 단일 deterministic source의 편향, 불확실성, 발전단지 주변 관측 기반 보정, 터빈별 지형·배치 효과 |
| GFS | 9개 격자의 10 m·80 m·100 m 바람과 광역 기상장 | 0.25°의 거친 공간해상도, 단일 deterministic source, 복잡지형의 국지 풍향·풍속 오차 |
| SCADA | 터빈별 10분 풍속·풍향·출력으로 실제 운전 regime과 power curve를 설명 | 평가기간에는 사용할 수 없으므로 target-time SCADA를 대신할 forecast-time regime proxy 필요 |

외부 데이터는 LDAPS/GFS를 대체하기보다 다음 네 역할로 추가한다.

1. **독립 예보원**: KMA 단기예보, GEFS, ECMWF로 source-specific 오차와 source 간 합의/불일치를 표현한다.
2. **과거 관측 기반 MOS**: ASOS/AWS의 D-2 관측과 과거 관측-NWP residual로 최근 편향 상태를 표현한다.
3. **SCADA regime proxy**: forecast-time 풍속·풍향·고도별 바람·기온·습도와 지형을 이용해 학습기간 SCADA 운전 상태를 간접 추정한다.
4. **정적 물리 맥락**: DEM, WorldCover, 터빈 위치·허브높이·로터직경으로 지형 노출, 방향별 wake, 공기밀도·전단 효과를 표현한다.

## 3. 데이터별 보완 역할 요약

| 외부 데이터 | LDAPS/GFS 보완 역할 | SCADA 보완 역할 | 기본 사용 방식 | 대표 산출물 |
|---|---|---|---|---|
| KMA 단기예보 | 다른 국지 예보원의 10 m 바람·기온·습도·강수 | 단지 인근 forecast-time 기상 proxy | target hour one-to-one 결합 | `external_data/processed/kma_short_term_forecast/kma_short_forecast_wide.csv` |
| NOAA GEFS | ensemble mean/spread, gust, 10/925/850 hPa 바람 | 고풍속·연직전단·source disagreement proxy | KPX group별 target-local 피처 | `external_data/processed/gefs/gefs_target_hour_wide.csv` |
| ECMWF deterministic | 독립 10/925/850 hPa U/V와 source disagreement | G3의 풍속·방향·연직구조 proxy | G3 전용, source 시작 전 결측 유지 | `external_data/processed/ecmwf_ifs_operational/ecmwf_ifs_target_hour_wide.csv` |
| ECMWF thermo | target-time 기온·기압·상층 습도 | 밀도, 안정도, cold-humid/icing risk proxy | G3의 선택적 물리 피처 | `external_data/processed/ecmwf_ifs_thermo/ecmwf_ifs_target_hour_wide_thermo.csv` |
| ECMWF ENFO | 소수 member의 바람 다양성 | G3 regime 불확실성 proxy | 보조 피처; 보정 확률로 해석 금지 | `external_data/processed/ecmwf_ifs_enfo/ecmwf_ifs_target_hour_wide_enfo.csv` |
| 태백 ASOS·도계 AWS | 최근 실제 지상기상의 persistence와 관측-NWP 차이 | 직전 운전환경의 간접 맥락 | D-2 lag/rolling만 사용 | `external_data/processed/kma_station_observations/kma_station_observation_features.csv` |
| station-NWP residual | 최근 LDAPS/GFS 국지 편향과 편향 변화 | SCADA 풍속을 더 잘 근사하는 corrected-NWP 후보 | 같은 valid time의 과거 관측-NWP residual을 causal rolling | `external_data/processed/kma_station_nwp_residuals/kma_station_nwp_residual_features.csv` |
| Copernicus DEM | 격자 평균만으로 놓치는 고도·경사·복잡지형 | 방향별 노출·wake 조건 | 터빈 또는 group×forecast-direction lookup | `external_data/processed/terrain/turbine_terrain_features.csv` |
| ESA WorldCover | 지표 거칠기·피복 차이 | 방향별 유입면 특성 | DEM sector와 함께 forecast 풍향으로 조회 | `external_data/processed/terrain/group_terrain_sector_features.csv` |
| Open-Meteo history | 현재 lineage로는 보완 역할을 확정할 수 없음 | 사용하지 않음 | provenance 해결 전 모델 입력 금지 | `external_data/processed/open_meteo_history/` |

## 4. 모든 결합에 공통인 시간 규칙

### 4.1 네 시간을 분리한다

| 시간 | 의미 |
|---|---|
| target/valid time | 발전량을 예측하는 시각 |
| issue time | 예보 run이 생성된 시각 |
| availability time | 대회 workflow에서 실제로 이용 가능해진 시각 |
| observation time | SCADA·ASOS·AWS가 측정한 시각 |

운영일 `D`는 `D 01:00`부터 `D+1 00:00`까지다. 해당 운영일의 cutoff는 `D-1 14:00 KST`이며 forecast source는 원칙적으로 `availability_time < cutoff`를 만족해야 한다.

### 4.2 데이터 유형별 허용 방식

| 유형 | 학습 시 사용 | 평가 시 사용 |
|---|---|---|
| LDAPS/GFS/KMA/GEFS/ECMWF forecast | cutoff 이전 issue의 target-time forecast | 동일 규칙의 target-time forecast |
| ASOS/AWS observation | D-2 이하 causal lag/rolling | D-2 이하 causal lag/rolling |
| SCADA observation | 학습 label, 보조 label, 진단, power-curve 구축 | 직접 사용 금지 |
| 발전량 actual/output band | 학습 label과 진단 cohort | 직접 사용 및 inference gate 금지 |
| DEM/WorldCover/turbine metadata | 정적 정보 또는 forecast 풍향과의 interaction | 동일한 정적 정보·interaction |

### 4.3 절대 금지

- target-time 또는 cutoff 이후 ASOS/AWS/SCADA 관측 결합
- 평가기간 실제 발전량이나 SCADA 상태로 regime 선택
- availability가 늦은 예보 run을 valid time만 맞는다는 이유로 사용
- missing timestamp, unavailable archive, QC 불량값을 0으로 대체
- 실제 출력 10–25/25–50/50–75/75%+ band를 inference gate로 사용
- `selected_issue`, `available_time`, source URL/path/status 같은 audit metadata를 날씨 피처로 투입

## 5. LDAPS/GFS를 보완하는 multi-source NWP 피처

### 5.1 각 source의 native vector를 먼저 보존한다

U/V를 바로 평균하거나 풍향 각도를 선형 평균하지 않는다. source와 고도별로 다음 기본 피처를 만든다.

```text
speed = sqrt(u² + v²)
direction_sin = sin(direction)
direction_cos = cos(direction)
speed_cubed = clipped(speed)³
```

- U/V, speed, sin/cos를 함께 보존한다.
- `speed_cubed`는 발전량의 비선형 관계를 표현하되 극단값 영향을 줄이도록 train 기준 clip을 먼저 적용한다.
- 10 m, 50/80/100 m, 925 hPa, 850 hPa를 같은 높이로 간주하지 않는다. 각 source의 물리적 level을 열 이름에 남긴다.

### 5.2 연직 구조를 만든다

LDAPS/GFS와 GEFS/ECMWF의 서로 다른 고도를 이용해 다음을 계산한다.

- `speed_high - speed_low`: 단순 전단
- `log(speed_high / speed_low) / log(z_high / z_low)`: 높이가 물리적으로 비교 가능한 경우의 shear exponent
- `cos(direction_high - direction_low)`: 고도별 풍향 정렬도
- `gust - speed_10m`: 돌풍 margin

pressure-level과 지상고 level의 높이는 같지 않으므로 단순 hub-height 보간에 섞지 않는다. pressure-level 피처는 대기 연직구조·강풍 regime 맥락으로 사용한다.

### 5.3 source disagreement를 만든다

동일 target hour와 KPX group에서 LDAPS, GFS, KMA, GEFS, ECMWF를 source별로 유지한 뒤 다음을 만든다.

- source별 속도 차이: `speed_A - speed_B`
- vector distance: `sqrt((u_A-u_B)² + (v_A-v_B)²)`
- 방향 정렬도: `(u_Au_B + v_Av_B) / (|A||B|)`
- source 속도 `mean`, `median`, `min`, `max`
- source별 forecast-own wind bin과 smooth nonlinear transform

`max-min`이나 source 표준편차는 강풍 크기와 함께 커지는 **disagreement/magnitude proxy**다. OOF error와 별도 보정하지 않은 값을 예측 불확실성이나 확률이라고 부르지 않는다.

source마다 bias 부호가 풍속 구간에 따라 바뀔 수 있으므로 `LDAPS + 상수`, `GFS + 상수` 같은 전 기간 고정 offset은 쓰지 않는다. 보정이 필요하면 source별 풍속, 계절, 시간, 방향을 조건으로 한 nonlinear MOS를 사용한다.

### 5.4 풍향 합의를 원형 통계로 만든다

여러 source의 풍향을 직접 산술평균하지 않는다.

```text
x_bar = mean(cos(theta_source))
y_bar = mean(sin(theta_source))
consensus_direction = atan2(y_bar, x_bar)
resultant_strength = sqrt(x_bar² + y_bar²)
```

- `resultant_strength`가 1에 가까우면 방향 합의가 강하고, 0에 가까우면 source 방향이 분산된 것이다.
- 최대 pairwise wrapped angle, source별 consensus와의 wrapped angle도 함께 만든다.
- 방향 sector는 고정 penalty가 아니라 speed·terrain·turbine position과의 smooth interaction으로 사용한다.

## 6. KMA 단기예보 사용법

### 보완 목적

KMA 단기예보는 LDAPS/GFS와 다른 local forecast source이므로 다음에 사용한다.

- 10 m 바람 U/V·속도·방향의 독립 예보
- 기온·습도·강수·강수확률을 이용한 날씨 regime
- 삼수동과 철암동 간 풍속·방향 차이로 국지 공간 변화 표현
- LDAPS/GFS/KMA 간 속도·vector·방향 disagreement

### 사용 규칙

1. raw 파일을 직접 읽지 않고 `scripts/preprocess_kma_short_term_forecast.py` 산출물을 사용한다.
2. 파일명의 한글 Unicode는 NFC로 정규화한다.
3. `day,hour,forecast,value`와 source metadata에서 issue/valid time을 복원한다.
4. cutoff 이전에 이용 가능한 run만 선택한 wide를 `forecast_kst_dtm`으로 one-to-one 결합한다.
5. `kma_*_selected_issue_kst_dtm`, cutoff, lead, fill-source 열은 audit용으로 분리한다.
6. 결측 보간값을 쓰면 원값·filled 값·missing indicator를 구분하고 train/test에서 같은 규칙을 사용한다.

## 7. GEFS 사용법

### 보완 목적

GEFS는 deterministic LDAPS/GFS에 ensemble 맥락과 독립 source를 더한다.

- `geavg` 10/925/850 hPa U/V와 speed: ensemble mean 바람장
- surface gust: 고풍속·tail 조건
- `gespr` U/V와 component magnitude: member 간 성분 다양성 proxy
- 고도별 shear와 direction alignment: 대기 연직구조
- LDAPS50, GFS100, KMA10과의 source disagreement

### 사용 규칙

- `gefs_target_hour_wide.csv`를 `forecast_kst_dtm`으로 one-to-one 결합한다.
- 각 target은 자기 group의 `*_g1`, `*_g2`, `*_g3` 열만 받는 target-local 구성을 기본으로 한다.
- `gefs_leakage_audit.json`과 `gefs_full_calendar_audit.json`이 모두 `pass`인지 먼저 확인한다.
- `gespr_component_magnitude`는 실제 wind-speed ensemble 표준편차가 아니다.
- issue, source availability, cutoff margin, interpolation interval은 모델값이 아니라 audit·drift 확인용이다.

## 8. ECMWF 사용법

### deterministic wind

- G3에 10/925/850 hPa U/V·speed·direction sin/cos를 추가한다.
- LDAPS50max, GFS100, GEFS10과 speed difference, vector distance, alignment를 만든다.
- 2023-01-20 이전에는 값이 없으며 `2023-05-06/07`의 정확히 48시간은 archive/cutoff/horizon상 unavailable이다. 모두 `NaN`으로 유지한다.
- G1/G2에는 ECMWF-derived 피처가 노출되지 않도록 target별 feature list를 분리한다.

### thermodynamic extension

`t2m`, surface pressure, `t850`, `r850`을 다음 선택적 물리 맥락으로 변환한다.

- 건조 공기밀도: `rho = pressure / (287.05 × temperature_K)`
- density ratio와 density-equivalent wind: `speed × (rho / 1.225)^(1/3)`
- surface-minus-850 temperature contrast
- cold-humid intensity와 missing/coverage 상태

이 값은 forecast-time 물리 proxy다. ASOS D-2 기온·기압을 현재 target-time 공기밀도처럼 사용하지 않는다.

### ENFO extension

- control/pf member별 U/V, speed, direction sin/cos를 유지한다.
- member speed mean/std/min/max와 vector dispersion을 보조 피처로 만든다.
- 소수 member spread는 cut-out 확률, 고장 확률 또는 calibrated prediction interval이 아니다.
- deterministic과 동일한 source 시작·48시간 결측 계약을 지킨다.

## 9. ASOS/AWS와 station-NWP residual 사용법

### 9.1 ASOS/AWS는 현재 날씨가 아니라 과거 상태다

운영일 `D`를 예측할 때 기본적으로 `D-2 23:00 KST` 이하의 관측만 사용한다.

권장 피처:

- D-2/D-3 same-hour 값
- 과거 24/48/72시간 mean, median, std, min, max
- 최근 12시간과 이전 12시간의 차이로 만든 trend
- valid count와 missing rate
- 바람 U/V rolling과 circular direction persistence
- ASOS-AWS speed/vector disagreement

ASOS는 `encoding="cp949"`와 고정 38열/QC 계약을 사용한다. AWS는 고정 10열이며 이 export에는 QC 열이 없다. Dogye AWS pressure는 표준 피처에서 제외한다.

source age와 availability safety margin은 적격성·운영 drift를 확인하는 audit 값으로 보존하되 기본 날씨 predictor에는 넣지 않는다.

### 9.2 과거 관측으로 LDAPS/GFS를 보정한다

관측-NWP residual은 같은 과거 valid time의 관측과 가장 가까운 LDAPS/GFS 격자를 짝지어 만든다.

```text
historical_residual(t) = station_observation(t) - nwp_forecast_for_same_valid_time(t)
corrected_current = current_nwp + causal_rolling_stat(historical_residual)
```

권장 residual 피처:

- D-2/D-3 residual
- 24/72시간 residual mean·median·std·trend
- corrected-current 24/72시간 버전
- residual history count와 missing rate
- ASOS/AWS, LDAPS/GFS 조합별로 분리한 열

history window는 `D-2 23:00`에서 끝내며 관측과 과거 NWP, 현재 NWP 모두 cutoff 적격성을 확인한다. 전체 기간 고정 offset으로 축약하지 않는다.

### 9.3 station metadata와 QC

- station type/code와 observation time을 이용해 metadata validity interval에 as-of join한다.
- current station snapshot을 과거 전체에 일괄 적용하지 않는다.
- ASOS QC blank와 QC=0을 구분하고 QC=1/9는 unavailable로 처리한다.
- AWS `-99.7` pressure sentinel과 누락 timestamp를 0으로 바꾸지 않는다.
- missingness가 특정 연도나 test 기간만 식별하지 않는지 drift를 확인한다.

## 10. SCADA를 forecast-time 피처로 연결하는 방법

SCADA는 평가기간에 직접 쓸 수 없지만, 학습기간의 auxiliary label과 regime 정의에는 사용할 수 있다.

### 10.1 먼저 시간당 SCADA 요약을 만든다

터빈별 10분 자료를 명시적인 hour-end 규칙으로 집계한다.

- 발전량 또는 출력비의 mean/sum/quantile
- 풍속 mean/p50/p90/max/std
- 풍향 circular mean과 resultant strength
- 사용 가능한 turbine·record count와 coverage
- turbine별 편차와 group 내 max-min

이 요약은 학습 target 또는 진단용이며 test target hour에 직접 결합하지 않는다.

SCADA의 power/energy 단위와 10분 interval 의미를 먼저 확인하고 집계한다. 순간출력을 시간합으로 잘못 더하거나 interval energy를 다시 적분하지 않는다.

### 10.2 inference에서는 forecast-time proxy만 사용한다

SCADA에서 배운 관계를 다음 순서로 옮긴다.

1. cutoff-safe LDAPS/GFS/KMA/GEFS/ECMWF, D-2 station context, terrain/layout으로 SCADA hourly wind 또는 regime을 예측한다.
2. 학습 fold 안에서만 proxy model과 residual model을 적합한다.
3. validation/test에는 forecast-time 입력으로 계산된 proxy 또는 probability만 전달한다.
4. 실제 SCADA 풍속, 실제 출력 band, 실제 운전상태로 test row를 선택하지 않는다.

### 10.3 high-output proxy

학습기간 실제 출력 75%+ 여부는 classifier label 또는 평가 cohort로만 사용한다. inference feature는 다음 forecast-time 변수다.

- source별 speed, cubed speed, gust, vertical shear
- direction sin/cos와 source circular consensus
- terrain-direction·layout-direction interaction
- 최근 D-2 residual·wind persistence
- cold-humid/density context

확률은 outer-train 안의 inner-OOF 예측으로 만들고 실제 75%+ label 자체를 gate로 넘기지 않는다.

### 10.4 high-wind·stop/cut-out proxy

G3의 SCADA 기준은 hard threshold가 아니라 soft risk feature로 옮긴다.

- hourly mean wind `18 m/s+`: stop/cut-out onset risk
- hourly mean `20 m/s+`: strong risk
- hourly mean `21 m/s+`: very strong but sample-limited risk
- hourly p90/tail `22–23 m/s+`: tail stop/cut-out risk

NWP에서는 source별 speed와 source max/mean, gust, high-level wind, persistence를 이용해 이 위험을 연속값·확률로 근사한다. `21/22/23 m/s`를 넘었다는 이유만으로 발전량을 0으로 만들지 않는다. SCADA에 status code가 없으므로 해당 행은 “stop/curtailment/cut-out/fault-suspect”로 표현하고 확인된 고장이라고 부르지 않는다.

## 11. DEM·WorldCover·터빈 metadata 사용법

### 11.1 정적 값은 방향 interaction과 함께 쓴다

group별 고도 평균 같은 상수는 시간 변화가 없다. 다음처럼 forecast-time 풍향·풍속과 결합한다.

- forecast direction을 16개 sector lookup key로 변환
- group×sector×radius의 upwind elevation delta·slope·land-cover 조회
- `terrain_metric × forecast_speed`
- direction sector 경계의 불연속을 줄이기 위한 이웃 sector interpolation 또는 sin/cos smooth interaction

sector 선택에는 target-time SCADA 풍향이 아니라 cutoff-safe forecast 풍향을 사용한다.

### 11.2 터빈별 layout·wake proxy

터빈 좌표, hub height, rotor diameter, capacity를 이용해 forecast direction마다 다음을 계산할 수 있다.

- along-wind/cross-wind turbine distance
- upwind turbine count와 rotor-diameter 정규화 거리
- 예상 wake overlap/exposure의 smooth proxy
- turbine elevation/hub-height 차이
- source별 direction uncertainty와 exposure interaction

방향별 반응은 turbine마다 다를 수 있으므로 group 전체에 고정 W/WSW/SW penalty를 적용하지 않는다. turbine-level 값은 partial pooling 또는 group aggregation으로 발전량 target에 연결한다.

### 11.3 좌표와 raster 규칙

- 거리·경사 계산은 UTM 52N 같은 metric CRS에서 수행한다.
- DEM은 연속값 보간, WorldCover는 categorical nearest-neighbor 재투영을 사용한다.
- station/turbine 좌표 변경 이력은 확인된 validity interval만 적용한다.

## 12. 모델 입력 테이블 구성 순서

### 12.1 target-hour backbone

1. train은 label calendar, test는 submission calendar를 기준으로 시작한다.
2. `forecast_kst_dtm`을 KST datetime으로 정규화한다.
3. LDAPS 16 grids와 GFS 9 grids의 cardinality·중복을 검증한 뒤 target/group feature로 집계한다.
4. KMA, GEFS, station feature를 `forecast_kst_dtm` one-to-one으로 결합한다.
5. ECMWF는 G3 feature list에만 결합하고 source 시작 전/48시간 unavailable을 `NaN`으로 유지한다.
6. terrain sector는 `kpx_group + forecast direction sector + radius`로 many-to-one 조회한다.
7. train label과 SCADA-derived auxiliary label은 마지막에 붙이고 test에는 생성하지 않는다.

### 12.2 target별 feature isolation

- G1 모델에는 G1용 LDAPS/GFS/GEFS와 공통 KMA/station context를 사용한다.
- G2 모델에는 G2용 LDAPS/GFS/GEFS와 공통 KMA/station context를 사용한다.
- G3 모델에는 G3용 LDAPS/GFS/GEFS와 ECMWF/terrain/SCADA-proxy를 사용한다.
- 다른 target의 예보값을 쓰려면 공간적 공동상태라는 명확한 가설과 별도 이름을 두고, 기본 target-local 열과 섞지 않는다.

### 12.3 predictor에서 제외할 열

다음은 검증과 lineage에는 필요하지만 일반적인 날씨 predictor가 아니다.

- issue/available/cutoff datetime
- source URL, path, ETag, hash
- download/interpolation status
- calendar split, train/test marker
- raw file name과 parser state
- audit verdict와 violation count

모델 매트릭스와 함께 보존하되 feature list에서는 제외한다.

## 13. 권장 구축 우선순위

1. **기준층**: LDAPS/GFS의 target-local spatial summary와 학습기간 SCADA power/regime 진단을 먼저 고정한다.
2. **독립 forecast층**: KMA와 GEFS native/vector/vertical 피처를 추가한다.
3. **source-combination층**: speed difference, vector distance, circular consensus, source별 nonlinear MOS를 추가한다.
4. **causal observation층**: ASOS/AWS D-2 compact context와 station-NWP residual을 별도 block으로 추가한다.
5. **SCADA bridge층**: forecast-time 입력으로 latent SCADA wind, high-output, high-wind risk proxy를 cross-fit한다.
6. **정적 물리층**: terrain-direction, turbine-layout, hub/rotor, density/shear interaction을 추가한다.
7. **선택층**: ECMWF thermo/ENFO는 G3의 독립된 보조 block으로만 사용한다.
8. **차단층**: Open-Meteo는 provenance와 availability가 해결되기 전 사용하지 않는다.

각 층은 한 번에 하나씩 추가하고 동일한 시간분할에서 전체·target·fold·고풍속·고출력·missing application rate를 확인한다. 여러 source를 한꺼번에 합치면 어떤 데이터가 기존 LDAPS/GFS·SCADA를 실제로 보완하는지 분리할 수 없다.

## 14. 팀 전달 시 포함할 파일

외부 데이터만 복사하지 말고 다음을 한 묶음으로 전달한다.

- 이 문서와 `docs/external_data_usage_guide.md`
- `external_data/processed/data_catalog/` 전체
- 사용할 최종 `*wide.csv` 또는 `*features.csv`
- source별 inventory, report, leakage/full-calendar audit
- 해당 전처리 script와 script SHA-256 또는 git commit
- 원본을 함께 줄 경우 source URL, 수집일, 라이선스·출처표시 정보

기본 전달 묶음에서는 `checkpoints/`, cache, 임시 다운로드 조각을 제외한다. 원본 데이터 재배포 가능 여부는 KMA·NOAA·ECMWF·Copernicus·ESA·DACON의 현재 조건을 별도로 확인한다.

## 15. 최종 체크리스트

### 시간·누수

- [ ] target, issue, availability, observation time을 구분했다.
- [ ] 운영일의 다음 달력일 `00:00`을 같은 24시간 block에 포함했다.
- [ ] 모든 forecast source가 `D-1 14:00 KST` 이전에 이용 가능하다.
- [ ] ASOS/AWS는 D-2 이하 causal feature다.
- [ ] SCADA와 actual output band는 train-only label/diagnostic이다.

### 결합·피처

- [ ] LDAPS 16 grids, GFS 9 grids cardinality와 unique key를 확인했다.
- [ ] target-hour wide는 `forecast_kst_dtm` one-to-one join이다.
- [ ] U/V와 풍향 sin/cos를 보존하고 풍향 산술평균을 하지 않았다.
- [ ] source disagreement를 calibrated uncertainty라고 부르지 않는다.
- [ ] global constant source offset과 high-wind hard zero를 쓰지 않는다.
- [ ] terrain sector는 forecast-time direction으로 조회했다.

### 품질·재현성

- [ ] 데이터셋별 leakage/full-calendar audit가 `pass`다.
- [ ] QC 불량·sentinel·unavailable 시간을 0으로 채우지 않았다.
- [ ] ECMWF source 시작 전과 정확히 48개 unavailable 시간을 결측으로 유지했다.
- [ ] predictor와 audit metadata를 분리했다.
- [ ] file SHA-256, schema SHA-256, 전처리 script/hash를 기록했다.
- [ ] 새 파일이 추가·교체됐다면 `wind/bin/python scripts/build_data_catalog.py`로 카탈로그를 갱신했다.

## 16. 기준 문서

- 대회 cutoff·누수·평가: `docs/dacon_wind_competition_brief.md`
- 전체 external data 구조: `docs/external_data_usage_guide.md`
- 외부 데이터 수집·lineage: `docs/external_data_recommendations.md`
- 데이터 카탈로그: `docs/data_catalog.md`, `external_data/processed/data_catalog/`
- ASOS/AWS: `docs/asos_data_schema.md`, `docs/aws_data_schema.md`
- station metadata/QC: `docs/kma_station_metadata_and_quality.md`
- NWP bias: `docs/nwp_bias_diagnostics.md`
- SCADA-NWP 연결: `docs/scada_ldaps_gfs_relationship_diagnostics.md`
- SCADA regime: `docs/scada_operational_regime_findings.md`
- 터빈·지형·물리 피처: `docs/wind_turbine_physics_feature_research.md`
- G3 forecast-time 처리 원칙: `docs/g3_literature_backed_modeling_strategy.md`
- 기계 판독 데이터 의미: `semantic_layers/kjs-forecast-data-semantic-layer/`
