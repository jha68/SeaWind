# GBDT Weighted Ensemble Upgrade Plan V6 — External Forecast and Terrain

작성일: 2026-07-16
상태: Phase 4A 완료, Phase 5 gate 종료 (`CLOSED_NO_DETECTABLE_REGIME`)
외부 데이터 계획: `docs/external_data_modeling_plan.md`
Open-Meteo: V6 전면 제외

기준선:

- 내부 인과 anchor: `gbdt_weighted_ensemble_v3` — public `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`
- 팀 leaderboard benchmark: `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30` — public `0.6337835672`, exact file은 현재 `metadata_only`
- V5/V5.1 결론: 기존 inference feature만 사용한 correction은 Phase 3 허가 `0/3`; high-wind proxy는 탐지에는 강했지만 matched-control과 correction guard를 통과하지 못함

비교 역할은 `configs/gbdt_v6_anchor_registry.json`으로 분리한다.

```text
atomic_anchor_by_target   = Phase 1~2 target별 incumbent LGB component
family_anchor_by_target   = Phase 3 target×family incumbent component
composition_anchor        = gbdt_weighted_ensemble_v3
team_benchmark            = NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30
```

Team benchmark는 exact artifact가 없으므로 문맥에만 사용하고 승격·diversity 판정에는 사용하지 않는다. Phase 1 parity는 `composition_anchor`가 아니라 정확한 `atomic_anchor_by_target`과 비교한다. 공식 metric은 `1e-12`, 원시 OOF/submission prediction은 cross-runtime 부동소수점 잡음만 허용하는 `1e-9 kWh` 절대 허용오차를 사용한다.

현재 V3 anchor mapping은 다음으로 동결한다.

| Target | Atomic LGB anchor | LGB slot | Cat family anchor | XGB family anchor |
|---|---|---:|---|---|
| G1 | `lgb_spatial_l1_mixed_a225_b025_v3` | 0.20 | `cat_group3_target_composed_v3` | `xgb_group3_target_composed_v3` |
| G2 | `lgb_spatial_l1_mixed_a225_b025_v3` | 0.50 | `cat_group3_target_composed_v3` | `xgb_group3_target_composed_v3` |
| G3 | `lgb_spatial_l1_mixed_a225_b025_v3` | 0.05 | `cat_group3_target_composed_v3` | `xgb_group3_target_composed_v3` |

> 이 문서는 V6 실행 순서·run budget·승격 기준·정보획득형 제출 질문과 실제 실행 결과를 함께 기록한다. Phase 0~4A까지 local-only 실행했으며 외부데이터 provenance 승인 전 제출 파일 생성과 실제 제출은 금지한다.

## 1. V6 핵심 가설

V5의 실패는 FiCR 개선 여지가 없어서가 아니라, 기존 GFS/LDAPS·base prediction만으로 실제로 고칠 row를 시간 밖에서 식별하지 못했기 때문이다. V6는 모델 family나 global alpha를 다시 탐색하지 않고 새로운 관측 가능한 정보원을 추가한다.

우선 가설은 다음과 같다.

1. GEFS ensemble mean은 기존 deterministic NWP의 bias를 보완한다.
2. GEFS spread와 source disagreement는 2024-01-like shared hard regime 및 FiCR boundary failure를 더 잘 탐지한다.
3. KMA 단기예보는 태백 국지 forecast의 독립 source로서 G1/G2에 추가 신호를 제공한다.
4. ASOS/AWS D-2와 station–NWP residual은 최근 NWP bias persistence를 제공한다.
5. ECMWF vertical wind·thermo·ENFO는 G3의 고풍속·안정도·불확실성 regime을 보완한다.
6. Terrain-direction interaction은 같은 예보 풍속에서도 위치·풍향별 발전 차이를 설명한다.

## 2. V5에서 유지할 closure

다음 실제 제출 기반 closure를 그대로 유지한다.

```text
G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND
  status = CLOSED_BY_ACTUAL
  incumbent = LGB Mixed 50%

G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.25

G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.75
```

V6에서 허용되는 reopening은 새 external feature lineage를 사용한 component replacement 또는 inference-safe conditional mechanism뿐이다. 다음은 금지한다.

- G2 LGB global 제거·대폭 축소 재실험
- G2 Cat alpha fine sweep
- G3 XGB alpha fine sweep
- 외부 feature와 alpha sweep을 동시에 변경한 후보
- Open-Meteo feature나 Open-Meteo와의 blend
- 신규 시계열 architecture를 같은 V6에서 동시 도입

## 3. Phase별 요약

V6는 총 7개 Phase다.

| Phase | 목적 | 최대 신규 forecast 학습 | 기타 실행 | 실제 제출 |
|---|---|---:|---:|---:|
| 0 | provenance·cutoff·license gate | 0 | source audit | 0 |
| 1 | feature contract·join·control parity | 1 | schema/drift audit | 0 |
| 2 | LGB standalone atomic screening | 11 | paired·ECMWF matched evaluation | 0 |
| 3 | nested-stage family·combination 확인 | 15 | candidate gate | 0 |
| 4 | external regime·residual 후보 | 3 | base/external detector fit 최대 12 | 0 |
| 5 | forward-nested composition·confirmation | 6 | composition 16~30 | 0 |
| 6 | 정보획득형 public 확인 | 0 | 제출 결과 해석 | 3~5 |
| **최대 합계** | gate 미적용 상한 | **36** | gate로 축소 | **3~5** |

Phase 2 survivor가 적으면 Phase 3~5 run 수는 자동으로 줄인다. `36`은 F2/F3 family 대상이 다르고 모든 matched control과 category-capped combination이 열린 경우의 상한이다. 하나의 source block이 gate를 통과하지 못하면 조합 실험으로 구제하지 않는다. 사전 catalog에 정의된 최대 2개 family rescue slot만 예외이며 정성 판단으로 열 수 없다.

## 4. Phase 0 — Compliance and provenance gate

신규 forecast 학습: **0개**

### 필수 검증

- GEFS·ECMWF source URL, issue, Last-Modified, ETag, SHA256와 cutoff 재검산
- Availability evidence를 provider object timestamp, immutable historical log, provider-documented publication time/release schedule, unverified assumed delay, issue-without-publication-evidence로 분류
- GEFS `cutoff - 1h`에서 source selection 전체를 재실행하고 earlier issue fallback·feature·prediction 민감도 계산
- KMA selected issue와 cutoff 재검산
- ASOS/AWS D-2 boundary와 D-1 10:00 availability 재검산
- Station–NWP residual의 observation·historical NWP·current NWP cutoff 재검산
- Historical residual NWP가 해당 과거 valid time의 own operational cutoff 전에 선택된 operational forecast인지 검증
- DEM·WorldCover raw tile hash·Last-Modified·license 확인
- 외부 feature에서 actual generation·SCADA·target-time observation 열 부재 확인
- Open-Meteo 파일명·열·경로가 V6 contract에 없음을 검사
- Source별 U/V 부호·단위·풍향 round trip과 product/grid/issue-cycle/lead/variable roster drift 검사

### 팀원에게 받을 재현 패키지

- 카탈로그가 참조하는 다운로드·전처리·audit script 15개
- KMA 단기예보 원본 42개
- Python dependency lock과 source repository commit
- 제공기관별 attribution·license 문서
- 실행 명령과 artifact hash manifest
- 연도·최소 cutoff margin·missing/fallback·hard cohort·test 표본의 raw-to-feature spot reconstruction 결과

### Gate

Availability evidence enum과 결과는 다음으로 고정한다.

```text
PROVIDER_OBJECT_TIMESTAMP
IMMUTABLE_HISTORICAL_LOG
PROVIDER_DOCUMENTED_PUBLICATION_TIME
PROVIDER_DOCUMENTED_RELEASE_SCHEDULE
UNVERIFIED_ASSUMED_DELAY
ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE
```

앞의 네 등급은 공식 문서·version hash·보수적 availability와 strict cutoff를 모두 통과해야 provider-grade가 된다. 뒤의 두 등급은 `BLOCKED_PROVENANCE`다.

시간·source·hash·license 위반은 `BLOCKED_LEAKAGE` 또는 `BLOCKED_PROVENANCE`로 닫는다. Historical NWP가 current cutoff 전에는 공개됐지만 해당 valid time의 own operational cutoff를 위반하면 `BLOCKED_MOS_CAUSALITY`로 분리하고 station MOS block에서 제외한다. Script가 없더라도 final audited artifact로 local 분석은 가능하지만 Phase 6 제출 catalog에는 들어갈 수 없다.

GEFS margin이 1시간보다 작다는 사실만으로 자동 차단하지 않는다. Provider-grade availability evidence가 strict cutoff를 통과하면 적격이고, `cutoff - 1h` 재선택 결과가 아래를 모두 만족하면 `PASS_STABLE`, 아니면 `WARN_SENSITIVE`다.

```text
earlier-issue fallback unavailable row = 0
abs(official total delta) < 0.0003
abs(FiCR delta) < 0.0006
prediction-volume relative delta <= 0.05
feature-missingness absolute delta <= 0.01
```

`WARN_SENSITIVE`는 primary/final candidate로 승격하지 않는다. Phase 6에서 PASS_STABLE 제출 뒤 정보획득형 최대 1개만 허용하며 public 결과로 상태를 사후 변경하지 않는다.

## 5. Phase 1 — Integration contract and control

신규 forecast 학습: **1개**

Run:

```text
gbdt_v6_lgb_external_control
```

외부 loader와 timestamp normalization을 거치지만 신규 feature는 추가하지 않는다. 다음이 anchor registry의 target별 atomic LGB incumbent와 일치해야 한다.

- OOF key `48,265`행과 fingerprint
- fold별 actual과 prediction alignment
- feature order와 기존 feature hash
- objective와 sample weighting
- submission schema와 clip
- 공식 total, 1-nMAE, FiCR의 numerical tolerance `1e-12`
- 원시 OOF·submission prediction의 absolute tolerance `1e-9 kWh`
- 동일 U/V internal speed absolute tolerance `1e-6 m/s`, provider-rounded speed tolerance `max(0.05 m/s, 1%)`
- 풍속 `>=0.5 m/s`의 direction round-trip circular tolerance `0.1°`

Control parity가 실패하면 Phase 2를 시작하지 않는다.

Feature contract에는 다음 block과 hash를 고정한다.

```text
gefs_mean
gefs_spread
gefs_cross_source
kma_safe
station_d2_compact
station_mos_compact
terrain_direction
ecmwf_det_g3
ecmwf_thermo_g3
ecmwf_enfo_g3
```

`configs/gbdt_v6_candidate_catalog.json`은 `promotion_key = target + block_id`, target scope, standalone allowlist, anchor ID, selection metric, tie-break, family rescue cap을 결과 전에 고정한다. `configs/gbdt_v6_artifact_manifest.json`은 모든 config·evaluation·decision artifact의 canonical path와 역할을 고정한다.

Standalone schema hash는 다음 disjointness도 고정한다.

```text
ECMWF thermo block: deterministic·ENFO feature 0개
ECMWF ENFO block: deterministic·thermo feature 0개
ECMWF deterministic block: thermo·ENFO feature 0개
GEFS spread block: mean feature 0개
GEFS cross-source block: raw GEFS mean feature 0개
```

Join key와 사전 허용된 availability flag만 block 간 공통으로 둘 수 있다.

## 6. Phase 2 — LGB standalone atomic source screening

신규 forecast 학습: **최대 11개**

| Run | Scope | 질문 |
|---|---|---|
| `gbdt_v6_lgb_gefs_mean` | G1/G2/G3 | 독립 ensemble mean 자체가 유효한가 |
| `gbdt_v6_lgb_gefs_spread` | G1/G2/G3 | GEFS spread 자체가 독립 신호를 주는가 |
| `gbdt_v6_lgb_gefs_cross_source` | G1/G2/G3 | GEFS cross-source disagreement 자체가 유효한가 |
| `gbdt_v6_lgb_kma_safe` | G1/G2/G3 | 국내 국지예보가 독립 신호를 주는가 |
| `gbdt_v6_lgb_station_d2` | G1/G2/G3 | 최근 실제 기상 persistence가 유효한가 |
| `gbdt_v6_lgb_station_mos` | G1/G2/G3 | 과거 NWP bias persistence가 유효한가 |
| `gbdt_v6_lgb_terrain_direction` | G1/G2/G3 | 예보 풍향×지형 interaction이 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_det` | G3 | ECMWF vertical wind가 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_thermo` | G3 | ECMWF thermo 자체가 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_enfo` | G3 | ECMWF compact member diversity 자체가 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_matched_control` | G3 | ECMWF 가용 training row만 사용한 base는 어떻게 변하는가 |

각 candidate는 incumbent backbone에 standalone block 하나만 추가한다. `gefs_cross_source`는 차이 계산에 GEFS mean을 내부적으로 사용해도 raw mean feature를 함께 노출하지 않는다. `spread/mean`, ECMWF–GEFS disagreement, deterministic–ENFO disagreement처럼 두 신규 block이 필요한 interaction은 Phase 3로 미룬다. GEFS, KMA, station, terrain을 한 번에 넣거나 deterministic을 thermo/ENFO에 자동 포함한 모델은 Phase 2에 없다.

ECMWF run은 다음 세 비교를 기록한다.

1. 전체 training row의 base vs 동일 row에서 결측을 유지한 candidate
2. ECMWF available training row만 사용한 matched base vs 동일 row의 candidate
3. Candidate availability flag 포함 vs 제외

G3 validation은 이미 2023-07-01 이후이므로 `2023-01-20` 이후 common validation delta는 descriptive only다. G1/G2에는 ECMWF 열을 노출하지 않는다.

### Forward-nested selection topology

Atomic fits는 frozen fold에 대해 미리 만들 수 있지만 selection interface는 해당 outer label을 읽지 않는다.

```text
F2 survivor·target scope·family target·combination component
  = F1 결과만으로 선택

F3 survivor·target scope·family target·combination component
  = F1+F2 결과만으로 선택

full-OOF refit
  = test inference용, score는 descriptive only
```

F2 resolved catalog는 `configs/gbdt_v6_stage_f2_catalog.json`, F3 resolved catalog는 `configs/gbdt_v6_stage_f3_catalog.json`으로 outer 평가 전에 각각 고정한다. Held-out label mutation은 survivor 목록, target scope, family target, component set, fitted artifact hash, outer prediction을 바꾸지 않아야 한다.

Block-level 승격은 F1에서 F2 대상으로 선택되고 F1+F2에서 F3 대상으로 다시 선택된 `promotion_key`만 받을 수 있다. F3에서 처음 선택된 block은 `EXPLORATORY_NEXT_LINEAGE`로 기록한다. Stage마다 다른 component를 선택하는 composition은 개별 block confirmation이 아니라 selection-policy 성능으로 평가한다.

근거의 의미는 다음처럼 구분한다.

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

F2가 F3 선택에 사용된 뒤 같은 block의 F2+F3 평균을 독립 confirmation으로 해석하지 않는다.

## 7. Phase 3 — Nested-stage family confirmation and combinations

신규 forecast 학습: **최대 15개**

### 현재 실행 wave: Phase 3A reduced family transfer

Phase 2 결과에 따라 첫 실행 wave는 G3 ECMWF deterministic/ENFO의 CatBoost·XGBoost 이전성만 확인한다. 주 가설 6개와 내부 matched-history sensitivity fit 4개, 총 fit artifact 최대 10개로 동결했다. GEFS, KMA, station, terrain, ECMWF 조합과 alpha/objective 변경은 이번 wave에서 닫는다. 상세 계약은 `docs/superpowers/specs/2026-07-17-gbdt-v6-phase3a-family-transfer-design.md`와 `configs/gbdt_v6_phase3a_execution_catalog.json`을 따른다.

실행 결과는 direct family transfer `0/4`, conditional-only `2/4`였다. CatBoost det/ENFO는 matched feature-only delta가 양수였지만 full-history와 hard cohort가 크게 악화해 direct branch를 닫았다. XGBoost det/ENFO는 matched F2/F3와 full F3가 양수였으나 fixed global slot이 음수였고 hard-cohort guard가 실패해 Phase 4 conditional detector 입력으로만 유지한다. 우선순위는 fixed-slot 손실이 가장 작은 XGB ENFO, 다음 XGB deterministic이다.

해당 outer stage의 earlier-history selection에서 생존한 target×block만 사용한다.

### Family confirmation: 최대 8개 + ECMWF matched controls 최대 2개

- F2: F1이 선택한 최고 GEFS·non-GEFS target×block mapping을 CatBoost와 XGBoost에서 확인 — 최대 4개
- F3: F1+F2가 선택한 mapping을 CatBoost와 XGBoost에서 확인 — 최대 4개
- F2/F3 mapping과 artifact hash가 같으면 기존 fit을 재사용
- ECMWF가 선택되면 CatBoost·XGBoost 각각 동일 training row의 family matched control을 최대 1개 재사용

Family 확인은 동일 backbone, incumbent alpha, incumbent weighting을 사용한다. 새 objective나 alpha를 함께 바꾸지 않는다.

F2/F3 union이 예산을 넘으면 결과를 본 뒤 임의로 줄이지 않고 다음 순서를 적용한다.

1. 두 stage 모두에서 선택된 후보
2. 더 많은 target에서 선택된 후보
3. candidate catalog의 source priority
4. 더 단순한 block

### Pre-frozen combination: 최대 5개

Combination template는 결과 전에 catalog에 기록하고, inner-history survivor만 사용해 다음 category cap 안에서 실행한다.

- GEFS 내부 조합 최대 2개: mean+spread, mean+cross-source, mean+spread+cross-source 중 선택
- ECMWF 내부 조합 최대 2개: det+thermo, det+ENFO, det+thermo+ENFO 중 선택
- Cross-source 조합 최대 1개: GEFS+KMA, GEFS+station, terrain+GEFS-direction 중 선택

해당 target에서 구성요소가 모두 atomic gate를 통과한 경우만 실행한다. 조합이 개별 survivor보다 나빠도 feature를 사후 제거한 새 변형을 같은 phase에 추가하지 않는다. Terrain+GEFS-direction은 Phase 2 incumbent-direction terrain과 다른 명시적 combination lineage다.

### 제한적 family rescue

최대 2개 slot만 허용하며 위 family confirmation 최대 8개 예산을 소비한다. LGB material score는 실패했지만 integrity·distribution guard를 통과하고 inner-history fixed-slot delta 또는 hard-cohort diversity evidence가 양수인 후보만 대상이다. 정성적인 물리 기대, 전체 OOF 결과, outer label은 rescue 근거가 될 수 없다.

## 8. Phase 4 — External regime and residual track

신규 forecast 학습: **최대 3개**
Diagnostic detector fit: **최대 12개 — base/external 최대 6쌍**

### Detector 질문

- GEFS spread와 source disagreement가 shared hard state를 탐지하는가
- G1/G2 2024-01-like overprediction을 calendar month 없이 탐지하는가
- G2 event-like state를 NWP uncertainty와 station bias로 탐지하는가
- G3 high-wind/thermo regime에서 residual sign을 구분하는가
- near-8 recoverable failure loss capture가 V5 대비 개선되는가

Label·cap·migration은 V5 metric 계약을 재사용하되 external allowlist와 evidence hash를 새로 동결한다. 각 질문은 동일 label, fold, negative matching, operating budget을 쓰는 아래 paired fit으로 평가한다.

```text
Detector A = V5 inference-safe features only
Detector B = Detector A + frozen external block
```

Detector strong gate:

```text
binary ROC-AUC >= 0.75
PR-AUC lift >= 1.5
each held-out block AUC >= 0.65
top-10% cap-matched FiCR loss capture >= 25%
paired AUC 또는 top-10% FiCR-loss-capture delta > 0
primary incremental metric의 paired uncertainty lower bound > 0
temporal transfer PASS
```

Paired uncertainty는 동일 held-out 날짜를 block으로 하는 `1,000`회 paired day-block bootstrap, 고정 seed `20260716`, percentile `95%` interval로 계산한다. Primary incremental metric의 lower bound가 `0`을 초과해야 한다.

`+0.02 AUC`, `+5%p capture` 같은 숫자를 결과 확인 후 추가하지 않는다. Material incremental threshold를 사용할 경우 Phase 1 metric contract에서 근거와 함께 동결한다. Strong gate와 oracle-gap 조건을 모두 통과한 target만 capped residual candidate 1개를 학습한다. 최대 G1/G2/G3 각 1개다. V5.1에서 실패한 high-wind constant correction을 external feature 없이 다시 실행하지 않는다.

### Phase 4A 실행 결과 — G3 ECMWF paired detector

Phase 3A의 `CONDITIONAL_ONLY` XGBoost ENFO/deterministic 두 후보만 사용해 cap 2%의 over/under 네 branch를 실행했다. Detector A는 V5 inference-safe feature, Detector B는 같은 feature에 해당 ECMWF raw block을 추가했다. 평가 population은 G3 official row이면서 ECMWF가 실제 가용한 6,877행이고, `F1 -> F2`, `F1+F2 -> F3`로 평가했다.

| Branch | External mean AUC | Mean AUC Δ | F2 capture Δ | F3 capture Δ | Paired bootstrap 95% CI | Decision |
|---|---:|---:|---:|---:|---:|---|
| `g3_enfo_over_cap2` | 0.4681 | +0.0238 | -0.0026 | +0.0202 | [-0.0480, +0.0186] | CLOSED |
| `g3_enfo_under_cap2` | 0.5866 | -0.0207 | -0.0193 | +0.0157 | [-0.0308, +0.0135] | CLOSED |
| `g3_det_over_cap2` | 0.5333 | +0.0889 | -0.0216 | +0.0729 | [-0.0838, +0.0215] | CLOSED |
| `g3_det_under_cap2` | 0.6049 | -0.0024 | -0.0334 | -0.0022 | [-0.0402, -0.0022] | CLOSED |

Strong pass는 `0/4`다. 가장 높은 평균 AUC도 0.6049로 0.75 기준과 거리가 있고, 모든 branch에서 held-out capture delta가 두 fold에 걸쳐 같은 방향을 유지하지 못했으며 bootstrap lower bound도 0 이하였다. ECMWF candidate의 standalone 개선은 확인됐지만, 현재 linear detector와 frozen inference feature로 “언제 교체할지”를 안정적으로 식별하지 못했다. 따라서 결과를 보고 cap·label·feature를 추가하지 않고 Phase 5를 닫는다.

실행 중 V5 공용 `_recoverable_values`가 direction label에는 over/under mask를 적용하면서 actual-weighted recoverable value에는 mask를 적용하지 않는 계약 오류를 발견했다. 공용 함수에서 반대 방향 loss value를 0으로 만드는 회귀 테스트와 수정을 적용했고, Phase 4A 산출물은 수정 후 전부 재계산했다. 최종 row score에서 `(loss_value > 0) == direction_label` 불일치는 0행이다.

## 9. Phase 5 — Forward-nested composition and confirmation

신규 confirmation 학습: **최대 6개**
Deterministic composition: **16~30개**

현재 상태: **실행하지 않음**. Phase 4A strong pass가 0개이므로 `configs/gbdt_v6_composition_catalog.json`과 stage catalog를 새로 열지 않는다. 아래 내용은 향후 독립 가설이 strong gate를 통과할 때만 사용하는 동결 절차다.

모든 outer 결과 전에 `configs/gbdt_v6_composition_catalog.json`에 허용 template와 selection rule을 고정한다. Resolved component set은 F2 평가 전 `configs/gbdt_v6_stage_f2_catalog.json`, F3 평가 전 `configs/gbdt_v6_stage_f3_catalog.json`에 각각 고정한다.

- allowed component template와 category cap
- target scope
- global·conditional weight grid
- gate threshold
- correction cap
- selection objective와 tie-break
- evaluation key와 source artifact hash

평가 구조:

```text
F1 optimize -> F2 evaluate
F1+F2 optimize -> F3 evaluate
F1 = discovery-only
```

여기서 optimize는 weight뿐 아니라 해당 stage의 component choice와 target scope를 포함한다. F2 component choice는 F1만, F3 component choice는 F1+F2만 사용한다. Full-OOF 결과로 component set을 다시 고른 score는 descriptive다.

각 target의 외부 LGB survivor는 anchor registry의 기존 LGB slot weight를 그대로 유지한 fixed-slot replacement로 먼저 평가한다. G2는 LGB Mixed 50% slot을 유지하며 family 제거로 해석하지 않는다. Component-level delta와 fixed-slot portfolio delta를 모두 통과한 뒤에만 weight grid를 연다.

최종 survivor는 다음 확인을 받는다.

- stochastic model: seed 42·2026
- deterministic fitted policy: expanding·recent-12-month window
- static/fully deterministic policy: day-block bootstrap와 adjacent threshold sensitivity
- test source coverage·missingness·volume·clipping audit

## 10. 승격 기준

승격 단위는 `promotion_key = target + block_id`다. 한 학습 run의 세 target 결과를 하나의 decision으로 합치지 않는다. Source family는 `GEFS`, `KMA`, `station`, `terrain`, `ECMWF`로 고정하고 target×source family마다 `SURVIVE_DIRECT` 최대 1개와 `DIVERSITY_ONLY` 최대 1개만 허용한다. 여러 후보가 통과하면 catalog에 동결된 primary metric, FiCR, 단순 block 순으로 F3 평가 전에 선택한다.

Atomic target×block은 다음을 만족해야 한다.

1. F3 component official total delta `>= +0.0003` 또는 F3 FiCR delta `>= +0.0006`
2. 해당 target 1-nMAE·hard-cohort·volume·clipping guard 통과
3. F2 primary delta 방향 양수; F1은 discovery evidence로만 사용
4. F3 fixed-slot portfolio delta가 양수이거나, `DIVERSITY_ONLY`이면 F3 nested fixed-slot/blend delta가 양수
5. Untouched target prediction이 anchor와 byte-identical

Independent block의 F2+F3 mean·robust는 descriptive stability guard로만 기록하고 primary material gain 판정에는 사용하지 않는다.

Portfolio composition은 candidate와 anchor를 같은 F2/F3 key에서 비교하고 다음을 만족해야 한다.

1. `nested_target_robust = mean(F2, F3 target scores) - 0.3 × std(F2, F3 target scores)`로 계산한 delta `>= -0.0005`
2. Nested mean official total delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
3. 1-nMAE guard와 actual-weighted FiCR migration net positive
4. Worst target delta `>= -0.0010`
5. Worst hard cohort delta `>= -0.0020`
6. F2/F3 두 outer evaluation에서 방향 일치
7. Prediction volume 5% 초과 WARN, 10% 초과 reject
8. Feature missingness·range·source coverage shift가 frozen contract 내에 있음
9. Open-Meteo 열 0개와 Open-Meteo lineage 0개
10. Submission 단계에서 모든 source가 `ELIGIBLE_FOR_SUBMISSION`

Portfolio composition의 F2+F3 값은 각 stage가 이전 history만 사용해 component와 weight를 고른 prequential selection-policy evidence다. 이 값으로 새 atomic block을 독립 승격하지 않는다.

총점이 중립인 후보는 다음 조건에서 diversity component로만 보관한다.

- near-8 official row의 weighted FiCR class disagreement가 material
- hard cohort residual correlation이 incumbent family보다 충분히 낮음
- nested blend에서 실제 delta가 양수

## 11. Phase 6 — 정보획득형 public 제출

실제 제출: **3~5개**

제출 우선순위는 사전에 다음 질문으로 고정한다.

| 순서 | 제출 후보 | 확인할 질문 |
|---:|---|---|
| 1 | 최고 GEFS isolated candidate | 외부 operational ensemble의 public transfer가 존재하는가 |
| 2 | 최고 non-GEFS isolated candidate | GEFS와 다른 mechanism이 독립적으로 이전되는가 |
| 3 | G3 ECMWF target-only candidate | matched-training에서 분리한 ECMWF feature 이득이 public G3에도 이전되는가 |
| 4 | 최고 nested combined candidate | atomic 이득이 조합에서도 보존되는가 |
| 5 | external-regime residual candidate | FiCR 개선이 실제 public에서 재현되는가 |

각 제출은 아래를 제출 전에 registry에 기록한다.

- anchor와 정확히 다른 target·timestamp 범위
- 예상 total, 1-nMAE, FiCR 방향
- 성공·중립·실패 각각이 닫거나 여는 가설
- prediction delta correlation과 lineage
- source provenance status

동일 prediction-delta cluster와 이미 답한 질문을 반복 제출하지 않는다.

`WARN_SENSITIVE` source를 쓰는 후보는 위 표의 primary 순번을 차지하지 않는다. 모든 PASS_STABLE 정보 질문 뒤 별도 aggressive queue에서 최대 1개만 제출할 수 있고, public 점수는 source 상태나 최종 champion 자격을 사후 변경하지 않는다.

## 12. 필수 산출물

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
reports/analysis_runs/gbdt_v6_phase4a_paired_operating_points.csv
reports/analysis_runs/gbdt_v6_phase4a_paired_row_scores.csv
reports/analysis_runs/gbdt_v6_phase4a_paired_bootstrap.csv
reports/analysis_runs/gbdt_v6_external_nested_composition.csv
reports/analysis_runs/gbdt_v6_external_confirmatory_results.csv
reports/gbdt_v6_candidate_decisions.json
reports/gbdt_v6_phase4a_decisions.json
reports/gbdt_v6_phase4a_report_ko.md
reports/gbdt_v6_composition_decisions.json
reports/submissions/gbdt_v6_submission_registry.csv
reports/submissions/gbdt_v6_submission_registry.json
```

`configs/*catalog.json`은 다음 stage가 소비하는 frozen input이고 `reports/*decisions.json`은 평가 결과다. 같은 catalog 파일명을 config와 report에서 다른 의미로 사용하지 않는다. Dashboard/main에는 provenance·availability gate, source coverage, component/fixed-slot atomic delta, ECMWF matched-training sensitivity, stage selection, FiCR class disagreement, paired external-regime detectability, nested composition, confirmation 상태와 submission question을 표시한다.

## 13. 중단 조건과 완료 정의

중단 조건:

- cutoff·hash·license 또는 OOF key integrity 실패
- control parity 실패
- train/test timestamp join에서 row loss·duplication 발생
- Historical station residual에 past valid time의 operational cutoff 뒤 NWP 또는 analysis/reforecast가 포함됨
- Held-out label mutation으로 survivor·target scope·family target·component set·fitted hash·outer prediction이 변경됨
- source block의 test missingness가 frozen range 이탈
- atomic source가 material·diversity gate 모두 실패
- ECMWF matched-training control 대비 feature 이득 없음 또는 availability sensitivity 방향 불안정
- external detector가 동일 조건 base-only detector·temporal transfer gate를 통과하지 못함
- nested target·hard-cohort·volume guard 실패
- Open-Meteo 열 또는 lineage 발견
- 제출 후보의 재현 패키지 미완성

V6 완료는 외부 feature를 모두 넣은 모델을 만드는 것이 아니다. 각 source가 제공하는 추가 정보가 실제 OOF와 FiCR에서 무엇인지 분리하고, 새로운 정보가 있는 block만 family 확인과 nested composition으로 전달해야 한다. 마지막 public 제출은 높은 local 점수 순서가 아니라 외부 source의 transfer와 FiCR 개선 메커니즘을 최대한 구분하는 순서로 수행한다.

<!-- GBDT_V6_CORE_CLOSEOUT_START -->
## Core closeout

- Core status: `COMPLETE / RETAIN_V3`
- Recommended run: `gbdt_weighted_ensemble_v3`
- Phase 4A strong pass: `0`
- Phase 5: `NOT_OPENED_BY_GATE`
- Phase 6: `BLOCKED_NO_SURVIVOR_AND_PROVENANCE`
- Final submission: `null`
- Final weights: `null`
<!-- GBDT_V6_CORE_CLOSEOUT_END -->
