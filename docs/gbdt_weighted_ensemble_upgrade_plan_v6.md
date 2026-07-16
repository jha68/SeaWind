# GBDT Weighted Ensemble Upgrade Plan V6 — External Forecast and Terrain

작성일: 2026-07-16
상태: 설계 확정, 실행 전
외부 데이터 계획: `docs/external_data_modeling_plan.md`
Open-Meteo: V6 전면 제외

기준선:

- 내부 인과 anchor: `gbdt_weighted_ensemble_v3` — public `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`
- 팀 leaderboard benchmark: `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30` — public `0.6337835672`, exact file은 현재 `metadata_only`
- V5/V5.1 결론: 기존 inference feature만 사용한 correction은 Phase 3 허가 `0/3`; high-wind proxy는 탐지에는 강했지만 matched-control과 correction guard를 통과하지 못함

> 이 문서는 V6 실행 순서·run budget·승격 기준·정보획득형 제출 질문을 정의한다. 코드 개발, 학습, 제출 파일 생성, 실제 제출은 아직 시작하지 않는다.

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
| 2 | LGB atomic source screening | 10 | paired evaluation | 0 |
| 3 | survivor family·combination 확인 | 7 | candidate gate | 0 |
| 4 | external regime·residual 후보 | 3 | detector fit 최대 6 | 0 |
| 5 | forward-nested composition·confirmation | 6 | composition 16~30 | 0 |
| 6 | 정보획득형 public 확인 | 0 | 제출 결과 해석 | 3~5 |
| **최대 합계** | gate 미적용 상한 | **27** | gate로 축소 | **3~5** |

Phase 2 survivor가 적으면 Phase 3~5 run 수는 자동으로 줄인다. 하나의 source block이 gate를 통과하지 못하면 조합 실험으로 구제하지 않는다.

## 4. Phase 0 — Compliance and provenance gate

신규 forecast 학습: **0개**

### 필수 검증

- GEFS·ECMWF source URL, issue, Last-Modified, ETag, SHA256와 cutoff 재검산
- KMA selected issue와 cutoff 재검산
- ASOS/AWS D-2 boundary와 D-1 10:00 availability 재검산
- Station–NWP residual의 observation·historical NWP·current NWP cutoff 재검산
- DEM·WorldCover raw tile hash·Last-Modified·license 확인
- 외부 feature에서 actual generation·SCADA·target-time observation 열 부재 확인
- Open-Meteo 파일명·열·경로가 V6 contract에 없음을 검사

### 팀원에게 받을 재현 패키지

- 카탈로그가 참조하는 다운로드·전처리·audit script 15개
- KMA 단기예보 원본 42개
- Python dependency lock과 source repository commit
- 제공기관별 attribution·license 문서
- 실행 명령과 artifact hash manifest

### Gate

시간·source·hash·license 위반은 `BLOCKED_LEAKAGE` 또는 `BLOCKED_PROVENANCE`로 닫는다. Script가 없더라도 final audited artifact로 local 분석은 가능하지만 Phase 6 제출 catalog에는 들어갈 수 없다.

## 5. Phase 1 — Integration contract and control

신규 forecast 학습: **1개**

Run:

```text
gbdt_v6_lgb_external_control
```

외부 loader와 timestamp normalization을 거치지만 신규 feature는 추가하지 않는다. 다음이 V3 LGB incumbent와 일치해야 한다.

- OOF key `48,265`행과 fingerprint
- fold별 actual과 prediction alignment
- feature order와 기존 feature hash
- objective와 sample weighting
- submission schema와 clip
- 공식 total, 1-nMAE, FiCR의 numerical tolerance `1e-12`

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

## 6. Phase 2 — LGB atomic source screening

신규 forecast 학습: **최대 10개**

| Run | Scope | 질문 |
|---|---|---|
| `gbdt_v6_lgb_gefs_mean` | G1/G2/G3 | 독립 ensemble mean 자체가 유효한가 |
| `gbdt_v6_lgb_gefs_mean_spread` | G1/G2/G3 | spread가 mean 위에 추가 이득을 주는가 |
| `gbdt_v6_lgb_gefs_disagreement` | G1/G2/G3 | cross-source disagreement가 hard regime을 설명하는가 |
| `gbdt_v6_lgb_kma_safe` | G1/G2/G3 | 국내 국지예보가 독립 신호를 주는가 |
| `gbdt_v6_lgb_station_d2` | G1/G2/G3 | 최근 실제 기상 persistence가 유효한가 |
| `gbdt_v6_lgb_station_mos` | G1/G2/G3 | 과거 NWP bias persistence가 유효한가 |
| `gbdt_v6_lgb_terrain_direction` | G1/G2/G3 | 예보 풍향×지형 interaction이 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_det` | G3 | ECMWF vertical wind가 유효한가 |
| `gbdt_v6_lgb_g3_ecmwf_thermo` | G3 | thermo가 deterministic 위에 추가되는가 |
| `gbdt_v6_lgb_g3_ecmwf_enfo` | G3 | compact member diversity가 추가되는가 |

각 run은 하나의 질문만 바꾼다. GEFS, KMA, station, terrain을 한 번에 넣은 모델은 Phase 2에 없다.

ECMWF run은 전체 OOF와 2023-01-20 이후 common-window control delta를 모두 기록한다. G1/G2에는 ECMWF 열을 노출하지 않는다.

## 7. Phase 3 — Survivor confirmation and combinations

신규 forecast 학습: **최대 7개**

Phase 2의 survivor만 사용한다.

### Family confirmation: 최대 4개

- 최고 GEFS block을 CatBoost와 XGBoost에서 각 1회 확인
- 최고 non-GEFS block을 CatBoost와 XGBoost에서 각 1회 확인

Family 확인은 동일 backbone, incumbent alpha, incumbent weighting을 사용한다. 새 objective나 alpha를 함께 바꾸지 않는다.

### Pre-frozen combination: 최대 3개

```text
gbdt_v6_lgb_gefs_kma
gbdt_v6_lgb_gefs_station
gbdt_v6_lgb_g3_global_external_ecmwf
```

해당 구성요소가 모두 atomic gate를 통과한 경우만 실행한다. 조합이 개별 survivor보다 나빠도 feature를 사후 제거한 새 변형을 같은 phase에 추가하지 않는다.

## 8. Phase 4 — External regime and residual track

신규 forecast 학습: **최대 3개**
Diagnostic detector fit: **최대 6개**

### Detector 질문

- GEFS spread와 source disagreement가 shared hard state를 탐지하는가
- G1/G2 2024-01-like overprediction을 calendar month 없이 탐지하는가
- G2 event-like state를 NWP uncertainty와 station bias로 탐지하는가
- G3 high-wind/thermo regime에서 residual sign을 구분하는가
- near-8 recoverable failure loss capture가 V5 대비 개선되는가

Label·cap·migration은 V5 metric 계약을 재사용하되 external allowlist와 evidence hash를 새로 동결한다.

Detector strong gate:

```text
binary ROC-AUC >= 0.75
PR-AUC lift >= 1.5
each held-out block AUC >= 0.65
top-10% cap-matched FiCR loss capture >= 25%
matched-control advantage > 0
temporal transfer PASS
```

Strong gate와 oracle-gap 조건을 모두 통과한 target만 capped residual candidate 1개를 학습한다. 최대 G1/G2/G3 각 1개다. V5.1에서 실패한 high-wind constant correction을 external feature 없이 다시 실행하지 않는다.

## 9. Phase 5 — Forward-nested composition and confirmation

신규 confirmation 학습: **최대 6개**
Deterministic composition: **16~30개**

Outer 결과 전에 아래를 `configs/gbdt_v6_composition_catalog.json`으로 고정한다.

- component set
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

G2의 기본 composition은 LGB Mixed 50%를 유지한다. 외부 LGB survivor는 같은 50% slot의 component replacement로 먼저 평가하며, family 제거로 해석하지 않는다.

최종 survivor는 다음 확인을 받는다.

- stochastic model: seed 42·2026
- deterministic fitted policy: expanding·recent-12-month window
- static/fully deterministic policy: day-block bootstrap와 adjacent threshold sensitivity
- test source coverage·missingness·volume·clipping audit

## 10. 승격 기준

모든 V6 후보는 다음을 만족해야 한다.

1. Nested robust delta `>= -0.0005`
2. Nested mean official total delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
3. 1-nMAE guard와 actual-weighted FiCR migration net positive
4. Worst target delta `>= -0.0010`
5. Worst hard cohort delta `>= -0.0020`
6. 최소 2개 OOF fold에서 방향 일치
7. Prediction volume 5% 초과 WARN, 10% 초과 reject
8. Feature missingness·range·source coverage shift가 frozen contract 내에 있음
9. Open-Meteo 열 0개와 Open-Meteo lineage 0개
10. Submission 단계에서 모든 source가 `ELIGIBLE_FOR_SUBMISSION`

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
| 3 | G3 ECMWF target-only candidate | 짧은 common-window 이득이 public G3에도 이전되는가 |
| 4 | 최고 nested combined candidate | atomic 이득이 조합에서도 보존되는가 |
| 5 | external-regime residual candidate | FiCR 개선이 실제 public에서 재현되는가 |

각 제출은 아래를 제출 전에 registry에 기록한다.

- anchor와 정확히 다른 target·timestamp 범위
- 예상 total, 1-nMAE, FiCR 방향
- 성공·중립·실패 각각이 닫거나 여는 가설
- prediction delta correlation과 lineage
- source provenance status

동일 prediction-delta cluster와 이미 답한 질문을 반복 제출하지 않는다.

## 12. 필수 산출물

```text
configs/gbdt_v6_external_data_contract.json
configs/gbdt_v6_external_feature_blocks.json
configs/gbdt_v6_candidate_catalog.json
configs/gbdt_v6_composition_catalog.json
reports/analysis_runs/gbdt_v6_external_source_audit.csv
reports/analysis_runs/gbdt_v6_external_join_audit.csv
reports/analysis_runs/gbdt_v6_external_drift_audit.csv
reports/analysis_runs/gbdt_v6_atomic_metrics.csv
reports/analysis_runs/gbdt_v6_common_window_metrics.csv
reports/analysis_runs/gbdt_v6_family_confirmation.csv
reports/analysis_runs/gbdt_v6_external_regime_detectability.csv
reports/analysis_runs/gbdt_v6_nested_composition.csv
reports/analysis_runs/gbdt_v6_confirmatory_results.csv
reports/gbdt_v6_candidate_catalog.json
reports/submissions/gbdt_v6_submission_registry.csv
reports/submissions/gbdt_v6_submission_registry.json
```

Dashboard/main에는 provenance gate, source coverage, atomic delta, common-window ECMWF, FiCR class disagreement, external-regime detectability, nested composition, confirmation 상태와 submission question을 표시한다.

## 13. 중단 조건과 완료 정의

중단 조건:

- cutoff·hash·license 또는 OOF key integrity 실패
- control parity 실패
- train/test timestamp join에서 row loss·duplication 발생
- source block의 test missingness가 frozen range 이탈
- atomic source가 material·diversity gate 모두 실패
- ECMWF common-window control 대비 이득 없음
- detector matched-control·temporal transfer 실패
- nested target·hard-cohort·volume guard 실패
- Open-Meteo 열 또는 lineage 발견
- 제출 후보의 재현 패키지 미완성

V6 완료는 외부 feature를 모두 넣은 모델을 만드는 것이 아니다. 각 source가 제공하는 추가 정보가 실제 OOF와 FiCR에서 무엇인지 분리하고, 새로운 정보가 있는 block만 family 확인과 nested composition으로 전달해야 한다. 마지막 public 제출은 높은 local 점수 순서가 아니라 외부 source의 transfer와 FiCR 개선 메커니즘을 최대한 구분하는 순서로 수행한다.
