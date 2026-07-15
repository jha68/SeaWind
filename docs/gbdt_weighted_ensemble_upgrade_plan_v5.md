# GBDT Weighted Ensemble Upgrade Plan V5

작성일: 2026-07-15
상태: 설계 완료, 실행 전
기준선: `gbdt_weighted_ensemble_v3` public total `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`

> 이 문서는 V5 계획만 정의한다. 진단 코드 개발, 신규 학습, 제출 파일 생성, 실제 제출은 아직 시작하지 않는다.

## 1. 결론 요약

V5의 핵심은 모델 수를 먼저 늘리는 것이 아니라, V4의 월별 MAE 진단을 **official row와 FiCR 중심으로 다시 정렬한 뒤 근거가 확인된 실험만 여는 것**이다.

전체 Phase는 **7개(Phase 0~6)**다.

| Phase | 목적 | 신규 forecast 학습 run | 기타 계산 | 실제 제출 |
|---|---|---:|---:|---:|
| 0 | 무결성·공식 지표 계약 고정 | 0 | metric/integrity test | 0 |
| 1 | official-only·FiCR 진단 | 0 | 60-run 재집계 | 0 |
| 2 | hard cohort 원인·탐지 가능성 검증 | 0 | diagnostic classifier/transfer fit | 0 |
| 3 | gate를 통과한 후보 학습 | 13 또는 17 | candidate gate | 0 |
| 4 | meta-validation·조건부 조합 | 0 | 16~30개 deterministic composition | 0 |
| 5 | 최종 후보 confirmatory 재학습 | 4~6 | 2~3후보 × 2 seed | 0 |
| 6 | 정보획득형 public 검증 | 0 | 제출 결과 해석 | 3~5 |
| **합계** |  | **17~23** | gate로 제한 | **3~5** |

Phase 3의 run 수가 13 또는 17인 이유는 2024-01 hard regime을 세 그룹이 공유하는 detector 하나로 설명할 수 있으면 13개, 그룹별 detector가 필요하면 17개이기 때문이다. Phase 0~2 결과가 약하면 해당 branch를 닫으므로 실제 학습 수는 이 상한보다 줄어들 수 있다.

## 2. V5가 해결할 문제

### 2.1 현재 리더보드에서 중요한 것은 FiCR 차이다

상위 제출은 `1-nMAE`가 비슷한 반면 FiCR 차이가 총점 순서를 크게 바꿨다.

```text
total = 0.5 * (1 - nMAE) + 0.5 * FiCR
```

따라서 V5는 일반 MAE가 큰 row를 무조건 줄이지 않는다. 실제 발전량 가중치가 크면서 6%·8% 경계 바로 바깥에 있는 row를 안쪽으로 이동시키는 실험을 우선한다.

### 2.2 V4의 월별 발견은 서로 다른 메커니즘을 가리킨다

| Cohort | Bias | 용량 대비 Bias | 구성 효과 | 구간 내부 효과 | 현재 가설 |
|---|---:|---:|---:|---:|---|
| G1 2023-12 | -393 | -1.8% | 56.0% | 44.0% | 구성+공간/풍향 혼합형 |
| G1 2024-01 | +1,837 | **+8.5%** | 6.5% | 93.5% | FiCR 8% 경계 근처 broad regime |
| G2 2023-12 | +1,005 | +4.7% | 26.7% | 73.3% | 소수 event day 중심 |
| G2 2024-01 | +2,916 | **+13.5%** | 6.0% | 94.0% | 강한 broad+extreme regime |
| G3 2023-11 | +25 | +0.1% | 81.1% | 18.9% | 발전량 구성·bimodal residual 가능성 |
| G3 2024-01 | +816 | +3.9% | 37.9% | 62.1% | weighting+conditional correction 혼합형 |

이 수치는 전체 row MAE 분석 결과다. official row에서도 같은 cohort가 중요한지 확인되기 전에는 학습 우선순위로 확정하지 않는다.

### 2.3 2024-01은 shared latent regime일 수 있다

2024-01에는 G1/G2/G3 모두 과대예측했다. 평시보다 이 기간의 target 간 residual correlation이 뚜렷하게 높고 inference-safe detector가 cross-winter transfer를 통과하면 다음 구조를 사용한다.

```text
shared_gate_probability = p(hard_regime | GFS, LDAPS, direction, ramp, base predictions)
correction_g = shared_gate_probability * group_specific_delta_g
```

공통 gate가 성립하지 않으면 그룹별 correction으로 축소한다. `month == January` 같은 규칙은 사용하지 않는다.

## 3. 공식 지표 계약

### 3.1 Official row와 FiCR

그룹 설비용량을 `C`라고 할 때 다음 row만 공식 평가 진단에 포함한다.

```text
official = actual >= 0.10 * C
error_rate = abs(prediction - actual) / C
signed_bias = prediction - actual
4원 class = error_rate <= 0.06
3원 class = 0.06 < error_rate <= 0.08
0원 class = error_rate > 0.08
```

FiCR은 row 수가 아니라 실제 발전량으로 가중한다.

```text
FiCR = sum(actual * unit_price) / sum(actual * 4)
```

### 3.2 필수 error-rate band

모든 hard cohort에 대해 다음 band를 row 비율과 actual-weighted 비율로 동시에 출력한다.

```text
<=4%, 4~6%, 6~8%, 8~10%, 10~15%, 15~20%, >20%
```

G1 2024-01의 평균 bias가 +8.5%라는 사실만으로 작은 correction이 유효하다고 판단하지 않는다. 실제 `8~10%` actual-weighted mass가 충분히 크고 correction 방향이 일관적이어야 한다.

### 3.3 Recoverable FiCR Mass

V5의 우선순위 지표로 다음을 추가한다.

```text
near_6_boundary_mass = actual-weighted share at 6~7%
near_8_boundary_mass = actual-weighted share at 8~10%
recoverable_ficr_mass = near_6_boundary_mass + near_8_boundary_mass
unrecoverable_tail_mass = actual-weighted share above 20%
```

낙관적 최대 회복 가능 FiCR도 계산한다.

```text
ceiling = (
  sum(actual * 1 for 6~7% rows)
  + sum(actual * 3 for 8~10% rows)
) / sum(actual * 4 for all official rows)
```

이는 예상 이득이 아니라 branch 우선순위를 비교하는 상한이다.

### 3.4 Actual-weighted class migration

모든 correction 후보는 `4원/3원/0원` before-after migration matrix를 출력한다.

| Before \ After | 4원 | 3원 | 0원 |
|---|---|---|---|
| 4원 | 유지 | 악화 | 심각 악화 |
| 3원 | 개선 | 유지 | 악화 |
| 0원 | 큰 개선 | 개선 | 유지 |

각 cell에 row 수, actual 합, actual 비중, 정산가치 변화를 저장한다. `0→3/4`와 `3→4`의 actual-weighted 이득이 `4→3/0`과 `3→0` 손실보다 커야만 승격한다.

## 4. 공통 안전 규칙

- SCADA 풍속은 원인 발견용 teacher signal로만 사용한다.
- test-time gate에는 GFS, LDAPS, 두 NWP의 disagreement, 풍향, NWP ramp, base prediction, family disagreement, stopped probability만 허용한다.
- event label은 각 outer fold의 training history에서만 정의한다. validation residual로 validation event label을 만들지 않는다.
- actual, actual CF, residual, FiCR class는 진단·학습 weight·validation에만 사용한다.
- 다른 target의 base prediction은 같은 timestamp의 OOF/test prediction으로 생성되고 hidden label을 쓰지 않을 때만 허용한다.
- `pred_g1 - pred_g2`와 capacity-normalized G1-G2 prediction difference는 schema parity 검사를 통과한 뒤 사용한다.
- 후보 catalog는 Phase 2 결과를 보고 한 번 freeze한다. 이후 후보 추가는 새 catalog version과 `exploratory` 표시가 필요하다.
- 모든 후보는 `rolling_3fold_v3_frozen`과 48,265 canonical OOF key를 유지한다.
- V2/V3/V4 artifact를 덮어쓰지 않는다.

## 5. Phase별 상세 계획

### Phase 0 — 무결성·metric contract

신규 forecast 학습 run: **0개**

목적은 V5의 지표가 기존 공식 구현과 정확히 일치하고 이후 진단이 fold 중복이나 boundary 정의 오류에 오염되지 않게 하는 것이다.

필수 작업:

1. V5 official score와 `validation_gbdt_v2.official_group_metrics`를 그룹별로 정확히 대조한다.
2. `(target, forecast_kst_dtm)`이 여러 fold에 중복되는지 감사한다.
3. 중복이 있으면 top error day는 fold별 산출 후 집계하거나 timestamp당 canonical prediction 하나만 사용한다.
4. 4%, 6%, 8%, 10%, 15%, 20% 경계값 테스트를 고정한다.
5. capacity-normalized bias, actual-weighted bucket, Recoverable FiCR Mass, migration 보존식을 테스트한다.
6. public 제출 이력과 local run artifact의 traceability를 분류한다.
7. hard-cohort conditional correlation과 FiCR class disagreement mask 계약을 고정한다.
8. event/regime detector가 outer-validation label을 읽지 못하는 leakage sentinel을 고정한다.
9. public alignment의 표본 수 gate와 leave-one-out 안정성 규칙을 고정한다.

통과 조건:

- V2 공식 metric과 모든 그룹에서 일치
- migration matrix의 row 수·actual 합 보존
- fold 중복 처리 정책 확정
- SCADA/actual/residual leakage column 차단
- detectability·public alignment 계산이 학습 후보 선택 전에 재현 가능

실패 시 Phase 1을 시작하지 않는다.

### Phase 1 — Official-only·FiCR 진단

신규 forecast 학습 run: **0개**
진단 대상: 호환 가능한 기존 OOF **60개 run**

필수 산출:

1. all-row MAE peak와 official-only peak 비교
2. 월×그룹별 official score, `1-nMAE`, FiCR, bias, error-rate bucket
3. official top-5 error day와 제거 후 peak
4. 10% 단위 actual CF decomposition
5. near-6, near-8, tail actual-weighted mass
6. hard cohort별 family winner와 FiCR class disagreement
7. 전체·hard cohort·high-wind·stopped proxy·near-6·near-8 conditional residual correlation
8. 평시와 2024-01의 target 간 residual correlation 비교
9. raw run, near-duplicate cluster, family, Core 4 consensus를 분리 출력

핵심 판단:

- G1 2024-01의 `8~10%` mass가 크면 tiny downward calibration을 최우선 branch로 연다.
- G2 2024-01이 `10~20%`에 더 많이 몰리면 tiny calibration 대신 강한 regime correction을 검토한다.
- G3 2023-11의 문제 bin이 `<10%`라면 공식 점수 관점 우선순위를 낮춘다.
- official-only에서 기존 peak가 사라지면 해당 V4 가설을 닫는다.

Phase 1에서 residual calibration 또는 event expert 가설을 유지하려면 다음 네 조건을 동시에 만족해야 한다.

1. 해당 cohort에 actual-weighted recoverable mass 또는 material tail loss가 존재한다.
2. correction 방향이 temporal fold에서 일치하고 simulated class migration이 net positive다.
3. inference-safe regime detectability가 최소 exploratory 범위에 있고, 제출 후보로 가려면 Phase 2의 strong gate를 통과한다.
4. explicit `2024-01` 식별 없이 다른 겨울의 유사 기상 상태에서도 같은 방향이 관찰된다.

### Phase 2 — 원인·detectability·transfer 진단

신규 forecast 학습 run: **0개**
diagnostic fit: forecast run registry와 분리 기록

희소한 다차원 표를 피하기 위해 다음 순서로 분해한다.

1. `CF × NWP wind`
2. `CF × GFS-LDAPS disagreement`
3. `CF × direction sector`
4. `CF × ramp magnitude`
5. 앞 단계로 설명되지 않을 때만 hour/daytime

SCADA high-wind는 오류 집중 여부를 찾는 teacher label로만 사용한다. 이어서 GFS/LDAPS 풍속, disagreement, 풍향, NWP ramp로 만든 proxy의 precision·recall과 fold 안정성을 확인하고, 이 proxy가 통과할 때만 high-wind 조건을 후보 gate에 허용한다.

#### 2A. 2024-01 G1/G2/G3 shared regime

- 평시 대비 hard cohort target 간 residual correlation 변화
- 같은 방향 bias 재현 여부
- GFS/LDAPS와 base prediction만 사용한 broad-regime detector
- 2023 winter 학습→2024 winter 검증 방식의 cross-winter transfer
- shared detector와 group-specific detector 비교

Shared route 통과 조건:

- official row에서 세 그룹 bias 방향이 같음
- target pair 3개 중 2개 이상에서 hard cohort correlation이 matched normal 대비 `+0.10` 이상
- 해당 차이의 day-block bootstrap interval이 0을 제외
- detector ROC-AUC `>=0.75`, PR lift `>=1.5`, 각 held-out fold AUC `>=0.65`
- cross-winter bias/correction 방향 일치

#### 2B. G2 2023-12 event day

- outer-training history에서만 top-event prototype 정의
- matched normal negative 구성
- 시간별 actual/pred, GFS, LDAPS, disagreement, ramp, stopped proxy, family prediction 비교
- inference-safe event detector의 AUC, PR-AUC, calibration, fold 안정성 평가

Detector가 AUC `<0.60`이거나 PR lift가 없으면 event expert branch를 닫는다. AUC `0.60~0.75`는 분석용으로만 유지하고 제출 후보를 만들지 않는다.

#### 2C. G3 2023-11 composition·residual sign

- 10% generation bin에서 official composition 재확인
- underprediction / near-zero / overprediction 3-class 구조 확인
- wind, direction, disagreement, predicted CF, ramp, stopped proxy별 sign separability 평가
- sign classifier가 일관되지 않으면 offset과 sign expert를 모두 닫고 weighting만 검토

#### 2D. 2023-12 G1/G2 반대 bias

- 풍향 sector별 G1/G2 residual 방향 비교
- G1/G2 base prediction과 capacity-normalized prediction difference
- turbine 위치·GFS grid·국소 풍향 interaction
- 가까운 유사 설비라는 공통성보다 위치별 exposure가 더 잘 설명하는지 확인

#### 2E. G3 2024-01 혼합 구조

- composition과 within-bin 기여를 official row에서 재측정
- weighting only, conditional correction only, 결합 후보를 열 근거를 분리
- G1/G2 shared gate가 G3에도 유효한지 별도 검증

#### 2F. Within-bin sensitivity

다음 네 baseline에서 composition/within-bin 분해를 재계산한다.

1. 같은 fold의 다른 모든 월
2. cold-season 월
3. 다른 연도의 동일 calendar month
4. actual CF와 inference-safe weather regime matched sample

`within-bin >=80%`가 fine bin과 matched baseline에서 유지될 때만 strong regime으로 판정한다. `<50%`면 기존 94% 해석을 철회하고, `50~80%`는 혼합형으로 처리한다.

#### 2G. Public leaderboard alignment

workspace에서 local run과 public 결과가 모두 추적되는 제출만 사용한다.

- local mean/robust/FiCR/worst-cohort/volume/recoverable mass와 public total/FiCR/1-nMAE의 Spearman correlation
- leave-one-submission-out 안정성
- 다른 팀원의 workspace 외부 run은 파일·OOF·config가 확보되기 전에는 제외

표본 규칙:

- 추적 가능 제출 `<8`: 경고만 출력
- `8~14`: 방향성 참고만 허용
- `>=15`: leave-one-out이 안정적인 metric만 selection tie-break weight 후보

Public alignment는 leakage·무결성·분포 gate를 절대 우회하지 않는다.

### Phase 3 — Gate 기반 후보 학습

신규 forecast 학습 run: **shared route 13개 / group-specific route 17개**

| Branch | 후보 수 | 후보의 역할 | Open gate |
|---|---:|---|---|
| FiCR boundary correction | 3 | G1/G2/G3 near-boundary tiny correction | recoverable mass와 simulated net migration 양수 |
| Broad regime calibration | 2 또는 6 | shared gate 2강도 또는 그룹별 2강도 | detectability·transfer 통과 |
| G2 event expert | 2 | safe/aggressive event correction | outer-fold-safe detector 통과 |
| G3 sign+magnitude expert | 2 | sign classifier+조건부 correction 2강도 | sign separability 통과 |
| G1/G3 adaptive weighting | 4 | group×generation/regime weight | official fine-bin composition 유지 |

#### Shared route 13개

```text
boundary_g1_tiny
boundary_g2_tiny
boundary_g3_tiny
shared_regime_safe
shared_regime_strong
g2_event_safe
g2_event_strong
g3_sign_magnitude_safe
g3_sign_magnitude_strong
g1_weight_piecewise
g1_weight_smooth
g3_weight_piecewise
g3_weight_smooth
```

#### Group-specific route 추가 4개

Shared 2개 대신 `G1/G2/G3 × safe/strong` 6개를 학습하므로 총 17개가 된다.

```text
g1_regime_safe / g1_regime_strong
g2_regime_safe / g2_regime_strong
g3_regime_safe / g3_regime_strong
```

각 후보는 anchor 대비 다음을 함께 저장한다.

- official mean, target-balanced robust, fold별 score
- FiCR와 `1-nMAE`
- cohort별 normalized bias와 error band
- actual-weighted migration matrix
- correction magnitude와 prediction volume/tail
- intended cohort 외 collateral damage
- inference-safe feature fingerprint

### Phase 4 — Meta-validation·조건부 composition

신규 forecast 학습 run: **0개**
평가 composition: **16~30개**

Phase 3 prediction artifact를 재사용해 다음을 비교한다.

- broad-only vs event-only vs `broad + extreme event` 2층 correction
- shared gate+group coefficient vs group-specific gate
- G3 weighting only vs sign correction only vs 두 방식 결합
- hard regime에서 family weight가 달라지는 conditional ensemble
- 안전형 correction cap vs 공격형 cap

전체 residual correlation보다 다음을 우선한다.

- hard cohort residual correlation
- near-6/near-8 row correlation
- FiCR class disagreement
- family별 `0원→3원`, `3원→4원` 구조

승격 gate:

1. official robust score가 frozen tolerance 밖으로 악화되지 않음
2. official mean 개선 또는 FiCR가 유의하게 좋아지는 Pareto frontier
3. actual-weighted class migration net positive
4. intended hard cohort 개선, 다른 hard cohort guard 통과
5. prediction volume·상단 CF·clipping·correction 크기 안전
6. 효과 방향이 최소 2/3 temporal fold에서 일치

### Phase 5 — Confirmatory retraining

신규 forecast 학습 run: **4~6개**

Phase 4 생존 후보 2~3개를 frozen hyperparameter와 seed 2개로 재학습한다.

확인 항목:

- held-out temporal fold 방향 일치
- cross-winter slice 일치
- FiCR migration 재현
- 최악 hard cohort와 최악 target 보호
- OOF/test feature schema와 prediction distribution 일치
- seed 변화에 따른 correction/gate 안정성

한 seed만 좋은 후보는 aggressive에도 승격하지 않는다.

### Phase 6 — 정보획득형 실제 제출

신규 forecast 학습 run: **0개**
예정 제출: **3~5개**

제출 목적은 최고 local 후보를 순서대로 올리는 것이 아니라, public 결과 하나가 가능한 많은 가설을 분리하도록 하는 것이다.

우선 제출 순서:

| 순서 | 제출 contrast | 확인 질문 | 다음 결정 |
|---:|---|---|---|
| 1 | G1 boundary/broad correction only | near-8 mass를 회수하면 public FiCR도 오르는가? | G1 branch와 correction 강도 |
| 2 | G2 event/regime correction only | tiny calibration이 아닌 stronger gate가 필요한가? | event/broad/2층 구조 선택 |
| 3 | G3 composition/sign correction only | weighting 또는 sign expert가 public FiCR에 기여하는가? | G3 branch 선택 |
| 4 | safe combined V5 | isolated positive 효과가 결합 후 유지되는가? | V5 safe champion |
| 5 | aggressive combined V5 | 남은 uncertainty가 correction cap인지 확인 | aggressive 채택/폐기 |

각 제출 전에 다음을 기록한다.

- 제출 파일과 source fingerprint
- anchor에서 바뀐 target·factor 한 개
- local expected `0→3/4`, `3→4`, `4→3/0`, `3→0` actual mass
- public total/FiCR/1-nMAE의 가능한 결과별 해석
- 해당 결과로 열거나 닫을 다음 branch

격리 제출이 실패하면 combined 제출로 덮지 않고 원인을 먼저 닫는다.

## 6. 개선 방향별 의사결정

| 진단 결과 | 선택할 개선 | 피할 개선 |
|---|---|---|
| G1 2024-01 `8~10%` mass 큼, bias 일관 | 작은 downward boundary correction | 전체 row 강한 scale-down |
| G2 2024-01 `10~20%` mass 큼 | broad+event 2층 correction | tiny offset 하나 |
| 2024-01 target correlation 상승·shared detector 통과 | 공통 gate+그룹별 coefficient | target별 detector 3개 |
| shared evidence 실패 | 그룹별 gate 또는 branch 종료 | 억지 shared calibration |
| G2 event detector 통과 | conditional event expert | December month feature |
| G2 event detector 실패 | event branch 종료 | OOF top-day 암기 |
| G3 sign 분리 가능 | sign classifier+sign별 magnitude | 평균 offset |
| G3 composition만 유지 | group×generation weighting | residual expert |
| SCADA 현상만 강하고 NWP proxy 약함 | 원인 설명에만 사용 | test inference gate |
| hard cohort family class disagreement 큼 | conditional family blend | global correlation만 보고 제거 |

## 7. 산출물 계획

### 7.1 Phase 0~2 진단

```text
reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json
reports/analysis_runs/gbdt_v5_official_year_month.csv
reports/analysis_runs/gbdt_v5_ficr_buckets.csv
reports/analysis_runs/gbdt_v5_recoverable_ficr_mass.csv
reports/analysis_runs/gbdt_v5_ficr_migration.csv
reports/analysis_runs/gbdt_v5_official_top_days.csv
reports/analysis_runs/gbdt_v5_official_generation_decomposition.csv
reports/analysis_runs/gbdt_v5_baseline_sensitivity.csv
reports/analysis_runs/gbdt_v5_peak_cohort_drilldowns.csv
reports/analysis_runs/gbdt_v5_high_wind_proxy.csv
reports/analysis_runs/gbdt_v5_conditional_correlation.csv
reports/analysis_runs/gbdt_v5_ficr_class_disagreement.csv
reports/analysis_runs/gbdt_v5_family_winners.csv
reports/analysis_runs/gbdt_v5_event_detectability.csv
reports/analysis_runs/gbdt_v5_public_alignment.csv
reports/gbdt_official_ficr_diagnostics_v5_report_ko.md
```

### 7.2 Phase 3~6

- `configs/gbdt_v5_candidate_catalog.json`
- candidate별 model/OOF/submission artifact와 config hash
- `reports/analysis_runs/gbdt_v5_candidate_evaluation.json`
- candidate별 actual-weighted migration CSV
- Phase 4 composition decision JSON/CSV
- Phase 5 confirmatory summary
- `reports/submissions/gbdt_v5_submit_queue.csv/json`
- `reports/submissions/gbdt_v5_submission_registry.csv/json`

### 7.3 대시보드

V5 analysis view 하나에 다음만 집계한다.

- all-row vs official peak
- 6개 hard cohort FiCR bucket·normalized bias
- recoverable/tail mass
- migration summary
- conditional correlation·FiCR class disagreement
- raw/cluster/family/Core 4 consensus
- detectability·cross-winter gate
- public alignment 표본 수와 안정적인 상관
- Phase별 candidate/submission gate 상태

행 단위 상세는 CSV로 연결하고 `dashboard.html`과 `results_manifest.json`은 각각 4 MB 미만을 유지한다.

## 8. 완료·중단 기준

V5 core 완료 조건:

- official metric reconciliation PASS
- top-day fold 중복 정책 PASS
- Phase 0~2 진단과 candidate catalog freeze
- gate가 연 branch만 학습
- confirmatory 2-seed 재현
- migration net positive와 distribution guard PASS
- 정보획득 제출 결과와 해석 registry 기록
- 대시보드·메인·한국어 보고서 게시

즉시 중단하거나 branch를 닫는 조건:

- official-only에서 해당 cohort의 FiCR 손실이 중요하지 않음
- fine-bin/matched baseline에서 within-bin 가설 철회
- event/regime detector 또는 cross-winter transfer 실패
- validation residual label leakage 발견
- class migration이 actual-weighted net negative
- local mean이 올라도 prediction volume, tail, clipping, worst cohort가 guard 위반
- traceable public 표본이 부족한데 selection weight를 학습하려는 경우

## 9. 기대 결과와 해석 범위

V5는 특정 점수 상승을 보장하는 대규모 sweep이 아니다. 기대하는 개선은 다음 세 가지다.

1. G1의 8% 경계 근처 과대예측을 작은 correction으로 회수한다.
2. G2의 broad regime와 extreme event를 구분해 과소·과보정을 줄인다.
3. G3의 composition 또는 residual sign 구조에 맞는 weighting/expert만 선택한다.

가장 중요한 성공 기준은 한 번의 local 최고점이 아니라, **왜 개선됐는지 설명 가능하고 temporal fold·cross-winter·public isolated contrast에서 같은 방향이 재현되는 V5 후보를 만드는 것**이다.
