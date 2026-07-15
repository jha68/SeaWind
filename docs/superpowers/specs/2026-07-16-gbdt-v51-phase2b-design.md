# GBDT V5.1 Phase 2B Design

작성일: 2026-07-16  
상태: 사용자 브리핑 승인, 구현 전 설계 동결

## 1. 목적

V5 Phase 0~2는 방향·cap별 FiCR boundary detector를 평가했지만 `complex_allowed=0`, `cheap_only=0`으로 끝났다. Phase 3을 강제로 시작하지 않고 다음 두 질문만 추가로 검증한다.

1. all-row MAE가 아니라 official FiCR와 official total score에서 실제로 어려운 월은 어디인가?
2. 세 그룹 모두 탐지 가능했던 NWP high-wind proxy가 안정적인 residual 방향과 실제 FiCR 개선 정책으로 이어지는가?

Phase 2B는 기존 OOF를 재사용하는 진단·정책 시뮬레이션이다. 신규 발전량 forecast 모델, test submission, public 제출은 만들지 않는다.

## 2. 검토한 접근과 선택

### A. 기존 Phase 3을 그대로 실행 — 기각

기존 freeze에서 열린 branch가 없으므로 13~17개 후보를 학습하면 사전 gate를 무시하고 같은 OOF에서 가설을 재선택하게 된다.

### B. Official peak catalog만 교체 — 불충분

월 우선순위 오류는 바로잡을 수 있지만 test-time에 작동할 correction mechanism을 제공하지 못한다.

### C. Official 3지표 catalog + nested high-wind actionability — 선택

월별 최악 구간을 nMAE, FiCR, total score로 분리하고, 이미 inference-safe 탐지성이 확인된 high-wind proxy에만 nested correction policy를 결합한다. 새 후보 공간을 최소화하면서 Phase 3 재개 가능성을 직접 판정할 수 있다.

## 3. 불변 계약

- Anchor: `gbdt_weighted_ensemble_v3`
- Canonical OOF rows: `48,265`
- OOF fingerprint: `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`
- Official row: `actual >= 0.10 * capacity`
- Prediction clipping: `clip(prediction + delta, 0, capacity)`
- Correction grid: capacity 대비 `{-3%, -2%, -1%, -0.5%, 0%, +0.5%, +1%, +2%, +3%}`
- Gate coverage budget: `{5%, 10%}`
- SCADA wind는 outer-train teacher label에만 사용한다.
- Inference gate에는 기존 V5 inference allowlist만 사용하며 actual, residual, SCADA, 특정 연월을 지시하는 cohort label을 넣지 않는다. 기존 generic calendar `month` feature는 허용한다.
- `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`은 변경하지 않는다.
- G2 LGB global removal, G2 Cat global alpha, G3 XGB global alpha의 `CLOSED_BY_ACTUAL` 범위를 다시 열지 않는다.

## 4. Official peak catalog

V3 anchor의 target×calendar-year별로 다음 세 기준을 독립적으로 계산한다.

- `nmae_peak`: `official_nmae` 최대 월
- `ficr_peak`: `official_ficr` 최소 월
- `score_peak`: `official_score` 최소 월

예상 catalog는 다음과 같으며 구현 테스트에서 원본 OOF로 재계산한다.

| Target | Year | nMAE peak | FiCR peak | Total-score peak |
|---|---:|---|---|---|
| G1 | 2023 | 2023-12 | 2023-02 | 2023-02 |
| G1 | 2024 | 2024-01 | 2024-08 | 2024-08 |
| G2 | 2023 | 2023-07 | 2023-10 | 2023-07 |
| G2 | 2024 | 2024-01 | 2024-08 | 2024-08 |
| G3 | 2023 | 2023-07 | 2023-07 | 2023-07 |
| G3 | 2024 | 2024-03 | 2024-02 | 2024-02 |

`score_peak`를 primary action cohort로 사용한다. `ficr_peak`가 다르면 별도 secondary action cohort로 유지한다. `nmae_peak`는 설명용 control이며 단독으로 Phase 3 branch를 열 수 없다.

각 action cohort에 대해 다음을 집계한다.

- official rows와 actual mass
- capacity-normalized signed bias
- FiCR class와 방향별 boundary/deep-tail mass
- daily FiCR-loss concentration
- high-wind teacher share와 NWP proxy gate coverage
- high-wind row의 FiCR-loss contribution
- Cat/LGB/XGB/V3 family winner와 class disagreement

Actionability 판정이 가능한 최소 cohort는 `official_rows >= 100`이고 target-year official actual mass의 `1% 이상`인 경우다. 미달 cohort는 catalog에는 남기되 `insufficient_mass`로 표시한다.

## 5. High-wind nested actionability

### 5.1 Outer 평가

기존 target별 forward split을 그대로 사용한다.

```text
F1 -> F2
F1+F2 -> F3
```

각 outer split에서 high-wind teacher threshold, detector, correction policy는 outer-train만 사용한다. Outer validation의 actual/residual은 최종 평가에만 사용한다.

### 5.2 Inner policy 선택

Outer-train의 고유 날짜를 시간순 `TimeSeriesSplit(n_splits=3)`으로 나눠 detector OOF probability를 만든다. 각 inner validation은 최소 30일이어야 하며 train label이 두 class를 포함해야 한다. 조건을 만족하지 못하면 해당 outer split은 `NOT_EVALUABLE`로 닫는다.

각 coverage budget에서 detector probability 상위 5% 또는 10%에만 frozen correction grid를 적용한다. 다음 순서로 policy를 고른다.

1. official total-score gain 최대
2. FiCR gain 최대
3. actual-weighted migration net 최대
4. correction 절댓값 최소

선택된 budget과 delta를 outer validation에 그대로 적용한다. 최종 prediction은 submission과 동일하게 capacity clipping한다.

### 5.3 Controls

동일 outer-train에서 다음 control을 함께 고정한다.

- `no_correction`: V3 anchor
- `global_constant`: gate 없이 같은 correction grid 적용
- `random_budget`: `SHA256(target|forecast_kst_dtm)` 오름차순으로 같은 coverage를 선택하는 결정론적 control

High-wind gate가 단순 global shift나 coverage 자체보다 나은지를 같은 outer validation key에서 비교한다.

### 5.4 Phase 3 재개 gate

Target별 high-wind branch는 다음을 모두 만족할 때만 `open_for_phase3`가 된다.

1. 두 outer validation block 모두 평가 가능
2. 선택 correction 방향이 두 block에서 동일하고 0이 아님
3. Nested mean total-score gain `>= +0.0003` 또는 FiCR gain `>= +0.0006`
4. Nested worst-block total-score gain `>= -0.0005`
5. Mean 1-nMAE delta `>= -0.0005`
6. Actual-weighted migration net `> 0`
7. Outer validation에 포함된 primary/secondary action cohort의 worst score delta `>= -0.0020`; 두 outer fold 전체에서 평가 가능한 action cohort가 하나도 없으면 `insufficient_temporal_evidence`
8. Matched `global_constant`보다 total `+0.0003` 또는 FiCR `+0.0006` 이상 우수
9. 기존 high-wind detector strong gate 유지

Detector는 강하지만 correction gate가 실패하면 `diagnostic_only`를 유지한다. 한 block이라도 `NOT_EVALUABLE`이면 `insufficient_temporal_evidence`로 닫는다.

## 6. V5.1 freeze

새 freeze는 기존 freeze를 대체하거나 수정하지 않는다. 다음 provenance를 포함하는 별도 artifact다.

- parent V5 freeze SHA256
- official peak catalog SHA256
- high-wind nested policy evidence SHA256
- inference feature allowlist
- target별 selected budget/delta와 outer-fold 결과
- `open_for_phase3`, `diagnostic_only`, `closed`, `insufficient_temporal_evidence`
- 기존 actual closure 세 건의 scope와 reopening rule

Official month catalog 자체는 prediction mechanism이 아니므로 branch를 열지 않는다. Phase 3 후보는 high-wind actionability gate를 통과한 target만 최대 한 slot씩 허용한다. 따라서 Phase 3 신규 학습 상한은 3개다.

## 7. 산출물

```text
analyze_gbdt_phase2b_v51.py
tests/test_analyze_gbdt_phase2b_v51.py
tests/test_gbdt_v51_dashboard_scope.py
reports/analysis_runs/gbdt_v51_official_peak_catalog.csv
reports/analysis_runs/gbdt_v51_peak_actionability.csv
reports/analysis_runs/gbdt_v51_high_wind_nested_policy.csv
reports/analysis_runs/gbdt_v51_high_wind_actionability_summary.csv
reports/analysis_runs/gbdt_v51_hypothesis_freeze.json
reports/analysis_runs/gbdt_v51_phase2b_review.json
reports/gbdt_v51_phase2b_report_ko.md
reports/dashboard.html
reports/results_manifest.json
```

집계 artifact만 저장한다. Row-level detector probability, actual, residual은 dashboard/manifest와 Git artifact에 저장하지 않는다.

## 8. 실패 처리와 중단 조건

- Canonical row/fingerprint, official formula, clipping 또는 parent freeze hash 불일치: 전체 Phase 2B 중단
- Outer-train 이외 teacher label 사용: leakage failure로 중단
- Validation에서 policy budget/delta 선택: leakage failure로 중단
- Action cohort 표본 또는 actual mass 부족: 해당 cohort `insufficient_mass`
- 두 outer fold 방향 불일치, migration non-positive, control 대비 material gain 없음: 해당 branch 종료
- 모든 target branch 종료: V5 GBDT core 종료, Phase 3~6 미실행

## 9. 테스트와 검증

- Expected 18-row peak catalog(3 criteria×3 targets×2 years)와 위 월 매핑 검증
- FiCR/score peak가 nMAE peak와 분리되는 사례 검증
- Teacher/inference column isolation 검증
- Inner-selected policy가 outer validation에서 변경되지 않는지 검증
- Candidate/control/anchor evaluation key parity 검증
- Prediction clipping과 migration reconciliation 검증
- 두 fold direction consistency와 materiality gate 경계값 검증
- Parent freeze byte/hash 불변 검증
- JSON finite-number, CSV schema/key uniqueness, artifact 4MB 제한 검증
- 기존 V5와 dashboard regression test 재실행

## 10. 완료 정의

Phase 2B 완료는 새 모델을 만드는 것이 아니다. FiCR/total-score 기준의 실제 action cohort를 재정의하고, high-wind proxy가 correction mechanism으로도 시간 외 구간에서 material한지를 판정하며, 그 결과로 Phase 3을 최대 3개 target slot만 재개하거나 V5 GBDT core를 종료하는 것이다.
