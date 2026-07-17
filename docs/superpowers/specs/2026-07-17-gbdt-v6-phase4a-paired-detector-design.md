# GBDT V6 Phase 4A Paired External-Regime Detector Design

## 목적

Phase 3A에서 `CONDITIONAL_ONLY`로 남은 G3 XGBoost ECMWF ENFO와 deterministic 후보를 전역 교체하지 않고, ECMWF 정보가 V5 inference-safe feature만 사용한 detector보다 FiCR 회복 가능 실패를 더 잘 탐지하는지 검증한다. 이번 단계는 detector evidence만 만들며 새 forecast model이나 제출 파일을 생성하지 않는다.

## 동결된 후보와 질문

우선순위는 ENFO, deterministic 순서지만 두 block은 동일한 계약으로 평가한다.

- `ecmwf_enfo_g3`
- `ecmwf_det_g3`

각 block에서 아래 두 operational label만 사용한다.

- `over_cap2`: prediction이 actual보다 높고, 최대 `2% × capacity` downward correction으로 더 높은 FiCR class에 들어갈 수 있는 행
- `under_cap2`: prediction이 actual보다 낮고, 최대 `2% × capacity` upward correction으로 더 높은 FiCR class에 들어갈 수 있는 행

Label과 recoverable loss value는 `gbdt_weighted_ensemble_v3` G3 OOF prediction, actual, capacity로 outer-train/outer-valid 내부에서만 계산한다. Detector inference feature에는 actual, residual, error rate, FiCR class 또는 label을 넣지 않는다.

## Paired detector 계약

각 block·direction 조합은 동일 행·fold·label·budget에서 다음을 비교한다.

```text
Detector A = frozen V5 inference-safe feature set
Detector B = Detector A + frozen raw ECMWF feature block
```

Detector A feature set은 V5 구현의 `_detector_features` 결과를 그대로 사용한다. Detector B에는 `build_phase2_feature_block`이 생성한 해당 ECMWF feature를 추가하되 `v6_ecmwf_available`은 feature에서 제외한다. 평가 population은 다음을 모두 만족해야 한다.

- target = `kpx_group_3`
- official row: `actual >= 0.1 × capacity`
- V5 base feature ready
- 해당 ECMWF block의 모든 source column available

ECMWF source coverage는 현재 모든 G3 OOF fold를 포함하지만, availability filter와 fold별 row count를 산출물에 명시한다.

## Forward evaluation과 operating point

평가 split은 기존 frozen OOF fold를 그대로 사용한다.

```text
G3-F1 train -> G3-F2 valid
G3-F1 + G3-F2 train -> G3-F3 valid
```

각 held-out block에서 `5%`, `10%` correction budget을 기록하되 selection primary는 `10%` budget의 cap-matched actual-weighted recoverable FiCR loss capture다. Detector는 balanced logistic regression, median imputation, standard scaling의 V5 구현을 재사용한다.

## Paired uncertainty

Primary incremental metric은 각 held-out 행에 고정된 Detector A/B score를 사용해 날짜를 block으로 재표본화한 뒤, 각 bootstrap sample 안에서 상위 10%를 다시 선택해 계산한 `capture_B - capture_A`다.

- bootstrap unit: local forecast date
- repetitions: `1,000`
- seed: `20260716`
- interval: percentile `95%`
- F2/F3 held-out 행을 합치되 날짜 key는 `valid_fold + date`로 구분

분모가 0인 bootstrap sample은 제외하고, 유효 sample이 900개 미만이면 uncertainty gate를 실패 처리한다.

## Strong gate

각 block·direction branch가 `STRONG_PASS`가 되려면 Detector B가 다음을 모두 만족해야 한다.

- mean binary ROC-AUC `>= 0.75`
- each held-out ROC-AUC `>= 0.65`
- each held-out PR-AUC lift `>= 1.5`
- each held-out top-10% cap-matched FiCR loss capture `>= 0.25`
- F2와 F3 각각에서 `capture_B - capture_A > 0`
- 전체 paired mean AUC delta 또는 mean capture delta가 양수
- paired bootstrap 95% lower bound `> 0`
- valid bootstrap count `>= 900`

Metric undefined, OOF key mismatch, external feature schema mismatch 또는 inference-forbidden feature 발견 시 branch는 `INTEGRITY_FAIL`이다. 일부 기준만 만족하면 `EXPLORATORY_ONLY`, AUC mean/min이 0.60 미만이면 `CLOSED`다.

## Phase 5 진입 계약

한 개 이상의 branch가 `STRONG_PASS`일 때만 Phase 5를 연다. Phase 5는 통과 branch의 detector probability를 이용해 기존 XGB G3 slot과 해당 ECMWF XGB 후보 사이의 deterministic conditional composition catalog를 결과 확인 전에 고정하고 forward-nested 평가한다. 아무 branch도 통과하지 못하면 Phase 4를 `CLOSED_NO_DETECTABLE_REGIME`으로 종료하며 Phase 5를 실행하지 않는다.

모든 산출물은 외부데이터 provenance가 승인될 때까지 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.

## 산출물

- `configs/gbdt_v6_phase4a_detector_catalog.json`
- `reports/analysis_runs/gbdt_v6_phase4a_paired_operating_points.csv`
- `reports/analysis_runs/gbdt_v6_phase4a_paired_row_scores.csv`
- `reports/analysis_runs/gbdt_v6_phase4a_paired_bootstrap.csv`
- `reports/gbdt_v6_phase4a_decisions.json`
- `reports/gbdt_v6_phase4a_report_ko.md`
