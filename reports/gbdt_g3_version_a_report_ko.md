# G3 External Upgrade Version A 결과 보고서

## 목적

G3에서 GFS·LDAPS 기본 예보에 외부 기상 블록을 추가했을 때의 효과를 원천별로
분리하고, LightGBM에서 확인한 후보가 CatBoost와 XGBoost로도 이전되는지
forward-nested OOF 기준으로 검증한다.

## 현재 상태

Version A는 A3 family transfer 검증까지 진행 중이다. A3 artifact가 생성되어도
terminal decision이 기록되기 전까지 대시보드 lifecycle은 `RUNNING`이다.
외부 데이터 provenance 승인이 완료되지 않았으므로 이 보고서는 로컬 OOF 분석
결과만 다루며 대회 제출을 승인하지 않는다.

## A3 검증 계약

- CatBoost와 XGBoost 각각 native replay를 먼저 확인한다.
- replay gate를 통과한 family만 direct survivor와 선택적 diversity survivor를 학습한다.
- F2 후보는 LightGBM F1 이력, F3 후보는 F1+F2 이력으로 선택하여 같은 validation
  label로 feature block을 선택하고 평가하는 편향을 막는다.
- family component 효과와 기존 V3 ensemble slot에 고정 비중으로 교체했을 때의
  효과를 구분한다.
- hard cohort, fold 방향성, prediction volume, schema·provenance guard를 함께 본다.

## 결과 출처

A3 수치는 생성 전 값을 추정하거나 채우지 않는다. 실제 결과가 준비되면 아래
source-backed artifact를 대시보드가 직접 읽는다.

- family replay·transfer: `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- LightGBM source attribution: `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- forward survivor 선택: `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- 고정 slot 조합: `reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv`
- terminal decision: `reports/analysis_runs/gbdt_g3_version_a_decision.json`

Family metrics가 아직 없으면 대시보드의 해당 표가 비어 있는 것은 성능이 0이라는
뜻이 아니라 평가 artifact가 아직 생성되지 않았다는 뜻이다.

## 다음 판단

A3가 끝나면 native replay 적합성, direct/diversity survivor의 component delta,
fixed-slot delta 및 guard를 함께 검토한다. A4 조합 탐색과 A5 확인 학습은 동결된
Version A gate를 통과한 후보에 한해 연다.
