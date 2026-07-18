# G3 External Upgrade Version A 결과 보고서

## 기술 요약

A3 family transfer에서는 **CatBoost diversity 후보만 최종 gate를 통과했다.**
confirmatory F2+F3를 합쳐 다시 계산한 결과, CatBoost component 자체는 실제 V3
Cat anchor 대비 `+0.006471`, 기존 G3 ensemble의 Cat 60% slot만 교체했을 때는
`+0.002195` 개선됐다. 이 slot 개선은 FiCR `+0.003447`, 1-nMAE
`+0.000944`로 구성되어, 이번에도 FiCR이 더 큰 기여를 했다.

CatBoost direct 후보는 pooled fixed-slot score가 `+0.000507`이었지만 F2에서
`-0.001256`으로 악화되어 탈락했다. XGBoost는 native replay가 prediction
correlation과 clipping 계약을 통과하지 못했으므로 외부 feature 전이를 학습하지
않고 `BLOCKED_REPLAY`로 종료했다.

## CatBoost diversity만 안정적인 family transfer였다

| 후보 | Component Δ | Fixed-slot Δ | Fixed-slot FiCR Δ | Fixed-slot 1-nMAE Δ | F2 Δ | F3 Δ | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Cat direct | +0.003736 | +0.000507 | -0.000592 | +0.001605 | -0.001256 | +0.002324 | `FAIL_CONFIRMATORY_DIRECTION` |
| Cat diversity | **+0.006471** | **+0.002195** | **+0.003447** | **+0.000944** | 0.000000 | **+0.004505** | `PASS` |
| XGB direct | — | — | — | — | — | — | `BLOCKED_REPLAY` |
| XGB diversity | — | — | — | — | — | — | `BLOCKED_REPLAY` |

Cat diversity 후보는 F1 근거만으로 full external package를 선택할 수 없었기 때문에
F1·F2 예측을 native replay와 완전히 동일하게 유지했다. F1+F2 이력에서 diversity
조건이 충족된 뒤 F3와 최종 refit에만 GEFS mean/spread, KMA-safe, ECMWF
DET/ENFO/thermo 패키지를 적용했다. 따라서 F2의 0 delta는 누락이 아니라 의도된
forward-nested no-op이며, `+0.002195`는 F3의 held-out 개선으로만 만들어졌다.

Hard-cohort 최저 fixed-slot delta는 `-0.001187`로 동결 guard `-0.002` 안에
있었고, prediction volume shift도 `+0.000705`로 작았다. 가장 큰 개선 구간은
anchor high-output cohort였고, native-gap 상위 구간은 거의 중립이었다. 즉 이번
후보는 단순히 LDAPS-GFS gap이 큰 행만 고치는 정책이라기보다 G3 F3의 외부 예보
패키지 보강 효과로 해석해야 한다.

## Direct 후보는 평균 개선만으로 승격할 수 없었다

Direct 후보는 F1에서 DET, F1+F2에서 ENFO를 선택하는 forward map을 적용했다.
Component 수준에서는 `+0.003736`이었지만, 실제 ensemble slot에서는 FiCR이
`-0.000592` 악화됐고 F2 방향도 음수였다. F3의 양수 결과만 보면 채택할 수
있었지만 confirmatory fold 방향성 gate가 이를 차단했다. 이는 full-OOF 평균보다
forward-nested 안정성을 우선하도록 설계한 Version A 선택 규칙이 실제로 필요한
후보를 걸러낸 사례다.

## Replay 결과는 family별로 달랐다

- CatBoost native replay는 기존 GPU anchor와 OOF 예측이 수치적으로 동일했다.
  다만 과거 artifact에 seed/thread와 dtype 계약이 완전하게 남아 있지 않아 상태는
  `COMPATIBILITY_REPLAY`다.
- XGBoost replay는 실제 anchor 대비 pooled component `-0.001344`, fixed slot
  `-0.001491`이었고 prediction correlation은 `0.996358`이었다. 공식 score 절대
  차이는 `0.000243`으로 작았지만 clipping count, mean/P99/max prediction-delta
  guard를 통과하지 못해 `REPLAY_FAILED`로 분류했다.
- XGBoost 실패는 외부 feature의 부정적 결과가 아니다. 외부 전이를 열기 전에
  native 학습 경로의 재현성이 확보되지 않았기 때문에 attribution을 보류한 것이다.

## 평가 범위와 지표 정의

- 대상은 `kpx_group_3`의 frozen rolling 3-fold OOF다.
- A3 확인 근거는 discovery-only F1을 제외한 F2+F3 행을 합쳐 공식 지표를 다시
  계산한 값이다. Fold delta의 단순 평균이 아니다.
- `Component Δ`는 family 후보와 해당 V3 family anchor의 official score 차이다.
- `Fixed-slot Δ`는 G3 V3 ensemble에서 CatBoost 60% 또는 XGBoost 35% slot만
  후보로 교체한 뒤 원래 ensemble과 비교한 official score 차이다.
- 모든 외부 source는 local experiment only다. Open-Meteo는 사용하지 않았고,
  외부 데이터 provenance 승인 전에는 제출 CSV 생성이 금지된다.

## 한계와 강건성

이번 PASS는 F3 한 fold에서 외부 패키지가 개선된 결과다. Forward selection으로
F2를 no-op 처리해 선택 편향을 줄였지만, 여러 겨울에 걸친 독립 재현을 뜻하지는
않는다. 또한 Cat diversity는 여러 외부 block을 함께 사용하므로 개별 source의
순수 효과가 아니라 package-level transfer다. 개별 attribution은 앞선 LightGBM
A1 결과를 참고해야 한다.

XGBoost branch는 성능 실패가 아니라 replay 무결성 실패로 닫혔다. 따라서 A4에서
XGBoost 외부 후보를 임의로 복원하거나 gate를 완화해서는 안 된다.

## 다음 단계

1. A4에서는 `g3a_cat_diversity` 한 후보만 frozen 60% Cat slot replacement로
   조합 검증한다.
2. A4 weight search가 열리더라도 F2/F3 forward-nested 방식으로 weight를 선택하고,
   동일 evaluation key의 V3 anchor와 비교한다.
3. A5 확인 학습 전에는 distribution shift, test gate coverage, prediction volume과
   외부 데이터 provenance를 다시 감사한다.
4. provenance가 승인되기 전까지 결과 상태는 로컬 OOF `RUNNING`, 제출 상태는
   `BLOCKED_PROVENANCE`로 유지한다.

## 근거 산출물

- A3 family replay·transfer: `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- A3 동결 catalog: `configs/gbdt_g3_version_a_family_transfer_catalog.json`
- LightGBM source attribution: `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- Forward survivor 선택: `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- Package controls: `reports/analysis_runs/gbdt_g3_version_a_package_metrics.csv`
