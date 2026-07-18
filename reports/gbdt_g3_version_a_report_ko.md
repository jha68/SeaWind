# G3 External Upgrade Version A 결과 보고서

## 기술 요약

A5 확인에서는 A4 `cat_only` 개선을 재현하지 못했다. 동일한 현재 실행 환경에서
CatBoost seed 42 대조군과 seed 20260718 확인군을 다시 학습한 결과, portfolio
총점 delta는 각각 `-0.000134`, `-0.000028`이었고 FiCR도 각각 `-0.000443`,
`-0.000262`였다. 일 단위 paired bootstrap의 총점 양수 비율도 `36.6%`, `48.8%`에
그쳤다. 따라서 최종 확인 결정은 **`HOLD_LOCAL_ONLY`**이며, A4의 양수 point
estimate를 제출 후보로 승격하지 않는다.

특히 과거 A4 seed-42 artifact와 현재 seed-42 재현 run은 NumPy/Pandas 환경이
달랐고 같은 seed인데도 부호가 바뀌었다. 이번 A5는 현재 환경 fingerprint를 두
seed 사이에서 동일하게 고정해 seed 비교를 다시 수행했다. 두 run 모두 gate를
통과하지 못했으므로 개선은 환경·seed 변화에 견고하지 않다는 결론이다.

A4 frozen-slot composition에서는 **CatBoost diversity 단독 교체만 최종 gate를
통과했다.** V3 전체 portfolio의 F2+F3 동일 행에서 총점 `+0.000485`, FiCR
`+0.000753`, 1-nMAE `+0.000217`이었고, G3 내부 점수는 `+0.002195`였다.
LGB ENFO 단독은 G3 component 수준의 개선이 실제 5% ensemble slot에서는
유지되지 않았으며, Cat+LGB 결합도 F3에서는 개선됐지만 FINAL branch와
hard-cohort guard가 닫혔다. 따라서 A4의 로컬 승격 후보는 `cat_only`다.

A3 family transfer에서는 **CatBoost diversity 후보만 family gate를 통과했다.**
confirmatory F2+F3를 합쳐 다시 계산한 결과, CatBoost component 자체는 실제 V3
Cat anchor 대비 `+0.006471`, 기존 G3 ensemble의 Cat 60% slot만 교체했을 때는
`+0.002195` 개선됐다. 이 slot 개선은 FiCR `+0.003447`, 1-nMAE
`+0.000944`로 구성되어, 이번에도 FiCR이 더 큰 기여를 했다.

CatBoost direct 후보는 pooled fixed-slot score가 `+0.000507`이었지만 F2에서
`-0.001256`으로 악화되어 탈락했다. XGBoost는 native replay가 prediction
correlation과 clipping 계약을 통과하지 못했으므로 외부 feature 전이를 학습하지
않고 `BLOCKED_REPLAY`로 종료했다.

## A5 동일 환경 확인 결과

| 확인 run | Portfolio Δ | 1-nMAE Δ | FiCR Δ | F2 Δ | F3 Δ | Worst hard cohort | Bootstrap 양수율 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seed 42 current-env control | -0.000134 | +0.000175 | -0.000443 | 0.000000 | -0.000215 | -0.006278 | 36.6% | `FAIL_TEST_DISTRIBUTION` |
| seed 20260718 | -0.000028 | +0.000207 | -0.000262 | 0.000000 | -0.000043 | -0.003153 | 48.8% | `FAIL_TEST_DISTRIBUTION` |

두 run 모두 1-nMAE는 조금 좋아졌지만 FiCR 손실이 더 커서 총점이 하락했다.
이번에도 상위권 후보의 채택 여부를 가른 것은 평균 오차보다 FiCR이었다. F2는
forward-nested no-op이라 정확히 0이고, 실제 차이는 F3에서 발생했다.

두 run의 environment fingerprint는
`53b3ad558b592b313fb854da0a5559623dd86b2e3554ba459357dc3c6351e682`로 동일하다.
Test 분포는 historical fold-month 기반 volume·upper-tail guard에서도 실패했다.
전체 기간 volume shift는 `-3.9780%`, `-3.8869%`였지만, seed-42는 월 6개,
seed-20260718은 월 5개가 동결 envelope를 벗어났다. 따라서 종료 근거는 pooled
score, FiCR, hard-cohort, bootstrap 재현성, 월별 distribution shift가 모두
같은 방향이다. A5는 총 2개 forecast run과 1,000회 paired day-block bootstrap을
사용해 동결 예산 안에서 종료했다.

## A6 최종 closeout

A6는 A0~A5의 29개 canonical 분석 artifact와 A4 G3-only prediction proof,
A6 authorization decision을 합쳐 33개 항목의 analytical manifest를 생성했다.
최종 상태는 다음과 같다.

| Gate | 최종 상태 | 해석 |
|---|---|---|
| Provenance | `BLOCKED_PROVENANCE` | GEFS·KMA·ECMWF의 제출용 재현·라이선스 package 미완성 |
| Integrity | `PASS` | test 8,760행 중 G1/G2 exact, G3만 8,520행 변경 |
| Distribution | `FAIL_A5_CONFIRMATION_DISTRIBUTION` | 두 확인 run 모두 월별 fold-month guard 실패 |
| Confirmation | `HOLD_LOCAL_ONLY` | 현재 환경의 두 seed 모두 성능·bootstrap 확인 실패 |
| Submission grade | `BLOCKED_SUBMISSION_GRADE_EVIDENCE` | 제출용 전체 증빙 manifest 미완성 |

따라서 A6 lifecycle은 `COMPLETE`, 최종 결정은 `HOLD_LOCAL_ONLY`, information
queue는 0개다. `_submit.csv`와 자동 업로드는 생성하지 않았다. 외부 데이터가 G3에
신호를 줄 수 있다는 A1/A3의 탐색적 인사이트는 남지만, 현 Cat-only 조합은 제출
가능한 강건한 개선으로 확인되지 않았다.

A6 무결성 감사 중 A4 test composition artifact의 `prediction`은 바뀌었지만
`kpx_group_3` 제출 열이 anchor 값으로 남아 있던 저장 경로 결함도 발견했다.
slot replacement가 두 열을 동시에 갱신하도록 수정하고 A4 산출물을 재생성했다.
수정 후 G1/G2 최대 차이는 정확히 0, G3 최대 차이는 `1,842.999 kWh`, 변경 행은
8,520개이며 `prediction == kpx_group_3` 계약도 성립한다. A4 OOF 성능 수치는 이
저장 열 결함의 영향을 받지 않았지만, 제출 후보 proof에는 반드시 필요한 수정이었다.

## A4 frozen-slot composition 결과

| 조합 | Portfolio Δ | 1-nMAE Δ | FiCR Δ | G3 Δ | F2 Δ | F3 Δ | Worst hard cohort | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LGB ENFO only | -0.000002 | +0.000028 | -0.000032 | -0.000010 | +0.000172 | -0.000109 | -0.003192 | `FAIL_POOLED_SCORE` |
| Cat diversity only | **+0.000485** | **+0.000217** | **+0.000753** | **+0.002195** | 0.000000 | **+0.000786** | -0.001187 | **`PASS`** |
| Cat + LGB nested | +0.000424 | +0.000222 | +0.000626 | +0.001916 | 0.000000 | +0.000688 | -0.002295 | `FAIL_FINAL_BRANCH_CLOSED` |

LGB-only는 F2에서는 양수였지만 F3에서 음수였고 FiCR도 pooled 기준으로
감소했다. 따라서 A1의 LGB component champion이 실제 V3 LGB 5% slot의 개선을
보장하지 않는다는 점이 확인됐다.

Cat+LGB branch는 LGB의 F1 이력이 음수여서 F2에서는 열리지 않았고, F1+F2
이력이 양수로 바뀐 뒤 F3에서만 열렸다. 그러나 full OOF 이력에서는 LGB 단독
방향이 다시 음수가 되어 FINAL branch가 닫혔다. Worst hard-cohort도 `-0.002295`로
동결 guard `-0.002`를 벗어났다. 이 규칙 때문에 F3의 양수 결과만 보고 LGB를 최종
조합에 추가하지 않았다.

F2, F3, FINAL 어느 단계에서도 fixed composition이 weight-search opening 조건을
충족하지 못해 optional weight grid는 실행되지 않았다. 최종 frozen weight는 Cat
`0.60`, XGB `0.35`, LGB `0.05`로 유지하되 Cat component만 diversity 후보로
교체한다.

Test prediction distribution에서 Cat-only의 G3 prediction volume은 V3 대비
`+0.6075%`, 90% capacity 이상 upper-tail 빈도는 `+0.3653%p`였다. 두 값 모두
동결된 `5%` guard 안이며, 월별 volume shift 범위도 `-1.1608% ~ +3.0395%`였다.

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
- A4 `Portfolio Δ`는 G1·G2를 exact parity로 유지한 전체 V3 OOF의 동일 F2+F3
  행에서 공식 지표를 다시 계산한 값이다. G3-only delta와 구분한다.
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

## 최종 판단과 후속 조건

1. Version A는 제출 후보 없이 종료한다. A4 point estimate만으로 Cat-only branch를
   다시 열지 않는다.
2. LGB-only, Cat+LGB, XGB branch도 각각 slot 비물질성, final branch/hard-cohort,
   replay 무결성 사유로 닫힌 상태를 유지한다.
3. 외부 데이터 실험을 다시 열려면 새로운 독립 temporal evidence와 고정된 수치 환경,
   그리고 GEFS·KMA·ECMWF submission-grade provenance package가 먼저 필요하다.
4. 현재 팀 최고 제출과의 prediction diversity 비교는 가능하지만, 그 분석만으로 A5
   confirmation 실패를 우회하거나 제출 CSV를 만들 수 없다.

## 근거 산출물

- A3 family replay·transfer: `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- A4 frozen-slot composition: `reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv`
- A4 distribution audit: `reports/analysis_runs/gbdt_g3_version_a_distribution_audit.csv`
- A4 decision: `reports/analysis_runs/gbdt_g3_version_a_decision.json`
- A5 confirmation metrics: `reports/analysis_runs/gbdt_g3_version_a_confirmation_metrics.csv`
- A5 bootstrap: `reports/analysis_runs/gbdt_g3_version_a_confirmation_bootstrap.csv`
- A5 distribution audit: `reports/analysis_runs/gbdt_g3_version_a_confirmation_distribution_audit.csv`
- A5 decision: `reports/analysis_runs/gbdt_g3_version_a_confirmation_decision.json`
- A6 analytical manifest: `configs/gbdt_g3_version_a_artifact_manifest.json`
- A6 publication manifest: `configs/gbdt_g3_version_a_publication_manifest.json`
- A6 authorization: `reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json`
- A4 changed-target proof: `reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json`
- A6 terminal closeout: `reports/analysis_runs/gbdt_g3_version_a_closeout.json`
- A6 information queue: `reports/analysis_runs/gbdt_g3_version_a_information_queue.json`
- A3 동결 catalog: `configs/gbdt_g3_version_a_family_transfer_catalog.json`
- LightGBM source attribution: `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- Forward survivor 선택: `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- Package controls: `reports/analysis_runs/gbdt_g3_version_a_package_metrics.csv`
