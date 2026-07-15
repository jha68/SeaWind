# GBDT V5 Phase 0~2 Official/FiCR 진단

- 발견 run: 60
- 원본 OOF 재검산 가능 run: 58
- 원본 OOF 누락 run: 2 (WARN)
- canonical OOF rows: 48,265
- key fingerprint: `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`
- G1/G2 temporal evidence: partial winter transfer만 가능
- G3 cross-winter: NOT_AVAILABLE, forward seasonal stability만 사용

## Peak cohort boundary audit

- kpx_group_1:2023-12: bias=-0.0508, 8~10% actual mass=405257.7, optimistic boundary gain ceiling=0.063151
- kpx_group_1:2024-01: bias=-0.0301, 8~10% actual mass=650726.4, optimistic boundary gain ceiling=0.116219
- kpx_group_2:2023-12: bias=+0.0179, 8~10% actual mass=500381.9, optimistic boundary gain ceiling=0.079425
- kpx_group_2:2024-01: bias=+0.0814, 8~10% actual mass=601551.7, optimistic boundary gain ceiling=0.116374
- kpx_group_3:2023-11: bias=-0.0280, 8~10% actual mass=401670.8, optimistic boundary gain ceiling=0.062206
- kpx_group_3:2024-01: bias=-0.0149, 8~10% actual mass=337107.3, optimistic boundary gain ceiling=0.066170

## 해석 계약

- SCADA는 원인 감사용 teacher signal이며 inference feature가 아니다.
- Phase 2 detector는 cap·방향별 recoverable failure를 inference-safe feature로 탐지해야 한다.
- 현재 결과만으로 Phase 3 학습을 허가하지 않는다.

## Official-only peak 재정렬

일반 MAE peak가 official 평가 대상에서도 그대로 유지되는지 V3 anchor로 다시 확인했다.

- G1: 2023-12와 2024-01이 유지됐다.
- G2: 2023년 peak는 2023-12에서 **2023-07**로 변경됐고, 2024-01은 유지됐다.
- G3: 2023년 peak는 2023-11에서 **2023-07**, 2024년 peak는 2024-01에서 **2024-03**으로 변경됐다.

따라서 G2 2023-12와 G3 2023-11/2024-01의 all-row MAE 원인 분석을 official FiCR 개선 우선순위로 곧바로 사용하면 안 된다.

## Phase 2 detectability 결과

- 방향×cap boundary branch 18개 중 strict gate 통과는 0개다.
- `boundary_3_under_cap1`과 shared hard-state는 일부 분류 지표가 양호했지만 10% correction budget의 최소 recoverable-loss capture가 각각 약 5.0%, 12.6%에 그쳐 `exploratory_only`다.
- G2 event detector는 fold AUC가 0.619와 0.854로 크게 갈려 temporal stability gate를 통과하지 못했다.
- NWP 기반 high-wind proxy는 세 그룹 모두 최소 AUC 0.925 이상으로 `strong_pass`했다. 다만 이는 SCADA high-wind teacher state를 재현할 수 있다는 뜻이며, residual 보정 방향·크기의 안정성을 증명하지 않으므로 `diagnostic_only`다.

## Cheap policy와 가설 동결

3% capacity cap 기준 cheap policy의 oracle FiCR gain 회수율은 다음과 같다.

- G1: 33.2%
- G2: 5.6%
- G3: 11.4%

사전 동결한 80% cheap-only 기준과 complex-branch detectability 기준을 모두 만족한 branch가 없었다. 최종 freeze는 28개 branch 중 `closed=25`, `diagnostic_only=3`, `complex_allowed=0`, `cheap_only=0`이다. 따라서 Phase 3 신규 forecast/residual 학습은 gate에 의해 시작하지 않는다.

## Public alignment와 실제 제출 근거

- actual score가 등록된 제출은 11건이지만 추적 가능한 lineage와 prediction-delta cluster는 각각 3개뿐이다.
- effective independent count는 3이므로 public alignment는 `warning_only`이며 fitted public selection에 사용하지 않는다.
- G2 LGB global removal은 `CLOSED_BY_ACTUAL`, G2 Cat alpha와 G3 XGB alpha 미세조정은 `CLOSED_BY_ACTUAL_NO_MATERIAL`로 고정했다.
- 팀 최고 `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30`은 파일이 없어 `metadata_only`다. 파일과 provenance 확보 전에는 diversity·blend를 계산하지 않는다.
