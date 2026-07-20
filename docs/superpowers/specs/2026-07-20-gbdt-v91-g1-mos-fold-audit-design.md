# GBDT V9.1 G1 Fold-Safe MOS Increment Audit Design

## 목적

기존 V9.1은 C5 external interaction을 F1/F2/F3에서 비교했지만 C6 MOS 증분은 F3에만 존재한다. 이 진단은 G1에 한해 F1/F2의 fold-safe MOS prediction을 추가 생성하여 `C6-like - C5` 증분이 세 fold에서 같은 방향인지 확인한다.

이 작업은 V9.1의 P0~P3 선택 결과를 소급 변경하지 않는다. 새 prediction run이나 별도 결과 보고서를 만들지 않고, 기존 V9.1 attribution·상세 Markdown·closeout manifest·dashboard에 diagnostic evidence로 병합한다.

## 비교 질문

각 G1 validation fold에서 다음 두 예측을 동일 key로 비교한다.

```text
reference = frozen C5 G1 LightGBM prediction
candidate = same C5 parent features + six MOS columns G1 LightGBM prediction
increment = candidate - reference
```

각 fold는 Total 증분과 FiCR 증분이 모두 `> 0`일 때만 positive로 정의한다. 고정 판정은 다음과 같다.

- positive fold 3개: `G1_MOS_TRANSFER_CANDIDATE`
- positive fold 1~2개: `G1_MOS_TARGET_SCOPED_HOLD`
- positive fold 0개: `G1_MOS_DO_NOT_TRANSFER`

전체 pooled 점수나 다른 target의 이득으로 fold 방향 실패를 상쇄하지 않는다.

## Chronology-safe MOS source map

모델 입력 schema는 기존 C6와 동일한 여섯 열을 유지한다.

```text
mos_kpx_group_1_wind_speed_pred
mos_kpx_group_1_wind_speed_missing
mos_kpx_group_2_wind_speed_pred
mos_kpx_group_2_wind_speed_missing
mos_kpx_group_3_wind_speed_pred
mos_kpx_group_3_wind_speed_missing
```

단, 각 consumer fold의 validation 시작 전에 이용 가능한 history만 사용한다.

| G1 consumer fold | G1 MOS | G2 MOS | G3 MOS |
|---|---|---|---|
| G12-F1 | G12-F1 outer-history model | G12-F1 outer-history model | unavailable: `pred=NaN`, `missing=1` |
| G12-F2 | G12-F2 outer-history model | G12-F2 outer-history model | G3-F1 outer-history model |
| G12-F3 | 기존 signed C6 F3 prediction 재사용 | 기존 signed C6 F3 prediction 재사용 | 기존 signed C6 F3 prediction 재사용 |

G3-F1의 train interval은 2023-01-01 이상 2023-07-01 미만이므로 G1 F2 validation인 2023-07-01 이후에 사용할 수 있다. 반면 G1 F1 validation 전에 이용 가능한 G3 history는 없으므로 G3-F1 모델을 G1 F1에 적용하는 것은 금지한다.

## 학습 예산

신규 학습은 F1/F2 진단에만 허용한다.

| 항목 | F1 | F2 | 합계 |
|---|---:|---:|---:|
| MOS source artifact | G1/G2 각 4 fit | G1/G2/G3 각 4 fit | 20 auxiliary fits |
| G1 generation LightGBM | 1 | 1 | 2 fits |
| hyperparameter/feature sweep | 0 | 0 | 0 |
| final refit/test prediction/submission | 0 | 0 | 0 |

기존 C6 authorization ledger와 12-fit budget을 수정하지 않는다. 별도 diagnostic ledger가 fold, source target, training-row fingerprint, fit count와 artifact SHA-256을 기록한다.

## 구현 경계

기존 `augment_with_mos()`와 canonical C6 F3-only guard는 변경하지 않는다. 별도 G1 audit 모듈이 다음만 수행한다.

1. C5 parent bundle과 frozen fold definitions를 로드한다.
2. 위 source map에 따라 fold-safe MOS artifact를 생성한다.
3. G1 train/validation matrix에 동일한 여섯 MOS 열을 추가한다.
4. C6와 동일한 LightGBM objective, weighting, seed, clipping contract로 G1만 학습한다.
5. canonical C5 G1 prediction과 key/actual/capacity가 정확히 일치하는지 검증한다.
6. F1/F2 신규 증분과 기존 F3 C6-minus-C5 증분을 하나의 G1 fold audit로 계산한다.

모든 신규 model과 row-level prediction은 `reports/artifacts/gbdt_v91_g1_mos_fold_audit/`에만 저장하고 Git에는 추가하지 않는다.

## 기존 V9.1 결과 병합

별도 summary/result 파일은 만들지 않는다.

- `gbdt_v91_attribution_metrics.csv`에 contrast `G1_MOS_MINUS_C5_FOLD_AUDIT`의 F1/F2/F3 및 pooled descriptive row를 추가한다.
- `gbdt_v91_decision.json`에 `g1_mos_fold_audit` diagnostic block을 추가한다. 이 block은 P0~P3 screen과 `selected_primary_candidate=P1`을 변경할 수 없다.
- `gbdt_v91_composition_repair_report_ko.md`와 closeout Markdown에 G1 fold 표와 고정 판정을 추가한다.
- closeout manifest와 sidecar를 재생성한다.
- 기존 `gbdt_v91_composition_repair` dashboard card에 표를 추가하며 새 run card를 만들지 않는다.

## 무결성 및 테스트

- F1 G3 MOS prediction은 전부 NaN이고 missing flag는 전부 1이어야 한다.
- F2 G3 MOS는 G3-F1 history만 사용하고 모든 fit label timestamp가 G1 F2 validation 시작보다 빨라야 한다.
- F1/F2 candidate와 C5 reference의 canonical key, actual, capacity가 exact match해야 한다.
- F3 prediction과 metric은 기존 signed C6/C5 evidence와 exact parity여야 한다.
- six-column schema와 순서는 canonical MOS contract와 exact match해야 한다.
- diagnostic ledger 합계는 MOS 20 fit, generation 2 fit이어야 한다.
- P0~P3 composition CSV, selected primary candidate와 S1 sensitivity는 변경하지 않는다.
- `_submit.csv`, test prediction, final model refit을 생성하지 않는다.

## 해석 한계

F1/F2를 새로 확인한 뒤 기존 F3와 합치는 진단이므로 새로운 blind confirmation은 아니다. 세 fold가 모두 양수여도 다음 family 전이를 여는 근거일 뿐 submission 승격 근거가 아니다. KMA provenance는 계속 `HOLD_KMA_PROVENANCE`다.
