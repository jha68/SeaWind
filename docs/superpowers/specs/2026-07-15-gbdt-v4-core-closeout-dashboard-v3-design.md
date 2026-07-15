# GBDT V4 Core Closeout and V3 Dashboard Recovery Design

## 목적

V4 confirmatory actual 결과가 승격 기준에 미달한 사실을 별도 closeout analysis run으로 고정하고, `gbdt_weighted_ensemble_v3` prediction 화면의 월별·시간별·OOF residual 차트 데이터를 복구한다.

## 확인된 원인

`train_gbdt_weighted_ensemble_v3.write_final_outputs()`가 완성된 submission과 OOF artifact를 보유하고도 prediction run의 `monthly`, `hourly`를 빈 배열로, `validation_deviation.available`을 `false`로 고정한다. 공통 prediction renderer는 이 세 필드만 사용하므로 V3 차트가 빈 상태로 렌더링된다. V2 run은 동일 renderer에 월별·시간별·residual profile을 제공해 정상 표시된다.

## 설계

### V3 publisher 복구

- V3 publisher는 저장된 submission을 `report_results.summarize_predictions()`로 집계해 월별 12개와 시간별 24개 profile을 만든다.
- 저장된 V3 OOF prediction은 `report_results.load_validation_deviation()`로 집계해 target별 residual 요약, 월별 MAE, 시간별 bias와 worst rows를 만든다.
- 기존 V3 run은 재학습 없이 추적 중인 submission·OOF artifact에서 같은 집계를 재생성한다.
- source JSON만 수동 보정하지 않는다. 이후 V3 재실행에도 동일 필드가 채워져야 한다.

### V4 core closeout

- `gbdt_v4_phase5_gate`는 actual 판정 근거로 유지한다.
- 별도 analysis run `gbdt_v4_core_closeout`을 생성한다.
- closeout 상태는 `COMPLETE`, 승격 결정은 `RETAIN_V3`, 추천 run은 `gbdt_weighted_ensemble_v3`로 고정한다.
- 통과한 component가 없으므로 composition은 `SKIPPED_NO_PROMOTED_COMPONENT`로 기록한다.
- V4 prediction/submission은 `NOT_CREATED_BY_GATE`로 기록하며 V3 복사본을 만들지 않는다.
- actual delta `+0.0001916288`, 방향 기준 `+0.0003`, champion 기준 `+0.0005`, `STOP_REFINEMENT`를 보고서와 대시보드에 함께 표시한다.

## 데이터 흐름

```text
V3 submission + V3 OOF
  -> V3 publisher profile builders
  -> reports/runs/gbdt_weighted_ensemble_v3.json
  -> results_manifest.json + dashboard.html

Phase 5 gate + submission registry
  -> V4 closeout validator/builder
  -> gbdt_v4_core_closeout.json + Korean report
  -> results_manifest.json + dashboard.html
```

## 오류 처리

- V3 submission 또는 OOF 필수 열이 없으면 profile 생성에 실패하고 빈 차트를 조용히 게시하지 않는다.
- Phase 5가 `WAITING_ACTUAL`이거나 weight search가 열려 있으면 closeout 생성을 거부한다.
- closeout은 final V4 prediction path와 weight path를 항상 `null`로 유지한다.

## 검증 기준

- V3 monthly profile 12개, hourly profile 24개
- V3 validation deviation 활성화 및 월별·시간별 residual 데이터 존재
- closeout `COMPLETE / RETAIN_V3 / SKIPPED_NO_PROMOTED_COMPONENT`
- V4 final submission·weights 미생성
- manifest와 self-contained HTML에 V3 차트 데이터와 closeout run 포함
- 전체 테스트, strict JSON, HTTP dashboard/API 검증 통과

