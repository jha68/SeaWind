# GBDT V9 Feature-Level Multi-NWP Fusion 결과 보고서

## 기술 요약

V9은 기존 GFS+LDAPS LightGBM에 cutoff-safe 외부 NWP를 feature-level로 결합해 독립적인 OOF 개선이 재현되는지 검증했다. C5 full interaction은 F2에서 개선됐지만 F3에서 악화되어 standalone 일반화가 불안정했다. C6 full MOS를 기존 V3 LightGBM slot에 고정 교체한 portfolio는 F2+F3 pooled score `+0.002854`, FiCR `+0.005017`을 기록했으나, `g2_2023_12` hard cohort가 `-0.003061` 악화됐다. 실행 예산 감사도 실패했으므로 최종 상태는 `CLOSED_NO_ENSEMBLE_GAIN`이며 final refit과 submission은 생성하지 않았다.

## 평가 범위와 지표

- OOF schema: `rolling_3fold_v3_frozen`
- 기준 모델: C0 `v9_lgb_native_replay` 및 V3 fixed portfolio
- 공식 평가 row: 실제 발전량이 설비용량의 10% 이상인 row
- Total score: `0.5 × (1-nMAE) + 0.5 × FiCR`
- 모든 delta는 동일 evaluation key에서 candidate minus control로 계산했다.
- F1은 discovery, F2는 첫 validation, F3는 F1+F2에서 동결한 policy의 confirmatory 평가다.

## C0를 학습 표면으로 유지했다

C0 native replay는 compatibility parity를 통과했다. C1 official-only control은 F1 전체 score `+0.001220`, FiCR `+0.001902`였지만 target별 결과가 G1 `+0.008344`, G2 `-0.000730`, G3 `-0.005589`로 갈렸다. worst-target gate 실패 때문에 C1을 채택하지 않고 C0를 유지했다.

## C5 standalone 개선은 fold 간 일관되지 않았다

| Stage | Total Δ | FiCR Δ | 해석 |
|---|---:|---:|---|
| F2 | +0.006434 | +0.010077 | 개선 |
| F3 | -0.001774 | -0.003525 | 악화 |
| F2+F3 pooled | +0.001369 | +0.001666 | 평균은 양수지만 불안정 |

C5 `v9_lgb_full_interaction`은 F2에서 강했지만 F3 전체 성능과 특히 G1이 악화됐다. 따라서 외부 feature의 평균 이득만으로 full replacement를 정당화할 수 없다.

## C6 fixed-slot portfolio는 pooled 개선에도 guard를 통과하지 못했다

| 범위 | Total Δ | 1-nMAE Δ | FiCR Δ |
|---|---:|---:|---:|
| F2 | +0.001399 | +0.000962 | +0.001835 |
| F3 | +0.003749 | +0.000516 | +0.006981 |
| F2+F3 pooled | +0.002854 | +0.000690 | +0.005017 |
| G1 | +0.004554 | +0.000975 | +0.008132 |
| G2 | +0.002473 | +0.000595 | +0.004351 |
| G3 | +0.000557 | +0.000371 | +0.000743 |

C6 `v9_lgb_full_mos`의 고정 slot 교체는 전체와 세 target에서 양수였다. 개선의 대부분은 FiCR에서 발생했으며, 외부 NWP+MOS가 일부 정산 경계 실패를 복구할 가능성을 보여준다. 그러나 target 평균은 hard cohort 안정성을 보장하지 않았다.

## G2 2023-12가 최종 promotion을 차단했다

| Hard cohort | Total Δ | FiCR Δ | Guard |
|---|---:|---:|---|
| g1_2023_12 | +0.000824 | +0.000528 | PASS |
| g1_2024_01 | +0.012009 | +0.021922 | PASS |
| g2_2023_12 | -0.003061 | -0.007187 | FAIL |
| g2_2024_01 | +0.013164 | +0.026698 | PASS |
| g3_2023_11 | +0.000523 | +0.000742 | PASS |
| g3_2024_01 | +0.000573 | +0.000706 | PASS |

G2 2023-12에서는 1-nMAE가 `+0.001066` 개선됐지만 FiCR이 `-0.007187` 악화되어 Total이 음수가 됐다. 이는 평균 오차 개선과 6%·8% 정산 경계 보존이 다를 수 있음을 다시 확인한다.

## 무결성·예산·제한

- teacher-blind Phase 0 audit와 native replay는 PASS였다.
- retained reproducibility는 artifact run `7/8`, generation outer fit `36/72`, MOS auxiliary fit `12/12`였다.
- discarded completed work를 포함한 실행 lower bound는 generation `150/72`, MOS `36/12`로 `FAIL_EXECUTION_BUDGET_OVERRUN`이었다.
- KMA publication evidence가 완전 승인되지 않아 submission provenance는 열리지 않았다.
- 이 결과는 OOF predictive evidence이며 외부 NWP가 발전량 오류를 인과적으로 줄인다는 증거는 아니다.

## 결론과 후속 방향

V9 결과는 “외부 NWP가 무효”가 아니라 “현재 full-fusion fixed-slot 정책은 안정적 승격 조건을 만족하지 못함”이다. 후속 실험은 C6 전체 교체를 반복하기보다 G2 2023-12와 유사한 FiCR regression을 막는 target/regime별 bounded policy, 그리고 provenance가 승인된 source만 사용하는 축으로 제한하는 것이 타당하다.

## Canonical source artifacts

- `reports/analysis_runs/gbdt_v9_surface_decision.json`
- `reports/analysis_runs/gbdt_v9_standalone_metrics.csv`
- `reports/analysis_runs/gbdt_v9_portfolio_metrics.csv`
- `reports/analysis_runs/gbdt_v9_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v9_budget_reconciliation.json`
- `reports/analysis_runs/gbdt_v9_closeout.md`
- `reports/analysis_runs/gbdt_v9_closeout_manifest.json`
