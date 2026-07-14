# GBDT V4 Phase 0 프로토콜 고정 결과

## 무결성

- OOF schema: `rolling_3fold_v3_frozen`
- OOF row: `48,265`
- key fingerprint: `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`
- legacy protocol, feature hardening, objective 전달 감사: 모두 PASS
- fine sweep semantic 중복 제거, 기존 결과 재사용, alpha 고유성 검사 구현
- backbone control 부재 시 자동 PASS하지 않고 `INCOMPLETE` 처리

## 신규 control 학습 2개

| Family | control | full 계열 robust | core robust | delta | gate |
|---|---|---:|---:|---:|---|
| LightGBM | 기존 `spatial_core` | 0.582498 | 0.580737 | +0.001761 | PASS |
| CatBoost | `cat_spatial_core_genw_a185_v4_control` | 0.576860 | 0.569921 | +0.006939 | PASS |
| XGBoost | `xgb_spatial_core_genw_a185_v4_control` | 0.584092 | 0.583855 | +0.000237 | PASS |

세 family 모두 full 계열 backbone support gate를 통과했다. 이 결과는 family별 최종 backbone을 하나로 통일한다는 뜻이 아니라, Phase 1 이후 후보 비교에서 core 축소형을 기본값으로 쓰지 않는다는 뜻이다.
