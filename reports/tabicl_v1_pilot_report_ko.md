# TabICLv2 V1 Pilot 결과

## 결론

- 상태: `CLOSED / NO_PROMOTION / NO_SUBMISSION`
- Primary는 사전에 동결한 `tabicl_compact_v1` 126개 feature와 mean bounded correction이다.
- G1-F1 primary bounded delta는 `-0.0069572440`, G3-F1 독립 pilot은 `-0.0018463114`다.
- G1/G2 확장과 G3-F2/F3 확장은 열지 않는다. V3가 incumbent로 남는다.
- `spatial_full`은 끝까지 `diagnostic_only`이며 estimator 8 승격 실험을 하지 않는다.
- V3+TabM+TabICL tri-blend는 계산하지 않았고 `non_promotable_diagnostic=true` 계약을 유지한다.

## 동결 계약

- 모델: `tabicl==2.1.1`, Git tag `v2.1.1`, BSD-3-Clause
- checkpoint: `jingang/TabICL@d700cf089377a49ad3cf4d74e3e151c84dfe28b8`
- checkpoint SHA-256: `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`
- wheel SHA-256: `cb4405cc93335c688bc9bcb703c7944032fcf542b43ebb66820f1a5acb5651b1`
- Primary input: physics/schema 기반 compact 126개. TabICL 결과를 본 feature importance 축소는 금지했다.
- Shadow input: spatial full 1,323개 선택 후 outer-train finite 계약으로 1,315개 모델링.
- `±inf → NaN`, outer-train no-finite/constant 열 제거, validation 동일 변환, validation 신규 all-NaN 열 유지.
- 외부 X standard scaling은 사용하지 않았다. TabICL 내부 feature normalization과 y `StandardScaler`는 유지했다.
- mean/median은 한 번의 `predict(output_type=["mean", "median"])` 호출로 저장했다.
- Primary correction: `clip(V3 + 0.30 × clip(TabICL_mean - V3, -0.08C, +0.08C), 0, C)`.
- Smoke는 `offload_mode=auto`, pilot은 scale 측정 후 `offload_mode=gpu`로 명시 동결했다.

## 실행 순서와 자원

| 역할 | 단계 | train / valid | modeled features | estimator | 실제 offload | peak GPU allocated / reserved | 결과 |
|---|---|---:|---:|---:|---|---:|---|
| compact G1-F1 | functionality | 8,664 / 128 | 126 | 1 | GPU | 3.69 / 5.59 GiB | PASS |
| compact G1-F1 | scale | 8,664 / 4,344 | 126 | 1 | GPU | 5.27 / 7.02 GiB | PASS |
| compact G1-F1 | pilot | 8,664 / 4,344 | 126 | 8 | GPU 명시 | 5.27 / 7.02 GiB | COMPLETE |
| compact G3-F1 | functionality | 4,343 / 128 | 126 | 1 | GPU | - | PASS |
| compact G3-F1 | scale | 4,343 / 4,416 | 126 | 1 | GPU | 3.54 / 5.17 GiB | PASS |
| compact G3-F1 | pilot | 4,343 / 4,416 | 126 | 8 | GPU 명시 | 3.54 / 5.29 GiB | COMPLETE |
| full G1-F1 | functionality | 8,664 / 128 | 1,315 | 1 | GPU | 35.32 / 53.73 GiB | PASS, diagnostic |
| full G1-F1 | scale | 8,664 / 4,344 | 1,315 | 1 | GPU | 48.15 / 61.63 GiB | PASS, diagnostic |

compact scale의 peak host RSS는 G1 3.68 GiB, G3 3.79 GiB였다. host RAM은 병렬화 여유가 있었지만, 이번 gate 판정에는 한 fold씩 단독 실행했다. full은 feature 폭 때문에 GPU peak reserved가 compact의 약 8.8배여서 estimator 8 shadow는 비용 대비 가치가 없었다.

## 성능 판정

| target/fold | 후보 | official score | delta vs V3 | 역할 |
|---|---|---:|---:|---|
| G1-F1 | V3 | 0.574222 | 0 | incumbent |
| G1-F1 | TabICL mean standalone | 0.556264 | -0.017958 | diagnostic |
| G1-F1 | mean unbounded λ=.30 | 0.564474 | -0.009749 | diagnostic |
| G1-F1 | mean bounded λ=.30, c=.08 | 0.567265 | -0.006957 | promotion decision |
| G3-F1 | V3 | 0.544939 | 0 | incumbent |
| G3-F1 | TabICL mean standalone | 0.501178 | -0.043760 | diagnostic |
| G3-F1 | mean unbounded λ=.30 | 0.538328 | -0.006610 | diagnostic |
| G3-F1 | mean bounded λ=.30, c=.08 | 0.543092 | -0.001846 | promotion decision |
| G1-F1 | full mean bounded λ=.30, c=.08, estimator 1 | 0.566098 | -0.008124 | non-promotable shadow |

median과 `c=.06`은 모두 사전 계약상 diagnostic-only였고, 어느 경우도 V3를 넘지 못했다.

## 보정 진단

- G1 mean: cap 적용률 23.76%, V3와 prediction 상관 0.9628, residual 상관 0.8971.
- G1 mean FiCR 이동: `0→4` 3행, `0→3` 65행, `4→0` 6행, `3→0` 84행.
- G3 mean: cap 적용률 26.45%, V3와 prediction 상관 0.9565, residual 상관 0.8853.
- G3 mean FiCR 이동: `0→4` 5행, `0→3` 61행, `4→0` 7행, `3→0` 46행.
- G1/G3 모두 새로 3·4원 구간에 들어간 이득보다 기존 3·4원 구간을 이탈한 손실이 primary score에 불리했다.

## 재현성 및 환경

- 동일 머신 functionality 재실행에서 checkpoint, wheel, config, feature order, train/validation/fold key, OOF fingerprint와 source file hash가 모두 일치했다.
- mean/median 모두 `max_abs_diff / capacity=0`, 평균 차이 `0`, official score 차이 `0`이었다.
- 이 관측은 byte-level prediction SHA를 필수 gate로 바꾸지 않는다. 계약은 계속 수치 허용오차를 사용한다.
- Python 3.10.12, PyTorch 2.5.0a0 NVIDIA 24.09, CUDA runtime 12.6, driver 580.126.20.
- NumPy 1.26.4, SciPy 1.14.0, scikit-learn 1.5.1, pandas 2.2.2, TabICL 2.1.1.
- GPU: NVIDIA A100-SXM4-80GB. AMP on, TF32 off, deterministic algorithms off, cuDNN benchmark off.
- 원격 데이터 로딩을 위해 사용자 영역에 `openpyxl==3.1.5`와 dependency `et-xmlfile==2.0.0`을 추가했다. 기존 CUDA/PyTorch는 변경하지 않았다.

## 실행 ID

- 재현성 기준: `hajunseo_tabicl_compact_func_20260722j`
- 재현성 반복: `hajunseo_tabicl_compact_func_repeat_20260722a`
- G1 scale: `hajunseo_tabicl_compact_scale_20260722a`
- G1 pilot: `hajunseo_tabicl_compact_g1f1_pilot_20260722a`
- G3 functionality: `hajunseo_tabicl_compact_g3f1_func_20260722a`
- G3 scale: `hajunseo_tabicl_compact_g3f1_scale_20260722a`
- G3 pilot: `hajunseo_tabicl_compact_g3f1_pilot_20260722a`
- full functionality: `hajunseo_tabicl_full_g1f1_func_20260722a`
- full scale: `hajunseo_tabicl_full_g1f1_scale_20260722a`

모든 row prediction과 상세 telemetry는 Git 밖의 `/config/gpu/results/<run_id>`에 보관했다. submission은 생성하지 않았다.
