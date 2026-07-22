# xRFM V1 실험 결과

## 결론

- 상태: `CLOSED / NO_PROMOTION / NO_SUBMISSION`
- G1은 `full_global_lpq`, G3는 `full_global_l2`가 시간 분리된 W1/W2에서 선택됐다.
- G1-F1 bounded correction은 V3 대비 official score `-0.004454`, FiCR `-0.009714`로 실패해 G2를 실행하지 않았다.
- G3-F1은 score `+0.001888`, FiCR `+0.002590`으로 확장 gate를 통과했지만, G3-F2/F3는 각각 `-0.000665`, `-0.002344`로 재현되지 않았다.
- G3 3-fold pooled bounded delta는 `-0.000379`다. 1-nMAE 성분은 `+0.001242` 좋아졌지만 FiCR이 `-0.002000` 나빠져 최종 score가 하락했다.
- V3를 incumbent로 유지한다. test refit과 submission은 생성하지 않았다.

## 검토 의견 반영

- xRFM의 internal validation과 score window를 완전히 분리했다. 두 target 모두 60일 coverage gate를 통과했고, W1은 train 종료 후 30일 tune와 60일 score, W2는 이전 W1 score를 tune으로 사용했다.
- outer fit은 outer-train 마지막 60일을 tune으로 사용하고 outer validation은 `fit()`에 전달하지 않았다. F2/F3 confirmation도 같은 60일 계약을 재사용했다.
- semantic catalog와 GPU runtime catalog를 분리했다. leaf size는 모델 생성 직전 남은 GPU 메모리로 configured 값을 재계산하고 실제 resolved global `60,000`, local `1,024`를 assert했다.
- `pytabkit==1.7.3`의 HPO 범위를 reference-only로 고정했다. feature×kernel profile을 global/local이 공유하고 V1의 `diag=True`를 공통 고정했다.
- continuous/cyclic만 train median 및 StandardScaler를 적용했다. binary와 one-hot은 scaling하지 않고 one-hot group을 `categorical_info`로 전달했다.
- Python 3.11, PyTorch CUDA 12.x, `xrfm==0.4.5`, `kermac==0.1.4`, `cuda-core[cu12]==0.4.0`을 고정했다. 자동 선택된 cuda-core 1.1.0은 Kermac 0.1.4 JIT API와 호환되지 않아 사용하지 않았다.
- local split용 `default_rfm_params`도 leaf model과 동일한 kernel/HPO/`diag=True`로 명시했다. 생략 시 숨은 기본값 `l2_high_dim`, `diag=False`가 쓰이는 문제를 차단했다.
- Kermac kernel은 병렬 실행 전에 JIT compile했고 cache DB와 wheel/runtime metadata hash를 저장했다.
- functionality smoke 4종과 full-local-lpq scale smoke를 score-blind로 수행했다. full/chunk prediction 차이가 최대 `4.5776e-5`여서 공식 실행은 full prediction으로 동결했다.

## 후보 선택

8개 후보는 compact/full × global/local × l2/lpq다. global/local은 동일 HPO profile을 공유한다.

| target | W1 상위 후보 | W1 score | W2 score | robust score | 최종 선택 |
|---|---|---:|---:|---:|---|
| G1 | full global lpq | 0.578755 | 0.574775 | 0.576168 | `full_global_lpq` |
| G1 | full global l2 | 0.564199 | 0.567310 | 0.565288 |  |
| G1 | compact global lpq | 0.583226 | 0.554472 | 0.564536 |  |
| G1 | compact local lpq | 0.567199 | 0.551045 | 0.556699 |  |
| G3 | full global l2 | 0.524751 | 0.535368 | 0.528467 | `full_global_l2` |
| G3 | compact local lpq | 0.520184 | 0.532138 | 0.524367 |  |
| G3 | full local l2 | 0.524751 | 0.514955 | 0.518384 |  |
| G3 | compact global lpq | 0.520184 | 0.513432 | 0.515795 |  |

G3 W1의 model-train은 1개월뿐이라 local 후보도 한 leaf였고 global과 같은 점수를 냈다. W2에서는 local 후보가 두 leaf로 갈라졌지만 최종 선택은 global이었다.

## Outer 성능과 gate

Primary는 사전에 고정한 다음 bounded correction이다.

`clip(V3 + 0.30 × clip(xRFM - V3, -0.08C, +0.08C), 0, C)`

| target/fold | V3 | xRFM standalone | bounded | score delta | FiCR delta | gate |
|---|---:|---:|---:|---:|---:|---|
| G1-F1 | 0.574222 | 0.559117 | 0.569768 | -0.004454 | -0.009714 | FAIL |
| G3-F1 | 0.544939 | 0.537387 | 0.546826 | +0.001888 | +0.002590 | PASS |
| G3-F2 | 0.563059 | 0.542062 | 0.562394 | -0.000665 | -0.002169 | FAIL |
| G3-F3 | 0.607505 | 0.581669 | 0.605161 | -0.002344 | -0.006442 | FAIL |
| G3 pooled | 0.571565 | - | 0.571186 | -0.000379 | -0.002000 | FAIL |

G3 bounded robust delta는 `+0.000113`이지만 양수 fold가 1/3뿐이고 두 confirmation fold가 기존 score·FiCR gate를 모두 실패했다. 따라서 robust 평균 하나만으로 승격하지 않는다.

## FiCR·correction 진단

| fold | cap 적용률 | V3 residual 상관 | 0→3·4 발전량 | 3·4→0 발전량 | net mass |
|---|---:|---:|---:|---:|---:|
| G1-F1 | 20.99% | 0.909685 | 661,328 kWh | 1,004,799 kWh | -343,471 kWh |
| G3-F1 | 36.37% | 0.847651 | 558,755 kWh | 480,524 kWh | +78,231 kWh |
| G3-F2 | 27.61% | 0.855527 | 654,660 kWh | 724,402 kWh | -69,741 kWh |
| G3-F3 | 21.25% | 0.833388 | 654,530 kWh | 843,810 kWh | -189,279 kWh |

모든 fold에서 bounded prediction의 1-nMAE는 V3보다 소폭 좋아졌다. 그러나 G1·G3-F2·G3-F3에서는 기존 3/4원 구간을 0원으로 이탈한 발전량이 새로 회복한 발전량보다 커 FiCR과 최종 score가 하락했다.

## 자원·재현성

- A100-SXM4-80GB, Python 3.11.15, PyTorch 2.7.1+cu126, CUDA runtime 12.6, driver 580.126.20.
- NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.6.1, pandas 2.2.3, pyarrow 21.0.0.
- scale smoke의 peak CUDA reserved는 약 0.254 GiB, host peak RSS는 약 2.25 GiB였다.
- outer seed 42/43/44는 네 평가 fold 모두 prediction 차이 0, tariff band flip 0, official score 차이 0이었다.
- selected full feature는 fold별 전처리 후 1,330~1,357개 output feature였다.
- score-blind smoke 포함 성공 artifact fit 41개, 진단 저장 오류로 폐기된 완료 fit 3개, 총 완료 fit 44개로 hard budget 96 이내다.
- row-level prediction은 A100 workspace `/home/work/baram2026/workspaces/xrfm_v1/results`에 유지했다. 저장소에는 summary·selection·telemetry·fold/pooled metrics만 보존했다.

## 라이선스와 제출 상태

- xRFM 0.4.5: MIT, PyPI 공개 2026-05-16, Git tag `v0.4.5` commit `0cea9ba107c0a26dc1376a4c61c0d0bfa3e0ee1e`.
- Kermac 0.1.4: MIT, wheel SHA-256 `bec2b1c8f1277fe77ca40c5ad6f1a21483e55d8ea8c70183834ea96dc98b4c4c`.
- xRFM은 사전학습 가중치를 사용하지 않는다. 대회 cutoff 이전 공개 패키지와 허용 라이선스만 사용했다.
- G1 실패로 G2 confirmation은 실행하지 않았고, G3는 독립 F1 gate 통과 후 F2/F3까지 완료했다.
- test refit, test prediction, submission 파일은 모두 생성하지 않았다.
