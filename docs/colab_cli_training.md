# Colab CLI Training Guide

로컬 CPU와 Colab CPU/GPU 사이를 자주 전환할 때는 직접 이 스크립트를 호출하는 대신 `scripts/run_training.py`를 사용한다. 공통 명령은 `docs/training_backend_switch.md`에 정리되어 있다.

이 문서는 SeaWind 학습을 Google Colab CLI 런타임으로 보내는 방법을 정리합니다.

## 전제

Google Colab CLI는 로컬 터미널에서 Colab CPU/GPU/TPU 런타임을 만들고, 로컬 파일 실행, 파일 업로드/다운로드, Drive mount를 처리하는 도구입니다. 공식 저장소는 `googlecolab/google-colab-cli`입니다.
현재 공식 README 기준으로 로컬 CLI는 Linux/macOS를 지원하고 Windows는 지원하지 않습니다.

로컬에 CLI를 설치합니다.

```bash
python -m pip install google-colab-cli
colab version
```

처음 실행하면 Google 인증이 필요할 수 있습니다.

## 기본 실행

레포 루트에서 실행합니다.

```bash
cd /config/workspace/SeaWind
python scripts/colab_train.py --gpu T4 -- \
  python train_gbdt_candidates_v2.py --candidates minimal
```

동작 흐름:

1. `open/train`, `open/test`, `open/sample_submission.csv`와 학습 코드를 `.colab/payloads/`에 압축합니다.
2. `colab new -s seawind-train --gpu T4`로 런타임을 만듭니다.
3. payload를 `/content/seawind_payload.tar.gz`에 업로드합니다.
4. Colab에서 의존성을 설치하고 지정한 학습 명령을 실행합니다.
5. `reports/`, `open/*_submit.csv`, `open/*_models/`를 `/content/seawind_results.tar.gz`로 묶어 내려받습니다.
6. 기본값은 `.colab/results/<session>_<timestamp>/`에 결과를 풀고, 새로 만든 세션은 종료합니다.

## 결과를 레포에 바로 병합

기존 로컬 산출물을 갱신하려면 `--merge-results`를 붙입니다.

```bash
python scripts/colab_train.py --gpu L4 --merge-results -- \
  python train_gbdt_candidates_v2.py --candidates stage1
```

기존 Colab 세션을 유지하고 디버깅하려면 `--keep`을 붙입니다.

```bash
python scripts/colab_train.py --gpu T4 --keep -- \
  python train_gbdt_candidates_v2.py --candidates stage1
```

같은 이름의 세션을 새 GPU 타입으로 다시 만들려면 `--force-new`을 사용합니다.

```bash
python scripts/colab_train.py --session seawind-a100 --gpu A100 --force-new -- \
  python train_gbdt_candidates_v2.py --candidates phase4
```

## GPU 적용 범위

`scripts/colab_train.py`에서 `--gpu`를 주면 원격 학습 환경에 `SEAWIND_USE_GPU=1`이 설정됩니다.

- XGBoost 모델은 `device="cuda"`를 추가합니다.
- CatBoost 모델은 `task_type="GPU"`, `devices="0"`을 추가합니다.
- LightGBM 모델은 기본 CPU 설정을 유지합니다. 일반 pip wheel 환경의 LightGBM GPU 학습은 Colab에서 바로 재현성이 낮아 자동 전환하지 않습니다.

로컬에서 직접 GPU 설정을 테스트할 때도 같은 환경변수를 사용할 수 있습니다.

```bash
SEAWIND_USE_GPU=1 python train_gbdt_backbone_v3.py --skip-integrity-audit
SEAWIND_USE_GPU=1 python train_gbdt_weight_sweep_v3.py
```

## 기존 산출물이 필요한 명령

weighted ensemble 학습처럼 기존 `open/*_models/`와 제출 파일을 입력으로 쓰는 명령은 기본 payload만으로 부족합니다. 이 경우 기존 산출물까지 포함합니다.

```bash
python scripts/colab_train.py --gpu T4 --include-existing-outputs -- \
  python train_gbdt_weighted_ensemble_v2.py
```

현재 보고서 상태까지 원격으로 가져가야 하면 `--include-reports`도 추가합니다.

## GBDT V9 bounded phases

V9 alias는 하나의 gate만 실행하며 `v9-run-all`이나 implicit chaining을 제공하지 않습니다.
각 phase가 이전 canonical report를 입력으로 받고 다음 phase가 사용할 결과를 로컬에
되돌리도록 모든 V9 alias에 `--include-reports --merge-results`를 함께 지정해야 합니다.

```bash
python scripts/colab_train.py --include-reports --merge-results -- v9-phase0
python scripts/colab_train.py --include-reports --merge-results -- v9-controls
python scripts/colab_train.py --include-reports --merge-results -- v9-source
python scripts/colab_train.py --include-reports --merge-results -- v9-interaction
python scripts/colab_train.py --include-reports --merge-results -- v9-mos
python scripts/colab_train.py --include-reports --merge-results -- v9-compose
python scripts/colab_train.py --include-reports --merge-results -- v9-confirmation
python scripts/colab_train.py --include-reports --merge-results -- v9-closeout
```

## 주의

- `open/train/`과 `open/test/`는 Git에 포함되지 않는 원본 데이터입니다. Colab로 보내는 머신에 이 파일들이 있어야 합니다.
- GPU가 항상 빠른 것은 아닙니다. 이 레포의 LightGBM 계열은 CPU 병렬화가 이미 켜져 있고, GPU 이점은 주로 XGBoost/CatBoost 후보에서 기대할 수 있습니다.
- Colab 런타임은 세션/할당량/유휴 종료 영향을 받습니다. 긴 학습은 `--keep`으로 로그를 확인하면서 돌리는 편이 안전합니다.
