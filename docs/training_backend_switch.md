# Training Backend Switch

`scripts/run_training.py`를 사용하면 실제 학습 명령을 바꾸지 않고 backend만 선택할 수 있다. 자동 fallback은 이미 진행된 학습을 다른 환경에서 중복 실행할 수 있으므로 사용하지 않는다.

## Local CPU

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python scripts/run_training.py \
  --backend local-cpu -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

`local-cpu`는 다음을 보장한다.

- `python` 또는 `python3` 명령을 `--local-python` 실행 파일로 교체한다.
- `SEAWIND_USE_GPU=0`을 설정한다.
- stdout을 unbuffered로 실행한다.
- Colab payload를 만들거나 네트워크를 사용하지 않는다.

## Colab CPU

```bash
/config/workspace/.tools/seawind-lgbm/bin/python scripts/run_training.py \
  --backend colab-cpu \
  --session seawind-cpu \
  --include-reports -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

## Colab GPU

```bash
export PATH=/config/.local/bin:$PATH

/config/workspace/.tools/seawind-lgbm/bin/python scripts/run_training.py \
  --backend colab-gpu \
  --gpu T4 \
  --session seawind-gpu \
  --include-reports -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

Colab GPU에서는 `accelerator_config.py`를 통해 CatBoost와 XGBoost에 GPU 설정이 들어간다. LightGBM은 Colab에서도 CPU를 사용한다.

## 공통 옵션

| 옵션 | 의미 |
|---|---|
| `--backend` | `local-cpu`, `colab-cpu`, `colab-gpu` 중 하나 |
| `--local-python` | 로컬 Python 및 Colab launcher Python 경로 |
| `--session` | Colab session 이름 |
| `--gpu` | `colab-gpu`에서 사용할 GPU 종류 |
| `--include-existing-outputs` | Colab payload에 기존 model/submit 포함 |
| `--include-reports` | Colab payload에 기존 dashboard report 포함 |
| `--no-merge-results` | Colab 결과를 repository에 바로 병합하지 않음 |
| `--keep` | 실행 후 Colab session 유지 |
| `--force-new` | 같은 이름의 Colab session을 교체 |

Backend를 바꿀 때 `--` 뒤의 학습 명령은 그대로 유지한다.
