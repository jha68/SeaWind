# Training Backends

`scripts/run_training.py`는 로컬 CPU 실행만 담당합니다. 대회측 A100 GPU 실행은
별도의 BARAM runner를 사용하며 자동 fallback하지 않습니다.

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
- 원격 payload를 만들거나 네트워크를 사용하지 않는다.

## BARAM A100 GPU

BARAM GPU 작업은 `scripts/gpu/gpu-run`으로 제출하고 `gpu-status`, `gpu-log`,
`gpu-pull`로 관리합니다. SSH, source snapshot, GPU lock, 결과 검증을 포함한 전체 절차는
`docs/baram_gpu_runner_usage.md`를 따릅니다.

## 공통 옵션

| 옵션 | 의미 |
|---|---|
| `--backend` | `local-cpu` |
| `--local-python` | 로컬 Python 실행 파일 경로 |

`--` 뒤에는 실제 학습 명령을 지정합니다.
