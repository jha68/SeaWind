# BARAM 2026 GPU Remote Runner Design

작성일: 2026-07-20

상태: 사용자 P0/P1 재검토 의견 반영, 최종 검토 대기

## 1. 목표

Coolify의 code-server를 코드·Git·Codex 작업의 기준 환경으로 유지하고,
대회 GPU 서버는 격리된 학습 실행기로 사용한다. Codex는 로컬 변경을 안전하게
동기화하고, 원격 학습을 시작·감시하며, 소형 결과를 회수할 수 있어야 한다.

## 2. 현재 확인된 환경

- code-server 사용자와 홈: `abc`, `/config`.
- `/config`는 이미 Docker persistent volume으로 마운트되어 있다. 같은 경로에
  새 volume을 추가하지 않는다.
- code-server에는 OpenSSH client가 있고 `rsync`는 없다.
- SSH 개인키는 `/config/.ssh/id_container`에 저장하며 mode `0600`을 요구한다.
- 로컬 기준 저장소는 `/config/workspace/SeaWind`이고 현재 V9 작업 경로는
  `/config/workspace/SeaWind/.worktrees/gbdt-v7-sdd`다.
- 원격 접속 endpoint는 `work@proxy3.ainexus.ktcloud.com:10759`다.
- 팀 식별자는 `hajunseo`로 고정한다.

## 3. 운영 원칙

1. 로컬 Git worktree가 코드의 단일 기준이다.
2. 원격 공용 루트에 코드를 직접 덮어쓰지 않는다.
3. 원격 개인 경로는 확인된 영구 base 아래
   `workspaces/hajunseo/`로 제한한다.
4. 공용 데이터는 읽기 전용으로 취급한다.
5. 각 실행은 고유한 `RUN_ID`, 코드 snapshot, 상태, 로그, 출력을 갖는다.
6. GPU 잠금은 실제 원격 filesystem에서 contention test를 통과한 backend로만
   원자적으로 획득하며 검증된 backend가 없으면 실행을 거부한다.
7. 대형 모델과 row-level 산출물은 원격에 유지하고 기본 pull 대상에서 제외한다.
8. 개인키, 환경 파일, 결과 디렉터리는 Git에 추가하지 않는다.

## 4. 구성 요소

### 4.1 code-server 이미지

현재 code-server 이미지 계열과 버전을 확인해 고정한 custom Dockerfile을 만든다.
이미지에는 `openssh-client`와 `rsync`만 추가한다. `/config`의 기존 persistent
volume을 그대로 재사용한다. 실제 Coolify 재배포는 세션을 종료할 수 있으므로
사용자가 수행한다.

### 4.2 영구 로컬 설정

```text
/config/.ssh/id_container
/config/.ssh/config
/config/.ssh/known_hosts
/config/gpu/baram.env
/config/gpu/results/<RUN_ID>/
```

SSH host alias는 `baram-gpu`를 사용한다. `StrictHostKeyChecking=accept-new`와
영구 `known_hosts`를 사용하며 host key 변경은 자동 승인하지 않는다. 환경 파일은
owner-only 권한을 갖고 `TEAM_USER`, 원격 base/data, GPU index만 저장한다.

### 4.3 저장소 스크립트

```text
scripts/gpu/common.sh
scripts/gpu/gpu-bootstrap
scripts/gpu/gpu-check
scripts/gpu/gpu-push
scripts/gpu/gpu-run
scripts/gpu/gpu-status
scripts/gpu/gpu-log
scripts/gpu/gpu-pull
scripts/gpu/gpu-list
scripts/gpu/gpu-reconcile
scripts/gpu/gpu-unlock
scripts/gpu/remote_runner.py
scripts/gpu/.gpuignore
```

모든 입력은 fail-closed로 검증한다. `TEAM_USER`와 `RUN_ID`는 안전한 문자만,
`GPU_ID`는 음이 아닌 정수만 허용한다. 원격 경로는 최초 probe에서 승인된 base
아래인지 확인한다.

## 5. 원격 경로와 데이터 발견

최초 연결은 읽기 전용 probe로 다음을 비교한다.

```text
/home/work/baram2026
~/261b0654-b88c-416a-ba5a-a0fc8229e820
```

각 경로의 realpath, filesystem과 쓰기 권한을 확인한 뒤 하나만 `REMOTE_BASE`로
동결한다. 그 전에는 원격 디렉터리를 만들지 않는다. SSH와 Jupyter hostname은
서로 다른 정상 서비스 인스턴스일 수 있으므로 참고 정보로만 기록한다.

두 인터페이스가 같은 persistent storage를 보는지 확인해야 할 때는 사용자가
Jupyter에서 승인된 임시 marker를 만들고 SSH에서 동일 내용과 realpath를 확인한
뒤 삭제한다. hostname 일치는 승인 조건으로 사용하지 않는다.

SeaWind는 주로 `open/train`과 `open/test`를 기대하므로 generic `data/` 링크를
가정하지 않는다. 원격 데이터 inventory를 읽고 명시적인 symlink 또는 데이터
root 옵션을 설계한 뒤 smoke test를 통과해야 한다.

## 6. 동기화 모델

원격 개인 workspace는 mutable code mirror 대신 immutable release를 사용한다.

```text
workspaces/hajunseo/
├── releases/
│   ├── <SOURCE_ID>/
│   ├── .staging-<UUID>/
│   └── current -> <SOURCE_ID>
└── runs/
    └── <RUN_ID>/
```

`gpu-push`는 먼저 dry-run을 제공하고 개인 release staging 경로만 대상으로 한다.
다음은 `rsync --exclude-from=scripts/gpu/.gpuignore`로 항상 제외한다.

```text
.git, .venv, .colab, .worktrees, .superpowers, caches,
open/train, open/test, reports/artifacts, gpu_results,
id_container, private keys, .env, .env.*
```

기본 전송 순서는 source fingerprint 계산, `.staging-<UUID>` 전송, manifest와
sentinel 기록, staging 검증, `releases/<SOURCE_ID>`로 atomic rename, `current`
symlink atomic 교체다. 동일한 검증된 `SOURCE_ID`가 있으면 재전송을 생략한다.
공용 루트에는 `--delete`를 금지하고 immutable release에는 delete 자체가 필요하지
않다. deployment lock과 GPU execution lock은 서로 별개다.

symlink는 링크 자체만 전송하고 `--copy-links`를 사용하지 않는다. 저장소 밖을
가리키거나 절대 경로를 가리키는 symlink가 동기화 대상에 있으면 push를 거부한다.

원격과 로컬 모두 `rsync`가 있으면 rsync transport를 사용한다. 원격 `rsync`가
없고 안전한 tar가 있으면 동일한 허용 파일 manifest를 `--files-from`으로 전달해
새로운 빈 staging 경로에만 추출한다. 현재 디렉터리 전체를 tar로 묶지 않는다.
두 transport 모두 사용할 수 없으면 실행을 거부한다.

fingerprint는 다음처럼 동결한다.

- `COMMIT_ID`: `git rev-parse HEAD`.
- `TRACKED_PATCH_HASH`: 동기화 범위의 `git diff --binary HEAD` SHA-256.
- `UNTRACKED_HASH`: 동기화 대상 untracked 파일의 정렬된 경로와 SHA-256 목록 hash.
- `SOURCE_MANIFEST_HASH`: 실제 전송 대상의 상대 경로, 파일 유형, mode, content
  SHA-256 또는 symlink target을 정렬한 manifest hash.
- `SOURCE_ID`: `<COMMIT_ID 12자>-<SOURCE_MANIFEST_HASH 12자>`.

네 값은 release manifest, run metadata, state, 로그 시작부와 결과 manifest에 모두
기록한다. 실행은 mutable `current`를 다시 해석하지 않고 시작 시 확정한
`SOURCE_ID`의 검증된 release에서 run code snapshot을 만든다.

## 7. 원격 실행과 GPU 잠금

GPU lock은 `gpu-run`을 호출한 SSH shell이 잡지 않는다. `tmux` 또는 `nohup`
안에서 실제 학습을 감싸는 `remote_runner.py` 프로세스가 lock을 획득하고 자식 학습
프로세스가 끝날 때까지 보유한다. detached tmux를 생성한 부모 shell의 file
descriptor 상속에 의존하지 않는다.

`gpu-bootstrap`은 `REMOTE_BASE`와 같은 실제 filesystem에서 두 프로세스의 lock
contention test를 수행한다. 정확히 하나만 lock을 얻는 것이 확인된 `flock`을
1순위로 쓴다. 검증에 실패하면 atomic `mkdir` lock도 동일하게 contention test한
뒤 2순위로 쓴다. 둘 다 검증되지 않으면 학습을 거부한다.

mkdir lock metadata에는 `RUN_ID`, `TEAM_USER`, `HOSTNAME`, runner PID,
`STARTED_AT`, `GPU_ID`를 기록한다. stale lock은 자동 삭제하지 않는다. 기록된
hostname과 현재 hostname이 같고 PID가 없으며 tmux가 없고 state가 terminal인
경우에만 `gpu-unlock --stale <RUN_ID>`가 명시적으로 제거한다. hostname이 다르거나
증거가 불완전하면 fail closed한다.

실행 순서는 다음과 같다.

1. 허용된 경로, `RUN_ID`, `SOURCE_ID`, request JSON을 재검증.
2. 실행 디렉터리를 만들고 state를 `PENDING`, session 생성 직전 `STARTING`으로 기록.
3. detached tmux/nohup 안에서 `remote_runner.py` 시작.
4. runner가 검증된 lock backend로 공유 GPU lock 획득.
5. lock을 가진 상태에서 `nvidia-smi`와 가용 메모리 재확인.
6. 확정된 immutable release에서 run code snapshot 생성·검증.
7. state를 `RUNNING`으로 기록하고 `shell=False`로 자식 학습 실행.
8. 종료 시 terminal state, exit code와 종료 시각을 원자적으로 기록.
9. 자식 종료 뒤에만 GPU lock 해제.

호출자는 runner가 `RUNNING` 또는 terminal state를 기록했음을 짧은 bounded wait로
확인하기 전에는 시작 성공을 출력하지 않는다. lock 실패는 exit code 75와
`FAILED` state로 기록한다.

`FORCE_GPU_RUN`은 기본 인터페이스에서 제외한다. 다른 팀원이 이 도구 밖에서
실행하는 작업은 lock을 따르지 않으므로 `nvidia-smi` 확인과 팀 채팅 예약 규칙을
병행한다. 모든 팀원이 같은 Unix 계정 `work`를 사용한다면 디렉터리 분리는 보안
경계가 아니라 사고 방지 규칙이다.

## 8. 환경과 재현성

`gpu-bootstrap`은 먼저 대회 이미지의 기존 Python/GPU 환경을 변경 없이 inventory
하고 다음을 검증한다.

- remote `rsync`, `flock`, `tmux` 또는 fallback, Python.
- GPU, CUDA, 주요 GPU 학습 라이브러리.
- SeaWind dependency 설치와 import.
- 데이터 경로 및 최소 read smoke test.

기존 환경에서 필요한 import가 통과하면 그대로 사용한다. 추가 환경이 필요할 때만
개인 `envs/` 아래 `python -m venv --system-site-packages`를 만들고 프로젝트 전용
패키지만 설치한다. `torch`, `nvidia-*`, CUDA wheel은 자동 재설치하지 않는다.
설치 전후 Python path/version, `pip freeze`, torch/CUDA 버전, CUDA availability와
GPU 이름을 기록한다.

실행 요청은 shell 문자열이 아닌 JSON 파일이다.

```json
{
  "run_id": "hajunseo_20260720_190000",
  "gpu_id": 0,
  "source_id": "7ac3812d4e91-8401d90e25ad",
  "argv": ["python", "train_gbdt_v9.py", "--config", "configs/v9.json"],
  "env": {"EXPERIMENT_NAME": "v9_baseline"}
}
```

Python runner는 `subprocess.run(argv, cwd=run_code_dir, env=run_env,
shell=False)`를 사용한다. argv는 비어 있지 않은 문자열 배열이어야 하고 env key와
value를 검증한다. `PATH`, `PYTHONPATH`, `LD_PRELOAD`, `CUDA_VISIBLE_DEVICES`,
`OUTPUT_DIR` 등 runner 소유 변수를 request가 덮어쓰지 못한다. shell pipeline이
필요하면 저장소 안의 검토된 `.sh` 파일을 argv로 실행한다.

각 실행은 commit, source fingerprint, argv, 허용된 env, Python/package 버전,
GPU/CUDA, hostname, 시작·종료 시각과 exit code를 기록한다. JSON은 Python
표준 라이브러리로 임시 파일에 쓴 뒤 atomic replace한다.

## 9. 상태 확인과 결과 회수

상태는 `PENDING`, `STARTING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELLED`,
`LOST`로 동결한다. `gpu-status`는 `state.json`, PID 생존, tmux session, GPU
process, lock owner와 exit-code file을 함께 읽어 진단한다. 저장된 active state인데
모든 liveness 증거가 사라졌으면 `LOST`로 진단하되 파일을 자동 수정하지 않는다.
`gpu-reconcile <RUN_ID>`만 증거를 재검증해 state를 `LOST`로 원자적으로 보정한다.

Codex 자동 감시용 non-blocking 출력과 사람이 보는 상세 출력을 제공한다.
`gpu-log`는 기본 tail과 선택적인 follow 모드를 분리한다.

각 실행은 상대 경로, kind, size, SHA-256과 `pull_default`를 담은
`artifact_manifest.json`을 생성한다. 학습 코드가 명시적으로 등록한 artifact와
runner 소유 로그·상태만 기본 후보가 된다. 디렉터리 파일명 패턴만으로 대형 파일을
자동 포함하지 않는다.

`gpu-pull` 기본 대상은 다음으로 제한한다.

```text
run_meta.json, state.json, logs/, compact metrics, submission CSV
```

대형 model, prediction, 전체 code snapshot은 `--full` 또는 명시적 경로로만
회수한다. 로컬 기본 목적지는 Git 저장소 밖 `/config/gpu/results/<RUN_ID>`다.
필요한 소형 결과만 별도 검토 후 저장소 registry/report에 반영한다.

pull 전에 metadata의 `TEAM_USER=hajunseo`, 개인 runs 아래 realpath, 정규화된 상대
경로, symlink 부재, size/hash를 검증한다. 기본 pull은 개별 파일 64 MiB, 전체
128 MiB를 넘으면 거부한다. `--full`은 예상 용량을 먼저 표시하고 명시적 확인을
요구한다.

`gpu-list`는 release/run 크기와 terminal state를 보여준다. `gpu-clean-local`과
`gpu-clean-remote`는 core 운영이 검증된 후 후속 단계로 추가하며, `RUN_ID`, 개인
realpath, metadata, 기본 dry-run과 `--confirm`을 요구한다. mkdir fallback에 필요한
`gpu-unlock --stale`은 core에 포함한다.

## 10. 오류 처리와 안전 장치

- SSH, host key, 경로, tool, GPU, lock 검사가 실패하면 학습을 시작하지 않는다.
- 기존 `RUN_ID`를 덮어쓰지 않는다.
- 공용 base 또는 다른 팀원의 경로를 delete 대상으로 허용하지 않는다.
- 학습 명령은 request JSON argv와 Python `shell=False`로만 실행한다.
- 결과 pull 전에 remote run metadata와 사용자 소유 경로를 확인한다.
- 키와 환경 파일이 Git 상태에 나타나면 검증을 실패시킨다.
- deployment lock 없이 staging publish/current 교체를 수행하지 않는다.
- 검증되지 않은 GPU lock backend로는 실행하지 않는다.

## 11. 검증 기준

1. Shell syntax와 ShellCheck 통과.
2. 악성 `TEAM_USER`, `RUN_ID`, argv/env와 경로 이탈 입력 거부 테스트 통과.
3. rsync/tar dry-run에 대형·비밀 경로와 외부 symlink가 포함되지 않음.
4. 동일 source를 재전송하지 않고 concurrent push/run이 혼합 snapshot을 만들지 않음.
5. 원격 path probe 후 승인된 개인 경로에서만 mkdir 가능.
6. 실제 `REMOTE_BASE` filesystem에서 정확히 하나만 lock을 획득.
7. detached 부모가 종료된 뒤에도 학습 종료까지 lock contention이 유지됨.
8. 성공·실패·강제 종료 smoke job이 올바른 state/exit 또는 LOST 진단을 생성.
9. 기본 pull이 manifest 밖 파일, symlink, code snapshot과 대형 model을 회수하지 않음.
10. 최초 fingerprint 승인 뒤 SSH strict checking이 `yes`로 고정됨.
11. 필요 시 marker로 SSH/Jupyter storage 일치를 확인하며 hostname 차이를 허용함.
12. 재배포 후 SSH 설정, 키, 로컬 결과가 유지됨.

## 12. 사용자 작업 경계

최초 연결은 `accept-new`로 수행해 fingerprint를 사용자에게 표시한다. 사용자 또는
대회 측이 fingerprint를 승인하면 설정을 `StrictHostKeyChecking=yes`로 고정한다.

사용자는 Coolify custom image 재배포, SSH host fingerprint 승인과 필요 시
Jupyter marker 생성만 직접 수행한다. Codex는 저장소 구현, 키 권한, SSH 설정,
원격 probe, 개인 workspace, bootstrap, dry-run, smoke test와 운영 스크립트 검증을
담당한다.
