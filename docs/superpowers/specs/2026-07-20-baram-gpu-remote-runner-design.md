# BARAM 2026 GPU Remote Runner Design

작성일: 2026-07-20

상태: 사용자 설계 검토 대기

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
6. GPU 잠금은 원자적으로 획득하며 `flock`이 없으면 실행을 거부한다.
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

각 경로의 realpath, filesystem, 쓰기 권한, Jupyter 환경과의 hostname 일치를
확인한 뒤 하나만 `REMOTE_BASE`로 동결한다. 그 전에는 원격 디렉터리를 만들지
않는다.

SeaWind는 주로 `open/train`과 `open/test`를 기대하므로 generic `data/` 링크를
가정하지 않는다. 원격 데이터 inventory를 읽고 명시적인 symlink 또는 데이터
root 옵션을 설계한 뒤 smoke test를 통과해야 한다.

## 6. 동기화 모델

`gpu-push`는 먼저 dry-run을 제공하고 개인 code 경로만 대상으로 한다. 다음은
항상 제외한다.

```text
.git, .venv, .colab, .worktrees, .superpowers, caches,
open/train, open/test, reports/artifacts, gpu_results, secrets
```

공용 루트에는 `--delete`를 금지한다. 개인 code mirror는 원격 sentinel과 정확한
realpath를 확인한 경우에만 `--delete-delay`를 허용해 삭제된 로컬 코드가 원격에
남지 않도록 한다. 실행은 동기화된 code를 그대로 사용하지 않고 실행별 snapshot을
만든다.

Git commit뿐 아니라 dirty 여부와 동기화 content fingerprint를 기록해 커밋되지
않은 Codex 변경도 식별한다.

## 7. 원격 실행과 GPU 잠금

`gpu-run`은 다음 순서를 하나의 원격 wrapper에서 수행한다.

1. 허용된 경로와 실행 ID 재검증.
2. 공유 GPU lock을 원자적으로 획득.
3. lock을 가진 상태에서 `nvidia-smi`와 가용 메모리 재확인.
4. 실행 디렉터리와 code snapshot 생성.
5. `state.json`을 `RUNNING`으로 기록.
6. `tmux`에서 명령 실행. `tmux`가 없을 때만 검증된 `nohup` fallback을 사용.
7. 종료 시 `SUCCEEDED` 또는 `FAILED`, exit code와 종료 시각을 원자적으로 기록.
8. 프로세스 종료까지 lock file descriptor를 유지.

`FORCE_GPU_RUN`은 기본 인터페이스에서 제외한다. 다른 팀원이 이 도구 밖에서
실행하는 작업은 lock을 따르지 않으므로 `nvidia-smi` 확인과 팀 채팅 예약 규칙을
병행한다. 모든 팀원이 같은 Unix 계정 `work`를 사용한다면 디렉터리 분리는 보안
경계가 아니라 사고 방지 규칙이다.

## 8. 환경과 재현성

`gpu-bootstrap`은 개인 경로에 재사용 가능한 Python 환경을 준비하고 다음을
검증한다.

- remote `rsync`, `flock`, `tmux` 또는 fallback, Python.
- GPU, CUDA, 주요 GPU 학습 라이브러리.
- SeaWind dependency 설치와 import.
- 데이터 경로 및 최소 read smoke test.

각 실행은 commit, dirty fingerprint, 명령, Python/package 버전, GPU/CUDA,
hostname, 시작·종료 시각과 exit code를 기록한다.

## 9. 상태 확인과 결과 회수

`gpu-status`는 tmux 존재 여부만 보지 않고 `state.json`, PID/session, GPU 상태를
함께 읽는다. Codex 자동 감시용 non-blocking 출력과 사람이 보는 상세 출력을
제공한다. `gpu-log`는 기본 tail과 선택적인 follow 모드를 분리한다.

`gpu-pull` 기본 대상은 다음으로 제한한다.

```text
run_meta.json, state.json, logs/, compact metrics, submission CSV
```

대형 model, prediction, 전체 code snapshot은 `--full` 또는 명시적 경로로만
회수한다. 로컬 기본 목적지는 Git 저장소 밖 `/config/gpu/results/<RUN_ID>`다.
필요한 소형 결과만 별도 검토 후 저장소 registry/report에 반영한다.

## 10. 오류 처리와 안전 장치

- SSH, host key, 경로, tool, GPU, lock 검사가 실패하면 학습을 시작하지 않는다.
- 기존 `RUN_ID`를 덮어쓰지 않는다.
- 공용 base 또는 다른 팀원의 경로를 delete 대상으로 허용하지 않는다.
- 원격 명령 인수는 문자열 `eval` 대신 positional argument로 전달한다.
- 결과 pull 전에 remote run metadata와 사용자 소유 경로를 확인한다.
- 키와 환경 파일이 Git 상태에 나타나면 검증을 실패시킨다.

## 11. 검증 기준

1. Shell syntax와 ShellCheck 통과.
2. 악성 `TEAM_USER`, `RUN_ID`, 경로 이탈 입력 거부 테스트 통과.
3. rsync dry-run에 대형/비밀 경로가 포함되지 않음.
4. 원격 path probe 후 승인된 개인 경로에서만 mkdir 가능.
5. 동일 GPU에 대한 동시 실행 중 정확히 하나만 lock 획득.
6. 성공·실패 smoke job이 올바른 terminal state와 exit code 기록.
7. 기본 pull이 code snapshot과 대형 model을 회수하지 않음.
8. 재배포 후 SSH 설정, 키, 로컬 결과가 유지됨.

## 12. 사용자 작업 경계

사용자는 Coolify custom image 재배포와 필요 시 SSH host fingerprint 확인만 직접
수행한다. Codex는 저장소 구현, 키 권한, SSH 설정, 원격 probe, 개인 workspace,
bootstrap, dry-run, smoke test와 운영 스크립트 검증을 담당한다.
