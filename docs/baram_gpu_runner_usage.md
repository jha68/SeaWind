# BARAM GPU Runner 운영 가이드

이 문서는 Coolify의 code-server를 코드와 Git의 기준 환경으로 유지하고 BARAM
대회 서버를 격리된 GPU 실행기로 사용하는 절차를 설명한다. 원격 공용 루트나 다른
사용자의 경로를 수정·삭제하는 용도로 이 도구를 사용하지 않는다.

## 1. 사용자와 Codex의 작업 경계

Codex가 저장소 구현, SSH 설정 초안, 읽기 전용 원격 probe, 개인 workspace
bootstrap, release 배포, 실행 감시와 결과 검증을 담당한다. 사용자가 직접 해야 하는
작업은 다음 세 가지뿐이다.

1. 최초 SSH host fingerprint를 대회 안내 또는 관리자 정보와 대조해 승인한다.
2. 이 문서의 고정 custom image로 Coolify를 재배포한다.
3. SSH와 Jupyter가 같은 storage인지 추가 확인할 때만 요청받은 marker를 Jupyter에서
   만든다.

Coolify 재배포는 현재 code-server 세션을 종료한다. Codex가 Task 7의 읽기 전용
점검과 fingerprint 고정을 끝내고 재배포를 요청하기 전에는 실행하지 않는다.

## 2. Coolify custom image

이미지 정의는 `scripts/gpu/Dockerfile.code-server`다. 기준 이미지는 현재 운영 중인
빌드와 같은 `lscr.io/linuxserver/code-server:4.129.0-ls352`로 고정하고 추가 패키지는
`openssh-client`와 `rsync`뿐이다.

Coolify에서 Dockerfile 경로를 `scripts/gpu/Dockerfile.code-server`로 지정한다.
현재 서비스가 사용 중인 기존 `/config` persistent volume을 그대로 재사용해야 한다.
같은 컨테이너 경로에 두 번째 `/config` volume을 추가하거나 빈 volume으로 교체하면
SSH 키, Git worktree와 Codex 상태를 잃을 수 있다.

재배포 직후 다음 항목을 확인한다.

```bash
code-server --version
command -v ssh
command -v rsync
test -f /config/.ssh/id_container
test "$(stat -c %a /config/.ssh/id_container)" = 600
ssh -o BatchMode=yes baram-gpu 'true'
```

`/config/.ssh/config`, `/config/.ssh/known_hosts`, `/config/gpu/baram.env`와 기존
`/config/gpu/results`가 모두 유지되어야 다음 단계로 진행한다.

## 3. 영구 로컬 설정

개인키는 `/config/.ssh/id_container`에 두고 mode `0600`을 유지한다. 저장소 안으로
복사하지 않는다. SSH alias의 초기 형태는 다음과 같다.

```sshconfig
Host baram-gpu
    HostName proxy3.ainexus.ktcloud.com
    User work
    Port 10759
    IdentityFile /config/.ssh/id_container
    IdentitiesOnly yes
    BatchMode yes
    StrictHostKeyChecking=accept-new
    UserKnownHostsFile /config/.ssh/known_hosts
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

최초 연결이 기록한 fingerprint를 사용자에게 표시하고 대회 측 정보와 대조한다.
승인된 뒤 설정을 `StrictHostKeyChecking=yes`로 바꾸며, 이후 host key 변경은 자동
승인하지 않는다. config와 known_hosts의 mode도 `0600`으로 유지한다.

환경 파일 `/config/gpu/baram.env`는 shell script가 아니라 다음 여섯 개의 literal
`KEY=VALUE`만 허용하는 설정 파일이다. 따옴표, command substitution과 임의 변수를
넣지 않는다.

```dotenv
TEAM_USER=hajunseo
REMOTE_HOST=baram-gpu
REMOTE_BASE=/읽기전용_probe로_승인한_realpath
REMOTE_DATA=/probe로_확인한_대회_데이터_realpath
GPU_ID=0
LOCAL_RESULTS=/config/gpu/results
```

파일을 만든 뒤 `chmod 600 /config/gpu/baram.env`를 적용한다. `REMOTE_BASE`와
`REMOTE_DATA`는 추측해서 채우지 않고 Task 7 probe 결과로만 동결한다.

## 4. 최초 연결과 읽기 전용 probe

키와 설정을 확인한 뒤 최초 연결은 조회 명령만 실행한다.

```bash
test "$(stat -c %a /config/.ssh/id_container)" = 600
ssh-keygen -y -f /config/.ssh/id_container >/dev/null
ssh -o BatchMode=yes baram-gpu 'printf "connected\n"; id; hostname; pwd'
ssh-keygen -lf /config/.ssh/known_hosts
```

fingerprint 승인과 strict 고정 후 다음 명령은 후보 base의 realpath, filesystem,
여유 공간, 도구와 GPU inventory만 읽는다. 디렉터리는 만들지 않는다.

```bash
scripts/gpu/gpu-bootstrap --inventory-only
scripts/gpu/gpu-check --json
```

SSH와 Jupyter hostname은 달라도 정상일 수 있다. storage 동일성이 중요할 때만
사용자가 임시 marker를 만들고 Codex가 SSH에서 내용과 realpath를 확인한 다음 그
marker 하나만 제거한다.

## 5. 재배포 후 bootstrap

재배포 확인이 끝나면 승인된 개인 경로만 초기화하고 versioned control package를
설치한다. 기존 GPU/CUDA/Python 패키지는 교체하지 않는다.

```bash
scripts/gpu/gpu-bootstrap --inventory-only
scripts/gpu/gpu-bootstrap --init
scripts/gpu/gpu-check --json
```

`--init`은 `REMOTE_BASE/workspaces/hajunseo` 아래의 `tools`, `releases`, `runs`,
`envs`, `locks`, `incoming`만 만들고 실제 filesystem에서 GPU lock backend를
검증한다. public root를 삭제하거나 기존 대회 패키지를 자동 재설치하지 않는다.

## 6. 코드 배포와 실행

먼저 전송 대상 source ID, 파일 수와 크기만 계산한다. dry-run은 원격에 쓰지 않는다.

```bash
scripts/gpu/gpu-push --dry-run
scripts/gpu/gpu-push
scripts/gpu/gpu-list --json
```

release는 source ID별 immutable 디렉터리로 게시된다. `.git`, virtualenv, 원본 대회
데이터, private key, 환경 파일, 대형 모델 산출물은 전송 대상에서 제외된다.
각 run snapshot에는 승인된 `REMOTE_DATA/train`과 `REMOTE_DATA/test`가 각각
`open/train`, `open/test`로 연결된다. 원본 데이터는 release나 run으로 복사하지
않으며 학습 코드는 이 경로를 읽기 전용으로 취급한다.

학습 명령은 shell 문자열이 아니라 `--` 뒤의 argv 배열로 전달한다.

```bash
RUN_ID="hajunseo_$(date -u +%Y%m%d_%H%M%S)"
scripts/gpu/gpu-run --run-id "$RUN_ID" --env EXPERIMENT_NAME=v9_smoke -- \
  python train_gbdt_v9.py --help
scripts/gpu/gpu-status "$RUN_ID" --json --wait --timeout 120
scripts/gpu/gpu-log "$RUN_ID" --lines 100
```

pipeline, redirection 또는 `&&`가 필요하면 명령 문자열을 넘기지 말고 저장소에 검토된
script를 추가한 뒤 그 script를 argv로 실행한다.

## 7. 상태, 결과 회수와 제한

```bash
scripts/gpu/gpu-list --json
scripts/gpu/gpu-status RUN_ID --json
scripts/gpu/gpu-log RUN_ID --follow
scripts/gpu/gpu-pull RUN_ID
```

기본 pull은 manifest에 등록된 작은 metadata, state, log, metrics와 submission만
대상으로 한다. 로컬에서도 파일당 64 MiB, 기본 전체 128 MiB 제한과 SHA-256을 다시
검증한다. model과 row prediction을 포함하는 전체 회수는 크기를 확인한 뒤에만
명시적으로 실행한다.

```bash
scripts/gpu/gpu-pull RUN_ID --full --confirm
```

결과는 기본적으로 Git 밖의 `/config/gpu/results/RUN_ID`에 저장된다. 필요한 작은
요약만 별도 검토 후 저장소 report에 반영한다.

## 8. 장애 복구

저장된 active state와 실제 PID, tmux, GPU process, lock과 exit code가 모두
사라지면 조회 결과가 `LOST`가 될 수 있다. 자동으로 상태나 lock을 고치지 않는다.

```bash
scripts/gpu/gpu-status RUN_ID --json
scripts/gpu/gpu-reconcile RUN_ID
```

`gpu-reconcile`은 동일한 증거를 두 번 확인한 경우에만 상태를 `LOST`로 기록한다.
mkdir lock이 남았을 때는 run이 terminal이고, 같은 hostname의 PID와 tmux가 모두
없으며 owner metadata가 일치하는지 확인한 뒤에만 다음 명령을 사용한다.

```bash
scripts/gpu/gpu-unlock --stale RUN_ID
```

증거가 불완전하거나 hostname이 다르면 중단하고 대회 서버 관리자 또는 팀원과 실제
GPU 사용 상태를 먼저 확인한다. 공용 root, 다른 사용자의 workspace, 알 수 없는 lock
디렉터리는 수동 삭제하지 않는다.

## 9. Git 및 보안 점검

다음 runtime 파일은 Git에 들어가면 안 된다.

- `/config/.ssh/id_container`
- `/config/.ssh/config`
- `/config/.ssh/known_hosts`
- `/config/gpu/baram.env`
- `/config/gpu/results/`

설정 후 `git status --short`에서 `id_container`, `baram.env`, `known_hosts` 또는 결과
디렉터리가 나타나지 않는지 확인한다. SSH, 경로, GPU, lock 또는 hash 검증 하나라도
실패하면 학습을 시작하지 않는다.
