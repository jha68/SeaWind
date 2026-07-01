# SeaWind

## GDEX GFS point download with Codex CLI

Use the `gfs_down` branch when you want Codex CLI to download the 2023 GFS
point CSV for the Gyeongju wind-farm point.

```bash
git clone --branch gfs_down https://github.com/jha68/SeaWind.git
cd SeaWind
```

Run the download through Codex CLI:

```bash
codex exec --sandbox workspace-write --ask-for-approval never --cd . "Run the 2023 GDEX GFS point CSV download using scripts/gdex_gfs_point_csv.py with --start-date 2023-01-01 --end-date 2024-01-01 --cycles 0,6,12,18 --steps 0,3 --workers 4 --output data/raw/gfs/gyeongju_gfs_2023_3hour.csv. After it finishes, verify the CSV has 2920 data rows, no duplicate valid_time_utc values, no missing 3-hour timestamps, and numeric wind columns parse."
```

The same download can also be run directly without Codex:

```bash
python scripts/gdex_gfs_point_csv.py \
  --start-date 2023-01-01 \
  --end-date 2024-01-01 \
  --cycles 0,6,12,18 \
  --steps 0,3 \
  --workers 4 \
  --output data/raw/gfs/gyeongju_gfs_2023_3hour.csv
```

Expected output:

- `2920` data rows, one row every three hours in 2023.
- First valid time: `2023-01-01T00:00:00Z`.
- Last valid time: `2023-12-31T21:00:00Z`.
- Default requested point: latitude `35.7529`, longitude `129.3590`.
- The generated CSV stays under `data/raw/`, which is ignored by Git.

2026 풍력발전량 예측 대회 레포지토리.

## External Data API Check

외부 데이터 API를 직접 호출해 응답을 확인할 수 있는 최소 도구를 추가했다.

### 1. 환경 변수 설정

```bash
cp .env.example .env
```

`.env`에 보유한 인증키를 넣는다.

- `DATA_GO_KR_SERVICE_KEY`: 공공데이터포털 `apis.data.go.kr` 서비스키
- `DATA_GO_KR_ASOS_SERVICE_KEY`: 선택값. ASOS 시간자료 조회서비스 키를 별도로 관리할 때 사용하며, 비워두면 `DATA_GO_KR_SERVICE_KEY`를 재사용한다.
- `KMA_APIHUB_KEY`: 기상청 APIHub 키. 현재 스크립트는 공공데이터포털 엔드포인트 중심이며, APIHub 전용 자료를 붙일 때 사용한다.

국내 기상청 API는 대부분 인증키가 필요하다. 키가 없으면 해당 항목은 `SKIP`으로 표시된다.

### 2. 전체 점검 실행

```bash
python scripts/check_external_data.py all
```

응답 원문과 메타데이터는 `data/raw/_checks/` 아래 JSON으로 저장된다. 저장 파일은 Git에 커밋되지 않는다.

### 3. 개별 API 확인

```bash
python scripts/check_external_data.py kma-ultra-ncst
python scripts/check_external_data.py kma-ultra-fcst
python scripts/check_external_data.py kma-short
python scripts/check_external_data.py kma-fcst-version
python scripts/check_external_data.py kma-asos
python scripts/check_external_data.py kma-aws
python scripts/check_external_data.py kma-warning
python scripts/check_external_data.py noaa-gfs
python scripts/check_external_data.py noaa-gefs
python scripts/check_external_data.py dwd-icon
python scripts/check_external_data.py static-sources
```

요청 파라미터는 `--param KEY=VALUE`로 바꿀 수 있다.

```bash
python scripts/check_external_data.py kma-short \
  --param base_date=20260629 \
  --param base_time=1100 \
  --param nx=89 \
  --param ny=123
```

NOAA S3 prefix도 직접 바꿀 수 있다.

```bash
python scripts/check_external_data.py noaa-gfs \
  --param prefix=gfs.20260629/00/atmos/
```

### 4. 데이터 사용 기준

동적 기상 데이터는 예측일 `D` 기준 `D-1 14:00 KST` 이전에 발표 또는 관측된 값만 사용한다.

- 단기예보 조회서비스 상세기능: `getUltraSrtNcst`, `getUltraSrtFcst`, `getVilageFcst`, `getFcstVersion`
- 단기예보: `base_date`, `base_time` 기준으로 `D-1 1100` 또는 `0800` run을 우선 사용
- ASOS/AWS 관측: 대상 시간 관측값은 사용하지 않고 `D-1 14:00 KST` 이전 lag/rolling feature만 생성
- 기상특보: 발표 시각이 `D-1 14:00 KST` 이전인 특보만 사용
- NOAA GEFS/GFS: `D-1 00UTC` run 중심. `D-1 06UTC`는 KST 15시라 원칙적으로 제외
- DEM, 토지피복, Global Wind Atlas는 정적 feature로만 사용하고 출처, 라이선스, 다운로드 일자를 기록

### 5. 설정 파일

외부 데이터 목록과 샘플 파라미터는 `config/external_data_catalog.yml`에 정리되어 있다. API 제공기관의 operation URL이 바뀌면 `.env`의 `*_URL` 값으로 우회할 수 있다.
