# SeaWind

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
- `DATA_GO_KR_WEATHER_WARNING_SERVICE_KEY`: 선택값. 기상특보 조회서비스 키를 별도로 관리할 때 사용하며, 비워두면 `DATA_GO_KR_SERVICE_KEY`를 재사용한다.
- `KMA_APIHUB_KEY`: 기상청 APIHub 키. 현재 스크립트는 공공데이터포털 엔드포인트 중심이며, APIHub 전용 자료를 붙일 때 사용한다.
- `KMA_APIHUB_KEYS`: 선택값. APIHub 키를 여러 개 사용할 때 콤마 또는 공백으로 구분해 우선순위대로 넣는다.
- `KMA_APIHUB_FALLBACK_KEYS`: 선택값. `KMA_APIHUB_KEY` 뒤에 시도할 대체 APIHub 키 목록이다.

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

### 4. ASOS 2025-07-01 CSV 저장

공공데이터포털 서비스키를 `.env`의 `DATA_GO_KR_ASOS_SERVICE_KEY` 또는
`DATA_GO_KR_SERVICE_KEY`에 넣은 뒤 실행한다. URL 인코딩된 키와 디코딩된 키를
모두 처리한다.

```bash
python scripts/fetch_asos_20250701.py
```

기본값은 `20250701`, ASOS 지점 `216`이며, 결과는 아래 두 CSV로 저장된다.

- `data/raw/asos/asos_hourly_20250701_stn216.csv`
- `data/raw/asos/asos_daily_20250701_stn216.csv`

지점을 바꾸려면 `--stn-id`를 사용한다.

```bash
python scripts/fetch_asos_20250701.py --stn-id 108
```

### 5. APIHub AWS 2025-07-01 매분자료 CSV 저장

APIHub 키를 `.env`의 `KMA_APIHUB_KEY`에 넣은 뒤 실행한다.

```bash
python scripts/fetch_apihub_aws_min_20250701.py
```

기본값은 `20250701`, AWS 지점 `216`이며, 결과는 아래 CSV로 저장된다.

- `data/raw/aws/aws_min_20250701_stn216.csv`

지점을 바꾸려면 `--stn`을 사용한다.

```bash
python scripts/fetch_apihub_aws_min_20250701.py --stn 108
```

### 6. 기상특보 2025-07-01 CSV 저장

공공데이터포털 서비스키를 `.env`의 `DATA_GO_KR_WEATHER_WARNING_SERVICE_KEY` 또는
`DATA_GO_KR_SERVICE_KEY`에 넣은 뒤 실행한다. URL 인코딩된 키와 디코딩된 키를
모두 처리한다.

```bash
PYTHONPATH=src python3 scripts/fetch_weather_warning_20250701.py
```

기본값은 `20250701`, 특보 지점 `108`이며, 결과는 아래 CSV로 저장된다.

- `data/raw/weather_warning/weather_warning_list_20250701_stn108.csv`

지점을 바꾸려면 `--stn-id`를 사용한다.

```bash
PYTHONPATH=src python3 scripts/fetch_weather_warning_20250701.py --stn-id 109
```

### 7. 데이터 사용 기준

동적 기상 데이터는 예측일 `D` 기준 `D-1 14:00 KST` 이전에 발표 또는 관측된 값만 사용한다.

- 단기예보 조회서비스 상세기능: `getUltraSrtNcst`, `getUltraSrtFcst`, `getVilageFcst`, `getFcstVersion`
- 단기예보: `base_date`, `base_time` 기준으로 `D-1 1100` 또는 `0800` run을 우선 사용
- ASOS/AWS 관측: 대상 시간 관측값은 사용하지 않고 `D-1 14:00 KST` 이전 lag/rolling feature만 생성
- 기상특보: 발표 시각이 `D-1 14:00 KST` 이전인 특보만 사용
- NOAA GEFS/GFS: `D-1 00UTC` run 중심. `D-1 06UTC`는 KST 15시라 원칙적으로 제외
- DEM, 토지피복, Global Wind Atlas는 정적 feature로만 사용하고 출처, 라이선스, 다운로드 일자를 기록

### 8. APIHub LDAPS 2023 CSV 수집

APIHub `1.1.1 UM모델 다운로드` 항목으로 LDAPS 산출 데이터를 TEXT/CSV 형태로 저장한다. 실제 수집 전에 `.env`에 APIHub 키와 LDAPS 파라미터를 설정한다.

```bash
python scripts/fetch_ldaps_2023.py
```

받을 수 있는 UM LDAPS 변수 목록은 아래 명령으로 확인한다.

```bash
python scripts/fetch_ldaps_2023.py --list-variables
```

풍력 예측용 단일면 변수만 받으려면 preset을 사용한다.

```bash
python scripts/fetch_ldaps_2023.py --variable-set wind_surface
```

Linux 서버에서 터미널 종료 후에도 계속 수집하려면 백그라운드 실행 스크립트를 사용한다. 로그는 기본적으로 `logs/ldaps/`에 저장되고, 실행 중인 PID는 `logs/ldaps/fetch_ldaps_2023.pid`에 기록된다.

```bash
scripts/run_ldaps_2023_background.sh -- --variable-set wind_surface
tail -f logs/ldaps/fetch_ldaps_2023_*.log
```

실행 중인 수집을 중지하려면 PID 파일 기준으로 중지 스크립트를 실행한다. 기본 PID 파일은 시작 스크립트와 같은 `logs/ldaps/fetch_ldaps_2023.pid`이다.

```bash
scripts/stop_ldaps_2023_background.sh
```

APIHub 키 하나가 제한 또는 인증/승인 오류에 걸리면 다음 키로 같은 요청을 재시도한다. 모든 키가 같은 요청에서 실패해도 수집기는 종료하지 않고 기본 60초 뒤 첫 키부터 다시 순환한다. 사용자가 중지 스크립트나 프로세스 종료로 멈추기 전까지 이 동작을 반복하며, 성공한 날짜만 `data/raw/ldaps/_progress.json`에 완료 처리한다.

실행 전에 실제로 시작될 명령만 확인하려면 `--dry-run`을 사용한다.

```bash
scripts/run_ldaps_2023_background.sh --dry-run -- --variable-set wind_surface
```

여러 변수를 직접 지정하면 변수별 CSV 파일로 나누어 저장한다.

```bash
python scripts/fetch_ldaps_2023.py --sub pres --pres 850 --vars ugrd,vgrd,tmpr,rhwt,ghgt
```

기본 범위는 `20230101`부터 `20231231`까지이며, 진행상태는 `data/raw/ldaps/_progress.json`에 저장된다. 키 제한 또는 인증 오류가 나면 다음 키로 같은 요청을 재시도하고, 모든 키가 실패하면 `KMA_LDAPS_RETRY_SECONDS` 또는 `LDAPS_RETRY_SECONDS` 간격으로 키 목록을 계속 순환한다. 변수 목록과 권장 세트는 `docs/daycon/ldaps_variables.md`에 정리되어 있다.

### 9. 설정 파일

외부 데이터 목록과 샘플 파라미터는 `config/external_data_catalog.yml`에 정리되어 있다. API 제공기관의 operation URL이 바뀌면 `.env`의 `*_URL` 값으로 우회할 수 있다.
