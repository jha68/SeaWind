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

### 8. APIHub LDAPS 연도별 CSV 수집

APIHub `1.1.1 UM모델 다운로드` 항목에서 LDAPS 산출물을 TEXT/CSV로 내려받는다. 수집 스크립트 이름에는 특정 연도가 포함되지 않으며, 실행할 때 연도를 변수로 지정한다.

#### 8.1 환경 변수

`.env`에 APIHub 키와 기본 수집 연도를 설정한다.

```dotenv
KMA_APIHUB_KEYS=key-1,key-2,key-3
KMA_LDAPS_YEAR=2021
KMA_LDAPS_RETRY_SECONDS=60
```

- `KMA_APIHUB_KEYS`: 콤마 또는 공백으로 구분한 APIHub 키 목록
- `KMA_LDAPS_YEAR`: 인자를 생략했을 때 사용할 연도
- `KMA_LDAPS_RETRY_SECONDS`: 오류 발생 후 재시도 간격(초), 기본값 60
- `KMA_LDAPS_START_DATE`, `KMA_LDAPS_END_DATE`: 연도 전체가 아닌 일부 기간만 받을 때 사용하는 선택값
- `KMA_LDAPS_PROGRESS_FILE`: JSON 체크포인트 경로 선택값
- `KMA_LDAPS_STATUS_FILE`: 사람이 읽는 Markdown 상태 파일 경로 선택값

명령행의 `--year`가 `.env`의 `KMA_LDAPS_YEAR`보다 우선한다. `--year 2022`를 지정하면 별도의 날짜 하드코딩 없이 `20220101`부터 `20221231`까지 수집한다.

#### 8.2 실행

포그라운드에서 실행하려면 다음 명령을 사용한다.

```bash
# 2021년
python scripts/fetch_ldaps.py --year 2021 --variable-set wind_surface

# 2022년
python scripts/fetch_ldaps.py --year 2022 --variable-set wind_surface
```

터미널 종료 후에도 계속 수집하려면 통합 관리 스크립트를 사용한다. 이 파일이 백그라운드 실행, 진행상황 확인, 로그 확인, 중지를 모두 담당한다.

```bash
scripts/ldaps_collection.sh start 2021
```

2021년 수집이 완료되면 연도만 바꿔 2022년을 실행한다.

```bash
scripts/ldaps_collection.sh start 2022
```

실제 실행 없이 명령과 경로를 확인하려면 `--dry-run`을 사용한다.

```bash
scripts/ldaps_collection.sh dry-run 2022
```

백그라운드 수집을 중지하려면 다음 명령을 사용한다.

```bash
scripts/ldaps_collection.sh stop
```

기본 PID 파일은 `logs/ldaps/fetch_ldaps.pid`, 로그 파일은 `logs/ldaps/fetch_ldaps_<timestamp>.log`이다.

```bash
scripts/ldaps_collection.sh logs
```

기본 변수 preset은 `wind_surface`다. 관리 스크립트에서 다른 preset을 사용하려면 `LDAPS_VARIABLE_SET`을 지정한다.

```bash
LDAPS_VARIABLE_SET=wind_pressure_850 scripts/ldaps_collection.sh start 2021
```

#### 8.3 진행상황과 중단 후 재개

수집 상태는 두 파일로 관리한다.

| 파일 | 역할 |
|---|---|
| `data/raw/ldaps/_progress_<year>.json` | 재시작에 사용하는 연도별 체크포인트 |
| `data/raw/ldaps/progress.md` | 사람이 확인하는 현재 상태와 진행률 |

`progress.md`에는 수집 연도, 상태, 완료 일수와 진행률, 현재 날짜·변수·출력 파일, 마지막 완료일, 재시도 사유, KST 갱신 시각이 기록된다. 요청 시작, 파일 저장, 기존 파일 건너뜀, 키 전환, 재시도, 날짜 완료 시점마다 원자적으로 갱신된다.

```bash
scripts/ldaps_collection.sh status  # 한 번 출력
scripts/ldaps_collection.sh watch   # 2초마다 갱신
```

재실행 시 동작은 다음과 같다.

- 완료된 날짜는 JSON 체크포인트를 기준으로 건너뛴다.
- 하루 중간에 끊겼다면 해당 날짜부터 다시 확인한다.
- 이미 저장된 정상 CSV는 다시 요청하지 않고 첫 누락 파일부터 이어서 받는다.
- 시작일, 종료일, 변수 등 요청 fingerprint가 다르면 이전 체크포인트를 재사용하지 않는다.
- 연도별 체크포인트가 분리되므로 2021년과 2022년 진행상태가 섞이지 않는다.

#### 8.4 키 순환과 무기한 재시도

현재 키가 rate limit 또는 인증·승인 오류에 걸리면 같은 요청을 다음 키로 재시도한다. 모든 키가 실패하면 60초 후 첫 키부터 다시 순환한다. 네트워크, API 응답, 파일 처리 등 다른 실행 오류도 체크포인트를 유지한 채 60초 후 재시도한다.

수집 루프는 다음 조건에서만 끝난다.

- 지정한 기간을 정상적으로 모두 수집한 경우
- 사용자가 `scripts/ldaps_collection.sh stop`, `Ctrl+C` 또는 프로세스 종료로 명시적으로 중지한 경우

#### 8.5 변수 선택

사용 가능한 UM LDAPS 변수와 preset을 확인한다.

```bash
python scripts/fetch_ldaps.py --list-variables
```

풍력 예측용 단일면 변수 preset은 `wind_surface`, 850 hPa 변수 preset은 `wind_pressure_850`이다. 여러 변수를 직접 지정하면 변수별 CSV로 나누어 저장한다.

```bash
python scripts/fetch_ldaps.py \
  --year 2021 \
  --sub pres \
  --pres 850 \
  --vars ugrd,vgrd,tmpr,rhwt,ghgt
```

변수 상세 목록은 `docs/daycon/ldaps_variables.md`를 참고한다. 수집된 파일을 모델 입력으로 사용할 때는 수집 성공 여부와 별개로 `D-1 14:00 KST` 운영 cutoff를 만족하는지 검증해야 한다.

### 9. 설정 파일

외부 데이터 목록과 샘플 파라미터는 `config/external_data_catalog.yml`에 정리되어 있다. API 제공기관의 operation URL이 바뀌면 `.env`의 `*_URL` 값으로 우회할 수 있다.
