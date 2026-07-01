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

### 8. 설정 파일

외부 데이터 목록과 샘플 파라미터는 `config/external_data_catalog.yml`에 정리되어 있다. API 제공기관의 operation URL이 바뀌면 `.env`의 `*_URL` 값으로 우회할 수 있다.
