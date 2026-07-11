# UM LDAPS 장항리 부분 격자 수집

## API 계약

- 주 수집 API: `10.1.2 일부 격자영역만`
- 엔드포인트: `https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_xy_txt1`
- 교차검증 API: `10.3.3 임의 위경도의 자료`
- 엔드포인트: `https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_pt_txt1`
- 모델: `group=UMKR`, `nwp=N512`
- 출력: `disp=A`
- 기준 좌표: 경주풍력발전소 문무대왕면 장항리 `35.7497343, 129.3648925`
- 최근접 격자: `X=458, Y=253`, 주소 좌표에서 약 0.74 km
- 기본 범위: `sub=457,252,459,254`, 즉 최근접 셀 주변 3×3

`sub`는 이 API에서 자료층이 아니라 `x_min,y_min,x_max,y_max` 격자 범위다.
단일면/등압면은 각각 `data=U`, `data=P`로 구분한다.

## 시간 규칙

- `--year`는 issue 연도가 아니라 KST 운영일 연도다.
- 운영일 D는 D일 01:00부터 D+1일 00:00까지다.
- D-1 00 UTC issue는 09:00 KST이며 운영 cutoff 14:00 KST보다 5시간 이르다.
- `hf=16..39`는 운영일의 24개 target hour에 정확히 대응한다.
- 출력에는 `issue_utc`, `issue_kst`, `forecast_kst_dtm`, `cutoff_kst`를 모두 보존한다.
- APIHub가 과거 파일의 실제 게시시각을 제공하지 않으므로
  `availability_status=issue_safe_publication_not_audited`로 기록한다.

## 변수 레지스트리

`varn = discipline * 100000 + category * 1000 + parameter` 규칙을 사용한다.
실제 요청에는 아래 alias를 GRIB 번호로 변환해 넣는다.

| alias | data | varn | 기본 level | 의미 |
|---|---:|---:|---:|---|
| `u10` | U | 2002 | 0 | 단일면 U 바람 성분 |
| `v10` | U | 2003 | 0 | 단일면 V 바람 성분 |
| `surface_temperature` | U | 0 | 0 | 지면 기온 |
| `relative_humidity` | U | 1001 | 0 | 상대습도 |
| `surface_pressure` | U | 3000 | 0 | 지면기압 |
| `mslp` | U | 3001 | 0 | 해면기압 |
| `wind_gust` | U | 2021 | 0 | 1시간 최대풍속 |
| `u_pressure` | P | 2002 | 설정값 | 등압면 U 바람 성분 |
| `v_pressure` | P | 2003 | 설정값 | 등압면 V 바람 성분 |
| `t_pressure` | P | 0 | 설정값 | 등압면 기온 |
| `rh_pressure` | P | 1001 | 설정값 | 등압면 상대습도 |
| `geopotential_height` | P | 3005 | 설정값 | 지위고도 |

`u10`의 `varn=2002`는 10.1.2 중앙값과 10.3.3 장항리 지점값이
`3.20074 m/s`로 일치함을 확인했다. 나머지는 WMO GRIB2 표준 코드 상태를 출력에
기록하며, 전체 연도 실행 전에 각 alias의 짧은 기간 smoke test를 수행한다.

## preset

- `wind_core`: `u10,v10,surface_pressure`
- `wind_surface`: `u10,v10,surface_temperature,relative_humidity,surface_pressure,mslp,wind_gust`
- `wind_pressure_profile`: `u_pressure,v_pressure,t_pressure,rh_pressure,geopotential_height`
- `wind_all`: `wind_surface + wind_pressure_profile`이며 관리 스크립트의 기본값

등압면 preset은 기본적으로 `925,900,875,850 hPa`를 사용한다.

## 실행

```bash
# 실제 호출 없이 계획 확인
scripts/ldaps_collection.sh dry-run 2021

# surface 수집
scripts/ldaps_collection.sh start 2021

# pressure profile 수집
LDAPS_VARIABLE_SET=wind_pressure_profile scripts/ldaps_collection.sh start 2021

# 지원 alias와 GRIB 코드 확인
python scripts/fetch_ldaps.py --list-variables
```

수집기의 각 변수·고도별 첫 다운로드 응답은 기본적으로 10.3.3 지점 API와
중앙값을 비교한다. `wind_all`은 첫 lead에서 surface 7개와 등압면 20개 조합을
모두 검증하므로, 지원되지 않는 코드는 연간 수집 초기에 발견된다.
APIHub 장애 진단 등 특별한 경우에만 `--skip-point-verification`을 사용한다.

## 출력 품질 계약

- 파일 grain: `issue × valid time × variable × level × grid cell`
- 기본 파일당 정확히 9행
- `(forecast_kst_dtm, variable, requested_level, grid_x, grid_y)` 중복 금지
- 요청한 `sub`와 응답 `nx × ny`가 반드시 일치해야 함
- 숫자 개수, 유한값, 결측 sentinel을 검사한 뒤에만 원자적으로 저장
- API 키 값은 URL 생성에만 사용하고 progress/CSV에는 저장하지 않음
- 지점 검증 성공 시 `spatial_mapping_status=point_api_center_value_audited`
- APIHub 연결은 IPv4 주소 해석을 우선하고 네트워크 timeout은 체크포인트에서 재시도
- 잘못된 변수·파라미터 오류는 다른 키로 돌리지 않고 즉시 종료

UM 생산은 2026-03-31 종료되었으나 과거 자료 조회는 가능하다. 이 수집기는
대회 범위의 과거 UM 자료용이며 2026-04 이후 실시간 운영에는 KIM 국지모델
수집기를 별도로 사용해야 한다.
