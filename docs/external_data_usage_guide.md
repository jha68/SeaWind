# `external_data` 데이터 종류 및 사용 안내서

검증일: 2026-07-14 KST

대상 경로: `external_data/`

## 1. 목적과 기준

이 문서는 `external_data/` 아래에 보관된 외부 원본, 전처리 피처, 메타데이터, 품질·누수 감사 산출물의 종류와 안전한 사용 방법을 한 곳에 정리한 안내서다. 데이터 선택, 전처리, 조인, 모델 입력 승격, 실험 기록 작성 전에 사용한다.

현재 안내서는 다음 근거를 대조해 작성했다.

- `docs/dacon_wind_competition_brief.md`: 대회 cutoff, 시간, 평가 및 누수 규칙
- `README.md`: 현재 파이프라인과 외부 데이터 상태
- `docs/data_catalog.md`: 전체 데이터 인덱스와 품질 요약
- `external_data/processed/data_catalog/`: 파일 해시, 스키마, grain, key, 기간, 관계, lineage, 품질 및 메타데이터 공백
- `semantic_layers/kjs-forecast-data-semantic-layer/`: 데이터 의미와 안전한 조인 규칙
- 각 데이터셋별 스키마·품질 문서

2026-07-13 10:08 KST에 생성된 현재 카탈로그는 대회 데이터까지 포함해 데이터 파일 131개, 논리 데이터셋 86개, 컬럼 프로필 2,701개를 기록하며 미분류 파일은 0개다. 카탈로그 기준시각 이후 추가·교체된 비체크포인트 외부 데이터가 없는 것도 확인했다.

서술 문서의 과거 파일 개수와 현재 카탈로그가 다르면 `data_file_catalog.csv`의 파일 해시와 `data_dataset_catalog.csv`의 현재 논리 데이터셋 정의를 우선한다. 예를 들어 KMA 단기예보는 초기 문서에 15개로 기록된 구간이 있지만 현재 parser inventory는 42개 파일을 처리한다.

## 2. 디렉터리 계층

| 계층 | 경로 예시 | 의미 | 모델 입력 여부 |
|---|---|---|---|
| 외부 원본 | `external_data/asos/`, `external_data/kma_short_term_forecast/` | 수집 당시 원본 또는 원본 tile | 원칙적으로 직접 입력하지 않고 검증된 전처리본 사용 |
| 전처리 피처 | `external_data/processed/*/*features.csv`, `*wide.csv` | target-hour 또는 정적 lookup으로 변환한 표 | 데이터셋별 승격 조건을 만족할 때 사용 |
| source extract | `*selected_long.csv.gz` | issue·valid time·변수·지점 단위의 감사 가능한 중간 결과 | 주로 진단·lineage용; wide 입력이 있으면 wide를 우선 |
| 메타데이터 | `*inventory.csv`, `*manifest.json`, `*report.json` | 출처, 해시, 실행 코드, 수집·전처리 상태 | 직접 피처가 아님 |
| 품질·누수 감사 | `*audit.json`, `*profile.csv`, `*conflicts.csv` | cutoff, 완전성, 중복, 결측, 품질 판정 | 직접 피처가 아니며 피처 사용 전 gate로 확인 |
| 운영 중간물 | `checkpoints/`, `*.log` | 재개 가능한 수집 중간물과 로그 | 모델 입력 금지; 최종 audited artifact 사용 |
| 데이터 카탈로그 | `external_data/processed/data_catalog/` | 전체 데이터 검색·해석·lineage 기준 | 모델 입력이 아니라 데이터 선택과 검증에 사용 |

`checkpoints/`의 수천 개 파일은 재개 가능한 운영 중간물이다. 생성 카탈로그는 이들을 최종 데이터셋으로 분류하지 않으며, 모델은 최종 wide 파일과 audit만 사용해야 한다.

## 3. 데이터 종류 빠른 참조

상태 표기의 의미는 다음과 같다.

- **사용 가능**: 현재 요구되는 cutoff·품질 audit를 통과한 표준 후보다. 성능 개선을 보장한다는 뜻은 아니다.
- **제한적 사용**: 특정 target, 기간, 결측 계약 또는 사용 방식이 고정되어 있다.
- **조건부/보류**: 출처·사용가능시각·lineage 공백을 해결하기 전 표준 모델 피처로 승격하지 않는다.
- **진단 전용**: 품질 확인이나 출처 추적용이며 모델 값으로 넣지 않는다.

| 종류 | 원본/대표 경로 | 권장 산출물 | 현재 범위 | 상태와 핵심 조건 |
|---|---|---|---|---|
| KMA 단기예보 | `kma_short_term_forecast/` | `processed/kma_short_term_forecast/kma_short_forecast_wide.csv` | 42개 원본, 삼수동·철암동, 8개 변수, target hour 35,064행 | 사용 가능. parser와 strict cutoff 선택 결과만 사용 |
| 태백 ASOS | `asos/` | `processed/kma_station_observations/kma_station_observation_features.csv` | 지점 216, 2021~2025, 43,824시간 | 사용 가능. CP949 38열, D-2 lag/rolling, QC 규칙 준수 |
| 도계 AWS | `aws/` | 위 station observation 피처 또는 station-NWP residual 피처 | 지점 878, 2021~2025, 43,704시간 | 사용 가능. CP949 10열, D-2, QC 열 없음, 압력 기본 제외 |
| 지점 메타데이터 | `processed/station_metadata/` | `station_metadata_history.csv` 등 | 현재·기간별 지점/장비·결측·QC 이력 | 진단/조인 보조. 관측시각 as-of join, 미확인 변경을 사실로 단정 금지 |
| 관측 lag 피처 | `processed/kma_station_observations/` | `kma_station_observation_features.csv` | 35,064행, 전체 362열·후보 모델 피처 348개 | 사용 가능. leakage audit `pass` 필수 |
| 관측-NWP residual | `processed/kma_station_nwp_residuals/` | `kma_station_nwp_residual_features.csv` | 35,064행, 전체 175열·모델 피처 164개 | 사용 가능. audit `pass`, 첫 48시간 residual 이력 없음 |
| NOAA GEFS | `processed/gefs/` | `gefs_target_hour_wide.csv` | 2022~2025 전체 35,064행, 75열·수치 피처 69개 | 사용 가능. leakage와 full-calendar audit 모두 `pass` |
| ECMWF IFS deterministic | `processed/ecmwf_ifs_operational/` | `ecmwf_ifs_target_hour_wide.csv` | 2023-01-20~2025, 25,848행, 45열·source predictor 36개 | 제한적 사용. G3 전용, 두 audit `pass`, 정확히 48개 unavailable train 행 유지 |
| ECMWF IFS thermo | `processed/ecmwf_ifs_thermo/` | `ecmwf_ifs_target_hour_wide_thermo.csv` | 같은 25,848행, 49열·source predictor 40개 | 제한적 사용. G3 전용, deterministic과 같은 48행 결측 계약 |
| ECMWF ENFO compact | `processed/ecmwf_ifs_enfo/` | `ecmwf_ifs_target_hour_wide_enfo.csv` | 같은 25,848행, 51열·source predictor 42개 | 제한적 사용. G3 전용, member dispersion은 uncertainty proxy일 뿐 확률이 아님 |
| Copernicus DEM | `copernicus_dem/raw/` | `processed/terrain/turbine_terrain_features.csv` | GLO-30 tile 2개, 터빈 17행 lookup | 사용 가능 정적 지형. 거리·경사는 투영좌표계에서 계산 |
| ESA WorldCover | `worldcover/raw/` | `processed/terrain/group_terrain_sector_features.csv` | 2021 v200 tile 2개, 그룹×16방위×4반경 192행 | 사용 가능 정적 lookup. forecast-time 풍향으로만 sector 선택 |
| Open-Meteo history | `open_meteo_history/` | `processed/open_meteo_history/open_meteo_d2_lag_wide.csv` | 원본 3개, 파생 35,064행·379열 | 조건부/보류. 원 요청·수집시각·run/issue·불변 버전 증거 부족 |
| 카탈로그·audit | `processed/data_catalog/` 및 각 `*audit.json` | 해당 없음 | 파일·데이터셋·컬럼·관계·품질·lineage | 진단 전용. 피처 테이블과 함께 보존 |

## 4. 모든 데이터에 공통인 시간 규칙

### 4.1 네 가지 시간을 분리한다

| 시간 | 의미 |
|---|---|
| target/valid time | 발전량을 예측하거나 예보가 설명하는 시각 |
| issue time | 예보 run이 생성된 시각 |
| availability time | 대회 workflow에서 실제 사용할 수 있게 된 가장 이른 시각 |
| observation time | SCADA·ASOS·AWS가 실제로 관측한 시각 |

같은 시각을 가리킨다는 이유만으로 사용 가능한 것은 아니다. 사용 가능 여부는 target time이 아니라 availability time으로 판정한다.

### 4.2 운영일과 cutoff

- 모든 로컬 대회 시각과 KMA 관측은 별도 표기가 없으면 KST다.
- 한 운영일은 `01:00`부터 다음 달력일 `00:00`까지 24시간이다.
- 운영일 `D`의 cutoff는 `D-1 14:00 KST`다.
- cutoff 비교는 원칙적으로 엄격한 부등식, 즉 `available_time < cutoff`를 사용한다.
- `00:00` 행을 다음 달력일의 새 운영일로 잘못 분류하지 않는다.

### 4.3 절대 금지

- target-time ASOS/AWS 관측을 target 행에 직접 결합
- 평가기간의 실제 발전량·SCADA 또는 사후 확정 운영정보 사용
- cutoff 이후 발표·수정된 forecast run 사용
- 재분석·analysis 값을 issued forecast인 것처럼 사용
- 결측, 누락 시간, unavailable archive 행을 0으로 채움
- 실제 출력 band나 SCADA regime을 test inference gate로 사용
- issue, availability, source path, 수집 상태 같은 감사 메타데이터를 근거 없이 predictor로 사용

## 5. 권장 사용 흐름

### 5.1 먼저 카탈로그에서 데이터셋을 찾는다

파일명을 glob해 의미를 추정하지 말고 `dataset_id`를 먼저 선택한다.

```python
import pandas as pd

catalog_dir = "external_data/processed/data_catalog"
datasets = pd.read_csv(
    f"{catalog_dir}/data_dataset_catalog.csv",
    encoding="utf-8-sig",
)

candidates = datasets.loc[
    datasets["role"].isin(
        [
            "model_input",
            "conditional_model_input",
            "static_direction_lookup",
            "static_feature_lookup",
        ]
    ),
    [
        "dataset_id",
        "layer",
        "role",
        "grain",
        "key_columns",
        "eligibility",
        "leakage_class",
        "metadata_status",
    ],
]
print(candidates.to_string(index=False))
```

실행할 때는 프로젝트 가상환경을 사용한다.

```bash
wind/bin/python your_script.py
```

### 5.2 피처 테이블의 계약을 검증한다

target-hour wide 피처는 최소한 다음을 확인한다.

1. `forecast_kst_dtm`이 존재하고 중복이 없다.
2. 기대 행 수와 기간이 맞다.
3. train/test 양쪽에 동일한 feature builder가 적용됐다.
4. 데이터셋별 leakage/full-calendar audit가 `pass`다.
5. NaN이 허용된 데이터셋은 허용 구간과 개수가 정확하다.
6. 감사 메타데이터 열과 실제 predictor 열을 구분한다.

```python
from pathlib import Path

import pandas as pd


def load_target_hour_features(path: str, expected_rows: int | None = None):
    frame = pd.read_csv(Path(path), encoding="utf-8-sig")
    if "forecast_kst_dtm" not in frame:
        raise ValueError(f"missing forecast_kst_dtm: {path}")

    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    if frame["forecast_kst_dtm"].duplicated().any():
        raise ValueError(f"duplicate target hour: {path}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(
            f"row count mismatch: expected={expected_rows}, actual={len(frame)}"
        )
    return frame


kma = load_target_hour_features(
    "external_data/processed/kma_short_term_forecast/"
    "kma_short_forecast_wide.csv",
    expected_rows=35_064,
)
```

### 5.3 label과 submission 달력에서 시작해 조인한다

- train: `train_labels.kst_dtm = features.forecast_kst_dtm`
- test: `sample_submission.forecast_kst_dtm = features.forecast_kst_dtm`
- target-hour wide 피처는 `validate="one_to_one"`으로 조인한다.
- submission의 `forecast_id`, `forecast_kst_dtm` 및 원래 행 순서를 보존한다.

```python
import pandas as pd

labels = pd.read_csv("train/train_labels.csv", encoding="utf-8-sig")
submission = pd.read_csv("sample_submission.csv", encoding="utf-8-sig")
labels["kst_dtm"] = pd.to_datetime(labels["kst_dtm"])
submission["forecast_kst_dtm"] = pd.to_datetime(
    submission["forecast_kst_dtm"]
)

train_table = labels.merge(
    kma,
    left_on="kst_dtm",
    right_on="forecast_kst_dtm",
    how="left",
    validate="one_to_one",
    sort=False,
)

test_table = submission.merge(
    kma,
    on="forecast_kst_dtm",
    how="left",
    validate="one_to_one",
    sort=False,
)

assert len(train_table) == len(labels)
assert len(test_table) == len(submission)
assert test_table["forecast_id"].tolist() == submission["forecast_id"].tolist()
```

공간 격자, 관측 원본, 정적 sector lookup에는 이 예시를 그대로 적용하지 않는다. 각각 먼저 시간 집계, causal lag 변환 또는 forecast-time 풍향 lookup이 필요하다.

## 6. KMA 단기예보

### 6.1 구성

- 원본 경로: `external_data/kma_short_term_forecast/`
- 현재 parser inventory: CSV 42개
- 지점: 삼수동 `95_119`, 철암동 `96_118`
- 변수: 1시간강수량, 1시간기온, 강수확률, 습도, 풍속, 풍향, 동서바람성분, 남북바람성분
- 원본 grain: issue marker block 안의 `day,hour,forecast,value` 행
- 현재 원본 품질: 10,351,906행, bad-day 226,060행, malformed 44행, sentinel 36,840개, 중복 그룹 1,467,884개, 값 충돌 중복 573개

원본 CSV는 모델에서 직접 읽지 않는다. 첫 줄과 중간 `Start` marker를 해석하고 issue/valid time을 복원해야 하며, 파일명은 분해형 한글 Unicode일 수 있으므로 NFC 정규화가 필요하다.

### 6.2 전처리

```bash
wind/bin/python scripts/preprocess_kma_short_term_forecast.py
```

주요 산출물:

| 파일 | 용도 |
|---|---|
| `kma_short_forecast_wide.csv` | 35,064 target hour에 맞춘 권장 merge-ready 피처 |
| `kma_short_forecast_selected_long.csv.gz` | cutoff 이전 최신 forecast 선택 결과와 lineage 진단 |
| `kma_short_forecast_file_inventory.csv` | 파일별 raw/clean 행, 기간, sentinel·오류 집계 |
| `kma_short_forecast_duplicate_conflicts.csv` | 충돌 중복 573개 진단; 피처가 아님 |
| `kma_short_forecast_preprocess_report.json` | 실행 명령, 코드 SHA-256, git commit, 설정과 요약 |

현재 wide 파일은 35,064행·75열이며 cutoff equality를 허용하지 않는다. 삼수동 결측 일부는 기록된 fill-source 정책으로 철암동 또는 성분풍에서 보완되므로, `*_fill_source_code`와 선택 issue 진단 열을 함께 보존해 적용률을 확인한다.

### 6.3 사용 규칙

- 복원된 issue/availability가 운영일 전날 14:00 KST보다 엄격히 이른 행만 사용한다.
- raw 중복을 임의로 `drop_duplicates(keep="last")` 하지 않는다.
- sentinel을 실제 기상값으로 사용하지 않는다.
- 풍향 평균은 선형 산술평균이 아니라 sin/cos 또는 U/V로 처리한다.
- report의 script hash와 실제 script가 달라졌다면 산출물을 재검증한다.

## 7. ASOS·AWS와 station 파생 피처

### 7.1 원본 스키마

| 항목 | 태백 ASOS | 도계 AWS |
|---|---|---|
| 경로 | `external_data/asos/` | `external_data/aws/` |
| 지점 | 216 태백 | 878 도계 |
| 파일·행 | 5개·43,824행 | 8개·43,704행 |
| 인코딩 | CP949/EUC-KR | CP949/EUC-KR |
| 고정 컬럼 수 | 38 | 10 |
| 시간 범위 | 2021-01-01~2025-12-31 KST | 같은 기간, 120시간 누락 |
| QC | 원본 QC 열 보존 | 로컬 export에 QC 열 없음 |
| 기본 시간 정책 | 운영일 D-2까지 | 운영일 D-2까지 |

ASOS 38열 전체 위치 매핑은 `docs/asos_data_schema.md`, AWS 10열 매핑은 `docs/aws_data_schema.md`를 따른다. UTF-8 reader에서 깨진 한글 헤더가 보이면 스키마가 손상된 것이 아니라 인코딩을 잘못 사용한 것이다.

원본 로딩의 최소 규칙:

- `encoding="cp949"` 사용
- 읽은 즉시 ASOS 38열, AWS 10열 assertion
- 시간은 KST `%Y-%m-%d %H:%M`으로 파싱
- 빈 값과 누락 timestamp를 0으로 채우지 않음
- ASOS QC blank와 QC=0을 구분
- ASOS QC=1/9와 물리범위 오류는 관측값을 unavailable로 처리
- AWS에는 QC 열을 만들거나 QC=0으로 가정하지 않음
- AWS 현지기압 `-99.7` sentinel 7개를 결측 처리
- 도계 AWS 압력은 2025년 9월 말부터만 유효하므로 표준 train/test 피처에서 제외

### 7.2 지점 메타데이터

```bash
wind/bin/python scripts/build_kma_station_metadata.py
```

`external_data/processed/station_metadata/`에는 현재 좌표·고도, 기간별 이력, 장비 스냅샷, 누락 시간, 변수별 품질과 QC 집계가 있다.

- 기간별 메타데이터는 관측시각이 유효구간 안에 있는 레코드로 as-of join한다.
- 현재 스냅샷을 과거 전체에 무조건 소급하지 않는다.
- KMA metadata 경계를 확인된 이전·장비교체로 단정하지 않는다.
- 태백 ASOS는 2021~2025 timestamp 누락이 없지만 구조적 공란과 기온 QC=1 한 건이 있다.
- 도계 AWS는 120시간 누락이 있고 2025-01에 연속 100시간 공백이 있다.

### 7.3 권장 causal 관측 피처

```bash
wind/bin/python scripts/preprocess_kma_station_observations.py
```

권장 파일:

- 피처: `external_data/processed/kma_station_observations/kma_station_observation_features.csv`
- audit: `kma_station_observation_leakage_audit.json`
- profile: `kma_station_observation_feature_profile.csv`
- report/source inventory: 같은 디렉터리의 `*report.json`, `*inventory.csv`

현재 audit는 `pass`이며 target-time 직접 조인, D-2 경계 위반, cutoff 위반이 모두 0이다. 보수적 공개시각 가정하의 최소 여유는 4시간이다.

### 7.4 관측-NWP residual 피처

```bash
wind/bin/python scripts/preprocess_station_nwp_residuals.py
```

권장 파일:

- 피처: `external_data/processed/kma_station_nwp_residuals/kma_station_nwp_residual_features.csv`
- audit: `kma_station_nwp_residual_leakage_audit.json`
- profile: `kma_station_nwp_residual_feature_profile.csv`

이 피처는 과거 관측과 동일 valid time의 최근접 LDAPS/GFS 10m 격자를 짝지어 관측-NWP residual 이력을 만들고, 현재 cutoff-safe NWP 보정 신호로 변환한다. 관측 이력은 D-2 23:00에 끝나며 관측·historical NWP·current NWP의 availability를 모두 검사한다.

현재 audit는 `pass`다. 첫 48 target hour는 대회 NWP 이력 시작 전이라 residual history가 없으므로 결측/가용성 indicator를 보존하고 0으로 채우지 않는다.

## 8. NOAA GEFS operational forecast

### 8.1 권장 파일

- wide 피처: `external_data/processed/gefs/gefs_target_hour_wide.csv`
- source extract: `gefs_selected_long.csv.gz`
- source manifest: `gefs_source_inventory.csv`
- leakage audit: `gefs_leakage_audit.json`
- full calendar audit: `gefs_full_calendar_audit.json`
- 수집 상태: `gefs_full_calendar_status.json`

현재 wide 파일은 2022~2025 전체 35,064시간을 포함한다. 전체 `gefs_*` 열은 74개이고 그중 수치 feature는 69개다. leakage와 full-calendar audit는 모두 `pass`이며 cutoff·중복·결측·nonfinite·source·row·status 위반은 0이다.

### 8.2 사용 규칙

- 두 audit가 모두 `pass`인지 모델 실행 때마다 확인한다.
- source inventory의 URL, ETag, Last-Modified, byte range, hash를 실험 산출물과 함께 보존한다.
- S3 `Last-Modified < cutoff`가 확인된 run만 사용한다.
- 최신 run이 늦어 이전 공식 6시간 cycle을 쓴 날이 있음을 issue/lead metadata로 진단한다.
- 3시간 anchor를 hourly로 보간한 값임을 해석에 반영한다.
- `gespr` U/V component magnitude를 실제 wind-speed ensemble 표준편차나 threshold 확률로 해석하지 않는다.
- source extract와 availability/path/status 열은 기본 predictor가 아니라 감사용이다.

전체 재수집은 많은 네트워크 전송과 시간이 드는 작업이다. 기존 최종 artifact를 재사용할 때는 먼저 아래 audit만 재실행하는 편이 안전하다.

```bash
wind/bin/python scripts/audit_gefs_full_calendar.py
```

## 9. ECMWF IFS·thermo·ENFO

### 9.1 공통 계약

세 ECMWF wide 파일의 범위는 `2023-01-20 01:00 KST`부터 `2026-01-01 00:00 KST`까지 25,848시간이다.

- 2022 source가 없으므로 이전 기간은 missing으로 유지한다.
- 운영일 `2023-05-06/07`의 정확히 48시간은 cutoff와 240h horizon을 동시에 만족하는 source가 없어 all-NaN `unavailable_archive_cutoff_or_horizon`으로 유지한다.
- 나머지 25,800행과 전체 2025 test 8,760행은 finite여야 한다.
- G3 전용이다. G1/G2 모델에는 ECMWF column을 노출하지 않는다.
- issue, availability, path epoch, 해상도, interpolation interval, status는 감사 메타데이터이며 기본 predictor가 아니다.
- pre-source·unavailable 값을 0으로 채우지 않는다.

### 9.2 데이터별 용도

| 데이터 | wide 파일 | 핵심 변수 | 필수 audit |
|---|---|---|---|
| deterministic | `ecmwf_ifs_operational/ecmwf_ifs_target_hour_wide.csv` | 10m, 925hPa, 850hPa U/V | `ecmwf_ifs_leakage_audit.json`, `ecmwf_ifs_full_calendar_audit.json` |
| thermo | `ecmwf_ifs_thermo/ecmwf_ifs_target_hour_wide_thermo.csv` | deterministic + G3 2m 기온, 지상기압, 850hPa 기온·상대습도 | thermo leakage/full-calendar audit |
| ENFO compact | `ecmwf_ifs_enfo/ecmwf_ifs_target_hour_wide_enfo.csv` | control/member1/member2 10m U/V | ENFO leakage/full-calendar audit |

현재 세 파이프라인의 audit는 모두 `pass`다. 그러나 이는 데이터 적격성과 재현성에 대한 판정이며, 실험 성능 승격을 의미하지 않는다.

ENFO의 세 member 차이는 제한된 uncertainty proxy다. 이를 calibrated probability, turbulence, cut-out probability 또는 전체 ensemble spread로 이름 붙이지 않는다.

기본 deterministic 전체 캘린더 재검증:

```bash
wind/bin/python scripts/audit_ecmwf_ifs_full_calendar.py
```

## 10. Copernicus DEM·ESA WorldCover와 지형 피처

### 10.1 원본

- Copernicus DEM GLO-30 DSM tile 2개: `external_data/copernicus_dem/raw/`
- ESA WorldCover 2021 v200 tile 2개: `external_data/worldcover/raw/`
- URL, version, HTTP metadata, SHA-256: `external_data/processed/terrain/static_geodata_manifest.json`

### 10.2 전처리

```bash
wind/bin/python scripts/build_terrain_features.py
```

주요 산출물:

- `turbine_terrain_features.csv`: 터빈 17개별 buffer/terrain lookup
- `group_terrain_sector_features.csv`: 3개 그룹 × 16방위 × 4반경 = 192행
- `terrain_dem_utm52n_30m.tif`
- `terrain_slope_utm52n_30m.tif`
- `terrain_worldcover_utm52n_30m.tif`
- `terrain_preprocess_report.json`

현재 static leakage 판정은 `pass`다.

### 10.3 사용 규칙

- 거리·경사 계산은 WGS84 degree가 아니라 UTM 52N 같은 metric CRS에서 수행한다.
- WorldCover는 범주형이므로 재투영에 nearest-neighbor를 사용한다.
- 그룹별 static 상수만 반복해 붙이면 시간 변화 정보를 만들지 못한다.
- sector lookup은 target group과 cutoff-safe forecast-time 풍향으로 선택한다.
- target-time SCADA 풍향이나 실제 출력 regime으로 sector를 고르지 않는다.
- Copernicus DEM은 DSM이므로 순수 bare-earth DTM으로 단정하지 않는다.

## 11. Open-Meteo history: 조건부 데이터

원본은 `external_data/open_meteo_history/`의 그룹별 3개 파일이고, 파생 파일은 `external_data/processed/open_meteo_history/open_meteo_d2_lag_wide.csv`다. 파생 파일은 lag48/lag72와 과거방향 rolling으로 35,064 target hour를 채운다.

하지만 현재 상태는 `partial_conflicted`다.

- 원 API request URL이 없음
- collection timestamp가 없음
- product/run/issue ID와 immutable publication version이 없음
- 파생 report에 source hash, script hash, git commit이 없음
- Historical Weather / ECMWF IFS analysis 계열로 기록되어 issued forecast와 의미가 다를 수 있음

따라서 현재 파생 파일은 표준 모델 피처로 사용하지 않는다. 48시간 lag가 있다는 사실만으로 competition cutoff 적격성이 증명되지는 않는다. 원 요청·수집 로그를 복구하거나 issue-preserving source로 재수집하고 lineage를 완성한 뒤 별도 실험에서만 검토한다.

## 12. 안전한 조인 요약

| 데이터 | 조인/변환 | cardinality | 확인 사항 |
|---|---|---|---|
| KMA short wide | `forecast_kst_dtm = kst_dtm` 또는 submission target time | one-to-one | selected issue와 cutoff 진단 |
| station observation wide | 같은 target-hour key | one-to-one | D-2와 leakage audit `pass` |
| station-NWP residual wide | 같은 target-hour key | one-to-one | 관측·과거 NWP·현재 NWP audit `pass` |
| GEFS wide | 같은 target-hour key | one-to-one | 35,064시간, 두 audit `pass` |
| ECMWF wide | 같은 target-hour key | partial one-to-one train, one-to-one test | G3-only, pre-source와 exact 48 unavailable 보존 |
| ASOS/AWS raw | 직접 target join 금지 | many-to-one derived | causal lag builder를 먼저 실행 |
| station history | 지점 type/code + 관측시각 interval containment | many-to-one as-of | 현재 snapshot 일괄 소급 금지 |
| terrain sector | KPX group + forecast 풍향 sector | many-to-one lookup | target-time 관측 풍향 금지 |

## 13. 모델 입력 승격 전 체크리스트

### 데이터 선택

- [ ] `data_catalog_report.json`의 `coverage.unclassified_files`가 0이다.
- [ ] `dataset_id`, role, grain, key, period를 확인했다.
- [ ] `metadata_status`가 `partial_conflicted`, conditional 또는 undocumented가 아니다.
- [ ] 파일 SHA-256과 schema SHA-256이 예상과 같다.

### 시간과 누수

- [ ] target, issue, availability, observation time을 분리했다.
- [ ] 운영일 `01:00~다음 00:00` 규칙을 적용했다.
- [ ] 모든 source availability가 `D-1 14:00 KST`보다 엄격히 이르다.
- [ ] 관측은 causal lag/rolling으로만 변환했다.
- [ ] train/test에 동일한 builder와 cutoff를 적용했다.
- [ ] 데이터셋별 audit가 `pass`이고 violation count가 0이다.

### 품질과 결측

- [ ] 중복 key와 기대 row/grid cardinality를 검사했다.
- [ ] ASOS/AWS/KMA의 sentinel·QC·bad row 규칙을 적용했다.
- [ ] missing, timestamp gap, archive unavailable을 0으로 채우지 않았다.
- [ ] 허용된 결측 구간과 application rate를 기록했다.
- [ ] 감사 metadata를 predictor 열에서 분리했다.

### 재현성과 실험 기록

- [ ] source dataset ID와 사용 파일 목록을 기록했다.
- [ ] source URL, 수집 시점, 라이선스·재배포 조건을 기록했다.
- [ ] 전처리 script 경로와 SHA-256 또는 git commit을 기록했다.
- [ ] 원본/피처/inventory/report/audit 경로를 기록했다.
- [ ] 사용 기간, 변수, 조인, imputation, cutoff, 품질 판정을 기록했다.
- [ ] 실험은 별도 `train.log`와 metrics/artifact를 남겼다.

## 14. 카탈로그 갱신과 검증

외부 원본이나 최종 전처리 파일을 추가·삭제·교체했으면 다음 명령으로 카탈로그를 재생성한다.

```bash
wind/bin/python scripts/build_data_catalog.py
```

생성 후 최소 확인:

1. `data_catalog_report.json`의 `coverage.unclassified_files == 0`
2. 새 파일의 `dataset_id`, layer, role, grain, key, timezone, eligibility
3. 기존 파일의 SHA-256·schema SHA-256 변경이 의도된 것인지
4. `data_quality_findings.csv`와 `data_metadata_gaps.csv`의 새 high-severity 항목
5. downstream artifact가 변경된 source/script와 일치하는지

카탈로그가 오래됐는지 판단할 때 파일명이나 수정시각만 보지 말고 파일 SHA-256, schema SHA-256, 행 수, 기간을 비교한다. source가 바뀌면 downstream 피처와 audit의 기존 lineage 주장도 재검증해야 한다.

## 15. 세부 기준 문서

- 대회·cutoff·평가: `docs/dacon_wind_competition_brief.md`
- 전체 카탈로그: `docs/data_catalog.md`
- 외부 데이터 수집·추천·현황: `docs/external_data_recommendations.md`
- ASOS 38열 스키마: `docs/asos_data_schema.md`
- AWS 10열 스키마: `docs/aws_data_schema.md`
- 지점 좌표·고도·이력·QC: `docs/kma_station_metadata_and_quality.md`
- NWP bias correction: `docs/nwp_bias_diagnostics.md`
- SCADA-NWP 관계: `docs/scada_ldaps_gfs_relationship_diagnostics.md`
- 지형·밀도·전단·wake·icing 물리: `docs/wind_turbine_physics_feature_research.md`
- G3 전용 ECMWF/MOS/calibration 사용: `docs/g3_literature_backed_modeling_strategy.md`
- 기계 판독 의미 계층: `semantic_layers/kjs-forecast-data-semantic-layer/`

이 문서는 탐색용 상위 안내서다. 모델에 실제로 넣을 열을 정할 때는 반드시 해당 데이터셋의 최신 report, inventory, audit와 기계 판독 카탈로그를 함께 확인한다.
