# Tier 1 Semantic G3 Bayesian Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 팀원 Exp140의 739-feature bundle, embedding, prediction, model을 사용하지 않고 현재 GFS·LDAPS와 local parent component prediction으로 G1/G2 source representation을 새로 학습해 G3 residual만 bounded correction하는 신규 실험 lineage를 구현한다.

**Architecture:** Raw GFS·LDAPS를 group-relative inverse-distance aggregation한 33개 calendar/weather value, 5개 inference-available group static value, 27개 weather missing mask로 정렬해 65-input schema를 만든다. G1/G2 CF를 예측하는 `256→128→64→Sigmoid` source MLP를 strictly-prior source row로 학습하고, G3의 strictly-prior residual에 Bayesian Ridge B1~B4 ablation을 적용한다. F1은 seed 42로 survivor 하나만 선택하고, F2/F3는 seed 17·42·73 prediction 평균만 확인한다. Source 또는 adapter support 부족은 B0 exact identity이며, schema·optimizer·checkpoint·non-finite failure는 `TECHNICAL_FAILED`다.

**Tech Stack:** Python 3.10+, NumPy, pandas, PyTorch 2.7.1, scikit-learn BayesianRidge, PyArrow, pytest, `seawind_portfolio`

## Global Constraints

1. 이 후보는 `EXP140_INSPIRED_SEMANTIC_G3_ADAPTER`,
   `NEW_EXPERIMENTAL_LINEAGE`다. Exp140 exact reproduction으로 표시하지 않는다.
2. Team compact bundle, 1,478-input array, source checkpoint, embedding, Bayesian
   posterior, OOF, submission을 읽지 않는다.
3. Source input은 현재 raw GFS·LDAPS와 inference-available calendar/static data로
   새로 만든다.
4. Raw column name 교집합으로 group을 정렬하지 않는다. Semantic ID, unit,
   source model, spatial role, lead definition을 사용한다.
5. Grid ID 자체는 feature가 아니다. Grid는 target-relative aggregation weight를
   계산할 때만 사용한다.
6. Source encoder는 G1/G2 label만 학습한다. G3 label을 encoder input, loss,
   checkpoint selection에 사용하지 않는다.
7. Source preprocessing, encoder fit은 current validation보다 strictly-prior인
   G1/G2 source row만 사용한다.
8. Adapter scaling과 Bayesian fit은 current validation보다 strictly-prior인
   G3 row만 사용한다.
9. F1에서 B1~B4 중 survivor 최대 1개를 선택한다. 다른 ablation은 F2/F3로
   넘기지 않는다.
10. Stage 1/F1 discovery MLP seed는 42다.
11. F2/F3 confirmation은 seed 17·42·73 prediction의 산술평균이다. Best seed
    선택을 금지한다. Candidate Policy의
    `seed_aggregation_contract=MEAN_17_42_73`이며 seed aggregate artifact가
    required role이다.
12. Source architecture는
    `65→256 GELU→Dropout .1→128 GELU→Dropout .1→64→Linear→Sigmoid`이며
    source-head output은 `[0,1]` G1/G2 CF다.
13. Loss는 group-balanced SmoothL1, optimizer는 AdamW다. `N`개 source row와
    group count `N_g`에 대해 `w_i=N/(2×N_g)`이고 loss는
    `Σ(w_i×SmoothL1_i)/Σw_i`다. 상세 training hyperparameter와 sample-weight
    식을 config hash로 동결한다.
14. Residual target은 `G3 actual CF - cycle-parent G3 CF`다.
15. G1/G2 final prediction은 parent와 exact identity다.
16. B1~B3 bounded correction은 `0.04 × tanh(mu / 0.04)`이고, B4는
    `reliability × 0.04 × tanh(mu / 0.04)`로 고정한다.
17. B4 reliability는 Bayesian Ridge의 noise variance와 epistemic variance로
    `noise/(noise+epistemic)`을 계산한다.
18. Support minimum은 architecture 기반 structural minimum으로 config에
    동결한다. `minimum_source_complete_days_per_group=60`,
    `minimum_source_rows_per_group =
    max(minimum_source_complete_days_per_group×24,
    20×source_input_dimension)`, `minimum_adapter_rows =
    max(500, 5×Bayesian design dimension)`이다. Historical calibration은
    fallback 비율 sensitivity만 보고 threshold를 score에 맞춰 바꾸지 않는다.
    Source group은 day와 row minimum을 모두 통과해야 한다.
19. Source 또는 adapter support 부족은 B0 identity이고 fold를 평가에서
    제외하지 않는다.
20. Feature/mask schema mismatch, non-finite transformed state, optimizer failure,
    checkpoint integrity failure, chronology violation은 technical failure다.
21. Technical failure를 parent prediction으로 조용히 대체하지 않는다.
22. Existing Exp140 `+0.0010` gate를 상속하지 않는다. 이 lineage의 gate ID,
    metric level, comparison parent, threshold는 Cycle 0 calibration에서 읽는다.
23. Prediction artifact는 label을 포함하지 않는다.
24. F3 metrics는 complete F3 evaluation batch release 전까지 selection process에
    노출되지 않는다.
25. Full refit은 Stage 4 decision과 frozen policy hash가 있을 때만 실행한다.
26. Stage 1은 seed 42로 target별 F1의 첫 30 complete operational days만
    score-screen하고 나머지 F1 day를 discovery로 보존한다. F2·F3·Canonical·
    Recent label은 screen reject에 사용하지 않는다.
27. Source training은 80 epochs, batch size 2048, learning rate `5e-4`, weight
    decay `1e-4`, SmoothL1 beta `0.02 CF`, gradient norm cap `1.0`으로 동결한다.
28. Bayesian Ridge는 `max_iter=300`, `tol=1e-6`, `alpha_1=alpha_2=1e-6`,
    `lambda_1=lambda_2=1e-6`, `fit_intercept=true`, `compute_score=false`로
    동결한다.
29. Group static은 authorized inference context에서만 읽으며
    `group_id_is_g1`, `group_id_is_g2`, normalized latitude, normalized
    longitude, normalized capacity로 고정한다. G3는 두 group flag가 모두 0이고
    `group_id_is_g3` feature를 만들지 않는다.
30. Full refit은 Option A를 사용한다. Seed별 final encoder를 전체 pre-test
    eligible G1/G2 source history로 학습·고정한 뒤 historical G3와 test G3를
    같은 encoder로 encode한다. G3 label은 encoder fit에 사용하지 않는다.
31. 이 수정된 static-inclusive schema의 version은
    `G3_COMPACT_STATIC_65_V3`다. 기존 66-input 또는 33-value+33-mask schema
    hash를 재사용하지 않는다.
32. Source/adapter Model Trainer는 signed stage training-label manifest가
    허용한 strictly-prior G1/G2/G3 actual만 읽는다. 현재 validation restricted
    label은 읽지 않고 Prediction Writer output에는 label을 남기지 않는다.

---

## Compact Semantic Value Schema

Source input은 총 65개다.

```text
Calendar (6)
  hour_sin, hour_cos, dayofyear_sin, dayofyear_cos, month_sin, month_cos

GFS group-relative IDW (11)
  wind_speed_10m
  wind_direction_10m_sin
  wind_direction_10m_cos
  gust_surface
  temperature_2m
  dewpoint_2m
  relative_humidity_2m
  surface_pressure
  total_cloud_cover
  downward_shortwave
  precipitation_rate

LDAPS group-relative IDW (12)
  wind_speed_10m
  wind_direction_10m_sin
  wind_direction_10m_cos
  wind_speed_50m_max
  wind_speed_50m_min
  temperature_2m
  dewpoint_2m
  relative_humidity_2m
  surface_pressure
  boundary_layer_height
  downward_shortwave
  total_cloud_cover

Cross-source (4)
  wind_speed_10m_difference
  wind_vector_10m_distance
  temperature_2m_difference
  surface_pressure_difference

Inference-available group static (5)
  group_id_is_g1
  group_id_is_g2
  normalized_group_latitude
  normalized_group_longitude
  normalized_capacity

Weather/cross-source missing indicators (27)
  GFS 11 + LDAPS 12 + cross-source 4와 같은 순서
```

G3는 두 group flag가 모두 0이다. 학습 중 항상 0인 G3 전용 column은 만들지
않는다. Calendar 6과 static 5에는 missing indicator를 만들지 않는다. Static
normalization statistics와 group metadata source hash는 authorized context
manifest에 저장한다.

Each registry row records:

```text
raw_columns
semantic_id
unit
source_model
spatial_role = group_inverse_distance_weighted
lead_definition = forecast_valid_time
group_scope
allowed_for_shared_source = true
```

---

### Task 1: Semantic feature contract와 raw-source availability audit

**Files:**

- Create: `src/seawind_portfolio/g3_contract.py`
- Create: `src/seawind_portfolio/semantic_source.py`
- Create: `configs/portfolio_t1_g3_adapter_v3.json`
- Create: `configs/portfolio_t1_g3_semantic_allowlist_v3.json`
- Create: `prepare_portfolio_g3_semantic_source.py`
- Test: `tests/test_portfolio_g3_contract.py`
- Test: `tests/test_portfolio_semantic_source.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class SemanticFeature:
    semantic_id: str
    unit: str
    source_model: str
    spatial_role: str
    lead_definition: str
    raw_columns: tuple[str, ...]

def build_semantic_registry(allowlist: Path) -> SemanticRegistry: ...
def aggregate_source_features(raw: RawWeather, registry: SemanticRegistry) -> pd.DataFrame: ...
def audit_source_availability(raw: RawWeather, cutoff_policy: CutoffPolicy) -> AvailabilityManifest: ...
```

- [ ] **Step 1: semantic—not raw name—alignment test 작성**

```python
def test_groups_align_by_semantic_key(registry):
    feature = registry["gfs.group.wind_speed_10m"]
    assert feature.unit == "m/s"
    assert feature.spatial_role == "group_inverse_distance_weighted"
    assert set(feature.group_scope) == {
        "kpx_group_1", "kpx_group_2", "kpx_group_3"
    }
```

- [ ] **Step 2: denylist test 작성**

Actual, label, residual, parent prediction, future issue time, raw grid ID가 semantic
allowlist에 들어가면 실패해야 한다.

- [ ] **Step 3: static schema test 작성**

Group one-hot이 정확히 하나만 1이고 latitude/longitude/capacity가 authorized
context에서 오는지 검사한다. G1/G2는 대응 flag 하나만 1, G3는 두 flag 모두
0이며 schema에 `group_id_is_g3`가 없어야 한다. Static field가
missing/non-finite면 imputation하지 않고 context integrity failure다.

- [ ] **Step 4: availability test 작성**

`data_available_kst_dtm > forecast_kst_dtm`이거나 operational cutoff 뒤 cycle을
사용하면 feature aggregation 전에 실패하는지 검사한다.

- [ ] **Step 5: IDW geometry test 작성**

Turbine/group location과 GFS/LDAPS grid coordinate로 계산한 weight가 nonnegative,
sum 1이고 동일 grid layout의 train/test weight hash가 같은지 검사한다.

- [ ] **Step 6: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_contract.py \
  tests/test_portfolio_semantic_source.py -q
```

Expected: imports fail.

- [ ] **Step 7: allowlist와 registry 구현**

위 33개 calendar/weather value, 5개 static value, 27개 weather mask를 explicit
JSON order로 작성한다. Raw variables는
`gfs_train.csv`, `ldaps_train.csv`의 frozen column names와 unit conversion을
명시한다. GFS/LDAPS cross-source feature는 각 source aggregate 뒤 계산한다.

- [ ] **Step 8: source feature assembler 구현**

Train/test raw weather를 forecast key와 grid로 읽고 group별 IDW aggregation한다.
Direction은 u/v를 먼저 weighted aggregate한 뒤 sin/cos와 speed를 계산한다.
Weather missing value는 value column을 NaN으로 남기고 27개 mask 중 대응 위치를
1로 만든다. Calendar/static에는 mask를 만들지 않는다.

- [ ] **Step 9: preparation CLI 구현**

Run:

```bash
uv run --extra portfolio python prepare_portfolio_g3_semantic_source.py \
  --cycle-root reports/portfolio/cycle_001 \
  --data-root /config/workspace/SeaWind/open \
  --config configs/portfolio_t1_g3_adapter_v3.json \
  --allowlist configs/portfolio_t1_g3_semantic_allowlist_v3.json
```

Expected: label 없는 33 calendar/weather value, 5 static value, 27 weather-mask
source table, semantic registry, availability/context manifest, geometry hash 생성.

- [ ] **Step 10: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_contract.py \
  tests/test_portfolio_semantic_source.py -q
```

Expected: all tests pass.

- [ ] **Step 11: 커밋**

```bash
git add src/seawind_portfolio/g3_contract.py \
  src/seawind_portfolio/semantic_source.py \
  configs/portfolio_t1_g3_adapter_v3.json \
  configs/portfolio_t1_g3_semantic_allowlist_v3.json \
  prepare_portfolio_g3_semantic_source.py \
  tests/test_portfolio_g3_contract.py \
  tests/test_portfolio_semantic_source.py
git commit -m "feat: build compact semantic G3 source"
```

---

### Task 2: Fold-local source preprocessing과 G1/G2 MLP 구현

**Files:**

- Create: `src/seawind_portfolio/source_encoder.py`
- Create: `train_portfolio_source_encoder.py`
- Test: `tests/test_portfolio_source_encoder.py`

**Interfaces:**

```python
class SourcePreprocessor:
    def fit(self, rows: pd.DataFrame) -> "SourcePreprocessor": ...
    def transform(self, rows: pd.DataFrame) -> np.ndarray: ...

class SourceEncoder(nn.Module):
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]: ...

def train_source_seed(request: SourceTrainingRequest) -> SourceCheckpoint: ...
def encode_rows(checkpoint: SourceCheckpoint, rows: pd.DataFrame) -> EncodedRows: ...
```

- [ ] **Step 1: G3 label deny test 작성**

Model batch, loss, checkpoint selector에 G3 actual column이 전달되면 실패해야 한다.

- [ ] **Step 2: input shape와 missing test 작성**

33 calendar/weather value + 5 static value + 27 weather mask = 65 input인지,
weather value를 train median으로 impute한 뒤 model input이 finite인지 검사한다.
Weather value가 모두 missing인 row는 source training eligibility에서 제외하고
reason을 기록한다.

- [ ] **Step 3: strictly-prior preprocessing test 작성**

Validation period 값을 바꿔도 train median·scale·model checkpoint hash가
바뀌지 않아야 한다.

- [ ] **Step 4: architecture·head test 작성**

64-d embedding과 `Linear→Sigmoid`의 `[0,1]` G1/G2 CF head가 생성되는지
검사한다. `w_i=N/(2×N_g)`와 normalized weighted SmoothL1을 직접 계산한
fixture와 model loss가 같은지 검사한다.

- [ ] **Step 5: deterministic seed contract test 작성**

Seed 17/42/73이 별도 checkpoint ID를 갖고 seed aggregate가 prediction 평균이며
best seed selector API가 존재하지 않는지 검사한다.

- [ ] **Step 6: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_source_encoder.py -q
```

Expected: import fails.

- [ ] **Step 7: preprocessor 구현**

Weather value는 source training row median으로 impute하고 robust scale한다.
Calendar/static value와 weather mask 처리 규칙은 config에 고정한다. Missing
mask는 0/1 그대로 둔다. Median·scale, static normalization statistics,
eligible/excluded count를 checkpoint manifest에 저장한다.

- [ ] **Step 8: model·training 구현**

`SmoothL1Loss(beta=0.02)`, AdamW, 80 fixed epochs를 config에서 읽는다.
Current validation label을 early stopping에 사용하지 않으며 best epoch를
선택하지 않는다.
Source head의 final activation과 위 group-balanced sample weighting 식을
변경할 수 없다.
Checkpoint는 model state, preprocessor, source cutoff, semantic schema hash,
seed, environment hash를 저장한다.

- [ ] **Step 9: source encoder run 구현**

F1은 seed 42만, F2/F3는 17·42·73을 실행한다. Source support가 minimum 미만이면
checkpoint 대신 `INSUFFICIENT_SOURCE_SUPPORT` identity evidence를 등록한다.

- [ ] **Step 10: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_source_encoder.py -q
```

Expected: all tests pass.

- [ ] **Step 11: 커밋**

```bash
git add src/seawind_portfolio/source_encoder.py \
  train_portfolio_source_encoder.py \
  tests/test_portfolio_source_encoder.py
git commit -m "feat: train G1 G2 semantic source encoder"
```

---

### Task 3: Local parent component state와 Bayesian B1~B4 구현

**Files:**

- Create: `src/seawind_portfolio/g3_state.py`
- Create: `src/seawind_portfolio/g3_bayesian.py`
- Test: `tests/test_portfolio_g3_state.py`
- Test: `tests/test_portfolio_g3_bayesian.py`

**Interfaces:**

```python
def build_component_state(parent_policy: CandidatePolicyRecord) -> pd.DataFrame: ...
def fit_bayesian_variant(
    variant: str,
    history: AdapterHistory,
    validation: AdapterRows,
) -> AdapterPrediction: ...
def bounded_posterior_delta(
    mu: np.ndarray,
    reliability: np.ndarray | None,
) -> np.ndarray: ...
```

- [ ] **Step 1: component-state lineage test 작성**

State가 current cycle parent에 등록된 component prediction만 사용하고,
validation label이나 unrelated artifact를 읽지 않는지 검사한다.

- [ ] **Step 2: ablation column test 작성**

```python
def test_ablation_design_is_nested():
    assert columns("B1") == (
        "parent_cf", "cat_cf", "xgb_cf", "lgb_cf",
        "family_spread", "family_median_minus_parent",
    )
    assert columns("B2") == columns("B1") + ("source_head_cf",)
    assert columns("B3") == columns("B2") + embedding_columns(64)
    assert columns("B4") == columns("B3")
```

B4는 B3와 같은 design을 독립 fit하고 reliability shrinkage까지 적용하는
variant이며 B3 correction 위에 추가 correction을 더하지 않는다.

- [ ] **Step 3: lower-fold chronology test 작성**

F2 adapter는 G3-F1 history만, F3 adapter는 G3-F1+F2 history만 사용한다.
Timestamp가 validation start 이상인 history row가 있으면 실패한다.

- [ ] **Step 4: support identity test 작성**

Variant별 Bayesian design dimension으로
`max(500, 5×design_dimension)`을 계산하고 adapter rows가 structural minimum
미만이면 B0 exact identity이며 fold score에서 제외되지 않는지 검사한다.

- [ ] **Step 5: correction formula test 작성**

```python
def test_bounded_reliability_correction():
    mu = np.array([-1.0, 0.0, 1.0])
    reliability = np.array([1.0, 0.5, 0.0])
    delta = bounded_posterior_delta(mu, reliability)
    assert np.max(np.abs(delta)) <= 0.04
    assert delta[2] == 0.0
```

- [ ] **Step 6: technical failure test 작성**

Non-finite embedding, component state key mismatch, Bayesian fit error는
`TECHNICAL_FAILED`이고 B0 prediction file을 대신 쓰지 않는지 검사한다.

- [ ] **Step 7: structural support contract test 작성**

Source input 65개에서 `minimum_source_complete_days_per_group=60`,
`minimum_source_rows_per_group=max(60×24,20×65)=1440`이고 두 조건을 모두
적용하는지 확인한다.
Historical calibration artifact가 threshold를 변경하려 하면 실패하고
threshold별 fallback-rate sensitivity만 기록할 수 있어야 한다.

- [ ] **Step 8: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_state.py \
  tests/test_portfolio_g3_bayesian.py -q
```

Expected: imports fail.

- [ ] **Step 9: state builder 구현**

Component provider가 Cat/XGB/LGB 중 일부를 갖지 않으면 config에 봉인된 available
state schema를 사용하고 새 proxy feature를 사후 추가하지 않는다. Schema가
F1/F2/F3 사이에 바뀌면 policy를 fail한다.

- [ ] **Step 10: Bayesian Ridge 구현**

Fit 전에 history mean/std로 design column을 scale한다. `BayesianRidge`의
posterior covariance와 noise precision으로 epistemic/noise variance를
분리하고 reliability를 계산한다. Fit statistics와 feature order를 sidecar에
저장한다.

- [ ] **Step 11: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_state.py \
  tests/test_portfolio_g3_bayesian.py -q
```

Expected: all tests pass.

- [ ] **Step 12: 커밋**

```bash
git add src/seawind_portfolio/g3_state.py \
  src/seawind_portfolio/g3_bayesian.py \
  tests/test_portfolio_g3_state.py \
  tests/test_portfolio_g3_bayesian.py
git commit -m "feat: implement semantic G3 Bayesian variants"
```

---

### Task 4: F1 ablation discovery와 survivor freeze

**Files:**

- Create: `run_portfolio_g3_adapter.py`
- Create: `src/seawind_portfolio/g3_policy.py`
- Test: `tests/test_portfolio_g3_discovery.py`

**Interfaces:**

```python
def run_g3_stage(request: G3RunRequest) -> Sequence[PredictionArtifactRecord]: ...
def select_f1_survivor(evidence: F1AblationEvidence) -> CandidatePolicyRecord: ...
```

- [ ] **Step 1: F1-only ablation test 작성**

B1~B4는 F1에서만 비교되고 survivor 외 variant를 F2 request에 넣으면 거부하는지
검사한다.

- [ ] **Step 2: predeclared tie-break test 작성**

Primary F1 target Total, then FiCR, then simpler `B1→B2→B3→B4`, then smaller mean
absolute correction 순서를 config에서 읽어 적용한다. Score 차이가
`minimum_material_gain` 미만이면 simpler variant를 고른다.

- [ ] **Step 3: identity target test 작성**

모든 B variant에서 G1/G2 parent prediction canonical hash가 exact한지 검사한다.

- [ ] **Step 4: rejection-only screen test 작성**

Integrity/technical failure와 F1_SCREEN material regression만 reject하고
near-zero는 F1_DISCOVERY로 보내는지 검사한다. F2/F3/Canonical/Recent
evaluation을 selector에 전달하면 실패해야 한다. F1 complete day가 60일
미만이면 score-based reject 없이 integrity-only로 전환해야 한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_g3_discovery.py -q
```

Expected: import fails.

- [ ] **Step 6: Stage 1 screen 실행 구현**

Run:

```bash
uv run --extra portfolio python run_portfolio_g3_adapter.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g3_adapter_v3.json \
  --stage F1_SCREEN \
  --variants B1,B2,B3,B4 \
  --seeds 42
```

Expected: target별 F1의 첫 30 complete day 결과와 rejection/hold만 저장한다.
나머지 F1 discovery, F2, F3, Canonical, Recent metric은 읽지 않고 promotion
evidence에는 포함하지 않는다.

- [ ] **Step 7: F1 discovery 실행 구현**

Run:

```bash
uv run --extra portfolio python run_portfolio_g3_adapter.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g3_adapter_v3.json \
  --stage F1_DISCOVERY \
  --variants B1,B2,B3,B4 \
  --seeds 42
```

Expected: label 없는 four prediction artifacts를 seal하고 F1 batch 전체 release
뒤 survivor 최대 하나를 `P2_candidate`로 freeze한다. Survivor가 없으면
`NOT_ELIGIBLE`다.

- [ ] **Step 8: correction diagnostics 구현**

Anchor, raw posterior mean, reliability, bounded correction, preclip, final,
cap-hit, fallback reason을 sidecar에 저장한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_g3_discovery.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add run_portfolio_g3_adapter.py \
  src/seawind_portfolio/g3_policy.py \
  tests/test_portfolio_g3_discovery.py
git commit -m "feat: select F1 G3 adapter survivor"
```

---

### Task 5: F2·F3 seed aggregate와 dual-protocol policy seal

**Files:**

- Test: `tests/test_portfolio_g3_confirmation.py`
- Test: `tests/test_portfolio_g3_policy.py`

- [ ] **Step 1: seed aggregate test 작성**

17·42·73 중 하나라도 technical failure면 나머지 둘을 평균하지 않고 run을
실패시키는지 검사한다. Aggregate는 three prediction의 row-wise mean이어야 한다.

- [ ] **Step 2: F2/F3 chronology and batch test 작성**

F2 label-access manifest 없이 F3 adapter history를 만들 수 없고, F3 batch release
전 metric을 selection process가 읽지 못하는지 검사한다.

- [ ] **Step 3: policy completeness test 작성**

Nested aggregate artifact, Canonical/Recent aggregate, seed diagnostics, G1/G2
identity evidence, replay report가 같은 frozen policy hash를 가져야 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_confirmation.py \
  tests/test_portfolio_g3_policy.py -q
```

Expected: tests fail until confirmation path is added.

- [ ] **Step 5: F2 confirmation 실행**

Run:

```bash
uv run --extra portfolio python run_portfolio_g3_adapter.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g3_adapter_v3.json \
  --stage F2 \
  --policy-id P2_candidate \
  --seeds 17,42,73
```

- [ ] **Step 6: F3 confirmation 실행**

F2 batch release, F1+F2 update, F3 contract freeze, signed label-access manifest
발급 뒤에만 실행한다.

```bash
uv run --extra portfolio python run_portfolio_g3_adapter.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g3_adapter_v3.json \
  --stage F3 \
  --policy-id P2_candidate \
  --seeds 17,42,73 \
  --label-access-manifest reports/portfolio/cycle_001/training_labels/authorized/f3_label_access_manifest.json
```

- [ ] **Step 7: Canonical·Recent prediction 실행**

F3 전에 봉인한 survivor, source schema, training rule, seed aggregate를 바꾸지
않고 두 protocol prediction을 만든다.

- [ ] **Step 8: Candidate Policy seal 구현**

`P2_candidate`에 nested, dual, seed aggregate, source checkpoints, diagnostics,
identity, replay artifact를 모두 연결한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_confirmation.py \
  tests/test_portfolio_g3_policy.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add tests/test_portfolio_g3_confirmation.py \
  tests/test_portfolio_g3_policy.py \
  src/seawind_portfolio/g3_policy.py \
  run_portfolio_g3_adapter.py
git commit -m "feat: confirm nested G3 adapter policy"
```

---

### Task 6: Independent audit와 conditional full refit

**Files:**

- Create: `audit_portfolio_g3_adapter.py`
- Create: `refit_portfolio_g3_adapter.py`
- Test: `tests/test_audit_portfolio_g3_adapter.py`
- Test: `tests/test_refit_portfolio_g3_adapter.py`

- [ ] **Step 1: auditor independence test 작성**

Auditor가 training-side Bayesian prediction/scorer 함수를 import하지 않는지
AST 기반으로 검사한다.

- [ ] **Step 2: audit scenarios 작성**

다음을 각각 탐지해야 한다.

1. Future source/adapter row
2. Semantic schema order change
3. Seed omission
4. G1/G2 identity failure
5. Correction cap/reliability formula failure
6. Non-finite embedding
7. Prediction/policy hash mismatch
8. FiCR migration parity failure

- [ ] **Step 3: full-refit contract test 작성**

Approved policy의 variant, source schema, architecture, target scope, seed
aggregation, cap, preprocessing을 바꾸면 refit을 거부해야 한다.
Historical G3와 test G3에 서로 다른 encoder checkpoint를 사용하거나 G3 label이
encoder fit manifest에 들어가도 거부해야 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_audit_portfolio_g3_adapter.py \
  tests/test_refit_portfolio_g3_adapter.py -q
```

Expected: imports fail.

- [ ] **Step 5: independent audit 구현**

Sealed prediction과 diagnostics로 correction/reliability/reconciliation을 독립
재계산하고 chronology와 support fallback을 검증한다. Support identity와
technical failure를 별도 count로 보고한다.

- [ ] **Step 6: conditional full refit 구현**

각 seed에서 전체 pre-test eligible G1/G2 source history로 final encoder를
refit하고 고정한다. 같은 seed encoder로 historical G3 adapter row와 test G3를
모두 encode한다. Historical G3 adapter row는 leakage-safe OOF
parent/component prediction만 사용하고 in-sample parent prediction을 meta
history로 사용하지 않는다. G3 label은 encoder loss/checkpoint selection에
사용하지 않는다. Test correction은 three-seed prediction 평균으로 만든다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_audit_portfolio_g3_adapter.py \
  tests/test_refit_portfolio_g3_adapter.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 전체 G3 검증**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g3_contract.py \
  tests/test_portfolio_semantic_source.py \
  tests/test_portfolio_source_encoder.py \
  tests/test_portfolio_g3_state.py \
  tests/test_portfolio_g3_bayesian.py \
  tests/test_portfolio_g3_discovery.py \
  tests/test_portfolio_g3_confirmation.py \
  tests/test_portfolio_g3_policy.py \
  tests/test_audit_portfolio_g3_adapter.py \
  tests/test_refit_portfolio_g3_adapter.py -q
git diff --check
```

- [ ] **Step 9: 커밋**

```bash
git add audit_portfolio_g3_adapter.py refit_portfolio_g3_adapter.py \
  tests/test_audit_portfolio_g3_adapter.py \
  tests/test_refit_portfolio_g3_adapter.py
git commit -m "test: audit semantic G3 adapter lineage"
```

---

## G3 Exit Contract

1. Source/adapter support 부족은 identity evidence이며 fold는 남긴다.
2. Technical failure는 identity prediction으로 숨기지 않는다.
3. F1 survivor가 없으면 `P2_candidate=NOT_ELIGIBLE`다.
4. F3와 dual audit 전에는 `Cycle-approved`라고 부르지 않는다.
5. Stage 4 gate 통과 후에만 P2 Cycle-approved policy가 된다.
6. Exp140 artifact가 한 개도 없어도 raw source preparation, source encoder,
   Bayesian F1 discovery, nested confirmation, policy seal까지 수행할 수 있어야
   한다.
