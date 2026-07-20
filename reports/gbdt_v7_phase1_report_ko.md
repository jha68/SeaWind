# V7 Phase 1 소스 Expert 보고서

역할별 descriptive metric과 route-specific metric, exact artifact/model fit budget, feature lineage를 분리해 기록했습니다.

## 모델 fit budget

```json
{
  "executed_masked_replay": {
    "artifact_runs": 1,
    "final_refits": 0,
    "outer_fold_fits": 0,
    "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
    "state": "SYNTHETIC_BASELINE_UNAVAILABLE"
  },
  "executed_source_experts": {
    "artifact_runs": 5,
    "final_refits": 15,
    "outer_fold_fits": 45
  },
  "planned": {
    "artifact_runs_total": 6,
    "final_refits": 15,
    "masked_replay_controls": 1,
    "masked_replay_final_refits": 0,
    "masked_replay_outer_fold_fits": 9,
    "new_source_expert_roles": 5,
    "outer_fold_fits": 54,
    "reused_anchor_artifact_runs": 0,
    "reused_anchor_roles": 1,
    "source_expert_final_refits": 15,
    "source_expert_outer_fold_fits": 45
  }
}
```

## Expert 학습·평가 evidence

```json
[
  {
    "anchor_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "artifact_paths": {
      "config": "reports/artifacts/gbdt_v7_gfs_lgb/candidate_config.json",
      "lineage": "reports/artifacts/gbdt_v7_gfs_lgb/feature_lineage.csv",
      "metrics": "reports/artifacts/gbdt_v7_gfs_lgb/fold_metrics.csv",
      "models": "reports/artifacts/gbdt_v7_gfs_lgb/models",
      "oof": "reports/artifacts/gbdt_v7_gfs_lgb/oof_predictions.parquet",
      "test": "reports/artifacts/gbdt_v7_gfs_lgb/test_predictions.parquet"
    },
    "blocked_targets": [],
    "descriptive_metrics": {
      "by_target": [
        {
          "official_eval_rows": 10498,
          "official_ficr": 0.31607549930842693,
          "official_nmae": 0.1334571226503677,
          "official_one_minus_nmae": 0.8665428773496323,
          "official_score": 0.5913091883290296,
          "target": "kpx_group_1"
        },
        {
          "official_eval_rows": 10450,
          "official_ficr": 0.4058087979677485,
          "official_nmae": 0.13112619101287243,
          "official_one_minus_nmae": 0.8688738089871275,
          "official_score": 0.637341303477438,
          "target": "kpx_group_2"
        },
        {
          "official_eval_rows": 6877,
          "official_ficr": 0.27127036855006614,
          "official_nmae": 0.14990326929351716,
          "official_one_minus_nmae": 0.8500967307064828,
          "official_score": 0.5606835496282745,
          "target": "kpx_group_3"
        }
      ],
      "official_eval_rows": 27825,
      "official_ficr": 0.3406537187979184,
      "official_nmae": 0.13664640979693063,
      "official_one_minus_nmae": 0.8633535902030693,
      "official_score": 0.6020036545004939
    },
    "external_sources": {
      "kpx_group_1": [],
      "kpx_group_2": [],
      "kpx_group_3": []
    },
    "family": "lightgbm",
    "feature_schema_hashes": {
      "kpx_group_1": "11c59b27c411c020c6137f757dcbe85ec9739041905ef1588833252a1794c1f3",
      "kpx_group_2": "11c59b27c411c020c6137f757dcbe85ec9739041905ef1588833252a1794c1f3",
      "kpx_group_3": "11c59b27c411c020c6137f757dcbe85ec9739041905ef1588833252a1794c1f3"
    },
    "learning_rate": 0.035,
    "local_test_artifact_name": "test_predictions.parquet",
    "max_estimators": 1400,
    "objective": "regression_l1",
    "role": "P_gfs_lgb",
    "route_specific_metrics": [],
    "run_id": "gbdt_v7_gfs_lgb",
    "scope_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "state": "TRAINED",
    "submission_output_allowed": false,
    "target_scope": [
      "kpx_group_1",
      "kpx_group_2",
      "kpx_group_3"
    ],
    "target_status": {
      "kpx_group_1": "READY",
      "kpx_group_2": "READY",
      "kpx_group_3": "READY"
    },
    "training_metrics": [
      {
        "best_iteration": 256,
        "fold_id": "G12-F1",
        "mae_kwh": 2707.364969068,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_1",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.3857114595,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1491300773
      },
      {
        "best_iteration": 182,
        "fold_id": "G12-F2",
        "mae_kwh": 2596.2248180438,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_1",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4229250085,
        "valid_rows": 4413,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1468822632
      },
      {
        "best_iteration": 301,
        "fold_id": "G12-F3",
        "mae_kwh": 2377.0002289386,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_1",
        "train_rows": 17421,
        "train_weight_normalization_mean": 1.4103211484,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1212569565
      },
      {
        "best_iteration": 274,
        "fold_id": "G12-F1",
        "mae_kwh": 2694.8531091144,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_2",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.4886626466,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1322023074
      },
      {
        "best_iteration": 901,
        "fold_id": "G12-F2",
        "mae_kwh": 2536.9008343393,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_2",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4961514031,
        "valid_rows": 4414,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.128191992
      },
      {
        "best_iteration": 740,
        "fold_id": "G12-F3",
        "mae_kwh": 2345.2103490513,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_2",
        "train_rows": 17422,
        "train_weight_normalization_mean": 1.471697516,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1159270594
      },
      {
        "best_iteration": 254,
        "fold_id": "G3-F1",
        "mae_kwh": 2743.7894569774,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_3",
        "train_rows": 4343,
        "train_weight_normalization_mean": 1.2985893698,
        "valid_rows": 4416,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1646759253
      },
      {
        "best_iteration": 206,
        "fold_id": "G3-F2",
        "mae_kwh": 2584.8196262342,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_3",
        "train_rows": 8759,
        "train_weight_normalization_mean": 1.2517626334,
        "valid_rows": 4368,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1518638345
      },
      {
        "best_iteration": 109,
        "fold_id": "G3-F3",
        "mae_kwh": 1994.0025833728,
        "run_id": "gbdt_v7_gfs_lgb",
        "target": "kpx_group_3",
        "train_rows": 13127,
        "train_weight_normalization_mean": 1.25056527,
        "valid_rows": 4410,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1287220525
      }
    ],
    "weight_policy": {
      "alpha": 2.25,
      "beta": 0.25,
      "kind": "mixed"
    }
  },
  {
    "anchor_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "artifact_paths": {
      "config": "reports/artifacts/gbdt_v7_ldaps_lgb/candidate_config.json",
      "lineage": "reports/artifacts/gbdt_v7_ldaps_lgb/feature_lineage.csv",
      "metrics": "reports/artifacts/gbdt_v7_ldaps_lgb/fold_metrics.csv",
      "models": "reports/artifacts/gbdt_v7_ldaps_lgb/models",
      "oof": "reports/artifacts/gbdt_v7_ldaps_lgb/oof_predictions.parquet",
      "test": "reports/artifacts/gbdt_v7_ldaps_lgb/test_predictions.parquet"
    },
    "blocked_targets": [],
    "descriptive_metrics": {
      "by_target": [
        {
          "official_eval_rows": 10498,
          "official_ficr": 0.29167189023126566,
          "official_nmae": 0.1377668375645529,
          "official_one_minus_nmae": 0.8622331624354471,
          "official_score": 0.5769525263333564,
          "target": "kpx_group_1"
        },
        {
          "official_eval_rows": 10450,
          "official_ficr": 0.38643577019516573,
          "official_nmae": 0.13874996531314096,
          "official_one_minus_nmae": 0.861250034686859,
          "official_score": 0.6238429024410124,
          "target": "kpx_group_2"
        },
        {
          "official_eval_rows": 6877,
          "official_ficr": 0.26281397754298685,
          "official_nmae": 0.15419166756063943,
          "official_one_minus_nmae": 0.8458083324393606,
          "official_score": 0.5543111549911737,
          "target": "kpx_group_3"
        }
      ],
      "official_eval_rows": 27825,
      "official_ficr": 0.3219136830394061,
      "official_nmae": 0.14219548952702668,
      "official_one_minus_nmae": 0.8578045104729733,
      "official_score": 0.5898590967561897
    },
    "external_sources": {
      "kpx_group_1": [],
      "kpx_group_2": [],
      "kpx_group_3": []
    },
    "family": "lightgbm",
    "feature_schema_hashes": {
      "kpx_group_1": "19a4eb408356796ae0b4525620f6c4cad86a7b0674390df7e46c9189d1faca0a",
      "kpx_group_2": "be2645aba521f1a73cb06da6e6f0f85b6c24d09043887e1568fdd265657b5008",
      "kpx_group_3": "9bd4f468b2bf42527fc7fef80bf6a953bb0c323eda931c5ba6b244a1c5abbb5d"
    },
    "learning_rate": 0.035,
    "local_test_artifact_name": "test_predictions.parquet",
    "max_estimators": 1400,
    "objective": "regression_l1",
    "role": "P_ldaps_lgb",
    "route_specific_metrics": [],
    "run_id": "gbdt_v7_ldaps_lgb",
    "scope_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "state": "TRAINED",
    "submission_output_allowed": false,
    "target_scope": [
      "kpx_group_1",
      "kpx_group_2",
      "kpx_group_3"
    ],
    "target_status": {
      "kpx_group_1": "READY",
      "kpx_group_2": "READY",
      "kpx_group_3": "READY"
    },
    "training_metrics": [
      {
        "best_iteration": 240,
        "fold_id": "G12-F1",
        "mae_kwh": 2880.7387479747,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_1",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.3857114595,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1520593921
      },
      {
        "best_iteration": 113,
        "fold_id": "G12-F2",
        "mae_kwh": 2693.5743553331,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_1",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4229250085,
        "valid_rows": 4413,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1494691322
      },
      {
        "best_iteration": 129,
        "fold_id": "G12-F3",
        "mae_kwh": 2637.7752632927,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_1",
        "train_rows": 17421,
        "train_weight_normalization_mean": 1.4103211484,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1305871381
      },
      {
        "best_iteration": 223,
        "fold_id": "G12-F1",
        "mae_kwh": 2964.7690274406,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_2",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.4886626466,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1360473154
      },
      {
        "best_iteration": 155,
        "fold_id": "G12-F2",
        "mae_kwh": 2784.3600607332,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_2",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4961514031,
        "valid_rows": 4414,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.136053417
      },
      {
        "best_iteration": 239,
        "fold_id": "G12-F3",
        "mae_kwh": 2713.2922486211,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_2",
        "train_rows": 17422,
        "train_weight_normalization_mean": 1.471697516,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1277082282
      },
      {
        "best_iteration": 129,
        "fold_id": "G3-F1",
        "mae_kwh": 2659.5850574715,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_3",
        "train_rows": 4343,
        "train_weight_normalization_mean": 1.2985893698,
        "valid_rows": 4416,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1593414117
      },
      {
        "best_iteration": 123,
        "fold_id": "G3-F2",
        "mae_kwh": 2881.1180723938,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_3",
        "train_rows": 8759,
        "train_weight_normalization_mean": 1.2517626334,
        "valid_rows": 4368,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1622487415
      },
      {
        "best_iteration": 100,
        "fold_id": "G3-F3",
        "mae_kwh": 2248.7731847716,
        "run_id": "gbdt_v7_ldaps_lgb",
        "target": "kpx_group_3",
        "train_rows": 13127,
        "train_weight_normalization_mean": 1.25056527,
        "valid_rows": 4410,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1376647783
      }
    ],
    "weight_policy": {
      "alpha": 2.25,
      "beta": 0.25,
      "kind": "mixed"
    }
  },
  {
    "anchor_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "artifact_paths": {
      "config": "reports/artifacts/gbdt_v7_gfs_ext_lgb/candidate_config.json",
      "lineage": "reports/artifacts/gbdt_v7_gfs_ext_lgb/feature_lineage.csv",
      "metrics": "reports/artifacts/gbdt_v7_gfs_ext_lgb/fold_metrics.csv",
      "models": "reports/artifacts/gbdt_v7_gfs_ext_lgb/models",
      "oof": "reports/artifacts/gbdt_v7_gfs_ext_lgb/oof_predictions.parquet",
      "test": "reports/artifacts/gbdt_v7_gfs_ext_lgb/test_predictions.parquet"
    },
    "blocked_targets": [],
    "descriptive_metrics": {
      "by_target": [
        {
          "official_eval_rows": 10498,
          "official_ficr": 0.32148558527817417,
          "official_nmae": 0.13118064952860822,
          "official_one_minus_nmae": 0.8688193504713918,
          "official_score": 0.595152467874783,
          "target": "kpx_group_1"
        },
        {
          "official_eval_rows": 10450,
          "official_ficr": 0.4086000169864167,
          "official_nmae": 0.12932123035220433,
          "official_one_minus_nmae": 0.8706787696477957,
          "official_score": 0.6396393933171062,
          "target": "kpx_group_2"
        },
        {
          "official_eval_rows": 6877,
          "official_ficr": 0.2837525635603685,
          "official_nmae": 0.14356038861018147,
          "official_one_minus_nmae": 0.8564396113898185,
          "official_score": 0.5700960874750935,
          "target": "kpx_group_3"
        }
      ],
      "official_eval_rows": 27825,
      "official_ficr": 0.34668483962964686,
      "official_nmae": 0.13354199850508833,
      "official_one_minus_nmae": 0.8664580014949117,
      "official_score": 0.6065714205622793
    },
    "external_sources": {
      "kpx_group_1": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_2": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_3": [
        "ecmwf_det",
        "ecmwf_enfo",
        "ecmwf_thermo",
        "gefs",
        "kma_safe"
      ]
    },
    "family": "lightgbm",
    "feature_schema_hashes": {
      "kpx_group_1": "f428a7c5d8dcb2a20c7c8e4c555ebcc96274b15da12244a698180ef3b3704440",
      "kpx_group_2": "f428a7c5d8dcb2a20c7c8e4c555ebcc96274b15da12244a698180ef3b3704440",
      "kpx_group_3": "8d9568a75f567c5285233d113b7550d946904e7e666ce644ac8d7e525519a90c"
    },
    "learning_rate": 0.035,
    "local_test_artifact_name": "test_predictions.parquet",
    "max_estimators": 1400,
    "objective": "regression_l1",
    "role": "P_gfs_ext_lgb",
    "route_specific_metrics": [],
    "run_id": "gbdt_v7_gfs_ext_lgb",
    "scope_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "state": "TRAINED",
    "submission_output_allowed": false,
    "target_scope": [
      "kpx_group_1",
      "kpx_group_2",
      "kpx_group_3"
    ],
    "target_status": {
      "kpx_group_1": "READY",
      "kpx_group_2": "READY",
      "kpx_group_3": "READY"
    },
    "training_metrics": [
      {
        "best_iteration": 192,
        "fold_id": "G12-F1",
        "mae_kwh": 2643.52895486,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.3857114595,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1449633411
      },
      {
        "best_iteration": 166,
        "fold_id": "G12-F2",
        "mae_kwh": 2533.6771175747,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4229250085,
        "valid_rows": 4413,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1446570973
      },
      {
        "best_iteration": 217,
        "fold_id": "G12-F3",
        "mae_kwh": 2311.1685023961,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 17421,
        "train_weight_normalization_mean": 1.4103211484,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1191650882
      },
      {
        "best_iteration": 475,
        "fold_id": "G12-F1",
        "mae_kwh": 2641.1872134652,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.4886626466,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1298516022
      },
      {
        "best_iteration": 307,
        "fold_id": "G12-F2",
        "mae_kwh": 2478.2339695754,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4961514031,
        "valid_rows": 4414,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1267345652
      },
      {
        "best_iteration": 978,
        "fold_id": "G12-F3",
        "mae_kwh": 2289.963036255,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 17422,
        "train_weight_normalization_mean": 1.471697516,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1147446932
      },
      {
        "best_iteration": 147,
        "fold_id": "G3-F1",
        "mae_kwh": 2501.180938637,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 4343,
        "train_weight_normalization_mean": 1.2985893698,
        "valid_rows": 4416,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1596632982
      },
      {
        "best_iteration": 193,
        "fold_id": "G3-F2",
        "mae_kwh": 2390.3939095979,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 8759,
        "train_weight_normalization_mean": 1.2517626334,
        "valid_rows": 4368,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1464766203
      },
      {
        "best_iteration": 148,
        "fold_id": "G3-F3",
        "mae_kwh": 1771.7435258464,
        "run_id": "gbdt_v7_gfs_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 13127,
        "train_weight_normalization_mean": 1.25056527,
        "valid_rows": 4410,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1209103348
      }
    ],
    "weight_policy": {
      "alpha": 2.25,
      "beta": 0.25,
      "kind": "mixed"
    }
  },
  {
    "anchor_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "artifact_paths": {
      "config": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/candidate_config.json",
      "lineage": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/feature_lineage.csv",
      "metrics": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/fold_metrics.csv",
      "models": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/models",
      "oof": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/oof_predictions.parquet",
      "test": "reports/artifacts/gbdt_v7_ldaps_ext_lgb/test_predictions.parquet"
    },
    "blocked_targets": [],
    "descriptive_metrics": {
      "by_target": [
        {
          "official_eval_rows": 10498,
          "official_ficr": 0.31910283571509096,
          "official_nmae": 0.1287766613495677,
          "official_one_minus_nmae": 0.8712233386504323,
          "official_score": 0.5951630871827617,
          "target": "kpx_group_1"
        },
        {
          "official_eval_rows": 10450,
          "official_ficr": 0.4162966150041639,
          "official_nmae": 0.12891092118299682,
          "official_one_minus_nmae": 0.8710890788170031,
          "official_score": 0.6436928469105835,
          "target": "kpx_group_2"
        },
        {
          "official_eval_rows": 6877,
          "official_ficr": 0.2832863394354483,
          "official_nmae": 0.1424131803588777,
          "official_one_minus_nmae": 0.8575868196411223,
          "official_score": 0.5704365795382853,
          "target": "kpx_group_3"
        }
      ],
      "official_eval_rows": 27825,
      "official_ficr": 0.34867628588025534,
      "official_nmae": 0.13219737496992204,
      "official_one_minus_nmae": 0.867802625030078,
      "official_score": 0.6082394554551667
    },
    "external_sources": {
      "kpx_group_1": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_2": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_3": [
        "ecmwf_det",
        "ecmwf_enfo",
        "ecmwf_thermo",
        "gefs",
        "kma_safe"
      ]
    },
    "family": "lightgbm",
    "feature_schema_hashes": {
      "kpx_group_1": "677f919152aa61757d3c950346530e9e9ed9b88d88a284827f6082a099fc05ad",
      "kpx_group_2": "a875e9ab5457d672a0a7d2f49308bfb40874798f80a3b644d6958c1e29332440",
      "kpx_group_3": "a413aef1fa496b90c7ec38707cd227e64189851024401606d69a311d572095c4"
    },
    "learning_rate": 0.035,
    "local_test_artifact_name": "test_predictions.parquet",
    "max_estimators": 1400,
    "objective": "regression_l1",
    "role": "P_ldaps_ext_lgb",
    "route_specific_metrics": [],
    "run_id": "gbdt_v7_ldaps_ext_lgb",
    "scope_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "state": "TRAINED",
    "submission_output_allowed": false,
    "target_scope": [
      "kpx_group_1",
      "kpx_group_2",
      "kpx_group_3"
    ],
    "target_status": {
      "kpx_group_1": "READY",
      "kpx_group_2": "READY",
      "kpx_group_3": "READY"
    },
    "training_metrics": [
      {
        "best_iteration": 169,
        "fold_id": "G12-F1",
        "mae_kwh": 2633.4674424586,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.3857114595,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1430878547
      },
      {
        "best_iteration": 167,
        "fold_id": "G12-F2",
        "mae_kwh": 2397.4966800173,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4229250085,
        "valid_rows": 4413,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1401269495
      },
      {
        "best_iteration": 171,
        "fold_id": "G12-F3",
        "mae_kwh": 2283.2934355623,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_1",
        "train_rows": 17421,
        "train_weight_normalization_mean": 1.4103211484,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1184550121
      },
      {
        "best_iteration": 202,
        "fold_id": "G12-F1",
        "mae_kwh": 2615.7127710612,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.4886626466,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1259049753
      },
      {
        "best_iteration": 260,
        "fold_id": "G12-F2",
        "mae_kwh": 2422.8642193403,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4961514031,
        "valid_rows": 4414,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1256926496
      },
      {
        "best_iteration": 257,
        "fold_id": "G12-F3",
        "mae_kwh": 2329.1603923188,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_2",
        "train_rows": 17422,
        "train_weight_normalization_mean": 1.471697516,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.11611547
      },
      {
        "best_iteration": 141,
        "fold_id": "G3-F1",
        "mae_kwh": 2312.8473179764,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 4343,
        "train_weight_normalization_mean": 1.2985893698,
        "valid_rows": 4416,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1518602215
      },
      {
        "best_iteration": 128,
        "fold_id": "G3-F2",
        "mae_kwh": 2548.5808450007,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 8759,
        "train_weight_normalization_mean": 1.2517626334,
        "valid_rows": 4368,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1500051719
      },
      {
        "best_iteration": 182,
        "fold_id": "G3-F3",
        "mae_kwh": 1739.8166654047,
        "run_id": "gbdt_v7_ldaps_ext_lgb",
        "target": "kpx_group_3",
        "train_rows": 13127,
        "train_weight_normalization_mean": 1.25056527,
        "valid_rows": 4410,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1213969203
      }
    ],
    "weight_policy": {
      "alpha": 2.25,
      "beta": 0.25,
      "kind": "mixed"
    }
  },
  {
    "anchor_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "artifact_paths": {
      "config": "reports/artifacts/gbdt_v7_ext_only_lgb/candidate_config.json",
      "lineage": "reports/artifacts/gbdt_v7_ext_only_lgb/feature_lineage.csv",
      "metrics": "reports/artifacts/gbdt_v7_ext_only_lgb/fold_metrics.csv",
      "models": "reports/artifacts/gbdt_v7_ext_only_lgb/models",
      "oof": "reports/artifacts/gbdt_v7_ext_only_lgb/oof_predictions.parquet",
      "test": "reports/artifacts/gbdt_v7_ext_only_lgb/test_predictions.parquet"
    },
    "blocked_targets": [],
    "descriptive_metrics": {
      "by_target": [
        {
          "official_eval_rows": 10498,
          "official_ficr": 0.30674569720006695,
          "official_nmae": 0.13561437515321909,
          "official_one_minus_nmae": 0.8643856248467809,
          "official_score": 0.5855656610234239,
          "target": "kpx_group_1"
        },
        {
          "official_eval_rows": 10450,
          "official_ficr": 0.38658155214709855,
          "official_nmae": 0.13491888619221723,
          "official_one_minus_nmae": 0.8650811138077827,
          "official_score": 0.6258313329774406,
          "target": "kpx_group_2"
        },
        {
          "official_eval_rows": 6877,
          "official_ficr": 0.27227711874344573,
          "official_nmae": 0.14739677707174284,
          "official_one_minus_nmae": 0.8526032229282572,
          "official_score": 0.5624401708358515,
          "target": "kpx_group_3"
        }
      ],
      "official_eval_rows": 27825,
      "official_ficr": 0.3298654574480202,
      "official_nmae": 0.13826521858003737,
      "official_one_minus_nmae": 0.8617347814199626,
      "official_score": 0.5958001194339915
    },
    "external_sources": {
      "kpx_group_1": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_2": [
        "gefs",
        "kma_safe"
      ],
      "kpx_group_3": [
        "ecmwf_det",
        "ecmwf_enfo",
        "ecmwf_thermo",
        "gefs",
        "kma_safe"
      ]
    },
    "family": "lightgbm",
    "feature_schema_hashes": {
      "kpx_group_1": "f88afa03f6af8b86812d3cc0d9bcc2f4efb04e2ab26756ee27e53ddedc23fe06",
      "kpx_group_2": "f88afa03f6af8b86812d3cc0d9bcc2f4efb04e2ab26756ee27e53ddedc23fe06",
      "kpx_group_3": "7a4bfe83fac8acf236b512185228f454883cae1b28ba6bddf7acaa5f0e52bbb4"
    },
    "learning_rate": 0.035,
    "local_test_artifact_name": "test_predictions.parquet",
    "max_estimators": 1400,
    "objective": "regression_l1",
    "role": "P_ext_only_lgb",
    "route_specific_metrics": [],
    "run_id": "gbdt_v7_ext_only_lgb",
    "scope_oof_key_fingerprint": "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100",
    "state": "TRAINED",
    "submission_output_allowed": false,
    "target_scope": [
      "kpx_group_1",
      "kpx_group_2",
      "kpx_group_3"
    ],
    "target_status": {
      "kpx_group_1": "READY",
      "kpx_group_2": "READY",
      "kpx_group_3": "READY"
    },
    "training_metrics": [
      {
        "best_iteration": 179,
        "fold_id": "G12-F1",
        "mae_kwh": 2757.421970618,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_1",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.3857114595,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1530613546
      },
      {
        "best_iteration": 140,
        "fold_id": "G12-F2",
        "mae_kwh": 2513.0508562581,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_1",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4229250085,
        "valid_rows": 4413,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.144238063
      },
      {
        "best_iteration": 131,
        "fold_id": "G12-F3",
        "mae_kwh": 2440.3750653861,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_1",
        "train_rows": 17421,
        "train_weight_normalization_mean": 1.4103211484,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1264076025
      },
      {
        "best_iteration": 117,
        "fold_id": "G12-F1",
        "mae_kwh": 2851.6412938603,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_2",
        "train_rows": 8664,
        "train_weight_normalization_mean": 1.4886626466,
        "valid_rows": 4344,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1370225939
      },
      {
        "best_iteration": 152,
        "fold_id": "G12-F2",
        "mae_kwh": 2568.4415672424,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_2",
        "train_rows": 13008,
        "train_weight_normalization_mean": 1.4961514031,
        "valid_rows": 4414,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1311454017
      },
      {
        "best_iteration": 203,
        "fold_id": "G12-F3",
        "mae_kwh": 2425.5929083092,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_2",
        "train_rows": 17422,
        "train_weight_normalization_mean": 1.471697516,
        "valid_rows": 8778,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1217748754
      },
      {
        "best_iteration": 122,
        "fold_id": "G3-F1",
        "mae_kwh": 2443.1500828656,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_3",
        "train_rows": 4343,
        "train_weight_normalization_mean": 1.2985893698,
        "valid_rows": 4416,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1604532611
      },
      {
        "best_iteration": 124,
        "fold_id": "G3-F2",
        "mae_kwh": 2540.422183422,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_3",
        "train_rows": 8759,
        "train_weight_normalization_mean": 1.2517626334,
        "valid_rows": 4368,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1562770513
      },
      {
        "best_iteration": 125,
        "fold_id": "G3-F3",
        "mae_kwh": 1819.1359467432,
        "run_id": "gbdt_v7_ext_only_lgb",
        "target": "kpx_group_3",
        "train_rows": 13127,
        "train_weight_normalization_mean": 1.25056527,
        "valid_rows": 4410,
        "weight_alpha": 2.25,
        "weight_beta": 0.25,
        "weight_kind": "mixed",
        "weighted_eval_mae_cf": 0.1244393428
      }
    ],
    "weight_policy": {
      "alpha": 2.25,
      "beta": 0.25,
      "kind": "mixed"
    }
  }
]
```

Feature lineage row 수: **8,781**

제출 상태: **BLOCKED**.
