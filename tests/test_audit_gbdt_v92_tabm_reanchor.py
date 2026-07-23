import numpy as np

from audit_gbdt_v92_tabm_reanchor import (
    apply_tabm_reanchor,
    compose_v92_g1,
)


def test_compose_v92_g1_uses_basic75_c6_25_with_cat_slot_weight() -> None:
    v3 = np.array([10.0, 90.0])
    incumbent = np.array([20.0, 80.0])
    basic = np.array([30.0, 70.0])
    c6 = np.array([40.0, 60.0])

    anchor, basic_restore, cat_c6_slot = compose_v92_g1(
        v3, incumbent, basic, c6, 100.0
    )

    np.testing.assert_allclose(basic_restore, [17.0, 83.0])
    np.testing.assert_allclose(cat_c6_slot, [24.0, 76.0])
    np.testing.assert_allclose(anchor, [18.75, 81.25])


def test_tabm_correction_is_reanchored_on_v92_and_bounded() -> None:
    anchor = np.array([10.0, 50.0, 95.0])
    tabm = np.array([100.0, 40.0, 0.0])

    prediction, delta, raw = apply_tabm_reanchor(
        anchor, tabm, 100.0, blend_lambda=0.30, cap_ratio=0.08
    )

    np.testing.assert_allclose(delta, [2.4, -2.4, -2.4])
    np.testing.assert_allclose(raw, [12.4, 47.6, 92.6])
    np.testing.assert_allclose(prediction, raw)


def test_tabm_is_capacity_clipped_before_reanchored_delta() -> None:
    prediction, delta, _ = apply_tabm_reanchor(
        np.array([99.0]), np.array([1_000.0]), 100.0, 0.30, 0.08
    )

    np.testing.assert_allclose(delta, [0.3])
    np.testing.assert_allclose(prediction, [99.3])
