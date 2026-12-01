import numpy as np
import pytest

from scripts.evaluate_label_uncertainty import disagreement_vs_uncertainty, label_agreement, restrict_to_common_valid


def test_restrict_to_common_valid_masks_either_invalid():
    hand = np.array([[[1, 0, -1, 1]]])
    alt = np.array([[[1, -1, 0, 0]]])
    h, a = restrict_to_common_valid(hand, alt)
    np.testing.assert_array_equal(h, [[[1, -1, -1, 1]]])
    np.testing.assert_array_equal(a, [[[1, -1, -1, 0]]])


def test_label_agreement_hand_computed():
    hand = np.array([[[1, 1, 0, 0]]])
    alt = np.array([[[1, 0, 0, 0]]])
    r = label_agreement(hand, alt)
    assert r["pixel_agreement"] == pytest.approx(0.75)
    assert r["f1_radar_vs_hand"] == pytest.approx(2 / 3)
    assert r["cohens_kappa"] == pytest.approx(0.5)


def test_entropy_detects_disagreement_when_model_is_unsure_there():
    hand = np.zeros((1, 20, 20), dtype=np.int64)
    alt = hand.copy()
    alt[0, :5] = 1  # labels disagree on the first 5 rows
    probs = np.full((1, 2, 20, 20), 0.02)
    probs[0, 1, :5] = 0.5  # model is uncertain exactly there
    probs[0, 0] = 1 - probs[0, 1]
    r = disagreement_vs_uncertainty(probs, hand, alt)
    assert r["auroc_entropy_detects_disagreement"] == pytest.approx(1.0)
    assert r["mean_entropy_where_labels_disagree"] > r["mean_entropy_where_labels_agree"]
