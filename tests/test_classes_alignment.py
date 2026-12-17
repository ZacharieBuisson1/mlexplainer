"""Tests for the class / SHAP output alignment helpers (#47)."""

import numpy as np
import pandas as pd
import pytest

from mlexplainer.visualization._classes import iter_targets, sorted_labels


def test_sorted_labels_sorts_like_model_classes():
    y = pd.Series([1, 2, 0, 2, None])

    np.testing.assert_array_equal(sorted_labels(y), [0, 1, 2])
    np.testing.assert_array_equal(
        sorted_labels(pd.Series(["mid", "high", "low"])), ["high", "low", "mid"]
    )


def test_sorted_labels_unsortable_keeps_order_of_appearance():
    y = pd.Series(["b", 1, "a"], dtype=object)

    assert list(sorted_labels(y)) == ["b", 1, "a"]


def test_iter_targets_pairs_each_class_with_its_output():
    y = pd.Series(["z", "x", "y", "x"])
    shap_values = np.arange(4 * 2 * 3, dtype=float).reshape(4, 2, 3)

    triples = list(iter_targets(y, shap_values))

    assert [label for label, _, _ in triples] == ["x", "y", "z"]
    for k, (label, y_binary, shap_2d) in enumerate(triples):
        np.testing.assert_array_equal(y_binary, (y == label).astype(int))
        np.testing.assert_array_equal(shap_2d, shap_values[:, :, k])


def test_iter_targets_explicit_modalities_and_mismatch():
    y = pd.Series([0, 1, 1])
    shap_values = np.zeros((3, 1, 2))

    labels = [label for label, _, _ in iter_targets(y, shap_values, [1, 0])]
    assert labels == [1, 0]
    with pytest.raises(ValueError, match="3 classes for 2 SHAP outputs"):
        list(iter_targets(y, shap_values, [0, 1, 2]))
