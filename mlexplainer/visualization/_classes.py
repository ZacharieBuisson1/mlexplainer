"""Alignment between target classes and the outputs of the SHAP arrays.

The last axis of a multiclass SHAP array follows ``model.classes_``, which is
sorted, not the order of appearance of the labels in ``y`` (``y.unique()``).
Everything that pairs a class with its SHAP output goes through
:func:`iter_targets`.
"""

from collections.abc import Hashable, Iterator, Sequence

import numpy as np
from pandas import Series

# Class labels: a sequence, or the array of ``model.classes_`` / sorted_labels().
Labels = Sequence[Hashable] | np.ndarray


def sorted_labels(y: Series) -> np.ndarray:
    """Labels of ``y`` in the order of ``model.classes_`` (sorted).

    Falls back to the order of appearance when the labels cannot be sorted
    (mixed types).
    """
    labels = np.asarray(y.dropna().unique())
    try:
        return np.sort(labels)
    except TypeError:
        return labels


def iter_targets(
    y: Series,
    shap_values: np.ndarray,
    modalities: Labels | None = None,
) -> Iterator[tuple[Hashable, Series, np.ndarray]]:
    """Yield ``(label, y_binary, shap_2d)`` for each class, aligned on SHAP.

    Args:
        y (Series): Target labels.
        shap_values (np.ndarray): SHAP values ``(n_samples, n_features,
            n_classes)``, the last axis in the order of ``modalities``.
        modalities: Labels of the SHAP outputs, in order (``model.classes_``).
            Defaults to the sorted labels of ``y``.

    Yields:
        tuple: the label, the binary target ``(y == label)`` as 0/1 and the
        SHAP values of this class ``(n_samples, n_features)``.
    """
    if modalities is None:
        modalities = sorted_labels(y)
    if shap_values.shape[-1] != len(modalities):
        raise ValueError(
            f"{len(modalities)} classes for {shap_values.shape[-1]} SHAP outputs."
        )
    for k, label in enumerate(modalities):
        yield label, (y == label).astype(int), shap_values[:, :, k]
