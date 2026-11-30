"""Reusable helpers for the project "Disease Prediction Based on Symptoms Using Machine Learning".

This module is imported by the notebook ``L01_donnees_complete.ipynb``. The transformer class must
live in an importable module (not in the notebook itself) so that the pipeline saved with joblib
can be reloaded from any Python session.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


# --------------------------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------------------------
def normalize_symptom(value):
    """Return a canonical symptom name, or ``pd.NA`` for empty / missing values.

    Rules: strip surrounding whitespace, lower-case, replace any internal run of spaces and/or
    underscores by a single underscore (``"dischromic _patches"`` -> ``"dischromic_patches"``).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return pd.NA
    text = str(value).strip().lower()
    if text == "":
        return pd.NA
    text = re.sub(r"[\s_]+", "_", text)
    return text.strip("_")


def normalize_disease(value):
    """Strip surrounding whitespace and collapse repeated internal spaces in a disease label.

    The original spelling is otherwise kept (e.g. ``"Peptic ulcer diseae"``) so that labels remain
    traceable to the source file.
    """
    if value is None or value is pd.NA:
        return pd.NA
    return re.sub(r"\s+", " ", str(value)).strip()


# --------------------------------------------------------------------------------------------
# Multi-hot encoder usable inside a scikit-learn Pipeline
# --------------------------------------------------------------------------------------------
class SymptomBinarizer(BaseEstimator, TransformerMixin):
    """Multi-hot encoder for symptom lists spread over several ``Symptom_k`` columns.

    * ``fit`` learns the symptom vocabulary from the training data only (no leakage);
    * ``transform`` returns a 0/1 matrix with one column per known symptom; symptoms that were
      not seen during ``fit`` are ignored (and counted in ``n_unknown_``);
    * the column order of the input is irrelevant: a row is treated as a *set* of symptoms.

    Parameters
    ----------
    add_count : bool, default=False
        If True, append the number of recorded symptoms (``nb_symptoms``) as an extra column.
    """

    def __init__(self, add_count: bool = False):
        self.add_count = add_count

    @staticmethod
    def _row_sets(X):
        if isinstance(X, pd.DataFrame):
            values = X.to_numpy(dtype=object)
        else:
            values = np.asarray(X, dtype=object)
            if values.ndim == 1:  # a single list of symptoms
                values = values.reshape(1, -1)
        rows = []
        for row in values:
            symptoms = {normalize_symptom(v) for v in row}
            rows.append({s for s in symptoms if s is not pd.NA})
        return rows

    def fit(self, X, y=None):
        vocabulary = sorted(set().union(*self._row_sets(X)))
        if not vocabulary:
            raise ValueError("SymptomBinarizer.fit received no symptom at all.")
        self.vocabulary_ = vocabulary
        self.index_ = {s: i for i, s in enumerate(vocabulary)}
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") and len(X.shape) == 2 else None
        return self

    def transform(self, X):
        check_is_fitted(self, "vocabulary_")
        rows = self._row_sets(X)
        matrix = np.zeros((len(rows), len(self.vocabulary_)), dtype=np.int8)
        unknown = 0
        for i, symptoms in enumerate(rows):
            for s in symptoms:
                j = self.index_.get(s)
                if j is None:
                    unknown += 1
                else:
                    matrix[i, j] = 1
        self.n_unknown_ = unknown
        if self.add_count:
            matrix = np.hstack([matrix, matrix.sum(axis=1, keepdims=True).astype(np.int8)])
        return matrix

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vocabulary_")
        names = list(self.vocabulary_) + (["nb_symptoms"] if self.add_count else [])
        return np.asarray(names, dtype=object)


def symptoms_to_frame(symptoms, n_columns: int = 17) -> pd.DataFrame:
    """Turn a plain list of symptom names into a one-row DataFrame with ``Symptom_1..n`` columns."""
    symptoms = list(symptoms)
    if len(symptoms) > n_columns:
        raise ValueError(f"At most {n_columns} symptoms can be given, got {len(symptoms)}.")
    padded = symptoms + [np.nan] * (n_columns - len(symptoms))
    return pd.DataFrame([padded], columns=[f"Symptom_{k}" for k in range(1, n_columns + 1)])


# --------------------------------------------------------------------------------------------
# Class balancing applied ONLY to the data seen by fit() (i.e. the training fold)
# --------------------------------------------------------------------------------------------
from sklearn.base import ClassifierMixin, clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import has_fit_parameter

BALANCING_STRATEGIES = ("none", "class_weight", "random_undersampling", "random_oversampling", "smoten")


class BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Meta-estimator that rebalances the training data before fitting ``estimator``.

    Because the rebalancing happens inside ``fit``, it is applied to each training fold only;
    ``predict`` never resamples, so validation and test data are left untouched.

    Parameters
    ----------
    estimator : classifier
    strategy : {"none", "class_weight", "random_undersampling", "random_oversampling", "smoten"}
        * ``class_weight``: sample weights n / (K * n_k) computed from the training fold;
          requires ``estimator.fit`` to accept ``sample_weight``.
        * ``random_undersampling``: every class reduced to the smallest class size (no replacement).
        * ``random_oversampling``: every class increased to the largest class size by duplicating
          randomly chosen records of the same class.
        * ``smoten``: imbalanced-learn's SMOTEN (categorical SMOTE), optional dependency.
    random_state : int, default=0
    smoten_k_neighbors : int, default=2
        Capped at (smallest class size - 1) so that SMOTEN can run on tiny classes.
    """

    def __init__(self, estimator, strategy="none", random_state=0, smoten_k_neighbors=2):
        self.estimator = estimator
        self.strategy = strategy
        self.random_state = random_state
        self.smoten_k_neighbors = smoten_k_neighbors

    def _resample(self, X, y):
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        target = counts.max() if self.strategy == "random_oversampling" else counts.min()
        keep = []
        for cls in classes:
            members = np.flatnonzero(y == cls)
            if self.strategy == "random_oversampling":
                extra = rng.choice(members, target - members.size, replace=True)
                keep.append(np.concatenate([members, extra]))
            else:
                keep.append(rng.choice(members, target, replace=False))
        keep = np.concatenate(keep)
        return X[keep], y[keep]

    def fit(self, X, y):
        if self.strategy not in BALANCING_STRATEGIES:
            raise ValueError(f"Unknown strategy {self.strategy!r}; choose from {BALANCING_STRATEGIES}")
        X, y = np.asarray(X), np.asarray(y)
        fit_kwargs = {}
        if self.strategy in ("random_oversampling", "random_undersampling"):
            X, y = self._resample(X, y)
        elif self.strategy == "class_weight":
            if not has_fit_parameter(self.estimator, "sample_weight"):
                raise ValueError(f"{type(self.estimator).__name__} does not accept sample_weight")
            fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y)
        elif self.strategy == "smoten":
            try:
                from imblearn.over_sampling import SMOTEN
            except ImportError as error:
                raise ImportError("strategy='smoten' requires: pip install imbalanced-learn") from error
            k = int(min(self.smoten_k_neighbors, np.bincount(y).min() - 1))
            X, y = SMOTEN(k_neighbors=k, random_state=self.random_state).fit_resample(X, y)
        self.estimator_ = clone(self.estimator).fit(X, y, **fit_kwargs)
        self.classes_ = self.estimator_.classes_
        self.n_training_rows_ = int(len(y))
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(np.asarray(X))

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(np.asarray(X))

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.decision_function(np.asarray(X))
