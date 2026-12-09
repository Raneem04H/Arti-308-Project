"""Shared, leakage-safe feature-selection utilities for Member 4 (ARTI 308).

Used by 03_Feature_Selection.ipynb and 04_Final_Evaluation.ipynb.

Design rules
------------
* Features are ranked on the ORIGINAL (pre-encoding) columns, so that the
  recursive halving procedure V, V/2, V/4, ... operates on the same 32 (or 30)
  variables that Member 2 defined.
* Ranking is supervised, so it is implemented as a scikit-learn transformer.
  Placed first in a Pipeline, it is re-fitted on the training portion of every
  cross-validation fold and never sees the validation fold or the test set.
* Preprocessing mirrors Member 2's ``build_preprocessor`` exactly (median /
  most-frequent imputation, one-hot encoding with ``handle_unknown="ignore"``,
  standard scaling for KNN only).  The only change is that columns are chosen
  by dtype at fit time, so the same template works for any feature subset.
"""

import contextlib
import gc
import io
import json
from math import ceil
from pathlib import Path

__version__ = "1.4.0"

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

FAIL = 0  # positive class used for every failure-oriented metric


# ---------------------------------------------------------------------------
# Association measures
# ---------------------------------------------------------------------------
def point_biserial_abs(x, y):
    """|Pearson r| between a numerical feature and a binary target.

    For a dichotomous target Pearson's r equals the point-biserial
    correlation.  A constant feature has no association and scores 0.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))           # pairwise deletion of missing values
    x, y = x[keep], y[keep]
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    r = np.corrcoef(x, y)[0, 1]
    return float(min(abs(r), 1.0)) if np.isfinite(r) else 0.0


def cramers_v(x, y):
    """Cramer's V between a nominal feature and a binary target.

    V = sqrt(chi2 / (n * min(r - 1, c - 1))).  With a binary target the
    denominator is n, so V = sqrt(chi2 / n).  For a two-level feature V equals
    |phi|, i.e. the absolute Pearson correlation of the 0/1 dummy with the
    target, which makes it directly comparable with the point-biserial score.

    Zero-frequency safety: rows (categories) or columns (classes) with a zero
    marginal total are removed before chi-square is computed, so every expected
    frequency E_ij = (row_i total)(col_j total)/n is strictly positive.  Cells
    with E_ij = 0 are additionally masked, and a non-finite result returns 0.
    A table with fewer than two non-empty rows or columns carries no
    association and scores 0.  Missing values are dropped pairwise.
    """
    x = pd.Series(np.asarray(x, dtype=object))
    y = pd.Series(np.asarray(y))
    keep = x.notna().to_numpy() & y.notna().to_numpy()
    table = pd.crosstab(x[keep].astype(str).to_numpy(), y[keep].to_numpy()).to_numpy(float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]   # drop empty categories/classes
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    n = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        cells = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0)
    chi2 = cells.sum()
    k = min(table.shape) - 1
    v = np.sqrt(chi2 / (n * k))
    return float(min(v, 1.0)) if np.isfinite(v) else 0.0


def cramers_v_bias_corrected(x, y):
    """Bias-corrected Cramer's V (Bergsma, 2013), used for a sensitivity analysis only.

    Under independence, E[chi2] is approximately (r - 1)(c - 1), so uncorrected V
    is biased upward by an amount that grows with the number of categories r.
    The correction subtracts this expectation:
        phi2_c = max(0, chi2/n - (r - 1)(c - 1)/(n - 1))
        r_c = r - (r - 1)^2/(n - 1),  c_c = c - (c - 1)^2/(n - 1)
        V_c = sqrt(phi2_c / min(r_c - 1, c_c - 1))
    """
    x = pd.Series(np.asarray(x, dtype=object))
    y = pd.Series(np.asarray(y))
    keep = x.notna().to_numpy() & y.notna().to_numpy()
    table = pd.crosstab(x[keep].astype(str).to_numpy(), y[keep].to_numpy()).to_numpy(float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    n = table.sum()
    if n < 3:
        return 0.0
    v = cramers_v(x[keep].to_numpy(), y[keep].to_numpy())
    r, c = table.shape
    phi2 = max(0.0, v ** 2 * min(r - 1, c - 1) - (r - 1) * (c - 1) / (n - 1))
    r_c, c_c = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    denom = min(r_c - 1, c_c - 1)
    if denom <= 0:
        return 0.0
    out = np.sqrt(phi2 / denom)
    return float(min(out, 1.0)) if np.isfinite(out) else 0.0


def association_scores(X, y, method="correlation", random_state=42):
    """Score every column of ``X`` against binary ``y`` (higher = stronger).

    method="correlation"  -> |point-biserial r| for numerical columns and
                             Cramer's V for categorical columns (both in [0, 1]).
                             PRIMARY method, used for every selection decision.
    method="correlation_bias_corrected" -> as above, with bias-corrected V
                             (sensitivity analysis only).
    method="mutual_info"  -> mutual information (nats); categorical columns are
                             ordinal-coded and flagged as discrete (sensitivity only).
    """
    X = pd.DataFrame(X)
    y = np.asarray(y)
    numeric = X.select_dtypes(include=np.number).columns
    if method in ("correlation", "correlation_bias_corrected"):
        nominal = cramers_v if method == "correlation" else cramers_v_bias_corrected
        scores = {
            col: point_biserial_abs(X[col], y) if col in numeric else nominal(X[col], y)
            for col in X.columns
        }
        return pd.Series(scores, name="score")
    if method == "mutual_info":
        categorical = [c for c in X.columns if c not in numeric]
        encoded = X.copy()
        if categorical:
            encoded[categorical] = OrdinalEncoder().fit_transform(X[categorical].astype(str))
        discrete = np.array([c in categorical for c in X.columns])
        mi = mutual_info_classif(encoded.to_numpy(float), y, discrete_features=discrete,
                                 random_state=random_state)
        return pd.Series(mi, index=X.columns, name="score")
    raise ValueError(f"Unknown method: {method}")


def rank_features(X, y, method="correlation", random_state=42):
    """Return a DataFrame of features sorted by descending association.

    Ties are broken alphabetically so that the ranking is fully deterministic.
    """
    scores = association_scores(X, y, method=method, random_state=random_state)
    ranking = (scores.rename_axis("Feature").reset_index()
               .sort_values(["score", "Feature"], ascending=[False, True], kind="mergesort")
               .reset_index(drop=True))
    ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1))
    ranking["Type"] = ["numerical" if pd.api.types.is_numeric_dtype(X[f]) else "categorical"
                       for f in ranking["Feature"]]
    return ranking


# ---------------------------------------------------------------------------
# Recursive halving
# ---------------------------------------------------------------------------
def halving_sizes(n_features):
    """V, ceil(V/2), ceil(V/4), ... down to 1.

    Rounding rule: when a subset size is odd, the next size is rounded UP
    (e.g. 15 -> 8), so that no step removes more than half of the features
    and the sequence always terminates at exactly one feature.
    """
    sizes = [int(n_features)]
    while sizes[-1] > 1:
        sizes.append(ceil(sizes[-1] / 2))
    return sizes


class TopKAssociationSelector(BaseEstimator, TransformerMixin):
    """Keep the ``k`` original columns most associated with the target.

    Fitted inside each training fold; ``k=None`` keeps every column.
    """

    def __init__(self, k=None, method="correlation", random_state=42):
        self.k = k
        self.method = method
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.ranking_ = rank_features(X, y, method=self.method, random_state=self.random_state)
        k = len(X.columns) if self.k is None else int(self.k)
        if not 1 <= k <= len(X.columns):
            raise ValueError(f"k must be between 1 and {len(X.columns)}, got {k}")
        chosen = set(self.ranking_["Feature"].iloc[:k])
        # Keep the original column order (not rank order).  With k = V this makes the
        # pipeline identical to Member 3's, including tree tie-breaking and the
        # Random Forest's per-split feature sampling.
        self.selected_features_ = [c for c in X.columns if c in chosen]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_samples_fit_ = len(X)          # audit trail: rows the ranking was computed on
        self.fit_index_ = pd.Index(X.index)   # which rows (used by the leakage checks)
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


# ---------------------------------------------------------------------------
# Preprocessing and pipelines
# ---------------------------------------------------------------------------
def build_dynamic_preprocessor(scale_numeric=True):
    """Member 2's preprocessing with dtype-based column selection."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ], remainder="drop")


def build_selection_pipeline(model_name, estimator, k=None, method="correlation"):
    """select -> preprocess -> classify.  Scaling is applied for KNN only."""
    return Pipeline([
        ("select", TopKAssociationSelector(k=k, method=method)),
        ("prep", build_dynamic_preprocessor(scale_numeric=(model_name == "KNN"))),
        ("model", estimator),
    ])


# ---------------------------------------------------------------------------
# Test-set isolation
# ---------------------------------------------------------------------------
SCENARIO_KEYS = ("with_G1_G2", "without_G1_G2")


def _run_member2_notebook(path):
    """Execute Member 2's preprocessing notebook, unchanged, in a private namespace."""
    import matplotlib.pyplot as plt
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    namespace = {"display": lambda *args, **kwargs: None}
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None      # Member 2's exploratory plots are not rendered here
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
    finally:
        plt.show = original_show
        plt.close("all")
    return namespace


def load_training_partition(path="Data_Preprocessing.ipynb"):
    """Return ONLY the training partition from Member 2's handover.

    Member 2's notebook builds the full dataset and both partitions.  It is run
    in a private namespace; independent copies of the training features and
    labels, the test ROW NUMBERS (no features, no labels) and a few dataset-level
    counts (reported in Member 2's Section 5.1 and used for verification only)
    are kept, and the private namespace is then cleared and released.  No test
    feature value or test label is returned.
    """
    ns = _run_member2_notebook(path)
    h, df = ns["handover"], ns["df"]
    summary = {
        "Records": int(len(df)),
        "Source columns": int(df.shape[1] - 1),                 # minus the derived Pass_Fail
        "Missing values": int(df.drop(columns="Pass_Fail").isna().sum().sum()),
        "Duplicate rows": int(df.drop(columns="Pass_Fail").duplicated().sum()),
        "Fail (G3 < 10)": int((df["G3"] < 10).sum()),
        "Pass (G3 >= 10)": int((df["G3"] >= 10).sum()),
        "Target matches G3 rule": bool((df["Pass_Fail"] == (df["G3"] >= 10).astype(int)).all()),
    }
    out = {
        "X_train": {k: h[k]["X_train"].copy(deep=True) for k in SCENARIO_KEYS},
        "y_train": h["y_train"].copy(deep=True),
        "train_indices": np.array(h["train_indices"], copy=True),
        "test_indices": np.array(h["test_indices"], copy=True),   # row numbers only
        "dataset_summary": summary,
    }
    ns.clear()
    del ns, h, df
    gc.collect()
    return out


def load_test_partition(path, training):
    """Re-run Member 2's notebook and return the test partition (final evaluation only).

    Before anything is returned, the regenerated training partition and split
    indices are asserted to be identical to those used for every modelling
    decision, which proves that the evaluated test rows are the reserved ones.
    """
    ns = _run_member2_notebook(path)
    h = ns["handover"]
    for k in SCENARIO_KEYS:
        assert h[k]["X_train"].equals(training["X_train"][k]), f"training partition changed ({k})"
    assert h["y_train"].equals(training["y_train"]), "training labels changed"
    assert np.array_equal(h["train_indices"], training["train_indices"])
    assert np.array_equal(h["test_indices"], training["test_indices"])
    out = {"X_test": {k: h[k]["X_test"].copy(deep=True) for k in SCENARIO_KEYS},
           "y_test": h["y_test"].copy(deep=True)}
    ns.clear()
    del ns, h
    gc.collect()
    return out


DATASET_COLUMNS = frozenset(
    ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
     "reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
     "activities", "nursery", "higher", "internet", "romantic", "famrel", "freetime", "goout",
     "Dalc", "Walc", "health", "absences", "G1", "G2", "G3", "Pass_Fail"])


def find_test_rows(namespace, test_index, data_columns=DATASET_COLUMNS):
    """List objects in ``namespace`` that hold any test observation or label.

    A pandas object counts as student data when its rows are student records,
    i.e. a DataFrame with any dataset column, or a Series named after a dataset
    column (such as the target ``Pass_Fail``) or unnamed.  Such an object is
    flagged if its index contains any test row number.  Results tables (CV
    scores, rankings, configurations) have other columns and are not student
    data, so their 0..n row labels are not mistaken for test rows.  Containers
    (dicts, lists, tuples, up to four levels deep) are searched, and fitted
    selectors, pipelines and searches are checked through the rows the selector
    was fitted on.  An empty list means no test data is held in memory.
    """
    test_index = set(test_index)
    hits = []

    def is_student_data(obj):
        if isinstance(obj, pd.DataFrame):
            return bool(set(map(str, obj.columns)) & data_columns)
        return obj.name is None or str(obj.name) in data_columns

    def check(obj, name, depth):
        if depth > 4:
            return
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            if is_student_data(obj) and not test_index.isdisjoint(obj.index):
                hits.append(name)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                check(v, f"{name}[{k!r}]", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                check(v, f"{name}[{i}]", depth + 1)
        elif hasattr(obj, "best_estimator_"):
            check(obj.best_estimator_, f"{name}.best_estimator_", depth + 1)
        elif isinstance(obj, Pipeline):
            check(obj.steps[0][1], f"{name}.{obj.steps[0][0]}", depth + 1)
        elif isinstance(obj, TopKAssociationSelector) and hasattr(obj, "fit_index_"):
            if not test_index.isdisjoint(obj.fit_index_):
                hits.append(name)

    for key, value in list(namespace.items()):
        if key.startswith("_") or key in ("In", "Out"):
            continue
        check(value, key, 0)
    return hits
