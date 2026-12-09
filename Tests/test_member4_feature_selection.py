"""Unit tests for member4_feature_selection.py.

Run from the repository folder:  python test_member4_feature_selection.py
(No extra dependencies; uses SciPy's reference implementations.)
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.stats.contingency import association

from member4_feature_selection import (TopKAssociationSelector, cramers_v, cramers_v_bias_corrected,
                                       find_test_rows, halving_sizes, point_biserial_abs, rank_features)

warnings.simplefilter("error")          # any RuntimeWarning (e.g. 0/0) fails a test


def test_cramers_v_matches_scipy():
    rng = np.random.default_rng(0)
    for levels in (2, 3, 5):
        x = rng.choice(list("abcde"[:levels]), 300)
        y = rng.integers(0, 2, 300)
        ref = association(pd.crosstab(x, y).to_numpy(), method="cramer", correction=False)
        assert np.isclose(cramers_v(x, y), ref)


def test_cramers_v_equals_abs_phi_for_binary_feature():
    rng = np.random.default_rng(1)
    x = rng.choice(["no", "yes"], 200)
    y = rng.integers(0, 2, 200)
    phi = abs(pearsonr((x == "yes").astype(float), y).statistic)
    assert np.isclose(cramers_v(x, y), phi)


def test_cramers_v_zero_frequency_and_degenerate_cases():
    cases = {
        "constant feature": (list("aaaa"), [0, 1, 0, 1]),
        "single-class target": (list("abab"), [1, 1, 1, 1]),
        "category present in one class only": (list("aabbc"), [0, 0, 1, 1, 1]),
        "missing values": (["a", "b", np.nan, "a", None], [0, 1, 0, 1, 1]),
        "unused categorical level": (pd.Categorical(list("abab"), categories=list("abz")), [0, 1, 0, 1]),
        "all missing": ([np.nan, np.nan], [0, 1]),
        "empty": ([], []),
    }
    for name, (x, y) in cases.items():
        v = cramers_v(x, y)
        assert np.isfinite(v) and 0.0 <= v <= 1.0, (name, v)
    assert cramers_v(list("aaaa"), [0, 1, 0, 1]) == 0.0
    assert cramers_v(list("abab"), [1, 1, 1, 1]) == 0.0


def test_point_biserial():
    rng = np.random.default_rng(2)
    x = rng.normal(size=100)
    y = rng.integers(0, 2, 100)
    assert np.isclose(point_biserial_abs(x, y), abs(pearsonr(x, y).statistic))
    assert point_biserial_abs([3, 3, 3], [0, 1, 0]) == 0.0
    assert np.isfinite(point_biserial_abs([1, np.nan, 3, 4], [0, 1, 0, 1]))


def test_halving_sizes():
    assert halving_sizes(32) == [32, 16, 8, 4, 2, 1]
    assert halving_sizes(30) == [30, 15, 8, 4, 2, 1]
    assert halving_sizes(1) == [1]


def test_selector_uses_only_fit_data_and_is_deterministic():
    X = pd.DataFrame({"a": [0, 0, 1, 1, 0, 1], "b": [1, 0, 1, 0, 1, 0], "c": list("xxyyxy")})
    y = np.array([0, 0, 1, 1, 0, 1])
    s1 = TopKAssociationSelector(k=2).fit(X, y)
    s2 = TopKAssociationSelector(k=2).fit(X, y)
    assert s1.selected_features_ == s2.selected_features_
    # Refitting on different rows must give a ranking based on those rows only.
    s3 = TopKAssociationSelector(k=1).fit(X.iloc[:4], y[:4])
    expected = rank_features(X.iloc[:4], y[:4])["Feature"].iloc[0]
    assert s3.selected_features_ == [expected]


def test_selector_audit_attributes():
    X = pd.DataFrame({"a": [0, 1, 0, 1, 1], "c": list("xyxyy")}, index=[10, 11, 12, 13, 14])
    y = np.array([0, 1, 0, 1, 1])
    s = TopKAssociationSelector(k=1).fit(X.iloc[1:], y[1:])
    assert s.n_samples_fit_ == 4
    assert list(s.fit_index_) == [11, 12, 13, 14]


def test_bias_corrected_cramers_v():
    rng = np.random.default_rng(3)
    vals, vals_c = [], []
    for _ in range(200):                       # independence: correction removes most of the bias
        x = rng.choice(list("abcde"), 400)
        y = rng.integers(0, 2, 400)
        vals.append(cramers_v(x, y)); vals_c.append(cramers_v_bias_corrected(x, y))
    assert np.mean(vals_c) < 0.5 * np.mean(vals)
    assert all(0 <= c <= v + 1e-12 for v, c in zip(vals, vals_c))
    assert cramers_v_bias_corrected(list("aaaa"), [0, 1, 0, 1]) == 0.0


def test_find_test_rows():
    test = [5, 6]
    X_tr = pd.DataFrame({"age": [15, 16], "school": ["GP", "MS"]}, index=[0, 1])
    X_leak = pd.DataFrame({"age": [17]}, index=[5])
    y_leak = pd.Series([0], index=[6], name="Pass_Fail")
    results = pd.DataFrame({"Model": ["KNN"] * 8, "Failure F1": [0.5] * 8})   # 0..7 row labels
    assert find_test_rows({"X": X_tr, "results": results}, test) == []
    assert find_test_rows({"d": {"a": X_leak}}, test) == ["d['a']"]
    assert find_test_rows({"y": y_leak}, test) == ["y"]
    sel = TopKAssociationSelector(k=1).fit(pd.DataFrame({"age": [1, 2, 3]}, index=[4, 5, 7]), [0, 1, 0])
    assert find_test_rows({"sel": sel}, test) == ["sel"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"{len(tests)} tests passed")
