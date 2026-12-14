"""
Test logistic-regression coefficient utilities.

Place this file in tests/ and run from the repository root:
    python -m pytest -q tests/test_coefficients.py
"""
from importlib import import_module
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


import gwoet
from gwoet import (
    make_logistic_coefficient_dict,
    plot_logistic_coefficients,
    plot_logistic_feature_coefficients,
)


# Access private helpers in the actual implementation module.
s = import_module(make_logistic_coefficient_dict.__module__)


@pytest.fixture(autouse=True)
def _no_display(monkeypatch):
    """Draw off-screen and close every figure after each test."""
    matplotlib.use("Agg", force=True)
    monkeypatch.setattr(s.plt, "show", lambda: None)
    yield
    s.plt.close("all")


# ============================================================
# Module layout
# ============================================================

def test_public_functions_come_from_coefficients_module():
    functions = (
        make_logistic_coefficient_dict,
        plot_logistic_coefficients,
        plot_logistic_feature_coefficients,
    )
    for func in functions:
        assert func.__module__.endswith(".coefficients")


def test_removed_selection_api_is_absent():
    """Feature selection was removed together with selection.py."""
    for name in ("select_variables_l1_logistic", "L1LogisticSelector",
                 "_select_variables_l1_logistic"):
        assert not hasattr(gwoet, name)
        assert not hasattr(s, name)
        assert name not in getattr(gwoet, "__all__", [])

    with pytest.raises(ImportError):
        import_module("gwoet.selection")


# ============================================================
# make_logistic_coefficient_dict
# ============================================================

def test_make_logistic_coefficient_dict():
    X = pd.DataFrame({
        "num": [0.0, 1.0, 2.0],
        "cat": ["x", "y", "x"],
    })

    model = SimpleNamespace(
        coef_=np.array([[1.5, -0.2, 0.3]])
    )
    encoder = SimpleNamespace(
        categories_=[np.array(["x", "y"], dtype=object)]
    )
    cat_pipeline = SimpleNamespace(
        named_steps={"encoder": encoder}
    )
    prep = SimpleNamespace(
        named_transformers_={"cat": cat_pipeline}
    )

    coef = make_logistic_coefficient_dict(
        model,
        prep,
        X,
    )

    assert coef == {
        "numeric": {"num": 1.5},
        "categorical": {
            "cat": {
                "x": -0.2,
                "y": 0.3,
            }
        },
    }


def test_make_logistic_coefficient_dict_numeric_only():
    X = pd.DataFrame({
        "a": [0.0, 1.0],
        "b": [1, 2],
    })
    model = SimpleNamespace(
        coef_=np.array([[0.5, -0.25]])
    )
    prep = SimpleNamespace(
        named_transformers_={}
    )

    coef = make_logistic_coefficient_dict(
        model,
        prep,
        X,
    )

    assert coef == {
        "numeric": {
            "a": 0.5,
            "b": -0.25,
        },
        "categorical": {},
    }


def test_make_logistic_coefficient_dict_several_categorical_offsets():
    """Coefficients of consecutive categorical variables are split correctly."""
    X = pd.DataFrame({
        "n1": [0.0, 1.0],
        "c1": ["p", "q"],
        "n2": [2.0, 3.0],
        "c2": ["u", "v"],
    })
    # Order produced by the ColumnTransformer: numeric block, then categorical
    # block (c1: p, q; c2: u, v, w).
    model = SimpleNamespace(coef_=np.array([[1.0, 2.0, 0.1, 0.2, 0.3, 0.4, 0.5]]))
    encoder = SimpleNamespace(categories_=[
        np.array(["p", "q"], dtype=object),
        np.array(["u", "v", "w"], dtype=object),
    ])
    prep = SimpleNamespace(
        named_transformers_={"cat": SimpleNamespace(named_steps={"encoder": encoder})}
    )

    coef = make_logistic_coefficient_dict(model, prep, X)

    assert coef["numeric"] == {"n1": 1.0, "n2": 2.0}
    assert coef["categorical"] == {
        "c1": {"p": 0.1, "q": 0.2},
        "c2": {"u": 0.3, "v": 0.4, "w": 0.5},
    }


def test_make_logistic_coefficient_dict_with_fitted_pipeline():
    """End-to-end with a real ColumnTransformer, OneHotEncoder and L1 model."""
    rng = np.random.RandomState(0)
    n = 200
    X = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "c": pd.Categorical(rng.choice(list("abc"), n)),
    })
    y = (X["x1"] + (X["c"] == "a") + rng.normal(size=n) > 0).astype(int)

    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), selector(dtype_exclude=["object", "category"])),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), selector(dtype_include=["object", "category"])),
    ])
    Z = prep.fit_transform(X)
    model = LogisticRegression(solver="liblinear", C=1.0).fit(Z, y)

    coef = make_logistic_coefficient_dict(model, prep, X)

    flat = (
        list(coef["numeric"].values())
        + [v for cats in coef["categorical"].values() for v in cats.values()]
    )
    np.testing.assert_allclose(flat, model.coef_[0])
    assert list(coef["numeric"]) == ["x1", "x2"]
    assert list(coef["categorical"]["c"]) == ["a", "b", "c"]


def test_make_logistic_coefficient_dict_requires_dataframe():
    with pytest.raises(TypeError):
        make_logistic_coefficient_dict(
            SimpleNamespace(coef_=np.array([[1.0]])),
            SimpleNamespace(named_transformers_={}),
            np.zeros((2, 1)),
        )


# ============================================================
# plot_logistic_coefficients
# ============================================================

def test_plot_logistic_coefficients_dispatch(monkeypatch):
    coef = {
        "numeric": {
            "a": 1.0,
            "b": -0.5,
        },
        "categorical": {
            "cat": {
                "x": 0.2,
                "y": -0.3,
            },
        },
    }

    calls = []

    def fake_plot(*, coefficients, labels, ylabel=None, top_n=None, exclude_zero=True):
        calls.append({
            "coefficients": list(coefficients),
            "labels": list(labels),
            "ylabel": ylabel,
            "top_n": top_n,
            "exclude_zero": exclude_zero,
        })
        return pd.DataFrame({
            "label": labels,
            "coefficient": coefficients,
        })

    monkeypatch.setattr(s, "_plot_coefficient_bar", fake_plot)

    result = plot_logistic_coefficients(
        coef,
        variables=["a", "cat"],
        exclude_zero=False,
    )

    assert result is None
    assert calls == [
        {
            "coefficients": [1.0],
            "labels": ["a"],
            "ylabel": "Numeric features",
            "top_n": None,
            "exclude_zero": False,
        },
        {
            "coefficients": [0.2, -0.3],
            "labels": ["x", "y"],
            "ylabel": "cat",
            "top_n": None,
            "exclude_zero": False,
        },
    ]


def test_plot_logistic_coefficients_all_variables(monkeypatch):
    calls = []
    monkeypatch.setattr(
        s,
        "_plot_coefficient_bar",
        lambda **kwargs: calls.append(kwargs["ylabel"]),
    )

    plot_logistic_coefficients({
        "numeric": {"a": 1.0},
        "categorical": {"c1": {"x": 0.1}, "c2": {"y": 0.2}},
    })

    # One plot for all numeric variables, one per categorical variable.
    assert calls == ["Numeric features", "c1", "c2"]


def test_plot_logistic_coefficients_unknown_variables(monkeypatch):
    called = False

    def fake_plot(**kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(s, "_plot_coefficient_bar", fake_plot)

    result = plot_logistic_coefficients(
        {
            "numeric": {"a": 1.0},
            "categorical": {},
        },
        variables=["unknown"],
    )

    assert result is None
    assert called is False


def test_plot_logistic_coefficients_draws_figures():
    """Real drawing path: one figure per plot, no exception."""
    plot_logistic_coefficients({
        "numeric": {"a": 1.0, "b": -0.5},
        "categorical": {"cat": {"x": 0.2, "y": -0.3}},
    })

    assert len(s.plt.get_fignums()) == 2


@pytest.mark.parametrize(
    "coef,variables",
    [
        ([1.0], None),
        ({"numeric": {}}, "a"),
        ({"numeric": {}}, ("a",)),
    ],
)
def test_plot_logistic_coefficients_invalid_arguments(coef, variables):
    with pytest.raises(TypeError):
        plot_logistic_coefficients(coef, variables=variables)


# ============================================================
# plot_logistic_feature_coefficients / _plot_coefficient_bar
# ============================================================

def test_plot_logistic_feature_coefficients_order():
    result = plot_logistic_feature_coefficients(
        coefficients=[0.1, -1.2, 0.0, 0.5],
        feature_names=["a", "b", "c", "d"],
        top_n=2,
        exclude_zero=True,
    )

    assert list(result["feature"]) == ["b", "d"]
    np.testing.assert_allclose(
        result["coefficient"].to_numpy(),
        [-1.2, 0.5],
    )
    assert list(result.columns) == ["feature", "coefficient"]
    assert len(s.plt.get_fignums()) == 1


def test_plot_logistic_feature_coefficients_keep_zero():
    result = plot_logistic_feature_coefficients(
        coefficients=[0.1, 0.0, -0.4],
        feature_names=["a", "b", "c"],
        exclude_zero=False,
    )

    # Ordered by absolute value; the zero coefficient is kept last.
    assert list(result["feature"]) == ["c", "a", "b"]


def test_plot_logistic_feature_coefficients_all_zero_draws_nothing():
    result = plot_logistic_feature_coefficients(
        coefficients=[0.0, 0.0],
        feature_names=["a", "b"],
    )

    assert result.empty
    assert list(result.columns) == ["feature", "coefficient"]
    assert s.plt.get_fignums() == []


@pytest.mark.parametrize(
    "top_n",
    [0, -1, True, 1.5, "2"],
)
def test_invalid_plot_top_n(top_n):
    with pytest.raises((TypeError, ValueError)):
        plot_logistic_feature_coefficients(
            coefficients=[1.0, -0.5],
            feature_names=["a", "b"],
            top_n=top_n,
        )


def test_plot_feature_coefficient_length_mismatch():
    with pytest.raises(ValueError):
        plot_logistic_feature_coefficients(
            coefficients=[1.0],
            feature_names=["a", "b"],
        )


@pytest.mark.parametrize(
    "coefficients,feature_names",
    [
        ([[1.0, 2.0]], ["a", "b"]),
        ([1.0, 2.0], [["a", "b"]]),
    ],
)
def test_plot_feature_coefficients_must_be_one_dimensional(coefficients, feature_names):
    with pytest.raises(ValueError):
        plot_logistic_feature_coefficients(
            coefficients=coefficients,
            feature_names=feature_names,
        )


@pytest.mark.parametrize("exclude_zero", [1, "yes", None])
def test_invalid_exclude_zero(exclude_zero):
    with pytest.raises(TypeError):
        plot_logistic_feature_coefficients(
            coefficients=[1.0, -0.5],
            feature_names=["a", "b"],
            exclude_zero=exclude_zero,
        )
