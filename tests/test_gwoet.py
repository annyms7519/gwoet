"""
Test Graphical WoE Transformer through the actual GWoET package.

Place this file in tests/ and run from the repository root:
    python -m pytest -q tests/test_gwoet.py

Public functions and the class are imported from gwoet.
Internal helpers are accessed through the actual implementation module.
"""
from importlib import import_module
import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from gwoet import (
    GraphicalWoETransformer,
    GraphicalWoETransformerCV,
    graphical_woe_transformer,
    transform_dataset,
)

# Access private helpers in the actual implementation module.
g = import_module(graphical_woe_transformer.__module__)


@pytest.fixture
def dense_pcor():
    rng = np.random.RandomState(13)
    mat = rng.uniform(-0.7, 0.7, (10, 10))
    mat = np.triu(mat, 1)
    mat += mat.T
    np.fill_diagonal(mat, 1.0)
    return mat


def _count_edges(mat):
    i, j = np.triu_indices(len(mat), k=1)
    return int(np.count_nonzero(np.abs(mat[i, j]) >= g.ZERO_TOL))


def test_removed_target_degree_and_l1_api_are_absent():
    """GWoET no longer exposes target-degree or logistic-selection controls."""
    removed_helpers = (
        "_normalize_target_degree",
        "_select_edges_by_target_degree",
        "_select_edges_by_target_degrees",
        "_make_edge_stage_dict",
        "_normalize_target_degree_weight",
        "_make_stage_penalty_map",
        "_make_l1_penalty_weights",
        "_select_variables_l1_logistic",
        "make_logistic_coefficient_dict",
        "plot_logistic_coefficients",
        "plot_logistic_feature_coefficients",
        "LogisticRegression",
    )
    for name in removed_helpers:
        assert not hasattr(g, name)

    assert not hasattr(g, "TARGET_DEGREE")

    public_params = inspect.signature(graphical_woe_transformer).parameters
    class_params = inspect.signature(GraphicalWoETransformer).parameters

    for name in ("target_degree", "target_degree_weight", "l1_selection", "l1_Cs"):
        assert name not in public_params
        assert name not in class_params

    assert "pruning_ratio" in public_params
    assert "pruning_ratio" in class_params


@pytest.mark.parametrize(
    "ratio,expected_count",
    [
        (0.0, 45),
        (0.1, 41),   # floor(45 * 0.1) = 4 removed
        (0.2, 36),   # floor(45 * 0.2) = 9 removed
        (0.5, 23),   # floor(45 * 0.5) = 22 removed
        (0.99, 1),   # floor(45 * 0.99) = 44 removed
        (1.0, 0),    # floor(45 * 1.0) = 45 removed: no interactions
    ],
)
def test_pruning_ratio_edge_count(dense_pcor, ratio, expected_count):
    pruned = g._prune_edges_by_ratio(dense_pcor, ratio)

    assert _count_edges(pruned) == expected_count
    np.testing.assert_allclose(pruned, pruned.T)
    np.testing.assert_array_equal(np.diag(pruned), np.ones(10))


def test_pruning_ratio_removes_weakest_edges():
    mat = np.eye(4)
    values = {
        (0, 1): 0.10,
        (0, 2): -0.20,
        (0, 3): 0.30,
        (1, 2): -0.40,
        (1, 3): 0.50,
        (2, 3): -0.60,
    }
    for (i, j), value in values.items():
        mat[i, j] = mat[j, i] = value

    # Six edges; ratio=1/3 removes floor(6/3)=2 weakest edges.
    pruned = g._prune_edges_by_ratio(mat, 1 / 3)

    assert pruned[0, 1] == 0.0
    assert pruned[0, 2] == 0.0
    assert pruned[0, 3] == pytest.approx(0.30)
    assert pruned[1, 2] == pytest.approx(-0.40)
    assert pruned[1, 3] == pytest.approx(0.50)
    assert pruned[2, 3] == pytest.approx(-0.60)


def test_pruning_ratio_zero_returns_equal_copy(dense_pcor):
    pruned = g._prune_edges_by_ratio(dense_pcor, 0.0)

    np.testing.assert_array_equal(pruned, dense_pcor)
    assert pruned is not dense_pcor


def test_pruning_ratio_one_removes_every_edge(dense_pcor):
    original = dense_pcor.copy()
    pruned = g._prune_edges_by_ratio(dense_pcor, 1.0)

    np.testing.assert_array_equal(pruned, np.eye(10))
    # The input matrix is not modified in place.
    np.testing.assert_array_equal(dense_pcor, original)
    assert pruned is not dense_pcor


def test_pruning_ratio_one_on_empty_graph():
    pruned = g._prune_edges_by_ratio(np.eye(4), 1.0)

    np.testing.assert_array_equal(pruned, np.eye(4))


def test_pruning_ignores_tiny_edges():
    mat = np.eye(3)
    mat[0, 1] = mat[1, 0] = 0.6
    mat[0, 2] = mat[2, 0] = 1e-10

    # Only the 0.6 edge is a pruning candidate. floor(1 * 0.5) = 0.
    pruned = g._prune_edges_by_ratio(mat, 0.5)

    assert pruned[0, 1] == pytest.approx(0.6)
    assert pruned[0, 2] == pytest.approx(1e-10)
    assert pruned[1, 2] == 0.0


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.0000001,
        1.1,
        True,
        np.bool_(True),
        np.nan,
        np.inf,
        [],
        [0.2],
        (0.2,),
        np.array([0.2]),
        "bad",
    ],
)
def test_invalid_pruning_ratio_for_helper(value):
    with pytest.raises((TypeError, ValueError)):
        g._prune_edges_by_ratio(np.eye(3), value)


def test_single_variable_pruning():
    result = g._calc_partial_correlations(
        np.eye(1),
        50,
        gamma=0.5,
        ebic_threshold=False,
        verbose=False,
    )
    pruned = g._prune_edges_by_ratio(result, 0.9)

    np.testing.assert_array_equal(pruned, np.eye(1))


def test_gamma_and_threshold_are_forwarded_to_ebic(dense_pcor, monkeypatch):
    calls = []

    def estimate(mat, n_samples, **kwargs):
        calls.append((mat, n_samples, kwargs))
        return dense_pcor

    monkeypatch.setattr(g, "_calc_partial_correlations_ebic", estimate)

    result = g._calc_partial_correlations(
        np.eye(10),
        250,
        gamma=1.25,
        ebic_threshold=True,
        verbose=False,
    )

    assert len(calls) == 1
    _, n_samples, kwargs = calls[0]
    assert n_samples == 250
    assert kwargs["gamma"] == pytest.approx(1.25)
    assert kwargs["ebic_threshold"] is True
    assert kwargs["verbose"] is False
    np.testing.assert_array_equal(result, dense_pcor)


@pytest.mark.parametrize(
    "gamma",
    [-1, True, np.bool_(True), np.nan, np.inf, "0.5", [0.5]],
)
def test_invalid_gamma(gamma):
    with pytest.raises((TypeError, ValueError)):
        g._calc_partial_correlations(
            np.eye(2),
            50,
            gamma=gamma,
            ebic_threshold=False,
            verbose=False,
        )


def test_actual_ebic():
    mat = np.array([
        [1.0, 0.6, 0.2],
        [0.6, 1.0, 0.3],
        [0.2, 0.3, 1.0],
    ])

    result = g._calc_partial_correlations(
        mat,
        250,
        gamma=0.5,
        ebic_threshold=False,
        verbose=False,
    )
    direct = g._calc_partial_correlations_ebic(
        mat,
        250,
        gamma=0.5,
        ebic_threshold=False,
        verbose=False,
    )

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, result.T)
    np.testing.assert_array_equal(np.diag(result), np.ones(3))
    np.testing.assert_allclose(result, direct)


@pytest.mark.parametrize("cross_fitting", [False, True])
@pytest.mark.parametrize("ebic_threshold", [False, True])
@pytest.mark.parametrize("pruning_ratio", [0.0, 0.2, 1.0])
def test_pipeline_wiring(cross_fitting, ebic_threshold, pruning_ratio):
    rng = np.random.RandomState(31)
    X = pd.DataFrame(
        rng.binomial(1, 0.5, (120, 5)),
        columns=list("abcde"),
        index=np.arange(120) * 3 + 7,
    )
    y = ((X["a"] + X["b"] + rng.binomial(1, 0.3, len(X))) >= 2).astype(int)
    X["category"] = np.where(X["c"], "yes", "no")
    X.loc[X.index[0], "category"] = None

    tfm = GraphicalWoETransformer(
        gamma=0.75,
        ebic_threshold=ebic_threshold,
        pruning_ratio=pruning_ratio,
        cross_fitting=cross_fitting,
        random_state=13,
    )

    fitted = tfm.fit_transform(X, y)
    assert fitted.index.equals(X.index)
    assert list(fitted) == list(tfm.get_feature_names_out())

    model = tfm.get_transformer()
    assert model["pcor"].index.equals(model["pcor"].columns)
    assert set(model) == {"disc", "pcor", "numeric", "nodes", "edges"}
    assert all(
        set(pair) <= set(model["nodes"])
        for pair in model["edges"].values()
    )
    if pruning_ratio == 1.0:
        assert model["edges"] == {}
        assert list(fitted) == model["nodes"]
        assert not any("*" in name for name in fitted.columns)

    cloned = clone(tfm)
    assert cloned.structure_method == tfm.structure_method
    assert cloned.gamma == tfm.gamma
    assert cloned.ebic_threshold == tfm.ebic_threshold
    assert cloned.pruning_ratio == tfm.pruning_ratio

    graph = tfm.gen_graph_data()
    assert set(graph.nodes) == set(model["nodes"])
    assert len(graph.edges) == len(model["edges"])
    for pair in model["edges"].values():
        np.testing.assert_allclose(
            graph.edges[tuple(pair)]["weight"],
            model["pcor"].loc[pair[0], pair[1]],
        )


def test_no_features_fallback(monkeypatch):
    X = pd.DataFrame({"a": [0, 1, 0, 1]}, index=[10, 20, 30, 40])

    def zero_woe(X, y, weight, **kwargs):
        return {
            "woe_table": pd.DataFrame(0.0, index=X.index, columns=X.columns),
            "y_bool": pd.Series([False, True, False, True], index=X.index),
        }

    monkeypatch.setattr(g, "_calculate_training_woe", zero_woe)

    model = graphical_woe_transformer(
        X,
        [0, 1, 0, 1],
        pruning_ratio=0.5,
    )

    assert set(model) == {"disc", "pcor", "numeric", "nodes", "edges"}
    assert model["edges"] == {}
    assert model["pcor"].index.equals(X.columns)
    assert transform_dataset(model, X).index.equals(X.index)


def test_not_fitted():
    tfm = GraphicalWoETransformer()
    methods = (
        lambda: tfm.transform(pd.DataFrame({"a": [1]})),
        tfm.get_transformer,
        tfm.get_pcor,
        tfm.gen_graph_data,
        tfm.draw,
        tfm.get_feature_names_out,
    )
    for method in methods:
        with pytest.raises(NotFittedError):
            method()


def test_category_interaction_missing_and_index():
    a = pd.Series(["x", None, "y"], index=[9, 4, 1])
    b = pd.Series(["a", "b", None], index=a.index)
    interaction = g._make_categorical_interaction(a, b)

    assert interaction.index.equals(a.index)
    assert interaction.iloc[0] == "x*a"
    assert interaction.iloc[1:].isna().all()


def test_endpoint_retention_after_iv_pruning(monkeypatch):
    X = pd.DataFrame({
        "a": [0, 1, 0, 1],
        "b": [1, 0, 0, 1],
        "c": [0, 1, 1, 0],
    })
    pcor = np.eye(3)
    pcor[0, 1] = pcor[1, 0] = 0.5

    def initial_woe(X, y, weight, **kwargs):
        y_bool = pd.Series(
            np.asarray(y) == np.unique(y)[-1],
            index=X.index,
        )
        values = np.tile(
            np.where(y_bool, 1.0, -1.0)[:, None],
            (1, len(X.columns)),
        )
        return {
            "woe_table": pd.DataFrame(values, index=X.index, columns=X.columns),
            "y_bool": y_bool,
        }

    monkeypatch.setattr(g, "_calculate_training_woe", initial_woe)
    monkeypatch.setattr(g, "_calc_partial_correlations", lambda *a, **k: pcor)
    monkeypatch.setattr(
        g,
        "_filter_variables_with_woe",
        lambda *args, **kwargs: ["a*b"],
    )

    model = graphical_woe_transformer(
        X,
        [0, 1, 0, 1],
        structure_method="cosine",
        pruning_ratio=0.0,
    )

    assert model["nodes"] == ["a", "b"]
    assert model["edges"] == {"a*b": ["a", "b"]}
    np.testing.assert_array_equal(model["pcor"], pcor)


def test_discretized_transform_and_input_names():
    tfm = GraphicalWoETransformer(
        numeric=False,
        pruning_ratio=0.0,
    )
    X = pd.DataFrame(
        {"a": [0, 1] * 10, "b": [1, 0] * 10},
        index=np.arange(20) + 42,
    )

    out = tfm.fit_transform(X, [0, 1] * 10)

    assert out.index.equals(X.index)
    np.testing.assert_array_equal(
        tfm.get_feature_names_out(X.columns),
        list(out),
    )
    with pytest.raises(ValueError):
        tfm.get_feature_names_out(["other"])


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.0000001,
        1.5,
        True,
        np.bool_(True),
        np.nan,
        np.inf,
        "0.2",
        [0.2],
    ],
)
def test_invalid_public_pruning_ratio(value):
    X = pd.DataFrame({"a": [0, 1, 0, 1]})

    with pytest.raises((TypeError, ValueError)):
        graphical_woe_transformer(
            X,
            [0, 1, 0, 1],
            pruning_ratio=value,
        )

    with pytest.raises((TypeError, ValueError)):
        GraphicalWoETransformer(
            pruning_ratio=value,
        ).fit(
            X,
            [0, 1, 0, 1],
        )


@pytest.fixture
def graph_wiring(monkeypatch, dense_pcor):
    X = pd.DataFrame(
        np.arange(400).reshape(40, 10) % 3,
        columns=[f"v{i}" for i in range(10)],
    )
    y = np.array([0, 1] * 20)

    def training_woe(X, y, weight, **kwargs):
        y_bool = pd.Series(
            np.asarray(y) == np.unique(y)[-1],
            index=X.index,
        )
        rng = np.random.RandomState(13)
        values = np.tile(
            np.where(y_bool, 1.0, -1.0)[:, None],
            (1, len(X.columns)),
        )
        values += rng.normal(
            0, 0.1, size=values.shape
        )
        return {
            "woe_table": pd.DataFrame(values, index=X.index, columns=X.columns),
            "y_bool": y_bool,
        }

    monkeypatch.setattr(g, "_calculate_training_woe", training_woe)

    calls = []

    def estimate(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return dense_pcor.copy()

    monkeypatch.setattr(g, "_calc_partial_correlations_ebic", estimate)

    return X, y, dense_pcor.copy(), calls


@pytest.mark.parametrize(
    "ratio,count",
    [
        (0.0, 45),
        (0.1, 41),
        (0.2, 36),
        (0.5, 23),
    ],
)
def test_full_ebic_survives_percentage_and_iv_pruning(
    monkeypatch,
    graph_wiring,
    ratio,
    count,
):
    X, y, expected, calls = graph_wiring
    seen = []

    def selection(X, y, nodes, edges, *args, **kwargs):
        seen.append(edges.copy())
        return ["v0"] + list(edges)[:1]

    monkeypatch.setattr(g, "_filter_variables_with_woe", selection)

    model = graphical_woe_transformer(
        X,
        y,
        pruning_ratio=ratio,
        gamma=0.5,
    )

    assert len(calls) == 1
    assert len(seen[0]) == count
    assert len(model["edges"]) == min(1, count)
    assert len(model["nodes"]) < len(X.columns)

    # The stored pcor remains the full EBIC estimate before percentage pruning.
    np.testing.assert_array_equal(model["pcor"], expected)
    assert list(model["pcor"]) == list(X)

    graph = g.gen_graph_data(model)
    assert len(graph.edges) == min(1, count)


def test_pruning_ratio_one_keeps_all_nodes_without_iv_loss(
    monkeypatch,
    graph_wiring,
):
    X, y, expected, calls = graph_wiring
    seen = []

    def selection(X, y, nodes, edges, *args, **kwargs):
        seen.append(edges.copy())
        return list(nodes) + list(edges)

    monkeypatch.setattr(g, "_filter_variables_with_woe", selection)

    model = graphical_woe_transformer(X, y, pruning_ratio=1.0, gamma=0.5)

    # The Graphical Lasso is skipped for ratio 1.0.
    assert len(calls) == 0
    # No interaction candidate reaches the IV filter.
    assert seen == [{}]
    assert model["edges"] == {}
    assert model["nodes"] == list(X)
    # The graph is not estimated: pcor is the identity matrix.
    np.testing.assert_array_equal(model["pcor"], np.eye(len(X.columns)))
    assert list(model["pcor"]) == list(X)

    out = transform_dataset(model, X)
    assert list(out) == list(X)
    assert out.index.equals(X.index)


def test_pruning_ratio_one_applies_iv_filter_to_main_effects(
    monkeypatch,
    graph_wiring,
):
    """ratio=1.0 equals a main-effects-only GWoET: IV still prunes nodes."""
    X, y, expected, _ = graph_wiring
    monkeypatch.setattr(
        g,
        "_filter_variables_with_woe",
        lambda X, y, nodes, edges, *a, **k: ["v0", "v3"],
    )

    model = graphical_woe_transformer(X, y, pruning_ratio=1.0, gamma=0.5)

    assert model["edges"] == {}
    assert model["nodes"] == ["v0", "v3"]
    np.testing.assert_array_equal(model["pcor"], np.eye(len(X.columns)))
    assert list(transform_dataset(model, X)) == ["v0", "v3"]


def test_pruning_ratio_one_post_iv_fallback(monkeypatch, graph_wiring):
    X, y, expected, _ = graph_wiring
    monkeypatch.setattr(
        g,
        "_filter_variables_with_woe",
        lambda *a, **k: [],
    )

    model = graphical_woe_transformer(X, y, pruning_ratio=1.0, gamma=0.5)

    assert model["nodes"] == list(X)
    assert model["edges"] == {}
    np.testing.assert_array_equal(model["pcor"], np.eye(len(X.columns)))


def test_class_pruning_ratio_one_matches_function(monkeypatch, graph_wiring):
    X, y, _, _ = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)

    kwargs = dict(gamma=0.5, pruning_ratio=1.0, random_state=13)
    tfm = GraphicalWoETransformer(**kwargs).fit(X, y)
    direct = graphical_woe_transformer(X, y, **kwargs)

    assert tfm.get_transformer()["edges"] == direct["edges"] == {}
    assert tfm.get_transformer()["nodes"] == direct["nodes"]
    assert list(tfm.get_feature_names_out()) == direct["nodes"]
    assert len(tfm.gen_graph_data().edges) == 0


@pytest.mark.parametrize("ebic_threshold", [False, True])
def test_threshold_and_pruning_ratio_coexist(
    monkeypatch,
    graph_wiring,
    ebic_threshold,
):
    X, y, expected, calls = graph_wiring
    seen = []

    def selection(X, y, nodes, edges, *args, **kwargs):
        seen.append(edges.copy())
        return list(nodes) + list(edges)

    monkeypatch.setattr(g, "_filter_variables_with_woe", selection)

    model = graphical_woe_transformer(
        X,
        y,
        gamma=1.25,
        ebic_threshold=ebic_threshold,
        pruning_ratio=0.2,
    )

    assert len(calls) == 1
    assert calls[0]["kwargs"]["gamma"] == pytest.approx(1.25)
    assert calls[0]["kwargs"]["ebic_threshold"] is ebic_threshold

    # The mocked EBIC matrix has 45 nonzero edges; 20% pruning removes 9.
    assert len(seen[0]) == 36
    assert len(model["edges"]) == 36
    np.testing.assert_array_equal(model["pcor"], expected)


def test_post_iv_fallback_keeps_full_ebic(monkeypatch, graph_wiring):
    X, y, expected, calls = graph_wiring
    monkeypatch.setattr(
        g,
        "_filter_variables_with_woe",
        lambda *a, **k: [],
    )

    model = graphical_woe_transformer(
        X,
        y,
        pruning_ratio=0.5,
        gamma=0.75,
    )

    assert model["nodes"] == list(X)
    assert model["edges"] == {}
    assert set(model) == {"disc", "pcor", "numeric", "nodes", "edges"}
    np.testing.assert_array_equal(model["pcor"], expected)
    assert len(calls) == 1
    assert calls[0]["kwargs"]["gamma"] == pytest.approx(0.75)


def test_defaults_use_full_ebic_without_percentage_pruning(
    monkeypatch,
    graph_wiring,
):
    X, y, expected, calls = graph_wiring

    assert g.PRUNING_RATIO == pytest.approx(0.0)
    assert graphical_woe_transformer.__kwdefaults__["pruning_ratio"] == pytest.approx(
        g.PRUNING_RATIO
    )
    assert graphical_woe_transformer.__kwdefaults__["gamma"] == g.GAMMA
    assert (
        graphical_woe_transformer.__kwdefaults__["ebic_threshold"]
        is g.EBIC_THRESHOLD
    )

    tfm = GraphicalWoETransformer()
    assert tfm.structure_method == g.STRUCTURE_METHOD
    assert tfm.gamma == g.GAMMA
    assert tfm.ebic_threshold is g.EBIC_THRESHOLD
    assert tfm.pruning_ratio == pytest.approx(g.PRUNING_RATIO)

    tfm.fit(X, y)

    assert len(calls) == 1
    assert calls[0]["kwargs"]["gamma"] == pytest.approx(g.GAMMA)
    assert calls[0]["kwargs"]["ebic_threshold"] is g.EBIC_THRESHOLD
    np.testing.assert_array_equal(tfm.get_pcor(), expected)
    assert set(tfm.get_transformer()) == {
        "disc",
        "pcor",
        "numeric",
        "nodes",
        "edges",
    }


def test_five_key_model_can_be_used_directly():
    X = pd.DataFrame(
        {
            "a": [0, 1] * 10,
            "b": [1, 0] * 10,
        },
        index=np.arange(20) + 4,
    )
    y = np.array([0, 1] * 10)

    model = graphical_woe_transformer(
        X,
        y,
        gamma=0.5,
        ebic_threshold=False,
        pruning_ratio=0.0,
        cross_fitting=False,
        random_state=13,
    )

    assert set(model) == {"disc", "pcor", "numeric", "nodes", "edges"}
    assert g.is_graphical_woe_transformer(model)

    transformed = transform_dataset(
        model,
        X,
    )

    assert list(transformed) == model["nodes"] + list(model["edges"])
    assert transformed.index.equals(X.index)


def test_within_class_matches_manual_unweighted_residual_correlation():
    rng = np.random.default_rng(24)
    y = np.repeat([0, 1], 30)
    z = rng.normal(size=(60, 3)) + y[:, None] * np.array([3, -2, 0.5])
    original = z.copy()
    mat, valid = g._gen_within_class_similarity_matrix(pd.DataFrame(z), y)
    a = z.copy()
    for k in [0, 1]:
        a[y == k] -= a[y == k].mean(axis=0)
    np.testing.assert_allclose(mat, np.corrcoef(a, rowvar=False), atol=1e-12)
    np.testing.assert_array_equal(valid, np.ones(3, dtype=bool))
    np.testing.assert_array_equal(z, original)


def test_weighted_within_class_means_and_correlations():
    z = np.array([
        [1, 2], [2, 3], [0, 4],
        [4, 3], [5, 1], [7, 0],
    ], dtype=float)
    y = np.array(['a', 'a', 'a', 'b', 'b', 'b'])
    w = np.array([1, 2, 4, 1, 3, 2], dtype=float)
    mat, valid = g._gen_within_class_similarity_matrix(pd.DataFrame(z), y, w)
    a = z.copy()
    for k in ['a', 'b']:
        sel = y == k
        a[sel] -= np.average(z[sel], axis=0, weights=w[sel])
    m = a.T @ (w[:, None] * a)
    expected = m / np.sqrt(np.outer(np.diag(m), np.diag(m)))
    np.testing.assert_allclose(mat, expected, atol=1e-12)
    assert valid.all()


def test_class_mean_shift_does_not_change_within_class_structure():
    rng = np.random.default_rng(11)
    y = np.repeat([0, 1], 25)
    z = rng.normal(size=(50, 3))
    z_shift = z + (y[:, None] == 1) * np.array([10.0, -7.0, 8.0])
    m1, v1 = g._gen_within_class_similarity_matrix(pd.DataFrame(z), y)
    m2, v2 = g._gen_within_class_similarity_matrix(pd.DataFrame(z_shift), y)
    np.testing.assert_allclose(m1, m2, atol=1e-12)
    np.testing.assert_array_equal(v1, v2)
    assert not np.allclose(
        g._gen_cosine_similarity_matrix(pd.DataFrame(z)),
        g._gen_cosine_similarity_matrix(pd.DataFrame(z_shift)),
    )


def test_identifies_zero_within_class_variance_without_discarding_other_columns():
    y = np.array([0, 0, 0, 1, 1, 1])
    z = pd.DataFrame({
        'perfect_main_effect': [-1, -1, -1, 1, 1, 1],
        'x': [1, 3, 5, 1, 2, 4],
        'other_constant': [3, 3, 3, 3, 3, 3],
    })
    m, valid = g._gen_within_class_similarity_matrix(z, y)
    np.testing.assert_array_equal(valid, [False, True, False])
    np.testing.assert_allclose(m, [[1.0]])


def test_no_estimable_features_returns_empty_matrix_and_mask():
    y = np.array([0, 0, 1, 1])
    z = pd.DataFrame({'a': [0, 0, 1, 1], 'b': [3, 3, -2, -2]})
    m, valid = g._gen_within_class_similarity_matrix(z, y)
    assert m.shape == (0, 0)
    assert not valid.any()


def test_invalid_weights():
    y = np.array([0, 0, 1, 1])
    z = pd.DataFrame({'a': [1, 2, 1, 2]})
    with pytest.raises(ValueError, match='positive total weight'):
        g._gen_within_class_similarity_matrix(z, y, np.zeros(4))
    with pytest.raises(ValueError, match='Each class'):
        g._gen_within_class_similarity_matrix(z, y, np.array([0, 0, 1, 1]))


def test_old_cosine_method_unchanged_and_main_effect_remains(monkeypatch):
    n = 12
    y = np.repeat([0, 1], n // 2)
    X = pd.DataFrame({
        'a': np.array([-1] * 6 + [1] * 6, dtype=float),
        'b': np.arange(n, dtype=float) % 4,
        'c': np.arange(n, dtype=float) % 5,
    })
    z = X.copy()
    monkeypatch.setattr(g, 'make_sample_weight', lambda w, n: np.ones(n), raising=False)
    monkeypatch.setattr(g, 'generate_disc', lambda *args, **kwargs: {}, raising=False)
    monkeypatch.setattr(g, 'apply_disc', lambda *args, **kwargs: X, raising=False)
    monkeypatch.setattr(g, '_calculate_training_woe', lambda *args, **kwargs: {'woe_table': z})
    monkeypatch.setattr(g, '_filter_variables_with_woe', lambda _Xd, _y, nodes, _edges, **kwargs: nodes)

    observed = []
    def fake_estimator(m, *_args, **_kwargs):
        observed.append(m.copy())
        return np.eye(len(m))
    monkeypatch.setattr(g, '_calc_partial_correlations', fake_estimator)

    m_cos = g.graphical_woe_transformer(X, y, structure_method='cosine')
    np.testing.assert_allclose(observed[-1], g._gen_cosine_similarity_matrix(z))
    assert m_cos['nodes'] == ['a', 'b', 'c']

    m_cls = g.graphical_woe_transformer(X, y, structure_method='within_class')
    expected, valid = g._gen_within_class_similarity_matrix(z, y)
    np.testing.assert_allclose(observed[-1], expected)
    assert not valid[0]
    assert m_cls['nodes'] == ['a', 'b', 'c']
    assert m_cls['pcor'].loc['a', 'a'] == 1
    np.testing.assert_allclose(m_cls['pcor'].loc['a', ['b','c']].values, 0)

    est = g.GraphicalWoETransformer()
    assert est.structure_method == g.STRUCTURE_METHOD
    assert est.get_params()['structure_method'] == g.STRUCTURE_METHOD
    other = 'cosine' if g.STRUCTURE_METHOD == 'within_class' else 'within_class'
    est.set_params(structure_method=other)
    est.fit(X, y)
    assert est.get_pcor().shape == (3, 3)


def test_all_class_constant_variables_can_remain_main_effects(monkeypatch):
    y = np.array([0, 0, 1, 1])
    X = pd.DataFrame({'a': [-1, -1, 1, 1], 'b': [1, 1, -1, -1]})
    monkeypatch.setattr(g, 'make_sample_weight', lambda w, n: np.ones(n), raising=False)
    monkeypatch.setattr(g, 'generate_disc', lambda *args, **kwargs: {}, raising=False)
    monkeypatch.setattr(g, 'apply_disc', lambda *args, **kwargs: X, raising=False)
    monkeypatch.setattr(g, '_calculate_training_woe', lambda *args, **kwargs: {'woe_table': X})
    monkeypatch.setattr(g, '_filter_variables_with_woe', lambda _Xd, _y, nodes, _edges, **kwargs: nodes)
    result = g.graphical_woe_transformer(X, y, structure_method='within_class')
    assert result['edges'] == {}
    assert result['nodes'] == ['a', 'b']
    np.testing.assert_allclose(result['pcor'], np.eye(2))


def test_structure_method_default_is_valid():
    assert g.STRUCTURE_METHOD in ("within_class", "cosine")
    assert (
        graphical_woe_transformer.__kwdefaults__["structure_method"]
        == g.STRUCTURE_METHOD
    )


@pytest.mark.parametrize("value", ["bad", None, 1])
def test_invalid_structure_method(value):
    X = pd.DataFrame({"a": [0, 1, 0, 1]})
    with pytest.raises((TypeError, ValueError)):
        graphical_woe_transformer(X, [0, 1, 0, 1], structure_method=value)


# ============================================================
# Two-stage fit: _fit_structure() + _build_transformer()
# ============================================================

def _keep_all(X, y, nodes, edges, *args, **kwargs):
    """IV filter that keeps every node and every candidate edge."""
    return list(nodes) + list(edges)


def test_structure_is_fitted_once_and_reused_for_all_ratios(
    monkeypatch,
    graph_wiring,
):
    X, y, expected, calls = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)

    structure = g._fit_structure(
        X,
        y,
        np.ones(len(X)),
        discretizer="bic",
        cross_fitting=True,
        n_splits=5,
        shuffle=True,
        structure_method=g.STRUCTURE_METHOD,
        gamma=0.5,
        ebic_threshold=False,
        numeric=True,
        random_state=13,
    )
    assert len(calls) == 1

    counts = {
        ratio: len(g._build_transformer(structure, ratio)["edges"])
        for ratio in (0.0, 0.1, 0.2, 0.5, 1.0)
    }

    # Building transformers for several ratios does not refit the graph.
    assert len(calls) == 1
    assert counts == {0.0: 45, 0.1: 41, 0.2: 36, 0.5: 23, 1.0: 0}


@pytest.mark.parametrize("ratio", [0.0, 0.2, 0.5, 1.0])
def test_two_stage_fit_equals_single_call(monkeypatch, graph_wiring, ratio):
    X, y, _, _ = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)

    kwargs = dict(
        discretizer="bic",
        cross_fitting=True,
        n_splits=5,
        shuffle=True,
        structure_method=g.STRUCTURE_METHOD,
        gamma=0.5,
        ebic_threshold=False,
        numeric=True,
        random_state=13,
    )
    single = graphical_woe_transformer(X, y, pruning_ratio=ratio, **kwargs)
    two_stage = g._build_transformer(
        g._fit_structure(X, y, np.ones(len(X)), estimate_graph=ratio < 1.0, **kwargs),
        ratio,
    )

    assert single["nodes"] == two_stage["nodes"]
    assert single["edges"] == two_stage["edges"]
    np.testing.assert_array_equal(single["pcor"], two_stage["pcor"])


def test_build_transformer_returns_fallback_unchanged():
    fallback = {"disc": {}, "pcor": pd.DataFrame(), "numeric": True,
                "nodes": ["a"], "edges": {}}
    assert g._build_transformer({"fallback": fallback}, 0.5) is fallback


@pytest.mark.parametrize("value", [-0.1, 1.1, True, np.nan, "0.2"])
def test_build_transformer_rejects_invalid_ratio(monkeypatch, graph_wiring, value):
    X, y, _, _ = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)
    structure = g._fit_structure(
        X, y, np.ones(len(X)),
        discretizer="bic", cross_fitting=False, n_splits=5, shuffle=True,
        structure_method=g.STRUCTURE_METHOD, gamma=0.5, ebic_threshold=False,
        numeric=True, random_state=13,
    )
    with pytest.raises((TypeError, ValueError)):
        g._build_transformer(structure, value)


# ============================================================
# GraphicalWoETransformerCV: parameters and validation
# ============================================================

CV_PARAMS = {
    "estimator", "pruning_ratios", "cv", "scoring", "selection", "tolerance",
    "discretizer", "cross_fitting", "n_splits", "shuffle", "structure_method",
    "gamma", "ebic_threshold", "min_iv", "numeric", "random_state", "verbose",
}


def test_cv_params_and_clone():
    est = GraphicalWoETransformerCV(
        estimator=DummyClassifier(),
        pruning_ratios=(0.0, 0.3),
        cv=3,
        selection="best",
        tolerance=0.01,
        gamma=1.0,
        random_state=7,
    )
    params = est.get_params(deep=False)

    assert set(params) == CV_PARAMS
    assert "pruning_ratio" not in params

    cloned = clone(est)
    for name in CV_PARAMS - {"estimator"}:
        assert cloned.get_params(deep=False)[name] == params[name]
    assert cloned.estimator is not est.estimator


def test_cv_defaults():
    est = GraphicalWoETransformerCV()

    assert est.selection == g.SELECTION == "paired"
    assert est.tolerance is None
    assert est.structure_method == g.STRUCTURE_METHOD
    assert est.gamma == g.GAMMA
    assert est.ebic_threshold is g.EBIC_THRESHOLD

    # A tuple, not a generator: the default must survive repeated fits.
    assert isinstance(g.PRUNING_RATIOS, tuple)
    assert est.pruning_ratios is g.PRUNING_RATIOS
    assert 0.0 in g.PRUNING_RATIOS
    # 1.0 (no interactions) is a default candidate.
    assert 1.0 in g.PRUNING_RATIOS
    assert all(0.0 <= r <= 1.0 for r in g.PRUNING_RATIOS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimator": None},
        {"selection": "1se"},
        {"selection": "bad"},
        {"structure_method": "bad"},
        {"tolerance": -0.01},
        {"tolerance": True},
        {"pruning_ratios": (0.0, 1.1)},
        {"pruning_ratios": (0.0, -0.1)},
    ],
)
def test_cv_invalid_arguments(kwargs):
    params = {"estimator": DummyClassifier(), "cv": 2}
    params.update(kwargs)
    X = pd.DataFrame({"a": [0, 1] * 10})
    with pytest.raises((TypeError, ValueError)):
        GraphicalWoETransformerCV(**params).fit(X, [0, 1] * 10)


def test_cv_requires_dataframe():
    with pytest.raises(TypeError):
        GraphicalWoETransformerCV(estimator=DummyClassifier(), cv=2).fit(
            np.zeros((20, 2)), [0, 1] * 10
        )


def test_cv_not_fitted():
    est = GraphicalWoETransformerCV(estimator=DummyClassifier())
    with pytest.raises(NotFittedError):
        est.transform(pd.DataFrame({"a": [1]}))
    assert not hasattr(est, "best_pruning_ratio_")
    assert not hasattr(est, "cv_results_")


# ============================================================
# GraphicalWoETransformerCV: selection rules
#
# The graph is mocked (45 edges for every fold), the IV filter keeps
# everything, and the scorer returns designed fold scores. The number of
# output columns identifies the ratio: 10 nodes + number of edges.
# ============================================================

N_NODES = 10
EDGES = {0.0: 45, 0.1: 41, 0.2: 36, 0.5: 23, 1.0: 0}
BASE = [0.80, 0.72, 0.88, 0.75, 0.83]


def _patch_scorer(monkeypatch, fold_scores):
    """fold_scores: {ratio: [score per inner fold]}."""
    by_edges = {EDGES[r]: list(v) for r, v in fold_scores.items()}
    seen = {}

    def fake_get_scorer(name):
        def scorer(estimator, Z, y):
            n_edges = Z.shape[1] - N_NODES
            k = seen.get(n_edges, 0)
            seen[n_edges] = k + 1
            return by_edges[n_edges][k]
        return scorer

    monkeypatch.setattr(g, "get_scorer", fake_get_scorer)


@pytest.fixture
def cv_wiring(monkeypatch, graph_wiring):
    X, y, _, calls = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)
    return X, y, calls


def _fit_cv(X, y, **kwargs):
    params = dict(
        estimator=DummyClassifier(),
        pruning_ratios=(0.0, 0.1, 0.2, 0.5),
        cv=5,
        random_state=13,
    )
    params.update(kwargs)
    return GraphicalWoETransformerCV(**params).fit(X, y)


# 0.1: identical to 0.0
# 0.2: small but consistent loss (mean -0.004, SE 0.00245)
# 0.5: larger loss (mean -0.020, SE 0.00316)
SCORES = {
    0.0: BASE,
    0.1: BASE,
    0.2: [b + d for b, d in zip(BASE, [-0.01, 0.0, -0.01, 0.0, 0.0])],
    0.5: [b + d for b, d in zip(BASE, [-0.02, -0.02, -0.01, -0.02, -0.03])],
}


@pytest.mark.parametrize(
    "tolerance,expected",
    [
        (None, 0.1),   # paired one-SE rule: 0.2 and 0.5 are out
        (0.005, 0.2),  # fixed tolerance admits 0.2 only
        (0.03, 0.5),   # wide tolerance admits every ratio
    ],
)
def test_cv_paired_selection(monkeypatch, cv_wiring, tolerance, expected):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    est = _fit_cv(X, y, selection="paired", tolerance=tolerance)

    assert est.best_pruning_ratio_ == pytest.approx(expected)
    assert isinstance(est.best_pruning_ratio_, float)
    # Refit on all data uses the selected ratio.
    assert len(est.get_transformer()["edges"]) == EDGES[expected]


def test_cv_paired_statistics(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    res = _fit_cv(X, y, selection="paired").cv_results_.set_index("pruning_ratio")

    assert res.loc[0.0, "mean_diff"] == pytest.approx(0.0)
    assert res.loc[0.0, "se_diff"] == pytest.approx(0.0)
    assert res.loc[0.2, "mean_diff"] == pytest.approx(-0.004)
    assert res.loc[0.2, "se_diff"] == pytest.approx(
        np.std([-0.01, 0, -0.01, 0, 0], ddof=1) / np.sqrt(5)
    )
    assert res.loc[0.0, "mean_score"] == pytest.approx(np.mean(BASE))
    assert res.loc[0.0, "se_score"] == pytest.approx(
        np.std(BASE, ddof=1) / np.sqrt(5)
    )
    np.testing.assert_allclose(res["tolerance"], res["se_diff"])
    assert list(res["within_tolerance"]) == [True, True, False, False]
    assert list(res["mean_n_interactions"]) == [45, 41, 36, 23]
    for k in range(5):
        assert res.loc[0.0, f"split{k}_score"] == pytest.approx(BASE[k])


def test_cv_paired_does_not_assume_monotonic_scores(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    scores = dict(SCORES)
    # 0.5 recovers: noisy, zero mean loss -> within the paired SE.
    scores[0.5] = [b + d for b, d in zip(BASE, [0.01, -0.01, 0.01, -0.01, 0.0])]
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, selection="paired")

    assert est.best_pruning_ratio_ == pytest.approx(0.5)
    flags = est.cv_results_.set_index("pruning_ratio")["within_tolerance"]
    assert not flags.loc[0.2]
    assert flags.loc[0.5]


def test_cv_best_selection_and_ties(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    est = _fit_cv(X, y, selection="best")

    # 0.0 and 0.1 tie for the highest mean; the larger (sparser) ratio wins.
    assert est.best_pruning_ratio_ == pytest.approx(0.1)
    assert "within_tolerance" not in est.cv_results_
    assert "tolerance" not in est.cv_results_


def test_cv_best_selects_highest_mean(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    scores = dict(SCORES)
    scores[0.2] = [b + 0.01 for b in BASE]
    _patch_scorer(monkeypatch, scores)

    assert _fit_cv(X, y, selection="best").best_pruning_ratio_ == pytest.approx(0.2)


RATIOS_WITH_ONE = (0.0, 0.1, 0.2, 0.5, 1.0)


def test_cv_best_can_select_no_interactions(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    scores = dict(SCORES)
    scores[1.0] = [b + 0.01 for b in BASE]
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, pruning_ratios=RATIOS_WITH_ONE, selection="best")

    assert est.best_pruning_ratio_ == pytest.approx(1.0)
    assert est.get_transformer()["edges"] == {}
    assert len(est.transform(X).columns) == N_NODES
    res = est.cv_results_.set_index("pruning_ratio")
    assert res.loc[1.0, "mean_n_interactions"] == 0


def test_cv_paired_selects_no_interactions_on_tie(monkeypatch, cv_wiring):
    """With no loss, the sparsest candidate (no interactions) is chosen."""
    X, y, _ = cv_wiring
    scores = dict(SCORES)
    scores[1.0] = BASE
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, pruning_ratios=RATIOS_WITH_ONE, selection="paired")

    assert est.best_pruning_ratio_ == pytest.approx(1.0)
    assert est.get_transformer()["edges"] == {}
    flags = est.cv_results_.set_index("pruning_ratio")["within_tolerance"]
    assert flags.loc[1.0]


def test_cv_paired_rejects_no_interactions_when_they_help(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    scores = dict(SCORES)
    scores[1.0] = [b + d for b, d in zip(BASE, [-0.03, -0.02, -0.03, -0.02, -0.03])]
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, pruning_ratios=RATIOS_WITH_ONE, selection="paired")

    assert est.best_pruning_ratio_ == pytest.approx(0.1)
    flags = est.cv_results_.set_index("pruning_ratio")["within_tolerance"]
    assert not flags.loc[1.0]


def test_cv_results_list_ratio_one(monkeypatch, cv_wiring):
    X, y, calls = cv_wiring
    scores = dict(SCORES)
    scores[1.0] = BASE
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, pruning_ratios=RATIOS_WITH_ONE)

    assert list(est.cv_results_["pruning_ratio"]) == list(RATIOS_WITH_ONE)
    assert list(est.cv_results_["mean_n_interactions"]) == [45, 41, 36, 23, 0]
    # Adding 1.0 does not add graph fits. 1.0 is selected (tie, sparsest),
    # so the refit skips the Graphical Lasso: 5 inner folds + 0.
    assert est.best_pruning_ratio_ == pytest.approx(1.0)
    assert len(calls) == 5


def test_cv_zero_ratio_is_added(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    est = _fit_cv(X, y, pruning_ratios=(0.5, 0.2, 0.2))

    # Sorted, de-duplicated, and 0.0 added as the paired reference.
    assert list(est.cv_results_["pruning_ratio"]) == [0.0, 0.2, 0.5]


def test_cv_fits_graph_once_per_fold(monkeypatch, cv_wiring):
    X, y, calls = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    _fit_cv(X, y, cv=5)

    # 5 inner folds + 1 refit, independent of the number of ratios.
    assert len(calls) == 6


def test_cv_accepts_splitter_and_records_folds(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)

    est = _fit_cv(X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1))
    split_cols = [c for c in est.cv_results_ if c.startswith("split")]

    assert split_cols == [f"split{k}_score" for k in range(5)]


def test_cv_does_not_fit_passed_estimator(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)
    estimator = DummyClassifier()

    _fit_cv(X, y, estimator=estimator)

    with pytest.raises(NotFittedError):
        check_is_fitted(estimator)


def test_cv_with_fallback_structure(monkeypatch):
    X = pd.DataFrame({"a": [0, 1] * 10, "b": [1, 0] * 10})
    y = [0, 1] * 10

    def zero_woe(X, y, weight, **kwargs):
        return {
            "woe_table": pd.DataFrame(0.0, index=X.index, columns=X.columns),
            "y_bool": pd.Series(np.asarray(y) == 1, index=X.index),
        }

    monkeypatch.setattr(g, "_calculate_training_woe", zero_woe)

    est = GraphicalWoETransformerCV(
        estimator=DummyClassifier(), pruning_ratios=(0.0, 0.5), cv=2,
        random_state=0,
    ).fit(X, y)

    assert est.get_transformer()["edges"] == {}
    assert list(est.transform(X)) == ["a", "b"]


# ============================================================
# GraphicalWoETransformerCV: end-to-end (real WoE and Graphical Lasso)
# ============================================================

@pytest.fixture
def numeric_data():
    rng = np.random.RandomState(3)
    latent = rng.normal(size=(300, 2))
    X = pd.DataFrame(
        np.c_[
            latent[:, [0]] + 0.5 * rng.normal(size=(300, 3)),
            latent[:, [1]] + 0.5 * rng.normal(size=(300, 3)),
        ],
        columns=[f"x{i}" for i in range(6)],
    )
    z = X.x0 + X.x3 + 1.5 * X.x0 * X.x3 + rng.normal(size=300)
    y = (z > 0).astype(int)
    return X, y


def _logit():
    # random_state is required: liblinear shuffles the data, so without a
    # seed the inner-CV scores (and thus the selection) are not reproducible.
    return LogisticRegression(penalty="l1", solver="liblinear", C=1.0,
                              random_state=0)


@pytest.mark.parametrize("selection", ["paired", "best"])
def test_cv_end_to_end(numeric_data, selection):
    X, y = numeric_data
    est = GraphicalWoETransformerCV(
        estimator=_logit(), pruning_ratios=(0.0, 0.3, 0.6, 1.0), cv=3,
        selection=selection, random_state=0,
    ).fit(X, y)

    assert est.best_pruning_ratio_ in (0.0, 0.3, 0.6, 1.0)
    assert list(est.cv_results_["pruning_ratio"]) == [0.0, 0.3, 0.6, 1.0]
    assert est.cv_results_["mean_score"].between(0.0, 1.0).all()
    out = est.transform(X)
    assert out.index.equals(X.index)
    assert list(out) == list(est.get_feature_names_out())


def test_fixed_transformer_ratio_one_end_to_end(numeric_data):
    """Real WoE and Graphical Lasso: the graph is estimated, but no
    interaction term is output."""
    X, y = numeric_data
    tfm = GraphicalWoETransformer(pruning_ratio=1.0, random_state=0)
    out = tfm.fit_transform(X, y)
    model = tfm.get_transformer()

    assert model["edges"] == {}
    assert list(out) == model["nodes"]
    assert not any("*" in name for name in out.columns)
    assert out.index.equals(X.index)
    # The graph is not estimated: pcor is an identity matrix over the
    # nonzero-norm variables.
    pcor = tfm.get_pcor()
    np.testing.assert_array_equal(pcor.to_numpy(), np.eye(len(pcor)))
    assert set(model["nodes"]) <= set(pcor.columns)

    # Same main effects as pruning every edge of an estimated graph.
    full = GraphicalWoETransformer(pruning_ratio=0.0, random_state=0).fit(X, y)
    assert set(model["nodes"]) <= set(full.get_transformer()["nodes"])


def test_cv_refit_matches_fixed_transformer(numeric_data):
    """The refit equals GraphicalWoETransformer with the selected ratio and
    the derived seed (used to reuse selected ratios with other models)."""
    X, y = numeric_data
    rs = 42
    est = GraphicalWoETransformerCV(
        estimator=_logit(), pruning_ratios=(0.0, 0.3, 0.6), cv=3,
        random_state=rs,
    ).fit(X, y)

    seed = int(check_random_state(rs).randint(np.iinfo(np.int32).max))
    fixed = GraphicalWoETransformer(
        structure_method=est.structure_method,
        gamma=est.gamma,
        ebic_threshold=est.ebic_threshold,
        pruning_ratio=est.best_pruning_ratio_,
        random_state=seed,
    ).fit(X, y)

    assert est.get_transformer()["nodes"] == fixed.get_transformer()["nodes"]
    assert est.get_transformer()["edges"] == fixed.get_transformer()["edges"]
    np.testing.assert_array_equal(est.get_pcor(), fixed.get_pcor())


def test_cv_is_reproducible(numeric_data):
    X, y = numeric_data
    kwargs = dict(estimator=_logit(), pruning_ratios=(0.0, 0.3, 0.6), cv=3,
                  random_state=5)
    a = GraphicalWoETransformerCV(**kwargs).fit(X, y)
    b = GraphicalWoETransformerCV(**kwargs).fit(X, y)

    assert a.best_pruning_ratio_ == b.best_pruning_ratio_
    pd.testing.assert_frame_equal(a.cv_results_, b.cv_results_)
    assert a.get_transformer()["edges"] == b.get_transformer()["edges"]


def test_cv_default_ratios_survive_repeated_fits(numeric_data):
    X, y = numeric_data
    est = GraphicalWoETransformerCV(estimator=_logit(), cv=2, random_state=0)

    first = list(est.fit(X, y).cv_results_["pruning_ratio"])
    second = list(est.fit(X, y).cv_results_["pruning_ratio"])

    assert first == second == sorted(set(g.PRUNING_RATIOS) | {0.0})


def test_cv_in_pipeline_with_nested_cv(numeric_data):
    X, y = numeric_data
    model = Pipeline([
        ("gwoet", GraphicalWoETransformerCV(
            estimator=_logit(), pruning_ratios=(0.0, 0.5), cv=3, random_state=0,
        )),
        ("clf", _logit()),
    ])

    scores = cross_val_score(
        model, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0),
        scoring="roc_auc",
    )

    assert len(scores) == 3
    assert np.all((scores >= 0.0) & (scores <= 1.0))

# ============================================================
# min_iv: minimum information value for IV pruning
# ============================================================

def test_min_iv_defaults():
    assert graphical_woe_transformer.__kwdefaults__["min_iv"] == g.MIN_IV
    assert GraphicalWoETransformer().min_iv == g.MIN_IV
    assert GraphicalWoETransformerCV().min_iv == g.MIN_IV
    assert inspect.signature(g._build_transformer).parameters["min_iv"].default == g.MIN_IV
    assert inspect.signature(g._filter_variables_with_woe).parameters["min_iv"].default == g.MIN_IV


def test_min_iv_clone():
    tfm = GraphicalWoETransformer(min_iv=0.1)
    assert clone(tfm).min_iv == 0.1
    cv = GraphicalWoETransformerCV(estimator=DummyClassifier(), min_iv=-np.inf)
    assert clone(cv).min_iv == -np.inf


@pytest.mark.parametrize("value", [np.nan, np.inf, "0.1", True, np.bool_(True), [0.1]])
def test_invalid_min_iv(value):
    X = pd.DataFrame({"a": [0, 1] * 10, "b": [1, 0] * 10})
    y = [0, 1] * 10
    with pytest.raises((TypeError, ValueError)):
        graphical_woe_transformer(X, y, min_iv=value)
    with pytest.raises((TypeError, ValueError)):
        GraphicalWoETransformer(min_iv=value).fit(X, y)
    with pytest.raises((TypeError, ValueError)):
        GraphicalWoETransformerCV(estimator=DummyClassifier(), cv=2,
                                  min_iv=value).fit(X, y)


@pytest.mark.parametrize("value", [-np.inf, -0.5, 0.0, 0.02, 0.3])
def test_valid_min_iv(value):
    X = pd.DataFrame({"a": [0, 1] * 10, "b": [1, 0] * 10})
    graphical_woe_transformer(X, [0, 1] * 10, min_iv=value)


def test_min_iv_forwarded_to_filter(monkeypatch, graph_wiring):
    X, y, _, _ = graph_wiring
    seen = []

    def selection(X, y, nodes, edges, *args, **kwargs):
        seen.append(kwargs["min_iv"])
        return list(nodes) + list(edges)

    monkeypatch.setattr(g, "_filter_variables_with_woe", selection)

    graphical_woe_transformer(X, y, min_iv=0.123)
    GraphicalWoETransformer(min_iv=0.456).fit(X, y)
    assert seen == [0.123, 0.456]


def test_cv_forwards_min_iv_to_every_candidate_and_refit(monkeypatch, cv_wiring):
    X, y, _ = cv_wiring
    _patch_scorer(monkeypatch, SCORES)
    seen = []
    original = g._filter_variables_with_woe   # _keep_all from cv_wiring

    def selection(*args, **kwargs):
        seen.append(kwargs["min_iv"])
        return original(*args, **kwargs)

    monkeypatch.setattr(g, "_filter_variables_with_woe", selection)
    _fit_cv(X, y, min_iv=0.25)

    # 5 inner folds x 4 ratios + 1 refit, all with the given min_iv.
    assert len(seen) == 5 * 4 + 1
    assert set(seen) == {0.25}


def test_min_iv_controls_main_effects_end_to_end(numeric_data):
    """Real WoE: a larger min_iv keeps a subset of the nodes; -inf keeps
    every original column."""
    X, y = numeric_data
    nodes = {}
    for value in (-np.inf, 0.02, 0.2, 10.0):
        model = graphical_woe_transformer(X, y, pruning_ratio=1.0, min_iv=value,
                                          random_state=0)
        nodes[value] = model["nodes"]
        assert model["edges"] == {}

    assert set(nodes[0.2]) <= set(nodes[0.02]) <= set(nodes[-np.inf])
    assert nodes[-np.inf] == list(X.columns)
    # Nothing passes a huge threshold: the fallback keeps all original columns.
    assert nodes[10.0] == list(X.columns)


def test_min_iv_default_matches_previous_behaviour(numeric_data):
    X, y = numeric_data
    a = graphical_woe_transformer(X, y, random_state=0)
    b = graphical_woe_transformer(X, y, min_iv=g.MIN_IV, random_state=0)
    assert a["nodes"] == b["nodes"]
    assert a["edges"] == b["edges"]


# ============================================================
# pruning_ratio=1.0 skips the graph estimation
# ============================================================

def test_ratio_one_skips_graphical_lasso(monkeypatch, graph_wiring):
    X, y, _, calls = graph_wiring
    monkeypatch.setattr(g, "_filter_variables_with_woe", _keep_all)

    graphical_woe_transformer(X, y, pruning_ratio=1.0)
    GraphicalWoETransformer(pruning_ratio=1.0).fit(X, y)
    assert len(calls) == 0

    graphical_woe_transformer(X, y, pruning_ratio=0.99)
    assert len(calls) == 1


def test_fit_structure_without_graph(monkeypatch, graph_wiring):
    X, y, _, calls = graph_wiring
    structure = g._fit_structure(
        X, y, np.ones(len(X)), discretizer="bic", cross_fitting=True, n_splits=5,
        shuffle=True, structure_method=g.STRUCTURE_METHOD, gamma=0.5,
        ebic_threshold=False, numeric=True, random_state=13, estimate_graph=False,
    )
    assert len(calls) == 0
    np.testing.assert_array_equal(structure["pcor"], np.eye(len(structure["nodes"])))
    assert list(structure["pcor"]) == structure["nodes"]


@pytest.mark.parametrize("structure_method", ["within_class", "cosine"])
@pytest.mark.parametrize("min_iv", [-np.inf, 0.02, 0.2])
def test_ratio_one_result_unchanged_by_skipping(numeric_data, structure_method, min_iv):
    """Skipping the graph gives the same nodes and edges as estimating it
    and then removing every edge."""
    X, y = numeric_data
    kwargs = dict(discretizer="bic", cross_fitting=True, n_splits=5, shuffle=True,
                  structure_method=structure_method, gamma=g.GAMMA,
                  ebic_threshold=g.EBIC_THRESHOLD, numeric=True, random_state=0)
    skipped = graphical_woe_transformer(X, y, pruning_ratio=1.0, min_iv=min_iv,
                                        **kwargs)
    estimated = g._build_transformer(
        g._fit_structure(X, np.asarray(y), np.ones(len(X)), estimate_graph=True,
                         **kwargs),
        1.0,
        min_iv=min_iv,
    )
    assert skipped["nodes"] == estimated["nodes"]
    assert skipped["edges"] == estimated["edges"] == {}
    pd.testing.assert_frame_equal(
        transform_dataset(skipped, X), transform_dataset(estimated, X)
    )


def test_cv_refit_estimates_graph_when_ratio_below_one(monkeypatch, cv_wiring):
    X, y, calls = cv_wiring
    scores = dict(SCORES)
    scores[1.0] = [b - 0.05 for b in BASE]      # 1.0 clearly worse
    _patch_scorer(monkeypatch, scores)

    est = _fit_cv(X, y, pruning_ratios=RATIOS_WITH_ONE)

    assert est.best_pruning_ratio_ < 1.0
    assert len(calls) == 6                      # 5 inner folds + 1 refit


# ============================================================
# min_iv=-inf: no variable screening (pruning_ratio=1.0 equals plain X)
# ============================================================

@pytest.fixture
def data_with_uninformative_column(numeric_data):
    X, y = numeric_data
    X = X.copy()
    X["noise"] = np.random.RandomState(7).normal(size=len(X))   # likely zero-norm WoE
    X["const"] = 1.0                                             # zero-norm WoE
    return X, y


def test_min_iv_neg_inf_keeps_all_columns(data_with_uninformative_column):
    X, y = data_with_uninformative_column
    tfm = GraphicalWoETransformer(pruning_ratio=1.0, min_iv=-np.inf, random_state=0)
    out = tfm.fit_transform(X, y)

    assert tfm.get_transformer()["nodes"] == list(X.columns)
    assert tfm.get_transformer()["edges"] == {}
    pd.testing.assert_frame_equal(out, X)


def test_min_iv_neg_inf_skips_iv_computation(monkeypatch, graph_wiring):
    X, y, expected, _ = graph_wiring

    def fail(*args, **kwargs):
        raise AssertionError("IV filter must not run when min_iv=-inf")

    monkeypatch.setattr(g, "_filter_variables_with_woe", fail)

    model = graphical_woe_transformer(X, y, pruning_ratio=0.0, min_iv=-np.inf)
    assert model["nodes"] == list(X.columns)
    assert len(model["edges"]) == 45                  # every EBIC edge kept
    np.testing.assert_array_equal(model["pcor"], expected)

    model = graphical_woe_transformer(X, y, pruning_ratio=1.0, min_iv=-np.inf)
    assert model["nodes"] == list(X.columns)
    assert model["edges"] == {}


def test_ratio_one_neg_inf_equals_plain_l1(data_with_uninformative_column):
    """GWoET(pruning_ratio=1.0, min_iv=-inf) + L1 gives exactly the plain L1 AUCs."""
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, y = data_with_uninformative_column
    X = X.copy()
    X["cat"] = pd.Categorical(np.where(X["x0"] > 0, "a", "b"))

    def downstream():
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]),
             make_column_selector(dtype_exclude=["object", "category"])),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]),
             make_column_selector(dtype_include=["object", "category"])),
        ])
        return Pipeline([("prep", prep), ("clf", _logit())])

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    plain = cross_val_score(downstream(), X, y, cv=cv, scoring="roc_auc")
    gw = cross_val_score(
        Pipeline([("gwoet", GraphicalWoETransformer(pruning_ratio=1.0,
                                                    min_iv=-np.inf,
                                                    random_state=0)),
                  ("down", downstream())]),
        X, y, cv=cv, scoring="roc_auc",
    )
    np.testing.assert_array_equal(gw, plain)


def test_default_min_iv_still_screens_at_ratio_one(data_with_uninformative_column):
    X, y = data_with_uninformative_column
    nodes = graphical_woe_transformer(X, y, pruning_ratio=1.0,
                                      random_state=0)["nodes"]
    assert "const" not in nodes
    assert len(nodes) < X.shape[1]


def test_cv_with_neg_inf_keeps_all_columns(data_with_uninformative_column):
    X, y = data_with_uninformative_column
    est = GraphicalWoETransformerCV(
        estimator=_logit(), pruning_ratios=(0.0, 1.0), cv=3,
        min_iv=-np.inf, random_state=0,
    ).fit(X, y)
    assert est.get_transformer()["nodes"] == list(X.columns)
