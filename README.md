# gwoet

`gwoet` is a Python package for **Discrete Naive Bayes (DNB)** and the
**Graphical Weight-of-Evidence Transformer (GWoET)**.

GWoET constructs interaction features from dependencies among explanatory
variables. The dependency structure is estimated from Weight-of-Evidence (WoE)
representations using Graphical Lasso and EBIC, with optional edge thresholding
and percentage pruning. The transformed dataset can then be supplied to DNB,
logistic regression, or other downstream classifiers.

`GraphicalWoETransformerCV` selects the pruning ratio by inner
cross-validation with the downstream model. Utilities for extracting and
plotting logistic-regression coefficients are provided in `coefficients.py`.

> **Status:** Research software under active development. The public API may
> change before version 1.0.0.

## Package structure

```text
gwoet/
├── pyproject.toml
├── README.md
├── LICENSE
├── src/
│   └── gwoet/
│       ├── __init__.py
│       ├── dnb.py
│       ├── gwoet.py
│       └── coefficients.py
├── tests/
│   ├── test_dnb.py
│   ├── test_gwoet.py
│   └── test_coefficients.py
└── examples/
```

## Installation

During development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/annyms7519/gwoet.git
cd gwoet
pip install -e .
```

It can also be installed directly from GitHub:

```bash
pip install git+https://github.com/annyms7519/gwoet.git
```

## Requirements

The package depends on:

- NumPy
- pandas (1.5 or later)
- SciPy
- scikit-learn (1.6 or later)
- Numba
- Matplotlib
- seaborn (0.12 or later)
- NetworkX

Python 3.9 or later is currently specified in `pyproject.toml`.

## Discrete Naive Bayes

A basic DNB workflow is:

```python
from gwoet import discrete_naive_bayes, predict_dnb

model = discrete_naive_bayes(X_train, y_train)
pred = predict_dnb(model, X_test)
```

A scikit-learn-style estimator is also available:

```python
from gwoet import DiscreteNaiveBayes

model = DiscreteNaiveBayes()
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)
```

## Graphical WoE Transformer

GWoET can be used through the scikit-learn-compatible transformer:

```python
from gwoet import GraphicalWoETransformer

tfm = GraphicalWoETransformer(
    gamma=0.5,
    ebic_threshold=False,
    pruning_ratio=0.0,
    random_state=13,
)

tfm.fit(X_train, y_train)

X_train_new = tfm.transform(X_train)
X_test_new = tfm.transform(X_test)
```

`transform` returns the retained original variables followed by the selected
interaction terms (not WoE values). An interaction of two numerical variables
is their product when `numeric=True`; any other interaction is a categorical
column whose values are `"level1*level2"`. Place an appropriate preprocessing
step, such as a `ColumnTransformer` with one-hot encoding, between GWoET and a
downstream model that requires numerical input.

The functional API is also available:

```python
from gwoet import graphical_woe_transformer, transform_dataset

gwt = graphical_woe_transformer(
    X_train,
    y_train,
    gamma=0.5,
    ebic_threshold=True,
    pruning_ratio=0.2,
    random_state=13,
)

X_train_new = transform_dataset(gwt, X_train)
X_test_new = transform_dataset(gwt, X_test)
```

### Structure estimation

The current GWoET implementation uses the following sequence:

1. Discretize variables when required.
2. Calculate training WoE values, optionally using cross-fitting.
3. Construct a similarity matrix from WoE vectors (see `structure_method`).
4. Estimate a sparse precision matrix using Graphical Lasso.
5. Select the Graphical Lasso regularization strength using EBIC.
6. Optionally apply `ebic_threshold` to weak precision-matrix entries during
   EBIC evaluation.
7. Convert the selected precision matrix to partial correlations.
8. Optionally remove a fraction of the weakest remaining edges using
   `pruning_ratio`.
9. Construct interaction variables from the retained edges.
10. Apply IV-based feature pruning with threshold `min_iv` (skipped when
    `min_iv=-np.inf`).

Steps 1-7 do not depend on `pruning_ratio`. `GraphicalWoETransformerCV`
therefore estimates the graph once per fold and reuses it for every candidate
pruning ratio. With `pruning_ratio=1.0` every edge is removed, so steps 3-8
are skipped and the graph is not estimated.

### Main GWoET parameters

#### `structure_method`

`structure_method` determines the similarity matrix used in step 3.

- `"within_class"` (default): correlation of WoE values after removing the
  class-specific means, that is, the dependence among explanatory variables
  given the target.
- `"cosine"`: cosine similarity between WoE vectors (the original GWoET
  method). The effect of the target is not removed.

```python
tfm = GraphicalWoETransformer(structure_method="cosine")
```

#### `gamma`

`gamma` is the high-dimensional penalty parameter in EBIC (default `0.5`).
Larger values generally favor sparser Graphical Lasso solutions.

```python
tfm = GraphicalWoETransformer(gamma=1.0)
```

#### `ebic_threshold`

When `ebic_threshold=True`, weak off-diagonal precision-matrix entries are
thresholded before EBIC evaluation using the implemented threshold

```text
log(p * (p - 1) / 2) / sqrt(n)
```

where `p` is the number of graph nodes and `n` is the sample size.

```python
tfm = GraphicalWoETransformer(ebic_threshold=True)
```

#### `pruning_ratio`

`pruning_ratio` removes a fraction of the weakest nonzero partial-correlation
edges after EBIC estimation and optional EBIC thresholding.

```python
tfm = GraphicalWoETransformer(pruning_ratio=0.2)
```

For example, `pruning_ratio=0.2` removes approximately the weakest 20% of the
remaining edges (`floor(0.2 * m)` of the `m` nonzero edges). The valid range
is `[0, 1]`. The default value `0.0` performs no percentage pruning, and
`1.0` removes every edge, so no interaction terms are generated; the graph is
then not estimated, which saves computation.

`pruning_ratio` can be used independently of `ebic_threshold`:

```python
# EBIC + percentage pruning
tfm = GraphicalWoETransformer(
    ebic_threshold=False,
    pruning_ratio=0.2,
)

# EBIC threshold + percentage pruning
tfm = GraphicalWoETransformer(
    ebic_threshold=True,
    pruning_ratio=0.2,
)
```

#### `min_iv`

`min_iv` is the minimum Information Value (IV) used for feature pruning in
step 10 (default `0.02`). Main effects and interaction terms are kept only if
their IV is greater than `min_iv`. Variables whose WoE values are all zero are
always removed before the graph is estimated.

```python
tfm = GraphicalWoETransformer(min_iv=0.0)
```

With `min_iv=-np.inf`, no variable screening is performed: every original
column is kept as a main effect (including variables whose WoE values are all
zero), every retained edge is kept, and the IV computation is skipped.

In particular, with `pruning_ratio=1.0` and `min_iv=-np.inf`, `transform`
returns `X` unchanged, so GWoET followed by a downstream model is identical to
the downstream model alone (for example, plain L1 logistic regression).

```python
import numpy as np

tfm = GraphicalWoETransformer(pruning_ratio=1.0, min_iv=-np.inf)
tfm.fit(X_train, y_train)
tfm.transform(X_train).equals(X_train)  # True
```

### Selecting `pruning_ratio` by cross-validation

`GraphicalWoETransformerCV` selects `pruning_ratio` by inner cross-validation.
In each inner fold, the graph is estimated once on the inner-training data,
and a transformer is built for every candidate ratio. Each candidate is scored
by fitting a clone of `estimator`, the downstream model, on the transformed
data. After selection, the transformer is refitted on all training data with
the selected ratio.

Pass the same downstream model as `estimator` and as the final step of the
`Pipeline`. When the `Pipeline` is evaluated with an outer cross-validation,
the outer test folds are never used to select `pruning_ratio` (nested CV).

```python
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gwoet import GraphicalWoETransformerCV


def make_downstream():
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), selector(dtype_exclude=["object", "category"])),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=False)),
        ]), selector(dtype_include=["object", "category"])),
    ])
    return Pipeline([
        ("preprocessor", prep),
        ("classifier", LogisticRegression(
            penalty="l1", solver="liblinear", C=1.0, random_state=13,
        )),
    ])


model = Pipeline([
    ("gwoet", GraphicalWoETransformerCV(
        estimator=make_downstream(),  # same model as the downstream step
        selection="paired",
        random_state=13,
    )),
    ("downstream", make_downstream()),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=13)
scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
```

The candidate ratios are given by `pruning_ratios`
(default `0.0, 0.1, ..., 1.0`); `0.0` is always included. The candidate `1.0`
means no interaction terms, so the main-effects-only model is also a
candidate. `min_iv` is passed to every candidate and to the final refit.
Two selection rules are available:

- `selection="paired"` (default): for each candidate, the fold-wise score
  difference from `pruning_ratio=0.0` is computed on the same inner folds. The
  largest (sparsest) ratio whose mean difference is at least `-tolerance` is
  selected. With `tolerance=None`, the standard error of the paired
  differences of each ratio is used, that is, a pruning ratio is accepted
  unless its score loss exceeds its standard error. This rule does not assume
  that the score decreases monotonically.
- `selection="best"`: the ratio with the highest mean score is selected
  (ties: the larger ratio).

After fitting, the selection can be inspected:

```python
tfm_cv = GraphicalWoETransformerCV(estimator=make_downstream(), random_state=13)
tfm_cv.fit(X_train, y_train)

tfm_cv.best_pruning_ratio_  # selected ratio
tfm_cv.cv_results_          # per-ratio mean/SE score, paired differences,
                            # number of interaction terms and fold scores
```

The fitted `GraphicalWoETransformerCV` provides the same methods as
`GraphicalWoETransformer`, such as `transform`, `get_transformer`, `get_pcor`
and `draw`.

### Inspecting the fitted structure

The fitted transformer can be inspected directly:

```python
gwt = tfm.get_transformer()
pcor = tfm.get_pcor()
```

The transformer dictionary contains:

```text
disc     discretization information
pcor     full EBIC-estimated partial-correlation matrix
numeric  numerical-variable handling flag
nodes    retained node variables
edges    retained interaction edges
```

`pcor` stores the full EBIC-estimated partial-correlation matrix before
percentage pruning and IV pruning. Therefore, the final `nodes` and `edges`
may represent a smaller structure than the nonzero entries in `pcor`.
With `pruning_ratio=1.0` the graph is not estimated and `pcor` is the
identity matrix over the graph variables (those with nonzero WoE values).

### Graph visualization

The fitted graphical model can be converted to a NetworkX graph or drawn
directly:

```python
G = tfm.gen_graph_data()
G, args = tfm.draw()
```

The functional equivalents are:

```python
from gwoet import gen_graph_data, draw_graphical_model

G = gen_graph_data(gwt)
G, args = draw_graphical_model(gwt)
```

## Logistic-regression coefficient utilities

`coefficients.py` provides utilities for organizing and plotting the
coefficients of a fitted logistic-regression model:

- `make_logistic_coefficient_dict`: groups coefficients by original variable,
  assuming a `ColumnTransformer` with a numerical step `"num"` and a
  categorical step `"cat"` whose encoder step is named `"encoder"`.
- `plot_logistic_coefficients`: plots the grouped coefficients, one plot for
  numerical variables and one plot per categorical variable.
- `plot_logistic_feature_coefficients`: plots coefficients by transformed
  feature, ordered by absolute value.

These functions are diagnostics for downstream logistic models and are not
used to determine the GWoET graph.

```python
from gwoet import make_logistic_coefficient_dict, plot_logistic_coefficients

# downstream: a fitted Pipeline such as make_downstream() above,
# X_new: the GWoET output used to fit it
classifier = downstream.named_steps["classifier"]
prep = downstream.named_steps["preprocessor"]

coef = make_logistic_coefficient_dict(classifier, prep, X_new)
plot_logistic_coefficients(coef)
```

## Main API

### Discrete Naive Bayes

- `DiscreteNaiveBayes`
- `discrete_naive_bayes`
- `is_discrete_naive_bayes`
- `predict_dnb`
- `make_y_bool`
- `make_sample_weight`
- `generate_disc`
- `apply_disc`
- `get_accuracy_score`
- `get_iv`
- `plot_iv`
- `plot_woe`

### Graphical WoE Transformer

- `GraphicalWoETransformer`
- `GraphicalWoETransformerCV`
- `graphical_woe_transformer`
- `is_graphical_woe_transformer`
- `transform_dataset`
- `gen_graph_data`
- `draw_graphical_model`

### Logistic-regression coefficients

- `make_logistic_coefficient_dict`
- `plot_logistic_coefficients`
- `plot_logistic_feature_coefficients`

## Testing

From the repository root:

```bash
python -m pytest -q
```

The tests are separated according to module responsibility:

```text
test_dnb.py           DNB and shared WoE/discretization functionality
test_gwoet.py         GWoET structure estimation, transformation and
                      cross-validated selection of pruning_ratio
test_coefficients.py  Logistic-regression coefficient utilities
```

## Reproducibility

For experiments used in papers, record the exact package version or Git commit
used to generate the results. Stable experimental snapshots can be identified
with Git tags or releases. During development the version string may not
change with every commit, so the Git commit is the more reliable record.

Because GWoET can use cross-fitting and downstream procedures may involve
randomness, set `random_state` explicitly when reproducibility is required.
With `GraphicalWoETransformerCV`, also set `random_state` on `estimator`
(for example, `LogisticRegression(solver="liblinear", random_state=...)`);
otherwise the inner-CV scores, and therefore the selected `pruning_ratio`,
may vary between runs.

## Citation

A formal citation will be added when the corresponding paper or software
release is available.

## License

This project is licensed under the MIT License. See `LICENSE` for details.

## Author

annyms7519
Email: annyms7519@gmail.com
