# MLExplainer

<p align="left">
    <img alt="PyPI" src="https://img.shields.io/pypi/v/mlexplainer">
    <img alt="PyPI - Python Version" src="https://img.shields.io/pypi/pyversions/mlexplainer">
    <img alt="License" src="https://img.shields.io/github/license/zachariebuisson1/mlexplainer">
</p>

Model interpretability for tabular machine learning models, built on Shapley values
(SHAP). MLExplainer targets tree-based models (XGBoost, LightGBM, CatBoost,
scikit-learn forests and boosting) and offers two complementary tools:

- **Explainers** (`BinaryMLExplainer`, `MulticlassMLExplainer`) analyse a model on a
  whole training set: global feature importance, and for each feature a plot of the
  observed target rate next to the SHAP values, plus a consistency check between the
  two (`correctness_features()`).
- **Predictors** (`BinaryMLPredictor`, `MulticlassMLPredictor`) explain a single
  observation at inference time: the predicted probability and the SHAP contribution
  of each feature, as a JSON-serialisable dict. Raw inputs can go through an optional
  scikit-learn `Pipeline`, and a short natural-language explanation can be generated.

- Documentation: [mlexplainer.readthedocs.io](https://mlexplainer.readthedocs.io/en/latest/index.html)
- Demo: [mlexplainer.streamlit.app](https://mlexplainer.streamlit.app/)

## Installation

MLExplainer requires **Python 3.12 or later**, with numpy ≥ 2.0, pandas ≥ 2.2 (pandas 3
is supported), scikit-learn ≥ 1.4, matplotlib ≥ 3.8 and shap ≥ 0.50. These are
installed automatically.

```bash
pip install mlexplainer
```

Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `mlexplainer[streamlit]` | streamlit | `explain(demo_mode=True)`, deprecated: render the figures of `explain(show=False)` with `st.pyplot` instead |
| `mlexplainer[llm]` | transformers, torch, accelerate (and bitsandbytes on Linux) | `predict_with_text_explanation(mode="llm")`, which writes explanations with a local LLM |

```bash
pip install "mlexplainer[streamlit,llm]"
```

**Your modelling library is not a dependency.** MLExplainer never imports XGBoost,
LightGBM or CatBoost: install the one you train with yourself (`pip install xgboost`).
Up to 1.0.x, xgboost was installed automatically; it no longer is.

## Explain a model on a dataset

```python
import pandas as pd
from sklearn.datasets import make_classification
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer

X, y = make_classification(
    n_samples=1_000, n_features=4, n_informative=3, n_redundant=1, random_state=0
)
x_train = pd.DataFrame(X, columns=["age", "income", "tenure", "balance"])
y_train = pd.Series(y, name="churn")

model = XGBClassifier(n_estimators=100, max_depth=3).fit(x_train, y_train)

explainer = BinaryMLExplainer(
    x_train=x_train,
    y_train=y_train,
    features=list(x_train.columns),
    model=model,
)

# One global importance chart, then one chart per feature (target rate vs SHAP values),
# as matplotlib figures: {"global": Figure, "age": Figure, ...}.
figures = explainer.explain(q=10, show=False)

# One row per (feature, group): bounds, target rate, mean SHAP value, size, and
# `consistent`, True when the SHAP values and the observed target rate agree.
# q="auto" picks per feature the largest number of quantiles (up to 20) that keeps
# at least 50 rows in every group.
checks = explainer.correctness_features(q="auto", as_frame=True)
checks.query("not consistent")
```

With `show=False`, `explain()` returns the figures without displaying them: save
them (`figures["age"].savefig("age.png")`), show them in a notebook, or close them
with `plt.close(fig)`. Without `show`, it calls `plt.show()` and returns `None`, as in
1.1, with a `FutureWarning`: `show=False` becomes the default in 2.0.0. Pass
`show=True` to keep the old behaviour without the warning.

`features` lists the model's input columns, in any order; `x_train` may hold other
columns. Numeric columns of any width (including nullable `Int64` and `Float64`) are
explained by quantiles. `category`, boolean and text columns (`object`, `string`, and
the pandas 3 `str` dtype) are explained category by category, with missing values as
a category of their own. Features of any other dtype, such as datetimes, are skipped
with a warning. The explainer works on a copy and never modifies your DataFrame.

Known limitations in this version, tracked for 2.0.0:

- `features` must contain every input of the model: a subset makes the model raise
  an error. The explainers do not read the feature names from the model yet
  ([#62](https://github.com/ZacharieBuisson1/mlexplainer/issues/62)).
- `correctness_features()` returns a dict of tuples by default, and its default
  `q=None` creates one group per distinct value. Both change in 2.0.0 and warn
  (`FutureWarning`): pass `q="auto", as_frame=True` to get the 2.0 behaviour now
  ([#59](https://github.com/ZacharieBuisson1/mlexplainer/issues/59)).

## Explain a single prediction

```python
from mlexplainer import BinaryMLPredictor

predictor = BinaryMLPredictor(model=model, x_train=x_train)

result = predictor.predict_with_contributions(
    {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0}
)
print(result["prediction"])  # probability of the positive class, e.g. 0.277
print(result["contributions"])
# e.g. {'age': 1.3002, 'income': 0.3143, 'tenure': -0.583, 'balance': -1.9692}
print(result["base_value"], result["output_space"])  # e.g. -0.0204 log_odds
```

The result also contains `values_before_processing` and `values_after_processing`
(the observation before and after the optional `pipeline`). Feature names are read
from the model; `x_train` is the data the model was trained on, **after**
preprocessing.

Contributions are raw SHAP values for the positive class (`model.classes_[1]`), in
the space the model's trees work in, given by `output_space`: `"log_odds"` for
XGBoost, LightGBM, CatBoost and scikit-learn gradient boosting, `"probability"` for
scikit-learn random forests. `base_value + sum(contributions)` gives
`logit(prediction)` in the first case and `prediction` in the second. They are not
percentages.

For a short sentence instead of numbers, use `predict_with_text_explanation()`. The
default `mode="template"` fills a fixed sentence in French or English (`language=`)
and needs no extra; `mode="llm"` asks a local Hugging Face model to write it, which
requires `mlexplainer[llm]` and downloads the model on first use. In both modes the
sentence quotes the raw SHAP values, e.g. `contribution: -0.38`.

```python
result = predictor.predict_with_text_explanation(
    {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
    language="en",
    target_name="churn",
)
print(result["explanation_text"])
# e.g. The probability of churn is 27.7%. This prediction is mainly explained by ...
```

`MulticlassMLPredictor(model, x_train=x_train, label_names=[...])` does the same for
multiclass models: `result["labels"]` holds one entry per class, in the order of
`model.classes_`, each with its `prediction`, `base_value`, `output_space` and
`contributions`; `values_before_processing` and `values_after_processing` stay at the
root. True multilabel models (several labels per row) are not supported.

Every argument after `model` is keyword-only. A category that `x_train` does not
contain reaches the model as a missing value with a `UserWarning`; pass
`on_unknown="raise"` to refuse it, or `"ignore"` to stay silent. With a `pipeline`,
the predictor reads its output columns by name (`set_output(transform="pandas")` or
`get_feature_names_out()`), in any order.

## Monitor a model over time

Does the model still rely on the same features, in the same way, on new data (an
out-of-time sample, production)? `shap_drift()` compares the SHAP values of the
model on a reference set and on a current set, feature by feature. It needs no
target, so it works on production data.

```python
from mlexplainer import compute_shap, plot_shap_drift, shap_drift

# Stand-in for production data: tenure has shifted.
x_prod = x_train.copy()
x_prod["tenure"] = x_prod["tenure"] + 1.5

current = compute_shap(model, x_prod[explainer.features])
drift = shap_drift(explainer.shap_result, current)
print(drift[["wasserstein", "delta_share", "rank_ref", "rank_cur", "psi"]])

fig = plot_shap_drift(drift, top_n=10)
fig.savefig("drift.png")
```

The result has one row per `(output, feature)`, sorted by decreasing `wasserstein`:
the Wasserstein-1 distance between the two distributions of SHAP values, in SHAP
units (log-odds here). It also gives the change in mean |SHAP|, in share of
importance and in rank, and the PSI of the SHAP values. No alert threshold is
applied; two samples of the same population still give a small positive distance,
and through the interactions learnt by the trees, a shift of one feature also moves
the SHAP values of the features it interacts with.
`plot_shap_drift()` returns a `Figure` and never calls `plt.show()`. Computing SHAP
values on a large production set is costly: sample it first.

## Upgrading to 2.0

Version 1.2 announces every change of 2.0.0 with a warning, and offers the new
behaviour now: code that runs without warnings on 1.2 keeps working on 2.0.0.

| Warning | Replacement |
|---|---|
| `MultilabelMLExplainer`, `MultilabelMLPredictor` (`DeprecationWarning`) | `MulticlassMLExplainer`, `MulticlassMLPredictor`: same arguments. The predictor returns the 2.0 layout, labels under `result["labels"]` |
| Arguments passed by position (`DeprecationWarning`) | Keywords: `BinaryMLExplainer(x_train=..., y_train=..., features=..., model=...)`, `BinaryMLPredictor(model, x_train=...)` |
| `explain()` without `show` (`FutureWarning`) | `figures = explain(show=False)`, or `show=True` to keep displaying |
| `correctness_features()` without `as_frame`, or with `q=None` (`FutureWarning`) | `correctness_features(q="auto", as_frame=True)`: a DataFrame, and quantiles chosen from the size of the data. In 2.0.0, `q=None` means `"auto"`; `as_frame=False` keeps the dict until then |
| `explain(demo_mode=True)` (`DeprecationWarning`) | `for fig in explain(show=False).values(): st.pyplot(fig)` |
| `string_features` (`DeprecationWarning`) | `categorical_features` |
| `mlexplainer.utils.get_index(column, df)` (`DeprecationWarning`) | `get_index_of_features(df, column)` |

Details in [Migrating to 2.0](https://mlexplainer.readthedocs.io/en/latest/migration.html).

## Contributing

The project uses [uv](https://docs.astral.sh/uv/) only.

```bash
git clone https://github.com/ZacharieBuisson1/mlexplainer.git
cd mlexplainer
uv sync                      # Python 3.12+, test and lint tools
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv sync --all-extras` also installs streamlit and the LLM stack. The demo is a
separate uv project: run it with
`uv run --project docs/demo streamlit run docs/demo/Welcome.py`.

Bugs and ideas go to [GitHub Issues](https://github.com/ZacharieBuisson1/mlexplainer/issues).
Contributor conventions (tests, CI, release) are in [CLAUDE.md](CLAUDE.md).

## License

MIT
