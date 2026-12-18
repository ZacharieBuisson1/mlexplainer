# MLExplainer

<p align="left">
    <img alt="PyPI" src="https://img.shields.io/pypi/v/mlexplainer">
    <img alt="PyPI - Python Version" src="https://img.shields.io/pypi/pyversions/mlexplainer">
    <img alt="License" src="https://img.shields.io/github/license/zachariebuisson1/mlexplainer">
</p>

Model interpretability for tabular machine learning models, built on Shapley values
(SHAP). MLExplainer targets tree-based models (XGBoost, LightGBM, CatBoost,
scikit-learn forests and boosting) and offers two complementary tools:

- **Explainers** (`BinaryMLExplainer`, `MulticlassMLExplainer`,
  `RegressionMLExplainer`) analyse a model on a whole training set: global feature importance, and for each feature a plot of the
  observed target rate next to the SHAP values, plus a consistency check between the
  two (`correctness_features()`).
- **Predictors** (`BinaryMLPredictor`, `MulticlassMLPredictor`,
  `RegressionMLPredictor`) explain a single observation at inference time: the
  predicted probability (or value, for a regressor) and the SHAP contribution of
  each feature, as a JSON-serialisable dict. Raw inputs can go through an optional
  scikit-learn `Pipeline`, and a short natural-language explanation can be generated.

- Documentation: [mlexplainer.readthedocs.io](https://mlexplainer.readthedocs.io/en/stable/index.html)
- Demo: [mlexplainer.streamlit.app](https://mlexplainer.streamlit.app/)

## Installation

MLExplainer requires **Python 3.12 or later**, with numpy ≥ 2.0, pandas ≥ 2.2 (pandas 3
is supported), scikit-learn ≥ 1.4, matplotlib ≥ 3.8 and shap ≥ 0.50. These are
installed automatically.

```bash
pip install mlexplainer
```

Optional extra (the `streamlit` extra was removed in 2.0.0: render the figures with
`st.pyplot(fig)`):

| Extra | Installs | Needed for |
|---|---|---|
| `mlexplainer[llm]` | transformers, torch, accelerate (and bitsandbytes on Linux) | `predict_with_text_explanation(mode="llm")`, which writes explanations with a local LLM (**experimental**) |

```bash
pip install "mlexplainer[llm]"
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
    n_samples=1_500, n_features=4, n_informative=3, n_redundant=1, random_state=0
)
data = pd.DataFrame(X, columns=["age", "income", "tenure", "balance"])
target = pd.Series(y, name="churn")
# 1,000 rows to train the model, 500 held out to test it
x_train, x_test = data[:1_000], data[1_000:]
y_train, y_test = target[:1_000], target[1_000:]

model = XGBClassifier(n_estimators=100, max_depth=3).fit(x_train, y_train)

# The model comes first, everything else by keyword. The features default to those
# the model was trained on (model.feature_names_in_ here).
explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)

# One global importance chart, then one chart per feature (target rate vs SHAP values),
# as matplotlib figures: {"global": Figure, "age": Figure, ...}. Nothing is displayed.
figures = explainer.explain(q=10)
figures["age"]  # displayed as the last expression of a notebook cell

# A DataFrame, one row per (feature, group): bounds, target rate, mean SHAP value,
# size, and `consistent`, True when the SHAP values and the observed target rate
# agree. q="auto", the default, picks per feature the largest number of quantiles
# (up to 20) that keeps at least 50 rows in every group.
checks = explainer.correctness_features()
checks.query("not consistent")
```

`explain()` returns the figures and never displays them: it works the same in a
script, a server or a notebook. The figures are created outside pyplot, so
`plt.show()` ignores them and nothing has to be closed: save them with
`fig.savefig(...)`, render them with `st.pyplot(fig)` in Streamlit, or display one as
the last expression of a notebook cell. Their look (size, resolution, colors, format
of the target axis) comes from `style=PlotStyle(...)`
(`from mlexplainer.visualization import PlotStyle`).

Does what the model learnt hold on data it has not seen? Compare the training data
with a test set, or a later period, with their target:

```python
datasets = {"test": (x_test, y_test)}

# The DataFrame of correctness_features() for each dataset, "train" first, under an
# outer index level "dataset". Every dataset is cut into the groups of the training
# data, so the rows of "train" and "test" match one to one.
report = explainer.compare_correctness(datasets)
report.xs("test").query("not consistent")

# One figure per feature, train and test side by side, same groups and same scales.
figures = explainer.compare_explain(datasets)

# The SHAP values of the test set, computed with the explainer built at init.
shap_test = explainer.shap_on(x_test)
```

A feature consistent on the training data and not on the test set reveals
overfitting, or a relation that changed over time.

`features` defaults to the inputs of the model, read from `feature_names_in_` (or what
XGBoost, LightGBM and CatBoost expose), else to the columns of `x_train`. When given,
it lists every input of the model, in the model's order; `x_train` may hold other
columns. Numeric columns of any width (including nullable `Int64` and `Float64`) are
explained by quantiles. `category`, boolean and text columns (`object`, `string`, and
the pandas 3 `str` dtype) are explained category by category, with missing values as
a category of their own. Features of any other dtype, such as datetimes, are skipped
with a warning. The explainer works on a copy and never modifies your DataFrame.

## Explain a single prediction

```python
from mlexplainer import BinaryMLPredictor

predictor = BinaryMLPredictor(model=model, x_train=x_train)

result = predictor.predict_with_contributions(
    {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0}
)
print(result["prediction"])  # probability of the positive class, e.g. 0.109
print(result["contributions"])
# e.g. {'age': 0.1659, 'income': -0.4181, 'tenure': -0.6999, 'balance': -1.142}
print(result["base_value"], result["output_space"])  # e.g. -0.0069 log_odds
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

> **Experimental: `mode="llm"`.** The LLM text is not reproducible (unless
> `temperature=0`) and may misstate a value: review it before showing it to end
> users. Its options and prompts may change in a minor version, outside the semver
> guarantees of the rest of the package. The template mode is stable.

```python
result = predictor.predict_with_text_explanation(
    {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
    language="en",
    target_name="churn",
)
print(result["explanation_text"])
# e.g. The probability of churn is 10.9%. This prediction is mainly explained by ...
```

`MulticlassMLPredictor(model, x_train=x_train, label_names=[...])` does the same for
multiclass models: `result["labels"]` holds one entry per class, in the order of
`model.classes_`, each with its `prediction`, `base_value`, `output_space` and
`contributions`; `values_before_processing` and `values_after_processing` stay at the
root. Multilabel models (several labels per row, such as a `MultiOutputClassifier`)
are not supported: the explainers and the predictors raise a `ValueError`.

Every argument after `model` is keyword-only. A category that `x_train` does not
contain reaches the model as a missing value with a `UserWarning`; pass
`on_unknown="raise"` to refuse it, or `"ignore"` to stay silent. With a `pipeline`,
the predictor reads its output columns by name (`set_output(transform="pandas")` or
`get_feature_names_out()`), in any order.

## Explain a regressor

`RegressionMLExplainer` and `RegressionMLPredictor` do the same for a regressor (a
price, a duration, a count). The figures and `correctness_features()` compare the
mean of the target per group with its overall mean, on an axis in the unit of the
target (`target_rate` holds that mean); `prediction` is `model.predict(x)`.

```python
import numpy as np
from xgboost import XGBRegressor

from mlexplainer import RegressionMLExplainer, RegressionMLPredictor

rng = np.random.default_rng(0)
y_amount = pd.Series(
    500 * x_train["income"] - 300 * x_train["tenure"] + rng.normal(0, 50, 1_000),
    name="amount",
)
regressor = XGBRegressor(n_estimators=100, max_depth=3).fit(x_train, y_amount)

reg_explainer = RegressionMLExplainer(regressor, x_train=x_train, y_train=y_amount)
print(reg_explainer.output_space)  # identity: the SHAP values add up to predict()
reg_figures = reg_explainer.explain()  # target axis: mean amount, not a percentage

reg_predictor = RegressionMLPredictor(regressor, x_train=x_train)
reg_result = reg_predictor.predict_with_text_explanation(
    {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0}, language="en"
)
print(reg_result["prediction"], reg_result["base_value"], reg_result["contributions"])
print(reg_result["explanation_text"])
# e.g. The prediction is -416.342. This prediction is mainly explained by income ...
```

`output_space` is detected at creation: `"identity"` when `base_value +
sum(contributions)` equals `model.predict(x)` (squared error), `"log"` when it equals
its logarithm (Poisson, Tweedie, Gamma objectives), `"raw"` with a warning otherwise.
A classifier given to a regression class, or a regressor given to a classification
class, raises a `ValueError`. `mode="llm"` is not available for a regression yet.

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

current = compute_shap(model, data=x_prod[explainer.features])
drift = shap_drift(explainer.shap_result, current=current)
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

2.0.0 removes everything 1.2 deprecated, and freezes the public API: what the
`__all__` of `mlexplainer` and of its subpackages list. In short:

| 1.x | 2.0 |
|---|---|
| The multiclass classes of 1.x | renamed `MulticlassMLExplainer`, `MulticlassMLPredictor`; the predictor returns the labels under `result["labels"]` |
| `BinaryMLExplainer(x_train, y_train, features, model)` | `BinaryMLExplainer(model, x_train=..., y_train=...)`: every argument after the first is keyword-only, in every public function |
| `explain()` displays and returns `None` | `figures = explain()`: a dict of figures, never displayed; `show`, `demo_mode`, `figsize`, `dpi`, `color` raise a `TypeError` (`style=PlotStyle(...)`) |
| `correctness_features()` returns a dict of tuples | a `DataFrame`, `q="auto"` by default |
| `ShapWrapper(model).compute(df, features)` | `compute_shap(model, data=df[features])` |
| `mlexplainer.utils`, `string_features` | removed: `assign_groups` and `group_bounds` moved to `mlexplainer.validation`, `categorical_features` lists the text features |
| `mlexplainer.explainers.shap.*`, `mlexplainer.core.base_*`, `*_predictor` modules | `mlexplainer.explainers`, `mlexplainer.predictors`, `mlexplainer.core` (see the table of moved modules) |

Details, and the table of every moved module, in
[Migrating to 2.0](https://mlexplainer.readthedocs.io/en/stable/migration.html).

## Contributing

The project uses [uv](https://docs.astral.sh/uv/) only.

```bash
git clone https://github.com/ZacharieBuisson1/mlexplainer.git
cd mlexplainer
uv sync                      # Python 3.12+, test and lint tools
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

`uv sync --all-extras` also installs the LLM stack. The demo is a
separate uv project: run it with
`uv run --project docs/demo streamlit run docs/demo/Welcome.py`.

Bugs and ideas go to [GitHub Issues](https://github.com/ZacharieBuisson1/mlexplainer/issues).
Contributor conventions (tests, CI, release) are in [CLAUDE.md](CLAUDE.md).

## License

MIT
