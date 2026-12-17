# MLExplainer

<p align="left">
    <img alt="PyPI" src="https://img.shields.io/pypi/v/mlexplainer">
    <img alt="PyPI - Python Version" src="https://img.shields.io/pypi/pyversions/mlexplainer">
    <img alt="License" src="https://img.shields.io/github/license/zachariebuisson1/mlexplainer">
</p>

Model interpretability for tabular machine learning models, built on Shapley values
(SHAP). MLExplainer targets tree-based models (XGBoost, LightGBM, CatBoost,
scikit-learn forests and boosting) and offers two complementary tools:

- **Explainers** (`BinaryMLExplainer`, `MultilabelMLExplainer`) analyse a model on a
  whole training set: global feature importance, and for each feature a plot of the
  observed target rate next to the SHAP values, plus a consistency check between the
  two (`correctness_features()`).
- **Predictors** (`BinaryMLPredictor`, `MultilabelMLPredictor`) explain a single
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
| `mlexplainer[streamlit]` | streamlit | `explain(demo_mode=True)`, which renders figures in a Streamlit app |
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

# One global importance chart, then one chart per feature (target rate vs SHAP values).
explainer.explain(q=10)

# One row per (feature, group): bounds, target rate, mean SHAP value, size, and
# `consistent`, True when the SHAP values and the observed target rate agree.
# q="auto" picks per feature the largest number of quantiles (up to 20) that keeps
# at least 50 rows in every group.
checks = explainer.correctness_features(q="auto", as_frame=True)
checks.query("not consistent")
```

`explain()` draws matplotlib figures and calls `plt.show()`: run it in a notebook or
with an interactive backend. It returns `None`.

`features` lists the model's input columns, in any order; `x_train` may hold other
columns. Numeric columns of any width (including nullable `Int64` and `Float64`) are
explained by quantiles. `category`, boolean and text columns (`object`, `string`, and
the pandas 3 `str` dtype) are explained category by category, with missing values as
a category of their own. Features of any other dtype, such as datetimes, are skipped
with a warning. The explainer works on a copy and never modifies your DataFrame.

Known limitations in this version, tracked for 2.0.0:

- `explain()` calls `plt.show()` and returns `None` instead of the figures
  ([#60](https://github.com/ZacharieBuisson1/mlexplainer/issues/60)).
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
```

The result also contains `values_before_processing` and `values_after_processing`
(the observation before and after the optional `pipeline`). Feature names are read
from the model; `x_train` is the data the model was trained on, **after**
preprocessing.

Contributions are raw SHAP values for the positive class (`model.classes_[1]`), in
the space the model's trees work in: **log-odds** for XGBoost, LightGBM, CatBoost and
scikit-learn gradient boosting, **probability** for scikit-learn random forests.
Added to the SHAP base value, they give `logit(prediction)` in the first case and
`prediction` in the second. They are not percentages. The base value is not part of
the result yet ([#61](https://github.com/ZacharieBuisson1/mlexplainer/issues/61)).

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

`MultilabelMLPredictor(model, x_train, label_names=[...])` does the same for
multiclass models and returns one entry per class, in the order of
`model.classes_`. Despite their name, the `Multilabel*` classes handle multiclass
targets (one label among several per row); true multilabel models are not supported
([#62](https://github.com/ZacharieBuisson1/mlexplainer/issues/62)). Categories unseen
during training are not reported yet
([#61](https://github.com/ZacharieBuisson1/mlexplainer/issues/61)).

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
