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

MLExplainer requires **Python 3.12 or later**.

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

# For each feature, a list of (lower_bound, upper_bound, is_consistent) per quantile.
checks = explainer.correctness_features(q=10)
```

`explain()` draws matplotlib figures and calls `plt.show()`: run it in a notebook or
with an interactive backend. It returns `None`.

Known limitations in this version, each tracked by an issue:

- Pass **all the columns of `x_train`, in the same order**, as `features`. A subset
  can attribute SHAP values to the wrong feature
  ([#46](https://github.com/ZacharieBuisson1/mlexplainer/issues/46)).
- Only numeric columns (`int64`, `float64`) and `category` columns are explained.
  Other dtypes, including text columns, are skipped silently
  ([#45](https://github.com/ZacharieBuisson1/mlexplainer/issues/45)).
- `explain()` converts the `category` columns of `x_train` to strings in place: pass
  a copy (`x_train.copy()`) if you reuse the DataFrame with the model afterwards
  ([#48](https://github.com/ZacharieBuisson1/mlexplainer/issues/48)).
- Give `y_train` a name and numeric values
  ([#49](https://github.com/ZacharieBuisson1/mlexplainer/issues/49)).
- Pass an explicit `q` to `correctness_features()`: the default `q=None` creates one
  group per distinct value
  ([#59](https://github.com/ZacharieBuisson1/mlexplainer/issues/59)), and missing
  values distort the result
  ([#52](https://github.com/ZacharieBuisson1/mlexplainer/issues/52)).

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

Contributions are in the model's raw output space: **log-odds** for XGBoost and
LightGBM, so they add up to `logit(prediction)` minus the SHAP base value, not to the
probability. They are not percentages. With scikit-learn models,
`BinaryMLPredictor` currently returns the contributions of class 0, so their sign is
inverted ([#54](https://github.com/ZacharieBuisson1/mlexplainer/issues/54)).

For a short sentence instead of numbers, `predict_with_text_explanation()` accepts
`mode="template"` (no extra needed) or `mode="llm"` (the default, which requires
`mlexplainer[llm]` and downloads a model on first use).

`MultilabelMLPredictor(model, x_train, label_names=[...])` does the same for
multiclass models and returns one entry per class.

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
