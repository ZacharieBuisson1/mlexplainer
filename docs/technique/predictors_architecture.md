> **État au 2026-12-18 (2.2.1).** Note de conception, hors Sphinx, déplacée de `docs/`
> dans `docs/technique/` pour la 2.2.2. Encore vrai : l'architecture (`core/_features.py`,
> `BaseMLPredictor` et ses trois méthodes `_positive_class_only`, `_explained_outputs`,
> `_layout`), la préparation d'une observation, les formats de sortie, les décisions
> (`base_value` et `output_space`, mots-clés explicites) et la stratégie de test. Les
> « Future Enhancements » sont des idées sans ticket. Doc à jour pour l'utilisateur :
> `docs/source/predictors.rst` (page « Predictors » de Read the Docs), qui reprend les
> formats de sortie.

# Predictors Architecture - Inference Mode

## Overview

This document explains the architecture and design decisions for the **Predictors** module, which enables single-observation inference with SHAP contributions. This is distinct from the **Explainers** module, which focuses on global model analysis and visualization.

## Key Distinction: Explainers vs Predictors

| Aspect | Explainers | Predictors |
|--------|-----------|-----------|
| **Use Case** | Global model analysis & debugging | Production inference |
| **Input** | Full dataset (x_train, y_train) | Single observation (dict/JSON) |
| **Output** | Figures & consistency checks | JSON-serializable dict |
| **Features** | Read from the model (since 2.0.0) | Read from the model |
| **Pipeline** | Not supported | Optional preprocessing |
| **Focus** | Understanding model behavior | Explaining predictions |

## Architecture

```
core/_features.py      names, types and categorical cast, shared by both bases
core/shap.py           compute_shap() -> ShapResult, the only SHAP entry point
predictors/_base.py    BaseMLPredictor: the whole computation, written once
predictors/binary.py, predictors/multiclass.py, predictors/regression.py
                       BinaryMLPredictor, MulticlassMLPredictor, RegressionMLPredictor:
                       outputs and layout
interpretation/        TextExplainerTemplate, TextExplainerLLM (experimental): the sentences
```

### `core/_features.py`

- `resolve_feature_names(model, x_train)`: the names recorded by the model, in its
  order: `feature_names_in_` (scikit-learn, XGBoost and LightGBM fitted on a
  DataFrame), then CatBoost's `feature_names_`. A model fitted on an array records
  no name, or placeholders (`"0"`, `Column_0`): the columns of `x_train` are then its
  inputs, provided their number matches `n_features_in_`. Attributes are probed with
  `getattr(model, name, None)`, never with `try`/`except Exception` (audit 02-C7).
- `detect_features(model, x_train)`: the names and their types, from the dtypes of
  `x_train` (`split_feature_types`, shared with the explainers): numerical, and
  categorical for `category`, boolean and text features.
- `cast_numerics(observation, dtypes)`: gives each numeric feature its dtype in
  `x_train` (`None` becomes NaN; a non-numeric value raises a `ValueError` naming the
  feature, #110).
- `cast_categories(observation, categories)`: recodes each `category` feature with
  the categories of `x_train` and returns the values it has never seen.

### `BaseMLPredictor`

`predict_with_contributions` and `predict_with_text_explanation` are implemented once,
on top of `compute_shap()` and its `ShapResult`. Subclasses only decide:

- `_positive_class_only`: for a binary model, explain `model.classes_[1]` only;
- `_explained_outputs`: the name of each explained output, with its SHAP output and
  its `predict_proba` column;
- `_layout`: the shape of the result.

`RegressionMLPredictor` also overrides the `_predictions()` hook (`model.predict`
instead of `predict_proba`) and the class attributes `_model_task`,
`_template_class` and `_llm_mode`.

Preparing an observation:

1. a dict becomes a one-row DataFrame; a DataFrame is copied (the caller's object is
   never modified);
2. the pipeline, if any, transforms it. Its output columns are read from the
   DataFrame it returns (`pipeline.set_output(transform="pandas")`) or from
   `get_feature_names_out()`, never assumed to follow the model order;
3. the model features are selected in the model order, the numeric features take
   their dtype in `x_train`, and the `category` features are recoded with the
   categories of `x_train`;
4. an unseen category becomes NaN and follows `on_unknown`: `"warn"` (default,
   `UserWarning`), `"raise"` (`ValueError`) or `"ignore"`. A `category` feature that
   the pipeline turned into NaN while the raw observation held a value is reported
   the same way.

### Output formats

`BinaryMLPredictor`:

```json
{
    "prediction": 0.78,
    "base_value": -0.0204,
    "output_space": "log_odds",
    "contributions": {"age": 0.15, "income": 0.21, "education": -0.03},
    "values_before_processing": {"age": 35, "income": 50000, "education": "Bachelor"},
    "values_after_processing": {"age": 35, "income": 50000, "education": "Bachelor"}
}
```

`MulticlassMLPredictor` (one label among several per row; a multi-output, i.e.
multilabel, model raises a `ValueError` at construction, and so does a
`predict_proba` that returns one array per output):

```json
{
    "labels": {
        "label_A": {
            "prediction": 0.78,
            "base_value": -1.0986,
            "output_space": "log_odds",
            "contributions": {"age": 0.15, "income": 0.21}
        },
        "label_B": {"prediction": 0.22, "base_value": -0.4055, "output_space": "log_odds", "contributions": {"age": -0.05, "income": 0.10}}
    },
    "values_before_processing": {"age": 35, "income": 50000},
    "values_after_processing": {"age": 35, "income": 50000}
}
```

`RegressionMLPredictor` returns the flat dict of `BinaryMLPredictor`: `prediction`
is `model.predict(x)` and `output_space` is `"identity"`, `"log"` or `"raw"`,
detected at initialization.

`predict_with_text_explanation()` adds `explanation_text` and `top_features` to the
binary and regression results, and to each entry of `labels`.

## Example Usage

### Binary Classification

```python
from mlexplainer import BinaryMLPredictor

predictor = BinaryMLPredictor(model, x_train=x_train)
result = predictor.predict_with_contributions({"age": 35, "income": 50000})
```

### With Preprocessing Pipeline

```python
pipeline.set_output(transform="pandas")  # or rely on get_feature_names_out()
predictor = BinaryMLPredictor(
    model, x_train=x_train_processed, pipeline=pipeline, on_unknown="raise"
)
result = predictor.predict_with_contributions({"age": "35", "plan": "basic"})
```

### Multiclass Classification

```python
from mlexplainer import MulticlassMLPredictor

predictor = MulticlassMLPredictor(
    model, x_train=x_train, label_names=["Class_A", "Class_B", "Class_C"]
)
result = predictor.predict_with_contributions(observation)
result["labels"]["Class_A"]["contributions"]
```

Every argument after `model` is keyword-only: `BinaryMLPredictor(model, x_train)`
raises a `TypeError`.

## Design Decisions

### `base_value` and `output_space`

Up to 1.1, the output left out SHAP's base value, which made additivity impossible
to check (audit 02-B9). Since 1.2, every explained output carries `base_value` and
`output_space`, and `base_value + sum(contributions)` equals the raw output of the
model in that space (decision D7):

- `"log_odds"` for boosting (XGBoost, LightGBM, CatBoost, scikit-learn gradient
  boosting): the log-odds of `model.classes_[1]` for a binary model, the softmax
  logit of each class for a multiclass one;
- `"probability"` for scikit-learn forests.

Regressors (#16, 2.2.0) add `"identity"` (the SHAP values add up to `predict`) and
`"log"` (they add up to its logarithm: Poisson, Tweedie, Gamma), plus `"raw"` with a
`UserWarning` when neither holds (`RegressionOutputSpace`, `mlexplainer.core.model`). The tests check additivity for every
supported framework, against the raw output computed with the model's own API.

### Why explicit keywords?

`predict_with_text_explanation(**kwargs)` used to forward unknown keywords to the text
generator, which ignored them: a typo such as `target_nme=` passed silently. Since
2.0.0 every option is an explicit keyword-only parameter, and an unknown one raises a
`TypeError`. The LLM options (`max_new_tokens`, `temperature`) raise a `ValueError` in
template mode instead of being ignored.

### Why Not Include `contributions_pct` and `contributions_cumsum`?

These were removed to keep the API simple and focused:
- **Percentages** can be calculated client-side if needed
- **Cumulative sum** is mainly for validation, not production use
- Simpler output = easier integration with downstream systems

### Why Auto-detect Features?

Manual feature specification is error-prone in production. Auto-detection:
- Ensures consistency between training and inference
- Reduces configuration errors
- Supports multiple ML frameworks seamlessly

## Testing Strategy

`tests/test_predictors_2_0.py` trains small models on seeded data holding NaN, a
`category` column, `float32`, columns in another order and an extra column, then
checks values, not shapes:

- additivity `base_value + sum(contributions)` against the raw output of XGBoost,
  LightGBM, CatBoost, scikit-learn gradient boosting and random forest, binary and
  multiclass (shap does not explain a multiclass `GradientBoostingClassifier`);
- feature names probed per framework, including CatBoost and models fitted on arrays;
- unseen categories with each `on_unknown`, category codes in another order;
- a pipeline that reorders the columns gives the prediction of the model applied
  directly;
- keyword-only arguments and the options of the text explanations.

## Future Enhancements

Potential additions:
- Batch prediction mode (multiple observations)
- Async prediction support
- Custom SHAP explainer types (e.g., KernelExplainer for non-tree models)
- Confidence intervals for contributions

---

**Author**: Zacharie Buisson
**Date**: October 2024, updated for 2.2.1
