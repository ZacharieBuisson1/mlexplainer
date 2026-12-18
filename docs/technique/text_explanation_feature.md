> **État au 2026-12-18 (2.2.1).** Note de conception, hors Sphinx, déplacée de `docs/`
> dans `docs/technique/` pour la 2.2.2. Encore vrai : les deux modes, les valeurs SHAP
> brutes jamais en pourcentage, le caractère expérimental du mode LLM, le modèle par
> défaut et les règles du prompt. Périmé : le modèle par défaut pèse environ 3 Go et non
> 1,5 Go ; `BaseTextExplainer` est une simple classe de base abstraite, pas un Template
> Method ; la section « Migration Guide » décrit l'ajout de la 1.x. Les chiffres de
> performance sont des ordres de grandeur non remesurés. Doc à jour pour l'utilisateur :
> `docs/source/interpretation.rst` (page « Text explanations » de Read the Docs), qui
> reprend le choix du mode et les options du LLM ; la note de choix du modèle est
> [SLM_Research_Report_2025.md](SLM_Research_Report_2025.md).

# Text Explanation Feature - Natural Language Explanations for Predictions

## Overview

MLExplainer supports **automatic natural language generation** to explain model predictions. This feature transforms technical SHAP contributions into clear, readable explanations in French or English.

## Two Modes Available

### 1. Template Mode (Default, Recommended for Production)

**Fast, deterministic, no heavy dependencies**

```python
from mlexplainer import BinaryMLPredictor

predictor = BinaryMLPredictor(model, x_train=x_train, pipeline=preprocessing_pipeline)

result = predictor.predict_with_text_explanation(
    observation={'Age': 42, 'NumOfProducts': 1, 'IsActiveMember': 1},
    mode='template',
    top_n=3,
    language='fr',
    target_name='Customer Churn',
    feature_name_mapping={
        'NumOfProducts': 'nombre de produits',
        'Age': 'âge du client',
        'IsActiveMember': 'statut de membre actif'
    }
)

print(result['explanation_text'])
# Output: "La probabilité de Customer Churn est de 38.0%. Cette prédiction s'explique
# principalement par nombre de produits (valeur: 1, contribution: +0.53), statut de
# membre actif (valeur: 1, contribution: -0.48) et âge du client (valeur: 42, contribution: +0.24)."
```

`mode='template'` is the default of `predict_with_text_explanation()`.
`RegressionMLPredictor` uses `RegressionTextExplainerTemplate` ("La prédiction est de
182.4."); `mode='llm'` is not available for a regressor.

**Contributions are raw SHAP values, never percentages.** Their sign gives the
direction of the impact and their absolute value its relative weight. For boosting
models (XGBoost, LightGBM, CatBoost) they are log-odds: a contribution of +0.53 does
not mean "+53 percentage points". Pass `output_space='log_odds'` or
`output_space='probability'` to print the unit next to each value, e.g.
`contribution: +0.53 (log-odds)`.

**Advantages:**
- ⚡ Instant generation (<50ms)
- 🎯 Fully controllable output
- 📦 No additional dependencies
- ✅ Production-ready

### 2. LLM Mode (Experimental, Requires Optional Dependencies)

**Intelligent reformulation using local Small Language Models**

> **Experimental.** The text is not reproducible (unless `temperature=0`), depends on
> the model and may misstate a value. The options and prompts of `TextExplainerLLM`
> and `LLMModelCache` may change in a minor version, outside the semver guarantees of
> the rest of the package. The template mode is stable.

```python
result = predictor.predict_with_text_explanation(
    observation={'Age': 42, 'NumOfProducts': 1, 'IsActiveMember': 1},
    mode='llm',
    top_n=3,
    language='fr',
    target_name='Customer Churn'
)

print(result['explanation_text'])
# Output: "La probabilité de sortie du client est de 38%. Le nombre de produits
# souscrits augmente la probabilité, tandis que le statut de membre actif la réduit.
# L'âge du client contribue également à l'augmenter."
```

The prompt gives the LLM the raw SHAP values and forbids it to express a contribution
as a percentage: only the predicted probability is one.

**Advantages:**
- 🧠 Intelligent variable name reformulation
- 📝 Natural, fluent text generation
- 🔒 100% local (no API calls)
- 🌍 Multilingual (French & English)

**Requirements:**
```bash
pip install "mlexplainer[llm]"
```

The model's own Python code is never run unless you pass `trust_remote_code=True` to
`TextExplainerLLM`.

**Note:** First run downloads the model (~1.5GB). Subsequent runs are fast (~2-5s) thanks to caching.

## Architecture

### Core Components

```
mlexplainer/
├── interpretation/
│   ├── base.py                      # BaseTextExplainer, abstract base class
│   ├── template.py                  # Template-based generation (and its regression variant)
│   ├── llm.py                       # LLM-based generation (experimental)
│   └── _model_cache.py              # Bounded cache for LLM models
└── predictors/
    └── _base.py                     # predict_with_text_explanation(), shared by
                                     # the binary, multiclass and regression predictors
```

### Design Patterns

- **Template Method Pattern**: `BaseTextExplainer` defines the explanation interface
- **Shared cache**: a module-level `LLMModelCache` (at most 2 models, thread-safe) loads each model once
- **Mode switch**: `predict_with_text_explanation(mode=...)` picks the template or the LLM explainer

## LLM Configuration

### Recommended Model: Qwen2.5-1.5B-Instruct

Selected after comprehensive benchmarking of 8+ Small Language Models (see [SLM_Research_Report_2025.md](SLM_Research_Report_2025.md)).

**Why Qwen2.5-1.5B?**
- ✅ Best balance: speed (1-3s) + quality
- ✅ Excellent French support (29+ languages)
- ✅ Optimized for structured output (JSON → text)
- ✅ 1.5B parameters (fits in 3GB RAM with quantization)

### Customization

```python
from mlexplainer.interpretation import TextExplainerLLM

custom_explainer = TextExplainerLLM(
    language='en',
    model_name='Qwen/Qwen2.5-1.5B-Instruct',
    quantization=None,  # or '4bit', '8bit' (bitsandbytes: Linux only)
    temperature=0.5,    # 0.0 = deterministic, 1.0 = creative
    max_new_tokens=300
)

explanation = custom_explainer.generate_explanation(
    prediction=0.78,
    contributions={'feature_a': 0.3, 'feature_b': -0.2},
    values={'feature_a': 42, 'feature_b': 100},
    top_n=3,
    target_name='Churn'
)
```

## Prompt Engineering Strategy

The LLM mode uses **highly structured prompts** to ensure:
- Consistent format: Always starts with "La probabilité de X est de Y%"
- No percentages for contributions: only the predicted probability is a percentage
- Smart reformulation: Only reformulates obvious technical names
- Ambiguous names preserved: `Geography_France` stays as-is if unclear
- Professional tone: Balanced between technical accuracy and accessibility

Example prompt structure:
```
System: You are an expert in predictive analysis...
Rules:
- Always start with "The probability of [target] is X%."
- Mention EXACTLY the {n_factors} factors listed, in order
- NEVER express a contribution as a percentage
- Reformulate ONLY if obvious (NumOfProducts → number of products)
- Keep ambiguous names AS IS (feature_x123 → feature_x123)
...
```

## Performance Benchmarks

| Mode | First Run | Subsequent Runs | Memory Usage | Dependencies |
|------|-----------|----------------|--------------|--------------|
| Template | <50ms | <50ms | ~10MB | None |
| LLM (0.5B) | ~30s (model load) | ~2-3s | ~1.5GB | transformers, torch |
| LLM (1.5B) | ~60s (model load) | ~3-5s | ~3GB | transformers, torch |

## Use Cases

### Template Mode
- ✅ Production APIs (low latency required)
- ✅ Batch processing (thousands of predictions)
- ✅ Resource-constrained environments
- ✅ When variable names are already clear

### LLM Mode
- ✅ Interactive dashboards (acceptable 2-5s latency)
- ✅ Reports & presentations (high-quality explanations)
- ✅ Cryptic variable names (needs intelligent reformulation)
- ✅ Multilingual support without manual mapping

## Limitations & Considerations

### LLM Mode on macOS (Apple Silicon)
- ⚠️ Quantization (4-bit/8-bit) requires CUDA (not available on Mac)
- ✅ Solution: Use `quantization=None` for FP16 mode (works but slower)
- 💡 Tip: Use smaller models (0.5B) for faster inference on Mac

### Text Quality
- Template mode: Deterministic, always consistent
- LLM mode: May vary slightly between runs (use lower temperature for consistency)

## Migration Guide

**Existing code** (without text explanation):
```python
result = predictor.predict_with_contributions(observation)
# Returns: {'prediction': 0.78, 'contributions': {...}}
```

**New code** (with text explanation):
```python
result = predictor.predict_with_text_explanation(
    observation,
    mode='template',  # default; or 'llm'
    top_n=3,
    language='fr'
)
# Returns: {'prediction': 0.78, 'contributions': {...},
#           'values_before_processing': {...}, 'values_after_processing': {...},
#           'explanation_text': "...", 'top_features': [...]}
```

**Backward compatible:** `predict_with_contributions()` still works unchanged.

## Future Enhancements

Potential improvements for future versions:
- [ ] API-based LLM support (OpenAI GPT-4, Claude, Mistral API)
- [ ] Customizable explanation templates
- [ ] Multi-language expansion (Spanish, German, etc.)
- [ ] Explanation caching for repeated predictions

---

**For technical details on model selection, see:** [SLM_Research_Report_2025.md](SLM_Research_Report_2025.md)
