# 02 — Audit du code `mlexplainer`

> **État au 2026-12-18 : tous les constats sont traités.** Bugs : B1 (#40, #42), B2 (#46), B3 (#47), B4 (#54, #53), B5 (#52, #59), B6 (#48), B7 (#45), B8 (#49), B9 (#56, #89, #61), B10 (#50), B11 (#61), B12 (#51), B13 (#62 : un modèle multi-sorties lève un `ValueError`), B14 (#56). Dette : C2 (#53), C1, C3, C4 (#60), C5 (#59), C6, C7 (#61), C8, C9 (#56). Tests : T1 à T4 (#43, puis tests de valeurs avec chaque correctif). Code mort (§3.3) : #58, #60 et #89 → #62. Ce document reste la trace de la 1.0.2 : les chemins de fichiers cités n'existent plus (table de correspondance dans `docs/source/migration.rst`). Vérification des constats non reproduits : [synthèse](README.md) §5.

> Périmètre : le code de `mlexplainer/` (≈3 000 lignes) et `tests/` (≈2 800 lignes), branche `dev`, commit `3075d63`.
> Ce document ne traite pas l'outillage (uv, CI, versions, pyproject), couvert par `01-modernisation.md`, sauf quand le code lui-même est en cause.
> Tous les constats marqués **[vérifié]** ont été reproduits avec le venv du projet (Python 3.11.9, shap 0.47.2, pandas 2.3.3, numpy 2.3.3, xgboost 3.0.5, scikit-learn 1.7.2). Les scripts de vérification ne font pas partie du dépôt.

---

## 1. Résumé exécutif

**Note globale : 5/10.** La structure en dossiers est bonne, toutes les fonctions publiques ont une docstring et la complexité moyenne est faible (radon : A, 4,6). Mais le cœur de la promesse (« quelle feature pèse combien ») contient plusieurs **bugs silencieux** : le résultat est faux sans qu'aucune erreur ne soit levée. Les tests ne les voient pas, car ils vérifient la *forme* des sorties et jamais leurs *valeurs*.

Les points bloquants :

1. **`import mlexplainer` échoue après un `pip install` propre** (`ModuleNotFoundError: streamlit`) : les explainers importent `streamlit`, qui n'est qu'une dépendance du groupe `docs`.
2. **Les SHAP values sont attribuées à la mauvaise feature** dès que `features` ne reprend pas exactement l'ordre des colonnes de `x_train`. Le résultat est soit faux sans erreur, soit un `IndexError`.
3. **Explainer multiclasse : les SHAP d'une classe sont comparées au taux cible d'une autre classe** (ordre de `y.unique()` ≠ ordre de `model.classes_`). Résultat : `correctness_features()` renvoie majoritairement `False` sur un modèle pourtant cohérent.
4. **`BinaryMLPredictor` renvoie les contributions de la classe 0** pour les modèles scikit-learn (RandomForest, etc.) : le signe est inversé.
5. **`correctness_features()` est faux avec des NaN** (les quantiles sont recalculés différemment de `group_values`) et inutilisable par défaut (`q=None` crée un groupe par valeur unique, soit 500 groupes pour 500 lignes).

Côté dette, il faut surtout : **dédupliquer binaire/multilabel** (explainers, predictors, plots), **centraliser la normalisation des sorties SHAP** (aujourd'hui trois implémentations divergentes), et **sortir la lib de l'état global matplotlib** (`plt.show()`, `demo_mode` streamlit). Le plan proposé (§5) commence par des PR de correction **sans rupture d'API** (1.1.0), puis passe à une 2.0 pour les changements d'interface.

---

## 2. Métriques

### 2.1 Outils et chiffres globaux

| Mesure | Outil | Résultat |
|---|---|---|
| Complexité cyclomatique moyenne | `radon cc -a` | **A (4,57)** sur 77 blocs |
| Blocs ≥ C | `radon cc -nc` | 6 (1 en **E**, 5 en C) |
| Indice de maintenabilité | `radon mi` | tous les fichiers en A ; plus bas : `base_predictor.py` 56,5, `target_plots.py` 61,9, `feature_interpretation.py` 62,4, `multilabel_predictor.py` 64,3, `multilabel.py` 64,6 |
| Ruff (E,F,B,UP,SIM,C90,PL,RUF,PD,NPY) | `ruff check --statistics` | **260 alertes** : 83 E501, 101 UP (annotations `List`/`Optional` à moderniser), 30 PLR0913/0917 (trop de paramètres), 9 PLR2004, 6 PLC0415, 4 PLR0124 (`x != x` pour tester NaN), 4 RUF012, 3 C901. **0 F (pyflakes), 0 B (bugbear), 0 PD** |
| Code mort | `vulture` (≥ 60 %) | 12 signalements, en majorité des faux positifs (méthodes publiques). Vrais : `ROOT_DIR_MODULE`, `string_features` (×2). L'analyse manuelle en trouve d'autres (§3.3) |
| Duplication | `pylint --enable=duplicate-code` (min 6 lignes) | **6 blocs** : 4 entre `binary.py` et `multilabel.py` (~150 lignes), 1 entre les deux predictors (~20 lignes), 1 dans les `__init__` |
| Typage | `mypy --ignore-missing-imports` | **20 erreurs dans 8 fichiers** (ex. `model: Callable` n'a pas `predict_proba`, `ShapWrapper.calculate` annoté `-> DataFrame` alors qu'il renvoie un ndarray ou une liste) |
| Annotations | `ruff --select ANN` | 35 manques, dont 9 `Any` explicites et 8 `**kwargs` non typés |
| Coût d'import | `python -X importtime` | **≈1,7 s, 3 123 modules** pour `import mlexplainer` (shap 0,61 s, sklearn 0,44 s, pandas 0,23 s, matplotlib.pyplot 0,16 s, **streamlit 0,11 s**). `torch`/`transformers` ne sont **pas** importés (le lazy import fonctionne) |
| Installation propre | `uv run --isolated --with .` | **Échec** : `ModuleNotFoundError: No module named 'streamlit'` |

### 2.2 Fonctions les plus complexes

| Fonction | Fichier:ligne | Radon | Commentaire |
|---|---|---|---|
| `validate_single_feature_interpretation` | `validation/feature_interpretation.py:15` | **E (34)** | 62 instructions, 26 branches, 8 paramètres, et contient un bug (§3.1-B5) |
| `BaseMLPredictor._extract_categorical_features` | `core/base_predictor.py:136` | C (19) | cascade de `try/except Exception: pass`, branches LightGBM/CatBoost mortes |
| `MultilabelMLPredictor.predict_with_contributions` | `predictors/multilabel_predictor.py:61` | C (17) | normalisation ad hoc des formats SHAP |
| `TextExplainerLLM.generate_explanation` | `interpretation/text_explainer_llm.py:118` | C (14) | post-traitement de texte heuristique, non testé |
| `BaseMLExplainer.__init__` | `core/base_explainer.py:25` | C (12) | compréhensions et validations |
| `BaseMLPredictor._prepare_observation` | `core/base_predictor.py:227` | C (12) | |

### 2.3 Couverture de tests (réelle, `coverage run -m unittest discover tests/`)

238 tests exécutés en 6,5 s, tous verts. **Mais seuls 152 sont uniques** (voir §3.2-T1). Couverture totale : **68 %** (913 instructions, 292 non couvertes).

| Module | Couverture | Lignes non couvertes notables |
|---|---|---|
| `visualization/shap_plots.py` | **14 %** | quasiment tout : les tests des explainers mockent chaque fonction de plot |
| `visualization/target_plots.py` | **15 %** | idem |
| `interpretation/text_explainer_llm.py` | **25 %** | tout `generate_explanation` (même avec un modèle mocké) |
| `core/base_predictor.py` | 62 % | branches XGBoost/LightGBM/CatBoost de détection, pipeline (276-285) |
| `validation/feature_interpretation.py` | 73 % | **le chemin par quantiles (68-72, 127-146)**, c'est-à-dire le cas nominal d'une feature continue |
| `interpretation/model_cache.py` | 76 % | chargement 4bit/8bit |
| `predictors/multilabel_predictor.py` | 85 % | branches de formats SHAP 2D |
| `utils/quantiles.py` | 89 % | **le découpage en quantiles (100-105)** |
| `explainers/shap/binary.py`, `multilabel.py` | 95 % | (couverture trompeuse : tout est mocké) |
| autres | 93–100 % | |

---

## 3. Constats

Légende effort : **S** < ½ j, **M** ½–2 j, **L** > 2 j.

### 3.1 🔴 Bugs et risques de correction

#### B1 — `import mlexplainer` casse sur une installation propre [vérifié] — **S**
- `explainers/shap/binary.py:10` et `multilabel.py:10` : `from streamlit import pyplot`.
- `streamlit` n'est déclaré que dans le groupe `docs`. Le package publié ne s'importe donc pas sans streamlit, et chaque utilisateur paie 0,11 s d'import plus des centaines de dépendances transitives.
- Le couplage sert uniquement au paramètre `demo_mode=True` de la démo.
- **Recommandation** : supprimer l'import. `explain()` renvoie les figures et la démo appelle `st.pyplot(fig)` elle-même (voir C3). Si on veut conserver `demo_mode` un temps, faire un import local dans la branche `if demo_mode:`.
- Ajouter un test d'import dans un environnement minimal (job CI, voir 01-modernisation).

#### B2 — SHAP values attribuées à la mauvaise feature [vérifié] — **S**
- Les SHAP sont calculées sur `x_train[features]` (`wrapper.py:50`), donc la colonne *j* correspond à `features[j]`. En revanche, l'index de lecture est calculé sur **toutes les colonnes de `x_train`** : `get_index_of_features(self.x_train, feature)` (`binary.py:137`, `multilabel.py:135`, `shap_plots.py:154` et `:246`).
- Reproduction : `x_train` a les colonnes `[a, b, c]` et le modèle est entraîné sur `[b, a]`. Pour `a`, la lib lit l'index 0, c'est-à-dire la colonne SHAP de `b`, sans erreur. Avec `features=["c","a"]`, on obtient `IndexError: index 2 is out of bounds`.
- **Recommandation** : un mapping unique `self._feature_index = {f: i for i, f in enumerate(self.features)}`, passé aux plots. Mieux encore, passer directement le vecteur `shap_values[:, j]` aux fonctions de plot plutôt que `x_train` + nom + matrice complète.

```python
# avant (binary.py:137)
feature_index = get_index_of_features(self.x_train, feature)
# après
feature_index = self.features.index(feature)  # ou dict pré-calculé
```

#### B3 — Explainer multiclasse : classes désalignées [vérifié] — **S**
- `multilabel.py:77` : `self.modalities = self.y_train.unique()`, donc dans l'ordre d'apparition. La SHAP de la classe *k* est en revanche lue à `shap_values[:, :, i]`, où `i` est la position dans `modalities` (`multilabel.py:139-146`, `shap_plots.py:323-335` et `:396-404`, `target_plots.py:338`). Or l'axe 3 de shap suit `model.classes_`, qui est trié.
- Reproduction avec `y.unique() = [1, 2, 0]` : `correctness_features(q=5)["a"]` renvoie `[F,T,F,F,T] / [T,T,F,F,F] / [F,F,T,F,F]`. En réalignant (`np.sort`), on obtient `[T,T,T,T,T] / [T,F,T,F,T] / [T,T,T,T,T]`.
- **Impact** : les graphiques multiclasses montrent la SHAP d'une classe sous le taux cible d'une autre.
- **Recommandation** : `self.modalities = getattr(model, "classes_", np.sort(y.unique()))` et un helper unique `iter_classes()` qui renvoie `(label, y_binary, shap_2d)`.

#### B4 — `BinaryMLPredictor` : signe inversé pour les modèles scikit-learn [vérifié] — **S**
- `binary_predictor.py:99-116`. Avec shap ≥ 0.45, un `RandomForestClassifier` binaire renvoie un array `(1, n_features, 2)`. Le code prend `shap_values[0]` → `(n_features, 2)`, puis `value.flat[0]`, c'est-à-dire **la classe 0**.
- Reproduction : contributions renvoyées `{'a': -0.323, …}`, contributions réelles pour la classe 1 `{'a': +0.323, …}`, prédiction 0,86.
- Les tests (`test_binary_predictor.py:210`) ne vérifient que la présence des clés.
- Le même défaut touche `BinaryMLExplainer` avec un RandomForest : `shap_values_train[:, idx]` est de forme `(n, 2)`, la moyenne vaut 0, tout passe en « neutral » et `correctness_features` renvoie `False` partout, sans erreur [vérifié].
- **Recommandation** : voir C2 (normalisation unique) et ajouter un **test d'additivité** paramétré sur XGBoost/LightGBM/CatBoost/RF/GBM : `base_value + Σ contributions ≈ sortie brute du modèle`.

#### B5 — `correctness_features()` faux avec des NaN, inutilisable par défaut [vérifié] — **M**
- `feature_interpretation.py:64-75` recalcule des bornes de quantiles avec `arange(1/len(grouped_data), …)`. `group_values` avait pourtant fait le découpage avec `q` corrigé par `nb_min_quantiles` (`quantiles.py:63-64`), et `grouped_data` contient en plus la ligne NaN. Les bornes ne correspondent plus, les masques de groupe sont vides, la SHAP moyenne vaut 0, et le résultat est « neutral » donc `False`.
- Reproduction : 15 % de NaN, `q=10`, SHAP parfaitement cohérente (signe de x). **9 groupes sur 10 sont `False`**, et les intervalles se chevauchent (`(-3.549, -1.217)` puis `(-1.266, -0.767)`).
- **Défaut `q=None`** (`quantiles.py:95-96`) : aucun regroupement, un groupe par valeur unique. Sur 500 lignes continues, on obtient **500 tuples**. La docstring (« If None, uses adaptive quantiles ») est fausse : la logique adaptative de `nb_min_quantiles` (`quantiles.py:44-58`) n'est jamais atteinte depuis `group_values`.
- **Recommandation** : `group_values` doit renvoyer aussi la série des groupes par observation, et la validation doit l'utiliser directement : `shap.groupby(groups).mean()`. Cela supprime ~60 lignes et le recalcul. Décider de la sémantique de `q=None` (voir §5, décisions).

#### B6 — Mutation du DataFrame utilisateur [vérifié] — **S**
- `binary.py:294-295` et `multilabel.py:314-315` : `self.x_train[feature] = self.x_train[feature].astype(str)`. `self.x_train` est la référence passée par l'utilisateur, sans copie (`base_explainer.py:60`).
- Effets constatés : après `explain()`, la colonne `category` de l'utilisateur devient `object`, et `model.predict(x_train)` lève alors `ValueError: DataFrame.dtypes … must be int, float, bool or category` (XGBoost `enable_categorical`).
- Le `fillna("missing_value")` qui suit est **sans effet** : `astype(str)` a déjà transformé NaN en `"nan"`.
- **Recommandation** : `self.x_train = x_train.copy()` dans la base, et une variable locale `feature_values = x[feature].astype("string").fillna("missing")` (fillna **avant** le cast).

#### B7 — Détection des types de features fragile [vérifié] — **S**
- `base_explainer.py:68-78` et `base_predictor.py:72-85` : `dtype in [int, float]` et `dtype == "object"`.
  - `float32`, `int32`, `Int64`, `bool` ne sont reconnus ni comme numériques ni comme catégoriels. Ces features sont **ignorées silencieusement** par `explain()` (cas vérifié : `X.astype("float32")` donne `numerical_features == []`).
  - Avec **pandas 3** (vérifié avec 3.1.2), les chaînes ont le dtype `str` et non plus `object` : `string_features` devient vide.
  - Les `string_features` sont calculées mais **jamais utilisées**. Le README et le CLAUDE.md affirment qu'elles sont « traitées comme catégorielles », ce qui est faux.
- **Recommandation** : une fonction partagée qui s'appuie sur `pandas.api.types` :

```python
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype

def split_feature_types(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    num, cat = [], []
    for f in features:
        s = df[f]
        if isinstance(s.dtype, pd.CategoricalDtype) or is_string_dtype(s) or is_bool_dtype(s):
            cat.append(f)
        elif is_numeric_dtype(s):
            num.append(f)
    return num, cat
```

#### B8 — Cible non nommée ou non numérique [vérifié] — **S**
- `utils/data_processing.py:68` : `target = target_serie.name`. Une `Series` sans nom donne `KeyError: 'Column not found: None'` dans tout plot catégoriel, et une cible qui porte le nom d'une feature crée une collision.
- `multilabel.py:78` : `self.ymean_train = self.y_train.mean()` lève `TypeError` si les labels sont des chaînes (`"low"/"mid"/"high"`). Cet attribut **n'est utilisé nulle part** dans la classe multilabel.
- `BinaryMLExplainer` suppose implicitement des labels 0/1 (`y.mean()`).
- **Recommandation** : construire le DataFrame de travail avec un nom fixe (`DataFrame({"value": x, "target": y.to_numpy()})`), supprimer `ymean_train` côté multilabel, et binariser explicitement `y == positive_label` côté binaire.

#### B9 — Unités des contributions incohérentes, texte trompeur [vérifié] — **M**
- Les predictors calculent les SHAP en `model_output="raw"` (`binary_predictor.py:51`). Pour XGBoost/LightGBM, le résultat est en **log-odds**. Pour un RandomForest scikit-learn, il est en **probabilité**. La même clé `contributions` change donc d'unité selon le modèle, et ce n'est documenté nulle part.
- `text_explainer_template.py:33-38` et `text_explainer_llm.py:248-251` formatent ces valeurs en pourcentage. Sortie réelle pour un XGBoost : *« … a (valeur: 0.1257…, contribution: **+525%**) et b (…, contribution: **-0%**) »*.
- Une contribution nulle est étiquetée « negative » (`base_text_explainer.py:79`).
- **Recommandation** : exposer `base_value` et `output_space` (`"log_odds"` ou `"probability"`) dans la sortie. Pour le texte, soit convertir en points de probabilité (approximation à documenter), soit ne pas afficher de % pour les log-odds. Gérer `contrib == 0` explicitement.

#### B10 — Validation catégorielle : NaN « faussement cohérent » [vérifié] — **S**
- `feature_interpretation.py:177-185` : `feature_values == value` ne vaut jamais `True` pour NaN ou `None`. Le taux et la SHAP valent alors NaN, les deux passent en « neutral », et le résultat est `True`. Reproduction : `(None, True)` alors que la catégorie manquante a un taux de 100 % et une SHAP de -0,5.
- **Recommandation** : grouper avec `groupby(dropna=False)` au lieu de boucler sur des masques.

#### B11 — Predictor : catégorie inconnue et colonnes du pipeline — **S**
- `base_predictor.py:332-338` : `set_categories(categories)` transforme une modalité inconnue en NaN **sans avertissement**. Reproduction : `"cat": "ZZZ"` donne `values_after_processing["cat"] = nan`, et la prédiction est calculée comme pour un manquant.
- Lignes 340-342 : si `x_train[feature]` n'est pas `category`, l'observation reçoit une catégorie unique (code 0). Pour XGBoost/LightGBM, qui raisonnent sur les codes, l'encodage diffère alors de l'entraînement.
- Ligne 281-283 : `DataFrame(observation_processed, columns=self.features)` suppose que la sortie du pipeline est exactement dans l'ordre des features du modèle. Préférer `pipeline.get_feature_names_out()` / `set_output(transform="pandas")`.
- **Recommandation** : `warnings.warn` (ou paramètre `on_unknown="warn"|"raise"|"ignore"`) et validation stricte des colonnes.

#### B12 — `MultilabelMLExplainer` : titre et importance globale — **S**
- `multilabel.py:206-211` : `ax.set_title(("…", " (…)"))` passe un **tuple**. Le titre affiché est la représentation du tuple [vérifié].
- `multilabel.py:175-179` : l'importance globale fait `shap.mean(axis=2)` **avant** `abs`, ce qui moyenne des SHAP signées entre classes (le commentaire dit « sum »). Valeurs mesurées : `[0.895, 0.07, 0.02]`, contre `[3.278, 0.105, 0.078]` avec `abs` puis moyenne. Les ratios sont faussés.
- **Recommandation** : `np.abs(shap).mean(axis=(0, 2))`.

#### B13 — `MultilabelMLPredictor` : le « vrai multilabel » n'est pas supporté [vérifié] — **M**
- Appliqué à un modèle binaire, il donne `predictions (1,2)` (donc `n_labels=2`) et `shap (1, n_features)` (une seule entrée), d'où `IndexError: list index out of range` (`multilabel_predictor.py:147-150`). La branche `(n_features, n_classes)` (ligne 151-153) n'est jamais atteinte avec un `DataFrame` d'une ligne.
- Le test `TestMultilabelPredictorOneVsRest` n'utilise **pas** de `OneVsRestClassifier` et n'appelle jamais `predict_*`.
- Les deux classes « Multilabel » (explainer et predictor) traitent en réalité du **multiclasse** (une `Series` de labels exclusifs). Voir décision D2.

#### B14 — Sécurité LLM : `trust_remote_code=True` codé en dur — **S**
- `interpretation/model_cache.py:75,82,89,93` : tout `model_name` fourni par l'utilisateur peut exécuter du code Python arbitraire depuis le Hub. Qwen2.5 n'en a pas besoin.
- `load_in_8bit=True` (ligne 80) est déprécié dans transformers au profit de `BitsAndBytesConfig(load_in_8bit=True)`.
- **Recommandation** : `trust_remote_code=False` par défaut, exposé en paramètre.

### 3.2 🟠 Dette structurelle (redondance, complexité, conception)

#### C1 — Duplication binaire / multilabel des explainers — **M**
`binary.py` (310 l.) et `multilabel.py` (340 l.) partagent `__init__`, `explain()`, `_explain_global_features()` (~45 lignes quasi identiques), et les boucles `_explain_numerical/_categorical`, y compris les `kwargs.get("figsize", (15, 8))` répétés dans chaque boucle. Les divergences sont accidentelles : dpi par défaut 100 contre 200, tuple dans le titre, `plt.close()` absent du global, `ymean_train` calculé mais inutile. La différence réelle tient à une seule chose : **binaire = 1 cible, multiclasse = K cibles binarisées**.
- **Recommandation** : représenter toujours les SHAP en `(n, f, K)` (K=1 en binaire) et monter dans `BaseMLExplainer` :
  - la validation (avant tout accès à `x_train.columns` ; aujourd'hui `x_train=None` lève `AttributeError` au lieu de `ValueError`, `base_explainer.py:68` contre `:80`, et un test entérine ce bug : `test_core.py:69`) ;
  - le calcul SHAP, `_feature_index` et la boucle `for label, y_bin, shap_2d in self._targets()` ;
  - l'importance globale et `correctness_features`.

  Les sous-classes ne fournissent plus que `_targets()` et la mise en page (1 axe contre une grille). On estime le gain à environ 300 lignes et une seule source de vérité.

#### C2 — Trois normalisations SHAP divergentes, wrapper trop mince — **M**
`ShapWrapper.calculate` renvoie la sortie brute de shap, qui peut être une liste, un 2D ou un 3D, et l'annote à tort `-> DataFrame` (`wrapper.py:39`). Chaque consommateur réinterprète :
- `binary_predictor.py:99-116` : `list[-1][0]` ou `flat[0]`, c'est le bug B4 ;
- `multilabel_predictor.py:140-164` : 5 branches, dont une morte ;
- les explainers : `ndim == 3` ou non, sans gérer la liste.

`expected_value` (scalaire ou array selon le modèle) n'est jamais exposé, ce qui empêche tout test d'additivité. Le CLAUDE.md mentionne un `calculate_single()` et un cache, qui n'existent pas.
- **Recommandation** : un seul point d'entrée.

```python
@dataclass(frozen=True)
class ShapResult:
    values: np.ndarray      # toujours (n_samples, n_features, n_outputs)
    base_values: np.ndarray # (n_outputs,)
    feature_names: list[str]
    output_names: list      # model.classes_ ou ["positive"]

def compute_shap(model, X: pd.DataFrame, *, binary_positive_only=True) -> ShapResult:
    exp = shap.TreeExplainer(model)
    raw = exp.shap_values(X)
    vals = np.stack(raw, axis=-1) if isinstance(raw, list) else np.asarray(raw)
    if vals.ndim == 2:
        vals = vals[..., None]
    base = np.atleast_1d(exp.expected_value)
    if binary_positive_only and vals.shape[-1] == 2:  # RF/GBM sklearn binaires
        vals, base = vals[..., 1:], base[1:]
    ...
```

  Explainers et predictors consomment `ShapResult` : B2, B3 et B4 disparaissent par construction.

#### C3 — La lib pilote l'affichage (`plt.show`, état global, streamlit) — **M** (casse l'API)
- `binary.py:205, 266, 309`, `multilabel.py:227, 287, 339` : `plt.show()` dans une bibliothèque. Ce code bloque dans un script, émet un `UserWarning` sous Agg et fuit des figures dans un serveur (`_explain_global_features` ne fait pas `plt.close()`). `explain()` renvoie `None`, si bien que l'utilisateur ne peut ni sauvegarder ni personnaliser les figures.
- `demo_mode` (streamlit) mélange la démo et la lib (voir B1).
- **Recommandation** : `explain()` renvoie `dict[str, Figure]` et n'appelle jamais `show`. Les fonctions de plot acceptent `ax=None` et ne créent la figure que si nécessaire. Dans un notebook, l'affichage reste automatique.

#### C4 — Plots : signatures à 9–12 paramètres, duplication interne — **M**
- `shap_plots.py` : 5 fonctions avec `color_positive, color_negative, marker, alpha, s, annotate` répétés (PLR0913 jusqu'à 12 paramètres). La coloration des ticks est dupliquée (`plot_shap_scatter` lignes 93-106 contre `colorize_yticklabel_shap` lignes 440-449) et appelée jusqu'à 3 fois pour le même axe (scatter, puis `*_binary`, puis `*_multilabel`).
- Les fonctions `*_multilabel` de `shap_plots.py` et `target_plots.py` ne font que boucler sur les modalités autour de la version binaire. La logique de grille est dupliquée (`target_plots.py:340-347` et `:394-403`), avec une branche `len(modalities) == 1` morte (l'explainer exige au moins 2 classes) et incohérente (`fig.delaxes` dans un cas, pas dans l'autre).
- Les fonctions de plot reçoivent `x_train` + nom + matrice SHAP complète au lieu de deux vecteurs, ce qui les couple au bug B2.
- **Recommandation** : un `@dataclass PlotStyle` (couleurs, marker, alpha, s, figsize, dpi), des fonctions de plot ne prenant que `(x: Series, shap: ndarray, ax, style)`, et suppression des variantes `*_multilabel` (la boucle vit dans l'explainer). Gain estimé : ~350 lignes sur les 870 de `visualization/`.

#### C5 — `validate_single_feature_interpretation` (E, 34) — **M**
Elle mélange regroupement, calcul des taux, calcul des SHAP moyennes, construction des intervalles et formatage (bornes en `str(round(…, 3))`). Elle teste NaN avec `x != x` (4 occurrences, PLR0124) et le ternaire « above/below/neutral » est copié 4 fois. Elle retourne une liste hétérogène de 3-tuples (numérique, bornes en **chaînes**) ou de 2-tuples (catégoriel), difficile à exploiter.
- **Recommandation** (couplée à B5) :

```python
def _direction(v: float) -> str:
    return "above" if v > 0 else "below" if v < 0 else "neutral"

groups = assign_groups(x, q)                           # Series alignée sur x (NaN -> "missing")
stats = pd.DataFrame({"g": groups, "y": y, "s": shap}).groupby("g", dropna=False, observed=True)
out = stats.agg(target_rate=("y", "mean"), shap_mean=("s", "mean"), n=("y", "size"))
out["consistent"] = (out.target_rate - ymean).map(_direction) == out.shap_mean.map(_direction)
return out  # DataFrame : lisible, testable, exportable
```

  On passe d'environ 190 à environ 40 lignes. Le type de retour change (décision D4).

#### C6 — Deux hiérarchies parallèles explainer / predictor — **M**
`BaseMLExplainer` et `BaseMLPredictor` dupliquent la détection des types (avec le même bug B7) et la création du `ShapWrapper`, mais divergent sur l'essentiel :
- l'ordre des arguments (`(x_train, y_train, features, model)` contre `(model, x_train, pipeline)`) ;
- la source des features (liste fournie contre auto-détection depuis le modèle) ;
- les catégorielles (dtype contre métadonnées du modèle).

L'explainer gagnerait à auto-détecter les features depuis le modèle comme le predictor, ce qui supprime B2 à la racine. Les predictors binaire et multiclasse partagent `predict_with_text_explanation` (≈20 lignes copiées, `binary_predictor.py:186-205` et `multilabel_predictor.py:247-266`). Ces copies appellent la méthode privée `_extract_top_features` depuis l'extérieur et la calculent deux fois (une fois ici, une fois dans `generate_explanation`).
- **Recommandation** : un module commun `_features.py` (détection des noms et des types, cast catégoriel) utilisé par les deux bases. `predict_with_contributions` et `predict_with_text_explanation` sont implémentés une seule fois dans `BaseMLPredictor` à partir de `ShapResult` (K sorties). `generate_explanation` renvoie aussi `top_features`, ou bien `_extract_top_features` devient publique.

#### C7 — Détection des métadonnées modèle : cascade de `except Exception: pass` — **S**
`base_predictor.py:102-133` et `150-197` : les branches `get_booster()`, `feature_name()`, `categorical_feature` (LightGBM) et `cat_features_` (CatBoost) **ne sont jamais exécutées**, même par les tests LightGBM et CatBoost (lignes 108-113, 117-120, 166-186 non couvertes). `feature_names_in_` est trouvé avant, et `LGBMClassifier` n'expose pas d'attribut `categorical_feature` après `fit`. Les `except Exception` masquent les erreurs réelles.
- **Recommandation** : garder `feature_names_in_` puis le repli sur `x_train.columns`. Côté catégorielles, s'appuyer sur le dtype `category` de `x_train`, qui est la source de vérité pour XGBoost/LightGBM en mode pandas. Supprimer le reste ou le couvrir par des tests.

#### C8 — Cache LLM : singleton global, non thread-safe, non borné — **S**
`model_cache.py:18-25` : singleton via `__new__` (mypy : `_models` non déclaré). Il n'y a pas de verrou : deux requêtes concurrentes (FastAPI en threadpool) chargent deux fois un modèle de 3 Go. Le cache n'est pas borné et la clé ignore `device`/`dtype`. Ce singleton est aussi la vraie cause des tests supprimés au dernier commit (voir T3).
- **Recommandation** : une fonction module-level `@functools.lru_cache(maxsize=2)` `load_model(name, quantization)` protégée par un `threading.Lock`, et `cache_clear()` pour la libération. ~40 lignes en moins.

#### C9 — Prompt LLM incohérent avec `top_n` — **S**
`text_explainer_llm.py:35,45` impose « EXACTEMENT les 3 facteurs » alors que `top_n` est paramétrable. Le nettoyage de sortie (lignes 204-224) est heuristique et non testé. `do_sample=True` rend la sortie non déterministe, ce qui est discutable pour une explication en production.

### 3.3 Code mort et inutile

| Élément | Emplacement | Action |
|---|---|---|
| Package `explainers/lime/` vide (0 octet) | `mlexplainer/explainers/lime/__init__.py` | supprimer (YAGNI) |
| `ROOT_DIR_MODULE` | `mlexplainer/__init__.py:21` | supprimer (et l'import `os.path`) |
| `string_features` (calculé, jamais lu) | `base_explainer.py:76`, `base_predictor.py:79` | supprimer après B7 |
| `get_index` (doublon de `get_index_of_features`, utilisé par les seuls tests) | `utils/data_processing.py:23` | supprimer |
| Branche adaptative de `nb_min_quantiles` (`q is None`), inatteignable depuis `group_values` | `utils/quantiles.py:44-58` | la brancher réellement (`q="auto"`) ou la supprimer |
| Branche `category` de `calculate_min_max_value` (appelée uniquement sur des numériques) | `utils/data_processing.py:17-18` | supprimer |
| `if self.shap_values_train is None` | `binary.py:131`, `multilabel.py:126-130` | supprimer (jamais `None`) |
| `ymean_train` multilabel | `multilabel.py:78` | supprimer (et c'est un bug, B8) |
| Branches `len(modalities) == 1` | `target_plots.py:346, 402` | supprimer |
| Branches LightGBM/CatBoost de détection | `base_predictor.py:115-186` | voir C7 |
| `BaseTextExplainer` rangé dans `core/` alors qu'il ne sert qu'à `interpretation/` | `core/base_text_explainer.py` | déplacer dans `interpretation/base.py` |

Dépendances non importées par le code : `seaborn`, `pyarrow`, `coverage` (et `xgboost`, utilisé seulement dans les tests et la démo). `scikit-learn` n'est importé que pour une annotation de type (`Pipeline`) : à passer sous `TYPE_CHECKING`. Cette information est transmise au chantier 01-modernisation.

### 3.4 Tests

#### T1 — 86 tests exécutés deux fois (`tests/test_suite.py`) [vérifié] — **S**
`test_suite.py` importe `tests.test_core`, `tests.test_utils`, etc. `unittest discover` charge alors ces modules **deux fois**, sous `test_core` et sous `tests.test_core`. Bilan : 238 tests lancés, **152 uniques**. Le fichier utilise aussi `unittest.makeSuite`, retiré en **Python 3.13**. `tests/__init__.py` manipule `sys.path`.
- **Recommandation** : supprimer `test_suite.py` et le hack `sys.path`, puis passer à `pytest`, qui exécute les `TestCase` existants sans réécriture.

#### T2 — Les tests vérifient la forme, pas les valeurs — **M**
- Les explainers mockent `ShapWrapper` **et** toutes les fonctions de plot (`test_binary_explainer.py:89-120`). Le vrai chemin n'est jamais exécuté, d'où 14–15 % de couverture sur `visualization/`. B2, B3, B6 et B12 passent inaperçus.
- Les predictors vérifient `assertIn("contributions", result)` et `0 ≤ p ≤ 1`, mais **aucun test d'additivité**. B4 passe donc inaperçu.
- `test_validation.py` ne vérifie que des longueurs de tuples, et le chemin par quantiles n'est pas couvert (B5).
- `test_core.py:69` **entérine un bug** (`assertRaises(AttributeError)` pour `x_train=None`).
- `test_shap_wrapper.py` vérifie surtout les arguments passés à `TreeExplainer`, c'est-à-dire l'implémentation.
- **Recommandation** :
  1. Un fichier `test_e2e.py` non mocké (backend `Agg`, petits jeux seedés) qui exécute `explain()` et `correctness_features()` pour binaire et multiclasse, avec un DataFrame contenant NaN, `category`, `float32`, des colonnes dans le désordre et une cible non nommée.
  2. Un test d'additivité paramétré par modèle.
  3. Des tests de non-régression nommés d'après B2–B12.

#### T3 — Tests supprimés au dernier commit : symptôme mal diagnostiqué — **S**
`git log -p -3` montre trois étapes : ajout de `brew install libomp` en CI, puis `skipIf(Darwin)`, puis suppression de `test_initialization_custom_parameters` et `test_get_model_different_quantization`.
- Le premier test se contente de construire `TextExplainerLLM(quantization="4bit")`, ce qui ne charge rien : **il n'avait aucune raison d'échouer**.
- Le second patchait `AutoModelForCausalLM`/`AutoTokenizer` mais **pas `BitsAndBytesConfig`**. Avec `quantization="4bit"`, il appelait donc le vrai `bitsandbytes`, qui n'est pas installé sur macOS (marqueur `sys_platform == 'linux'`).
- **Recommandation** : restaurer les deux tests en patchant `transformers.BitsAndBytesConfig`. Ajouter un test de `generate_explanation` avec un tokenizer et un modèle mockés pour couvrir le post-traitement (25 % aujourd'hui).

#### T4 — Duplication et organisation des tests — **S**
- `test_shap_explainer.py` (« legacy », 263 l.) reteste `get_index`, `is_in_quantile`, `nb_min_quantiles` et `group_values`, déjà dans `test_utils.py`.
- `test_binary_predictor.py` (496 l.) et `test_multilabel_predictor.py` (582 l.) répètent 5 classes quasi identiques, une par framework : c'est le cas d'usage de `pytest.mark.parametrize`.
- Le seed global `np.random.seed(42)` est déterministe mais historique : préférer `np.random.default_rng(42)`. Aucun test fragile (seuil, aléa non seedé) n'a été trouvé.

### 3.5 🟢 Lisibilité / hygiène

- **Typage** : moderniser (`List` → `list`, `Optional[X]` → `X | None` : 101 alertes UP, corrigibles automatiquement par `ruff --fix`). Remplacer `model: Callable` par un `Protocol` (`predict_proba`, `feature_names_in_`). Corriger les 20 erreurs mypy.
- **`**kwargs` non documentés et non validés** dans `explain()` : une faute de frappe (`figsize` mal orthographié) est ignorée sans erreur. Préférer des paramètres nommés explicites (`q`, `threshold_nb_values`, `style`).
- **Pas de `logging`** : la lib ne logue rien (pas de `print` non plus, c'est bien). Ajouter `logger = logging.getLogger(__name__)` et `warnings.warn` pour les cas dégradés (catégorie inconnue, feature ignorée car de type non supporté). → `logging` fait en 2.2.2 (DEBUG pour les décisions internes, `NullHandler` sur le logger `mlexplainer`, règle 10 de CLAUDE.md, `docs/source/logging.rst`).
- **Messages d'erreur** : `get_index_of_features` lève `"Feature is not in dataframe."` sans le nom de la feature.
- **Validation tardive** : `BinaryMLExplainer.__init__` appelle `y_train.nunique()` avant la validation de la base. Avec `y_train=None`, on obtient donc `AttributeError` au lieu de `ValueError`.
- **Chaînes Unicode** : `"−"` (U+2212) dans `shap_plots.py:97, 441`. Ce n'est pas faux (matplotlib l'utilise), mais il vaut mieux le nommer dans une constante `MPL_MINUS = "−"`.
- **pandas 3** : à part B7 (dtype `str`), aucun `FutureWarning` pandas n'est émis avec 2.3.3 sur un parcours complet. Le code n'utilise ni chained assignment ni API dépréciée. Le passage à pandas 3 se résume donc à B7 et B6 (avec Copy-on-Write, la mutation de B6 resterait visible car elle passe par `__setitem__` sur la référence).

---

## 4. Refactoring cible

Objectif : une petite lib simple, pas un framework. Principe directeur : **binaire = multiclasse à une sortie**, et **une seule normalisation SHAP**.

```
mlexplainer/
├── __init__.py              # exports publics inchangés (+ alias de compatibilité)
├── _shap.py                 # ShapResult + compute_shap()            ← remplace explainers/shap/wrapper.py
├── _features.py             # split_feature_types(), feature_names_from_model(), cast_categoricals()
│                            #   ← factorise base_explainer + base_predictor
├── explainers/
│   ├── base.py              # BaseMLExplainer : copie + validation, ShapResult, _targets(),
│   │                        #   explain() -> dict[str, Figure], global_importance(), correctness_features()
│   ├── binary.py            # ~40 l. : _targets() = [(positive, y==pos, shap[...,0])], layout 1 axe
│   └── multiclass.py        # ~50 l. : _targets() sur model.classes_, layout grille
├── predictors/
│   ├── base.py              # _prepare_observation, predict_with_contributions, predict_with_text_explanation
│   ├── binary.py            # mise en forme de la sortie (K=1)
│   └── multiclass.py        # mise en forme par label
├── plotting/
│   ├── style.py             # PlotStyle (dataclass)
│   ├── target.py            # plot_target_rate_numerical/categorical(x, y, ax, style)
│   └── shap.py              # plot_shap_scatter(x, shap, ax, style), align_twin_axes()
├── validation.py            # assign_groups() + check_consistency() -> DataFrame
├── quantiles.py             # group_values() renvoyant aussi les groupes par observation
└── interpretation/
    ├── base.py              # BaseTextExplainer (déplacé depuis core/)
    ├── template.py
    ├── llm.py
    └── _cache.py            # load_model() lru_cache + Lock
```

**Ce qui fusionne** :
- `binary.py` et `multilabel.py` (explainers) : logique commune dans la base ;
- les deux predictors : logique dans la base ;
- les variantes `*_binary` et `*_multilabel` des plots : une seule fonction par type ;
- `base_explainer` et `base_predictor` : détection des features partagée ;
- `get_index` et `get_index_of_features`.

**Ce qui disparaît** : `explainers/lime/`, `demo_mode` et l'import streamlit, `ROOT_DIR_MODULE`, `string_features`, la cascade `except Exception`, `tests/test_suite.py`, `tests/test_shap_explainer.py` (fusionné dans `test_utils`), le singleton `LLMModelCache` (remplacé par une fonction cachée).

**Volume estimé** : `mlexplainer/` passerait d'environ 3 000 à environ 1 800–2 000 lignes. Tests : les ~1 080 lignes des predictors tomberaient à environ 400 avec `parametrize`, et on ajouterait environ 200 lignes de tests e2e et d'additivité.

---

## 5. Plan d'action priorisé

| # | PR | Contenu | Effort | API publique |
|---|---|---|---|---|
| 1 | **Correctifs critiques** | B1 (streamlit), B2 (index), B3 (ordre des classes), B6 (copie et fillna), B8 (cible non nommée, `ymean_train`), B10, B12 (titre, importance), avec un test de non-régression par bug | M | **Non** (comportement corrigé) |
| 2 | **Normalisation SHAP** | `ShapResult`/`compute_shap` (C2), correction B4, tests d'additivité paramétrés par modèle | M | Non (`ShapWrapper` conservé en façade dépréciée) |
| 3 | **Types de features** | B7 avec `pandas.api.types`, compatibilité pandas 3, `warnings.warn` quand une feature est ignorée | S | Changement de comportement : float32 et bool désormais expliqués |
| 4 | **Assainissement des tests** | suppression de `test_suite.py` et du hack `sys.path`, passage à pytest, fusion de `test_shap_explainer`, restauration des tests LLM (T3), `test_e2e.py` non mocké | M | Non |
| 5 | **Validation** | B5 + C5 (réécriture par `groupby`), décision sur `q=None` | M | **Oui** si le type de retour change (D4) |
| 6 | **Explainers et plots** | C1 + C3 + C4 : base commune, `explain()` renvoie les figures, `PlotStyle`, suppression de `demo_mode`, adaptation de la démo Streamlit | L | **Oui** (`explain()` ne fait plus `show`, `demo_mode` retiré, signatures des fonctions `visualization.*`) |
| 7 | **Predictors** | C6, C7, B9 (`base_value`, `output_space`), B11 (inconnues, pipeline), structure de sortie multiclasse | M | **Oui** (nouvelles clés ; restructuration éventuelle de la sortie multiclasse, D3) |
| 8 | **Interprétation** | B14 (`trust_remote_code`), C8 (cache), C9 (prompt et `top_n`), unités des pourcentages (B9) | S | Mineur |
| 9 | **Hygiène** | `ruff --fix` (UP), `Protocol` modèle, mypy propre, code mort (§3.3), mise à jour CLAUDE.md et README | S | Non |

**Versionnage suggéré** : PR 1 à 4 et 8–9 → **1.1.0** (correctifs, avec `DeprecationWarning` sur ce qui va changer). PR 5 à 7 → **2.0.0**.

### Décisions attendues du mainteneur

- **D1 — Affichage** : `explain()` renvoie-t-il des figures sans appeler `plt.show()` ? Faut-il supprimer `demo_mode` ? (Recommandé : oui aux deux. Seule la démo Streamlit est impactée.)
- **D2 — Nommage « Multilabel »** : les classes traitent du **multiclasse**. Faut-il renommer en `MulticlassMLExplainer`/`MulticlassMLPredictor` avec des alias dépréciés, ou implémenter le vrai multilabel (multi-sorties, `OneVsRestClassifier`) ? (Recommandé : renommer, et laisser le vrai multilabel hors périmètre.)
- **D3 — Sortie des predictors** :
  - Réintroduire `base_value` et préciser l'unité des contributions (log-odds ou probabilité) ? Cela contredit `docs/predictors_architecture.md` (devenu [predictors_architecture.md](predictors_architecture.md) ; « Why Not Include `base_value`? »), mais c'est indispensable pour tester et pour un texte juste.
  - En multiclasse, sortir les labels de la racine (`{"labels": {...}, "values_before_processing": ...}`) pour éviter le mélange labels/métadonnées ? (Rupture d'API.)
- **D4 — `correctness_features()`** :
  - Retourner un `DataFrame` (ou une dataclass) plutôt que des listes de tuples hétérogènes ?
  - Que doit faire `q=None` ? Recommandé : quantiles adaptatifs, comme le dit la docstring, ce qui change le comportement.
- **D5 — Signatures** : harmoniser l'ordre des arguments explainer et predictor (`model` en premier, puis keyword-only) ? Les explainers doivent-ils auto-détecter les features depuis le modèle, comme les predictors ? Cela supprimerait B2 à la racine.
- **D6 — LLM dans la lib** : garder `interpretation/llm` dans le package (extra `llm`) ou le sortir dans un package ou un exemple séparé ? Le mode template couvre le besoin en production, et le LLM tire torch, transformers et des questions de sécurité.
- **D7 — LIME** : supprimer le placeholder (recommandé) ou l'inscrire dans une roadmap ?

---

## 6. Écarts entre le CLAUDE.md / README et le code réel

| Affirmation (CLAUDE.md / README) | Réalité |
|---|---|
| `ShapWrapper.calculate_single()` « NEW » | N'existe pas. `docs/predictors_architecture.md` (devenu [predictors_architecture.md](predictors_architecture.md)) explique même qu'elle a été écartée |
| `ShapWrapper` « Handles SHAP value computation **and caching** » | Aucun cache |
| Predictor : retourne `base_value`, `contributions_pct`, `contributions_cumsum` | Retourne `prediction`, `contributions`, `values_before_processing`, `values_after_processing` (ces champs ont été retirés volontairement, d'après `predictors_architecture.md`) |
| Exemple predictor : `'contributions': {'age': 0.15, …}` additif jusqu'à la probabilité | Les contributions sont en log-odds pour XGBoost/LightGBM et en probabilité pour scikit-learn (B9) |
| « String features : Converted to categorical for analysis » (CLAUDE.md et README) | `string_features` est calculé puis ignoré : ces features ne sont jamais expliquées (B7) |
| « Categorical : object dtype **or low cardinality (<10 unique values)** » | Seul le dtype `category` est reconnu |
| « `shap_plots.py` : beeswarm, waterfall » | Aucun beeswarm ni waterfall : seulement des scatter SHAP superposés au taux cible |
| « Handles both multiclass and multilabel tasks » | Seul le multiclasse fonctionne. Le multilabel donne un `IndexError` (B13) |
| « Feature types auto-detected… numerical via dtype analysis » | `float32`, `int32`, `bool` et `Int64` non détectés (B7) |
| Arborescence : absence de `interpretation/`, `core/base_text_explainer.py`, `tests/test_text_explainer.py` | Ces modules existent (fonctionnalité texte et LLM) |
| Arborescence : `explainers/lime/` « placeholder » | Fichier vide de 0 octet |
| « Strategy Pattern » et « Factory Pattern (implicit) » | Aucun des deux n'est présent. Le « Template Method » se limite à deux méthodes abstraites, sans workflow commun dans la base |
| « Explainer validates inputs and initializes SHAP wrapper » | La validation a lieu *après* le premier accès à `x_train.columns` (C1) |
| `python -m unittest discover tests/` « Run all tests » | Lance 86 tests en double (T1) |
| `Usage: MultilabelMLPredictor(model, x_train, label_names=[…], pipeline=None)` vs `BinaryMLPredictor(model, x_train, pipeline=None)` | Juste, mais le 3ᵉ argument positionnel change de sens d'une classe à l'autre (C6, D5) |
| Le CLAUDE.md impose un rôle « PACT Orchestrator » qui ne code pas | Sans rapport avec le projet : à alléger lors de la mise à jour du CLAUDE.md (voir 01-modernisation) |
| `pip install mlexplainer` (README) suivi de `from mlexplainer import …` | Échoue sans streamlit (B1) |
