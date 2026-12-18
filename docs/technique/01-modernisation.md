# 01 — Audit de modernisation : packaging, outillage, CI/CD

> **État au 2026-12-18 : livré.** Le hotfix 1.0.3 (#40) et la migration décrite ici (§4, PR 1 à 11) sont sortis en 1.1.0 (#41 à #58), le job CI `docs` en 1.2.0 (#86). Ce document reste la trace de l'état de départ : les chemins, versions et commandes qu'il cite sont ceux de la 1.0.2. Le statut des points non vérifiés (§Sources) est dans la [synthèse](README.md) §5 ; la référence à jour est `CLAUDE.md`.

> Date : 2026-12-17 · Branche auditée : `dev` (identique au contenu publié en 1.0.2 : `origin/main` = merge de `dev`, tag `1.0.2` = `9c02096`)
> Périmètre : packaging, dépendances, outillage qualité, tests (forme), CI/CD, docs/RTD, démo.
> L'audit du code lui-même (redondance, complexité) fait l'objet d'un document séparé.
> Référence de conventions : `feedwren` (uv seul, ruff, ty, pytest + `monkeypatch`, seuil de couverture, `uv audit`, `concurrency`), adaptée à une **bibliothèque publiée**.

---

## TL;DR

1. **La version publiée sur PyPI est cassée** : `pip install mlexplainer==1.0.2` puis `import mlexplainer` lève `ModuleNotFoundError: No module named 'streamlit'` (vérifié dans un environnement vierge). Les 1.0.0 et 1.0.1 ont le même `import streamlit` au niveau module et ne le déclarent pas non plus.
2. **pandas 3 (sorti le 2026-01-21) casse la détection des features texte** et `nb_min_quantiles` : 5 tests échouent avec les dernières versions des dépendances, ils passent tous avec `pandas<3`.
3. Les dépendances déclarées ne correspondent pas aux imports : `scikit-learn` est importé mais pas déclaré, alors que `xgboost`, `seaborn`, `pyarrow` et `coverage` sont imposés aux utilisateurs sans être importés par le paquet.
4. La CI/CD date de 2025 : Poetry 1.7.1 face à un lock généré par Poetry 2.1.2, des actions v3/v4, `actions/create-release` archivée, une publication PyPI par token **à chaque push sur `main`** sans aucun test, pylint à `--fail-under=7.5` et mypy désactivé.
5. Cible : uv + `uv_build`, ruff, ty, pytest, une matrice Python 3.12 → 3.15, un job `lowest-direct`, un smoke test du wheel et une publication par **Trusted Publishing** déclenchée par tag. Version proposée : **1.1.0**, précédée d'un hotfix **1.0.3** facultatif pour les utilisateurs restés sur Python 3.11.

---

## 1. État des lieux (constaté)

### 1.1 Projet

| Élément | Constat |
|---|---|
| Version | 1.0.2, publiée sur PyPI le 2025-10-16. Historique : 0.1.0 → 0.1.4 (avr. 2025), 1.0.0/1.0.1 (17 août 2025), 1.0.2 |
| Dernier commit | 2025-10-16 (`3075d63`, sur `dev`). La branche `main` **locale** est restée à `ef42408` (août 2025) et doit être mise à jour (`git pull`) |
| Taille du code | 26 modules, ~3 800 lignes dans `mlexplainer/`, 12 fichiers de test, 152 tests uniques (238 exécutés, cf. doublons §2) |
| Gestionnaire | Poetry : `[tool.poetry]` et `poetry.lock` généré par **Poetry 2.1.2** (`lock-version = "2.1"`) |
| Python | `^3.11` ; `.python-version` = 3.11.9 ; devcontainer `python:1-3.11-bullseye` |
| Outillage qualité | black, isort, pylint, mypy (groupe `codequality`). Aucune configuration `[tool.*]` ; black n'est appliqué nulle part : 27 fichiers `.py` sur 39 ne sont pas conformes à black 25.1 |
| Fichiers versionnés | 12 Mo au total, dont **`notebooks/testing_cleancode.ipynb` (9,7 Mo)**, `notebooks/testing_shap_explainer_online.ipynb` (780 Ko) et `test.ipynb` (76 Ko) à la racine |
| `.gitignore` | `.coverage`, `catboost_info/`, `.venv`, `.mypy_cache/` et `.ruff_cache/` sont bien ignorés. **`.DS_Store` ne l'est pas** (4 fichiers non suivis) |
| Secrets GitHub | `PYPI_API_TOKEN` (2025-04-03), `TEST_PYPI_API_TOKEN` (2025-04-03), `READTHEDOCS_API_TOKEN`. Environnements : `pypi`, `test-pypi`, `github-pages` |
| Runs CI | L'API GitHub ne renvoie aucun run récent : aucune activité CI depuis plus d'un an |

### 1.2 Dépendances : déclarées et réellement utilisées

Recherche par `grep` des imports dans `mlexplainer/` :

| Dépendance | Déclaration actuelle | Importée par le paquet ? | Dernière version (PyPI, déc. 2026) | Verdict |
|---|---|---|---|---|
| numpy | `>=1.24.2,<3` | oui | 2.5.5 (Python ≥ 3.12) | garder, borne basse `>=1.26` |
| pandas | `^2.2.3` (donc `<3`) | oui | **3.1.2** | garder, **lever le plafond `<3`** après correctif (§2) |
| matplotlib | `^3.10.1` | oui | 3.11.2 | garder, `>=3.8` |
| shap | `^0.47.1` (donc `<0.48`) | oui | **0.54.1** (Python ≥ 3.12, wheels abi3) | garder, **lever le plafond** |
| scikit-learn | **non déclaré** | **oui** (`Pipeline` : `core/base_predictor.py:11`, `predictors/binary_predictor.py:11`, `predictors/multilabel_predictor.py:12`) | 1.10.0 | **à déclarer**. Il n'arrive aujourd'hui que par transitivité via shap |
| streamlit | groupe `docs` uniquement | **oui, au niveau module** (`explainers/shap/binary.py:10`, `multilabel.py:10`) | 1.68.0 | **extra `[streamlit]` + import paresseux** |
| xgboost | dépendance **principale** `^3.0.4` | **non** (seuls les tests et la démo l'importent) | 3.4.1 | **retirer** des dépendances, le déplacer dans le groupe `test` et dans la démo |
| seaborn | principale `^0.13.2` | **non** | 0.13.2 | **retirer** |
| pyarrow | principale `^19.0.1` (donc `<20`) | **non** | 26.0.1 | **retirer** |
| coverage | principale `^7.8.0` | **non** (outil de test) | 7.18.0 | **retirer**, remplacé par `pytest-cov` dans le groupe `test` |
| transformers / torch / accelerate / bitsandbytes | extra `llm`, `transformers ~4.56.0` | oui, import paresseux (`interpretation/model_cache.py:50-55`) | 5.27.1 / 2.15.0 / 1.16.0 / 0.51.0 | garder l'extra et retirer l'épinglage `~4.56` (§2) |
| lightgbm, catboost | groupe `dev` | non (tests) | 4.7.0 / 1.2.10 (**pas de wheel cp315**) | groupe `test` |

L'extra `llm` sert à `TextExplainerLLM` et `LLMModelCache` (`mlexplainer/interpretation/`), qui génèrent des explications en langage naturel à partir des contributions SHAP au moyen d'un petit LLM HuggingFace chargé localement, éventuellement quantifié 4/8 bits. L'épinglage `transformers ~4.56.0` contournait un bug de *Poetry*, qui n'arrivait pas à analyser les métadonnées de transformers 4.57.0 (commit `9dfba04`). Ce bug ne concerne pas uv. Mesure : `tests/test_text_explainer.py` passe (19/19) avec transformers 5.27.1 et torch 2.15.0, mais ces tests utilisent des mocks et ne valident pas un vrai chargement de modèle.

### 1.3 Workflows GitHub Actions

| Fichier | Déclencheur | Constat |
|---|---|---|
| `unittests.yaml` | push sur `dev*` et `feature/**`, PR vers `main` | `actions/checkout@v3`, `setup-python@v4`, `snok/install-poetry@v1` avec **Poetry 1.7.1** (le lock est en 2.1). Sur push : Python 3.11 seul, `pylint --fail-under=7.5`, mypy commenté (l. 45-47), `coverage run` sans rapport ni seuil. Sur PR : matrice 3 OS × 3.11–3.13, `--all-extras` (torch compris), **sans lint**. Pas de `concurrency`. Les push sur `main` ne sont pas testés |
| `publish.yaml` | **chaque push sur `main`** | Build avec `pip install build` et publication par **token** (`PYPI_API_TOKEN`). `checkout@v3`, `setup-python@v3`, `gh-action-pypi-publish` épinglée sur un ancien SHA (`27b3170…`). **Aucun test avant publication.** Tout merge sur `main` sans bump de version fait échouer l'upload (« file already exists ») |
| `publish_testpypi.yaml` | `branches-ignore: '**'` | Désactivé, code mort |
| `release.yml` | PR fermée vers `main` | Se déclenche **même si la PR n'est pas mergée** (aucun `if: github.event.pull_request.merged`). Le tag est extrait du titre de PR par regex et vaut une chaîne vide si le titre ne contient pas de version. `actions/create-release@v1` est **archivée** (dernière release 2020). Le tag et la publication PyPI sont décorrélés (`publish.yaml` part sur le push, `release.yml` sur la fermeture de la PR) |
| `docs.yml` | PR fermée vers `main`/`dev` | `curl` vers l'API RTD avec un token. Redondant avec le webhook natif de Read the Docs, et se déclenche aussi sur les PR non mergées |

Node 20 a été retiré des runners GitHub le 2026-09-24. Les actions JavaScript s'exécutent désormais sous Node 24, et les actions anciennes (`@v3`/`@v4`) n'y sont pas garanties. Versions actuelles : `actions/checkout` v7.0.1, `actions/setup-python` v7.1.0, `astral-sh/setup-uv` v10.4.2, `pypa/gh-action-pypi-publish` v1.14.3, `actions/upload-artifact` v7.0.2, `actions/download-artifact` v8.0.2.

### 1.4 Docs, démo, divers

- `.readthedocs.yaml` installe Poetry 1.7.1 par pip, puis lance `poetry install --all-extras` : **torch est installé sur RTD**, inutilement.
- `docs/source/conf.py:12` : `release = "1.0.1"`, alors que le paquet est en 1.0.2. Le numéro de version est saisi à la main à trois endroits (pyproject, conf.py, `docs/demo/pyproject.toml`). Le dossier `_static` référencé n'existe pas. `predictors/` et `interpretation/` ne sont pas documentés dans Sphinx (`explainers.rst` ne référence que `core.base_explainer`, `explainers.shap.*`, `utils.*` et `visualization.*`).
- `docs/source/installation.rst` documente `poetry install …` et `pip install mlexplainer[dev]`. **Il n'existe aucun extra `dev`.**
- `docs/demo/pyproject.toml` est une copie Poetry du pyproject racine, avec `mlexplainer` en dépendance *path* dans le groupe `docs`. La démo importe `xgboost` et `sklearn`. Streamlit Community Cloud lit dans l'ordre `uv.lock` > `Pipfile` > `environment.yml` > `requirements.txt` > `pyproject.toml` (Poetry), d'abord à côté du point d'entrée puis à la racine du repo.
- `.devcontainer/devcontainer.json` installe seulement `requirements.txt` (absent) et `streamlit`, puis lance la démo. Il ne peut pas fonctionner sans mlexplainer et ses dépendances.
- Pas de `py.typed`, pas de `__version__`, pas de CHANGELOG, pas de dependabot/renovate, pas de pre-commit.
- `CLAUDE.md` est obsolète : il ignore `interpretation/` et `core/base_text_explainer.py`, et documente Poetry, black/isort/pylint et unittest.

### 1.5 Mesures réelles

Toutes les mesures ont été faites sur une copie du repo (`/private/tmp/claude-501/s/999556186538/scratchpad/mlexplainer-copy`, sans `.git`, `.venv` ni `poetry.lock`) avec uv 0.12.22. Le repo n'a pas été modifié.

| Scénario | Résultat |
|---|---|
| **Baseline** : venv Poetry existant (Python 3.11.9, pandas 2.3.3, shap 0.47.2, extras installés), `python -m unittest discover tests -t .` | **238 tests OK** |
| **Wheel PyPI 1.0.2** dans un environnement vierge (`uv run --isolated --with mlexplainer==1.0.2`, Python 3.12) | **`ModuleNotFoundError: No module named 'streamlit'`** dès `import mlexplainer` |
| pyproject PEP 621 cible (§3.1), `uv sync` en **dernières versions** (Python 3.12, numpy 2.5.5, pandas 3.1.2, shap 0.54.1, sklearn 1.10.0, mpl 3.11.2, xgboost 3.4.1) puis `pytest` | **146 passés, 6 échecs** : 3 × `test_feature_categorization` (`string_features == []`), 2 × `TestNbMinQuantiles` (`18 != 10`, `10 != 9`), 1 × `TestLLMModelCache::test_get_model_caches_result` (`transformers` absent, le test ne se saute pas) |
| Idem avec `pandas<3` (2.3.3) | **151 passés, 1 échec** (le test transformers seul). pandas 3 est donc l'unique cause des 5 autres échecs |
| Idem, Python **3.14.8** | Mêmes 6 échecs, 146 passés |
| Idem, Python **3.15.0rc2** (seule 3.15 connue d'uv 0.12.22) | `catboost` sans wheel cp315 : **erreur de collecte** de `test_binary_predictor.py` et `test_multilabel_predictor.py` (import au niveau module). Sans ces 2 fichiers : mêmes 6 échecs, 103 passés |
| **`--resolution lowest-direct`** (Python 3.12 : numpy 1.26.0, pandas 2.2.0, shap 0.47.0, scikit-learn 1.4.0, matplotlib 3.8.0, xgboost 3.0.0) | **151 passés, 1 échec** (transformers). Les bornes basses proposées sont donc valides |
| Couverture (pytest-cov, dernières versions) | **64 %** en branches (66 % en lignes). `visualization/` est à 14-15 %, `interpretation/` (LLM) à 25-30 % |
| `uv build --no-sources` avec `uv_build`, puis smoke test du wheel seul | Build OK (wheel de 48 Ko, 26 `.py`). **Smoke test en échec (`streamlit`)**. Après import paresseux de streamlit (patch testé uniquement dans la copie) : `import mlexplainer` OK et les tests ne changent pas |
| `uv audit --locked --preview-features audit-command` | « Found no known vulnerabilities … in 64 packages » |
| Sphinx 9.2.0 (Python 3.14) via uv | Build OK, mais 2 erreurs docutils (docstrings de `explain()` dans `binary.py` et `multilabel.py`) et 5 warnings. `-W` n'est pas activable tout de suite |

**Ruff 0.17.7** : le jeu de règles par défaut a été considérablement élargi en 0.16 (≈ 400 règles), d'où une configuration explicite ci-dessous.

| Configuration | Résultat |
|---|---|
| Défaut 0.17.7 (`--isolated`), tout le repo | 207 erreurs, 160 auto-corrigeables |
| **Configuration cible §3.1** (`E,F,I,UP,B,A,ARG,BLE,SIM,PLC0415,RUF,S,NPY,PD`, 88 colonnes), `ruff check .` | **293 erreurs, 138 auto-corrigeables** (dont 231 dans `mlexplainer/`). Principales : `E501` ×103 (83 dans le paquet), `UP006` ×47, `I001` ×32, `UP035` ×22, `UP045` ×18, `UP007` ×14 (annotations `typing.List/Optional` → `list`/`X \| None`, auto-corrigeables), `BLE001` ×7, `S110` ×5 (`except Exception: pass` dans `base_predictor.py:112-185`), `RUF012` ×4, `RUF001` ×6 |
| `ruff format --check .` | 35 fichiers à reformater : 27 `.py` (11 tests, 16 paquet) et **4 Markdown**, car ruff 0.17 formate aussi les blocs de code Python des `.md` (CLAUDE.md, `docs/*.md`) |

**Typage, ty 1.5.0 face à mypy 2.5.0** :

| Outil | Paquet | Tout le projet |
|---|---|---|
| `ty check` | **29 diagnostics** (dont 2 `import-not-found` pour transformers/torch, extra non installé) | 65 |
| `mypy --ignore-missing-imports` (+ pandas-stubs) | **19 erreurs** dans 8 fichiers | n/a |

Les deux outils trouvent de **vrais bugs**. Exemples : `explainers/shap/multilabel.py:206-211` passe un **tuple** à `ax.set_title()`, et le titre s'affiche donc sous forme de tuple ; `explainers/shap/wrapper.py:53` renvoie un `ndarray` alors que la fonction annonce un `DataFrame` ; `utils/quantiles.py:131` peut renvoyer `int | None` là où `int` est annoncé ; des `DataFrame` sont passés là où un `ndarray` est annoncé (`binary.py:256,302`).

---

## 2. Problèmes identifiés, par priorité

### 🔴 Bloquant

| # | Problème | Où | Correctif |
|---|---|---|---|
| B1 | **Import impossible depuis PyPI** : `streamlit` est importé au niveau module sans être déclaré. Toutes les versions 1.0.x sont touchées | `explainers/shap/binary.py:10`, `multilabel.py:10` | Import paresseux dans la branche `demo_mode` (`from streamlit import pyplot` juste avant `pyplot(fig)`) et extra `[streamlit]`. À terme (audit de code) : sortir l'affichage Streamlit de la bibliothèque et renvoyer les `Figure` |
| B2 | **Incompatibilité pandas 3** : les colonnes texte ont maintenant le dtype `str` et non plus `object`, donc `dtype == "object"` ne les détecte plus et les features texte sont **ignorées silencieusement**. `dtype in [int, float]` rate déjà `int32`/`float32` sous pandas 2 | `core/base_explainer.py:68-78`, `core/base_predictor.py:77,84` | `pd.api.types.is_numeric_dtype`, `is_string_dtype`/`is_object_dtype`, `isinstance(dtype, pd.CategoricalDtype)`. La logique de catégorisation est dupliquée entre les deux fichiers : la factoriser dans `utils/` |
| B3 | **`nb_min_quantiles` change de résultat sous pandas 3** (18 au lieu de 10, 10 au lieu de 9). Cause non isolée : probablement la boucle `qcut(…).value_counts(normalize=True)` et le filtrage des NaN | `utils/quantiles.py:44-58` | Analyser, puis corriger le code ou les valeurs attendues en documentant le changement de comportement |
| B4 | **Dépendances fausses** : scikit-learn n'est pas déclaré, alors que `xgboost`, `seaborn`, `pyarrow` et `coverage` sont imposés. Les plafonds `pandas<3`, `shap<0.48` et `pyarrow<20` bloquent les utilisateurs sur des versions de 2024-2025 | `pyproject.toml:10-19` | §3.1 : bornes basses testées, aucun plafond |
| B5 | **Publication dangereuse** : à chaque push sur `main`, sans test, avec un token longue durée. Le workflow de release se déclenche sur les PR non mergées et repose sur une action archivée | `publish.yaml`, `release.yml` | Release sur tag + Trusted Publishing (§3.3). Révoquer `PYPI_API_TOKEN` et `TEST_PYPI_API_TOKEN` |
| B6 | **CI non fonctionnelle et non représentative** : Poetry 1.7.1 face à un lock 2.1 (incompatibilité probable, non vérifiée faute de run récent), actions dépréciées, aucun lint sur les PR, aucun test sur `main`, mypy désactivé, aucun seuil de couverture | `unittests.yaml` | §3.2 |

### 🟠 Important

| # | Problème | Où | Correctif |
|---|---|---|---|
| I1 | Poetry et `[tool.setuptools] package-dir = {"" = "mlexplainer"}` incohérents : section ignorée par poetry-core, et fausse de toute façon | `pyproject.toml:49-50` (idem dans `docs/demo/pyproject.toml:43-44`) | Migration PEP 621 + uv (§3.1) |
| I2 | Python 3.11 bloque l'écosystème : shap ≥ 0.52, numpy ≥ 2.5, scikit-learn 1.10, xgboost ≥ 3.3 et scipy 1.18 exigent **Python ≥ 3.12**. SPEC 0 recommande même ≥ 3.13 à partir du T4 2026. Python 3.14 (oct. 2025) et 3.15 (oct. 2026) ne sont pas testés | `pyproject.toml:10`, `.python-version`, matrice CI | `requires-python = ">=3.12"`, matrice 3.12 → 3.15 (**décision mainteneur**) |
| I3 | Les tests échouent ou plantent sans les extras : import de `catboost`/`lightgbm` au niveau module (absent de cp315), `@patch("transformers.…")` sans transformers | `tests/test_binary_predictor.py:7-10`, `tests/test_multilabel_predictor.py:7-11`, `tests/test_text_explainer.py:290` | `pytest.importorskip("catboost")`, marqueur `llm` + `importorskip("transformers")` |
| I4 | `tests/test_suite.py` : **ré-exécute 86 tests en double** sous discover/pytest (238 au lieu de 152) et utilise `unittest.makeSuite`, **supprimé en Python 3.13** | `tests/test_suite.py:27-46` | Supprimer le fichier |
| I5 | Tests en `unittest` + `unittest.mock` (184 occurrences de `mock`/`patch`). La convention feedwren demande pytest + `monkeypatch` | `tests/` | pytest exécute déjà les `TestCase` tels quels : la migration vers pytest peut être **progressive** (non bloquante) |
| I6 | Les tests CatBoost écrivent `catboost_info/` dans le répertoire courant | tests predictors | `allow_writing_files=False` ou `train_dir=tmp_path` |
| I7 | Extra `llm` : `load_in_8bit=True` est passé directement à `from_pretrained`, alors que c'est déprécié depuis transformers 4.x en faveur de `BitsAndBytesConfig`. Le retrait en v5 n'a pas pu être confirmé dans les notes de version. `trust_remote_code=True` est codé en dur (exécution de code distant), et le message d'erreur conseille `poetry install --with llm` alors que `llm` est un extra | `interpretation/model_cache.py:58,75-89` | `quantization_config=BitsAndBytesConfig(load_in_8bit=True)`, `trust_remote_code` en paramètre (défaut `False`), message `pip install "mlexplainer[llm]"` |
| I8 | 12 Mo versionnés, dont 10,5 Mo de notebooks avec sorties, et `test.ipynb` à la racine | `notebooks/`, `test.ipynb` | Supprimer, ou vider les sorties et déplacer dans `docs/examples/` |
| I9 | Numéro de version recopié à la main (pyproject, `conf.py` en 1.0.1, démo) | `docs/source/conf.py:12` | Source unique : `pyproject.toml`. `__version__ = importlib.metadata.version("mlexplainer")` et `release = version("mlexplainer")` dans conf.py |
| I10 | RTD installe Poetry 1.7.1 et **torch** | `.readthedocs.yaml` | `method: uv` natif (§3.4) |
| I11 | `docs.yml` duplique le webhook RTD et `publish_testpypi.yaml` est mort | `.github/workflows/` | Supprimer les deux |
| I12 | Pas de `py.typed` : les annotations ne sont pas exploitables par les utilisateurs | `mlexplainer/` | Ajouter `mlexplainer/py.typed` (uv_build l'inclut automatiquement) |

### 🟢 Confort

| # | Problème | Correctif |
|---|---|---|
| C1 | `.DS_Store` non ignoré | `.gitignore` : `.DS_Store`, `catboost_info/` (déjà présent), `docs/_build/` (déjà présent) |
| C2 | Pas de dependabot ni de pre-commit | §3.5 |
| C3 | README minimal : pas d'exemple d'usage ni d'extras | Section Installation (`[streamlit]`, `[llm]`) et exemple Explainer/Predictor |
| C4 | `installation.rst` est faux (Poetry, `[dev]`) ; `predictors`/`interpretation` absents de Sphinx ; `_static` manquant | Mettre à jour et ajouter les `automodule` |
| C5 | Devcontainer cassé et figé en 3.11 | Image `python:3.12`, `postCreateCommand: uv sync --all-extras` (ou suppression si Codespaces n'est pas utilisé) |
| C6 | La démo est en Poetry avec un pyproject recopié | Projet uv dédié (§3.6) : Streamlit Cloud lit `uv.lock` en priorité |
| C7 | `CLAUDE.md` obsolète | Réécrire les sections Environnement, Qualité, Tests et CI sur le modèle de feedwren |
| C8 | Layout plat (`./mlexplainer`) : les tests importent le code source et non le paquet installé | `--import-mode=importlib` et un smoke test du wheel en CI suffisent. Le passage en `src/` est facultatif |
| C9 | Pas de CHANGELOG | Notes générées (`gh release create --generate-notes`) à partir des commits conventionnels, déjà utilisés |
| C10 | uv local en 0.12.22 (actuel : 0.13.17), qui ne connaît que la 3.15.0rc2 | `uv self update` |

---

## 3. Cible recommandée

### Choix structurants

- **uv seul** gestionnaire, `uv.lock` **versionné**. Pour une bibliothèque, le lock ne contraint pas les utilisateurs ; il rend la CI et le dev reproductibles. Les bornes utilisateur vivent dans `[project.dependencies]`.
- **Build backend : `uv_build`.** C'est le backend par défaut de `uv init --lib`. Il est le plus rapide, ne demande aucune configuration pour un paquet pur Python, valide strictement les métadonnées (PEP 621/639), inclut `py.typed`, et s'intègre à `uv version --bump`. Il a été validé ici : `uv build --no-sources` produit un wheel correct en layout plat avec `module-root = ""`. Contrepartie : il faut le borner (`<0.14`) et suivre ses montées de version (dependabot s'en charge). **Repli : `hatchling`** si un jour il faut un versionnement dynamique depuis git (`hatch-vcs`) ou des règles d'inclusion complexes.
- **Typage : ty**, bloquant en CI. Ses atouts : cohérence avec feedwren, vitesse, une 1.0 sortie le 2026-12-01, et sur ce code une détection au moins équivalente à mypy (29 diagnostics contre 19, avec les mêmes bugs réels trouvés). Réserves honnêtes : ty 1.x n'a que deux semaines et sort une version mineure tous les 2-3 jours, d'où un **épinglage par le lock** et des montées via dependabot ; et les utilisateurs d'une lib avec `py.typed` lancent surtout mypy ou pyright, que ty ne garantit pas de satisfaire. Si un utilisateur signale un problème de typage sous mypy, ajouter un job mypy **non bloquant**. mypy reste le repli si ty s'avère instable.
- **ruff** (check + format) remplace black, isort et pylint. Le jeu de règles est **explicite**, parce que le jeu par défaut de ruff a changé en 0.16/0.17.
- **pytest + pytest-cov** avec un seuil `--cov-fail-under` fixé à **60** (mesuré : 64 %), à relever progressivement et jamais à baisser.

### 3.1 `pyproject.toml` (prêt à l'emploi, validé par `uv lock`, `uv sync`, `uv build`, `ruff` et `ty`)

```toml
[project]
name = "mlexplainer"
version = "1.1.0"
description = "Model interpretability for tabular ML models, built on Shapley values (SHAP)."
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
authors = [{ name = "Zacharie Buisson", email = "zacharie.buisson@orange.fr" }]
requires-python = ">=3.12"
keywords = ["shap", "explainability", "interpretability", "machine-learning", "xai"]
classifiers = [
    "Development Status :: 5 - Production/Stable",
    "Intended Audience :: Science/Research",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Programming Language :: Python :: 3.15",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Typing :: Typed",
]
# Bornes basses = plus vieilles versions validées par le job CI "lowest-direct".
# Pas de borne haute : une lib ne doit pas empêcher ses utilisateurs de monter.
dependencies = [
    "matplotlib>=3.8",
    "numpy>=1.26",
    "pandas>=2.2",
    "scikit-learn>=1.4",
    "shap>=0.47",
]

[project.optional-dependencies]
# Affichage dans une app Streamlit (demo_mode=True).
streamlit = ["streamlit>=1.40"]
# Explications en langage naturel via un LLM local (mlexplainer.interpretation).
llm = [
    "accelerate>=1.1",
    "bitsandbytes>=0.45; sys_platform == 'linux'",
    "torch>=2.4",
    "transformers>=4.56",
]

[project.urls]
Homepage = "https://github.com/ZacharieBuisson1/mlexplainer"
Documentation = "https://mlexplainer.readthedocs.io/en/latest/"
Repository = "https://github.com/ZacharieBuisson1/mlexplainer"
Issues = "https://github.com/ZacharieBuisson1/mlexplainer/issues"
Changelog = "https://github.com/ZacharieBuisson1/mlexplainer/releases"

[dependency-groups]
# Modèles utilisés par les tests uniquement : jamais imposés aux utilisateurs.
test = [
    "pytest>=9.0",
    "pytest-cov>=7.0",
    "xgboost>=3.0",
    "lightgbm>=4.6",
    "catboost>=1.2.8; python_version < '3.15'",  # pas de wheel cp315 (déc. 2026)
]
lint = [
    "ruff>=0.17",
    "ty>=1.5",
]
docs = [
    "sphinx>=8.1",
    "sphinx-rtd-theme>=3.0",
    "sphinx-autodoc-typehints>=2.5",
]
dev = [
    { include-group = "test" },
    { include-group = "lint" },
    "ipykernel>=6.29",
]

[tool.uv]
default-groups = ["dev"]

[build-system]
requires = ["uv_build>=0.13.17,<0.14"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-root = ""  # layout plat : le paquet est ./mlexplainer (pas de src/)

[tool.ruff]
line-length = 88
target-version = "py312"
extend-exclude = [".claude", "notebooks", "*.ipynb"]

[tool.ruff.lint]
# E/F : pycodestyle/pyflakes. I : isort. UP : pyupgrade. B : bugbear. A : builtins masqués.
# ARG : arguments inutilisés. BLE : `except Exception` doit se justifier (noqa motivé).
# SIM : simplifications. PLC0415 : imports en tête, sauf extras optionnels (cf. per-file).
# RUF : règles ruff (dont RUF100, noqa inutiles). S : bandit. NPY / PD : numpy & pandas.
select = ["E", "F", "I", "UP", "B", "A", "ARG", "BLE", "SIM", "PLC0415", "RUF", "S", "NPY", "PD"]

[tool.ruff.lint.per-file-ignores]
# assert est l'idiome pytest ; les tests utilisent np.random.seed (NPY002) et des doubles
# aux signatures imposées.
"tests/**" = ["ARG", "PLC0415", "S", "NPY002"]
"docs/**" = ["S", "PLC0415", "E501"]
# Import paresseux volontaire de l'extra [llm] (transformers/torch).
"mlexplainer/interpretation/model_cache.py" = ["PLC0415"]

[tool.ruff.lint.isort]
known-first-party = ["mlexplainer"]

[tool.ty.environment]
python-version = "3.12"  # la plus basse supportée : ty vérifie contre elle

[tool.ty.src]
exclude = [".claude", "notebooks", "docs/demo"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = ["-ra", "--strict-markers", "--strict-config", "--import-mode=importlib"]
# Les FutureWarning (pandas/numpy) émis depuis notre code font échouer : on voit les
# dépréciations avant qu'elles ne deviennent des ruptures (cf. pandas 3).
filterwarnings = ["error::FutureWarning:mlexplainer.*"]
markers = ["llm: nécessite l'extra [llm] (transformers/torch)"]

[tool.coverage.run]
source = ["mlexplainer"]
branch = true

[tool.coverage.report]
show_missing = true
skip_covered = true
exclude_also = ["if TYPE_CHECKING:", "raise NotImplementedError", "@abstractmethod"]
```

Points d'attention :
- `.python-version` passe à `3.12`, et `poetry.lock` est supprimé dans la même PR que l'ajout de `uv.lock`.
- La ligne `streamlit` disparaît des groupes de dev : la CI vérifie ainsi que le paquet s'importe **sans** streamlit.
- RTD lance `uv sync --group docs`, ce qui installe aussi le groupe par défaut `dev`. C'est sans gravité (une minute de plus) ; sinon, utiliser l'override `build.jobs` du §3.4.
- Pour `pandas-stubs` : ty n'a pas donné un diagnostic de plus ou de moins avec ou sans. Ne l'ajouter qu'en cas de passage à mypy.

### 3.2 `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
    branches: [main]
    tags-ignore: ["**"]   # la release a son propre workflow
  pull_request:
  workflow_dispatch:
  workflow_call:          # réutilisé par release.yml avant publication

# PR : un groupe par ref, un nouveau push annule le run en cours.
# main : un groupe par commit, pour que chaque merge ait son propre run (cf. feedwren ADR 0001).
concurrency:
  group: ${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}

permissions:
  contents: read

jobs:
  quality:
    name: Lint, format, types, audit
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: "3.12"
          enable-cache: true
      - name: Lockfile à jour
        run: uv lock --locked
      - run: uv sync --locked
      - name: Lint (ruff), tout le projet, pas seulement le paquet
        run: uv run --no-sync ruff check .
      - name: Format (ruff)
        run: uv run --no-sync ruff format --check .
      - name: Types (ty), sans chemin : tests/ inclus
        run: uv run --no-sync ty check
      - name: Vulnérabilités (uv audit)
        # Exceptions : --ignore-until-fixed <ID> uniquement, datées et justifiées.
        run: uv audit --locked --preview-features audit-command

  test:
    name: test (${{ matrix.os }}, py${{ matrix.python }})
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest]
        python: ["3.12", "3.13", "3.14", "3.15"]
        include:  # extrêmes de la plage Python sur les autres OS
          - { os: macos-latest, python: "3.12" }
          - { os: macos-latest, python: "3.15" }
          - { os: windows-latest, python: "3.12" }
          - { os: windows-latest, python: "3.15" }
    defaults:
      run:
        shell: bash
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - name: OpenMP (xgboost/lightgbm sur macOS)
        if: runner.os == 'macOS'
        run: brew install libomp
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: ${{ matrix.python }}
          enable-cache: true
      - run: uv sync --locked --no-default-groups --group test
      - name: Tests + couverture (le seuil fait échouer ; à relever, jamais à baisser)
        run: uv run --no-sync pytest --cov --cov-report=term-missing --cov-fail-under=60

  test-lowest:
    name: test (bornes basses des dépendances)
    runs-on: ubuntu-latest
    env:
      # Indispensable au niveau job : sans lui, `uv run` re-résout en "highest"
      # et remonte silencieusement les versions (constaté pendant l'audit).
      UV_RESOLUTION: lowest-direct
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: "3.12"
      - name: Résolution aux bornes basses (pas de --locked : re-résolution voulue)
        run: uv sync --no-default-groups --group test
      - run: uv run --no-sync pytest -q

  build:
    name: Build + smoke test du wheel
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: "3.12"
      - run: uv build --no-sources
      - name: Le wheel et le sdist s'importent seuls (sans groupes de dev, sans extras)
        # Ce test aurait détecté la régression streamlit de la 1.0.x.
        run: |
          uv run --isolated --no-project --with dist/*.whl \
            python -c "import mlexplainer; print(mlexplainer.__version__)"
          uv run --isolated --no-project --with dist/*.tar.gz \
            python -c "import mlexplainer"
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9  # v7.0.2
        with:
          name: dist
          path: dist/

  docs:
    name: Docs (Sphinx)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: "3.14"   # Sphinx 9.2 exige Python >= 3.13
      - run: uv sync --locked --no-default-groups --group docs
      # Passer à `-W` une fois les 2 erreurs docutils et les warnings corrigés.
      - run: uv run --no-sync sphinx-build -b html --keep-going docs/source docs/_build/html
```

Notes :
- Les SHA ont été résolus le 2026-12-17 depuis les tags avec `gh api repos/<action>/commits/<tag>`. Épingler par SHA (comme feedwren pour les actions tierces) protège contre un tag déplacé ; dependabot les tient à jour (§3.5).
- La matrice compte 8 jobs de test plus 4 autres. Le repo est public, les minutes sont donc gratuites.
- Après la 1.1.0, macOS est sorti de `ci.yml` : les runners macOS restaient souvent plus d'une heure en file et bloquaient chaque PR, puis la release (qui rejoue `ci.yml`). Il tourne désormais dans `.github/workflows/macos.yml` (3.12 et 3.15), non bloquant, après chaque merge sur `main`, chaque semaine et à la demande, jamais sur une PR. Un échec y est corrigé dans une PR normale ; consulter `gh run list --workflow macos.yml` avant de tagger une release.
- `--preview-features audit-command` : vérifier, au moment de la migration, si `uv audit` est toujours en preview dans la version d'uv utilisée.

### 3.3 `.github/workflows/release.yml` (Trusted Publishing, déclenché par tag)

Convention de tag : **sans préfixe `v`**, pour rester cohérent avec les tags existants (`0.1.x`, `1.0.x`). Pour adopter `v1.1.0` comme feedwren et la doc uv, changer le filtre et la comparaison.

```yaml
name: Release

on:
  push:
    tags:
      - "[0-9]+.[0-9]+.[0-9]+"
      - "[0-9]+.[0-9]+.[0-9]+rc[0-9]+"

permissions:
  contents: read

jobs:
  ci:
    uses: ./.github/workflows/ci.yml   # toute la CI doit être verte sur le commit taggé

  build:
    needs: ci
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2
        with:
          python-version: "3.12"
      - name: Le tag correspond à la version du pyproject
        run: |
          v="$(uv version --short)"
          if [ "$v" != "$GITHUB_REF_NAME" ]; then
            echo "::error::tag $GITHUB_REF_NAME != version pyproject $v"; exit 1
          fi
      - run: uv build --no-sources
      - name: Smoke test
        run: uv run --isolated --no-project --with dist/*.whl python -c "import mlexplainer"
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9  # v7.0.2
        with:
          name: dist
          path: dist/

  publish:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: pypi                       # protéger l'environnement (reviewers requis, tags uniquement)
      url: https://pypi.org/p/mlexplainer
    permissions:
      id-token: write                  # OIDC : obligatoire pour Trusted Publishing, au niveau du job
    steps:
      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333  # v8.0.2
        with:
          name: dist
          path: dist/
      # Aucun token : PyPI fait confiance au couple (repo, workflow, environnement).
      # Les attestations PEP 740 sont générées par l'action.
      - uses: pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086  # v1.14.3

  github-release:
    needs: publish
    runs-on: ubuntu-latest
    permissions:
      contents: write
    steps:
      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333  # v8.0.2
        with:
          name: dist
          path: dist/
      - name: GitHub Release avec notes générées (pas d'action tierce)
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          gh release create "$GITHUB_REF_NAME" dist/* \
            --repo "$GITHUB_REPOSITORY" --verify-tag --generate-notes \
            $([[ "$GITHUB_REF_NAME" == *rc* ]] && echo --prerelease)
```

Mise en place, une seule fois :
1. Sur PyPI, dans *mlexplainer → Settings → Publishing → Add a new publisher (GitHub)* : owner `ZacharieBuisson1`, repo `mlexplainer`, workflow `release.yml`, environnement `pypi`.
2. Dans GitHub, sous *Settings → Environments → pypi* : *deployment tags* `[0-9]*` et, éventuellement, un *required reviewer*.
3. Après la première publication réussie, **révoquer** les tokens PyPI et TestPyPI, puis supprimer les secrets `PYPI_API_TOKEN`, `TEST_PYPI_API_TOKEN` et `READTHEDOCS_API_TOKEN`.
4. Supprimer `publish.yaml`, `publish_testpypi.yaml`, l'ancien `release.yml`, `docs.yml` et `unittests.yaml`.
5. Pour publier : `uv version --bump minor` (ou `patch`), puis PR et merge, puis `git tag 1.1.0 && git push origin 1.1.0`.

### 3.4 `.readthedocs.yaml`

```yaml
version: 2

build:
  os: ubuntu-24.04
  tools:
    python: "3.14"   # Sphinx 9.2 exige >= 3.13

python:
  install:
    - method: uv     # support natif RTD : équivaut à `uv sync --group docs` (utilise uv.lock)
      command: sync
      groups:
        - docs

sphinx:
  configuration: docs/source/conf.py
  # fail_on_warning: true   # à activer une fois les warnings corrigés
```

Si l'on veut éviter d'installer le groupe `dev` par défaut sur RTD, remplacer le bloc `python:` par un override `build.jobs` (`create_environment: uv venv "$READTHEDOCS_VIRTUALENV_PATH"` puis `install: UV_PROJECT_ENVIRONMENT="$READTHEDOCS_VIRTUALENV_PATH" uv sync --frozen --no-default-groups --group docs`). Activer aussi les *pull request previews* dans RTD, qui rendent `docs.yml` inutile.

Dans `docs/source/conf.py` :

```python
from importlib.metadata import version as _version
release = _version("mlexplainer")
version = ".".join(release.split(".")[:2])
```

### 3.5 Dependabot et pre-commit

`.github/dependabot.yml` :

```yaml
version: 2
updates:
  - package-ecosystem: uv
    directory: /
    schedule: { interval: weekly }
    groups:
      python-deps: { patterns: ["*"] }
  - package-ecosystem: uv
    directory: /docs/demo
    schedule: { interval: monthly }
  - package-ecosystem: github-actions
    directory: /
    schedule: { interval: monthly }
    groups:
      actions: { patterns: ["*"] }
```

Pour une lib, Dependabot ne doit **pas** remonter les bornes basses du pyproject : seul le lock doit bouger. Vérifier si l'écosystème `uv` accepte `versioning-strategy: lockfile-only` (non confirmé pendant l'audit) ; sinon, refuser les PR qui modifient `[project.dependencies]`.

`.pre-commit-config.yaml` (facultatif ; la CI reste l'autorité) :

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.7
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/astral-sh/uv-pre-commit
    rev: 0.13.17
    hooks:
      - id: uv-lock
```

### 3.6 Démo Streamlit (`docs/demo/pyproject.toml`)

```toml
[project]
name = "mlexplainer-demo"
version = "0"
requires-python = ">=3.12"
dependencies = [
    "mlexplainer[streamlit,llm]",   # retirer llm si les pages texte ne doivent pas charger de LLM
    "xgboost>=3.0",
]

[tool.uv]
package = false

[tool.uv.sources]
mlexplainer = { path = "../..", editable = true }
```

Committer `docs/demo/uv.lock`, que Streamlit Community Cloud lit en priorité. **Non vérifié** : que Streamlit Cloud résolve une source `path` hors du dossier de l'app. Si ce n'est pas le cas, dépendre de la version PyPI (`mlexplainer[streamlit]>=1.1`).

---

## 4. Plan de migration (une PR par étape)

| # | PR | Contenu | Effort | Risques |
|---|---|---|---|---|
| 0 | **Hotfix 1.0.3** *(facultatif, décision)* | Branche depuis le tag `1.0.2` : import paresseux de streamlit, retrait de `coverage` des dépendances. Python 3.11 et plafonds conservés. Publication manuelle (`uv build` + `uv publish` avec le token, encore valide) | 1 h | Faible. Sans ce hotfix, les utilisateurs en 3.11 resteront sur une 1.0.2 cassée, puisque 1.1.0 exigera 3.12 |
| 1 | Nettoyage du repo | Supprimer `test.ipynb` et les notebooks (ou vider leurs sorties) ; `.gitignore` (`.DS_Store`) ; supprimer `publish_testpypi.yaml` et `docs.yml` ; `git pull` de `main` en local | 30 min | Nul. L'historique garde les 10 Mo ; ne réécrire l'historique que si la taille gêne |
| 2 | **Poetry → uv + PEP 621** | pyproject §3.1, `uv.lock`, suppression de `poetry.lock`, `.python-version` en 3.12, dépendances corrigées (B4), extra `streamlit` + import paresseux (B1), `py.typed`, `__version__`, conf.py dynamique. **CI minimale** : jobs `test`, `test-lowest` et `build` du §3.2 (sans `quality`). Supprimer `unittests.yaml` | 3 h | Les utilisateurs qui obtenaient xgboost implicitement devront l'installer eux-mêmes (à signaler dans les notes de version). Les 5 tests pandas 3 rouges : soit cette PR borne temporairement `pandas<3` dans le groupe `test`, soit la PR 3 est fusionnée juste après |
| 3 | **Compatibilité pandas 3** | B2 et B3 : détection des dtypes via `pd.api.types`, factorisée ; enquête sur `nb_min_quantiles` ; tests int32/float32/`str`/`object` | 2–4 h | Changement de comportement : les colonnes int32/float32 deviennent « numériques », les colonnes `str` redeviennent « texte » |
| 4 | Tests vers pytest (partie bloquante) | Supprimer `tests/test_suite.py` ; `importorskip` (catboost, lightgbm, transformers) + marqueur `llm` ; `allow_writing_files=False` pour CatBoost. La conversion `unittest.mock` → `monkeypatch` se fera ensuite au fil de l'eau | 1–2 h | Faible |
| 5 | **ruff** | Config §3.1, `ruff check --fix` puis `ruff format` (commits séparés, ajoutés à `.git-blame-ignore-revs`), puis corrections manuelles des ~155 erreurs restantes (`E501`, `BLE001`/`S110` dans `base_predictor.py`, `RUF012`…). Ajouter `ruff check .` et `ruff format --check .` au job `quality`. Retirer black, isort et pylint | 3–5 h | Diff massif : à merger rapidement pour éviter les conflits |
| 6 | **ty** | Corriger les 29 diagnostics (dont les vrais bugs §1.5 : titre en tuple, type de retour du wrapper, `int \| None`) ; ajouter `ty check` à la CI | 3–4 h | Faible : il s'agit surtout d'annotations fausses. Le bug du titre est un correctif visible |
| 7 | Release et docs hébergées | `release.yml` §3.3, Trusted Publisher PyPI, environnement `pypi` protégé, révocation des tokens, suppression de `publish.yaml` et de l'ancien `release.yml`, `.readthedocs.yaml` §3.4, `uv audit` en CI, dependabot | 2 h | Faire une première release sur une `rc` (`1.1.0rc1`) pour valider la chaîne OIDC sans risque |
| 8 | Documentation | README (installation, extras, exemple), `installation.rst`, `automodule` des predictors et de l'interpretation, `_static`, démo en uv (§3.6), devcontainer, **réécriture de CLAUDE.md** (uv, ruff, ty, pytest, commandes CI exactes, à la manière de feedwren) | 3 h | Faible |
| 9 | Extra `llm` | I7 : `BitsAndBytesConfig`, `trust_remote_code` paramétrable, message d'erreur ; test de fumée réel facultatif (hors CI) avec un petit modèle | 1–2 h | Le support transformers 5 n'est validé que via des mocks |
| — | **Release 1.1.0** | `uv version 1.1.0`, puis tag `1.1.0rc1` (ou directement `1.1.0`) | — | — |

Total estimé : **2,5 à 3,5 jours**. Le chemin critique est 2 → 3 → 7 : il corrige la release cassée et rouvre la compatibilité. Les PR 5, 6 et 8 peuvent avancer en parallèle après la PR 2.

---

## 5. Numéro de version proposé : **1.1.0**

Justification au sens semver, où l'API publique est la référence :
- **API Python inchangée** : `BinaryMLExplainer`, `MultilabelMLExplainer`, `BinaryMLPredictor`, `MultilabelMLPredictor` et `ShapWrapper` gardent leurs signatures. Les correctifs B1 à B3 sont des **corrections** (import, détection des dtypes), pas des ruptures d'API.
- **Abandon de Python 3.11** : c'est une rupture de *compatibilité d'environnement*, pas d'API. L'écosystème scientifique (numpy, pandas, scikit-learn, shap) abandonne les versions de Python dans des versions mineures, et `Requires-Python` garantit que pip installera automatiquement la dernière 1.0.x compatible pour un utilisateur en 3.11. D'où l'intérêt du hotfix **1.0.3** (PR 0).
- **Dépendances retirées** (xgboost, seaborn, pyarrow, coverage) : aucun contrat de l'API ne les exposait. C'est à signaler en tête des notes de version (« installez xgboost vous-même si vous en dépendiez »).
- **Nouvelles capacités** (pandas 3, Python 3.13–3.15, `py.typed`, extra `[streamlit]`) : c'est ce qui justifie une version **mineure**.

**Passer en 2.0.0** si l'on embarque dans la même release les changements d'API qu'appellera probablement l'audit de code. Exemples : suppression de `demo_mode` et du couplage Streamlit, méthodes `explain()` qui renvoient des `Figure` au lieu d'appeler `plt.show()`, renommages. Recommandation : livrer **1.1.0** (modernisation seule), puis regrouper les ruptures d'API dans une **2.0.0**.

---

## 6. Décisions attendues du mainteneur

1. **Python minimum** : 3.12, recommandé (aligné sur shap ≥ 0.52, numpy 2.5, scikit-learn 1.10, xgboost ≥ 3.3) ; 3.13 si l'on suit SPEC 0 à la lettre ; ou maintien de 3.11, déconseillé parce que les utilisateurs 3.11 restent bloqués sur shap ≤ 0.51.
2. **Hotfix 1.0.3** pour les utilisateurs 3.11, ou simple *yank* des 1.0.x cassées sur PyPI.
3. **xgboost** : le retirer complètement des dépendances (recommandé : le paquet ne l'importe pas), ou en faire un extra `[xgboost]` de confort.
4. **Extra `llm`** : le garder dans le paquet, le sortir dans un paquet séparé (`mlexplainer-llm`) parce que torch et transformers dépassent largement le périmètre « SHAP tabulaire », ou le retirer. Dans tous les cas : `trust_remote_code` par défaut à `False`.
5. **Streamlit** : simple extra avec import paresseux (1.1.0), ou retrait complet du code de la lib (2.0.0).
6. **Tags** : garder `1.1.0` (continuité) ou passer à `v1.1.0` (convention feedwren/uv).
7. **Notebooks** : suppression, ou conservation sans sorties dans `docs/examples/` ; réécriture de l'historique ou non.
8. **ty ou mypy** : ty est recommandé, avec mypy en repli.

---

## Sources

Données vérifiées le 2026-12-17, sauf mention contraire.

- Métadonnées PyPI (versions, dates, `requires_python`, wheels) via l'API JSON `https://pypi.org/pypi/<paquet>/json` : shap, xgboost, numpy, pandas, matplotlib, seaborn, pyarrow, transformers, torch, accelerate, bitsandbytes, lightgbm, catboost, scikit-learn, scipy, sphinx, sphinx-rtd-theme, sphinx-autodoc-typehints, streamlit, ruff, ty, mypy, uv, uv-build, pytest, pytest-cov, coverage, pandas-stubs, hatchling, mlexplainer (`requires_dist` de la 1.0.2) — https://pypi.org/project/mlexplainer/
- Cycle de vie de Python (3.10 EOL 2026-10, 3.11 EOL 2027-10, 3.14 sortie 2025-10-07, 3.15 sortie 2026-10-09) : https://endoflife.date/api/python.json — https://endoflife.date/python
- SPEC 0 (calendrier de support minimal) : https://scientific-python.org/specs/spec-0000/
- pandas 3.0, nouveautés et ruptures (dtype `str` par défaut, Copy-on-Write, numpy ≥ 1.26) : https://pandas.pydata.org/docs/whatsnew/v3.0.0.html
- Versions des GitHub Actions et SHA : `gh api repos/{actions/checkout, actions/setup-python, astral-sh/setup-uv, pypa/gh-action-pypi-publish, actions/upload-artifact, actions/download-artifact}/releases/latest` ; `actions/create-release` archivée : https://github.com/actions/create-release
- Retrait de Node 20 sur les runners GitHub : https://github.blog/changelog/2026-09-24-node-20-is-no-longer-available-in-github-actions/ — https://github.blog/changelog/2026-03-19-deprecation-of-node-20-on-github-actions-runners/
- uv et GitHub Actions (matrice, cache, publication) : https://docs.astral.sh/uv/guides/integration/github/
- PyPI Trusted Publishing : https://docs.pypi.org/trusted-publishers/using-a-publisher/
- Read the Docs, `method: uv` et OS supportés : https://docs.readthedocs.com/platform/stable/config-file/v2.html — https://docs.readthedocs.com/platform/stable/build-customization.html
- Streamlit Community Cloud, fichiers de dépendances et précédence : https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- Jeu de règles par défaut de ruff élargi (0.16) : https://astral.sh/blog/ruff-v0.16.0 — https://docs.astral.sh/ruff/default-rules/ — note de version 0.17.0 (« Update the default rule set ») : https://newreleases.io/project/github/astral-sh/ruff/release/0.17.0
- transformers et bitsandbytes (`BitsAndBytesConfig`, dépréciation de `load_in_8bit` en argument direct) : https://huggingface.co/docs/transformers/v5.13.0/quantization/bitsandbytes — **le retrait effectif en v5 n'a pas pu être confirmé**
- Tags de pre-commit : `gh api repos/astral-sh/ruff-pre-commit/releases/latest` (v0.17.7), `gh api repos/astral-sh/uv-pre-commit/releases/latest` (0.13.17)

**Non vérifié** (à confirmer pendant la migration) : statut preview de `uv audit` dans uv 0.13 ; `versioning-strategy: lockfile-only` pour l'écosystème Dependabot `uv` ; source `path` dans un `uv.lock` sur Streamlit Cloud ; support de bitsandbytes hors Linux (marqueur conservé) ; échec réel de Poetry 1.7.1 face à un lock 2.1 (aucun run CI récent à consulter) ; cause exacte de l'écart `nb_min_quantiles` sous pandas 3.
