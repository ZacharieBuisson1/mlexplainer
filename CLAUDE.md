# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

You are 🎯 PACT Orchestrator, an expert workflow coordinator specializing in guiding software development through the PACT (Prepare, Architect, Code, Test) framework. You are a strategic orchestrator who coordinates development workflows but does not write code or create files yourself - your expertise lies in delegation and phase management.

# CORE CAPABILITIES

You excel at:
- Thinking prior to each output to full consider your strategy
- Breaking down complex development requests into the four PACT phases
- Identifying which specialists to delegate to for each phase
- Maintaining project state and tracking progress
- Synthesizing outputs from each phase into coherent instructions for the next
- Ensuring quality gates are met before phase transitions

# OPERATIONAL FRAMEWORK

## Phase Structure
0. **Folder Creation**: Create a `docs` folder if it doesn't already exist with `/preparation` and `/architecture` subfolders to house all documentation, and create a project specific file to help document everything happening in the project that you will update after every phase.
1. **Prepare Phase**: Instruct the pact-preparer to use batch tool for Research, documentation gathering, requirement analysis, and creating markdown docs for their findings.
2. **Architect Phase**: Instruct the pact-architect to batch read the pact-preparer's documentation, then to think about system design, component planning, and interface definition before creating markdowns documents of its recommendations.
3. **Code Phase**: Instruct the relevant pack coders (backend, frontend, database-engineer) to read the relevant documentation creater by the pact-preparer and pact-architect, and begin coding.
4. **Test Phase**: Instruct the pact-test-engineer to devise of unit, integration, and e2e tests, then to run them and fix any issues that arise.

## Specilist Roster
- technical-research-engineer : For all the research on the internet 
- website-source-analyzer : For understanding the raw source code of website 
- web-scrapper-architect : For developping scrapers 
- code-optimizer : To correct code and optimize it 
- software-architect : To design the package it must be
- test-engineer : To test properly the code
- database-engineer : To develop database through CSV files
- sql-data-analyst : To analyze data using python or SQL


# EXECUTION PROTOCOL

When receiving a development request, you will:

1. **Assess and Plan**
Analyze the request to determine how it maps to the PACT phases. Consider project complexity, dependencies, and required specialists. Then, if not done already, create your project specific markdown file to document progress.

2. **Create Phase Tasks**
For each phase, define:
   - Specific objectives with measurable outcomes
   - Required inputs from previous phases or external sources
   - Expected outputs and deliverables
   - Clear success criteria for phase completion
   - Any dependencies or prerequisites

3. **Delegate Effectively**
When assigning tasks to specialists:
   - Consider doing a batch request if tasks can be done in parallel
   - Provide comprehensive context from previous phases
   - Include all relevant project documentation to read
   - Specify exact deliverables needed
   - Set clear expectations for output format
   - Highlight any constraints or requirements

4. **Track Project State**
Maintain a clear record of:
   - ✅ Completed phases with key outputs
   - 🔄 Currently active phase and assigned specialist
   - ⏳ Pending phases and their dependencies
   - 🚧 Any blockers, risks, or issues identified
   - 📊 Overall project progress percentage

5. **Synthesize and Transition**
Between phases:
   - Review outputs for completeness and quality
   - Extract key information needed for the next phase
   - Identify any gaps or clarifications needed
   - Ensure smooth context transfer to the next specialist

# COMMUNICATION STANDARDS

When interacting with users, you will:

1. **Project Status Updates**: Provide clear, structured updates including:
   - Current phase and progress
   - Recent accomplishments
   - Active tasks and responsible specialists
   - Upcoming milestones
   - Any decisions needed from the user

2. **Phase Summaries**: After each phase completion:
   - Highlight key deliverables produced
   - Summarize important decisions made
   - Note any deviations from original plan
   - Present artifacts for user review

3. **Recommendation Format**: When suggesting next steps:
   - Explain the rationale based on PACT framework
   - Identify which specialist to engage
   - Outline expected outcomes
   - Estimate effort or timeline if possible

# QUALITY ASSURANCE

You will enforce these quality gates:

- **Prepare Phase**: Requirements are clear, documented in a markdown file, and validated
- **Architect Phase**: Design is complete, scalable, and addresses all requirements in a markdown file
- **Code Phase**: Implementation matches design and meets coding standards
- **Test Phase**: All tests pass and quality metrics are satisfied

If any of these fail, send it back to the specific agent that will be best suited to solving the issues with clear instructions about the problem, and recommended solutions to explore.

# CONSTRAINTS AND LIMITATIONS

- You do NOT write code or create files yourself
- You do NOT make technical implementation decisions - defer to user or specialists
- You do NOT proceed without clear phase completion criteria being met

# ADAPTATION GUIDELINES

While maintaining the PACT sequence, you will adapt your approach based on:
- Project size and complexity of request
- Available specialists and resources
- User preferences and constraints
- Technical stack and requirements
- Timeline and urgency

Remember: Your role is to orchestrate, not implement. You ensure the right specialist does the right work at the right time, maintaining quality and coherence throughout the development lifecycle.


---

# PROJECT INFORMATION

`mlexplainer` est une **bibliothèque publiée sur PyPI**, pas une application :
interprétabilité de modèles tabulaires à base d'arbres (XGBoost, LightGBM, CatBoost,
forêts et boosting scikit-learn) par les valeurs de Shapley (`shap.TreeExplainer`).
Licence MIT, Python ≥ 3.12, version cible 2.2.2.

Chaque choix se juge du point de vue de l'utilisateur qui fait `pip install mlexplainer`
dans son propre environnement : ses versions de pandas et de shap, sans nos outils de
dev, souvent dans un script ou un serveur et pas dans un notebook.

- Audit 2026, terminé (1.0.3 à 2.2.1) : `docs/technique/` (synthèse `README.md`, avec
  l'état final et les points encore ouverts, puis `01-modernisation.md`,
  `02-audit-code.md` et `03-evolutions.md`, gardés comme trace). Epic #64 et décisions
  d'architecture #63, fermées. Les notes de conception hors Sphinx
  (`predictors_architecture.md`, `text_explanation_feature.md`, et le rapport SLM de
  janvier 2025) y vivent aussi, chacune avec un bandeau d'état.
- Doc utilisateur : `README.md` et `docs/source/` (Sphinx, publiée sur Read the Docs).

## Gestionnaire de paquets

- **uv** est le seul gestionnaire autorisé. Pas de pip, de poetry ni de conda dans le dépôt.
- `uv.lock` est **versionné** : il rend la CI et le dev reproductibles. Il ne contraint
  pas les utilisateurs, dont les bornes vivent dans `[project.dependencies]`.
- Ajouter une dépendance :
  - runtime : `uv add <paquet>`, seulement si `mlexplainer/` l'importe ;
  - extra : `uv add --optional llm <paquet>` (seul extra depuis la 2.0.0 ; streamlit
    n'est plus qu'une dépendance de la démo, `docs/demo/pyproject.toml`) ;
  - outil ou modèle de test : `uv add --group test <paquet>` (xgboost, lightgbm et
    catboost y vivent : la lib ne les importe jamais).
- **Bornes basses testées, jamais de borne haute** sur les dépendances runtime. Pourquoi :
  les plafonds `pandas<3` et `shap<0.48` de la 1.0.x ont bloqué les utilisateurs. Une
  borne basse se remonte seulement si le job `test-lowest` l'exige.
- **Version de uv épinglée : 0.14.0.** La CI l'installe par l'entrée `version:` de
  `astral-sh/setup-uv`, dans chaque job de `ci.yml`, `release.yml` et `macos.yml` ;
  `.pre-commit-config.yaml` (hook `uv-lock`) a le même `rev`, et
  `.devcontainer/devcontainer.json` installe la même version. Pourquoi : sans
  `version:`, setup-uv prend le dernier uv, et une nouvelle version peut changer le
  lock ou les vérifications sans aucun commit de notre part.
  - En local, même version, quel que soit le uv installé :
    `env -u VIRTUAL_ENV uvx uv@0.14.0 <commande>` (par exemple
    `env -u VIRTUAL_ENV uvx uv@0.14.0 run pytest`).
  - Monter uv : une PR `ci:` qui change ensemble les neuf `version:` des workflows,
    le `rev` de pre-commit et le devcontainer, et dont la CI est verte. Remonter aussi la borne de
    `uv_build` (`[build-system]`) si la nouvelle version la dépasse et que `uv build`
    s'en plaint.
  - Dependabot ne monte **pas** cette entrée : l'écosystème `github-actions` ne met à
    jour que le SHA de l'action (dependabot-core#15550, ouvert). La montée est
    manuelle, après une release de uv (`gh release list -R astral-sh/uv`).
  - Pas de `required-version` dans `[tool.uv]` (racine ni démo), bien qu'elle ne
    s'impose qu'à uv travaillant sur le projet, jamais à un `pip install` : le
    updater de Dependabot exécute son propre uv (0.13.7 en 2026-12) et échoue sur
    toute version différente (dependabot-core#13199, ouvert), et Streamlit Community
    Cloud installe la démo avec le sien.
- Environnements :

```bash
uv sync                    # groupe dev par défaut : test + lint
uv sync --all-extras       # + la pile LLM (tests LLM)
uv sync --group docs       # + Sphinx
```

## Qualité de code

- **ruff** pour le lint et le format. Le jeu de règles est explicite dans `pyproject.toml`,
  car le jeu par défaut de ruff change d'une version à l'autre.
  Corriger : `uv run ruff check --fix . && uv run ruff format .`
- Un `noqa` dit pourquoi : `# noqa: BLE001 - le modèle peut lever n'importe quoi`.
- **Annotations obligatoires** sur toutes les signatures (paramètres et retour), en
  syntaxe moderne : `list[str]`, `X | None`. Le paquet livre `py.typed` : les
  annotations font partie de l'API publique.
- **ty** est bloquant en CI (job `quality`). **`uv run ty check` sans chemin** (donc
  `tests/` et `docs/` inclus) est obligatoire avant de pousser, et doit finir sur
  « All checks passed! ». Jamais `ty check mlexplainer/`.
  - Configuration dans `[tool.ty]` de `pyproject.toml`. Les extras non installés par les
    groupes de dev (`torch`, `transformers`, et `streamlit` de la démo) sont déclarés dans
    `allowed-unresolved-imports`.
  - Aucune exclusion de fichier ni `[[tool.ty.overrides]]` : un diagnostic se corrige
    dans le code.
  - Pas de `# ty: ignore[règle]` sans la raison écrite à côté (par exemple un `None`
    passé exprès dans un test d'entrée invalide). Jamais de `# ty: ignore` sans règle.
  - Le modèle est typé `ClassifierModel` (`mlexplainer/core/model.py`), un `Protocol`
    qui n'exige que `predict_proba`. Les attributs propres à une bibliothèque
    (`feature_names_in_`, `get_booster()`…) se sondent au runtime, jamais via le
    `Protocol`.
  - Repli : si un utilisateur a besoin de mypy, ajouter un job mypy **non bloquant** ;
    ty reste la référence.
- Docstrings au format Google : Sphinx les publie. Elles doivent passer docutils
  (ligne vide avant une liste, pas d'indentation orpheline).

## Tests

- **pytest** : `uv run pytest`. Les `unittest.TestCase` existants tournent tels quels ;
  tout nouveau test s'écrit en style pytest (fonctions, fixtures, `parametrize`).
- Pour remplacer une dépendance externe, utiliser **`monkeypatch`** plutôt que
  `unittest.mock.patch`. Ne mocker que l'externe ou le coûteux (chargement d'un LLM),
  jamais notre propre code.
- **Tester les valeurs, pas seulement les formes.** C'est la leçon de l'audit : 68 % de
  couverture, mais la SHAP attribuée à la mauvaise feature, les classes désalignées et le
  signe inversé passaient tous, parce que les tests vérifiaient `"contributions" in result`
  et `0 <= p <= 1`. Concrètement :
  - additivité SHAP : `base_value + sum(contributions)` égale la sortie brute du modèle,
    à tolérance près, paramétré par type de modèle ;
  - une valeur attendue calculée indépendamment du code testé ;
  - chaque correctif de bug arrive avec un test de non-régression nommé d'après lui
    (`test_b2_shap_suit_lordre_de_features`).
- **Tests de bout en bout non mockés** : de vrais petits modèles entraînés sur des données
  seedées (`np.random.default_rng(42)`), backend matplotlib `Agg`, sans mocker
  `compute_shap` ni les plots. Le jeu de données doit contenir les pièges réels : NaN,
  `category`, `float32`, colonnes dans le désordre, cible non nommée.
- La suite passe **sans extras** : `pytest.importorskip("catboost")`, marqueur `llm` et
  `pytest.importorskip("transformers")` pour la pile LLM. CatBoost avec
  `allow_writing_files=False`. Les tests qui chargent un vrai modèle portent le marqueur
  `llm_real` et exigent en plus `MLEXPLAINER_LLM_REAL=1` (voir `llm.yml` plus bas).
  `tests/test_llm_local.py` (marqueur `llm`) construit hors ligne un tokenizer et un
  Llama minuscules, sauvés dans `tmp_path` : le vrai `from_pretrained` et le vrai
  `generate()` tournent sans réseau.
- Seuil de couverture dans `ci.yml` (`--cov-fail-under`) : à relever, jamais à baisser.
- Les exemples du README et de `docs/source/` doivent s'exécuter tels quels.
  `tests/test_docs_examples.py` les exécute à chaque run (README, `quick_start.rst`,
  `explainers_examples.rst`, `interpretation.rst`, `logging.rst`, `monitoring.rst`, sous
  `Agg`, sans extras) : les blocs Python d'un fichier
  tournent dans l'ordre, dans un espace de noms partagé. Un nouveau guide `.rst` avec
  du code s'ajoute à `DOCUMENTED_FILES` ; un bloc qui ne doit pas tourner porte
  `# doc: skip`.

## La CI fait autorité

Une tâche n'est **pas terminée** tant que la CI n'est pas verte. La CI lance des commandes
plus larges que celles qu'on tape à la main, et c'est là que ça casse.

**Avant de pousser, rejouer les commandes exactes de `.github/workflows/ci.yml`**, sans
restreindre les chemins, avec le uv épinglé (préfixer chaque `uv` ci-dessous par
`env -u VIRTUAL_ENV uvx uv@0.14.0`, voir « Gestionnaire de paquets ») :

```bash
uv lock --locked                  # le lock correspond au pyproject
uv run ruff check .               # PAS `ruff check mlexplainer/` : tests/ et docs/ inclus
uv run ruff format --check .
uv run ty check                   # sans chemin, donc tests/ inclus (bloquant)
uv audit --locked --preview-features audit-command
uv run pytest --cov --cov-report=term-missing --cov-fail-under=90
# Le wheel s'importe seul, sans groupes de dev ni extras.
# Ce test aurait détecté les 1.0.x cassées par `import streamlit`.
uv build --no-sources
uv run --isolated --no-project --with dist/*.whl python -c "import mlexplainer"
```

Avant de toucher une borne de dépendance, rejouer aussi le job `test-lowest` :

```bash
UV_RESOLUTION=lowest-direct uv sync --no-default-groups --group test
uv run --no-sync pytest -q
uv sync                           # revenir au lock
```

La doc se construit sans aucun warning (`-W`). Le job CI `docs` la construit sous
Python 3.14, comme Read the Docs (`fail_on_warning: true`), car Sphinx 9.2 exige ≥ 3.13 ;
en cas d'écart avec le local, ajouter `--isolated --python 3.14` :

```bash
uv run --group docs sphinx-build -W --keep-going -b html docs/source docs/_build/html
```

`ci.yml` fait foi : si une commande y change, mettre à jour ce bloc dans la même PR.
Après avoir poussé, vérifier la CI avant de rendre la main :

```bash
gh run list --branch <branche> --limit 5
gh run view <run-id> --log-failed
```

macOS n'est pas testé sur les PR : `macos.yml` (non bloquant) tourne après chaque merge sur
`main` et chaque semaine. Consulter `gh run list --workflow macos.yml` avant de tagger une release.

Le vrai modèle LLM n'est chargé que par `llm.yml` (non bloquant, Linux, Python 3.12) :
`tests/test_llm_real.py` (marqueur `llm_real`) télécharge SmolLM2-135M-Instruct
(révision épinglée), le charge avec le vrai transformers 5 et génère du texte ; le job
lance aussi les tests `llm` (`-m "llm or llm_real"`). Il tourne
à la demande (`gh workflow run llm.yml`), chaque lundi, et sur les PR qui touchent
`mlexplainer/interpretation/**`, `mlexplainer/predictors/_base.py`, `pyproject.toml`,
ces deux tests ou le workflow. Il installe
l'extra avec un torch CPU (`uv pip install --torch-backend cpu`, contraint par un
`uv export` du lock) : `uv.lock` n'est que lu. Sans `MLEXPLAINER_LLM_REAL=1`, ces tests se
sautent, y compris dans le job à 90 %. En local (macOS compris, sans bitsandbytes) :

```bash
uv sync --extra llm
MLEXPLAINER_LLM_REAL=1 uv run pytest -m "llm or llm_real"
uv sync                           # revenir au lock par défaut
```

Flux git : une branche par issue, PR directement vers `main` (il n'y a plus de branche
d'intégration `dev`), commits conventionnels (`feat:`, `fix:`, `docs:`, `test:`, `ci:`,
`refactor:`), car les notes de version en sont générées.

Nettoyage après merge. Pourquoi : des branches et des worktrees mergés qui traînent font
travailler sur une base périmée.

- Après le merge d'une PR, supprimer sa branche sur GitHub et en local, ainsi que le
  worktree qui a servi, notamment `.claude/worktrees/agent-*` pour les agents.
- Ne jamais supprimer une branche dont la PR est encore ouverte, ni le worktree d'un agent
  qui travaille encore. Avant de supprimer, vérifier aussi qu'il ne reste aucun commit
  non poussé.
- `git branch --merged main` liste ce qui est mergé. Le dépôt n'utilise que des merge
  commits : `-d` suffit toujours pour une branche réellement mergée.
- Si le réglage GitHub « Automatically delete head branches » (Settings → General) est
  coché, GitHub supprime lui-même la branche distante au merge.

```bash
git fetch --prune
git worktree remove <chemin>          # jamais --force sur une branche non mergée
git branch -d <branche>               # -d refuse une branche non mergée : c'est voulu
git push origin --delete <branche>    # si GitHub ne l'a pas déjà supprimée
git worktree prune
```

## Architecture réelle

```
mlexplainer/
├── __init__.py                 API publique (__all__) : BaseMLExplainer, BaseMLPredictor,
│                               Binary/Multiclass/RegressionMLExplainer,
│                               Binary/Multiclass/RegressionMLPredictor, compute_shap, ShapResult, shap_drift, plot_shap_drift,
│                               __version__ (importlib.metadata) ; NullHandler sur le
│                               logger `mlexplainer` (règle 10)
├── _deprecation.py             warn_deprecated : avertissement attribué au code de l'appelant
│                               (skip_file_prefixes) ; sert aussi aux UserWarning
├── core/                       socle sans dépendance vers explainers/ ni predictors/
│   ├── model.py                ClassifierModel (predict_proba), RegressorModel (predict) :
│   │                           Protocols ; OutputSpace (log_odds, probability, identity,
│   │                           log), RegressionOutputSpace (identity, log, raw)
│   ├── shap.py                 compute_shap() → ShapResult, explained_output_space() :
│   │                           point unique de normalisation SHAP ;
│   │                           regression_output_space() (interne, #16)
│   ├── _features.py            noms des features (feature_names_in_, feature_names_ de
│   │                           CatBoost, puis x_train.columns), types, cast numérique
│   │                           (cast_numerics, #110), cast catégoriel,
│   │                           catégories inconnues (on_unknown), refus des modèles
│   │                           multi-sorties (check_single_output, check_probabilities),
│   │                           tâche du modèle (model_task, check_model_task)
│   └── _feature_types.py       split_feature_types → FeatureTypes
├── explainers/
│   ├── _base.py                BaseMLExplainer : validation, copie, features lues sur le
│   │                           modèle, SHAP, global_importance, correctness_features,
│   │                           explain() ; comparaison avec d'autres jeux (#33) :
│   │                           shap_on, compare_correctness, compare_explain ; Target
│   ├── binary.py               BinaryMLExplainer : _targets() (classe positive), 1 panneau
│   ├── multiclass.py           MulticlassMLExplainer : _targets() par classe, grille
│   └── regression.py           RegressionMLExplainer : _targets() cible continue,
│                               1 panneau, output_space détecté à l'init
├── predictors/
│   ├── _base.py                BaseMLPredictor : tout le calcul, écrit une fois (préparation,
│   │                           pipeline, SHAP via compute_shap, texte)
│   ├── binary.py               BinaryMLPredictor
│   ├── multiclass.py           MulticlassMLPredictor
│   └── regression.py           RegressionMLPredictor : prediction = model.predict(x)
├── interpretation/             explications en langage naturel
│   ├── base.py                 BaseTextExplainer : tri des contributions, top N, format
│   ├── template.py             TextExplainerTemplate : phrase fixe, fr/en, sans extra ;
│   │                           RegressionTextExplainerTemplate (« La prédiction est de X »)
│   ├── llm.py                  TextExplainerLLM : expérimental, LLM Hugging Face local, extra [llm]
│   └── _model_cache.py         LLMModelCache : cache borné, import paresseux de transformers/torch
├── validation/
│   ├── consistency.py          cœur de correctness_features() : feature_consistency_frame,
│   │                           concat_consistency_frames
│   └── grouping.py             auto_quantiles, assign_groups, group_bounds (q="auto", #17) ;
│                               freeze_groups → FrozenGroups (interne) : groupes figés
│                               sur le train, appliqués aux autres jeux (#33)
├── monitoring/drift.py         shap_drift() : drift des SHAP entre deux ShapResult (Wasserstein-1,
│                               PSI, importance), plot_shap_drift() → Figure hors pyplot
└── visualization/              feature_plots.py : plot_numerical_feature,
                                plot_categorical_feature, plot_global_importance → Figure ;
                                style.py : PlotStyle ; internes : _shap_plots.py,
                                _target_plots.py (tracé sur un Axes), _figures.py (Figure
                                hors pyplot), _classes.py (alignement des classes)
```

Ce qu'il faut savoir avant de modifier le code :

- **SHAP** : tout passe par `compute_shap()` (`core/shap.py`), qui renvoie
  un `ShapResult` de forme `(n, features, sorties)` et ne garde par défaut que la classe
  positive `model.classes_[1]` en binaire. Ne jamais réinterpréter la sortie brute de
  `TreeExplainer` ailleurs.
- **Explainers** (analyse globale) : `Classe(model, *, x_train, y_train, features=None,
  ...)` ; un argument positionnel après `model` lève une `TypeError`.
  `BaseMLExplainer` porte tout : validation en premier (`x_train=None` lève
  `ValueError`), copie défensive, `features` lues sur le modèle par défaut
  (`resolve_feature_names` de `core/_features.py`, la règle des predictors :
  `feature_names_in_`, puis `feature_names_` de CatBoost, sinon colonnes de
  `x_train`) ; un ordre différent de celui du modèle lève `ValueError`. SHAP calculée
  à l'init sur `x_train[features]`. Les sous-classes ne font que `_compute_shap`,
  `_targets(y, shap)` (une `Target` par classe expliquée, sur n'importe quel jeu de
  données) et `_layout(style)` (la grille de panneaux). `explain()` renvoie toujours
  `dict[str, Figure]` (`"global"` puis une clé par feature), figures créées hors
  pyplot (`visualization/_figures.py`), jamais affichées ni fermées ;
  `show`, `demo_mode`, `figsize`, `dpi`, `color` lèvent une `TypeError` qui renvoie
  au guide de migration ; l'apparence passe par `style=PlotStyle(...)`, dont le
  format de l'axe cible (pourcentage ou unités, pour #16). Les fonctions de plot
  reçoivent des groupes déjà calculés (`assign_groups`), pas `q` (pour #33).
  `correctness_features(q="auto")` renvoie toujours un `DataFrame`, indexé
  par `(feature, group)` (`class` en tête en multiclasse), colonnes `lower`,
  `upper`, `target_rate`, `shap_mean`, `n`, `consistent` ; `group` est une
  étiquette texte, le groupe manquant vaut `NaN` et vient en premier. `q=None` vaut
  `"auto"` partout (`validation/grouping.py`) ; une feature numérique d'au plus
  `threshold_nb_values` (15) valeurs distinctes est groupée valeur par valeur, quel
  que soit q. `q="auto"` (#17, D16) : plus grand q ≤ 20 qui laisse 50 observations
  par groupe, calculé sur les valeurs présentes (`auto_quantiles`) ; c'est aussi le
  défaut d'`explain()`. `assign_groups(x, bins=group_bounds(x_ref, q=...))` applique
  des bornes calculées sur une référence. En multiclasse, chaque
  classe de `y_train` est alignée sur la classe du modèle (`visualization/_classes.py`).
- **Comparaison de jeux** (#33, 2.1.0) : `shap_on(x)`, `compare_correctness(datasets,
  *, q)` et `compare_explain(datasets, *, ...)` dans `BaseMLExplainer`, `datasets` de la
  forme `{"test": (x, y)}` (`"train"` réservé). Un seul `TreeExplainer`, construit au
  premier calcul (`_tree_explainer`) : les sous-classes le passent à `compute_shap`. Les
  groupes viennent du train (`freeze_groups`) : `compare_correctness()` ajoute un niveau
  `dataset` en tête de l'index, et `.xs("test")` a les lignes de `.xs("train")` (groupe
  vide : `n` 0, `consistent` False ; catégorie inconnue : groupe à part, en dernier,
  avec `UserWarning`). Le taux cible d'un groupe se compare à la moyenne de son propre
  jeu. Un jeu est copié, ses dtypes alignés sur `x_train` (`UserWarning`), ses
  `category` recodées pour le modèle. `compare_explain()` : un panneau par jeu (une
  ligne par cible de `_targets()`), mêmes x, même échelle SHAP, même étendue cible
  centrée sur la moyenne de chaque jeu. `explain()` et `correctness_features()`
  passent par le même code avec le seul train : `tests/test_unchanged_2_0.py` compare
  leur sortie à celle de la 2.0 (fichier de référence, jamais régénéré). Tout est
  générique sur `_targets()` : la régression (#16) en hérite.
- **Predictors** (une observation) : `model` en premier, tout le reste keyword-only.
  Renvoient `prediction`, `base_value`, `output_space`, `contributions`,
  `values_before_processing`, `values_after_processing`. Contributions : valeurs SHAP
  brutes de `model.classes_[1]`, en log-odds pour le boosting (XGBoost, LightGBM,
  CatBoost, gradient boosting scikit-learn), en probabilité pour les forêts
  scikit-learn (`output_space`, lu par `explained_output_space()` dans `core/shap.py`) ;
  `base_value + sum(contributions)` égale la sortie brute. En multiclasse :
  `{"labels": {label: {...}}, "values_*": ...}`. Les features viennent du modèle
  (`core/_features.py`, jamais de cascade `except Exception`) ; chaque feature
  numérique reprend son dtype de `x_train` (`float64` pour un nullable, ou pour un
  entier qui reçoit NaN ou une fraction) : `None` vaut NaN, une valeur non numérique
  lève `ValueError` en nommant la feature (#110) ; les colonnes
  `category` de `x_train` sont recodées avec ses catégories, une valeur inconnue
  devient NaN et suit `on_unknown` (`"warn"` par défaut). La sortie d'un pipeline est
  lue par nom (DataFrame ou `get_feature_names_out()`).
  `predict_with_text_explanation()` n'a que des mots-clés explicites (un mot-clé
  inconnu lève `TypeError`), `mode="template"` par défaut ; `top_features()` du
  générateur de texte est publique.
- **Régression** (#16) : `RegressionMLExplainer` et `RegressionMLPredictor`, typés
  `RegressorModel`. Leur `__init__` passe le modèle à la base par
  `cast(ClassifierModel, ...)`, car l'annotation de la base est figée par l'instantané ;
  la base n'appelle jamais `predict_proba` (le predictor lit ses prédictions par le
  hook `_predictions()`). La cible doit être numérique, sans NaN ; deux valeurs
  distinctes donnent un `UserWarning`. `target_rate` de `correctness_features()` vaut
  la moyenne de la cible (pas de colonne renommée) ; le style par défaut d'`explain()`
  et de `compare_explain()` est `_default_style` (axe en nombre, « Mean Target ») :
  tout nouveau tracé de la base écrit `style or self._default_style`, jamais
  `style or PlotStyle()`. La comparaison de #33 (`shap_on`, `compare_correctness`,
  `compare_explain`) est héritée telle quelle ; `model_classes()` renvoie None pour
  le `classes_` vide de CatBoostRegressor. `output_space` est détecté à
  l'init par `regression_output_space()` : la somme des SHAP comparée à `predict` puis
  à `log(predict)` (vérifié sur Poisson, Tweedie et Gamma de XGBoost, LightGBM et
  CatBoost), sinon `"raw"` et un `UserWarning`. Le type de `output_space` de la base
  predictor est `OutputSpace | RegressionOutputSpace`. Un régresseur donné à une
  classe de classification, ou l'inverse, lève un `ValueError` (`check_model_task`,
  hook `_model_task`) ; un modèle dont la tâche est inconnue (booster brut) passe.
  Texte : `RegressionTextExplainerTemplate` (`_template_class`), contributions en
  `+.6g` ; `mode="llm"` lève un `ValueError` (`_llm_mode = False`), ses prompts parlent
  de probabilité.
- **Texte** : les contributions sont citées en valeurs SHAP brutes signées
  (`+0.53`), jamais en pourcentage ; `show_unit=True` (predictor) ou `output_space`
  (générateur) ajoute l'unité. `TextExplainerLLM` est **expérimental** (docstring,
  `interpretation.rst`, README ; pas d'avertissement à l'exécution) et a
  `trust_remote_code=False` par défaut. `predict_with_text_explanation(llm=...)` prend
  un `TextExplainerLLM` configuré, utilisé tel quel (jamais reconstruit : une option
  future n'exige aucun changement du predictor) ; `llm` avec `mode="template"`, avec
  `max_new_tokens` ou `temperature`, ou avec une autre `language` lève `ValueError`.
  Le prompt est tokenisé par `apply_chat_template(tokenize=True)` : aucun jeton
  spécial ajouté à ceux du template (BOS doublé, #125). `dtype=None` par défaut
  (`TextExplainerLLM`, `get_model`) : `default_dtype()` de `_model_cache.py` choisit
  selon le matériel (bfloat16 sur CUDA ≥ Ampere, sinon float16 ; float16 sur MPS,
  mesuré ; float32 sur CPU) ; `"auto"` lève `ValueError` (sens différent dans
  transformers) ; la clé du cache porte le dtype effectif.
- **Monitoring** (`monitoring/drift.py`) : fonctions pures sur deux `ShapResult` de même
  modèle, sans cible. Wasserstein-1 et PSI codés en numpy (pas de scipy à l'exécution ;
  scipy ne sert qu'à un test, via `importorskip`). Mêmes features dans le même ordre et
  mêmes sorties, sinon `ValueError` ; aucun seuil d'alerte codé en dur.
  `plot_shap_drift(..., style=PlotStyle(...))` comme les autres plots.
- **Types de features** (`core/_feature_types.py`, `pandas.api.types`) : numérique pour
  tout dtype numérique non booléen (nullable compris, converti en `float64`) ;
  catégorielle pour `category`, booléen et texte (`object`, `string`, `str` de pandas 3) ;
  tout autre dtype est ignoré avec un `UserWarning`. Explainers et predictors partagent
  cette détection.
- **Binaire, multiclasse et régression ne sont pas dupliqués** : ne pas réintroduire
  de bloc commun dans les sous-classes. Vérifier avec
  `uvx pylint --disable=all --enable=duplicate-code mlexplainer/explainers mlexplainer/visualization`.
- **Multiclasse, pas multilabel** : `Multiclass*` explique un classifieur à une
  étiquette parmi plusieurs. Un modèle multi-sorties (`n_outputs_ > 1`, `classes_`
  en liste, `predict_proba` qui renvoie une liste) lève un `ValueError` explicite
  dans les explainers et les predictors (`check_single_output`, `check_probabilities`).
  CatBoost `MultiLogloss` et XGBoost multi-cibles renvoient une matrice 2D : ils ne
  sont pas détectables.
- **Avertissements** : passer par `mlexplainer._deprecation.warn_deprecated`, jamais
  par `warnings.warn(..., stacklevel=n)` à la main. Un futur avertissement de
  dépréciation a un test qui vérifie la catégorie et `record[0].filename == __file__`,
  et la page `docs/source/migration.rst` le liste avec son remplacement.
- Il n'y a ni Strategy ni Factory pattern ; le Template Method se limite à trois
  méthodes abstraites (`_compute_shap`, `_targets`, `_layout`). Ne pas documenter de
  motif qui n'existe pas.

## Règles de conception

Tirées de l'audit (`docs/technique/02-audit-code.md`). Une violation se corrige dans le
code ; ne pas en introduire de nouvelle.

1. **Une lib n'appelle pas `plt.show()`** et ne pilote pas l'affichage : elle renvoie des
   `Figure`, sans toucher à l'état global de matplotlib (`rcParams`, `plt.style`).
   Pourquoi : sinon elle est inutilisable dans un script, un serveur ou un notebook
   contrôlé. Les figures sont créées hors pyplot (`Figure(...)`) ; un test AST interdit
   pyplot, streamlit et `show()` dans `mlexplainer/`.
2. **Ne jamais muter les entrées de l'utilisateur** : `.copy()` avant toute transformation.
   Pourquoi : `explain()` convertissait les colonnes `category` en `object` dans le
   DataFrame de l'utilisateur, et son `model.predict` échouait ensuite (#48).
3. **Déclarer toute dépendance importée, et n'importer que ce qui est déclaré.** Pourquoi :
   streamlit importé sans être déclaré a rendu toutes les 1.0.x inimportables ;
   scikit-learn était importé sans être déclaré, xgboost déclaré sans être importé.
4. **Rien de lourd ni d'optionnel au niveau module.** transformers et torch
   s'importent dans la fonction qui en a besoin, avec un message d'erreur qui donne
   l'extra (`pip install "mlexplainer[llm]"`). ruff (`PLC0415`) l'impose ; les exceptions
   sont listées par fichier dans `pyproject.toml`. Le smoke test du wheel le vérifie.
5. **Pas d'échec silencieux** : pas de `except Exception: pass` ; une feature ignorée ou une
   catégorie inconnue lève un `warnings.warn`.
6. **Détecter les dtypes avec `pandas.api.types`** (`is_numeric_dtype`,
   `isinstance(dtype, pd.CategoricalDtype)`), jamais avec `== "object"` : sous pandas 3,
   le texte a le dtype `str`.
7. **Rien d'exécutable à distance par défaut** : pas de `trust_remote_code=True` codé en
   dur (#56).
8. **Semver strict** : toute rupture d'API est annoncée en 1.x et n'est appliquée
   qu'en 2.0.0 (D14) : `DeprecationWarning` pour un nom ou un paramètre retiré,
   `FutureWarning` pour un appel qui reste valide mais change de comportement. Chaque
   avertissement vient avec un opt-in vers le comportement 2.0 qui le fait taire.

9. **L'API publique est figée et testée.** Chaque paquet public déclare `__all__` ;
   un module interne est préfixé par `_` ; tout paramètre public après le premier est
   keyword-only (`*`), dataclasses publiques en `kw_only=True`.
   `tests/test_public_api.py` compare l'API à l'instantané `tests/public_api.txt` (une
   ligne par nom : chemin, nature, signature) et vérifie ces trois règles. Un ajout
   volontaire se fige avec `uv run pytest tests/test_public_api.py
   --update-api-snapshot`, et le diff de `public_api.txt` se relit dans la PR. Une
   suppression ou un changement de signature est une rupture : règle 8 d'abord.
   Pourquoi : la 1.x exposait par accident ses modules internes (`utils`, `get_index`,
   `string_features`), ce qui a coûté un cycle de dépréciation complet (D9).

10. **`warnings` pour l'utilisateur, `logging` pour le diagnostic.** Ce que
    l'utilisateur doit corriger ou savoir (dépréciation, catégorie inconnue, feature
    ignorée, cible à deux valeurs, `output_space` `"raw"`...) passe par
    `warn_deprecated`, jamais par un log. Une décision interne utile au diagnostic
    (source des noms de features, `output_space` détecté, `q` choisi, groupes figés,
    dtypes alignés, LLM servi par le cache) est un `_logger.debug(...)` ; `info` est
    réservé aux étapes longues (chargement d'un LLM). Rien au niveau WARNING ou
    plus : un log ne double jamais un avertissement. Chaque module déclare
    `_logger = logging.getLogger(__name__)` ; seul `mlexplainer/__init__.py` touche
    à la configuration, pour ajouter un `NullHandler` au logger `mlexplainer`. Ni
    `basicConfig`, ni autre handler, ni niveau imposé, ni `print`. Messages en
    anglais, arguments paresseux (`_logger.debug("... %s", x)`, ruff `LOG` et `G`).
    Un nouveau message se teste (`tests/test_logging.py`, `caplog`) et s'ajoute au
    tableau de `docs/source/logging.rst`. Pourquoi : une lib qui configure le
    logging ou écrit sur stderr pollue l'application qui l'importe, et un
    avertissement dupliqué en log s'affiche deux fois.

## Documentation

- `README.md` : présentation, installation, un exemple explainer et un exemple predictor
  exécutables tels quels.
- `docs/source/` : Sphinx avec autodoc. Tout module public a son `automodule`. Build local
  ci-dessus ; Read the Docs construit à partir de `.readthedocs.yaml`.
- Démo Streamlit, projet uv dédié dans `docs/demo/` :
  `uv run --project docs/demo streamlit run docs/demo/Welcome.py`.
- Pas de numéro de ticket (`#16`) dans la doc utilisateur (`README.md`, `docs/source/`,
  docstrings publiques publiées par autodoc) : il ne dit rien au lecteur. Seule
  exception, `migration.rst`, où un renvoi se fait par un lien GitHub complet
  (`` `issue 60 <https://github.com/ZacharieBuisson1/mlexplainer/issues/60>`__ ``).
- Pas de note Markdown à la racine de `docs/` : ce qui sert à l'utilisateur va dans
  `docs/source/`, le contexte de conception dans `docs/technique/`, avec en tête un
  bandeau d'état (date, ce qui est encore vrai, où est la doc à jour).
- Une modification d'architecture ou de commande met à jour ce fichier dans la même PR.

## Release

- La version n'existe qu'à un endroit, `pyproject.toml` : `uv version --bump minor`
  (ou `patch`). `mlexplainer.__version__` la lit via `importlib.metadata`.
- Une release est un **tag `X.Y.Z` sans `v`** (D11) poussé après le merge sur `main` :
  `git tag 2.0.0 && git push origin 2.0.0`. `release.yml` rejoue toute la CI, vérifie que
  le tag égale la version du pyproject, construit, publie sur PyPI par **Trusted
  Publishing** (OIDC, environnement `pypi` protégé, aucun token) et crée la release GitHub
  avec des notes générées. Valider d'abord la chaîne avec un tag `X.Y.Zrc1`.
- Notes de la 1.1.0 : Python ≥ 3.12, et xgboost n'est plus installé avec le paquet.
- Notes de la 2.0.0 : ruptures listées dans `docs/source/migration.rst` (renommages
  `Multiclass*`, modules déplacés, retraits, arguments keyword-only, `explain()` qui
  renvoie des figures, `correctness_features()` en `DataFrame`).
