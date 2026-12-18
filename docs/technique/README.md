# Audit technique de `mlexplainer` : synthèse

> Date : 2026-12-17 · Branche auditée : `dev` (commit `3075d63`, même contenu que la 1.0.2 publiée)
> Mise à jour : 2026-12-18, état final après la 2.2.1. L'epic #64 et les décisions #63 sont fermées.

## 0. État final (2026-12-18)

**L'audit est soldé.** Tous les tickets des jalons sont fermés, et huit versions sont publiées sur PyPI par Trusted Publishing. Les sections 1 à 4 ci-dessous gardent le constat et le plan d'origine comme trace historique : on y a seulement ajouté, pour chaque point, le ticket qui l'a traité. La section 5 donne le statut final des points restés non vérifiés.

| Version | Date (Paris) | Contenu | Tickets |
|---|---|---|---|
| 1.0.3 | 2026-12-17 | Hotfix : import paresseux de streamlit, `coverage` retiré des dépendances | #40 |
| 1.1.0 | 2026-12-17 | uv et PEP 621, ruff, ty bloquant, pytest, Trusted Publishing ; correctifs critiques ; `compute_shap` ; module LLM sécurisé | #41 à #58, #82 |
| 1.2.0 | 2026-12-17 | Dépréciations et opt-in de la 2.0, `q="auto"`, `shap_drift()`, docstrings sous `sphinx -W` | #89, #17, #34, #86, #90 |
| 2.0.0 | 2026-12-17 | Ruptures d'API : validation en `DataFrame`, base commune des explainers, predictors unifiés, `Multiclass*`, API publique figée | #59, #60, #61, #62 |
| 2.0.1 | 2026-12-18 | Liens de documentation vers `/en/stable/`, seuil de couverture à 90 % | PR #103, #104 |
| 2.1.0 | 2026-12-18 | Comparaison du train avec d'autres jeux étiquetés | #33 |
| 2.2.0 | 2026-12-18 | Régression | #16 |
| 2.2.1 | 2026-12-18 | `None` dans une feature numérique d'une observation | #110 |

Dates : publication de la release GitHub (`gh release list`), en heure de Paris ; la 2.0.1 est sortie le 2026-12-18 à 00 h 30. Les tickets #14 (doublon de #59) et #18 (soldé par #55) sont fermés sans release. Le détail des jalons 3 à 6 (1.2.0 à 2.2.0) est dans [03-evolutions.md](03-evolutions.md).

Reste ouvert, hors du périmètre de l'audit : #113 (exemples de régression dans la démo Streamlit). Un point de la section 5 reste à vérifier : le déploiement de la démo sur Streamlit Community Cloud. Transformers 5 avec un vrai modèle est vérifié par le workflow `llm.yml` (#120).

Cette synthèse s'appuie sur deux documents détaillés :

- [01-modernisation.md](01-modernisation.md) : packaging, dépendances, outillage qualité, CI/CD, docs.
- [02-audit-code.md](02-audit-code.md) : bugs, redondance, complexité, tests.

Un troisième document prend le relais après la 1.1.0 :

- [03-evolutions.md](03-evolutions.md) : audit des tickets ouverts en 2025, dette de dépréciation, feuille de route 1.2.0 → 2.2.0.

Trois notes de conception, sorties de `docs/` pour la 2.2.2 (hors Sphinx ; chacune porte en tête un bandeau d'état) :

- [predictors_architecture.md](predictors_architecture.md) : architecture et décisions des predictors.
- [text_explanation_feature.md](text_explanation_feature.md) : explications en texte, modes template et LLM.
- [SLM_Research_Report_2025.md](SLM_Research_Report_2025.md) : choix du petit modèle de langage (janvier 2025, historique).

Les identifiants de ce document renvoient à ces deux fichiers. Par exemple, `01-B1` est le constat B1 de `01-modernisation.md`, et `02-C2` le constat C2 de `02-audit-code.md`.

---

## 1. Verdict

- **Toutes les versions 1.0.x publiées sur PyPI sont inutilisables.** Après `pip install mlexplainer`, `import mlexplainer` échoue avec `ModuleNotFoundError: streamlit`. Les deux audits l'ont reproduit dans un environnement vierge.
- **Le code obtient 5/10.** L'arborescence est saine, les docstrings complètes et la complexité moyenne faible (radon A, 4,6). Mais le cœur du produit contient des **bugs silencieux** : la SHAP est attribuée à la mauvaise feature, les classes sont désalignées en multiclasse, le signe est inversé pour les modèles scikit-learn. Les tests ne les voient pas, car ils vérifient la forme des sorties et jamais leurs valeurs.
- **L'outillage date de 2025.** On y trouve Poetry 1.7.1 face à un lock Poetry 2.1, des actions GitHub dépréciées, une publication PyPI par token à chaque push sur `main` sans aucun test, et mypy désactivé. Les plafonds de dépendances (`pandas<3`, `shap<0.48`) bloquent les utilisateurs, et pandas 3 casse la détection des features texte.
- **Le chantier reste court**, car le code est petit (≈3 000 lignes). Une 1.1.0 sans rupture d'API, avec l'outillage modernisé (uv, ruff, ty, pytest, Trusted Publishing) et les bugs corrigés, prendrait environ **6 à 8 jours**. Il faut compter **4 à 6 jours** de plus pour une 2.0.0 qui assainit l'API.
  *Réalisé : la 1.1.0 et la 2.0.0 sont sorties le 2026-12-17, les 2.1.0 à 2.2.1 le 2026-12-18 (§0).*

---

## 2. Problèmes principaux (dédupliqués)

| Sév. | Problème | Impact | Réf. | Traité par |
|---|---|---|---|---|
| 🔴 | `streamlit` est importé au niveau module mais pas déclaré | `import mlexplainer` impossible sur une installation propre, dans toutes les 1.0.x | 01-B1, 02-B1 · `explainers/shap/binary.py:10`, `multilabel.py:10` | #40 (1.0.3), #42 (1.1.0) ; extra retiré en 2.0.0 (#60) |
| 🔴 | La SHAP est indexée sur les colonnes de `x_train` au lieu de `features` | Résultat faux sans erreur, ou `IndexError` | 02-B2 · `binary.py:137`, `shap_plots.py:154` | #46 (1.1.0) |
| 🔴 | Multiclasse : l'ordre de `y.unique()` diffère de celui de `model.classes_` | La SHAP d'une classe est comparée au taux cible d'une autre ; `correctness_features()` renvoie surtout `False` | 02-B3 | #47 (1.1.0) |
| 🔴 | `BinaryMLPredictor` renvoie la classe 0 pour les modèles scikit-learn | Signe des contributions inversé (RandomForest, etc.) | 02-B4 | #54, #53 (1.1.0) |
| 🔴 | `correctness_features()` : quantiles recalculés différemment de `group_values`, et `q=None` crée un groupe par valeur | Validation fausse dès qu'il y a des NaN, inutilisable par défaut | 02-B5 · `validation/feature_interpretation.py:15` | #52 (1.1.0), #17 (1.2.0), #59 (2.0.0) |
| 🔴 | Détection des dtypes par `== "object"` et `in [int, float]` | Sous pandas 3, les features texte sont ignorées sans erreur. `int32`, `float32` et `bool` le sont déjà sous pandas 2 | 01-B2, 02-B7 · `core/base_explainer.py:68-78`, `core/base_predictor.py:77,84` | #45 (1.1.0) |
| 🔴 | `nb_min_quantiles` change de résultat sous pandas 3 (cause non isolée) | Découpage en quantiles différent selon la version de pandas | 01-B3 · `utils/quantiles.py:44-58` | #45 (1.1.0), cause isolée (§5) |
| 🔴 | Dépendances déclarées ≠ imports. scikit-learn n'est pas déclaré ; xgboost, seaborn, pyarrow et coverage sont imposés sans être importés ; plafonds serrés | Installations lourdes et utilisateurs bloqués sur des versions de 2024-2025 | 01-B4 · `pyproject.toml:10-19` | #42 (1.1.0) |
| 🔴 | Publication PyPI à chaque push sur `main`, sans test, avec un token longue durée. `release.yml` part sur les PR non mergées | Risque de publier une version cassée, ce qui est arrivé | 01-B5 · `publish.yaml`, `release.yml` | #41, #57 (1.1.0) |
| 🔴 | CI non représentative : Poetry 1.7.1, actions v3/v4 (Node 20 retiré), lint à 7.5, mypy commenté, aucun seuil de couverture | La CI ne protège de rien | 01-B6 · `unittests.yaml` | #42, #44, #55, #57 (1.1.0) ; seuil de couverture à 90 % en 2.0.1 (PR #104) |
| 🟠 | `explain()` modifie le DataFrame de l'utilisateur (category → object) | `model.predict` échoue ensuite chez l'utilisateur | 02-B6 | #48 (1.1.0) |
| 🟠 | Contributions en log-odds affichées comme des pourcentages, `base_value` absent de la sortie | Texte trompeur (« +525 % »), additivité non vérifiable | 02-B9 | #56 (1.1.0), #89 (1.2.0), #61 (2.0.0) |
| 🟠 | `trust_remote_code=True` codé en dur, `load_in_8bit` déprécié | Exécution de code distant lors du chargement du LLM | 01-I7, 02-B14 · `interpretation/model_cache.py` | #56 (1.1.0) |
| 🟠 | Binaire et multilabel dupliqués (explainers, predictors, plots) ; trois normalisations SHAP divergentes | Source directe des bugs 02-B2 à B4, avec environ 150 lignes dupliquées | 02-C1, 02-C2, 02-C6 | #53 (1.1.0), #60, #61 (2.0.0) |
| 🟠 | La lib pilote l'affichage (`plt.show()`, état global matplotlib, `demo_mode` streamlit) | Inutilisable proprement dans un script, un serveur ou un notebook contrôlé | 02-C3, 02-C4 | #60 (2.0.0) |
| 🟠 | Tests : 86 exécutés en double (`test_suite.py`, `makeSuite` supprimé en 3.13), plots mockés (14-15 % de couverture), tests supprimés à tort au dernier commit | Faux sentiment de sécurité : 68 % de couverture, presque rien sur les valeurs | 01-I3, 01-I4, 02-T1 à T3 | #43 (1.1.0) |
| 🟠 | Python 3.11 bloque l'écosystème : shap ≥ 0.52, numpy ≥ 2.5 et scikit-learn 1.10 exigent 3.12 | Aucune montée de version possible | 01-I2 | #42 (1.1.0) |
| 🟢 | 10,5 Mo de notebooks versionnés, `.DS_Store`, CLAUDE.md, README et `installation.rst` obsolètes | Repo lourd, documentation trompeuse | 01-I8, 01-C1 à C7, 02-§6 | #41, #58 (1.1.0) |

---

## 3. Feuille de route unifiée

**Ordre retenu : l'outillage d'abord, les correctifs ensuite.** La CI actuelle ne valide rien. On remet donc d'abord en place uv, une CI minimale et ruff, en quelques heures. Chaque correctif de bug arrive ensuite avec son test de non-régression, sur une base déjà formatée et sans conflit de diff massif. La seule exception est le bug streamlit (01-B1, 02-B1), corrigé dans la PR de migration elle-même, car le smoke test du wheel l'exige.

### Jalon 0 : hotfix 1.0.3 (facultatif, environ 1 h) : ✅ livré

> Publiée sur PyPI le 2026-12-17 (#40).

À partir du tag `1.0.2` : import paresseux de streamlit et retrait de `coverage` des dépendances. On garde Python 3.11 et la publication manuelle. Cette version rend une release importable aux utilisateurs restés en 3.11 (01 §4, PR 0).

### Jalon 1 : 1.1.0, sans rupture d'API (environ 6 à 8 jours) : ✅ livré

> Publiée sur PyPI le 2026-12-17 (#41 à #57). #58 a été fermé avec son inventaire ; son reliquat (#90) et #86 sont sortis en 1.2.0. Les `DeprecationWarning` prévus pour la 2.0.0, absents de la 1.1.0, ont été livrés en 1.2.0 (#89) : voir [03-evolutions.md](03-evolutions.md) §3.

| # | PR | Contenu | Source | Effort |
|---|---|---|---|---|
| 1 | Nettoyage du repo | Notebooks, `test.ipynb`, `.gitignore`, suppression de `docs.yml` et `publish_testpypi.yaml` | 01 PR 1 | 30 min |
| 2 | **Poetry → uv + PEP 621** | pyproject 01 §3.1, `uv.lock`, dépendances corrigées, extra `[streamlit]` et import paresseux (B1), `py.typed`, `__version__`, CI minimale (`test`, `test-lowest`, `build` avec smoke test du wheel). Borne temporaire `pandas<3` dans le groupe `test` | 01 PR 2 | 3 h |
| 3 | Tests exécutables partout | Suppression de `test_suite.py` et du hack `sys.path`, `importorskip` (catboost, lightgbm, transformers), `allow_writing_files=False`, restauration des tests supprimés (T3) | 01 PR 4, 02 PR 4 (partie) | 2 h |
| 4 | **ruff** | `--fix` puis `format` dans des commits séparés, ajoutés à `.git-blame-ignore-revs`, puis environ 155 corrections manuelles ; job `quality` | 01 PR 5 | 3–5 h |
| 5 | **Types de features / pandas 3** | `pandas.api.types`, factorisation explainer/predictor, `warnings.warn` sur les features ignorées, enquête `nb_min_quantiles`. Retrait de la borne `pandas<3` | 01 PR 3, 02 PR 3 | 0,5 j |
| 6 | **Correctifs critiques** | 02-B2, B3, B6, B8, B10, B12, chacun avec un test de non-régression sur les **valeurs** | 02 PR 1 | 1 j |
| 7 | **Normalisation SHAP** | `compute_shap`/`ShapResult` (02-C2), correction de B4, tests d'additivité paramétrés par modèle. `ShapWrapper` reste en façade dépréciée | 02 PR 2 | 1 j |
| 8 | **ty** | Correction des diagnostics restants (29 avant les PR 5 à 7), `ty check` bloquant | 01 PR 6 | 3–4 h |
| 9 | Module LLM / interprétation | `BitsAndBytesConfig`, `trust_remote_code=False` paramétrable, cache (02-C8), prompt et `top_n` (02-C9), unités des pourcentages | 01 PR 9, 02 PR 8 | 0,5 j |
| 10 | Chaîne de release | `release.yml` sur tag avec Trusted Publishing, environnement `pypi` protégé, révocation des tokens, RTD en uv, `uv audit`, dependabot | 01 PR 7 | 2 h |
| 11 | Docs et hygiène | README, Sphinx, démo en uv, devcontainer, code mort (02 §3.3), **réécriture de CLAUDE.md** sur le modèle de feedwren | 01 PR 8, 02 PR 9 | 0,5 j |
| — | Release | Tag `1.1.0rc1` pour valider la chaîne OIDC, puis `1.1.0`. Notes de version : « installez xgboost vous-même », Python ≥ 3.12 | — | — |

Les PR 2 à 7 forment le chemin critique. Les PR 9 et 11 peuvent avancer en parallèle dès la PR 4.

### Jalon 2 : 2.0.0, ruptures d'API (environ 4 à 6 jours) : ✅ livré

> Publiée sur PyPI le 2026-12-17 (#59 à #62), précédée de la 1.2.0 de transition (#89), qui a livré les avertissements et l'opt-in de chaque rupture. Correspondance : PR 12 → #59, PR 13 → #60, PR 14 → #61, renommages → #62. Suivie de la 2.1.0 (#33) et de la 2.2.0 (#16) le 2026-12-18 : voir [03-evolutions.md](03-evolutions.md) §0 et §4.

| # | PR | Contenu | Source | Effort |
|---|---|---|---|---|
| 12 | Validation | Réécriture par `groupby` (02-C5, ≈190 → ≈40 lignes), retour en DataFrame, `q=None` adaptatif (D8) | 02 PR 5 | M |
| 13 | Explainers et plots | Base commune binaire/multiclasse (02-C1), `explain()` renvoie les figures sans `plt.show()`, suppression de `demo_mode`, `PlotStyle` (02-C3, C4), adaptation de la démo | 02 PR 6 | L |
| 14 | Predictors | Hiérarchie unifiée (02-C6, C7), `base_value` et `output_space` (02-B9), catégories inconnues (02-B11), sortie multiclasse restructurée | 02 PR 7 | M |
| — | Renommages et signatures | Multilabel → Multiclass avec alias dépréciés, ordre des arguments harmonisé, auto-détection des features (D6, D9) | 02 §5 | S |

Les avertissements posés en 1.2.0 (#89, [03-evolutions.md](03-evolutions.md) §3) annoncent chacune de ces ruptures.

---

## 4. Décisions à prendre

> Toutes validées ou appliquées : #63 est fermé (2026-12-18).

| # | Décision | Recommandation | Pourquoi | Statut |
|---|---|---|---|---|
| D1 | Python minimum | **3.12** | shap ≥ 0.52, numpy 2.5 et scikit-learn 1.10 l'exigent. 3.13 (SPEC 0) serait prématuré pour une lib de ce public | Appliquée en 1.1.0 (#42) |
| D2 | Hotfix 1.0.3 ou *yank* des 1.0.x | **Hotfix 1.0.3** | Une heure de travail, et les utilisateurs en 3.11 gardent une version importable | Appliquée : 1.0.3 (#40) |
| D3 | xgboost | **Le retirer des dépendances** | Le paquet ne l'importe jamais : il ne sert qu'aux tests et à la démo | Appliquée en 1.1.0 (#42) |
| D4 | Streamlit et affichage | **Extra + import paresseux en 1.1.0, puis `explain()` qui renvoie les figures et suppression de `demo_mode` en 2.0.0** | Une lib ne doit pas piloter l'affichage. Seule la démo est impactée | Appliquée : extra en 1.1.0, retiré en 2.0.0 avec `demo_mode` (#60) ; la démo a son projet uv |
| D5 | Module LLM (`interpretation/llm`) | **Le garder en extra `[llm]` en 1.1.0 (`trust_remote_code=False`) et décider de sa sortie en 2.0.0** | Le mode template couvre la production ; torch et transformers sortent du périmètre « SHAP tabulaire » | Tranchée (#63) : module gardé en extra `[llm]`, marqué expérimental ; `trust_remote_code=False` (#56) |
| D6 | Nommage « Multilabel » | **Renommer en `Multiclass*`, avec alias dépréciés** | Le vrai multilabel n'est pas supporté (02-B13) ; le nom actuel trompe | Appliquée : alias en 1.2.0 (#89), retirés en 2.0.0 (#62) |
| D7 | Sortie des predictors | **Réintroduire `base_value` et l'unité des contributions, sortir les labels de la racine en multiclasse** | Indispensable pour vérifier l'additivité et produire un texte juste. Contredit `docs/predictors_architecture.md`, à mettre à jour | Appliquée en 1.2.0 (#89) et 2.0.0 (#61) ; la note mise à jour est désormais [predictors_architecture.md](predictors_architecture.md) |
| D8 | `correctness_features()` | **Retour en DataFrame, `q=None` en quantiles adaptatifs** | Conforme à la docstring ; les listes de tuples hétérogènes sont inexploitables | Appliquée en 2.0.0 (#59), `q="auto"` (#17) |
| D9 | Signatures | **`model` en premier puis keyword-only, et auto-détection des features dans les explainers** | Cohérence explainer/predictor, et 02-B2 disparaît à la racine | Appliquée en 2.0.0 (#62), API figée par `tests/public_api.txt` |
| D10 | Placeholder LIME | **Le supprimer** | Code mort, aucune roadmap | Appliquée en 1.1.0 (#58) |
| D11 | Préfixe des tags | **Garder `1.1.0` sans `v`** | Continuité avec les tags existants ; le `release.yml` proposé (01 §3.3) filtre déjà ce motif | Appliquée (#57) |
| D12 | Notebooks | **Les supprimer, sans réécrire l'historique** | 10,5 Mo inutiles ; réécrire l'historique ne vaut le coût que si la taille du clone gêne | Appliquée en 1.1.0 (#41) |
| D13 | Typage : ty ou mypy | **ty**, avec un job mypy non bloquant si un utilisateur le demande | Cohérent avec feedwren, ty détecte au moins autant que mypy (29 diagnostics contre 19). ty 1.x est jeune, d'où l'épinglage par le lock | Appliquée en 1.1.0 (#55) |

Les décisions D14 à D16 (catégorie des avertissements, métrique de drift SHAP, choix automatique de `q`) sont proposées dans [03-evolutions.md](03-evolutions.md) §5, et appliquées en 1.2.0 et 2.0.0.

---

## 5. Points non vérifiés

Liste d'origine, reprise point par point le 2026-12-18 sur `main` (2.2.1). Statut : **résolu** (avec la preuve), **sans objet**, ou **ouvert**.

### Outillage

| Point | Statut | Preuve |
|---|---|---|
| Statut « preview » de `uv audit` dans uv 0.13 (01 §Sources) | **Résolu : toujours en preview**, le drapeau reste nécessaire | Le job `audit` installait le dernier uv (`setup-uv` sans `version`) : uv 0.14.0 au run du 2026-12-18 ; depuis, uv est épinglé en 0.14.0 dans tous les workflows (CLAUDE.md, « Gestionnaire de paquets »). `uv audit --locked` sans drapeau affiche, avec uv 0.13.17 comme avec 0.14.0, « `uv audit` is experimental and may change without warning ». `--preview-features audit-command` ne fait que taire cet avertissement |
| `versioning-strategy: lockfile-only` pour l'écosystème Dependabot `uv` (01 §3.5) | **Résolu** (configuration) | `.github/dependabot.yml` (#57) : `lockfile-only` sur les deux entrées `uv` (racine et `docs/demo`), avec un délai de 7 jours ; l'écosystème `uv` l'accepte depuis dependabot-core#12162. Aucune PR Dependabot n'a encore été ouverte : le comportement réel se lira sur la première |
| Échec réel de Poetry 1.7.1 face au lock 2.1 (01-B6) | **Sans objet** | Poetry est retiré en 1.1.0 (#42) : uv seul, `uv.lock` versionné |

### Code et dépendances

| Point | Statut | Preuve |
|---|---|---|
| Cause exacte de l'écart de `nb_min_quantiles` sous pandas 3 (01-B3) | **Résolu** | Cause isolée dans #45 (commit `95dee58`) : sous pandas 2, une borne de `qcut` tombait un cheveu sous une valeur (13.999999999999998 au lieu de 14) et vidait un groupe. Les bornes sont calculées avec `np.quantile` (`validation/grouping.py`, commentaire en tête), identiques sous pandas 2 et 3 ; `nb_min_quantiles` n'existe plus (#59). Les jobs `test` (pandas 3.1) et `test-lowest` (pandas 2.2) passent les mêmes tests |
| Retrait de `load_in_8bit` en argument direct dans transformers 5 (01-I7) | **Résolu** | La quantification passe uniquement par `BitsAndBytesConfig` (#56, `interpretation/_model_cache.py`). Dans les sources de transformers 5.27.1 (version du lock), `modeling_utils.py` ne mentionne plus `load_in_8bit`, qui ne vit plus que dans `utils/quantization_config.py` : le retrait est confirmé |
| Support de bitsandbytes hors Linux (01-I7) | **Résolu** (Linux seul, assumé) | Marqueur `sys_platform == 'linux'` dans l'extra `[llm]` ; bitsandbytes 0.51.0 n'a que des wheels manylinux dans `uv.lock`. Ailleurs, `quantization="4bit"` ou `"8bit"` lève une `ImportError` qui conseille `quantization=None` (#56) |
| Support de transformers 5 validé seulement avec des mocks (01 §1.5) | **Résolu** | Workflow `.github/workflows/llm.yml` (#120, non bloquant : à la demande, chaque lundi et sur les PR qui touchent `mlexplainer/interpretation/`) : extra `[llm]` aux versions du lock (transformers 5.27.1, torch 2.15.0 en build CPU), `tests/test_llm_real.py` charge SmolLM2-135M-Instruct sans `trust_remote_code`, génère du texte par `generate_explanation()` et par `BinaryMLPredictor.predict_with_text_explanation(mode="llm")` sur un vrai XGBoost, vérifie le cache partagé, le nettoyage de la sortie, le décodage glouton reproductible et le refus d'un dépôt à code distant. Aucun bug trouvé avec transformers 5 |
| Résolution d'une source `path` d'un `uv.lock` par Streamlit Community Cloud (01 §3.6) | **Ouvert** | L'app répond (`/_stcore/health` renvoie `ok`, revérifié le 2026-12-18), mais rien ne prouve qu'elle s'installe depuis `docs/demo/uv.lock` avec la bibliothèque du dépôt (`../..`) plutôt que depuis PyPI. La vérification se fait dans les journaux de déploiement de l'app, sur le compte du mainteneur : marche à suivre dans `docs/demo/README.md` (#90) |

### Constats de 02 non reproduits pendant l'audit

Confrontés au code de `main` (2.2.1) :

| Constat | Statut | Preuve |
|---|---|---|
| B11 : catégorie inconnue, colonnes du pipeline | **Résolu** (#61, 2.0.0) | `on_unknown` (`"warn"` par défaut, `"raise"`, `"ignore"`, `core/_features.py`) ; les colonnes `category` sont recodées avec les catégories de `x_train`, plus de catégorie unique imposée ; la sortie du pipeline est lue par nom (`set_output(transform="pandas")` ou `get_feature_names_out()`, `predictors/_base.py`). Tests `test_61_unknown_category_*` et `test_61_pipeline_*` |
| B12 : titre en tuple et importance globale multiclasse | **Résolu** (#51, 1.1.0) | `np.abs(...).mean(axis=(0, 2))` dans `explainers/_base.py` ; test `test_multiclass_global_importance_abs_then_mean` |
| B14 : `trust_remote_code=True` codé en dur, `load_in_8bit` | **Résolu** (#56, 1.1.0) | `trust_remote_code=False` par défaut, paramètre de `TextExplainerLLM` et de `LLMModelCache` ; `BitsAndBytesConfig` |
| C1 : duplication des explainers | **Résolu** (#60, 2.0.0) | `BaseMLExplainer` porte tout ; les sous-classes n'ont que `_compute_shap`, `_targets` et `_layout`. `pylint --enable=duplicate-code` sur `explainers/`, `visualization/` et `predictors/` : 10,00/10 |
| C2 : normalisations SHAP divergentes | **Résolu** (#53, 1.1.0 ; `ShapWrapper` retiré par #62) | `compute_shap()` → `ShapResult` (`core/shap.py`), seul point d'entrée ; tests d'additivité par type de modèle |
| C3 : la lib pilote l'affichage | **Résolu** (#60, 2.0.0) | `explain()` renvoie `dict[str, Figure]`, figures hors pyplot ; `show` et `demo_mode` lèvent une `TypeError`. `test_60_no_display_code_in_the_library` (AST) interdit pyplot, streamlit et `show()` dans `mlexplainer/` |
| C4 : signatures des plots, variantes `*_multilabel` | **Résolu** (#60, 2.0.0) | `PlotStyle` ; `plot_numerical_feature(x, *, shap_values, y, groups, ax, style, xlabel)` ; plus de variantes multiclasses, la grille vit dans l'explainer |
| C5 : `validate_single_feature_interpretation` | **Résolu** (#59, 2.0.0) | `validation/consistency.py` : `groupby(dropna=False)`, retour en `DataFrame` |
| C6 : hiérarchies explainer / predictor parallèles | **Résolu** (#61, #62, 2.0.0) | `core/_features.py` partagé (noms lus sur le modèle, types, cast) ; `predict_with_text_explanation()` écrit une fois dans `BaseMLPredictor` ; `top_features()` publique |
| C7 : cascade de `except Exception: pass` | **Résolu** (#61, 2.0.0) | Noms lus par `resolve_feature_names` sans `try` ; les trois `except Exception` restants (pipeline, chargement et génération du LLM) relèvent une erreur explicite |
| C8 : cache LLM | **Résolu** (#56, 1.1.0) | `LLMModelCache` borné (`maxsize=2`), verrou global et verrou par modèle, clé avec quantification, `trust_remote_code`, révision, `device_map` et `dtype` |
| C9 : prompt et `top_n` | **Résolu** (#56, 1.1.0) | Le prompt annonce le nombre de facteurs réellement listés ; `_clean_output` est testé (`test_clean_output`) ; `temperature=0` donne un décodage glouton. Le défaut `temperature=0.5` reste non déterministe, ce que la doc assume (mode expérimental) |
