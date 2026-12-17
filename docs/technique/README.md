# Audit technique de `mlexplainer` : synthèse

> Date : 2026-12-17 · Branche auditée : `dev` (commit `3075d63`, même contenu que la 1.0.2 publiée)

> **État au 2026-12-17 : les jalons 0 et 1 sont livrés.** La 1.0.3 (hotfix) et la 1.1.0 sont publiées sur PyPI. La suite (audit des anciens tickets de 2025, 1.2.0 de transition, 2.0.0, 2.1.0 et 2.2.0) est décrite dans [03-evolutions.md](03-evolutions.md).

Cette synthèse s'appuie sur deux documents détaillés :

- [01-modernisation.md](01-modernisation.md) : packaging, dépendances, outillage qualité, CI/CD, docs.
- [02-audit-code.md](02-audit-code.md) : bugs, redondance, complexité, tests.

Un troisième document prend le relais après la 1.1.0 :

- [03-evolutions.md](03-evolutions.md) : audit des tickets ouverts en 2025, dette de dépréciation, feuille de route 1.2.0 → 2.2.0.

Les identifiants de ce document renvoient à ces deux fichiers. Par exemple, `01-B1` est le constat B1 de `01-modernisation.md`, et `02-C2` le constat C2 de `02-audit-code.md`.

---

## 1. Verdict

- **Toutes les versions 1.0.x publiées sur PyPI sont inutilisables.** Après `pip install mlexplainer`, `import mlexplainer` échoue avec `ModuleNotFoundError: streamlit`. Les deux audits l'ont reproduit dans un environnement vierge.
- **Le code obtient 5/10.** L'arborescence est saine, les docstrings complètes et la complexité moyenne faible (radon A, 4,6). Mais le cœur du produit contient des **bugs silencieux** : la SHAP est attribuée à la mauvaise feature, les classes sont désalignées en multiclasse, le signe est inversé pour les modèles scikit-learn. Les tests ne les voient pas, car ils vérifient la forme des sorties et jamais leurs valeurs.
- **L'outillage date de 2025.** On y trouve Poetry 1.7.1 face à un lock Poetry 2.1, des actions GitHub dépréciées, une publication PyPI par token à chaque push sur `main` sans aucun test, et mypy désactivé. Les plafonds de dépendances (`pandas<3`, `shap<0.48`) bloquent les utilisateurs, et pandas 3 casse la détection des features texte.
- **Le chantier reste court**, car le code est petit (≈3 000 lignes). Une 1.1.0 sans rupture d'API, avec l'outillage modernisé (uv, ruff, ty, pytest, Trusted Publishing) et les bugs corrigés, prendrait environ **6 à 8 jours**. Il faut compter **4 à 6 jours** de plus pour une 2.0.0 qui assainit l'API.

---

## 2. Problèmes principaux (dédupliqués)

| Sév. | Problème | Impact | Réf. |
|---|---|---|---|
| 🔴 | `streamlit` est importé au niveau module mais pas déclaré | `import mlexplainer` impossible sur une installation propre, dans toutes les 1.0.x | 01-B1, 02-B1 · `explainers/shap/binary.py:10`, `multilabel.py:10` |
| 🔴 | La SHAP est indexée sur les colonnes de `x_train` au lieu de `features` | Résultat faux sans erreur, ou `IndexError` | 02-B2 · `binary.py:137`, `shap_plots.py:154` |
| 🔴 | Multiclasse : l'ordre de `y.unique()` diffère de celui de `model.classes_` | La SHAP d'une classe est comparée au taux cible d'une autre ; `correctness_features()` renvoie surtout `False` | 02-B3 |
| 🔴 | `BinaryMLPredictor` renvoie la classe 0 pour les modèles scikit-learn | Signe des contributions inversé (RandomForest, etc.) | 02-B4 |
| 🔴 | `correctness_features()` : quantiles recalculés différemment de `group_values`, et `q=None` crée un groupe par valeur | Validation fausse dès qu'il y a des NaN, inutilisable par défaut | 02-B5 · `validation/feature_interpretation.py:15` |
| 🔴 | Détection des dtypes par `== "object"` et `in [int, float]` | Sous pandas 3, les features texte sont ignorées sans erreur. `int32`, `float32` et `bool` le sont déjà sous pandas 2 | 01-B2, 02-B7 · `core/base_explainer.py:68-78`, `core/base_predictor.py:77,84` |
| 🔴 | `nb_min_quantiles` change de résultat sous pandas 3 (cause non isolée) | Découpage en quantiles différent selon la version de pandas | 01-B3 · `utils/quantiles.py:44-58` |
| 🔴 | Dépendances déclarées ≠ imports. scikit-learn n'est pas déclaré ; xgboost, seaborn, pyarrow et coverage sont imposés sans être importés ; plafonds serrés | Installations lourdes et utilisateurs bloqués sur des versions de 2024-2025 | 01-B4 · `pyproject.toml:10-19` |
| 🔴 | Publication PyPI à chaque push sur `main`, sans test, avec un token longue durée. `release.yml` part sur les PR non mergées | Risque de publier une version cassée, ce qui est arrivé | 01-B5 · `publish.yaml`, `release.yml` |
| 🔴 | CI non représentative : Poetry 1.7.1, actions v3/v4 (Node 20 retiré), lint à 7.5, mypy commenté, aucun seuil de couverture | La CI ne protège de rien | 01-B6 · `unittests.yaml` |
| 🟠 | `explain()` modifie le DataFrame de l'utilisateur (category → object) | `model.predict` échoue ensuite chez l'utilisateur | 02-B6 |
| 🟠 | Contributions en log-odds affichées comme des pourcentages, `base_value` absent de la sortie | Texte trompeur (« +525 % »), additivité non vérifiable | 02-B9 |
| 🟠 | `trust_remote_code=True` codé en dur, `load_in_8bit` déprécié | Exécution de code distant lors du chargement du LLM | 01-I7, 02-B14 · `interpretation/model_cache.py` |
| 🟠 | Binaire et multilabel dupliqués (explainers, predictors, plots) ; trois normalisations SHAP divergentes | Source directe des bugs 02-B2 à B4, avec environ 150 lignes dupliquées | 02-C1, 02-C2, 02-C6 |
| 🟠 | La lib pilote l'affichage (`plt.show()`, état global matplotlib, `demo_mode` streamlit) | Inutilisable proprement dans un script, un serveur ou un notebook contrôlé | 02-C3, 02-C4 |
| 🟠 | Tests : 86 exécutés en double (`test_suite.py`, `makeSuite` supprimé en 3.13), plots mockés (14-15 % de couverture), tests supprimés à tort au dernier commit | Faux sentiment de sécurité : 68 % de couverture, presque rien sur les valeurs | 01-I3, 01-I4, 02-T1 à T3 |
| 🟠 | Python 3.11 bloque l'écosystème : shap ≥ 0.52, numpy ≥ 2.5 et scikit-learn 1.10 exigent 3.12 | Aucune montée de version possible | 01-I2 |
| 🟢 | 10,5 Mo de notebooks versionnés, `.DS_Store`, CLAUDE.md, README et `installation.rst` obsolètes | Repo lourd, documentation trompeuse | 01-I8, 01-C1 à C7, 02-§6 |

---

## 3. Feuille de route unifiée

**Ordre retenu : l'outillage d'abord, les correctifs ensuite.** La CI actuelle ne valide rien. On remet donc d'abord en place uv, une CI minimale et ruff, en quelques heures. Chaque correctif de bug arrive ensuite avec son test de non-régression, sur une base déjà formatée et sans conflit de diff massif. La seule exception est le bug streamlit (01-B1, 02-B1), corrigé dans la PR de migration elle-même, car le smoke test du wheel l'exige.

### Jalon 0 : hotfix 1.0.3 (facultatif, environ 1 h) : ✅ livré

> Publiée sur PyPI le 2026-12-17 (#40).

À partir du tag `1.0.2` : import paresseux de streamlit et retrait de `coverage` des dépendances. On garde Python 3.11 et la publication manuelle. Cette version rend une release importable aux utilisateurs restés en 3.11 (01 §4, PR 0).

### Jalon 1 : 1.1.0, sans rupture d'API (environ 6 à 8 jours) : ✅ livré

> Publiée sur PyPI le 2026-12-17 (#41 à #57). Restent #58, dont l'inventaire est fait, et #86, tous deux reportés en 1.2.0. Les `DeprecationWarning` prévus pour la 2.0.0 n'ont pas été livrés : voir [03-evolutions.md](03-evolutions.md) §3.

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

### Jalon 2 : 2.0.0, ruptures d'API (environ 4 à 6 jours)

> Précédé d'une 1.2.0 de transition, qui livre les avertissements et l'opt-in de chaque rupture, puis suivi des 2.1.0 et 2.2.0 : voir [03-evolutions.md](03-evolutions.md) §4.

| # | PR | Contenu | Source | Effort |
|---|---|---|---|---|
| 12 | Validation | Réécriture par `groupby` (02-C5, ≈190 → ≈40 lignes), retour en DataFrame, `q=None` adaptatif (D8) | 02 PR 5 | M |
| 13 | Explainers et plots | Base commune binaire/multiclasse (02-C1), `explain()` renvoie les figures sans `plt.show()`, suppression de `demo_mode`, `PlotStyle` (02-C3, C4), adaptation de la démo | 02 PR 6 | L |
| 14 | Predictors | Hiérarchie unifiée (02-C6, C7), `base_value` et `output_space` (02-B9), catégories inconnues (02-B11), sortie multiclasse restructurée | 02 PR 7 | M |
| — | Renommages et signatures | Multilabel → Multiclass avec alias dépréciés, ordre des arguments harmonisé, auto-détection des features (D6, D9) | 02 §5 | S |

Les avertissements posés en 1.2.0 (ticket des dépréciations, [03-evolutions.md](03-evolutions.md) §3) annoncent chacune de ces ruptures.

---

## 4. Décisions à prendre

| # | Décision | Recommandation | Pourquoi |
|---|---|---|---|
| D1 | Python minimum | **3.12** | shap ≥ 0.52, numpy 2.5 et scikit-learn 1.10 l'exigent. 3.13 (SPEC 0) serait prématuré pour une lib de ce public |
| D2 | Hotfix 1.0.3 ou *yank* des 1.0.x | **Hotfix 1.0.3** | Une heure de travail, et les utilisateurs en 3.11 gardent une version importable |
| D3 | xgboost | **Le retirer des dépendances** | Le paquet ne l'importe jamais : il ne sert qu'aux tests et à la démo |
| D4 | Streamlit et affichage | **Extra + import paresseux en 1.1.0, puis `explain()` qui renvoie les figures et suppression de `demo_mode` en 2.0.0** | Une lib ne doit pas piloter l'affichage. Seule la démo est impactée |
| D5 | Module LLM (`interpretation/llm`) | **Le garder en extra `[llm]` en 1.1.0 (`trust_remote_code=False`) et décider de sa sortie en 2.0.0** | Le mode template couvre la production ; torch et transformers sortent du périmètre « SHAP tabulaire » |
| D6 | Nommage « Multilabel » | **Renommer en `Multiclass*`, avec alias dépréciés** | Le vrai multilabel n'est pas supporté (02-B13) ; le nom actuel trompe |
| D7 | Sortie des predictors | **Réintroduire `base_value` et l'unité des contributions, sortir les labels de la racine en multiclasse** | Indispensable pour vérifier l'additivité et produire un texte juste. Contredit `docs/predictors_architecture.md`, à mettre à jour |
| D8 | `correctness_features()` | **Retour en DataFrame, `q=None` en quantiles adaptatifs** | Conforme à la docstring ; les listes de tuples hétérogènes sont inexploitables |
| D9 | Signatures | **`model` en premier puis keyword-only, et auto-détection des features dans les explainers** | Cohérence explainer/predictor, et 02-B2 disparaît à la racine |
| D10 | Placeholder LIME | **Le supprimer** | Code mort, aucune roadmap |
| D11 | Préfixe des tags | **Garder `1.1.0` sans `v`** | Continuité avec les tags existants ; le `release.yml` proposé (01 §3.3) filtre déjà ce motif |
| D12 | Notebooks | **Les supprimer, sans réécrire l'historique** | 10,5 Mo inutiles ; réécrire l'historique ne vaut le coût que si la taille du clone gêne |
| D13 | Typage : ty ou mypy | **ty**, avec un job mypy non bloquant si un utilisateur le demande | Cohérent avec feedwren, ty détecte au moins autant que mypy (29 diagnostics contre 19). ty 1.x est jeune, d'où l'épinglage par le lock |

Les décisions D14 à D16 (catégorie des avertissements, métrique de drift SHAP, choix automatique de `q`) sont proposées dans [03-evolutions.md](03-evolutions.md) §5.

---

## 5. Points non vérifiés

À confirmer pendant la migration :

- Statut « preview » de `uv audit` dans uv 0.13 (01 §Sources).
- `versioning-strategy: lockfile-only` pour l'écosystème Dependabot `uv` (01 §3.5).
- Résolution d'une source `path` d'un `uv.lock` par Streamlit Community Cloud (01 §3.6).
- Échec réel de Poetry 1.7.1 face au lock 2.1 : aucun run CI récent n'était disponible (01-B6).
- Cause exacte de l'écart de `nb_min_quantiles` sous pandas 3 (01-B3).
- Retrait effectif de `load_in_8bit` en argument direct dans transformers 5, et support de bitsandbytes hors Linux (01-I7).
- Support de transformers 5 validé seulement avec des mocks : aucun vrai modèle n'a été chargé (01 §1.5).
- Constats de code non reproduits, sans la mention [vérifié] dans 02 : B11 (catégorie inconnue, colonnes du pipeline), B12 (titre et importance multiclasse ; le bug du titre en tuple est en revanche confirmé par ty et mypy, 01 §1.5), B14, et les constats C1 à C9 (relecture).
