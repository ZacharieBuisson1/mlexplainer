# 03 — Évolutions après la 1.1.0 : audit des anciens tickets et feuille de route

> **État au 2026-12-18 : tout est livré.** 1.2.0, 2.0.0 (2026-12-17), 2.1.0, 2.2.0 et 2.2.1 (2026-12-18) ; l'epic #64 et les décisions #63 sont fermées. Le détail est au §0 ; les versions et leurs dates, dans la [synthèse](README.md) §0.

> Date : 2026-12-17 · Base : `main` au commit `0fccaf6`, après la publication de la 1.0.3 et de la 1.1.0.
> Nouveaux tickets issus de cet audit : #89 (dépréciations 1.2.0) et #90 (hygiène 1.2.0, reliquat de #58).

Ce document fait suite à la [synthèse](README.md) et aux audits [01](01-modernisation.md) et [02](02-audit-code.md). Il examine les tickets ouverts en 2025, avant l'audit, et les intègre à la suite de l'évolution du package.

---

## 0. État à la 2.2.1

Les jalons 3 (1.2.0), 4 (2.0.0), 5 (2.1.0) et 6 (2.2.0) sont livrés, suivis du correctif 2.2.1 (#110 : `None` dans une feature numérique d'une observation). Les sections suivantes gardent le raisonnement d'origine ; les chemins de fichiers qu'elles citent sont ceux de la 1.x.

- **Livré en 2.0.0** : #59 (`correctness_features` en `DataFrame`, `q="auto"` par défaut), #60 (base commune `BaseMLExplainer`, `explain()` renvoie des `Figure`, `PlotStyle`), #61 (sortie des predictors avec `base_value` et `output_space`), #62 (noms `Multiclass*`, arguments mot-clé, retraits des alias et de `ShapWrapper`).
- **Arborescence 2.0** : `compute_shap()` vit dans `core/shap.py` ; les bases dans `explainers/_base.py` et `predictors/_base.py` ; la validation dans `validation/consistency.py` et `validation/grouping.py` (ex `utils/quantiles.py`) ; `utils/` n'existe plus. La table « ancien chemin → nouveau chemin » est dans `docs/source/migration.rst`.
- **API figée** : chaque paquet public déclare `__all__`, les modules internes sont préfixés par `_`, tout argument après le premier est mot-clé, et `tests/test_public_api.py` compare l'API à l'instantané `tests/public_api.txt` (règle 9 du CLAUDE.md, D9).
- **Multilabel** : un modèle multi-sorties lève un `ValueError` explicite ; il n'est pas prévu de le supporter.
- **Livré en 2.1.0** : #33, comparaison du train avec d'autres jeux étiquetés, sur des groupes figés par le train. L'API diffère de la proposition du §2.1 sur un point : pour que l'instantané de l'API ne reçoive que des ajouts, `explain()` et `correctness_features()` gardent leur signature, et la comparaison passe par deux méthodes nouvelles, `compare_explain(datasets)` et `compare_correctness(datasets)`, avec `shap_on(x)`. Les panneaux partagent l'axe x et l'échelle SHAP ; l'axe cible a la même étendue partout mais reste centré sur la moyenne de chaque jeu, pour garder le zéro des SHAP à son niveau.
- **Livré en 2.2.0 (#16, régression)** : `RegressorModel`, `RegressionMLExplainer` et `RegressionMLPredictor` sur les bases communes, `RegressionTextExplainerTemplate`. `output_space` est détecté à l'init (`identity`, `log`, sinon `raw` avec un `UserWarning`) ; `target_rate` porte la moyenne de la cible, sans colonne renommée ; `mode="llm"` n'est pas disponible pour la régression. La régression hérite de la comparaison de #33 (`compare_correctness`, `compare_explain`, `shap_on`), axe cible en nombres compris. Écarts au ticket : pas de colonne `target_mean`, pas de prompt LLM de régression.
- **Reste à faire** : rien des tickets retenus par cet audit ; #33 et #16 sont livrés.

---

## 1. Résumé

- **Deux tickets se ferment** : #14 (sortie lisible de `correctness_features`) fait doublon avec #59, et #18 (mypy) est soldé par #55 (ty bloquant en CI).
- **Quatre tickets restent, réécrits** : #17 (`q="auto"`) et #34 (drift des SHAP) en **1.2.0**, car ils s'ajoutent sans rupture ; #33 (comparaison train / test) en **2.1.0** et #16 (régression) en **2.2.0**, après la refonte, pour ne pas étendre la duplication binaire / multiclasse.
- **Les avertissements de dépréciation manquent.** La 1.1.0 est sortie sans les `DeprecationWarning` prévus par #59 à #62 : un seul a été livré, `MultilabelMLExplainer.ymean_train`. La règle 8 du CLAUDE.md (semver strict) impose donc une **1.2.0 de transition** avant la 2.0.0, avec un avertissement **et** un opt-in vers la nouvelle API pour chaque rupture (ticket #89).
- **Les reliquats de la 1.1.0 passent en 1.2.0.** Il reste des cases à #58, réparties entre #86, #89, #60, #61 et #90, et #86 (19 avertissements Sphinx) n'a pas de jalon valide. Ce sont des tickets sans release : la doc RTD se reconstruit depuis `main`.

---

## 2. Audit des anciens tickets

### 2.1 Tickets ouverts

| Ticket | Avis | Recommandation | Jalon |
|---|---|---|---|
| #14 Sortie lisible de `correctness_features` | Besoin réel : la liste de 3-tuples et de 2-tuples, avec des bornes en chaînes, est inexploitable. Le `DataFrame` de #59 y répond entièrement, sans fonction d'affichage dédiée | **Fermer**, doublon de #59 | — |
| #16 Analyse de régression | Forte valeur : c'est l'autre grand usage des modèles d'arbres. Faisable : `compute_shap` gère déjà les régresseurs. Mais elle exige un `Protocol` `RegressorModel`, un axe cible en unités, `base_value` et `output_space`. Faite avant #60, elle créerait une 3e copie du code | **Garder**, après #59 à #62 et #33 | 2.2.0 |
| #17 Choix automatique de `q` | Bien posé, et le « couvert par #59 » est trop rapide : #59 change le *défaut* (rupture), alors que la *règle* s'ajoute sans rupture comme `q="auto"`. La logique existe (`nb_min_quantiles`) mais elle est inatteignable, et son critère de 1 % est trop faible | **Garder**, réécrire | 1.2.0 |
| #18 Réactiver mypy | Soldé : ty est bloquant en CI depuis #55 (D13) | **Fermer** (terminé) | — |
| #33 Interprétation sur dev / test | Très utile : il révèle un surapprentissage ou une rupture de relation feature par feature. Mal posé tel quel, car « tracer sur un autre jeu » est déjà possible en instanciant un explainer sur `x_test`. Ce qui manque, c'est la **comparaison sur des groupes figés par le train** | **Garder**, réécrire autour de la comparaison | 2.1.0 |
| #34 Drift des SHAP train / dev | Utile pour le suivi en production : c'est un drift pondéré par l'usage du modèle, et il ne demande pas de cible. Le titre « train / dev » est trompeur, car un dev tiré au hasard ne dérive pas. Le cas utile est un jeu hors période ou de production. C'est une fonction pure sur deux `ShapResult`, indépendante des explainers | **Garder**, réécrire | 1.2.0 |

#### #14 : sortie de `correctness_features`

Le besoin, rendre le résultat lisible, est réel. La bonne réponse est un format exploitable plutôt qu'un affichage. Un `DataFrame` indexé par `(feature, groupe)`, avec les colonnes `lower`, `upper`, `target_rate`, `shap_mean`, `n` et `consistent`, se lit, se filtre (`.query("not consistent")`) et s'exporte. C'est la décision D8, portée par #59. Une fonction de *pretty print* en plus ajouterait de l'API pour rien. Le format est arrêté dans #89, disponible dès la 1.2.0 via `as_frame=True`, et devient le défaut en 2.0.0.

#### #16 : régression

Ce qui est prêt et ce qui bloque :

- **Prêt** : `compute_shap()` (`explainers/shap/result.py`). Pour un régresseur, `model_classes()` renvoie `None`, la SHAP 2D devient `(n, f, 1)` et `output_names` vaut `["output_0"]`. La validation (`_consistency_by_group`) compare déjà une moyenne de `y` par groupe à la moyenne globale, sans supposer une cible 0/1.
- **Bloquant** : `ClassifierModel` exige `predict_proba` ; `BinaryMLExplainer` exige deux classes et binarise `y` ; `reformat_y_axis` formate l'axe en pourcentage ; les predictors n'ont pas de `base_value` ; les gabarits de texte parlent de probabilité.
- **Piège** : l'espace des contributions. Avec une perte quadratique, `base_value + Σ SHAP = predict(x)`. Avec une perte à lien log (Poisson, Tweedie, Gamma), l'égalité porte sur `log(predict(x))`. On propose de détecter l'espace à l'init, en comparant la somme à `predict` sur quelques lignes, plutôt que de lire le nom de l'objectif, propre à chaque bibliothèque.

Après #60, #61 et #62, la régression se réduit à un `_targets()` à une cible continue, à un formateur d'axe et à une mise en forme de sortie. Avant, elle triplerait la duplication. Elle vient après #33 pour hériter de la comparaison train / test. Corps complet : ticket #16.

#### #17 : `q` automatique

Constat dans le code : `correctness_features(q=None)` groupe valeur par valeur, parce que `uses_quantile_groups` renvoie `False` dès que `q is None`. `explain()` prend `q=20` en dur, quelle que soit la taille du jeu. La branche adaptative de `nb_min_quantiles` (de 20 vers le bas, tant que le plus petit groupe pèse moins de 1 % des lignes) n'est jamais appelée, et 1 % de 500 lignes ne fait que 5 observations.

Règle proposée : le plus grand `q` de 2 à 20 dont le plus petit groupe compte au moins `min_group_size = 50` observations non manquantes. Les NaN restent dans leur propre groupe. Si même `q = 2` ne passe pas, on garde 2 et on émet un `UserWarning`. Avec 50 lignes, l'erreur type d'un taux de 20 % vaut environ 0,057, du même ordre que les écarts qu'on cherche à lire. La logique vit dans `utils/quantiles.py`, partagée par la validation et les plots : les explainers ne changent que d'annotation.

#### #18 : mypy

ty est bloquant (job `quality`, `uv run ty check` sans chemin), selon la décision D13. On peut fermer. Une nuance pour la suite : le paquet livre `py.typed`, et ses utilisateurs vérifient leur code avec mypy ou pyright, pas avec ty. Si l'un d'eux signale un écart, le repli prévu (un job mypy non bloquant) suffit. Il ne justifie pas de garder ce ticket ouvert.

#### #33 : interprétation sur dev / test

La SHAP est calculée à l'init sur `x_train[features]`, et `explain()` comme `correctness_features()` relisent `self.x_train`. Instancier un second explainer sur `(x_test, y_test)` fonctionne déjà, mais les quantiles sont alors recalculés sur le test. Les groupes ne se correspondent pas, et aucune figure ne montre les deux jeux côte à côte. La proposition :

- `shap_on(x) -> ShapResult`, qui réutilise le `TreeExplainer` de l'init ;
- `correctness_features(q, *, data=(x, y)) -> DataFrame`, avec les **bornes figées sur le train** ;
- `compare_correctness(datasets) -> DataFrame`, qui ajoute un niveau d'index `dataset` ;
- `explain(..., datasets=...) -> dict[str, Figure]`, avec un panneau par jeu, en `sharex` et `sharey`.

Le faire en 1.x obligerait à toucher les deux explainers dupliqués et les variantes `*_binary` / `*_multilabel` des plots, et à produire des figures via `plt.show()`. Il dépend donc de #60 (base commune, figures renvoyées), de #59 (`DataFrame`, `assign_groups` à bornes fixées) et de #62 (signatures). Corps complet : ticket #33.

#### #34 : drift des valeurs SHAP

Le choix de la métrique :

| Métrique | Avantage | Limite | Retenue |
|---|---|---|---|
| **Wasserstein-1** entre distributions de SHAP | En **unités SHAP**, donc comparable d'une feature à l'autre (toutes partagent l'unité du modèle) ; sans découpage | Positive même sans drift (bruit d'échantillonnage) | **Principale**, tri par défaut |
| Δ mean \|SHAP\| et Δ part d'importance | Celle du graphique d'importance globale, simple | Aveugle à un changement de forme à moyenne égale | Oui, en colonnes |
| Rang d'importance | Ce que voit un métier | Instable entre features de poids proches | Oui, en colonnes |
| PSI sur les SHAP (déciles de la référence) | Familier des équipes risque, seuils usuels 0,1 et 0,25 | Dépend du découpage ; les SHAP d'arbres ont beaucoup d'ex aequo | Secondaire |
| Cohérence de signe | — | Le modèle est figé : le signe en un point ne change pas. La cohérence avec la cible relève de #33 | Non |

L'API proposée est `shap_drift(reference: ShapResult, current: ShapResult, *, n_bins=10) -> DataFrame`, indexée `(output, feature)`, plus `plot_shap_drift(drift, *, metric, output, top_n, ax) -> Figure`. Les deux vivent dans un nouveau module `mlexplainer/monitoring/` ; Wasserstein-1 est calculé en numpy, sans dépendre de scipy. Aucun seuil d'alerte n'est codé en dur. La fonction est indépendante des explainers dupliqués : elle sort en 1.2.0, et `plot_shap_drift` adoptera `PlotStyle` en 2.0.0. Corps complet : ticket #34.

### 2.2 Tickets fermés en 2025, sans description

| Ticket | Vérification sur `main` | Verdict |
|---|---|---|
| #12 Documentation Sphinx | `docs/source/` complet, avec un `automodule` par module public | Soldé |
| #13 Déploiement Sphinx | `.readthedocs.yaml` en uv ; `https://mlexplainer.readthedocs.io/en/latest/` répond 200 | Soldé |
| #13 (suite) Version `latest` de Read the Docs | `latest` suit la branche `dev`, supprimée : elle reste figée sur la 1.0.1 et `/en/latest/migration.html` renvoie une 404. Les liens destinés aux utilisateurs (README, `[project.urls]`, messages d'erreur) pointent désormais vers `/en/stable/` (dernier tag) | Cause à corriger par le mainteneur : passer la branche par défaut du projet RTD à `main`. **Fait** : l'API de Read the Docs donne `default_branch: main`, et `/en/latest/migration.html` répond 200 (vérifié le 2026-12-18) |
| #15 Refactoring de l'analyse multilabel | Bugs corrigés en 1.1.0 (#47 classes alignées, #51 titre et importance) ; la duplication et le nom restent | Soldé pour 2025 ; la suite est dans #60 et #62 |
| #21 Docstrings | Complètes, mais 19 avertissements docutils en local (18 relevés dans #85) | Repris par #86 |
| #23 README | Réécrit pour la 1.1.0 (#85) : installation, extras, exemples explainer et predictor | Soldé, mais les exemples ne sont pas exécutés en CI (#90) |
| #24 Description PyPI | PyPI affiche le README (markdown, environ 7,5 ko) et les cinq `project_urls` | Soldé |

### 2.3 Tickets du jalon 1.1.0 encore ouverts

**#58 (documentation et hygiène).** État vérifié dans le code :

- **Livré** : README, `installation.rst` en uv, `automodule` des predictors et de `interpretation`, `_static`, démo en projet uv avec le job CI `demo`, devcontainer 3.12 et uv, LIME et `ROOT_DIR_MODULE` supprimés, CLAUDE.md réécrit, `docs/text_explanation_feature.md` corrigé (déplacé depuis dans [text_explanation_feature.md](text_explanation_feature.md)).
- **Reste** :
  - docstrings et `-W` → #86 ;
  - `string_features` et `utils.get_index`, qui sont publics → dépréciation dans #89 ;
  - branche `category` de `calculate_min_max_value`, branches `len(modalities) == 1`, test `shap_values_train is None` → #60 ;
  - cascade `except Exception` → #61 ;
  - déplacement de `BaseTextExplainer`, exemples du README exécutés en CI et vérification du déploiement Streamlit Cloud → #90.

Recommandation : fermer #58 avec cet inventaire.

**#86 (avertissements Sphinx).** Toujours valide : 19 avertissements en local, tous dans des docstrings. Aucun job de `.github/workflows/` ne construit la doc, alors que le CLAUDE.md dit « La CI la construit » ; c'est Read the Docs qui la construit. Le corps est complété : un job CI `docs` en `-W` et `fail_on_warning` sur RTD. Recommandation : jalon 1.2.0 (aucune release n'est nécessaire pour la doc `latest`).

---

## 3. La dette de dépréciation

#59, #60, #61 et #62 prévoyaient chacun un avertissement « en 1.1.x ». La 1.1.0 n'en contient qu'un (`explainers/shap/multilabel.py:102`). Passer directement à la 2.0.0 casserait sans préavis les noms `Multilabel*`, l'affichage implicite d'`explain()`, le type de retour de `correctness_features()`, la sortie multiclasse du predictor et les arguments positionnels.

Le ticket #89 comble ce manque en 1.2.0. Le principe : **un avertissement ne sert que s'il existe un chemin pour le faire taire en migrant.**

| Rupture 2.0 | Opt-in dès la 1.2.0 |
|---|---|
| Renommage (#62) | `MulticlassMLExplainer`, `MulticlassMLPredictor` ; anciens noms en alias avertissants |
| Arguments positionnels (#62) | Tout passer par mot-clé (décorateur sur le modèle de scikit-learn) |
| Affichage (#60) | `explain(show=False)` renvoie `dict[str, Figure]` |
| `demo_mode` (#60) | `st.pyplot(fig)` côté démo |
| Retour de `correctness_features` (#59) | `as_frame=True`, au format final de #59 |
| `q=None` (#59) | `q="auto"` (#17) |
| Sortie multiclasse du predictor (#61) | `MulticlassMLPredictor` sert la structure 2.0 |
| `base_value`, `output_space` (#61) | Clés ajoutées, sans rupture |

La 2.0.0 ne fait plus que basculer les défauts et retirer les anciens chemins : elle devient plus petite et moins risquée.

---

## 4. Feuille de route après la 1.1.0

### Jalon 3 : 1.2.0, sans rupture (environ 4 jours)

| # | Ticket | Contenu | Effort |
|---|---|---|---|
| 1 | #86 | Docstrings propres, job CI `docs` en `-W`, `fail_on_warning` sur RTD | 2 h |
| 2 | #90 | `BaseTextExplainer` dans `interpretation/` (avec ré-export), exemples du README exécutés en CI et démo Streamlit Cloud | ½ j |
| 3 | #17 | `q="auto"` dans `utils/quantiles.py`, accepté par `correctness_features` et `explain` | ½ j |
| 4 | #89 | Avertissements et opt-in des ruptures 2.0, en 4 PR : #62, #60, #59, #61 | 1,5–2 j |
| 5 | #34 | `shap_drift()` et `plot_shap_drift()` dans `mlexplainer/monitoring/` ; ré-export de `compute_shap` et `ShapResult` | 1 j |

#86 passe en premier, pour que les nouveaux modules arrivent sous `-W`. #17 précède #89, car l'opt-in de #59 utilise `q="auto"`.

### Jalon 4 : 2.0.0, ruptures d'API (environ 3 à 5 jours)

Inchangé dans son contenu (#59, #60, #61, #62 et la décision D5 sur le module LLM), mais allégé de ce que #89 a livré. L'ordre suit les dépendances déjà inscrites dans les tickets : #59 → #60 → #61 → #62. Prérequis à intégrer pour la suite :

- #59 : `assign_groups` accepte des bornes fixées (pour #33) ; la branche `q is None` de `nb_min_quantiles` disparaît ;
- #60 : les plots reçoivent des groupes déjà calculés, et la base sait tracer un autre jeu (pour #33) ; l'axe cible est formatable, en pourcentage ou en unités (pour #16) ; le code mort hérité de #58 y est supprimé ;
- #61 : `output_space` est typé pour accueillir `"identity"` et `"log"` (pour #16).

### Jalon 5 : 2.1.0, comparaison des jeux (1 à 2 jours)

- #33 : `shap_on()`, `correctness_features(data=...)`, `compare_correctness()`, `explain(datasets=...)`, avec des bornes figées sur le train.

### Jalon 6 : 2.2.0, régression (2 à 3 jours)

- #16 : `RegressorModel`, `RegressionMLExplainer`, `RegressionMLPredictor`, `output_space` détecté, gabarits de texte.

### Dépendances

```mermaid
graph LR
  subgraph "1.2.0"
    T86["#86 docstrings -W"]
    T17["#17 q=auto"]
    T89["#89 dépréciations"]
    T34["#34 shap_drift"]
    T90["#90 reliquat #58"]
  end
  subgraph "2.0.0"
    T59["#59 validation"]
    T60["#60 explainers"]
    T61["#61 predictors"]
    T62["#62 renommage"]
  end
  T17 --> T89
  T89 --> T59 & T60 & T61 & T62
  T17 --> T59
  T59 --> T60 --> T62
  T61 --> T62
  T59 & T60 & T62 --> T33["#33 comparaison (2.1.0)"]
  T60 & T61 & T62 --> T16["#16 régression (2.2.0)"]
  T33 --> T16
  T34 -.-> T33
```

---

## 5. Nouvelles décisions à valider

| # | Décision | Recommandation | Pourquoi |
|---|---|---|---|
| D14 | Catégorie des avertissements de dépréciation | `DeprecationWarning` pour un nom retiré, `FutureWarning` pour un changement de comportement d'un appel qui reste valide | La doc Python réserve `FutureWarning` aux utilisateurs finaux et l'affiche par défaut, même dans un script ; pandas et NumPy font de même. Amender la règle 8 du CLAUDE.md |
| D15 | Métrique de drift SHAP (#34) | Wasserstein-1 par feature, en unités SHAP, comme tri par défaut ; Δ mean \|SHAP\|, part et rang en colonnes ; PSI secondaire ; pas de seuil codé en dur | Comparable d'une feature à l'autre, sans découpage, interprétable dans l'unité du modèle |
| D16 | Choix automatique de `q` (#17) | Plus grand `q` ≤ 20 avec au moins 50 observations par groupe ; défaut en 2.0.0 | Bruit du taux cible maîtrisé ; règle éprouvée pendant un cycle avant de devenir le défaut |

---

## 6. Points non vérifiés

- Le déploiement Streamlit Community Cloud de la démo depuis `docs/demo/uv.lock` (point déjà ouvert dans la synthèse, §5). **Toujours ouvert** : voir la [synthèse](README.md) §5.
- ~~Le nombre exact d'avertissements Sphinx sous Python 3.14 et Sphinx 9.2, la configuration de RTD : 19 en local sous Python 3.12 et Sphinx 9.1.~~ Résolu par #86 (1.2.0) : zéro avertissement, garanti par le job CI `docs` (Python 3.14, `sphinx-build -W`) et par `fail_on_warning: true` dans `.readthedocs.yaml`.
- ~~La détection empirique de `output_space` pour la régression (#16) sur les objectifs Tweedie et Gamma de chaque bibliothèque.~~ Vérifiée en 2.2.0 par `tests/test_regression.py` : Poisson, Tweedie et Gamma de XGBoost et LightGBM, Poisson et Tweedie de CatBoost donnent `log`.
- ~~Le coût de `TreeExplainer` sur un gros jeu de production pour #34 : l'échantillonnage reste à la charge de l'utilisateur, et la doc devra le dire.~~ La doc le dit (#34) : `monitoring.rst` et le README conseillent d'échantillonner (`x_prod.sample(10_000, random_state=0)`).
