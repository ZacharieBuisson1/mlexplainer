Logging
=======

MLExplainer logs its internal decisions with the standard :mod:`logging` module,
for diagnosis: where the feature names come from, which ``output_space`` was
detected, how many quantiles ``q="auto"`` chose. Each module logs to a logger named
after it (``mlexplainer.core.shap``, ``mlexplainer.validation.grouping``...), under
the ``mlexplainer`` logger.

By default, nothing is written: the library only adds a :class:`logging.NullHandler`
to the ``mlexplainer`` logger, and sets no level and no other handler. Your
application decides what is shown, and where.

Warnings and logs
-----------------

What you should fix or know (a deprecated name, a category unseen in training, an
ignored feature, a regression target with two values...) is a :mod:`warnings`
warning, shown once by default. The logs never repeat a warning: they only hold
details, at ``DEBUG`` level, and the loading of an LLM at ``INFO`` level, as it takes
time.

Show the logs
-------------

Give the ``mlexplainer`` logger a handler and a level:

.. code-block:: python

   import logging

   handler = logging.StreamHandler()  # writes to stderr
   handler.setFormatter(logging.Formatter("%(name)s %(levelname)s: %(message)s"))
   mlexplainer_logger = logging.getLogger("mlexplainer")
   mlexplainer_logger.addHandler(handler)
   mlexplainer_logger.setLevel(logging.DEBUG)

The decisions then appear as the explainers and the predictors make them:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from xgboost import XGBClassifier

   from mlexplainer import BinaryMLExplainer

   rng = np.random.default_rng(0)
   x_train = pd.DataFrame(
       {"age": rng.uniform(18, 80, 1_000), "income": rng.uniform(0, 100, 1_000)}
   )
   y_train = pd.Series((x_train["income"] > 50).astype(int), name="churn")
   model = XGBClassifier(n_estimators=20).fit(x_train, y_train)

   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   checks = explainer.correctness_features()
   # mlexplainer.core._features DEBUG: 2 feature names read from XGBClassifier.feature_names_in_
   # mlexplainer.core.shap DEBUG: SHAP values of XGBClassifier on 1000 rows and 2 features
   # mlexplainer.validation.grouping DEBUG: Feature 'age': q='auto' gives 20 quantiles
   #     (1000 non-missing values, at least 50 per group)
   # mlexplainer.validation.grouping DEBUG: Feature 'age': 20 groups frozen on the
   #     training data (20 quantiles)
   # ...

If your application already configures logging (``logging.basicConfig``, a web
framework, a ``dictConfig``), setting the level is enough:
``logging.getLogger("mlexplainer").setLevel(logging.DEBUG)``. To follow one part
only, set the level of its logger, for example ``mlexplainer.validation``.

What is logged
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Logger
     - Level
     - Message
   * - ``mlexplainer.core._features``
     - DEBUG
     - Where the feature names come from: ``feature_names_in_``, CatBoost's
       ``feature_names_``, or the columns of ``x_train``.
   * - ``mlexplainer.explainers._base``
     - DEBUG
     - Features given by the caller; for each compared dataset, how many
       features were converted to their dtype in ``x_train``.
   * - ``mlexplainer.core.shap``
     - DEBUG
     - Each SHAP computation (model, rows, features); the ``output_space``
       detected, and for a regressor whether the SHAP values add up to the
       prediction or to its logarithm.
   * - ``mlexplainer.validation.grouping``
     - DEBUG
     - The number of quantiles chosen by ``q="auto"`` for each feature; the
       groups frozen on the training data.
   * - ``mlexplainer.interpretation._model_cache``
     - INFO
     - An LLM loaded (with its quantization, revision and dtype), and the time it
       took.
   * - ``mlexplainer.interpretation._model_cache``
     - DEBUG
     - The dtype chosen from the hardware when none is given; an LLM taken from
       the cache, or evicted from it.

The messages are meant for a person reading them, not for a program: their wording
may change in any version.
