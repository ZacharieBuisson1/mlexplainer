Installation
============

Requirements
------------

MLExplainer requires **Python 3.12 or later**. Its runtime dependencies are
installed automatically:

* numpy ≥ 2.0
* pandas ≥ 2.2 (pandas 3 is supported)
* scikit-learn ≥ 1.4
* matplotlib ≥ 3.8
* shap ≥ 0.50 (the first version that reads models trained with xgboost ≥ 3.1)

Install from PyPI
-----------------

.. code-block:: bash

   pip install mlexplainer

Or, in a project managed with `uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

   uv add mlexplainer

Your modelling library
----------------------

MLExplainer never imports XGBoost, LightGBM or CatBoost, so none of them is a
dependency. Install the library you train your model with yourself:

.. code-block:: bash

   pip install xgboost

Up to version 1.0.x, xgboost was installed with MLExplainer. It no longer is.

The explainers and predictors rely on :class:`shap.TreeExplainer`: the model must be a
tree-based model that SHAP supports (XGBoost, LightGBM, CatBoost, scikit-learn
forests and gradient boosting).

Optional extras
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Extra
     - Installs
     - Needed for
   * - ``streamlit``
     - streamlit
     - ``explain(demo_mode=True)``, which renders the figures in a Streamlit app
       (deprecated: see :doc:`migration`)
   * - ``llm``
     - transformers, torch, accelerate, and bitsandbytes on Linux
     - ``predict_with_text_explanation(mode="llm")`` and
       :class:`~mlexplainer.interpretation.TextExplainerLLM`, which write
       explanations with a local Hugging Face model

.. code-block:: bash

   pip install "mlexplainer[streamlit]"
   pip install "mlexplainer[llm]"
   pip install "mlexplainer[streamlit,llm]"

Without the ``llm`` extra, text explanations remain available in template mode
(``mode="template"``).

Development install
-------------------

The repository uses uv only. There is no ``dev`` extra: development tools live in
dependency groups, installed by default by ``uv sync``.

.. code-block:: bash

   git clone https://github.com/ZacharieBuisson1/mlexplainer.git
   cd mlexplainer
   uv sync                       # test and lint groups
   uv sync --all-extras          # also streamlit and the LLM stack
   uv run pytest

To build this documentation locally:

.. code-block:: bash

   uv run --group docs sphinx-build -b html docs/source docs/_build/html
