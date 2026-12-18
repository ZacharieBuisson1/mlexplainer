# mlexplainer Streamlit demo

A uv project of its own (`pyproject.toml` + `uv.lock`), separate from the library.
It installs mlexplainer **from the repository** (`[tool.uv.sources]`, path `../..`),
so the demo always runs the code of the branch it is deployed from.

## Run locally

```bash
# from the repository root
uv run --project docs/demo streamlit run docs/demo/Welcome.py
# or from docs/demo
uv run streamlit run Welcome.py
```

## Pages

| Page | Shows | Datasets |
|---|---|---|
| `Binary_Classification.py` | `BinaryMLExplainer`, `explain()` | titanic, bank |
| `Binary_Text_Explanation.py` | `BinaryMLPredictor`, `predict_with_text_explanation()` | titanic, bank |
| `Multiclass_Classification.py` | `MulticlassMLExplainer`, `explain()` | iris |
| `Multiclass_Text_Explanation.py` | `MulticlassMLPredictor`, `predict_with_text_explanation()` | iris |
| `Regression.py` | `RegressionMLExplainer`, `explain()`, `output_space` | bike, insurance |
| `Regression_Text_Explanation.py` | `RegressionMLPredictor`, `predict_with_text_explanation()` (template mode only) | bike, insurance |

## Regression datasets

Both files in `datasets/regression_datasets/` are kept as published; the pages
make the features readable at loading.

- `day.csv`: **Bike Sharing Dataset**, daily file (731 days, 2011-2012, Capital
  Bikeshare, Washington D.C.), from the
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset),
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit:
  Fanaee-T, Hadi, and Gama, Joao, "Event labeling combining ensemble detectors and
  background knowledge", *Progress in Artificial Intelligence* (2013), pp. 1-15,
  Springer, doi:[10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3).
  Changes made by the pages, not by the file: `season` and `weathersit` decoded to
  text (`season` 1 is winter, read from the dates, not "springer" as the UCI Readme
  says), `yr` to the year, `temp`, `atemp`, `hum` and `windspeed` multiplied back by
  41, 50, 100 and 67 (°C, °C, %, km/h); `instant`, `dteday`, `casual` and
  `registered` dropped (`casual + registered = cnt`). Target `cnt`, XGBoost
  `count:poisson`: SHAP values in log space (`output_space` `"log"`).
- `insurance.csv`: **Medical Cost Personal Datasets** (1,338 rows), from Brett Lantz,
  *Machine Learning with R* (Packt), raw file from
  [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets).
  The source states no license. Target `charges` (dollars), XGBoost squared error:
  SHAP values in dollars (`output_space` `"identity"`).

## Smoke tests

Every page is driven through its full scenario (dataset, training, explanation)
with `streamlit.testing.v1.AppTest`; a test fails on any exception or `st.error`.

The pages of an app share one `st.session_state`. Each page therefore prefixes its
keys with its own name (`binary_`, `multiclass_text_`, `regression_`...) and records
the dataset its model was trained on: part 3 only shows when that dataset is the
selected one. Two tests check it (#116): changing the dataset after a training, and
going from one page to another in the same session (`AppTest.switch_page`).

```bash
cd docs/demo
uv run --group test pytest
```

## Update the lock

After any change to the dependencies of the library (`../../pyproject.toml`) or of
the demo, re-lock, otherwise Community Cloud installs stale versions:

```bash
cd docs/demo
uv lock
```

## Deploy on Streamlit Community Cloud

- Main file path: `docs/demo/Welcome.py`.
- Python version (Advanced settings): 3.12 or later (3.12 is the default).
- Community Cloud uses the first dependency file found next to the entrypoint,
  `uv.lock` first, and copies the whole repository: the `../..` path source is
  therefore available at install time.

The `[llm]` extra is not installed (torch plus a 3 GB model exceed the 2.7 GB of
memory of a Community Cloud app): the "llm" mode of the text pages displays an
error, the "template" mode works.

### Deployment status (checked 2026-12-17, #90)

The deployment settings live in the Community Cloud account of the app's owner,
which cannot be read from the repository. Checked so far:

| Check | How | Result |
|---|---|---|
| The lock matches `pyproject.toml`, including the `../..` path source | `uv lock --locked --project docs/demo` (also the `demo` CI job) | OK |
| Every page runs its full scenario | `uv run --locked --group test pytest` in `docs/demo` (also the `demo` CI job) | OK, 34 tests |
| Files Community Cloud expects next to the entrypoint | `Welcome.py`, `pages/`, `uv.lock`, `pyproject.toml`, `datasets/` are versioned in `docs/demo/` | OK; no `.streamlit/config.toml`, none needed |
| The public app answers | `https://mlexplainer.streamlit.app/~/+/_stcore/health` | `ok`; the app reports Streamlit 1.68.0 |

What these checks do not prove: that the app installs from `docs/demo/uv.lock`,
and that mlexplainer comes from the repository (`../..`) rather than from PyPI.
Streamlit 1.68.0 is the version of the lock, but also the latest release, so the
version alone does not tell. The point stays open (unverified point 3 of
`docs/technique/README.md`) until the owner checks, in the app settings and the
deploy logs on [share.streamlit.io](https://share.streamlit.io):

1. Repository `ZacharieBuisson1/mlexplainer`, branch `main`, main file path
   `docs/demo/Welcome.py`, Python 3.12 or later.
2. The "Processing dependencies" step of the logs names `uv.lock` (not a
   `requirements.txt` or the root `pyproject.toml`), and installs `mlexplainer` from
   the local path, editable, with no error.
3. The six pages open, and the binary, multiclass and regression scenarios run
   to the figures.

If step 2 fails, a fallback to try is a `requirements.txt` next to `Welcome.py`,
exported with `uv export --project docs/demo --no-hashes --frozen` (it lists the
library as `-e ../../`). Whether Community Cloud resolves that relative path from
`docs/demo/` is not verified either.
