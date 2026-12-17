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

## Smoke tests

Every page is driven through its full scenario (dataset, training, explanation)
with `streamlit.testing.v1.AppTest`; a test fails on any exception or `st.error`.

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
| Every page runs its full scenario | `uv run --locked --group test pytest` in `docs/demo` (also the `demo` CI job) | OK, 16 tests |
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
3. The four pages open, and the binary and multiclass scenarios run to the figures.

If step 2 fails, a fallback to try is a `requirements.txt` next to `Welcome.py`,
exported with `uv export --project docs/demo --no-hashes --frozen` (it lists the
library as `-e ../../`). Whether Community Cloud resolves that relative path from
`docs/demo/` is not verified either.
