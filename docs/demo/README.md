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
