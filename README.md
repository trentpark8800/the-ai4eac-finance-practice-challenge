# the-ai4eac-finance-practice-challenge

## Overview

This project uses Python and `uv` to manage dependencies and run the environment. The repository includes:

- `pyproject.toml` — project metadata and dependency list
- `uv.lock` — pinned dependency lockfile
- `.venv/` — optional local virtual environment
- `data/` — input datasets
- `data.zip` — zipped archive of all files under `data/`

## Prerequisites

1. Install Python 3.11 or newer.
2. Open PowerShell in the project root:
   ```powershell
   cd e:\Projects\the-ai4eac-finance-practice-challenge
   ```
3. Install `uv` if it is not already installed:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install uv
   ```

## Install dependencies with `uv`

Use `uv` to sync the package environment from `pyproject.toml` and `uv.lock`:

```powershell
uv sync
```

This installs all required packages into the managed environment.

## Activate the environment (optional)

`uv` can run commands directly, but if you want an activated PowerShell session, use the created `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, you can use `python`, `jupyter`, and other installed tools normally.

## Run the project

To start the notebook environment using `uv`:

```powershell
uv run jupyter lab
```

Or to run the main script directly:

```powershell
uv run python my_notebook.py
```

If you activated the `.venv`, use:

```powershell
jupyter lab
# or
python my_notebook.py
```

## Data usage

All dataset files are located in `data/`:

- `Train.csv`
- `Test.csv`
- `SampleSubmission.csv`
- `economic_indicators.csv`
- `VariableDefinitions.txt`

A zipped copy of the dataset folder is also available as `data.zip`.

To extract the zip in PowerShell:

```powershell
Expand-Archive .\data.zip -DestinationPath .\data -Force
```

## Notes

- Keep `uv.lock` in sync if you change dependencies.
- Use `uv sync` again after modifying `pyproject.toml`.
- `uv run ...` ensures the command runs inside the correct managed environment.
