# Contributing

Thanks for your interest in ARCADE. This guide covers the development setup, where the radar data live, and the checks CI enforces, so a contribution lands green on the first try.

## Development setup

```bash
git clone https://github.com/crentb/arcade.git
cd arcade
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build for development
python -m pip install -e ".[dev,ml]"  # the package + pinned dev tools (pytest, ruff, black, mypy, pre-commit)
pre-commit install                    # gitleaks, ruff, black and hygiene hooks on every commit
```

The import package is `arcade_isar` and the command is `arcade-isar` (the plain name `arcade` belongs to an unrelated library).

## Data

The tests, the lessons and CI use simulated scenes from `arcade_isar.simulate` and never need the radar data set. The analysis scripts in `scripts/` do: download the archives from IEEE DataPort (digital object identifier, or DOI, 10.21227/hjw9-d428), keep them zipped in one folder, and point the `ARCADE_DATA` environment variable at it. Nothing is unpacked.

## Checks (what CI runs)

Run these before opening a pull request; CI runs the same on Python 3.10 to 3.14:

```bash
ruff check .                  # lint
black --check .               # formatting
mypy -p arcade_isar           # type-checking (advisory)
pytest --cov                  # tests with coverage
```

CI also runs the security gate (gitleaks over the full history, bandit, pip-audit), builds and validates the distributions, and builds, scans (trivy) and smoke-tests the container.

## Evidence discipline

Every number quoted in the README or `docs/` traces to a table or record in `results/` (each names the script that produced it). A change that alters a documented result must update the record and the text together.

## Code style

- Every module and script opens with a docstring stating its purpose, why it exists, its inputs, its outputs and its side effects; longer bodies are divided into numbered `# --- N. Name ---` blocks.
- Comments give intent, units and the physical or mathematical meaning of each non-obvious step.
- Writers never overwrite: every output file is created new, and a run refuses a folder that already holds results.
- Figures are drawn through `arcade_isar.plotting`: no titles above plots, no grids, black text, Okabe-Ito colours, and a panel letter inside each panel's upper-left corner; what a panel shows is said in its caption.

## Pull requests

1. Branch from `main`.
2. Keep changes focused; add or update tests for any behavior change.
3. Update `CHANGELOG.md` under `[Unreleased]`.
4. Never commit radar data, caches or model weights (`.zip`, `.mat`, `.npy`, `.npz` and `.pt` files); they are ignored by `.gitignore`.
5. Ensure all checks above pass locally.

## License

By contributing, you agree that your contributions are licensed under the project's **Apache-2.0** license (see `LICENSE` and `NOTICE`).
