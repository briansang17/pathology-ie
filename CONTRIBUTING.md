# Contributing

Thank you for contributing to **Local Agentic Pathology Information Extraction**.

## Development Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Guidelines

1. **Zero patient data / zero PHI:** Never commit real patient reports, hospital notes, or quotes extracted from external clinical datasets. Use synthetic fixtures only.
2. **No hardcoded local paths:** Pass external dataset locations via CLI flags (e.g., `--hancock-dir`) or environment variables (e.g., `HANCOCK_DATA_DIR`). Never commit `/Users/...` or machine-specific paths.
3. **Keep versions isolated:** Preserve `v1` (`src/pathology_ie/*.py`, `configs/config.yaml`) and `v2` (`src/pathology_ie/v2/`) behavior when iterating on `v3` (`src/pathology_ie/v3/`) or new versions.
4. **Local-only inference:** Do not add cloud LLM APIs, `:cloud` Ollama tags, or external telemetry/tracing endpoints.
5. **Run checks before opening a PR:**

```bash
pytest -v
python -m py_compile app.py scripts/*.py src/pathology_ie/*.py src/pathology_ie/v2/*.py src/pathology_ie/v3/*.py
! grep -rn "/Users/" --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.pytest_cache --exclude-dir=__pycache__ --exclude="CONTRIBUTING.md" --exclude="ci.yml" .
```
