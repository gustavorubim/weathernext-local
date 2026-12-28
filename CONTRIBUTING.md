# Contributing to WeatherNext Local

This repository is research software for local weather-model experiments. Contributions that improve reproducibility, documentation, tests, and small well-scoped fixes are welcome.

1. Open an issue to discuss significant changes; describe the observed problem, expected behavior, and a reproducible example.
2. Work from the default branch in a separate branch. Keep changes focused and avoid committing generated output, local paths, credentials, or large data/model files.
3. Run the applicable local checks before opening a pull request:

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync pytest -q
```

4. In the pull request, explain the change, what was tested, what remains unverified, and any implications for data, models, or third-party materials. Link to source references when appropriate.

Do not add official weights, private forecast files, or unverified model output. Keep provenance and licensing distinct.

Do not treat experimental results as production guarantees. Preserve prior results and attribution rather than silently replacing them.
