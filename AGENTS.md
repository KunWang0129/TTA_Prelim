# Repository Guidelines

## Project Structure & Module Organization
Core Python code resides in `src/`. Use `src/modules/` for instrumentation wrappers such as `thought_matrix.py` and `explicit_forward.py`; keep new tensor-capture helpers colocated there. Update algorithms that mutate FFN weights belong in `src/adaptations/`, while dataset loading and shaping lives in `src/data/`. Shared utilities (`model_utils.py`, `hook_utils.py`, etc.) sit in `src/utils/`; extend them instead of cloning loader logic. Runtime presets (model families, batch sizes, etc.) must stay in `config/compute_update/*.yaml`. CLI shims live in `scripts/` and should remain thin wrappers around the module functions above.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` – spin up an isolated Python 3.10+ environment.
- `pip install -r requirements.txt` – install all dependencies including torch, transformers, safetensors, datasets, tqdm, and google-genai.
- **Evaluation Setup**: The evaluation system uses Google Gemini API. Set the `GOOGLE_API_KEY` environment variable before running evaluation scripts:
  ```bash
  export GOOGLE_API_KEY="your_google_api_key_here"
  ```
- `PYTHONPATH=. python - <<'PY'
from src.utils.model_utils import resolve_model, load_model
from src.adaptations.compute_update import compute_update
cfg = resolve_model('llama', '1B')
model = load_model(cfg)
# supply paired iterables data_ix/data_x here
# updated = compute_update(model, data_ix, data_x)
PY` – quick smoke run to verify imports and device wiring.

## Coding Style & Naming Conventions
Use Black-style 4-space indentation and keep functions in `snake_case`; classes stay `PascalCase`. Match the repository’s heavy use of type hints and docstrings, and prefer descriptive argument names over abbreviations. Stick with PyTorch idioms (`torch.no_grad`, device-aware tensors) and avoid in-place ops unless guarded. Star imports and implicit global state are discouraged; funnel shared constants through `src/utils/`.

## Testing Guidelines
Pytest is the expected harness even though a `tests/` folder is not yet committed. Place unit tests under `tests/` with `test_*.py` names, mocking heavy models with lightweight `nn.Module` stubs. Mark GPU- or dataset-intensive cases with `@pytest.mark.slow` and gate them behind `--run-slow`. Run suites via `PYTHONPATH=. pytest -q` and target coverage of any new control flow, especially data shims and DeltaI aggregation paths.

## Commit & Pull Request Guidelines
Git metadata is not shipped with this snapshot, so follow Conventional Commit prefixes (`feat:`, `fix:`, `refactor:`) to keep history readable. Each PR should summarize the change, list affected configs or scripts, and reference the config YAMLs touched. Include reproduction notes (commands or config names), link to tracked issues, and add before/after metrics or screenshots when adapting evaluation reporting.


Let us now create a detailed plan for implementing unfinished code related to "google_baseline". Here is the rough draft of idea on how the process went:
- load configs from config/compute_update/google_baseline.yaml (This is empty for now)
- We load a model and prepare data_ix and data_x using existing codes in src/utils
- Then run src/adaptation/google_baseline using model and data
- In the end save the modified model under "cache/{data_name}/{full_model_name}"