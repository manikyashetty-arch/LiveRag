# Contributing to LiveRAG

Thanks for your interest in improving LiveRAG. This document covers development
setup, code style, and how changes are reviewed and released.

## Development Setup

```bash
git clone <your-fork-url> liverag && cd liverag

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e '.[all]'            # ml + llm + serve extras
pip install pytest
```

Run the test suites before and after your change:

```bash
pytest -q                        # pytest-collected tests
python scripts/test_liverag.py   # end-to-end lifecycle (no API key needed)
python scripts/eval_learning.py  # learning-quality evaluation (optional, slower)
```

The core package has **zero required dependencies**. If you add a feature that
needs a third-party library, it must degrade gracefully when that library is
absent (see how `vector_store.py` falls back from sentence-transformers to
TF-IDF, or how the LLM client is optional in `liverag.py`). CI runs a bare
`pip install .` smoke test that must keep passing.

## Code Style

Match the existing codebase:

- **Section-comment headers** to organize files:
  `# ─── SECTION NAME ───────────────────────`
- **Type hints** on public functions and dataclass fields (Python >= 3.10
  syntax: `list[str]`, `dict[str, float]`, `X | None`).
- **Logging** via a module-level logger (`logger = logging.getLogger(__name__)`)
  — never `print()` inside library code (CLI output in `__main__.py` is the
  exception).
- **Graceful degradation** for every optional dependency: wrap imports in
  `try/except ImportError` and provide a working fallback.
- Docstrings that explain *why*, not just *what* — especially for learning-loop
  heuristics and security-relevant code paths.
- No new required runtime dependencies without prior discussion in an issue.

## Pull Request Guidelines

1. **Open an issue first** for anything beyond a small fix, so design can be
   discussed before you invest time.
2. Keep PRs focused — one logical change per PR.
3. Include tests for new behavior; for learning-loop changes, include a test
   that demonstrates the behavioral difference (e.g. promotion happens / is
   blocked under the new rule).
4. Update `README.md`, `.env.example`, and `CHANGELOG.md` when you add or change
   environment variables, CLI commands, or public API.
5. Make sure `pytest -q`, `python scripts/test_liverag.py`, and the no-extras
   import smoke test all pass locally.
6. Describe **what traffic/usage pattern motivated the change** in the PR body —
   LiveRAG is driven by real query behavior, and reviews weigh that context.

## Breaking-Change Policy

LiveRAG follows [Semantic Versioning](https://semver.org/):

- **Patch** (0.2.x): bug fixes, no API changes.
- **Minor** (0.x.0): new features, backwards compatible. Persisted state written
  by an older minor release must remain loadable.
- **Major**: breaking changes to the public Python API, REST API, CLI, or
  on-disk state format.

Commitments:

- **At most one major release per year.** Breaking changes are batched.
- Every breaking change ships with **migration notes** in `CHANGELOG.md` and,
  where feasible, an automatic state migration on first load.
- Deprecations are announced at least one minor release before removal, with a
  runtime `DeprecationWarning`.

## Reporting Issues

- Bugs and feature requests: GitHub issues.
- Security vulnerabilities: **do not open a public issue** — see
  [SECURITY.md](SECURITY.md).
