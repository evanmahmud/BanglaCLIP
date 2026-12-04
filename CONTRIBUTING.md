# Contributing to BanglaCLIP

We welcome contributions across Bangla dataset curation, morphological tokenization, benchmark tracks, and VLM connectors.

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Follow PEP 8 with full type hints and docstrings.
3. Add unit tests under `tests/` for any model, loss, or dataset change.
4. Run `pytest -v tests/` and `python -m compileall -q banglaclip scripts tests train.py` before opening a pull request.
5. Never commit API tokens, private datasets, or unverified benchmark numbers.
