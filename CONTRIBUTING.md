# Contributing to World Model Atlas

Thank you for contributing to this curated directory of Joint-Embedding Predictive Architectures (JEPA), latent world models, Hugging Face checkpoints, and verification benchmarks.

This repository is curated by [Gerry Burde](https://gerryburde.com) and maintained under the [CC-BY 4.0 License](LICENSE).

---

## Guidelines for Submissions

1. **Verifiable Primary Artifacts:** Every submission must link directly to at least one verifiable primary artifact (arXiv paper, public GitHub repository, or Hugging Face model checkpoint). Unverified marketing pages and empty placeholder repos are rejected.
2. **Pre-Release Claims Go in the Tracker:** Announcements without code, weights, or reproducible benchmarks belong strictly in the **Live Claims & 6-Gate Verification Tracker** marked `unverified` until independent reproduction succeeds.
3. **The Three-Prong Standard:**
   - **Prong 1 (Identity & Mechanism):** Canonical arXiv, GitHub, and Hugging Face links, primary language, star count, and concrete latent-prediction plus collapse-prevention mechanism.
   - **Prong 2 (Quantitative Metrics):** Measured collapse rate, step-time overhead, control latency, parameter count, or held-out benchmark deltas.
   - **Prong 3 (Validation & Media):** Primary keynote, technical teardown, or expandable `<details>` diagram stored in `media/`.
4. **Update the Machine-Readable Catalog:** Add a matching JSON entry to `data/world-model-catalog.json` alongside your `README.md` edit.
5. **Formatting & Automated Gates:**
   - Pure Markdown pipe tables only (zero raw HTML `<table>` blocks).
   - Zero em dashes (use `--` or `-`).
   - Sentence length ceiling <= 35 words and consistent unit spacing (`2.9 ms`, `50 %`, `0.5 %`).
   - Run `make test` and confirm exit code `0` before opening a pull request.

---

## Attribution & License

By contributing to this repository, you agree that your contributions will be licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](LICENSE).
