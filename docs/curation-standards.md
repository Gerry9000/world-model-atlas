# Curation Standards: 3-Tier Scope Boundary and Schema v0.0.1 for World Model Atlas

This document defines the admission rule, taxonomy, licensing separation, and verification gates for **World Model Atlas** ([`https://gerryburde.com/world-model-atlas/`](https://gerryburde.com/world-model-atlas/)).

---

## 1. Admission Test and Three-Tier Boundary

**Admission test:** *Can a planner or evaluator query the model for "what happens if I take action a in state s" (or predict masked target states in latent space) and receive a usable answer?*

- **Tier J (`J`) -- JEPA Core & Domain Extensions:** Primary objective predicts target-encoder latent embeddings without pixel or token reconstruction (`I-JEPA`, `V-JEPA`, `V-JEPA 2 / 2.1`, `VL-JEPA`, `LeJEPA`, `LeWM`, `INTACT`, `SADL`, `MC-JEPA`, `A-JEPA`, `Point-JEPA`, `Graph-JEPA`, `T-JEPA`, `S-JEPA`, `3D-JEPA`).
- **Tier L (`L`) -- Latent World Models (Non-JEPA):** Learned latent dynamics queried for closed-loop planning, execution lookahead, or physical rollout (`DINO-WM`, `TD-MPC2`, `DreamerV3`, `Dreamer 4`, `CWM`, `WebDreamer`, `GraphCast`).
- **Tier G (`G`) -- Generative Interactive Comparison Tier:** Closed-loop action-conditioned video or token generators (`NVIDIA Cosmos`, `Genie`, `GAIA-1/2`, `DIAMOND`, `iVideoGPT`, `UniSim`, `Oasis`). Rendered strictly in a separate comparison section. Non-interactive text-to-video models stay out.
- **Tier B (`B`) -- Benchmarks & Evaluation Substrate:** Suites that operationalize the 6 Verification Gates (`IntPhys 2`, `V-JEPA Intuitive Physics`, `PhyGenBench`, `WorldModelBench`, `OGBench`, `DROID`).
- **Tier C (`C`) -- Pre-Release Claims Tracker:** Unverified announcements lacking public code, weights, or reproducible benchmarks (`status: "unverified"`, `research_pillar: null`).

---

## 2. Schema `0.0.1` & License Separation

Every entry in `data/world-model-catalog.json` uses the canonical `research-atlas` pillar enum (`core_jepa`, `collapse_prevention`, `embodied_control`, `multimodal_vision_language`, `code_world_models`, `theory_and_eval`, or `null` for `unverified` claims) and explicitly separates licenses:

- `licenses.arxiv_metadata`: `CC0-1.0` for all arXiv entries per [arXiv's Metadata License](https://info.arxiv.org/help/license/index.html#metadata-license).
- `licenses.arxiv_fulltext`: exact paper full-text license (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-ND-4.0`, or `arXiv-nonexclusive-1.0`).
- `licenses.code` and `licenses.weights`: exact repository and checkpoint licenses (`MIT`, `Apache-2.0`, `NVIDIA Open Model License`, etc.).

Visual diagrams live in `media/` (at least one architectural diagram per major theme; per-entry pop-outs are not required).

---

## 3. Canonical Six-Gate Verification Rubric

Stored once in `data/world-model-catalog.json` (`verification_gates[]`) and mirrored verbatim on `README.md` and `gerryburde.com`:

1. **Multi-Seed Collapse & Upstream Rank:** Train across 10+ random seeds and report upstream encoder effective rank, not only post-projector embeddings.
2. **Zero Slow-Feature Blindness:** Verify fine-grained fast motion and contact physics survive latent compression without smoothing away.
3. **Unified Cross-Modal Latent Transfer:** Demonstrate one frozen latent geometry serving vision, language, audio, and control rather than stitched adapters.
4. **Long-Horizon & Closed-Loop Stability:** Hold coherent multi-step plans across 30+ second tasks and measure closed-loop recovery latency.
5. **Out-of-Distribution Real Hardware:** Publish unedited physical robot rollouts across unseen objects, lighting, and friction regimes.
6. **Compute-Matched Baselines & Independent Replication:** Beat matched-FLOP baselines (`V-JEPA 2.1`, `VL-JEPA`, `TD-MPC2`, frontier VLAs/LLMs) with independent third-party reproduction.

---

## 4. Automated Quality Gates

Run `make test` before committing:

- `./scripts/validate.rs` checks required files, zero em dashes, zero raw HTML tables, valid TOC anchors, `media/` references, Schema `0.0.1` tier/pillar/license invariants, and `data/world-models-v1.json` SHA-256 parity.
- `cargo +nightly -Zscript test --manifest-path scripts/validate.rs` runs embedded validator unit tests.
