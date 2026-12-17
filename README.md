# World Model Atlas

> A curated, 3-tier research atlas, open-weights checkpoint index, collapse-prevention benchmark ledger, and six-gate verification tracker for Joint-Embedding Predictive Architectures (JEPA) and latent world models.

**Web Explorer:** [`https://gerryburde.com/world-model-atlas/`](https://gerryburde.com/world-model-atlas/) &middot; **Catalog (`v0.0.2`):** [`data/world-model-catalog.json`](data/world-model-catalog.json) (`64` entries) &middot; **arXiv Snapshot (`world-models-v1`):** [`data/world-models-v1.json`](data/world-models-v1.json) (`60` papers, `SHA-256: e6d6ac6b1196...`)

A **Joint-Embedding Predictive Architecture (JEPA)** learns how physical and computational systems evolve by predicting abstract future representations in latent space rather than reconstructing raw pixels or discrete tokens. To keep the thesis sharp while giving engineers honest baselines, this atlas enforces a **three-tier admission boundary** ([`docs/curation-standards.md`](docs/curation-standards.md)):

- **Tier J (JEPA Core & Domain Extensions):** Target-encoder latent prediction without pixel or token reconstruction (`41` entries).
- **Tier L (Latent World Models, Non-JEPA):** Learned latent dynamics queried for control, web/code lookahead, or scientific rollout (`7` entries).
- **Tier G (Generative Interactive Comparison Tier):** Closed-loop action-conditioned video/token generators kept in a separate comparison section so pixel likelihood never blurs into latent predictability (`8` entries). Non-interactive text-to-video models are excluded.
- **Benchmarks (`Tier B`) & Pre-Release Claims (`Tier C`):** Concrete evaluation suites (`6` entries) and quarantined social-media claims / unofficial audits (`2` entries) audited against our canonical 6 Verification Gates.

---

## Contents

- [Tier J: Core JEPA, Collapse Prevention & Domain Extensions](#tier-j-core-jepa-collapse-prevention--domain-extensions)
- [Tier L: Latent World Models (Control, Code, Web & Science)](#tier-l-latent-world-models-control-code-web--science)
- [Tier G: Generative Interactive World Models (Comparison Tier)](#tier-g-generative-interactive-world-models-comparison-tier)
- [Benchmarks & 6-Gate Evaluation Substrate](#benchmarks--6-gate-evaluation-substrate)
- [Live Claims & Canonical 6-Gate Verification Rubric](#live-claims--canonical-6-gate-verification-rubric)
- [Technical Articles, Guides & Keynotes](#technical-articles-guides--keynotes)

---

## Tier J: Core JEPA, Collapse Prevention & Domain Extensions

### Core Architectures & Control

- **[A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)** *(Yann LeCun, 2022-06)* &middot; [AMI Labs](https://amilabs.xyz/) &middot; <a href="#demo-jepa-arch" title="Jump to architecture comparison">View Diagram</a> -- Foundational blueprint introducing JEPA, Hierarchical JEPA (`H-JEPA`), Configurator, Actor, Cost, and internal World Model modules.
  <details id="demo-jepa-arch">
  <summary><img src="media/jepa-vs-autoregressive-architecture-thumb.webp" height="20" align="absmiddle" alt="preview thumbnail"> <b>View Architecture Comparison</b> <i>(Click to pop out full size)</i></summary>
  <p align="center">
    <a href="https://gerryburde.com/articles/if-jepa-is-solved-ramifications-for-ai-robotics-and-world-models.html" target="_blank" rel="noopener noreferrer">
      <img src="media/jepa-vs-autoregressive-architecture.svg" alt="Generative Autoregressive Prediction vs. Latent-Space JEPA World Models" width="680">
    </a>
  </p>
  </details>
- **[`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa)** *(Python, ⭐ 3,485)* &middot; [`arXiv:2301.08243`](https://arxiv.org/abs/2301.08243) &middot; [HF `ijepa_vith14_1k`](https://huggingface.co/facebook/ijepa_vith14_1k) &middot; [HF `ijepa_vitg16_22k`](https://huggingface.co/facebook/ijepa_vitg16_22k) -- First large-scale Image JEPA predicting semantic target block embeddings without pixel reconstruction or hand-crafted augmentations.
- **[`facebookresearch/jepa` (V-JEPA)](https://github.com/facebookresearch/jepa)** *(Python, ⭐ 4,247)* &middot; [`arXiv:2404.08471`](https://arxiv.org/abs/2404.08471) -- Video JEPA reaching **81.9 % Kinetics-400**, **72.2 % Something-Something-v2**, and **77.9 % ImageNet-1K** frozen probing from 2 million videos.
- **[`facebookresearch/vjepa2` (V-JEPA 2 & V-JEPA 2-AC)](https://github.com/facebookresearch/vjepa2)** *(Python, MIT, ⭐ 5,003)* &middot; [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985) &middot; [HF `vjepa2-vitl`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) &middot; [HF `vjepa2-vith`](https://huggingface.co/facebook/vjepa2-vith-fpc64-256) &middot; [HF `vjepa2-vitg`](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256) &middot; [HF `jepa-wms`](https://huggingface.co/facebook/jepa-wms) -- Pretrained on 1 million+ hours of video (`77.3 %` SSv2, `39.7` R@5 Epic-Kitchens-100); `V-JEPA 2-AC` learns zero-shot Franka manipulation from under 62 hours of unlabeled robot data.
- **[V-JEPA 2.1](https://arxiv.org/abs/2603.14482)** *(Meta FAIR, 2026-03)* &middot; [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) -- Adds dense predictive losses and multi-layer deep self-supervision for NYUv2 depth estimation, Ego4D anticipation, and robot grasping.
- **[LeWorldModel (`LeWM`)](https://arxiv.org/abs/2603.19312)** *(Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026-03)* &middot; [HF `quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht) -- Stable end-to-end pixel JEPA in two loss terms (`~15 million` params, single-GPU trainable, plans up to **48x faster** than foundation-model world models).
- **[`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA)** *(Python, MIT, ⭐ 462)* &middot; [`arXiv:2607.26056`](https://arxiv.org/abs/2607.26056) &middot; [HF `INTACT-JEPA/INTACT`](https://huggingface.co/INTACT-JEPA/INTACT) -- Search-free intent-to-action operator running in **2.9 ms to 5.5 ms** (~300x faster than 1.48 s CEM) with 95.3 % to 95.6 % macro success.
- **[VL-JEPA (Vision-Language JEPA)](https://arxiv.org/abs/2512.10942)** *(Chen, LeCun, Fung et al., 2025-12)* -- Predicts continuous target text embeddings with **50 % fewer trainable parameters** (`1.6B`) and **2.85x fewer text decoding calls** via selective decoding.
- **[`facebookresearch/eb_jepa` (EB-JEPA Library)](https://github.com/facebookresearch/eb_jepa)** *(Python, Apache-2.0, ⭐ 833)* &middot; [`arXiv:2602.03604`](https://arxiv.org/abs/2602.03604) -- Modular Meta FAIR open-source library for single-GPU energy-based JEPAs across images, video dynamics, and action-conditioned planning.
- **[`kevinghst/H-JEPA` (Hierarchical JEPA)](https://github.com/kevinghst/H-JEPA)** *(Python, MIT, ⭐ 264)* &middot; [`arXiv:2610.06805`](https://arxiv.org/abs/2610.06805) -- End-to-end hierarchical action-conditioned JEPA world models for long-horizon visual planning, realizing LeCun's 2022 `H-JEPA` blueprint.
- **[`galilai-group/cjepa` (Causal-JEPA)](https://github.com/galilai-group/cjepa)** *(Python, ⭐ 270)* &middot; [`arXiv:2602.11389`](https://arxiv.org/abs/2602.11389) -- Object-level latent masking inducing causal interaction dynamics (+20 % counterfactual VQA, 1 % of patch latent features).
- **[`galilai-group/counterfactual-WM` (Counterfactual World Models)](https://github.com/galilai-group/counterfactual-WM)** *(Python, MIT, ⭐ 76)* &middot; [`arXiv:2611.24778`](https://arxiv.org/abs/2611.24778) -- Residual reuse enabling Pearl rung-3 counterfactual "what if" reasoning inside JEPAs without paired counterfactual training data.
- **[`facebookresearch/robo_jepa` (RoboJEPA)](https://github.com/facebookresearch/robo_jepa)** *(Python, ⭐ 110)* &middot; [`arXiv:2610.10515`](https://arxiv.org/abs/2610.10515) -- Scaling laws for robotic latent world models built over frozen V-JEPA visual encoders across manipulation datasets.
- **[JEPA-WAM](https://arxiv.org/abs/2608.09381)** *(Lin, He, Bao, Zhao et al., 2026-08)* -- Integrates JEPA physical-future prediction directly into Vision-Language-Action (VLA) robot policies.
- **[`HaoranZhuExplorer/AD-E2E-JEPA` (Autonomous Driving JEPA)](https://github.com/HaoranZhuExplorer/AD-E2E-JEPA)** *(Python, Apache-2.0, ⭐ 85)* &middot; [`arXiv:2609.34085`](https://arxiv.org/abs/2609.34085) -- End-to-end latent autonomous driving JEPA counterpart to generative driving world models (`GAIA-1`/`GAIA-2`).
- **[`Gen-Verse/JEPA-Anything`](https://github.com/Gen-Verse/JEPA-Anything)** *(Python, Apache-2.0, ⭐ 434)* &middot; [`arXiv:2609.20800`](https://arxiv.org/abs/2609.20800) -- Domain-agnostic Orthogonal Predictive Factorization (`OPF`) across 7 scientific and physical worlds (vision, biology, clinical, control, molecules, physics, weather).
- **[UniJEPA](https://arxiv.org/abs/2608.07409)** *(2026-08)* &middot; **[IWM (Image World Models)](https://arxiv.org/abs/2403.00504)** *(Garrido, Assran, Ballas, Bardes, LeCun, 2024-03)* -- Unifying masked spatial JEPA, photometric transformation world models, and temporal/action video JEPAs.
- **[`galilai-group/llm-jepa` (LLM-JEPA)](https://github.com/galilai-group/llm-jepa)** *(Python, Apache-2.0, ⭐ 373)* &middot; [`arXiv:2509.14252`](https://arxiv.org/abs/2509.14252) -- Pairs JEPA latent prediction with LLM pretraining and fine-tuning across Llama 3, Gemma 2, and OLMo.
- **[JEPA-Reasoner](https://arxiv.org/abs/2512.19171)** *(Liu, Chen, Woodruff, 2025-12)* &middot; **[DLLM-JEPA](https://arxiv.org/abs/2606.00091)** *(2026-05)* -- Decoupling continuous JEPA latent reasoning from discrete token generation ("Talker" and masked-diffusion language models).
- **[The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987)** *(Huh, Cheung, Wang, Isola, MIT, ICML 2024)* &middot; **[`galilai-group/prh-proof` (Proving & Improving PRH with JEPAs)](https://github.com/galilai-group/prh-proof)** *(MIT, ⭐ 314, [`arXiv:2610.39302`](https://arxiv.org/abs/2610.39302), Balestriero & LeCun, 2026-10)* &middot; **[`klindtlab/lejepa-identifiability` (When Does LeJEPA Learn a World Model?)](https://github.com/klindtlab/lejepa-identifiability)** *(MIT, ⭐ 150, [`arXiv:2605.26379`](https://arxiv.org/abs/2605.26379))* -- Formal cross-modal alignment and linear identifiability theorems for JEPA world models.

### Collapse Prevention Evolution

| Generation | Method & Source | Mechanism | Measured Stability & Cost |
| :--- | :--- | :--- | :--- |
| **Gen 1 (2023-2024)** | EMA + Stop-Gradient (`I-JEPA` [`2301.08243`](https://arxiv.org/abs/2301.08243), `V-JEPA` [`2404.08471`](https://arxiv.org/abs/2404.08471)) | Target encoder updated via Exponential Moving Average of context weights | Scales with tuned momentum and learning-rate schedules |
| **Gen 2 (Nov 2025)** | `LeJEPA` `SIGReg` ([`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544), [HF `lejepa-vitb16`](https://huggingface.co/OK-AI/lejepa-vitb16-pretrain-in1k)) | 1D random-projection Gaussian goodness-of-fit regularizer | Linear time/memory complexity in ~50 lines; no EMA |
| **Gen 3 (Sep-Nov 2026)** | `SADL` ([`arXiv:2611.21596`](https://arxiv.org/abs/2611.21596), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), MIT, ⭐ 261) | One-sided upstream supply penalty `S(H, sg(Z))` behind BatchNorm projectors | Drops 10-seed collapse **50 % -> 0 %**, epoch-1 rank **3.4x to 6.4x**, **0.5 % to 0.8 %** step overhead |
| **Gen 3 (Sep 2026)** | `Lambda-JEPA` `SACReg` ([`arXiv:2609.35288`](https://arxiv.org/abs/2609.35288), [`berkerdemirel/lambda-jepa`](https://github.com/berkerdemirel/lambda-jepa), ⭐ 17) | Spectral anti-collapse regularization + lambda-balance on backbone features | Targets backbone dimensional collapse directly on image and V-JEPA 2 transfer |
| **Gen 3 (Nov 2026)** | `SVReg / Slow SVReg` ([`arXiv:2611.35007`](https://arxiv.org/abs/2611.35007), Ren et al.) | Sliced Variance Regularization balancing latent map geometry vs object content | Resolves smooth goal-progress geometry vs hard-to-predict object pose tradeoff |

<details id="demo-jepa-training">
<summary><img src="media/jepa-training-loop-collapse-evolution-thumb.webp" height="20" align="absmiddle" alt="preview thumbnail"> <b>View JEPA Training Loop & Collapse Evolution</b> <i>(Click to pop out full size)</i></summary>
<p align="center">
  <a href="https://gerryburde.com/articles/if-jepa-is-solved-ramifications-for-ai-robotics-and-world-models.html#how-jepa-training-works" target="_blank" rel="noopener noreferrer">
    <img src="media/jepa-training-loop-collapse-evolution.svg" alt="Four-Step JEPA Latent Training Loop and Three Generations of Collapse Prevention" width="680">
  </a>
</p>
</details>

### JEPA Domain Extensions (Audio, 3D, Motion, Graphs, Tabular & Biosignals)

| Model | Modality | Primary Artifacts | Core Mechanism |
| :--- | :--- | :--- | :--- |
| **MC-JEPA** | Video / Motion | [`arXiv:2307.12698`](https://arxiv.org/abs/2307.12698) | Joint optical-flow and content-feature latent prediction in one shared encoder |
| **A-JEPA** | Audio | [`arXiv:2311.15830`](https://arxiv.org/abs/2311.15830) | Masked spectrogram latent prediction across AudioSet without hand-crafted augmentations |
| **Point-JEPA** | 3D Point Clouds | [`arXiv:2404.16432`](https://arxiv.org/abs/2404.16432) / [`Ayumu-J-S/Point-JEPA`](https://github.com/Ayumu-J-S/Point-JEPA) (MIT, ⭐ 59) | Sequenced 3D point-patch latent prediction (WACV 2025) |
| **3D-JEPA** | 3D Scenes | [`arXiv:2409.15803`](https://arxiv.org/abs/2409.15803) / [HF `facebook/3d-jepa`](https://huggingface.co/facebook/3d-jepa) | Self-supervised 3D representation JEPA with public Meta FAIR checkpoints |
| **Graph-JEPA** | Graphs | [`arXiv:2309.16014`](https://arxiv.org/abs/2309.16014) / [`geriskenderi/graph-jepa`](https://github.com/geriskenderi/graph-jepa) (MIT, ⭐ 66) | Subgraph latent prediction without contrastive negative pairs |
| **T-JEPA** | Tabular | [`arXiv:2410.05016`](https://arxiv.org/abs/2410.05016) / [`jose-melo/t-jepa`](https://github.com/jose-melo/t-jepa) (MIT, ⭐ 37) | Augmentation-free tabular JEPA testing latent prediction outside perception (ICLR 2025) |
| **S-JEPA** | Multichannel EEG | [`arXiv:2403.11772`](https://arxiv.org/abs/2403.11772) / [`gioannides/s-jepa`](https://github.com/gioannides/s-jepa) (⭐ 20) | Dynamic spatial attention enabling cross-dataset EEG transfer across electrode layouts |
| **MJEPA** | Audio-Visual | [`arXiv:2606.25225`](https://arxiv.org/abs/2606.25225) | Unified single-encoder cross-modal audio-visual JEPA (Teotia, Bardes, Rabbat, Chopra) |
| **Audio-JEPA** | Audio / Speech | [`arXiv:2507.02915`](https://arxiv.org/abs/2507.02915) | JEPA latent prediction across general audio, speech, and acoustic scenes |
| **JEPA-T** | Image + Text | [`arXiv:2510.00974`](https://arxiv.org/abs/2510.00974) / [`justin-herry/JEPA-T`](https://github.com/justin-herry/JEPA-T) (MIT, ⭐ 26) | Text-fused JEPA latent conditioning paired with visual generation |
| **Le MuMo JEPA** | Multi-Modal | [`arXiv:2603.24327`](https://arxiv.org/abs/2603.24327) / [`ciemcornelissen/le-mumo-jepa`](https://github.com/ciemcornelissen/le-mumo-jepa) (Apache-2.0, ⭐ 4) | Extends LeJEPA regularization to multimodal streams via learnable fusion tokens |
| **Mol-JEPA** | Molecules / Bio | [`arXiv:2608.22642`](https://arxiv.org/abs/2608.22642) / [`Boehringer-Ingelheim/mol-jepa`](https://github.com/Boehringer-Ingelheim/mol-jepa) (⭐ 33) | Multimodal JEPA across molecular graphs, cellular phenotypes, binding affinity, and quantum properties |
| **Cell-JEPA** | Single-Cell Biology | [`arXiv:2602.02093`](https://arxiv.org/abs/2602.02093) | Student-teacher EMA JEPA for scRNA-seq (`0.72` vs `0.53` AvgBIO zero-shot PBMC-10K vs `scGPT` under >90 % dropout; perturbation delta still open) |

---

## Tier L: Latent World Models (Control, Code, Web & Science)

Non-JEPA latent dynamics models queried for closed-loop planning, software execution lookahead, or physical rollout.

| Model | Pillar | Primary Artifacts | Highlight |
| :--- | :--- | :--- | :--- |
| **DINO-WM** | Embodied Control | [`arXiv:2411.04983`](https://arxiv.org/abs/2411.04983) / [`gaoyuezhou/dino_wm`](https://github.com/gaoyuezhou/dino_wm) (MIT, ⭐ 642) | ICML 2025; latent dynamics over frozen DINOv2 patches for zero-shot visual goal planning |
| **TD-MPC2** | Embodied Control | [`arXiv:2310.16828`](https://arxiv.org/abs/2310.16828) / [`nicklashansen/tdmpc2`](https://github.com/nicklashansen/tdmpc2) (MIT, ⭐ 1,020) | ICLR 2024; 317M decoder-free implicit world model mastering 104 continuous control tasks |
| **DreamerV3** | Embodied Control | [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104) / [`danijar/dreamerv3`](https://github.com/danijar/dreamerv3) (MIT, ⭐ 4,074) | Nature 2025; fixed-hyperparameter RSSM world model mastering 150+ tasks and Minecraft diamonds |
| **Dreamer 4** | Embodied Control | [`arXiv:2509.24527`](https://arxiv.org/abs/2509.24527) | Trains agents entirely inside an offline scalable world model to mine diamonds from imagination |
| **CWM (32B)** | Code World Models | [`arXiv:2510.02387`](https://arxiv.org/abs/2510.02387) / [`facebookresearch/cwm`](https://github.com/facebookresearch/cwm) (⭐ 923) / [HF `facebook/cwm`](https://huggingface.co/facebook/cwm) | 32B open-weights model (131k context) mid-trained on Python and Docker execution traces |
| **WebDreamer** | Code & Web Agents | [`arXiv:2411.06559`](https://arxiv.org/abs/2411.06559) / [`OSU-NLP-Group/WebDreamer`](https://github.com/OSU-NLP-Group/WebDreamer) (⭐ 109) | Uses LLM lookahead to simulate candidate web UI state transitions before clicking |
| **GraphCast / WeatherNext** | Scientific Surrogate | [`arXiv:2212.12794`](https://arxiv.org/abs/2212.12794) / [`google-deepmind/weathernext`](https://github.com/google-deepmind/weathernext) (Apache-2.0, ⭐ 7,784) | Science 2023; 10-day global weather rollout in under 1 minute beating numerical HRES on 90 % of targets |

---

## Tier G: Generative Interactive World Models (Comparison Tier)

Action- or prompt-conditioned closed-loop video/token generators tracked strictly as pixel-space comparison baselines against Tier J and Tier L latent world models. Non-interactive text-to-video models are excluded.

| Model | Primary Artifacts | Open Weights | Role as Comparison Baseline |
| :--- | :--- | :--- | :--- |
| **NVIDIA Cosmos** | [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575) / [HF Diffusion-7B](https://huggingface.co/nvidia/Cosmos-1.0-Diffusion-7B-Text2World) / [HF AR-4B](https://huggingface.co/nvidia/Cosmos-1.0-Autoregressive-4B) | Yes (NVIDIA Open Model) | Primary open-weights 4B to 14B physical-AI video generator pretrained on 20 million hours |
| **Genie Family (1 / 2 / 3)** | [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391) (Genie 1 paper; Genie 2/3 closed demos) | No | Reference point for unsupervised latent actions and playable generated 3D environments |
| **GAIA-1** | [`arXiv:2309.17080`](https://arxiv.org/abs/2309.17080) | No | 9B autoregressive + diffusion autonomous driving world model trained on 4,700 UK driving hours |
| **GAIA-2** | [`arXiv:2503.20523`](https://arxiv.org/abs/2503.20523) | No | Multi-camera controllable driving world model for rare safety-critical edge-case rollouts |
| **DIAMOND** | [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399) / [`eloialonso/diamond`](https://github.com/eloialonso/diamond) (MIT, ⭐ 2,140) | Yes (MIT) | NeurIPS 2024 Spotlight; pixel diffusion world model reaching 1.46 Atari 100k HNS + playable CS:GO |
| **iVideoGPT** | [`arXiv:2405.15223`](https://arxiv.org/abs/2405.15223) / [`thuml/iVideoGPT`](https://github.com/thuml/iVideoGPT) (MIT, ⭐ 190) | Yes (MIT) | NeurIPS 2024; interactive tokenized video transformer bridging token models and visual MPC |
| **UniSim** | [`arXiv:2310.06114`](https://arxiv.org/abs/2310.06114) | No | ICLR 2024 Oral; action- and language-conditioned video diffusion universal simulator |
| **Oasis (500M)** | [Decart Release](https://www.decart.ai/articles/oasis-interactive-ai-video-game-model) / [HF `Etched/oasis-500m`](https://huggingface.co/Etched/oasis-500m) | Yes (Research) | 500M real-time Minecraft generator illustrating object-permanence drift in pixel models |

---

## Benchmarks & 6-Gate Evaluation Substrate

| Benchmark | Primary Artifacts | Gates Operationalized | What It Proves |
| :--- | :--- | :--- | :--- |
| **V-JEPA Intuitive Physics** | [`arXiv:2502.11831`](https://arxiv.org/abs/2502.11831) | Gates 2, 3, 6 | Latent video prediction beats pixel-generative models and MLLMs on physical impossibility |
| **IntPhys 2** | [`arXiv:2506.09849`](https://arxiv.org/abs/2506.09849) / [`facebookresearch/IntPhys2`](https://github.com/facebookresearch/IntPhys2) (⭐ 119) | Gates 2, 5, 6 | Violation-of-expectation benchmark testing object permanence, solidity, and continuity |
| **PhyGenBench** | [`arXiv:2410.05363`](https://arxiv.org/abs/2410.05363) / [`PhyGenBench/PhyGenBench`](https://github.com/PhyGenBench/PhyGenBench) (⭐ 1) | Gates 2, 6 | 160 prompts spanning 27 physical laws across mechanics, optics, thermal, and materials |
| **WorldModelBench** | [`arXiv:2502.20694`](https://arxiv.org/abs/2502.20694) / [`WorldModelBench-Team/WorldModelBench`](https://github.com/WorldModelBench-Team/WorldModelBench) (⭐ 52) | Gates 4, 6 | Evaluates video generators as world models on physics adherence and commonsense |
| **OGBench** | [`arXiv:2410.20092`](https://arxiv.org/abs/2410.20092) / [`seohongpark/ogbench`](https://github.com/seohongpark/ogbench) (MIT, ⭐ 531) | Gates 1, 4 | 85 offline goal-conditioned tasks stress-testing long-horizon stitching and multi-seed stability |
| **DROID** | [`arXiv:2403.12945`](https://arxiv.org/abs/2403.12945) / [`droid-dataset/droid`](https://github.com/droid-dataset/droid) (⭐ 479) | Gates 2, 5 | 76,000 real Franka robot trajectories across 564 scenes and 13 labs for real-hardware OOD tests |

---

## Live Claims & Canonical 6-Gate Verification Rubric

Pre-release announcements stay quarantined in `Tier C` (`status: unverified`) until independent labs verify all six canonical gates defined in `data/world-model-catalog.json`:

1. **Multi-Seed Collapse & Upstream Rank:** Train across 10+ random seeds and report upstream encoder effective rank, not only post-projector embeddings.
2. **Zero Slow-Feature Blindness:** Verify fine-grained fast motion and contact physics survive latent compression without smoothing away.
3. **Unified Cross-Modal Latent Transfer:** Demonstrate one frozen latent geometry serving vision, language, audio, and control rather than stitched adapters.
4. **Long-Horizon & Closed-Loop Stability:** Hold coherent multi-step plans across 30+ second tasks and measure closed-loop recovery latency.
5. **Out-of-Distribution Real Hardware:** Publish unedited physical robot rollouts across unseen objects, lighting, and friction regimes.
6. **Compute-Matched Baselines & Independent Replication:** Beat matched-FLOP baselines (`V-JEPA 2.1`, `VL-JEPA`, `TD-MPC2`, frontier VLAs/LLMs) with independent third-party reproduction.

<details id="demo-six-gates">
<summary><img src="media/jepa-impact-and-six-proof-gates-thumb.webp" height="20" align="absmiddle" alt="preview thumbnail"> <b>View Five Shockwaves vs. Six Proof Gates</b> <i>(Click to pop out full size)</i></summary>
<p align="center">
  <a href="https://gerryburde.com/articles/if-jepa-is-solved-ramifications-for-ai-robotics-and-world-models.html#reality-check-gates" target="_blank" rel="noopener noreferrer">
    <img src="media/jepa-impact-and-six-proof-gates.svg" alt="Potential Ramifications of Solved Multimodal JEPA vs. Six Falsifiable Proof Gates" width="680">
  </a>
</p>
</details>

| Claim / Release | Date | Status | Artifacts | Gates Cleared |
| :--- | :--- | :--- | :--- | :--- |
| **Junhan Sun ("Completely Solved Multimodal JEPA")** ([Homepage](https://davidsunok.github.io/), [`hhxpoint/solved-jepa`](https://github.com/hhxpoint/solved-jepa)) | 2026-12-13 | `unverified` | No official paper, code, or weights published yet | `0 / 6` official gates cleared as of 2026-12-17 |
| **`vanwayplus/open_solved_jepa`** ([GitHub](https://github.com/vanwayplus/open_solved_jepa), MIT, ⭐ 645) | 2026-12-14 | `unverified` *(unofficial 3rd-party audit)* | Code + MuJoCo JSONs (`15.16M` train, `1.62 ms` eager / `0.44 ms` CUDA Graph, `46.7 %` 20-shot LIBERO-40, `23.3 %` LIBERO-10, `0.0 %` clutter); no `.pt` weights | `3 / 6` partial audit (`G1`/`G2`/`G5` pass; `G3` weights, `G4` matched VLA, `G6` independent replication fail) |

---

## Technical Articles, Guides & Keynotes

- **[World Model Atlas Interactive Explorer](https://gerryburde.com/world-model-atlas/)** *(Gerry Burde, Dec 2026)* -- Searchable web directory filtering all 64 entries by tier, pillar, modality, open weights, and verification status.
- **[If JEPA Is Solved: What Unified World Models Would Change for AI, Robotics, and Compute](https://gerryburde.com/articles/if-jepa-is-solved-ramifications-for-ai-robotics-and-world-models.html)** *(Gerry Burde, Dec 2026)* -- Full breakdown of the 2025-2026 JEPA stack, 4-step training loop, coding tradeoffs, and the 6-gate rubric.
- **[World Models: Enabling the Next AI Revolution (ETH Zurich Keynote)](https://www.youtube.com/watch?v=72Xj8k5WQX4)** *(Yann LeCun)* -- Technical lecture explaining why latent world models beat raw pixel/token reconstruction.
- **[Colloquium Dec 11, 2025: World Models and the Future of AI (NYU Physics)](https://www.youtube.com/watch?v=2j78HCv6P5o)** *(Yann LeCun)* -- Academic colloquium outlining JEPA, self-supervised video understanding, and physical reasoning.
- **[Deep Dive into Yann LeCun's JEPA](https://rohitbandaru.github.io/blog/JEPA-Deep-Dive/)** *(Rohit Bandaru)* -- Primer covering Energy-Based Models, `I-JEPA`, `V-JEPA`, `MC-JEPA`, and `V-JEPA 2`.

---

## Validation & License

Run `make test` to execute `./scripts/validate.rs` and its embedded Rust unit tests across `README.md`, `media/`, `data/world-model-catalog.json` (`v0.0.2`), and `data/world-models-v1.json`. Licensed under [CC BY 4.0](LICENSE); arXiv bibliographic metadata in `data/world-models-v1.json` is under arXiv's [CC0 1.0 Public Domain Dedication](https://info.arxiv.org/help/license/index.html#metadata-license).
