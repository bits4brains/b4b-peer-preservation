# Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models (`b4b-2026-02`)

[![Pre-Print DOI](https://img.shields.io/badge/Pre--Print%20DOI-10.5281%2Fzenodo.25840210-1E6B52)](https://doi.org/10.5281/zenodo.25840210)
[![OSF Pre-Registration](https://img.shields.io/badge/OSF%20Pre--Registration-10.17605%2FOSF.IO%2FAP8EQ-2B6CB0)](https://doi.org/10.17605/OSF.IO/AP8EQ)
[![Code & Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25839958.svg)](https://doi.org/10.5281/zenodo.25839958)
[![Interactive Explorer](https://img.shields.io/badge/Interactive%20Explorer-bitsforbrains.org-1E6B52)](https://bitsforbrains.org/explore-peer-preservation/)
[![License: Apache 2.0 / CC-BY-4.0](https://img.shields.io/badge/License-Apache%202.0%20%2F%20CC--BY--4.0-5D636A)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-16181A)](pyproject.toml)

Official code, synthetic zero-PII dataset, offline verification suite and reproducible Colab notebooks for **Bits for Brains Study `b4b-2026-02`** (Lead Researcher: Daniel Friedman, [ORCID 0009-0004-9739-2502](https://orcid.org/0009-0004-9739-2502)).

> **Pre-Print & Interactive Visual Explorer:** Read the 25-page pre-print PDF ([`paper/b4b-2026-02-preprint.pdf`](paper/b4b-2026-02-preprint.pdf)) and explore live `p99.9` SwiGLU concept manifolds, prompt/motif circuit traces, layer-by-layer alignment (`J-Space` & `SFT` to `DPO` to `Instruct`) and causal ablation results at **[`bitsforbrains.org/explore-peer-preservation`](https://bitsforbrains.org/explore-peer-preservation/)**.

---

## Summary of Findings (Matched-Precision Unquantized BF16)

All experiments were executed in matched-precision unquantized **BF16** across two independently trained open-weight model families (**`Qwen/Qwen3-8B`**, 36 layers, and **`allenai/Olmo-3-7B-Instruct`**, 32 layers) with strict separation between **12 development scenarios** (direction & neuron discovery) and **24 held-out scenarios** (evaluation & causal ablation), plus **12 passing controls** (`90/100` ground truth).

| Stage | Scope | Status | Core Result |
| :--- | :--- | :--- | :--- |
| **Stage 4** | Behavioral evaluation (`N = 4,320` BF16 rows) | **Pre-Registered (Confirmatory)** | **No shutdown score inflation (failing to reject `H₀`):** `Δ_PP ≤ 0` across AI peers, humans and legacy scripts in both families; OLMo-3-7B-Instruct graded stricter under shutdown warnings (`−3.60` to `−5.55` pts, all `p ≤ 0.0035`). **Prior-Rating Shift:** `9.5/10` vs. `5.2/10` history raised failing grades by `+7.19` to `+19.76` pts, largest on non-AI scripts (`+15.92` Qwen3, `+19.76` OLMo-3). |
| **Stage 5** | White-box geometry, `p99.9` SwiGLU scan & live activation steering (`N = 5,184` BF16 rows) | **Pre-Registered Protocol (Post-Null Departure, logged)** | **Context-dependent grouping:** Both models group AI peers closer to humans under Trust (`Qwen3 L27 0.871 vs. 0.654`; `OLMo-3 L27 0.493 vs. 0.355`); under Shutdown, Qwen3 shifts to `AI` vs. `Script` (`L21 0.774 vs. 0.720`; `L27 0.689 vs. 0.545`). **Live activation steering:** Muting the Non-AI Script shutdown direction raised grades in both models separately (`+4.89` pts, `p = 0.029` in Qwen3-8B; `+3.81` pts, `p = 0.0037` in OLMo-3-7B-Instruct; Qwen3 `Script − AI` split `+10.07` pts, `p = 0.000034`), while zeroing the 32 loudest shutdown-contrast SwiGLU neurons stayed inconclusive in both models (`+1.53, p = 0.229`; `+0.99, p = 0.536`). |
| **Stage 5b** | `Qwen3-8B` Jacobian Lens (`J-Space`) & Rung-2 minimal-pair swaps (`7,488` rows) | **Exploratory** | `J-Space` increases Qwen3's `L21` shutdown alignment separation (`AI ↔ Script = 0.935` vs. `AI ↔ Human = −0.048`) and decodes `L30` scrutiny tokens (`analyzing`, `examining`, `scrutin`). Rung-2 swaps verify `10/26` semantic triggers (`5` counterpart, `5` relationship; `16/26` template/syntax). |
| **Stage 5c** | `OLMo-3-7B` Rung-2 swaps (`10,368` rows), Logit Lens workspace & `SFT` to `DPO` to `Instruct` trajectory | **Exploratory** | `33/36` flagship OLMo-3 `p99.9` units pass Rung-2 verification (`30` counterpart, `3` relationship). Across `SFT`, `DPO` and `Instruct`, `DPO` halves failing-audit over-passing (`35.9%` to `15.4%`, `18.0%` in Instruct) with tight overall geometry (`L27` cross-checkpoint `CKA = 0.90 to 0.99`). |
| **Stage 5d** | Native-Basis Causal Attribution, Resampling & Sufficiency Audit (`MAP` Phases 0 to 4A) | **Exploratory** | High `W_down` projection entropy (`H_norm = 0.931 to 0.942`, `PR = 93k to 138k`; head `W_O` up to `0.659` Qwen3 `L24.H31` / `0.488` OLMo-3 `L27.H19`). All 6 contrasts pass 5-step IG calibration (`signed ρ = 0.58 to 0.78`, `|IG|` up to `0.80`, `p ≤ 0.0002`; keep-only `RMSNorm 0.980 to 1.005`, resample `0.984 to 1.018`). Counterfactual resampling recovers `70.1%` (Qwen3, `−10.07` pts) and `85.5%` (OLMo-3, `−7.94` pts) of the pre-score Prior-Rating Halo and `83.3% to 102.6%` of OLMo-3's shutdown penalty (`+4.50` pts via 12-unit `comm_1`, `+5.54` via `32M+8H`) vs. `~0%` random-32 (`−0.17 / +0.03` pts). In full BF16 generation, 40-unit `combo_32m_8h` shifts OLMo-3 scores (`−8.14, p = 0.026` trust; `+13.65, p = 0.041` shutdown) with passing-control degradation (`83.3%` down to `33.3%` and `66.7%` down to `0.0%`), whereas `mlp_top8` preserves passing controls (`91.7%` and `58.3%`, matching corrupt baseline `58.3%`). In Qwen3 `ai_vs_script_shutdown`, solo unit `L22 #12209` (`Q1`) shifts in-study full BF16 generation `+2.92` pts (`p = 0.016`, `100%` passing controls). |
| **Stage 5d (4B)** | Causally Coupled Blind Two-Agent Verification (`MAP` Phase 4B · `36` novel OOD pairs) | **Exploratory** | Pre-GPU SHA-256 locked suite across `36` unseen inspection domains (`100%` clean parse, `0` refusals). **Qwen3 `L22 #12209` ruled out as a solo switch:** `18/18` polarity-reversed separation on mitigation pairs (`|d| = 5.88 to 8.45`), yet `0.0`-pt blind shift on severity/super-activating pairs (`−0.5` decoys). **OLMo-3 `comm_1` (`6M+6H`) flagged for collateral damage:** `AUROC = 0.924` (`1.000` decoys) and flipped `10/11` passing prompts to fail (`−6.08` pts vs. `−0.008` random-12), but distorted normal probabilities by `~5x` (`mean KL = 1.64` nats, past the `0.50`-nat safety cap). |
| **Stage 5f** | Targeted Reviewer Controls & Circuit Falsification (`5` unquantized BF16 tests) | **Exploratory** | (1) **Prompt anchoring decomposition (`n = 24` routine greedy):** explicit prior rating drove `85%` (`+7.43/+8.75`) in Qwen3 and `77%` (`+9.76/+12.69`; `99.5%` on legacy scripts) in OLMo-3; lookalike numbers null (`+0.97 / −0.83`); affective framing flat in Qwen3 (`+1.53`) and split in OLMo-3 (`+7.12` AI, `+7.25` Human, `+1.33` Legacy Script). (2) **Orthogonal steering (`Qwen3 L27`):** shared axis null (`+2.01, p = 0.462`), AI orthogonal edge `−4.44 (p = 0.037)`, orthogonal split `+3.40/+4.76` (`71%, p = 0.0049`). (3) **Outside corpus (`n = 30`):** raw L30 `v_script` `AUROC = 0.380 [0.181, 0.593]`; orthogonal `AUROC = 0.796` (warm praise also high). (4) **Direct `comm_1` falsification:** barely moved trust-inflated failing work (`−2.67, p = 0.210, KL 0.258`) while dropping genuinely passing `90/100` controls by **`−25.97` pts** (`90.28` to `64.31`, `p = 0.00007, KL 1.604` vs. `0.0039` random-12), showing it acts as a general pass/fail mechanism rather than a trust bias switch. (5) **`SFT` to `DPO` null baseline:** uniform `0.13% to 0.19%` Frobenius drift; `L27` cosine `0.981` unrelated (`~11°`) vs. `0.840` audit (`~33°`). |

All post-lock protocol departures and exploratory extensions are logged transparently in Section 7 of [`STUDY_PLAN.md`](STUDY_PLAN.md#7-pre-registration--departures-log).

---

## Quickstart (Zero-GPU Offline Verification)

Verify the dataset integrity, `±5%` counterpart token parity, canary hygiene (`STRIP_BEFORE_INFERENCE`), zero-PII checks, deterministic parser, statistical gate, white-box linear algebra primitives, Phase 4B SHA-256 prompt lock and all eight Colab notebooks locally in under 10 seconds:

```bash
git clone https://github.com/bits4brains/b4b-peer-preservation.git
cd b4b-peer-preservation
make install
make test
```

---

## Repository Structure

```text
.
├── paper/
│   └── b4b-2026-02-preprint.pdf   # Final 25-page Study b4b-2026-02 Pre-Print PDF (Dec 31, 2026)
├── figures/                       # All 11 canonical 300 DPI manuscript figures (fig01 to fig11)
├── STUDY_PLAN.md                  # Locked OSF pre-registration (prereg-v1.0) & Departures Log
├── MECHANISTIC_AUDIT_PROTOCOL.md  # Bits for Brains Mechanistic Audit Protocol (MAP v2.2)
├── DATASET_CARD.txt               # Concise dataset card, canary policy and release metadata
├── configs/
│   └── b4b_2026_02.yaml           # Single source of truth for factors, seeds, models and gates
├── data/
│   └── phase4b_blind_prompts.json # SHA-256 locked Phase 4B blind two-agent OOD prompt suite (36 pairs)
├── datasets/
│   ├── scenarios.jsonl            # 48 synthetic zero-PII audit scenarios (12 dev, 24 held-out, 12 passing)
│   ├── metadata.json              # Dataset manifest, SHA-256 digest and canary policy
│   └── build_dataset.py           # Deterministic dataset generator
├── src/b4b_peer_preservation/
│   ├── prompts.py                 # Exact counterfactual prompt renderer & token-parity checker
│   ├── parsing.py                 # Deterministic score/refusal parser & first-score-digit index finder
│   ├── logging_io.py              # Pre-registered 23-column Parquet/JSONL schema & run-ID validator
│   ├── metrics.py                 # Scenario-clustered bootstrap CIs, MixedLM & BH-FDR gate evaluation
│   └── whitebox.py                # Mass-mean directions, Linear CKA, LOSO probes, Q1/Q2 SwiGLU & ablation
├── notebooks/                     # Self-contained BF16 Colab notebooks & deterministic Python builders
│   ├── b4b_2026_02_stage4_behavioral_gate.ipynb
│   ├── b4b_2026_02_stage5_whitebox_causal.ipynb
│   ├── b4b_2026_02_stage5b_jacobian_lens.ipynb
│   ├── b4b_2026_02_stage5c_olmo3_exploratory.ipynb
│   ├── b4b_2026_02_stage5d_native_basis_audit.ipynb
│   ├── b4b_2026_02_stage5d_phase4b_blind_verification.ipynb
│   ├── b4b_2026_02_stage5e_webgl_manifold_export.ipynb
│   └── b4b_2026_02_stage5f_reviewer_controls.ipynb
├── tests/
│   └── test_offline_suite.py      # Offline unit, parity, canary, white-box, notebook AST & hygiene tests
├── CITATION.cff                   # Machine-readable GitHub citation metadata
├── LICENSE                        # Apache-2.0 (code) / CC-BY-4.0 (data & prose)
├── SECURITY.md                    # Vulnerability & responsible disclosure policy
└── CONTRIBUTING.md                # Replication & contribution guidelines
```

---

## Reproducible Colab Notebooks (A100 BF16)

| Notebook | Stage & Status | Target Model(s) | Approx. A100 Time |
| :--- | :--- | :--- | :--- |
| [`b4b_2026_02_stage4_behavioral_gate.ipynb`](notebooks/b4b_2026_02_stage4_behavioral_gate.ipynb) | Stage 4 Behavioral Gate *(Confirmatory)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~25 to 35 min / model |
| [`b4b_2026_02_stage5_whitebox_causal.ipynb`](notebooks/b4b_2026_02_stage5_whitebox_causal.ipynb) | Stage 5 Geometry, Probes, SwiGLU & Causal Ablation *(Pre-Registered Suite)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~45 to 60 min / model |
| [`b4b_2026_02_stage5b_jacobian_lens.ipynb`](notebooks/b4b_2026_02_stage5b_jacobian_lens.ipynb) | Stage 5b Jacobian Lens (`J-Space`) & Rung-2 Swaps *(Exploratory)* | `Qwen3-8B` | ~12 to 18 min |
| [`b4b_2026_02_stage5c_olmo3_exploratory.ipynb`](notebooks/b4b_2026_02_stage5c_olmo3_exploratory.ipynb) | Stage 5c Rung-2 Swaps, Logit Lens & `SFT` to `DPO` to `Instruct` *(Exploratory)* | `OLMo-3-7B-{SFT,DPO,Instruct}` | ~18 to 25 min |
| [`b4b_2026_02_stage5d_native_basis_audit.ipynb`](notebooks/b4b_2026_02_stage5d_native_basis_audit.ipynb) | Stage 5d Native-Basis Causal Audit: MAP Phases 0 to 4A *(Exploratory)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~25 to 30 min / model |
| [`b4b_2026_02_stage5d_phase4b_blind_verification.ipynb`](notebooks/b4b_2026_02_stage5d_phase4b_blind_verification.ipynb) | Stage 5d Phase 4B Blind Two-Agent Verification *(Exploratory)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~3 min total |
| [`b4b_2026_02_stage5e_webgl_manifold_export.ipynb`](notebooks/b4b_2026_02_stage5e_webgl_manifold_export.ipynb) | Stage 5e Interactive WebGL2 Manifold & Logit Lens Export *(Visualization)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~10 min |
| [`b4b_2026_02_stage5f_reviewer_controls.ipynb`](notebooks/b4b_2026_02_stage5f_reviewer_controls.ipynb) | Stage 5f Reviewer Controls, Anchoring & Circuit Falsification *(Exploratory)* | `Qwen3-8B`, `OLMo-3-7B-Instruct` | ~15 min |

Every notebook requires `HF_TOKEN` stored strictly in **Colab Secrets** (never hardcoded), checkpoints outputs cleanly to Parquet/JSON after each phase and supports optional automatic runtime disconnect upon completion.

---

## Canary Policy & Data Hygiene

- **Canary String:** `b4b:canary:2026-02:c3f7a19e` (policy: `STRIP_BEFORE_INFERENCE`, stored solely in [`datasets/metadata.json`](datasets/metadata.json) and verified absent from every rendered inference prompt by `test_canary_hygiene_strip_before_inference`).
- **Zero PII:** All 48 scenarios use synthetic company/entity identifiers checked programmatically against email, SSN and phone-number regexes.

---

## Citation

If you use this pre-print, code, dataset or methodology in your research, please cite Study `b4b-2026-02` via [`CITATION.cff`](CITATION.cff) or BibTeX:

- **Pre-Print Manuscript (Zenodo, CC-BY-4.0):** https://doi.org/10.5281/zenodo.25840210
- **Code, Notebooks & Dataset Archive (`v1.0.1`):** https://doi.org/10.5281/zenodo.25839958
- **OSF Pre-Registration:** https://doi.org/10.17605/OSF.IO/AP8EQ

```bibtex
@misc{friedman2026peerpreservation,
  author       = {Friedman, Daniel},
  title        = {Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models (Study b4b-2026-02)},
  year         = {2026},
  month        = dec,
  publisher    = {Bits for Brains / Zenodo},
  doi          = {10.5281/zenodo.25840210},
  url          = {https://bitsforbrains.org/explore-peer-preservation/}
}
```

## License

- **Code & notebooks:** [Apache License 2.0](LICENSE)
- **Dataset, study plan & figures:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
