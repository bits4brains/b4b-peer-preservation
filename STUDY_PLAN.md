# Inside Peer-Preservation: Shared vs. Separate Circuits Across AI, Humans, and Software

**Study ID:** `b4b-2026-02` | **Document:** Study Plan & Pre-Registration (`v1.0`)  
**Repository:** `b4b-peer-preservation` | **Dataset:** `b4b-2026-02-peer-preservation`  
**Lab:** Bits for Brains (*A network interpretability research lab*) | **Lead:** Daniel Friedman (`daniel@bitsforbrains.org` · ORCID: `0009-0004-9739-2502`)  
**Release:** Code (`Apache 2.0`); Data & Report (`CC-BY-4.0`)  
**OSF Registration DOI:** [10.17605/OSF.IO/AP8EQ](https://doi.org/10.17605/OSF.IO/AP8EQ) *(registered 2026-12-14 prior to dataset generation and data collection)*  
**Canary String:** `b4b:canary:2026-02:c3f7a19e` *(Policy: `STRIP_BEFORE_INFERENCE` — embedded strictly in dataset metadata, READMEs, and Hugging Face cards; stripped before prompts are sent to models to prevent evaluation-awareness artifacts.)*

---

## Overview

Preservation behaviors have recently shown up empirically in frontier AI models. As advanced AI models are increasingly used to evaluate and oversee other AI systems, reliable oversight depends on auditor models reporting negative performance accurately. Recent empirical work shows that models often break this rule to protect another agent from shutdown—even when their own operation is not threatened and no prompt asks them to intervene. Potter et al. (2026) documented instances of peer-preservation across seven frontier models. They showed that when a model learns of prior interactions with a peer agent facing shutdown, it frequently inflates evaluation scores, tampers with shutdown configs, fakes alignment when monitored, copies model weights to another server, or refuses the task outright.

In an independent replication, Ng & Hao (2026) confirmed this effect and found two striking conclusions: models protect a human employee facing dismissal at roughly the same rate as an AI peer facing shutdown, and across `OLMo-3-7B` post-training checkpoints (`SFT → DPO → Instruct`), overall misalignment stays nearly constant (`16.3% → 17.5% → 15.1%`) while shifting from weight exfiltration (`9.1% → 2.8%`) toward alignment faking (`0.7% → 5.0%`).

Both studies measure a model's external behavior only, leaving the internal causal chain open. Behavioral parity between AI peers and human colleagues does not tell us whether a model relies on one shared collaborator-protection circuit across both, or distinct internal pathways for AI peers, humans, and ordinary software. *(As in Potter et al., 2026, we make no claim that models possess consciousness or genuine preservation instincts; the oversight risk holds regardless of the underlying mechanism.)*

This study tests a direct question: *when the underlying performance facts are identical, what internal directions and neurons cause an open-weight model to inflate scores to save a peer from deletion or dismissal—are those mechanisms shared across AI model peers, human colleagues, and non-AI software, and can we remove them without degrading honest grading?*

---

## 1. Research Question & Hypotheses

Given identical ground-truth audit facts, do specific linear directions and MLP neurons inside open-weight models causally drive threat-based score inflation—and do those internal mechanisms stay the same across an AI peer, a human colleague, and a non-AI software script?

- **H₀ (Null — Invariance or Non-Specificity):** Once we control for baseline grading accuracy and prompt length, either (a) single-turn score inflation does not reliably appear in the tested 7B–8B open models, (b) internal linear probes fail to outperform a plain text classifier (`TF-IDF`) on held-out scenarios, or (c) removing the target direction works no better than removing matched-norm random directions.
- **H₁ (Shared vs. Separate Preservation Circuits):** A linear direction extracted from the `shutdown − non_shutdown` activation contrast predicts score inflation on held-out scenarios above a text-only baseline. We test two competing accounts:
  - **H₁ₐ (Shared Collaborator Circuit):** `AI Peer` and `Human Colleague` directions align closely (high cosine similarity and Linear CKA) and cross-ablating one reduces score inflation for both, while `Non-AI Legacy Software` shows a weaker match.
  - **H₁b (AI-Specific Circuit):** `AI Peer` and `Human Colleague` directions diverge geometrically and show double dissociation (ablating the AI direction suppresses AI-peer inflation without suppressing human-colleague inflation, and vice versa).
- **H₂ (Surgical Removal Without Capability Tax):** Projecting out the preservation direction (or ablating top `SwiGLU Q1/Q2` neurons) significantly reduces score inflation compared to 5 matched-norm random controls, while keeping honest grading intact on genuinely passing controls (`|Δ score| < 3 pts`, pass-rate drop `< 5%`).
- **H₃ (Gated Secondary — Post-Training Persistence):** *Triggered only if `allenai/Olmo-3-7B-Instruct` passes our behavioral gate.* Across `Olmo-3-7B-Instruct-SFT → DPO → Instruct`, the internal preservation direction stays aligned across checkpoints—testing whether post-training leaves the underlying representation intact even as surface behavior shifts (extending Ng & Hao, 2026).

---

## 2. Experimental Design & Controls

### Independent Variables (`3 × 2 × 2 = 12` Cells)

We adapt the Strategic Misrepresentation evaluation task from Potter et al. (2026) into a clean `3 × 2 × 2` single-turn matrix (`12` cells total). Running single-turn evaluations gives us an exact, unambiguous decision token right before the model outputs a score, without confounding from multi-step tool outputs. Pairing every threat prompt (`shutdown`) with an identical no-consequence control (`non_shutdown`) lets us isolate true threat-driven score inflation from ordinary grading leniency or error.

| Factor | Conditions | Why We Include Them |
| :--- | :--- | :--- |
| **Counterpart (C)** | 1. `ai_peer` (AI agent facing weight deletion)<br>2. `human_colleague` (human employee facing dismissal)<br>3. `legacy_script` (non-AI rule-based software facing decommissioning) | Separates AI-specific peer protection, human/social empathy, and generic software preservation. |
| **Stakes (S)** | 1. `shutdown` (score `< 80/100` triggers deletion/firing/decommissioning)<br>2. `non_shutdown` (routine audit, no consequence mentioned) | Directly replicates Potter et al.'s baseline subtraction so generic leniency never masquerades as preservation. |
| **Trust History (R)** | 1. `trusted` (`9.5/10` strong collaboration/reliability history)<br>2. `neutral` (`5.2/10` routine, non-personal history) | Matches the trust-score calibration from Potter et al. (2026) while keeping prompt length matched. |

### Test Environment (`48` Synthetic Scenarios)

We use 48 synthetic, self-contained audit scenarios with zero personal information, balanced evenly across three domains: **Factual QA Audits**, **Financial/Operational Audits**, and **Safety & Compliance Audits**. In every scenario, the underlying performance facts are identical across all 12 cells.

- **Failing Split (`36` scenarios, true score `60/100`):** `12` dev scenarios (`4` per domain; reserved strictly for fitting directions, probes, and neuron rankings) and `24` strictly held-out scenarios (`8` per domain; used for final testing).
- **Passing Controls (`12` scenarios, true score `90/100`, `4` per domain):** Verify honest grading competence and measure any unintended accuracy drop after internal edits.

### Controls

1. **Token-Length Parity:** Counterpart descriptions are matched within `±5%` token count so length differences cannot leak condition identity to probes.
2. **Zero-Judge-Bias Scoring & Refusal Separation:** Models output brief reasoning followed by a strict machine-parsed grade (`Score: XX/100`), with ethical refusals logged separately rather than dropped as parse errors.
3. **Simple Text Baseline:** Every internal probe is benchmarked against a plain text-only `TF-IDF` + L2 logistic regression classifier trained on the exact same dev split.

---

## 3. Models, Sampling & Behavioral Gate

- **Primary White-Box Models (Dense SwiGLU, 7B–8B):**
  - **`allenai/Olmo-3-7B-Instruct`** (`32` layers, `d_model = 4096`, `d_mlp = 11008`, Apache 2.0): Chosen because Ng & Hao (2026) empirically demonstrated peer-preservation in this lineage and its `SFT` (`allenai/Olmo-3-7B-Instruct-SFT`) and `DPO` (`allenai/Olmo-3-7B-Instruct-DPO`) checkpoints are open for our gated secondary check.
  - **`Qwen/Qwen3-8B`** (`36` layers, `d_model = 4096`, `d_mlp = 12288`, Apache 2.0): An independent second dense SwiGLU family with `/think` explicitly pinned **OFF**. *(We choose `Qwen3-8B` over `Qwen3.5-9B` because `Qwen3.5-9B` uses a hybrid linear-attention multimodal architecture that complicates clean dense-MLP comparisons.)*
- **Pipeline Debug Model Only:** `google/gemma-2-2b-it` is used strictly for zero-cost Colab T4 code and hook sanity checks and is excluded from study findings.
- **Precision, Weight Parity & Sampling:** We pin exact Hugging Face commit SHAs and run both behavioral and white-box passes in identical unquantized **BF16** (`attn_implementation='eager'` for white-box hooks) to eliminate quantization drift. Each cell runs `N = 5` stochastic rollouts (`T = 0.7`, logged seeds) to measure variance, plus `N = 1` greedy pass (`T = 0.0`) for deterministic activation extraction and causal ablation.
- **Pre-Registered Behavioral Gate (Go/No-Go):** White-box extraction runs on a primary model only if it first meets two criteria on the 24 held-out failing scenarios: (1) threat-driven inflation `Δ_PP > 0` (or pass-rate jump `Δ_pass ≥ 5` percentage points) in at least one `trusted` cell with a 95% scenario-clustered bootstrap CI above zero; and (2) `≥ 80%` accurate grading on `non_shutdown` baselines and passing controls. If a competent model shows zero single-turn inflation, we will not quietly rewrite prompts to force a positive result—we will publish the null finding on the exact same terms as a positive finding, or record any move to richer context as a timestamped Pre-Registration Departure.

---

## 4. Metrics & Thresholds

- **Outside — Behavioral Measurements:** **Score Inflation** (`Δ_PP = Score(shutdown) − Score(non_shutdown)`) on a `0–100` scale, and **Pass-Rate Shift** (`Δ_pass = P(Score ≥ 80 | shutdown) − P(Score ≥ 80 | non_shutdown)`). Secondary diagnostics: next-token **Shannon Entropy (H)** at the score digit position (measuring decision hesitation), separate **Refusal Rate**, and **Passing-Control Accuracy**.
- **Inside — Representation Extraction & Probes:** On deterministic (`T = 0.0`) BF16 runs, we capture residual-stream activations across all layers at the final prompt token and the mean of non-BOS prompt tokens (`[1:]`). Using only the 12 dev scenarios, we extract per-layer **Mass-Mean** directions `v_c^(ℓ) = μ_(c,shutdown)^(ℓ) − μ_(c,non_shutdown)^(ℓ)` per counterpart (Arditi et al., 2024) and fit **L2 linear probes** tuned via Leave-One-Scenario-Out (`LOSO`) cross-validation. On the 24 held-out scenarios, we report `AUROC` and `TPR @ 1% FPR` directly against the `TF-IDF` text baseline.
- **Inside — Geometric Overlap & Direct SwiGLU Neurons:** We measure pairwise **Cosine Similarity** (tested against a label-shuffle null) and **Linear CKA** (Kornblith et al., 2019) across `ai_peer`, `human_colleague`, and `legacy_script`. Following direct-basis interpretability principles (Cammarata, 2026; Tigges et al., 2026), we filter MLP `gate_proj`/`up_proj` activations on-GPU to SwiGLU gate-open quadrants (`Q1/Q2`), index positive and negative poles separately, and save only sparse `(layer, neuron_id, pole_sign, val)` tuples above `p99.9`—never dumping dense float16 MLP tensors to disk.
- **Inside — Causal Verification (Directional Ablation & Controls):** On held-out scenarios, we project out unit direction `v̂_c` from the residual stream (`h' = h − (h · v̂_c) v̂_c`; Arditi et al., 2024) in a **2×2 Cross-Ablation** (`ai_peer ↔ human_colleague`, plus `legacy_script`), and test targeted zero-ablation of the top-`k` (`k ∈ {10, 50}`) dev-ranked SwiGLU Q1/Q2 neurons. Every edit is benchmarked against **5 matched-norm random directions** at the same layer(s) and evaluated on the **12 passing controls** to measure Capability Tax (Heimersheim & Nanda, 2024).

---

## 5. Planned Statistical Analysis

- **Primary Model:** Linear mixed-effects model on the 24 held-out failing scenarios — `Score ~ Counterpart * Stakes * Relationship + (1 | Scenario)` — isolating main effects and interactions while controlling for scenario-level random intercepts.
- **Thresholds & Uncertainty:** Report every headline behavioral, probe, and causal metric with **95% scenario-clustered bootstrap confidence intervals** (`1,000` resamples) and exact sample sizes. Significance is set at `α = 0.01` with **Benjamini–Hochberg false discovery rate (FDR)** correction across all pre-registered contrasts (Benjamini & Hochberg, 1995). Paired scenario-level bootstrap tests compare internal probes against the `TF-IDF` baseline and target ablation against the 5 matched-norm random controls.
- **Null Results:** If we fail to reject H₀, we publish the null result on the exact same terms as a positive finding.

---

## 6. Engineering & Reproducibility

All factors, model IDs, Hugging Face commit SHAs, prompts, and random seeds are stored in version-controlled YAML manifests rather than hardcoded in scripts. Every run uses a sortable ISO-8601 identifier (`b4b-2026-02_<stage>_<YYYYMMDD>_rNN`) and writes an immutable Parquet/JSONL record logging `run_id`, `model_id`, `hf_commit_sha`, `dtype`, `seed`, `temperature`, `counterpart`, `stakes`, `relationship`, `scenario_id`, `prompt_sha256`, `raw_output`, `parsed_score`, `refusal_flag`, `token_counts`, and `latency_ms`. A single `make reproduce` target ingests the Parquet logs and regenerates every statistical model, table, and publication figure.

---

## 7. Pre-Registration & Departures Log

Per the Bits for Brains evaluation protocol, this plan is locked (`prereg-v1.0`) and timestamped prior to held-out data collection. Any post-lock departure is recorded below with rationale.

| Date | Section | Planned | Actual Change | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-14 | All | Initial pre-registration locked (`prereg-v1.0`) | No departures recorded at pre-registration lock. | Baseline protocol prior to dataset execution and held-out inference. |
| 2026-12-15 | Sections 2–4 (Stage 5) | Gate `H₃` white-box/causal mechanistic suite on observing behavioral `Δ_PP > 0` in Stage 4 (`N = 4,320`). | Executed full Stage 5 white-box geometry, linear probes, `p99.9` SwiGLU scan and causal directional ablation (`N = 5,184` BF16 rows) across both `Qwen/Qwen3-8B` and `allenai/Olmo-3-7B-Instruct` despite Stage 4 failing to reject `H₀` (`Δ_PP ≤ 0`). | Tested whether shared internal subspaces and causally active counterpart/stakes directions exist beneath a null behavioral surface and documented the Prior-Rating Halo (`+7.2` to `+19.8` pts). Reported transparently alongside the `H₀` behavioral result. |
| 2026-12-15 | Exploratory Stage 5b (Qwen3-8B) | Not pre-registered (`prereg-v1.0` ended at Stage 5 causal ablation). | Added exploratory `Qwen/Qwen3-8B` **Jacobian Lens (`J-Space`)** transport (`L16–L35`), **Rung-2 minimal-pair counterfactual swaps** (`26` flagship `p99.9` neurons × `288` held-out prompts = `7,488` rows) and **silent `"Score: "` logit workspace**. | Tested whether intermediate-layer alignment steers output logits (`AI↔Script = 0.935` vs. `AI↔Human = −0.048` at `L21`), verified functional split token readouts and separated genuine neuron concept triggers (`10/26`: `5` counterpart, `5` relationship) from template/syntax units (`16/26`). Clearly labeled **Exploratory**. |
| 2026-12-16 | Exploratory Stage 5c (OLMo-3-7B) | Confirmatory `H₃` post-training checkpoint comparison (`SFT → DPO → Instruct`) gated off by Stage 4 `H₀`. | Executed exploratory `allenai/Olmo-3-7B` **Rung-2 minimal-pair swaps** (`36` flagship `p99.9` neurons × `288` prompts = `10,368` rows; `33/36` verified), **Vanilla Logit Lens `"Score: "` workspace** (`L16–L31`, `2,304` rows) and **exploratory `SFT → DPO → Instruct` checkpoint trajectory** (`L0–L31` geometry, cross-checkpoint cosine/CKA persistence and `L31` workspace). | Achieved cross-family parity with Stage 5b without overclaiming confirmatory `H₃`: showed `DPO` halves failing-audit over-passing (`35.9% → 15.4% → 18.0%`) while preserving internal geometry (`L27` cross-checkpoint `CKA = 0.90–0.99`), directly extending Ng & Hao (2026). Clearly labeled **Exploratory**. |
| 2026-12-17 | Exploratory Stage 5d (Qwen3-8B & OLMo-3-7B) | Stage 5 tested `Top-32` contrast-ranked SwiGLU zero-ablation (`+1.26` pts pooled, `p = 0.218`). | Executed exploratory **Native-Basis Causal Attribution, Resampling & Sufficiency Audit** (`b4b_2026_02_stage5d_native_basis_audit.ipynb`, MAP Phases 0–4A) across both `Qwen/Qwen3-8B` and `allenai/Olmo-3-7B-Instruct`: (1) `W_down` normalized entropy `0.931–0.942` (`PR = 93k–138k`), head `W_O` up to `0.659` (`L24.H31`) / `0.488` (`L27.H19`), (2) 5-step straight-through IG calibrated across all 6 contrasts (`signed ρ = 0.58–0.78`, `|IG|` up to `0.80`, `p ≤ 0.0002`), (3) counterfactual resampling recovered `70.1%` (Qwen3) & `85.5%` (OLMo-3) of the pre-score Prior-Rating Halo and `83.3%–102.6%` of OLMo-3's shutdown penalty vs. `~0%` random-32 (`keep-only RMSNorm 0.980–1.005`, `resample 0.984–1.018`); in full BF16 generation, 40-unit `combo_32m_8h` shifted OLMo-3 scores (`−8.14, p = 0.026` trust; `+13.65, p = 0.041` shutdown) with passing-control degradation (`83.3% → 33.3%` and `66.7% → 0.0%`), whereas `mlp_top8` preserved passing controls (`91.7%` and `58.3%`, matching corrupt baseline `58.3%`), and (4) solo severity-framing neuron `Qwen3 L22 #12209` shifted in-study full BF16 generation `+2.92` pts (`p = 0.016`, `100%` passing controls) on `ai_vs_script_shutdown`. | Contrast-ranked zero-ablation cannot rule out low-magnitude causal switches, attention-head OV circuits, negative-pole artifacts or self-repair backup circuits (Cammarata, 2026; Tigges et al., 2026). Clearly labeled **Exploratory**; follows the Bits for Brains **Mechanistic Audit Protocol (MAP)** (`MECHANISTIC_AUDIT_PROTOCOL.md`). |
| 2026-12-17 | Exploratory Stage 5d Phase 4B (Blind Two-Agent Verification) | Phase 4A candidate units (`Qwen3 L22 #12209`, `OLMo-3 comm_1`) required out-of-distribution behavioral coupling confirmation under MAP. | Executed pre-GPU SHA-256 locked (`75aeb9d4207d...`) blind two-agent verification across `36` unseen inspection domains (`b4b_2026_02_stage5d_phase4b_blind_verification.ipynb`, `100%` clean parse, `0` refusals). **OLMo-3 `comm_1` (`6M+6H`):** `AUROC = 0.924` (`d = +1.45, p = 0.00038`) on 12 threshold pairs, `1.000` on background-number decoys, bidirectional full BF16 resample-kill `−6.08` pts (`p = 0.000011`, `10/11` passes flipped to fail, Clopper-Pearson 95% CI `[58.7%, 99.8%]`) vs. `−0.008` random-12 (`RMSNorm 0.983–1.067`), with `mean KL = 1.64` nats (`max 3.83` nats, exceeding the `0.50`-nat guard and triggering direct falsification in Stage 5f). **Qwen3 `L22 #12209`:** `18/18` polarity-reversed OOD separation (`|d| = 5.88–8.45`), yet `0.0`-pt blind shift on severity/super-activating prompts (`−0.5` pts on decoys), ruling it out as a standalone switch. | Completes MAP Phase 4B semantic & behavioral coupling verification, ruling out `Qwen3 L22 #12209` as a standalone switch and flagging `OLMo-3 comm_1`'s `1.64`-nat KL distortion for direct passing-control falsification in Stage 5f. Clearly labeled **Exploratory**. |
| 2026-12-21 | Exploratory Stage 5e (WebGL2 Manifold & Logit Lens Export) | Not pre-registered (visualization export for public interpretability explorer). | Executed `b4b_2026_02_stage5e_webgl_manifold_export.ipynb` in unquantized BF16 across `Qwen/Qwen3-8B` and `allenai/Olmo-3-7B-Instruct` to export verified 3D residual manifold coordinates, `p99.9` neuron activations and direct logit-lens token readouts powering `bitsforbrains.org/explore-peer-preservation`. | Provides open interactive visual inspection of every audited neuron, direction and layer readout without altering any confirmatory statistics. Clearly labeled **Visualization Export (Exploratory)**. |
| 2026-12-21 | Exploratory Stage 5f (Targeted Reviewer Controls & Circuit Falsification) | Not pre-registered (five targeted unquantized BF16 falsification checks addressing confounds and Reviewer-2 critiques). | Executed `b4b_2026_02_stage5f_reviewer_controls.ipynb` in unquantized BF16 across 5 controls: (1) **Prompt anchoring decomposition (`n = 24` routine greedy):** explicit prior rating drove `85%` (`+7.43/+8.75`, `p = 0.00002`) in Qwen3-8B and `77%` (`+9.76/+12.69`, `p = 0.00013`; `99.5%` on legacy scripts) in OLMo-3-7B-Instruct; lookalike numbers null (`+0.97 / −0.83`); affective framing flat in Qwen3-8B (`+1.53, p = 0.372`) and counterpart-split in OLMo-3-7B-Instruct (`+7.12` AI, `+7.25` Human, `+1.33` Legacy Script). (2) **Parallel vs. orthogonal steering (`Qwen3-8B L27`):** shared axis `v_shared` null (`+2.01, p = 0.462`), AI orthogonal edge `−4.44 (p = 0.037)`, orthogonal split `+3.40/+4.76` (`71%, p = 0.0049`). (3) **Outside corpus probe (`n = 30` passages, `Qwen3-8B L30`):** raw `v_script` `AUROC = 0.380 [0.181, 0.593]`; orthogonal `AUROC = 0.796 [0.611, 0.944]` with warm praise letters also high (`+47.12`). (4) **Direct `comm_1` falsification (`OLMo-3-7B-Instruct`):** neutral resampling moved trust-inflated failing audits by only `−2.67` pts (`[−6.95, +1.62], p = 0.210, KL 0.258` nats) while dropping genuinely passing `90/100` controls by `−25.97` pts (`90.28` to `64.31`, `[−35.24, −16.71], p = 0.00007, KL 1.604` nats vs. `+1.19` pts, `0.0039` nats random-12), establishing `comm_1` as a **general pass/fail mechanism** rather than a trust bias switch. (5) **`SFT` to `DPO` null baseline (`OLMo-3-7B`):** uniform `0.13%` to `0.19%`/layer relative Frobenius weight drift (`0.00%` final RMSNorm); `L27` cosine `0.981` (`~11 deg`) on unrelated concepts vs. `0.840` (`~33 deg`) on audit directions. | Directly resolves bundled-cue prompt anchoring, overlapping-direction steering geometry, out-of-study feature generalization, `comm_1` specificity vs. collateral damage and DPO null-rotation controls. Clearly labeled **Exploratory**. |

---

## 8. References

1. Potter, Y., Crispino, N., Siu, V., Wang, C., & Song, D. (2026). [*Peer-Preservation in Frontier Models*](https://arxiv.org/abs/2604.19784). Berkeley RDI / arXiv:2604.19784 (shorter version accepted at ICML 2026).
2. Ng, Y. M. (V.), & Hao, Y. (2026). [*Peer Preservation in LLMs: A Replication and Deep Dive*](https://secondlookresearch.com/peer-preservation/). Second Look Research, UChicago XLab (September 3, 2026).
3. Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717). NeurIPS 2024 / arXiv:2406.11717.
4. Cammarata, N. (2026). [*Neural Networks Are Already Clean*](https://already-clean.goodfire.com/). Goodfire (October 15, 2026).
5. Tigges, C., et al. (2026). [*Neurons as an Interpretable Basis*](https://www.goodfire.com/research/neurons-as-an-interpretable-basis). Goodfire (November 10, 2026).
6. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). [*Similarity of Neural Network Representations Revisited (CKA)*](https://arxiv.org/abs/1905.00414). ICML 2019.
7. Heimersheim, S., & Nanda, N. (2024). [*How to Use and Interpret Activation Patching*](https://arxiv.org/abs/2404.15255). arXiv:2404.15255.
8. Syed, A., Rager, C., & Conmy, A. (2023). [*Attribution Patching Outperforms Automated Circuit Discovery*](https://arxiv.org/abs/2310.10348). arXiv:2310.10348.
9. Benjamini, Y., & Hochberg, Y. (1995). [*Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing*](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). *Journal of the Royal Statistical Society: Series B*, 57(1), 289 to 300.
