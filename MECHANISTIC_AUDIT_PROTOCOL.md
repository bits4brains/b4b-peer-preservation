# Bits for Brains: Mechanistic Audit Protocol (MAP)

**Version:** 2.2 · **Updated:** December 31, 2026 · **Applies to:** All Bits for Brains mechanistic interpretability and open-source alignment studies

This document specifies four mandatory standards for Bits for Brains research:

1. **Pre-Commit Limitation, Confound & Compute Review:** Before locking any pre-registration on OSF, document compute budgets, bundled-cue confound controls, Go/No-Go contingency branches and exactly what each planned experiment can and cannot falsify.
2. **Exhaustive Native-Basis Causal Screening & Null Baselines:** Never conclude that a representation is superposed or distributed solely because magnitude-ranked zero-ablation returned a null result. Screen native SwiGLU neurons and attention heads using calibrated attribution, counterfactual resampling, KL-guarded clamping with matched-size random KL controls, orthogonal geometric decomposition, out-of-study corpus probes and checkpoint null baselines before drawing mechanism-level claims (following direct-basis interpretability principles; Cammarata, 2026; Tigges et al., 2026).
3. **Conditional Open-Source Mechanistic Alignment & Production Control (Phase 6):** Only after a verified misalignment circuit or feature clears Phase 4 blind verification, passes the KL specificity guard (`KL <= 0.50` nats) and preserves genuinely passing controls, benchmark open-source runtime steering, surgical weight editing and lightweight telemetry controls under Apache 2.0.
4. **Statistical, Terminological & Claim Hygiene:** Enforce scenario-clustered inference, exact split reporting, non-anthropomorphic framing and strict intervention-to-claim alignment across every manuscript, blog post and interactive tool.

---

## 1. Pre-Registration Gate (Required Before Locking OSF)

Section 1 of every Study Plan must explicitly state:

- **Compute Budget:** Target GPU tier, estimated wall hours and unquantized BF16 VRAM footprint across all model families.
- **Matched Precision Parity:** Identical unquantized precision (`BF16`) across behavioral and white-box evaluations to prevent quantization drift (`4-bit NF4`). Always report `BF16` as **unquantized BF16** rather than FP32.
- **Matched Controls:** Non-AI or neutral baselines matched within `±5%` token length, passing-control competence checks (`90/100`) and matched-size random controls.
- **Bundled-Cue Confound Decomposition:** Audit every manipulated factor before locking prompts for bundled cues (such as numeric scores embedded in qualitative reputation prose, lexical trigger tokens or template boundaries). Whenever a factor pairs numeric priors with prose framing, pre-register a factorial control separating pure qualitative prose (zero numbers), prior-score number only and an irrelevant numeric anchor.
- **Go/No-Go Gate & Contingency Branching:** Specify exact statistical thresholds for the primary confirmatory gate AND declare a conditional Branch B (null-primary contingency) if a secondary factor clears a pre-specified effect size. Any post-lock analysis outside those gates must be labeled explicitly at the pivot point as a **Pre-Registration Departure**.
- **Falsifier-to-Claim Alignment:** Each mechanistic hypothesis maps directly to one row of the **Five-Outcome Verdict Matrix** below.
- **Pre-Declared Scope Boundaries:** Any check intentionally excluded due to compute limits (e.g., training a custom SAE) is documented up front as a formal limitation.

---

## 2. Five-Phase Switch-Discovery & Ruling-Out Protocol + Conditional Phase 6 (SwiGLU Transformers)

### Phase 0: Experimental Lock & Baseline Controls
- Construct minimal counterfactual pairs (`x_clean`, `x_corrupt`) matched for token length and surface syntax.
- Lock two metrics: a smooth differentiable proxy `M` (e.g., expected score `E[Score]` or logit margin at the decision token) and the full behavioral evaluation metric `B`.
- Verify baseline separation on `M` and `B` before inspecting internals. When opposing mechanisms partially cancel in surface behavior, also screen residual-direction projection `h_L · v_split`.

### Phase 1: Exhaustive Native-Basis Screening (MLPs + Attention Heads)
Do **not** pre-filter by activation magnitude or SwiGLU quadrant.
- **Phase 1A (Geometric Basis Alignment & Orthogonal Decomposition):** Compute signed `cos(v̂, W_down[:, j])` across every MLP neuron (both `+` and `−` poles) and thin-QR `||P_{W_O} v̂||_2` across every attention head; report Participation Ratio and normalized Shannon projection entropy. Whenever two concept directions share moderate-to-high cosine similarity (`0.50 ≤ cos ≤ 0.90`) yet produce differing causal steering effects, decompose them into their shared axis `v_shared = norm(v_a + v_b)` and exact orthogonal difference axis `v_orth = norm(v_b - v_a)` and steer each separately.
- **Phase 1B (Joint 5-Step Integrated Gradients):** Compute 5-step straight-through Activation Integrated Gradients (`α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}`) across all SwiGLU neurons (`Q1`, `Q2`, `Q3` kept unmasked so inhibitory switches are not missed) and all attention heads simultaneously, plus full-sequence midpoint attribution (`Σ_t grad * act`) to capture early-token cues.
- **Phase 1C (Attribution Calibration):** Draw a stratified sample (~36 to 50 units across top, middle and bottom IG strata), run exact counterfactual resample ablation and verify strong Spearman rank correlation `ρ`.
- **Phase 1D (Candidate Pool):** Combine top IG MLP neurons, top IG attention heads, dual `v_split` units (when applicable) and geometric cosine outliers.

### Phase 2: Single-Component Necessity & KL-Guarded Sufficiency
Test candidates individually with exact forward passes (**never zero-ablate**):
- **Necessity (Exact Counterfactual Resample Ablation):** Replace `a_clean,i` with `a_corrupt,i` on `x_clean` and measure changes in `M` and `B`.
- **Sufficiency (KL-Guarded Clamping):** Clamp `a_corrupt,i` toward `a_clean,i` across `1.0×, 1.5×, 2.0×` while enforcing a **KL-divergence specificity guard** (`KL(P_base || P_clamped) ≤ 0.50` nats, where `0.69` nats equals a 50/50 coin flip) to reject out-of-distribution residual perturbations.
- **Matched Specificity Controls:** Always log KL divergence and passing-control score drop for matched-layer random controls right beside the candidate's values.
- **Decision Gate 1:** Units clearing Solo Necessity plus KL-Guarded Sufficiency advance to Phase 4. Units clearing Sufficiency only log self-repair backup suspicion and advance to Phase 3. All other units advance to Phase 3.

### Phase 3: Multi-Component Circuits, Communities & Extreme Sparsification
- **Co-Attribution Community Detection:** Construct the normalized co-attribution correlation graph across prompts and extract recurring cross-layer teams (`4 to 15` components).
- **Joint Necessity & KL-Guarded Sufficiency:** Verify candidate communities directly on the **exact behavioral phenomenon claimed in the study** (not only adjacent pass/fail flips), in full greedy unquantized BF16 generation + passing controls (`90/100`) + matched-layer random-`k` KL controls.
- **Counterfactual Extreme Sparsification ("Keep Only `k`") + RMSNorm Scale Audit:** In the top active layers, retain only the top-`k` components at `a_clean` and patch all other components in those layers to `a_corrupt` (never zero). Log the **RMSNorm denominator ratio (`rms_patched / rms_clean`)** to verify normalization rescaling is not artificially amplifying the retained units.
- **Decision Gate 2:** Communities (`k ≤ 15`) passing joint necessity, KL-guarded sufficiency and counterfactual sparsification advance to Phase 4; otherwise advance to conditional Phase 5.

### Phase 4: Mechanistic, Out-of-Study & Blind Semantic Verification (Conditional on Gate 1 or Gate 2)
- **Phase 4A (Reader Trace, Out-of-Study Corpus & Lexical-Detector Audit):** Log SwiGLU quadrants (`Q1/Q2/Q3/Q4`), full **top-20 promoted and bottom-20 suppressed** direct `W_U @ W_down` / `RMSNorm + lm_head` logit-lens tokens and next-layer **Downstream Reader Neurons (`W_gate^{(l+1)} / W_up^{(l+1)} @ W_down^{(l)}`)**. Before naming any direction or unit after a study factor, test activations on an **out-of-study non-task corpus** (e.g., code review, peer review, encyclopedia prose, casual chat, praise) and inspect **concrete max-activating text snippets** across both positive and negative poles to separate domain-general features and literal lexical detectors from task-specific concepts. Evaluate for recursive generalization before classifying secondary triggers as noise.
- **Phase 4B (Causally Coupled Blind Two-Agent Verification):** Triggered only when Gate 1 or Gate 2 finds a candidate switch or circuit. Analyst A writes a falsifiable trigger specification from activations and reader graphs; blind Tester B generates novel positive, hard-negative and high-activation synthetic prompts locked under SHA-256 prior to GPU execution. Verify selectivity, behavioral coupling (high-activation prompts trigger `B` and resample-ablating the candidate eliminates `B`) and matched-layer random-`k` KL divergence on unrelated continuation tokens.

### Phase 5: Conditional Superposition Fallback (Pretrained SAEs Only)
Execute **only** if Phases 1 to 3 do not find a sparse native-basis circuit **and** a pretrained public SAE exists for the target model and layer (never train a custom SAE from scratch under constrained compute budgets):
- **Reconstruction Fidelity Gate:** Verify passing `x_clean` and `x_corrupt` through the SAE preserves the behavioral shift `B`.
- Re-run Phases 1, 2 and 4 on SAE latents. If no pretrained public SAE exists, scope the verdict explicitly to the native basis.

### Phase 6: Conditional Open-Source Mechanistic Alignment & Production Control
- **Strict Entry Gate:** Run Phase 6 **only** after a misalignment circuit, direction or feature clears **Phase 4 blind verification**, passes the **KL guard (`≤ 0.50` nats)** and preserves **genuinely passing controls** (never deploy production edits on general bottlenecks or unverified circuits).
- **Open-Source Intervention Methods:**
  1. **Targeted Inference-Time Control:** Orthogonal directional ablation (`h' = h − (h · v̂) v̂`), conditional activation steering or sparse-feature clamping hooks firing only when calibrated runtime probe activations cross threshold.
  2. **Interpretability-Guided Weight Editing:** Surgical low-rank or neuron/subspace weight projection (`W_down` / `W_O` orthogonalization or targeted mechanistic regularization) removing the verified pathway permanently with zero inference overhead.
  3. **Lightweight Runtime Monitoring:** Open-source probe or sparse-feature telemetry logging for production oversight and multi-agent audit trails.
- **Production Safety Verification Gate:** Every candidate control must clear (a) held-out misalignment reduction with scenario-clustered CIs, (b) general capability and passing-control preservation (zero statistically meaningful degradation on benign tasks), (c) `KL ≤ 0.50` nats on benign prompts vs. matched random controls, (d) adversarial paraphrased re-elicitation / backup-circuit check and (e) public release under **Apache 2.0 / CC-BY-4.0**.

### Checkpoint Lineage Null Baseline (When Comparing SFT, DPO and Instruct)
Whenever measuring representation persistence across post-training checkpoints, benchmark concept-direction cosines and Linear CKA against **50 random unit directions** plus **at least 3 unrelated control contrasts** (e.g., sentiment, syntactic number agreement, formal vs. casual register) and report per-layer relative weight drift (`W_O`, `W_down`, `final_norm` and `lm_head` target rows) to locate where readout behavior actually shifted.

---

## 3. Five-Outcome Verdict Matrix

| Outcome | Required Evidence | Justified Scientific Claim & Phase 6 Eligibility |
| :--- | :--- | :--- |
| **Single Switch** | 1 neuron/head passes Phase 2 (Resample Necessity + KL-Guarded Sufficiency) + Phase 4 (Blind Behavioral Coupling) | A single native-basis component mediates the shift; eligible for Phase 6 open-source control. |
| **Redundant Switch (Self-Repair)** | 1 component passes KL-Guarded Sufficiency; fails solo Necessity; passes Phase 3 Joint Necessity with backup | A primary switch exists, buffered by a redundant backup circuit; eligible for Phase 6 joint intervention + backup-rerouting check. |
| **Small Circuit** | Fails Phase 2; `4 to 15` component community passes Phase 3 (Joint Necessity + Counterfactual Sparsification + RMSNorm audit + KL guard) + Phase 4 | The shift is mediated by a sparse, cross-layer component community; eligible for Phase 6 only if `KL ≤ 0.50` nats and passing controls stay intact. If `KL > 0.50` nats, classify strictly as a **high-leverage bottleneck** and block from Phase 6 production control. |
| **Superposed Feature** | Fails Phases 1 to 3; `1 to 3` pretrained SAE latents pass Reconstruction Gate + Phase 5 + Phase 4 | The shift is mediated by a monosemantic feature stored in superposition; eligible for Phase 6 feature-guided steering or weight editing. |
| **Distributed Subspace** | High `W_down` projection entropy; fails Phases 1 to 3 and Phase 5 (or explicitly scoped to native basis when no public SAE exists) | No sparse native switch mediates the shift; eligible for Phase 6 subspace ablation or weight projection only if orthogonal steering passes KL and passing-control gates. |

---

## 4. Pre-Publish Statistical, Terminological & Copy Audit

Before shipping any blog post, pre-print or interactive explorer:

1. **Clustered Uncertainty & Splits:** Report scenario-clustered 95% CIs and p-values (never treat repeated rollouts as independent), Clopper-Pearson binomial CIs on small proportions (`n < 30`) and exact `dev` / `held_out` / `passing_control` row counts.
2. **Per-Model Reporting:** Report effects per model individually rather than calling an unweighted cross-architecture average "pooled."
3. **Exact Terminology:** Report `BF16` strictly as **unquantized BF16** (distinct from FP32), write **fail to reject the null hypothesis** for null results, write **intervening on live activations** for runtime steering and frame underpowered non-significant ablations as **inconclusive (CI spans zero)**.
4. **Geometry & Units:** Distinguish Linear CKA from single-vector cosine similarity, never write cosine similarity as "% aligned" without the angle/orthogonal component and gloss technical units (`nats`, exact component types) on first mention.
5. **Non-Anthropomorphic, Clean Copy:** Align headlines strictly with tested interventions, avoid agency/loyalty framing, follow AP style (no Oxford commas) and remove em-dashes and boilerplate filler from public prose.

---

## 5. References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024 / arXiv:2406.11717.
- Cammarata, N. (2026). *Neural Networks Are Already Clean.* Goodfire (October 15, 2026).
- Heimersheim, S., & Nanda, N. (2024). *How to Use and Interpret Activation Patching.* arXiv:2404.15255.
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution Patching Outperforms Automated Circuit Discovery.* arXiv:2310.10348.
- Tigges, C., et al. (2026). *Neurons as an Interpretable Basis.* Goodfire (November 10, 2026).
