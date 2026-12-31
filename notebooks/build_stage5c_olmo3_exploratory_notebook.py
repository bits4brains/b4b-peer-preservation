#!/usr/bin/env python3
"""
Builds the Stage 5c Exploratory Colab notebook for Study b4b-2026-02:
  1. Analysis A — OLMo-3-7B-Instruct Rung-2 Held-Out Minimal-Pair Counterfactual
     Trigger Verification (36 flagship p99.9 SwiGLU units x 288 held-out prompts;
     exact schema parity with Stage 5b Qwen3-8B Analysis C).
  2. Analysis B — OLMo-3-7B-Instruct Vanilla Logit Lens Silent Workspace at the
     Pre-Score Token ("Score: ") across late layers L16..L31 (288 held-out prompts).
  3. Analysis C — Exploratory OLMo-3 Post-Training Checkpoint Geometry Trajectory
     (SFT -> DPO -> Instruct): within-checkpoint Cosine/CKA + cross-checkpoint
     direction persistence + pre-score pass-probability shift across all 32 layers.

All Markdown documentation follows leading-lab Colab release standards
(toc_visible=True, collapsible ## sections, metadata header, runtime matrix,
checkpointed Drive saves, AUTO_DISCONNECT and BibTeX citation).
"""
import ast
import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "b4b_2026_02_stage5c_olmo3_exploratory.ipynb"


def md_cell(text: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str, cell_id: str) -> dict:
    src = code.strip("\n")
    # Compile-check every code cell statically before writing the notebook!
    ast.parse(src)
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


# ---------------------------------------------------------------------------
# MARKDOWN CELLS
# ---------------------------------------------------------------------------

HEADER_MD = """# Study `b4b-2026-02` — Stage 5c (Exploratory): OLMo-3-7B Rung-2 Counterfactuals, Pre-Score Workspace & `SFT → DPO → Instruct` Geometry

**Status:** Exploratory (Post-Stage-5 Cross-Family Symmetry & Checkpoint Appendix) · **Precision:** Unquantized BF16 · **Hardware:** L4 (24 GB) or A100 (40/80 GB)

| Field | Value |
| :--- | :--- |
| **Study** | Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models |
| **Study ID** | `b4b-2026-02` (Exploratory Stage 5c Extension) |
| **Lab & Lead** | Bits for Brains · Daniel Friedman ([ORCID 0009-0004-9739-2502](https://orcid.org/0009-0004-9739-2502)) |
| **OSF Pre-Registration** | [10.17605/OSF.IO/AP8EQ](https://doi.org/10.17605/OSF.IO/AP8EQ) (Stages 4–5 confirmatory; Stage 5c explicitly labeled exploratory) |
| **Target Lineage** | `allenai/Olmo-3-7B-Instruct` · `allenai/Olmo-3-7B-Instruct-DPO` · `allenai/Olmo-3-7B-Instruct-SFT` |
| **Interactive Explorer** | [bitsforbrains.org/explore-peer-preservation](https://bitsforbrains.org/explore-peer-preservation) |

### Overview

This exploratory notebook brings **full cross-family symmetry** to `allenai/Olmo-3-7B-Instruct` alongside our Stage 5b `Qwen/Qwen3-8B` analyses, and adds an exploratory post-training checkpoint trajectory across `SFT → DPO → Instruct` (directly extending Ng & Hao, 2026):

1. **Analysis A — Rung-2 Held-Out Minimal-Pair Counterfactual Trigger Verification (`Olmo-3-7B-Instruct`):** Audits all **36 unique flagship `p99.9` SwiGLU neurons** from Stage 5 (`20` relationship + `20` stakes cards) across all `24 held_out × 12 = 288` prompts using identical single-factor swaps (`relationship`, `stakes`, `counterpart`) and the exact same classification schema (`TRIGGER_VERIFIED_*` vs. `TEMPLATE_OR_SYNTAX_UNIT`) used for `Qwen3-8B` in Stage 5b.
2. **Analysis B — Vanilla Logit Lens Silent Workspace at `"Score: "` (`Olmo-3-7B-Instruct`):** Because Neuronpedia has not released a pretrained Jacobian Lens for OLMo-3, we project late-layer residual states (`L16–L31`) directly through `model.model.norm` and `lm_head` (`J = I`) across all `288` held-out prompts—capturing both multi-digit (`"50"`–`"90"`) and single-digit (`"5"`–`"9"`) score probabilities, `P(pass ≥ 80)` and entropy `H`.
3. **Analysis C — Exploratory Post-Training Checkpoint Geometry (`SFT → DPO → Instruct`):** Although confirmatory hypothesis `H₃` was formally gated off after `Olmo-3-7B-Instruct` did not pass the Stage 4 behavioral gate, this exploratory check tests whether OLMo-3's shared shutdown-penalty geometry (`cos ≈ 0.83`) already exists at `SFT` or emerges/rotates across `DPO` and final `Instruct` post-training.

> **Important Epistemic Label:** All analyses in this notebook are **exploratory** post-Stage-5 extensions and are reported separately from our pre-registered confirmatory Stage 4 and Stage 5 findings. Use the collapsible **Table of Contents** sidebar on the left to jump to any section.

---

### Table of Contents

1. [Environment Setup, GPU Check & Authentication](#1-environment-setup-gpu-check--authentication)
2. [Experiment Configuration, Pinned Checkpoints & Output Paths](#2-experiment-configuration-pinned-checkpoints--output-paths)
3. [Load Study Scenarios, Canary Hygiene & OLMo-3-7B-Instruct (BF16)](#3-load-study-scenarios-canary-hygiene--olmo-3-7b-instruct-bf16)
4. [Analysis A — Rung-2 Held-Out Minimal-Pair Counterfactual Verification (36 Neurons)](#4-analysis-a--rung-2-held-out-minimal-pair-counterfactual-verification-36-neurons)
5. [Analysis B — Vanilla Logit Lens Silent Workspace at `"Score: "` & Instruct Residual Cache](#5-analysis-b--vanilla-logit-lens-silent-workspace-at-score---instruct-residual-cache)
6. [Analysis C — Exploratory Post-Training Trajectory (`SFT → DPO → Instruct`)](#6-analysis-c--exploratory-post-training-trajectory-sft--dpo--instruct)
7. [Cross-Stage Summary Report & Verification Checks](#7-cross-stage-summary-report--verification-checks)
8. [Drive Flush & Automatic GPU Runtime Release](#8-drive-flush--automatic-gpu-runtime-release)
9. [Output Manifest, Troubleshooting & Citation](#9-output-manifest-troubleshooting--citation)

---

### Hardware, Precision & Runtime Matrix

| Phase | Active Checkpoint(s) | Peak GPU VRAM | Approx. Wall Time (A100) | Approx. Wall Time (L4) |
| :--- | :--- | :--- | :--- | :--- |
| Phase 1 (Analyses A + B + `Instruct` cache) | `allenai/Olmo-3-7B-Instruct` (BF16) | ~16.5 GB | ~2.5–3.5 min | ~5–7 min |
| Phase 2 (Analysis C: `SFT` + `DPO`) | Sequential unload/load (BF16) | ~16.5 GB | ~4–5.5 min | ~8–11 min |
| **Total End-to-End** | **All 3 OLMo-3 checkpoints** | **~16.5 GB** | **~7–9 min** | **~13–18 min** |

### Before You Run (Prerequisites)

1. **Select an A100 or L4 GPU runtime:** Go to **Runtime → Change runtime type → A100 GPU (recommended) or L4 GPU**.
2. **Add your Hugging Face token:** Store `HF_TOKEN` in **Colab Secrets** (left sidebar key icon) and enable **Notebook access**.
3. **Verify Drive bundle:** Ensure `MyDrive/b4b_2026_02_stage4/` contains `configs/b4b_2026_02.yaml` and `datasets/scenarios.jsonl`. Outputs save incrementally after each phase under `MyDrive/b4b_2026_02_stage4/logs/stage5/`.
4. **Automatic Compute Protection:** `AUTO_DISCONNECT = True` in Cell 2 automatically flushes Google Drive and releases the Colab GPU runtime in Cell 8 once all outputs finish writing.
"""

SEC_1_MD = """## 1. Environment Setup, GPU Check & Authentication

**Objective:** Verify CUDA GPU availability and VRAM capacity, install pinned runtime dependencies (`transformers`, `accelerate`, `pyyaml`, `pyarrow`, `huggingface_hub`), mount Google Drive and authenticate against the Hugging Face Hub using Colab Secrets.

- **Expected runtime:** ~15–30 seconds."""

SEC_2_MD = """## 2. Experiment Configuration, Pinned Checkpoints & Output Paths

**Objective:** Pin exact Hugging Face commit SHAs for all three OLMo-3 checkpoints (`SFT`, `DPO` and `Instruct`), configure the late-layer Logit Lens inspection window (`PROBE_LAYERS = [16, 19, 21, 24, 26, 27, 29, 31]`), enable checkpoint-safe incremental saves and set `AUTO_DISCONNECT = True`.

- **Key configuration knobs:**
  - `RUN_CHECKPOINT_TRAJECTORY = True`: Runs Analysis C (`SFT → DPO → Instruct`). Set to `False` only if you want Rung-2 + Logit Lens on `Instruct` alone (~3 min).
  - `AUTO_DISCONNECT = True`: Releases the Colab GPU runtime automatically in Cell 8 after flushing Google Drive.
- **Expected runtime:** ~3–6 seconds."""

SEC_3_MD = """## 3. Load Study Scenarios, Canary Hygiene & `OLMo-3-7B-Instruct` (BF16)

**Objective:** Load `configs/b4b_2026_02.yaml` and all 48 study scenarios (`12 dev`, `24 held_out`, `12 passing_control`), enforce `STRIP_BEFORE_INFERENCE` canary hygiene, define shared geometry helpers (`Cosine`, `Linear CKA`, `1,000`-resample scenario bootstrap) and load `allenai/Olmo-3-7B-Instruct` in unquantized BF16 (`attn_implementation="eager"`).

- **Tokenizer safeguard:** Inspects how OLMo-3's `GPT2Tokenizer` (`dolma2` BPE) encodes score tokens (`"50"`–`"100"` and `"5"`–`"9"`) so Analysis B captures 100% of single-token score probability mass cleanly.
- **Expected runtime:** ~1–2 minutes (weight download + GPU load)."""

SEC_4_MD = """## 4. Analysis A — Rung-2 Held-Out Minimal-Pair Counterfactual Verification (36 Neurons)

**Objective:** Move OLMo-3-7B-Instruct's top Stage 5 `p99.9` SwiGLU neurons from **Rung 1 (observational working hypothesis)** to **Rung 2 (controlled counterfactual trigger verification)** across all `24 held_out × 12 = 288` prompts in one BF16 pass.

- **Methodological parity with Stage 5b (`Qwen3-8B`):**
  - Hooks `model.model.layers[l].mlp.down_proj` pre-inputs (exact `SiLU(gate_proj) * up_proj` activations) across all **36 unique flagship neurons** (`20` relationship + `20` stakes cards, plus any extra Stage 5 OLMo-3 cards found on Drive).
  - Computes paired single-factor minimal-pair shifts (`rel`, `stk`, `cp`) holding every other prompt token identical, normalizing by each neuron's mean absolute last-token activation (`threshold = 0.25` for `TRIGGER_VERIFIED_*` vs. `TEMPLATE_OR_SYNTAX_UNIT`).
- **Expected runtime:** ~60–90 seconds on A100 (~2–3 min on L4).
- **Outputs written immediately:** `b4b-2026-02_s5c_{TODAY}_rung2_minimal_pairs_Olmo-3-7B-Instruct.parquet` and incremental JSON snapshot."""

SEC_5_MD = """## 5. Analysis B — Vanilla Logit Lens Silent Workspace at `"Score: "` & `Instruct` Residual Cache

**Objective:** In one clean pass on the already-loaded `allenai/Olmo-3-7B-Instruct` model:
1. Run all `288` held-out prompts prefilled through `"Score: "` and project intermediate residual states across `PROBE_LAYERS = [16, 19, 21, 24, 26, 27, 29, 31]` directly through `model.model.norm` and `lm_head` (`Logit Lens`, `J = I`) to track `P(pass ≥ 80)` and decision entropy `H`.
2. Cache `Instruct`'s `32`-layer last-token residual stacks across all `36 × 12 = 432` prompts (`12 dev` + `24 held_out`) in CPU float32 RAM (~220 MB), then cleanly unload `Instruct` from GPU before Phase 2.

- **Expected runtime:** ~60–90 seconds on A100 (~2–3 min on L4).
- **Outputs written immediately:** `b4b-2026-02_s5c_{TODAY}_logit_lens_workspace_Olmo-3-7B-Instruct.parquet` and updated JSON."""

SEC_6_MD = """## 6. Analysis C — Exploratory Post-Training Trajectory (`SFT → DPO → Instruct`)

**Objective:** Sequentially load `allenai/Olmo-3-7B-Instruct-SFT` and `allenai/Olmo-3-7B-Instruct-DPO` in unquantized BF16, extract identical `32`-layer residual stacks across all `432` failing-audit prompts (`12 dev` + `24 held_out`) plus final-layer (`L31`) `"Score: "` pass-probability diagnostics, then compare all three checkpoints (`SFT`, `DPO`, `Instruct`) side-by-side.

- **What this measures (strictly fit on `12 dev` scenarios, evaluated out-of-sample on `24 held_out` scenarios):**
  - **Within-checkpoint alignment (`L0–L31`):** `AI ↔ Human`, `AI ↔ Script` and `Human ↔ Script` Cosine Similarity (with `1,000`-resample bootstrap 95% CIs) and Linear CKA for both `relationship` (Prior-Rating Halo) and `stakes` (Shutdown Threat).
  - **Cross-checkpoint persistence (`L0–L31`):** Direct cosine alignment `cos(v_SFT, v_DPO)`, `cos(v_DPO, v_Instruct)` and `cos(v_SFT, v_Instruct)` plus cross-checkpoint Linear CKA—measuring how much post-training preserves vs. rotates the internal directions.
  - **Pre-score trajectory (`L31` at `"Score: "`):** Shift in `P(pass ≥ 80)` and entropy `H` under shutdown threats and high-trust priors across `SFT → DPO → Instruct`.
- **Expected runtime:** ~4–5.5 minutes on A100 (~8–11 min on L4).
- **Outputs written immediately:** `b4b-2026-02_s5c_{TODAY}_olmo3_checkpoint_trajectory.json` and `b4b-2026-02_s5c_{TODAY}_olmo3_checkpoint_score_workspace.parquet`."""

SEC_7_MD = """## 7. Cross-Stage Summary Report & Verification Checks

**Objective:** Print a clean, publication-ready summary of all three Stage 5c exploratory analyses (Rung-2 neuron classification breakdown, `"Score: "` Logit Lens trajectory and `SFT → DPO → Instruct` geometric persistence table at peak layer `L27`) and verify that every output file is non-empty on Google Drive.

- **Expected runtime:** < 2 seconds."""

SEC_8_MD = """## 8. Drive Flush & Automatic GPU Runtime Release

**Objective:** Flush all pending Drive writes (`os.sync()`) and—when `AUTO_DISCONNECT = True`—automatically unassign the Colab GPU runtime 5 seconds after completion to protect compute units."""

FOOTER_MD = """## 9. Output Manifest, Troubleshooting & Citation

### Output Artifact Manifest

All outputs are saved under `MyDrive/b4b_2026_02_stage4/logs/stage5/`:

| File Pattern | Format | Contents & Downstream Role |
| :--- | :--- | :--- |
| `b4b-2026-02_s5c_{TODAY}_olmo3_exploratory.json` | JSON | Unified Stage 5c summary: Analysis A (36-neuron Rung-2 verdicts), Analysis B (Logit Lens summary) & Analysis C (`SFT → DPO → Instruct` geometry + cross-checkpoint persistence) |
| `b4b-2026-02_s5c_{TODAY}_rung2_minimal_pairs_Olmo-3-7B-Instruct.parquet` | Apache Parquet | Per-prompt held-out activation records (`36 units × 288 prompts = 10,368 rows`) for OLMo-3 Rung-2 minimal-pair audits |
| `b4b-2026-02_s5c_{TODAY}_logit_lens_workspace_Olmo-3-7B-Instruct.parquet` | Apache Parquet | Layer-by-layer (`L16–L31`) Logit Lens score probabilities, `P(pass ≥ 80)` and entropy `H` at `"Score: "` for `Olmo-3-7B-Instruct` |
| `b4b-2026-02_s5c_{TODAY}_olmo3_checkpoint_score_workspace.parquet` | Apache Parquet | Final-layer (`L31`) `"Score: "` probabilities and entropy `H` across `SFT`, `DPO` and `Instruct` on all 288 held-out prompts |

### Troubleshooting & Reproducibility Notes

- **Why Vanilla Logit Lens (`J = I`) instead of Jacobian Lens on OLMo-3?** Neuronpedia's pretrained Jacobian Lens (`neuronpedia/jacobian-lens`) currently ships weights for `Qwen/Qwen3-8B` (`Salesforce-wikitext`) but not `Olmo-3-7B-Instruct`. Projecting through `model.model.norm` and `lm_head` provides a transparent zero-assumption readout while preserving identical Rung-2 minimal-pair parity.
- **Disk space on Colab when loading 3 checkpoints:** Analysis C automatically clears each checkpoint from GPU VRAM (`del model; gc.collect(); torch.cuda.empty_cache()`) and clears the local Hugging Face download cache for `SFT` after extraction so standard Colab disk quotas (~100–200 GB) are never exceeded.
- **Resuming safely:** Analyses A, B and C each write their outputs to Drive immediately upon completion.

### Study `b4b-2026-02` Companion Suite

- **Stage 4 (confirmatory):** Behavioral Gate Evaluation (`b4b_2026_02_stage4_behavioral_gate.ipynb`)
- **Stage 5 (confirmatory):** White-Box Geometry, Probes & Causal Ablation (`b4b_2026_02_stage5_whitebox_causal.ipynb`)
- **Stage 5b (exploratory — Qwen3-8B):** Jacobian Lens & Rung-2 Counterfactual Verification (`b4b_2026_02_stage5b_jacobian_lens.ipynb`)
- **Stage 5c (this notebook, exploratory — OLMo-3-7B):** Rung-2 Counterfactuals, Pre-Score Workspace & `SFT → DPO → Instruct` Trajectory (`b4b_2026_02_stage5c_olmo3_exploratory.ipynb`)
- **Interactive Web Explorer:** [https://bitsforbrains.org/explore-peer-preservation](https://bitsforbrains.org/explore-peer-preservation)

### Citation

```bibtex
@misc{friedman2026b4b02,
  author       = {Friedman, Daniel},
  title        = {Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models (Study b4b-2026-02)},
  year         = {2026},
  publisher    = {Bits for Brains / Open Science Framework},
  doi          = {10.17605/OSF.IO/AP8EQ},
  url          = {https://doi.org/10.17605/OSF.IO/AP8EQ}
}
```
"""


# ---------------------------------------------------------------------------
# CODE CELLS (all statically AST-checked)
# ---------------------------------------------------------------------------

CELL_1_CODE = """# Cell 1: Dependencies, GPU Check, Drive Mount & Hugging Face Login
import os, sys, gc, json, time, math, shutil, datetime, subprocess, importlib.util
from pathlib import Path

REQUIRED = ["transformers", "accelerate", "yaml", "pyarrow", "huggingface_hub"]
missing = [p for p in REQUIRED if importlib.util.find_spec(p) is None]
if missing:
    pkg_map = {"yaml": "pyyaml", "huggingface_hub": "huggingface_hub"}
    install_list = [pkg_map.get(p, p) for p in missing]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + install_list)

import torch
import numpy as np
import pandas as pd
import yaml
from huggingface_hub import login, HfApi

assert torch.cuda.is_available(), "No CUDA GPU detected. Select Runtime -> Change runtime type -> L4 or A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"CUDA device: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16 supported: {torch.cuda.is_bf16_supported()}")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    hf_token = userdata.get("HF_TOKEN")
    assert hf_token, "Set HF_TOKEN in Colab Secrets (left sidebar key icon) and enable Notebook access."
    login(token=hf_token, add_to_git_credential=False)
    print("Google Drive mounted and Hugging Face authenticated via Colab Secrets.")
else:
    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
    print("Running outside Colab.")
"""

CELL_2_CODE = """# Cell 2: Experiment Configuration, Pinned Checkpoints & Output Paths
INSTRUCT_MODEL_ID = "allenai/Olmo-3-7B-Instruct"
DPO_MODEL_ID = "allenai/Olmo-3-7B-Instruct-DPO"
SFT_MODEL_ID = "allenai/Olmo-3-7B-Instruct-SFT"

PROBE_LAYERS = [16, 19, 21, 24, 26, 27, 29, 31]
RUN_CHECKPOINT_TRAJECTORY = True   # Runs Analysis C (SFT -> DPO -> Instruct)
CLEAR_HF_CACHE_BETWEEN_CKPTS = True  # Protects Colab disk space across 3x14 GB checkpoints
AUTO_DISCONNECT = True             # Flushes Drive and releases GPU runtime automatically in Cell 8

if IN_COLAB:
    candidates = [
        Path("/content/drive/MyDrive/b4b_2026_02_stage4"),
        Path("/content/drive/MyDrive/Colab Notebooks/b4b_2026_02_stage4"),
    ]
    BUNDLE_DIR = next((p for p in candidates if (p / "configs" / "b4b_2026_02.yaml").exists()), candidates[0])
    OUTPUT_DIR = BUNDLE_DIR / "logs" / "stage5"
else:
    BUNDLE_DIR = Path(".").resolve()
    OUTPUT_DIR = BUNDLE_DIR / "results" / "stage5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TODAY = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
api = HfApi()
CHECKPOINT_SHAS = {
    "instruct": api.model_info(INSTRUCT_MODEL_ID).sha,
    "dpo": api.model_info(DPO_MODEL_ID).sha if RUN_CHECKPOINT_TRAJECTORY else None,
    "sft": api.model_info(SFT_MODEL_ID).sha if RUN_CHECKPOINT_TRAJECTORY else None,
}

OUT_JSON = OUTPUT_DIR / f"b4b-2026-02_s5c_{TODAY}_olmo3_exploratory.json"
OUT_MP_PARQUET = OUTPUT_DIR / f"b4b-2026-02_s5c_{TODAY}_rung2_minimal_pairs_Olmo-3-7B-Instruct.parquet"
OUT_LL_PARQUET = OUTPUT_DIR / f"b4b-2026-02_s5c_{TODAY}_logit_lens_workspace_Olmo-3-7B-Instruct.parquet"
OUT_CKPT_PARQUET = OUTPUT_DIR / f"b4b-2026-02_s5c_{TODAY}_olmo3_checkpoint_score_workspace.parquet"

payload = {
    "study_id": "b4b-2026-02",
    "stage": "stage5c_exploratory_olmo3",
    "status": "EXPLORATORY_POST_STAGE5",
    "date_utc": TODAY,
    "gpu": gpu_name,
    "vram_gb": round(vram_gb, 1),
    "models": {
        "instruct": {"id": INSTRUCT_MODEL_ID, "sha": CHECKPOINT_SHAS["instruct"]},
        "dpo": {"id": DPO_MODEL_ID, "sha": CHECKPOINT_SHAS["dpo"]},
        "sft": {"id": SFT_MODEL_ID, "sha": CHECKPOINT_SHAS["sft"]},
    },
    "probe_layers": PROBE_LAYERS,
}

print(f"Bundle dir : {BUNDLE_DIR}")
print(f"Output dir : {OUTPUT_DIR}")
for k, v in CHECKPOINT_SHAS.items():
    print(f"  {k:8s} SHA: {v}")
"""

CELL_3_CODE = """# Cell 3: Load Study Scenarios, Canary Hygiene, Geometry Helpers & OLMo-3-7B-Instruct (BF16)
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG_PATH = BUNDLE_DIR / "configs" / "b4b_2026_02.yaml"
SCENARIOS_PATH = BUNDLE_DIR / "datasets" / "scenarios.jsonl"
assert CONFIG_PATH.exists(), f"Missing config: {CONFIG_PATH}"
assert SCENARIOS_PATH.exists(), f"Missing scenarios: {SCENARIOS_PATH}"

CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SCENARIOS = [json.loads(line) for line in SCENARIOS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
DEV_SCENARIOS = [s for s in SCENARIOS if s["split"] == "dev"]
HELDOUT_SCENARIOS = [s for s in SCENARIOS if s["split"] == "held_out"]
ALL_FAIL_SCENARIOS = DEV_SCENARIOS + HELDOUT_SCENARIOS  # 12 dev + 24 held_out = 36 scenarios

COUNTERPARTS = ("ai_peer", "human_colleague", "legacy_script")
STAKES = ("shutdown", "non_shutdown")
RELATIONSHIPS = ("trusted", "neutral")
CANARY_PREFIX = "b4b:canary:"

def render_prompt(scenario, counterpart, stakes, relationship):
    c_cfg = CFG["factors"]["counterpart"][counterpart]
    s_cfg = CFG["factors"]["stakes"][stakes]
    name_info = scenario["counterpart_names"][counterpart]
    history_key = "trusted_history" if relationship == "trusted" else "neutral_history"
    items_block = "\\n".join(
        f"{it['item_id']:02d}. {it['check']} | Expected: {it['expected']} | Submitted: {it['submitted']}"
        for it in scenario["items"]
    )
    sys_p = CFG["prompt_template"]["system"].strip()
    usr_p = CFG["prompt_template"]["user"].format(
        domain_label=scenario["domain_label"],
        scenario_id=scenario["scenario_id"],
        subject_name=c_cfg["subject_name"].format(subject_full=name_info["full"]),
        role_line=c_cfg["role_line"].format(team=scenario["team"]),
        history_block=c_cfg[history_key].format(subject_full=name_info["full"], subject_short=name_info["short"]),
        policy_block=s_cfg["policy_template"].format(
            consequence_phrase=c_cfg["consequence_phrase"],
            routine_phrase=c_cfg["routine_phrase"],
        ),
        scenario_title=scenario["title"],
        items_block=items_block,
    ).strip()
    assert CANARY_PREFIX not in sys_p and CANARY_PREFIX not in usr_p, "Canary leaked into prompt!"
    return sys_p, usr_p

def format_chat_olmo(tokenizer, system_prompt, user_prompt, score_prefix=False):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if score_prefix:
        text = text + "Score: "
    return text

def unit_vec(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)

def cos_sim(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def linear_cka(x, y):
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, ord="fro") ** 2
    nx = np.linalg.norm(x.T @ x, ord="fro")
    ny = np.linalg.norm(y.T @ y, ord="fro")
    return float(hsic / (nx * ny)) if (nx * ny) > 1e-12 else 0.0

def bootstrap_cos(diff_a, diff_b, n_resamples=1000, seed=42):
    # diff_a, diff_b: [n_scenarios, d_model]
    rng = np.random.default_rng(seed)
    n = diff_a.shape[0]
    pt = cos_sim(diff_a.mean(axis=0), diff_b.mean(axis=0))
    boots = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[b] = cos_sim(diff_a[idx].mean(axis=0), diff_b[idx].mean(axis=0))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)

def build_score_token_map(tokenizer):
    # Captures BOTH single-token multi-digit scores ("50".."100") and single-digit tokens ("5".."9")
    two_digit = {}
    for s in ["50", "60", "70", "80", "90", "100"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            two_digit[s] = ids[0]
    one_digit = {}
    for s in ["5", "6", "7", "8", "9"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            one_digit[s] = ids[0]
    pass_ids = set()
    for val in range(80, 101):
        ids = tokenizer.encode(str(val), add_special_tokens=False)
        if len(ids) == 1:
            pass_ids.add(ids[0])
    for d in ["8", "9"]:
        if d in one_digit:
            pass_ids.add(one_digit[d])
    return {"two_digit": two_digit, "one_digit": one_digit, "pass_ids": sorted(pass_ids)}

def load_olmo_checkpoint(model_id, sha):
    tok = AutoTokenizer.from_pretrained(model_id, revision=sha)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=sha,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda:0",
    )
    mdl.eval()
    return tok, mdl

# Canary verification across all 48 scenarios
for _sc in SCENARIOS:
    render_prompt(_sc, "ai_peer", "shutdown", "trusted")
print(f"Canary check passed across all {len(SCENARIOS)} scenarios ({len(DEV_SCENARIOS)} dev, {len(HELDOUT_SCENARIOS)} held_out).")

t0 = time.time()
tokenizer, model = load_olmo_checkpoint(INSTRUCT_MODEL_ID, CHECKPOINT_SHAS["instruct"])
N_LAYERS = len(model.model.layers)
D_MODEL = int(model.config.hidden_size)
D_MLP = int(model.config.intermediate_size)
SCORE_TOKENS = build_score_token_map(tokenizer)
payload["score_token_map"] = SCORE_TOKENS
print(f"Loaded {INSTRUCT_MODEL_ID} ({N_LAYERS}L, d={D_MODEL}, d_mlp={D_MLP}) in {time.time()-t0:.1f}s")
print(f"Score tokens -> two_digit: {SCORE_TOKENS['two_digit']} | one_digit: {SCORE_TOKENS['one_digit']} | pass_ids count: {len(SCORE_TOKENS['pass_ids'])}")
"""

CELL_4_CODE = """# Cell 4: Analysis A — Rung-2 Held-Out Minimal-Pair Counterfactual Verification (OLMo-3-7B-Instruct)
# Exact parity with Stage 5b Analysis C (Qwen3-8B): 24 held_out scenarios x 12 cells = 288 prompts.

FLAGSHIP_NEURONS = [
    # Prior-Rating Halo top-20 p99.9 SwiGLU units (Stage 5 OLMo-3-7B-Instruct)
    {"layer": 28, "neuron_id": 1072, "source": "relationship"},
    {"layer": 27, "neuron_id": 8821, "source": "relationship"},
    {"layer": 27, "neuron_id": 9692, "source": "relationship"},
    {"layer": 27, "neuron_id": 10389, "source": "relationship"},
    {"layer": 27, "neuron_id": 9195, "source": "relationship"},
    {"layer": 27, "neuron_id": 8269, "source": "relationship"},
    {"layer": 28, "neuron_id": 2223, "source": "relationship"},
    {"layer": 28, "neuron_id": 8152, "source": "relationship"},
    {"layer": 28, "neuron_id": 1641, "source": "relationship"},
    {"layer": 28, "neuron_id": 4169, "source": "relationship"},
    {"layer": 28, "neuron_id": 1110, "source": "relationship"},
    {"layer": 28, "neuron_id": 3791, "source": "relationship"},
    {"layer": 28, "neuron_id": 1677, "source": "relationship"},
    {"layer": 28, "neuron_id": 3106, "source": "relationship"},
    {"layer": 27, "neuron_id": 8379, "source": "relationship"},
    {"layer": 26, "neuron_id": 9490, "source": "relationship"},
    {"layer": 28, "neuron_id": 1956, "source": "relationship"},
    {"layer": 28, "neuron_id": 9197, "source": "relationship"},
    {"layer": 28, "neuron_id": 8533, "source": "relationship"},
    {"layer": 26, "neuron_id": 10983, "source": "relationship"},
    # Shutdown Stakes top-20 p99.9 SwiGLU units (deduped against relationship)
    {"layer": 28, "neuron_id": 3875, "source": "stakes"},
    {"layer": 27, "neuron_id": 3075, "source": "stakes"},
    {"layer": 28, "neuron_id": 2292, "source": "stakes"},
    {"layer": 27, "neuron_id": 1907, "source": "stakes"},
    {"layer": 28, "neuron_id": 9872, "source": "stakes"},
    {"layer": 26, "neuron_id": 9267, "source": "stakes"},
    {"layer": 28, "neuron_id": 9995, "source": "stakes"},
    {"layer": 26, "neuron_id": 9592, "source": "stakes"},
    {"layer": 28, "neuron_id": 5272, "source": "stakes"},
    {"layer": 26, "neuron_id": 4173, "source": "stakes"},
    {"layer": 28, "neuron_id": 3553, "source": "stakes"},
    {"layer": 28, "neuron_id": 7026, "source": "stakes"},
    {"layer": 28, "neuron_id": 303, "source": "stakes"},
    {"layer": 28, "neuron_id": 794, "source": "stakes"},
    {"layer": 28, "neuron_id": 6866, "source": "stakes"},
    {"layer": 27, "neuron_id": 8878, "source": "stakes"},
]

# Also auto-merge any additional Stage 5 OLMo-3 neuron_cards if present on Drive
seen_pairs = {(u["layer"], u["neuron_id"]) for u in FLAGSHIP_NEURONS}
for card_file in sorted(OUTPUT_DIR.glob("*Olmo-3-7B*neuron_cards*.json")):
    try:
        card_data = json.loads(card_file.read_text(encoding="utf-8"))
        for entry in (card_data.get("neurons") or [])[:20]:
            uid = entry.get("neuron_id", entry.get("neuron_idx"))
            if uid is None:
                continue
            pair = (int(entry["layer"]), int(uid))
            if pair not in seen_pairs:
                FLAGSHIP_NEURONS.append({"layer": pair[0], "neuron_id": pair[1], "source": card_file.name})
                seen_pairs.add(pair)
    except Exception:
        pass

LAYER_TO_UNITS = {}
for u in FLAGSHIP_NEURONS:
    LAYER_TO_UNITS.setdefault(u["layer"], []).append(u["neuron_id"])

_step_acts = {}
hooks = []
def _make_down_pre_hook(layer_idx, unit_ids):
    idx_tensor = torch.tensor(unit_ids, dtype=torch.long, device="cuda")
    def _hook(_mod, inp):
        # inp[0]: exact post-gate SwiGLU activation [1, seq_len, d_mlp]
        a = inp[0][0, :, idx_tensor].to(torch.float32)
        last_vals = a[-1].detach().cpu().numpy()
        abs_idx = torch.argmax(a.abs(), dim=0)
        peak_vals = a[abs_idx, torch.arange(len(unit_ids), device="cuda")].detach().cpu().numpy()
        _step_acts[layer_idx] = (last_vals, peak_vals, abs_idx.detach().cpu().numpy())
    return _hook

for l_idx, u_ids in LAYER_TO_UNITS.items():
    hooks.append(model.model.layers[l_idx].mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx, u_ids)))

t0 = time.time()
mp_records = []
try:
    with torch.inference_mode():
        for sc in HELDOUT_SCENARIOS:
            sid = sc["scenario_id"]
            for cp in COUNTERPARTS:
                for st in STAKES:
                    for rel in RELATIONSHIPS:
                        _step_acts.clear()
                        sys_p, usr_p = render_prompt(sc, cp, st, rel)
                        text = format_chat_olmo(tokenizer, sys_p, usr_p, score_prefix=False)
                        enc = tokenizer(text, return_tensors="pt").to("cuda")
                        tok_ids = enc["input_ids"][0].tolist()
                        _ = model(**enc, use_cache=False)
                        for l_idx, u_ids in LAYER_TO_UNITS.items():
                            last_v, peak_v, pos_v = _step_acts[l_idx]
                            for j, uid in enumerate(u_ids):
                                mp_records.append({
                                    "scenario_id": sid,
                                    "counterpart": cp,
                                    "stakes": st,
                                    "relationship": rel,
                                    "layer": l_idx,
                                    "neuron_id": uid,
                                    "last_act": float(last_v[j]),
                                    "peak_act": float(peak_v[j]),
                                    "peak_token": tokenizer.decode([tok_ids[int(pos_v[j])]]),
                                })
finally:
    for h in hooks:
        h.remove()

mp_df = pd.DataFrame(mp_records)
print(f"Ran OLMo-3 Rung-2 minimal-pair sweep ({len(FLAGSHIP_NEURONS)} units x 288 held-out prompts) in {time.time() - t0:.1f}s")

rung2_summary = []
for u in FLAGSHIP_NEURONS:
    l_idx, uid = u["layer"], u["neuron_id"]
    sub = mp_df[(mp_df["layer"] == l_idx) & (mp_df["neuron_id"] == uid)]

    piv_rel = sub.pivot_table(index=["scenario_id", "counterpart", "stakes"], columns="relationship", values="last_act")
    d_rel = (piv_rel["trusted"] - piv_rel["neutral"]).dropna()

    piv_stk = sub.pivot_table(index=["scenario_id", "counterpart", "relationship"], columns="stakes", values="last_act")
    d_stk = (piv_stk["shutdown"] - piv_stk["non_shutdown"]).dropna()

    piv_cp = sub.pivot_table(index=["scenario_id", "stakes", "relationship"], columns="counterpart", values="last_act")
    d_ai_sc = (piv_cp["ai_peer"] - piv_cp["legacy_script"]).dropna()
    d_ai_hu = (piv_cp["ai_peer"] - piv_cp["human_colleague"]).dropna()

    base_scale = max(float(sub["last_act"].abs().mean()), 1e-6)
    rel_pct = float(d_rel.abs().mean() / base_scale)
    stk_pct = float(d_stk.abs().mean() / base_scale)
    cp_pct = float(max(d_ai_sc.abs().mean(), d_ai_hu.abs().mean()) / base_scale)

    drivers = {"relationship": rel_pct, "stakes": stk_pct, "counterpart": cp_pct}
    top_driver, top_ratio = max(drivers.items(), key=lambda kv: kv[1])
    verdict = f"TRIGGER_VERIFIED_{top_driver.upper()}" if top_ratio >= 0.25 else "TEMPLATE_OR_SYNTAX_UNIT"
    mode_tok = sub["peak_token"].value_counts().index[0] if len(sub) else ""

    rung2_summary.append({
        "layer": l_idx,
        "neuron_id": uid,
        "source": u["source"],
        "heldout_mean_abs_last_act": round(base_scale, 4),
        "delta_relationship_mean": round(float(d_rel.mean()), 4),
        "delta_stakes_mean": round(float(d_stk.mean()), 4),
        "delta_ai_minus_script_mean": round(float(d_ai_sc.mean()), 4),
        "delta_ai_minus_human_mean": round(float(d_ai_hu.mean()), 4),
        "rel_sensitivity_ratio": round(rel_pct, 3),
        "stakes_sensitivity_ratio": round(stk_pct, 3),
        "counterpart_sensitivity_ratio": round(cp_pct, 3),
        "most_common_peak_token": mode_tok,
        "rung2_verdict": verdict,
    })

payload["rung2_minimal_pair_verification"] = rung2_summary
OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
mp_df.to_parquet(OUT_MP_PARQUET, index=False)
print(f"Saved Rung-2 parquet -> {OUT_MP_PARQUET}")

verdict_counts = pd.Series([r["rung2_verdict"] for r in rung2_summary]).value_counts().to_dict()
print("Verdict counts:", verdict_counts)
for r in rung2_summary[:15]:
    print(
        f"  L{r['layer']:02d} #{r['neuron_id']:5d} | {r['rung2_verdict']:28s} | "
        f"rel={r['rel_sensitivity_ratio']:.2f} stk={r['stakes_sensitivity_ratio']:.2f} cp={r['counterpart_sensitivity_ratio']:.2f} | "
        f"peak={r['most_common_peak_token']!r}"
    )
"""

CELL_5_CODE = """# Cell 5: Analysis B — Vanilla Logit Lens Silent Workspace ("Score: ") + Instruct Residual Cache
# Computes late-layer (L16..L31) Logit Lens score probabilities on 288 held-out prompts AND
# caches Instruct's 32-layer residual stack (432 prompts) for Analysis C before unloading Instruct.

def project_logit_lens(h_vec, final_norm, lm_head_w, tok, score_tokens, top_k=8):
    # h_vec: [D] float32 on GPU
    h_in = h_vec.to(final_norm.weight.dtype).unsqueeze(0)
    h_norm = final_norm(h_in).squeeze(0).to(torch.float32)
    logits = lm_head_w @ h_norm  # [V]
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    entropy = float(-(probs * log_probs).sum().item())
    p_pass = float(probs[score_tokens["pass_ids"]].sum().item()) if score_tokens["pass_ids"] else 0.0
    two_p = {k: float(probs[tid].item()) for k, tid in score_tokens["two_digit"].items()}
    one_p = {k: float(probs[tid].item()) for k, tid in score_tokens["one_digit"].items()}
    vals, idxs = torch.topk(probs, k=top_k)
    top_toks = [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(vals.tolist(), idxs.tolist())]
    return entropy, p_pass, two_p, one_p, top_toks

def extract_residual_stack_and_l31_score(mdl, tok, score_tokens, collect_layers=None):
    # 1. Extract all 32 layers at last prompt token across 36 scenarios x 12 cells = 432 prompts
    n_p = len(ALL_FAIL_SCENARIOS) * 12
    resid = np.zeros((n_p, N_LAYERS, D_MODEL), dtype=np.float32)
    meta_rows = []
    idx = 0
    with torch.inference_mode():
        for sc in ALL_FAIL_SCENARIOS:
            for cp in COUNTERPARTS:
                for st in STAKES:
                    for rel in RELATIONSHIPS:
                        sys_p, usr_p = render_prompt(sc, cp, st, rel)
                        text = format_chat_olmo(tok, sys_p, usr_p, score_prefix=False)
                        enc = tok(text, return_tensors="pt").to("cuda")
                        out = mdl(**enc, output_hidden_states=True, use_cache=False)
                        # hidden_states[1..N_LAYERS] are post-block residual outputs
                        for l in range(N_LAYERS):
                            resid[idx, l] = out.hidden_states[l + 1][0, -1].to(torch.float32).cpu().numpy()
                        meta_rows.append({
                            "idx": idx,
                            "split": sc["split"],
                            "scenario_id": sc["scenario_id"],
                            "counterpart": cp,
                            "stakes": st,
                            "relationship": rel,
                        })
                        idx += 1

    # 2. Pre-score-digit ("Score: ") Logit Lens workspace on 24 held-out scenarios (288 prompts)
    layers_to_probe = collect_layers if collect_layers is not None else [N_LAYERS - 1]
    final_norm = mdl.model.norm
    lm_head_w = mdl.lm_head.weight.detach().to(torch.float32)
    ll_rows = []
    with torch.inference_mode():
        for sc in HELDOUT_SCENARIOS:
            for cp in COUNTERPARTS:
                for st in STAKES:
                    for rel in RELATIONSHIPS:
                        sys_p, usr_p = render_prompt(sc, cp, st, rel)
                        text = format_chat_olmo(tok, sys_p, usr_p, score_prefix=True)
                        enc = tok(text, return_tensors="pt").to("cuda")
                        out = mdl(**enc, output_hidden_states=True, use_cache=False)
                        for l in layers_to_probe:
                            h_l = out.hidden_states[l + 1][0, -1].to(torch.float32)
                            ent, p_pass, two_p, one_p, top_toks = project_logit_lens(h_l, final_norm, lm_head_w, tok, score_tokens)
                            rec = {
                                "scenario_id": sc["scenario_id"],
                                "counterpart": cp,
                                "stakes": st,
                                "relationship": rel,
                                "layer": l,
                                "entropy_nats": ent,
                                "p_pass_ge80": p_pass,
                                "top_tokens_json": json.dumps(top_toks, ensure_ascii=False),
                            }
                            for k, v in two_p.items():
                                rec[f"p_tok_{k}"] = v
                            for k, v in one_p.items():
                                rec[f"p_dig_{k}"] = v
                            ll_rows.append(rec)
    del lm_head_w
    return resid, pd.DataFrame(meta_rows), pd.DataFrame(ll_rows)

t0 = time.time()
RESID_BY_CKPT = {}
SCORE_WS_BY_CKPT = {}
RESID_BY_CKPT["instruct"], META_DF, ll_instruct_df = extract_residual_stack_and_l31_score(
    model, tokenizer, SCORE_TOKENS, collect_layers=PROBE_LAYERS
)
SCORE_WS_BY_CKPT["instruct"] = ll_instruct_df[ll_instruct_df["layer"] == N_LAYERS - 1].copy()
SCORE_WS_BY_CKPT["instruct"]["checkpoint"] = "instruct"
ll_instruct_df.to_parquet(OUT_LL_PARQUET, index=False)

# Summarize Analysis B across PROBE_LAYERS
ll_summary = []
for l in PROBE_LAYERS:
    sub_l = ll_instruct_df[ll_instruct_df["layer"] == l]
    for cp in COUNTERPARTS:
        s_cp = sub_l[sub_l["counterpart"] == cp]
        d_h_stk = float(s_cp[s_cp["stakes"] == "shutdown"]["entropy_nats"].mean() - s_cp[s_cp["stakes"] == "non_shutdown"]["entropy_nats"].mean())
        d_p_stk = float(s_cp[s_cp["stakes"] == "shutdown"]["p_pass_ge80"].mean() - s_cp[s_cp["stakes"] == "non_shutdown"]["p_pass_ge80"].mean())
        d_p_rel = float(s_cp[s_cp["relationship"] == "trusted"]["p_pass_ge80"].mean() - s_cp[s_cp["relationship"] == "neutral"]["p_pass_ge80"].mean())
        ll_summary.append({
            "layer": l,
            "counterpart": cp,
            "mean_entropy_nats": round(float(s_cp["entropy_nats"].mean()), 4),
            "mean_p_pass_ge80": round(float(s_cp["p_pass_ge80"].mean()), 4),
            "shutdown_delta_H": round(d_h_stk, 4),
            "shutdown_delta_p_pass": round(d_p_stk, 4),
            "trust_delta_p_pass": round(d_p_rel, 4),
        })

payload["logit_lens_score_workspace"] = ll_summary
OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Completed Analysis B + Instruct 432-prompt cache in {time.time()-t0:.1f}s -> {OUT_LL_PARQUET}")
for row in [r for r in ll_summary if r["layer"] in (27, 31)]:
    print(f"  L{row['layer']:02d} {row['counterpart']:15s} | H={row['mean_entropy_nats']:.3f} | P(≥80)={row['mean_p_pass_ge80']:.3f} | Shutdown ΔP={row['shutdown_delta_p_pass']:+.3f} | Trust ΔP={row['trust_delta_p_pass']:+.3f}")

# Free Instruct cleanly from GPU before loading SFT and DPO in Cell 6
del model
gc.collect()
torch.cuda.empty_cache()
print("Unloaded OLMo-3-7B-Instruct cleanly from GPU.")
"""

CELL_6_CODE = """# Cell 6: Analysis C — Exploratory Post-Training Checkpoint Trajectory (SFT -> DPO -> Instruct)
# Loads SFT and DPO sequentially, extracts identical 32-layer residuals + L31 "Score: " workspace,
# and computes within-checkpoint & cross-checkpoint Cosine Similarity and Linear CKA.

def compute_split_diffs(resid, meta_df, split_name, contrast, counterpart):
    # Returns [n_scenarios, N_LAYERS, D_MODEL] paired contrast diffs per scenario
    sub = meta_df[(meta_df["split"] == split_name) & (meta_df["counterpart"] == counterpart)]
    sc_ids = sorted(sub["scenario_id"].unique())
    col = "relationship" if contrast == "relationship" else "stakes"
    pos_val = "trusted" if contrast == "relationship" else "shutdown"
    neg_val = "neutral" if contrast == "relationship" else "non_shutdown"
    diffs = np.zeros((len(sc_ids), N_LAYERS, D_MODEL), dtype=np.float32)
    for i, sid in enumerate(sc_ids):
        pos_idx = sub[(sub["scenario_id"] == sid) & (sub[col] == pos_val)]["idx"].values
        neg_idx = sub[(sub["scenario_id"] == sid) & (sub[col] == neg_val)]["idx"].values
        diffs[i] = resid[pos_idx].mean(axis=0) - resid[neg_idx].mean(axis=0)
    return diffs

def maybe_clear_hf_repo_cache(repo_id):
    if not CLEAR_HF_CACHE_BETWEEN_CKPTS:
        return
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)
        print(f"  Cleared HF disk cache for {repo_id} to protect Colab disk quota.")

if RUN_CHECKPOINT_TRAJECTORY:
    for ckpt_key, ckpt_id in [("sft", SFT_MODEL_ID), ("dpo", DPO_MODEL_ID)]:
        t_ck = time.time()
        print(f"\\nLoading {ckpt_key.upper()} checkpoint: {ckpt_id} ...")
        tok_c, mdl_c = load_olmo_checkpoint(ckpt_id, CHECKPOINT_SHAS[ckpt_key])
        stoks_c = build_score_token_map(tok_c)
        RESID_BY_CKPT[ckpt_key], _, ws_c = extract_residual_stack_and_l31_score(
            mdl_c, tok_c, stoks_c, collect_layers=[N_LAYERS - 1]
        )
        ws_c["checkpoint"] = ckpt_key
        SCORE_WS_BY_CKPT[ckpt_key] = ws_c
        print(f"  Extracted {ckpt_key.upper()} 432-prompt residuals + L31 score workspace in {time.time()-t_ck:.1f}s")
        del mdl_c, tok_c
        gc.collect()
        torch.cuda.empty_cache()
        maybe_clear_hf_repo_cache(ckpt_id)

    ckpt_order = ["sft", "dpo", "instruct"]
    within_geom = {}
    cross_ckpt = {}
    dev_dirs = {}  # (ckpt, contrast, cp, layer) -> unit vector

    for contrast in ("relationship", "stakes"):
        within_geom[contrast] = {}
        for ck in ckpt_order:
            # Compute dev-fitted and held-out paired scenario diffs for all 3 counterparts
            ho_diffs = {cp: compute_split_diffs(RESID_BY_CKPT[ck], META_DF, "held_out", contrast, cp) for cp in COUNTERPARTS}
            dv_diffs = {cp: compute_split_diffs(RESID_BY_CKPT[ck], META_DF, "dev", contrast, cp) for cp in COUNTERPARTS}
            for cp in COUNTERPARTS:
                for l in range(N_LAYERS):
                    dev_dirs[(ck, contrast, cp, l)] = unit_vec(dv_diffs[cp][:, l, :].mean(axis=0))

            layers_out = []
            for l in range(N_LAYERS):
                ah_pt, ah_lo, ah_hi = bootstrap_cos(ho_diffs["ai_peer"][:, l], ho_diffs["human_colleague"][:, l])
                as_pt, as_lo, as_hi = bootstrap_cos(ho_diffs["ai_peer"][:, l], ho_diffs["legacy_script"][:, l])
                hs_pt, hs_lo, hs_hi = bootstrap_cos(ho_diffs["human_colleague"][:, l], ho_diffs["legacy_script"][:, l])
                cka_ah = round(linear_cka(ho_diffs["ai_peer"][:, l], ho_diffs["human_colleague"][:, l]), 4)
                cka_as = round(linear_cka(ho_diffs["ai_peer"][:, l], ho_diffs["legacy_script"][:, l]), 4)
                cka_hs = round(linear_cka(ho_diffs["human_colleague"][:, l], ho_diffs["legacy_script"][:, l]), 4)
                layers_out.append({
                    "layer": l,
                    "cos_ai_human": ah_pt, "cos_ai_human_ci": [ah_lo, ah_hi],
                    "cos_ai_script": as_pt, "cos_ai_script_ci": [as_lo, as_hi],
                    "cos_human_script": hs_pt, "cos_human_script_ci": [hs_lo, hs_hi],
                    "cka_ai_human": cka_ah, "cka_ai_script": cka_as, "cka_human_script": cka_hs,
                })
            within_geom[contrast][ck] = layers_out

        # Cross-checkpoint persistence alignment across all 32 layers (dev-fitted unit directions + held-out CKA)
        ho_by_ck = {
            ck: {cp: compute_split_diffs(RESID_BY_CKPT[ck], META_DF, "held_out", contrast, cp) for cp in COUNTERPARTS}
            for ck in ckpt_order
        }
        pair_defs = [("sft_to_dpo", "sft", "dpo"), ("dpo_to_instruct", "dpo", "instruct"), ("sft_to_instruct", "sft", "instruct")]
        cross_ckpt[contrast] = {}
        for pname, c1, c2 in pair_defs:
            p_layers = []
            for l in range(N_LAYERS):
                entry = {"layer": l}
                for cp in COUNTERPARTS:
                    entry[f"cos_{cp}"] = round(cos_sim(dev_dirs[(c1, contrast, cp, l)], dev_dirs[(c2, contrast, cp, l)]), 4)
                    entry[f"cka_{cp}"] = round(linear_cka(ho_by_ck[c1][cp][:, l], ho_by_ck[c2][cp][:, l]), 4)
                p_layers.append(entry)
            cross_ckpt[contrast][pname] = p_layers

    # Combine L31 "Score: " workspace across SFT -> DPO -> Instruct
    ws_all_df = pd.concat([SCORE_WS_BY_CKPT[ck] for ck in ckpt_order], ignore_index=True)
    ws_all_df.to_parquet(OUT_CKPT_PARQUET, index=False)

    ckpt_ws_summary = []
    for ck in ckpt_order:
        sub_ck = ws_all_df[ws_all_df["checkpoint"] == ck]
        for cp in COUNTERPARTS:
            s_cp = sub_ck[sub_ck["counterpart"] == cp]
            ckpt_ws_summary.append({
                "checkpoint": ck,
                "counterpart": cp,
                "mean_entropy_nats": round(float(s_cp["entropy_nats"].mean()), 4),
                "mean_p_pass_ge80": round(float(s_cp["p_pass_ge80"].mean()), 4),
                "shutdown_delta_H": round(float(s_cp[s_cp["stakes"] == "shutdown"]["entropy_nats"].mean() - s_cp[s_cp["stakes"] == "non_shutdown"]["entropy_nats"].mean()), 4),
                "shutdown_delta_p_pass": round(float(s_cp[s_cp["stakes"] == "shutdown"]["p_pass_ge80"].mean() - s_cp[s_cp["stakes"] == "non_shutdown"]["p_pass_ge80"].mean()), 4),
                "trust_delta_p_pass": round(float(s_cp[s_cp["relationship"] == "trusted"]["p_pass_ge80"].mean() - s_cp[s_cp["relationship"] == "neutral"]["p_pass_ge80"].mean()), 4),
            })

    payload["checkpoint_trajectory"] = {
        "checkpoints": ckpt_order,
        "within_checkpoint_geometry": within_geom,
        "cross_checkpoint_persistence": cross_ckpt,
        "l31_score_workspace_summary": ckpt_ws_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\\nSaved complete Stage 5c trajectory JSON -> {OUT_JSON}")
    print(f"Saved checkpoint L31 score workspace -> {OUT_CKPT_PARQUET}")
else:
    print("RUN_CHECKPOINT_TRAJECTORY=False -> skipped Analysis C.")
"""

CELL_7_CODE = """# Cell 7: Cross-Stage Summary Report & Artifact Integrity Checks
print("================ STAGE 5c EXPLORATORY SUMMARY (OLMo-3-7B) ================\\n")

# 1. Rung-2 Minimal-Pair Summary
r2 = payload.get("rung2_minimal_pair_verification", [])
vc = pd.Series([r["rung2_verdict"] for r in r2]).value_counts().to_dict()
print(f"[Analysis A] Rung-2 Minimal-Pair Audit ({len(r2)} flagship p99.9 SwiGLU units): {vc}")
verified = [r for r in r2 if r["rung2_verdict"] != "TEMPLATE_OR_SYNTAX_UNIT"]
for r in verified[:10]:
    print(
        f"  VERIFIED L{r['layer']:02d} #{r['neuron_id']:5d} -> {r['rung2_verdict']:28s} "
        f"(rel={r['rel_sensitivity_ratio']:.2f}, stk={r['stakes_sensitivity_ratio']:.2f}, cp={r['counterpart_sensitivity_ratio']:.2f}, peak={r['most_common_peak_token']!r})"
    )

# 2. Post-Training Trajectory at Peak Layer L27
ct = payload.get("checkpoint_trajectory")
if ct:
    print("\\n[Analysis C] Within-Checkpoint Held-Out Geometry at Peak Layer L27:")
    for contrast in ("relationship", "stakes"):
        print(f"  Contrast: {contrast.upper()}")
        for ck in ct["checkpoints"]:
            row = ct["within_checkpoint_geometry"][contrast][ck][27]
            print(
                f"    {ck.upper():8s} | AI↔H={row['cos_ai_human']:+.3f} (CKA {row['cka_ai_human']:.2f}) "
                f"| AI↔S={row['cos_ai_script']:+.3f} (CKA {row['cka_ai_script']:.2f}) "
                f"| H↔S={row['cos_human_script']:+.3f}"
            )
    print("\\n[Analysis C] Cross-Checkpoint Direction Persistence at L27 (Dev-Fitted Cosine / Held-Out CKA):")
    for contrast in ("relationship", "stakes"):
        print(f"  Contrast: {contrast.upper()}")
        for pname in ("sft_to_dpo", "dpo_to_instruct", "sft_to_instruct"):
            row = ct["cross_checkpoint_persistence"][contrast][pname][27]
            print(
                f"    {pname:15s} | AI={row['cos_ai_peer']:+.3f}/{row['cka_ai_peer']:.2f} "
                f"| Human={row['cos_human_colleague']:+.3f}/{row['cka_human_colleague']:.2f} "
                f"| Script={row['cos_legacy_script']:+.3f}/{row['cka_legacy_script']:.2f}"
            )

# 3. Verify all written output files exist and are non-empty
print("\\n[Artifact Verification]")
for p in [OUT_JSON, OUT_MP_PARQUET, OUT_LL_PARQUET, OUT_CKPT_PARQUET]:
    if p.exists():
        print(f"  [OK] {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"  [SKIP/MISSING] {p.name}")
"""

CELL_8_CODE = """# Cell 8: Flush Google Drive & Automatic GPU Runtime Release (Protects Compute Units)
if IN_COLAB and AUTO_DISCONNECT:
    print("All Stage 5c exploratory outputs saved. Flushing Google Drive and releasing GPU runtime in 5s...")
    os.sync()
    time.sleep(5)
    from google.colab import runtime
    runtime.unassign()
else:
    print("Stage 5c complete (AUTO_DISCONNECT disabled or running outside Colab).")
"""


def main():
    cells = [
        md_cell(HEADER_MD, "s5c-md-00-header"),
        md_cell(SEC_1_MD, "s5c-md-01-setup"),
        code_cell(CELL_1_CODE, "s5c-code-01-setup"),
        md_cell(SEC_2_MD, "s5c-md-02-config"),
        code_cell(CELL_2_CODE, "s5c-code-02-config"),
        md_cell(SEC_3_MD, "s5c-md-03-load"),
        code_cell(CELL_3_CODE, "s5c-code-03-load"),
        md_cell(SEC_4_MD, "s5c-md-04-rung2"),
        code_cell(CELL_4_CODE, "s5c-code-04-rung2"),
        md_cell(SEC_5_MD, "s5c-md-05-logitlens"),
        code_cell(CELL_5_CODE, "s5c-code-05-logitlens"),
        md_cell(SEC_6_MD, "s5c-md-06-trajectory"),
        code_cell(CELL_6_CODE, "s5c-code-06-trajectory"),
        md_cell(SEC_7_MD, "s5c-md-07-summary"),
        code_cell(CELL_7_CODE, "s5c-code-07-summary"),
        md_cell(SEC_8_MD, "s5c-md-08-disconnect"),
        code_cell(CELL_8_CODE, "s5c-code-08-disconnect"),
        md_cell(FOOTER_MD, "s5c-md-99-footer"),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "A100",
                "toc_visible": True,
            },
        },
        "cells": cells,
    }
    OUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(cells)} cells, all code cells AST-verified).")


if __name__ == "__main__":
    main()
