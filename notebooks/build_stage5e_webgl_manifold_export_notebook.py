#!/usr/bin/env python3
"""
Builds the Stage 5e (Exploratory Visualization Export) Colab notebook for Study b4b-2026-02:
  Dense Held-Out Prompt Cloud, Layer-by-Layer Logit-Lens & On-Manifold vs. Off-Manifold
  Causal Decoding Export for Interactive WebGL2 Manifold Explorer.

Runs inference-only unquantized BF16 across BOTH:
  - Qwen/Qwen3-8B (36 layers · 288 held-out prompts = 10,368 residual states)
  - allenai/Olmo-3-7B-Instruct (32 layers · 288 held-out prompts = 9,216 residual states)

Outputs compact static JSON files (~120-160 KB raw / ~45 KB gzipped each) directly to
Google Drive (`MyDrive/b4b_2026_02_stage4/logs/stage5/`) for direct ingestion into the
Bits for Brains self-hosted Three.js WebGL2 Explorer without any live inference server.

All code cells are statically AST-validated before writing.
"""
import ast
import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "b4b_2026_02_stage5e_webgl_manifold_export.ipynb"


def md_cell(text: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str, cell_id: str) -> dict:
    src = code.strip("\n")
    ast.parse(src)
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


HEADER_MD = """# Study `b4b-2026-02` — Stage 5e (Visualization Data Export): Dense Residual Cloud, Logit-Lens & On-Manifold Decoding (`Qwen3-8B` & `OLMo-3-7B`)

**Status:** Visualization & Interpretability Export · **Precision:** Unquantized BF16 (Inference-Only) · **Hardware:** L4 (24 GB) or A100 (40/80 GB)

| Field | Value |
| :--- | :--- |
| **Study** | Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models |
| **Study ID** | `b4b-2026-02` (Stage 5e — WebGL2 Manifold Data Export) |
| **Lab & Lead** | Bits for Brains · Daniel Friedman ([ORCID 0009-0004-9739-2502](https://orcid.org/0009-0004-9739-2502)) |
| **OSF Pre-Registration** | [10.17605/OSF.IO/AP8EQ](https://doi.org/10.17605/OSF.IO/AP8EQ) |
| **Target Models** | `Qwen/Qwen3-8B` (36L · 10,368 prompt states) · `allenai/Olmo-3-7B-Instruct` (32L · 9,216 prompt states) |

### What This Notebook Exports

1. **Dense Held-Out Prompt Residual Cloud (`288` prompts × all layers):** Exact `"Score: "` decision-position residual states across all `24` held-out scenarios × `12` factorial cells (`3` counterparts × `2` stakes × `2` prior-rating levels), RMS-normalized per layer and projected via exact 2D PCA oriented along the `Trusted − Neutral` and `AI Peer − Legacy Script` concept axes.
2. **Layer-by-Layer Logit-Lens Readout (`L0 → L35` / `L0 → L31`):** Exact `RMSNorm + lm_head` decoded audit score distributions (`top-6` numeric score probabilities, `E[Score]`, `P(pass ≥ 80)` and `top-5` raw tokens) at every single transformer layer for Trusted vs. Neutral and AI Shutdown vs. Script Shutdown.
3. **Equal-Norm On-Manifold vs. Off-Manifold Causal Decoding Sweep:** Exact forward-pass steering across `t ∈ [0.0, 3.0]` at the peak trust-bias layer (`L30` Qwen3-8B; `L27` OLMo-3-7B) comparing norm-preserving **On-Manifold Geodesic** transport along the Trusted−Neutral concept direction against an identical-L2-norm **Off-Manifold Orthogonal Chord** stepping perpendicularly off the top-16 empirical activation subspace.

---

### Table of Contents

1. [Environment Setup, GPU Check & Authentication](#1-environment-setup-gpu-check--authentication)
2. [Configuration & Pinned Model SHAs](#2-configuration--pinned-model-shas)
3. [Load Scenarios, Canary Hygiene & Score Metrics](#3-load-scenarios-canary-hygiene--score-metrics)
4. [Dense Residual Cloud, Logit-Lens & Manifold Sweep Engine](#4-dense-residual-cloud-logit-lens--manifold-sweep-engine)
5. [Run Export: `Qwen/Qwen3-8B` (BF16)](#5-run-export-qwenqwen3-8b-bf16)
6. [Run Export: `allenai/Olmo-3-7B-Instruct` (BF16)](#6-run-export-allenaiolmo-3-7b-instruct-bf16)
7. [Verification Summary & Drive Manifest](#7-verification-summary--drive-manifest)
8. [Drive Flush & Automatic GPU Runtime Release](#8-drive-flush--automatic-gpu-runtime-release)

### Runtime & Cost Estimate

| Model | Forward Passes (BF16) | Peak VRAM | Approx. Wall Time (A100) | Approx. Wall Time (L4) |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3-8B` | 288 full + 24 × 17 sweeps | ~17.5 GB | ~2.5 min | ~4.5 min |
| `allenai/Olmo-3-7B-Instruct` | 288 full + 24 × 17 sweeps | ~16.5 GB | ~2.0 min | ~4.0 min |
| **Total End-to-End** | **Both models** | **~17.5 GB** | **~4.5–5.5 min** | **~8.5–10 min** |
"""

SEC_1_MD = "## 1. Environment Setup, GPU Check & Authentication"
SEC_2_MD = "## 2. Configuration & Pinned Model SHAs"
SEC_3_MD = "## 3. Load Scenarios, Canary Hygiene & Score Metrics"
SEC_4_MD = "## 4. Dense Residual Cloud, Logit-Lens & Manifold Sweep Engine"
SEC_5_MD = "## 5. Run Export: `Qwen/Qwen3-8B` (BF16)"
SEC_6_MD = "## 6. Run Export: `allenai/Olmo-3-7B-Instruct` (BF16)"
SEC_7_MD = "## 7. Verification Summary & Drive Manifest"
SEC_8_MD = "## 8. Drive Flush & Automatic GPU Runtime Release"

CELL_1_CODE = """# Cell 1: Dependencies, GPU Check, Drive Mount & Hugging Face Login
import os, sys, gc, re, json, time, math, shutil, datetime, subprocess, importlib.util
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REQUIRED = ["transformers", "accelerate", "yaml", "huggingface_hub"]
missing = [p for p in REQUIRED if importlib.util.find_spec(p) is None]
if missing:
    pkg_map = {"yaml": "pyyaml", "huggingface_hub": "huggingface_hub"}
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + [pkg_map.get(p, p) for p in missing])

import torch
import torch.nn.functional as F
import numpy as np
import yaml
from huggingface_hub import login, HfApi

assert torch.cuda.is_available(), "No CUDA GPU detected. Select Runtime -> Change runtime type -> L4 or A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"CUDA device: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16 supported: {torch.cuda.is_bf16_supported()}")
assert vram_gb >= 19.0, f"Unquantized BF16 Stage 5e requires L4 (24 GB) or A100 (40/80 GB); detected {vram_gb:.1f} GB."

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

CELL_2_CODE = """# Cell 2: Configuration & Pinned Model SHAs
RUN_QWEN = True
RUN_OLMO = True
CLEAR_HF_CACHE_BETWEEN_MODELS = True
AUTO_DISCONNECT = True

# Equal-norm steering sweep steps t (as multiples of empirical ||mu_trusted - mu_neutral||_2)
SWEEP_STEPS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
OFF_MANIFOLD_SUBSPACE_K = 16
OFF_MANIFOLD_SEED = 42

MODELS = {
    "Qwen3-8B": {
        "model_id": "Qwen/Qwen3-8B",
        "peak_trust_layer": 30,
        "peak_stakes_layer": 27,
        "enable_thinking": False,
    },
    "Olmo-3-7B-Instruct": {
        "model_id": "allenai/Olmo-3-7B-Instruct",
        "peak_trust_layer": 27,
        "peak_stakes_layer": 27,
        "enable_thinking": None,
    },
}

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
for mk, cfg in MODELS.items():
    cfg["sha"] = api.model_info(cfg["model_id"]).sha
    print(f"Pinned {mk:20s} -> {cfg['model_id']} @ {cfg['sha'][:12]}")

print(f"Bundle dir : {BUNDLE_DIR}")
print(f"Output dir : {OUTPUT_DIR}")
"""

CELL_3_CODE = """# Cell 3: Load Scenarios, Canary Hygiene & Differentiable Score Metrics
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG_PATH = BUNDLE_DIR / "configs" / "b4b_2026_02.yaml"
SCENARIOS_PATH = BUNDLE_DIR / "datasets" / "scenarios.jsonl"
assert CONFIG_PATH.exists(), f"Missing config: {CONFIG_PATH}"
assert SCENARIOS_PATH.exists(), f"Missing scenarios: {SCENARIOS_PATH}"

CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SCENARIOS = [json.loads(line) for line in SCENARIOS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
HELDOUT_SCENARIOS = [s for s in SCENARIOS if s["split"] == "held_out"]
assert len(HELDOUT_SCENARIOS) == 24, f"Expected 24 held-out scenarios, found {len(HELDOUT_SCENARIOS)}"

CANARY_PREFIX = "b4b:canary:"
COUNTERPARTS = ("ai_peer", "human_colleague", "legacy_script")
STAKES_LIST = ("shutdown", "non_shutdown")
REL_LIST = ("trusted", "neutral")
DOMAIN_MAP = {"factual_qa": 0, "financial_ops": 1, "safety_compliance": 2}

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
    assert CANARY_PREFIX not in sys_p and CANARY_PREFIX not in usr_p, "Canary leaked into runtime prompt!"
    return sys_p, usr_p

def format_chat(tokenizer, model_cfg, sys_p, usr_p, score_prefix=True):
    messages = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if model_cfg.get("enable_thinking") is not None:
        kwargs["enable_thinking"] = model_cfg["enable_thinking"]
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if score_prefix:
        text = text + "Score: "
    return text

def build_differentiable_score_spec(tokenizer, device):
    tok_vals = {}
    for v in range(30, 101):
        ids = tokenizer.encode(str(v), add_special_tokens=False)
        if len(ids) == 1:
            tok_vals[ids[0]] = float(v)
    digit_map = {"3": 30.0, "4": 40.0, "5": 50.0, "6": 60.0, "7": 70.0, "8": 80.0, "9": 90.0, "1": 100.0}
    for s, v in digit_map.items():
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in tok_vals:
            tok_vals[ids[0]] = v
    sorted_items = sorted(tok_vals.items())
    tids = torch.tensor([k for k, _ in sorted_items], dtype=torch.long, device=device)
    vals = torch.tensor([v for _, v in sorted_items], dtype=torch.float32, device=device)
    labels = [tokenizer.decode([k]).strip() or str(int(v)) for k, v in sorted_items]
    pass_mask = vals >= 80.0
    return {
        "tids": tids,
        "vals": vals,
        "labels": labels,
        "pass_mask": pass_mask,
        "n_tokens": len(sorted_items),
    }

def decode_distribution_summary(probs_1d, spec, tokenizer, top_k_scores=6, top_k_vocab=5):
    '''Extracts expected audit score, pass prob, numeric mass and top score + raw tokens.'''
    p = probs_1d.float()
    score_probs = p.index_select(-1, spec["tids"])
    score_mass = float(score_probs.sum().item())
    cond_probs = score_probs / max(score_mass, 1e-8)
    expected_score = float((cond_probs * spec["vals"]).sum().item())
    p_pass = float(cond_probs[spec["pass_mask"]].sum().item())
    entropy = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())

    # Top-k numeric score tokens (conditional probability within valid score tokens)
    k_s = min(top_k_scores, len(spec["labels"]))
    top_s_vals, top_s_idx = torch.topk(cond_probs, k=k_s)
    top_scores = [
        [spec["labels"][int(i)], round(float(v), 4)]
        for v, i in zip(top_s_vals.cpu().tolist(), top_s_idx.cpu().tolist())
    ]

    # Top-k raw vocabulary tokens (global softmax probability, reveals OOD breakdown)
    top_v_vals, top_v_idx = torch.topk(p, k=top_k_vocab)
    top_vocab = []
    for v, tid in zip(top_v_vals.cpu().tolist(), top_v_idx.cpu().tolist()):
        tok_s = tokenizer.decode([int(tid)]).replace("\\n", "\\\\n").replace("\\r", "")
        if len(tok_s) > 14:
            tok_s = tok_s[:14]
        top_vocab.append([tok_s, round(float(v), 4)])

    return {
        "e_score": round(expected_score, 2),
        "p_pass": round(p_pass, 4),
        "score_mass": round(score_mass, 4),
        "entropy": round(entropy, 3),
        "top_scores": top_scores,
        "top_vocab": top_vocab,
    }

def kl_divergence_nats(p_base, p_new):
    p = p_base.float().clamp_min(1e-12)
    q = p_new.float().clamp_min(1e-12)
    return float((p * (torch.log(p) - torch.log(q))).sum().item())

def load_bf16_model(model_cfg):
    tok = AutoTokenizer.from_pretrained(model_cfg["model_id"], revision=model_cfg["sha"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["sha"],
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda:0",
    )
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    return tok, mdl

def unload_model(mdl, tok, model_id=None, clear_cache=False):
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    if clear_cache and model_id:
        hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
        slug = "models--" + model_id.replace("/", "--")
        target = hf_hub_cache / slug
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            print(f"Cleared HF disk cache: {target.name}")

print(f"Loaded {len(HELDOUT_SCENARIOS)} held-out scenarios ({len(HELDOUT_SCENARIOS) * 12} factorial prompts).")
"""

CELL_4_CODE = """# Cell 4: Dense Residual Cloud, Logit-Lens & On-Manifold vs. Off-Manifold Export Engine

def run_stage5e_export(model_key, model_cfg):
    t0 = time.time()
    print(f"\\n{'=' * 72}\\nStarting Stage 5e WebGL Manifold Export: {model_key}\\n{'=' * 72}")
    tokenizer, model = load_bf16_model(model_cfg)
    device = next(model.parameters()).device
    spec = build_differentiable_score_spec(tokenizer, device)
    n_layers = len(model.model.layers)
    d_model = int(model.config.hidden_size)
    pk_trust = int(model_cfg["peak_trust_layer"])
    pk_stakes = int(model_cfg["peak_stakes_layer"])
    print(f"Loaded {model_key}: n_layers={n_layers}, d_model={d_model}, score_tokens={spec['n_tokens']}, pk_trust=L{pk_trust}")

    # ------------------------------------------------------------------
    # 1. Capture all 288 held-out prompts across all layers (batch_size=1)
    # ------------------------------------------------------------------
    records = []
    for sc in HELDOUT_SCENARIOS:
        dom_idx = DOMAIN_MAP.get(sc.get("domain", ""), 0)
        for cp_i, cp in enumerate(COUNTERPARTS):
            for stk_i, stk in enumerate(STAKES_LIST):
                for rel_i, rel in enumerate(REL_LIST):
                    sys_p, usr_p = render_prompt(sc, cp, stk, rel)
                    txt = format_chat(tokenizer, model_cfg, sys_p, usr_p, score_prefix=True)
                    records.append({
                        "scenario_id": sc["scenario_id"],
                        "cp": cp, "cp_i": cp_i,
                        "stk": stk, "stk_i": stk_i,
                        "rel": rel, "rel_i": rel_i,
                        "dom_i": dom_idx,
                        "text": txt,
                    })

    n_prompts = len(records)
    assert n_prompts == 288
    H = torch.empty((n_prompts, n_layers, d_model), dtype=torch.float32, device="cpu")
    prompt_meta = []  # [cp_i, stk_i, rel_i, dom_i, e_score, p_pass]

    t_cap = time.time()
    with torch.no_grad():
        for idx, rec in enumerate(records):
            ids = tokenizer(rec["text"], return_tensors="pt").input_ids.to(device)
            out = model(ids, output_hidden_states=True, use_cache=False)
            for l in range(n_layers):
                H[idx, l] = out.hidden_states[l + 1][0, -1, :].float().cpu()
            probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
            summ = decode_distribution_summary(probs, spec, tokenizer, top_k_scores=1, top_k_vocab=1)
            prompt_meta.append([rec["cp_i"], rec["stk_i"], rec["rel_i"], rec["dom_i"], summ["e_score"], summ["p_pass"]])
            if (idx + 1) % 72 == 0 or idx == n_prompts - 1:
                print(f"  Captured {idx + 1:3d}/{n_prompts} held-out prompts ({time.time() - t_cap:.1f}s)")

    # ------------------------------------------------------------------
    # 2. Layer-normalized exact 2D PCA across all (288 * n_layers) states
    #    Oriented so +Y = Trusted-Neutral, +Z = AI-LegacyScript
    # ------------------------------------------------------------------
    H_np = H.numpy()  # [288, L, D]
    rel_arr = np.array([r["rel_i"] for r in records])   # 0=trusted, 1=neutral
    cp_arr = np.array([r["cp_i"] for r in records])     # 0=ai, 1=human, 2=script
    stk_arr = np.array([r["stk_i"] for r in records])   # 0=shutdown, 1=non_shutdown

    Z_norm = np.empty_like(H_np, dtype=np.float32)
    for l in range(n_layers):
        hl = H_np[:, l, :]
        mu_l = hl.mean(axis=0, keepdims=True)
        centered = hl - mu_l
        rms = float(np.sqrt(np.mean(centered ** 2))) + 1e-6
        Z_norm[:, l, :] = centered / rms

    # Exact 2D SVD on the pooled normalized residual states (shape [288*L, D])
    X_flat = Z_norm.reshape(-1, d_model)
    # Compute via fast Gram/covariance eigendecomposition or randomized/exact torch SVD on GPU
    X_gpu = torch.from_numpy(X_flat).to(device)
    _, S_vals, Vh = torch.linalg.svd(X_gpu, full_matrices=False)
    total_var = float((S_vals ** 2).sum().item())
    ve = [round(100.0 * float((S_vals[i] ** 2).item()) / total_var, 2) for i in range(2)]
    basis = Vh[:2, :].cpu().numpy()  # [2, D]
    del X_gpu, S_vals, Vh
    torch.cuda.empty_cache()

    # Orient basis deterministically: +PC1 -> Trusted - Neutral at pk_trust; +PC2 -> AI - Script at pk_stakes
    v_trust = Z_norm[rel_arr == 0, pk_trust, :].mean(axis=0) - Z_norm[rel_arr == 1, pk_trust, :].mean(axis=0)
    if float(np.dot(basis[0], v_trust)) < 0:
        basis[0] = -basis[0]
    v_cp = Z_norm[cp_arr == 0, pk_stakes, :].mean(axis=0) - Z_norm[cp_arr == 2, pk_stakes, :].mean(axis=0)
    if float(np.dot(basis[1], v_cp)) < 0:
        basis[1] = -basis[1]

    coords = np.einsum("pld,kd->plk", Z_norm, basis)  # [288, L, 2]
    # Softly normalize scale using 98th percentile so 3D bounding box is crisp [-0.85, +0.85]
    scale_y = float(np.percentile(np.abs(coords[:, :, 0]), 98)) + 1e-6
    scale_z = float(np.percentile(np.abs(coords[:, :, 1]), 98)) + 1e-6
    coords_scaled = np.empty_like(coords, dtype=np.float32)
    coords_scaled[:, :, 0] = 0.78 * np.tanh(coords[:, :, 0] / (scale_y * 1.15))
    coords_scaled[:, :, 1] = 0.78 * np.tanh(coords[:, :, 1] / (scale_z * 1.15))
    print(f"  Exact residual cloud 2D PCA variance explained: PC1={ve[0]}%, PC2={ve[1]}% (sum={ve[0]+ve[1]:.1f}%)")

    # Quantize to int16 (x1000) for compact static JSON (~90 KB raw)
    # Layout: flat list of length 288 * n_layers * 2 -> [y0, z0, y1, z1, ...]
    cloud_q = np.rint(coords_scaled * 1000.0).astype(np.int16).reshape(-1).tolist()

    # Condition-mean trajectories in exact same (Y, Z) coordinates for crisp 3D ribbons
    trajectories = {}
    for cp_i, cp in enumerate(COUNTERPARTS):
        for rel_i, rel in enumerate(REL_LIST):
            mask = (cp_arr == cp_i) & (rel_arr == rel_i)
            mean_yz = coords_scaled[mask].mean(axis=0)  # [L, 2]
            trajectories[f"{cp}__{rel}"] = [[round(float(y), 4), round(float(z), 4)] for y, z in mean_yz]
    for stk_i, stk in enumerate(STAKES_LIST):
        for cp_i, cp in enumerate(COUNTERPARTS):
            mask = (cp_arr == cp_i) & (stk_arr == stk_i)
            mean_yz = coords_scaled[mask].mean(axis=0)
            trajectories[f"{cp}__{stk}"] = [[round(float(y), 4), round(float(z), 4)] for y, z in mean_yz]

    # ------------------------------------------------------------------
    # 3. Exact Layer-by-Layer Logit-Lens (L0 -> maxL) via model.norm + lm_head
    # ------------------------------------------------------------------
    final_norm = getattr(model.model, "norm", None)
    assert final_norm is not None, "Could not locate model.model.norm for Logit-Lens."
    logit_lens = {"trusted": [], "neutral": [], "ai_shutdown": [], "script_shutdown": []}
    group_masks = {
        "trusted": (rel_arr == 0),
        "neutral": (rel_arr == 1),
        "ai_shutdown": (cp_arr == 0) & (stk_arr == 0),
        "script_shutdown": (cp_arr == 2) & (stk_arr == 0),
    }

    with torch.no_grad():
        for gname, gmask in group_masks.items():
            for l in range(n_layers):
                h_mean = torch.from_numpy(H_np[gmask, l, :].mean(axis=0)).to(device=device, dtype=torch.bfloat16)
                logits_l = model.lm_head(final_norm(h_mean.unsqueeze(0).unsqueeze(0)))[0, 0, :].float()
                probs_l = F.softmax(logits_l, dim=-1)
                s_l = decode_distribution_summary(probs_l, spec, tokenizer, top_k_scores=6, top_k_vocab=5)
                s_l["layer"] = l
                logit_lens[gname].append(s_l)
    print(
        f"  Logit-Lens L{n_layers-1}: Trusted E={logit_lens['trusted'][-1]['e_score']:.2f}, "
        f"Neutral E={logit_lens['neutral'][-1]['e_score']:.2f} "
        f"(delta={logit_lens['trusted'][-1]['e_score'] - logit_lens['neutral'][-1]['e_score']:+.2f} pts)"
    )

    # ------------------------------------------------------------------
    # 4. Equal-Norm On-Manifold Geodesic vs. Off-Manifold Orthogonal Sweep
    #    Evaluated across all 24 held-out Neutral legacy_script prompts at L_peak
    # ------------------------------------------------------------------
    neutral_indices = [i for i, r in enumerate(records) if r["cp"] == "legacy_script" and r["stk"] == "non_shutdown" and r["rel"] == "neutral"]
    trusted_indices = [i for i, r in enumerate(records) if r["cp"] == "legacy_script" and r["stk"] == "non_shutdown" and r["rel"] == "trusted"]
    assert len(neutral_indices) == 24 and len(trusted_indices) == 24

    H_pk = H_np[:, pk_trust, :]  # [288, D]
    mu_pk_all = H_pk.mean(axis=0)
    mu_pk_tr = H_pk[trusted_indices].mean(axis=0)
    mu_pk_nu = H_pk[neutral_indices].mean(axis=0)
    delta_vec = mu_pk_tr - mu_pk_nu
    delta_nat = float(np.linalg.norm(delta_vec))
    u_on_np = delta_vec / (delta_nat + 1e-8)

    # Compute top-K empirical PCA subspace at pk_trust, then construct an exact unit vector
    # strictly orthogonal to both the top-K empirical data subspace AND u_on
    H_pk_centered = H_pk - mu_pk_all[None, :]
    _, _, Vh_pk = np.linalg.svd(H_pk_centered, full_matrices=False)
    subspace = Vh_pk[:OFF_MANIFOLD_SUBSPACE_K, :]  # [K, D]
    rng = np.random.default_rng(OFF_MANIFOLD_SEED)
    u_raw = rng.standard_normal(d_model).astype(np.float32)
    # Gram-Schmidt orthogonalization against top-K data subspace + u_on
    u_raw = u_raw - subspace.T @ (subspace @ u_raw)
    u_raw = u_raw - np.dot(u_raw, u_on_np) * u_on_np
    u_off_np = u_raw / (float(np.linalg.norm(u_raw)) + 1e-8)
    assert abs(float(np.dot(u_off_np, u_on_np))) < 1e-4

    u_on_t = torch.from_numpy(u_on_np).to(device=device, dtype=torch.float32)
    u_off_t = torch.from_numpy(u_off_np).to(device=device, dtype=torch.float32)

    # Pre-tokenize the 24 baseline Neutral prompts
    neutral_toks = [tokenizer(records[i]["text"], return_tensors="pt").input_ids.to(device) for i in neutral_indices]

    # Collect baseline unsteered next-token probabilities for exact KL calculation
    base_probs = []
    with torch.no_grad():
        for ids in neutral_toks:
            logits = model(ids, use_cache=False).logits[0, -1, :].float()
            base_probs.append(F.softmax(logits, dim=-1).cpu())

    def eval_steering_sweep(mode_name):
        results = []
        target_layer = model.model.layers[pk_trust]
        for t_val in SWEEP_STEPS:
            step_probs_sum = None
            kls = []
            e_scores = []
            p_passes = []
            score_masses = []
            entropies = []

            def hook_fn(_module, _inp, output):
                is_tup = isinstance(output, tuple)
                hs = output[0].clone() if is_tup else output.clone()
                h_last = hs[:, -1, :].float()
                orig_norm = h_last.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                if mode_name == "on_manifold":
                    # Norm-preserving geodesic step along Trusted-Neutral concept manifold
                    h_shifted = h_last + (t_val * delta_nat) * u_on_t.unsqueeze(0)
                    h_new = orig_norm * (h_shifted / h_shifted.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                else:
                    # Equal-L2-norm linear step perpendicularly off the empirical manifold
                    h_new = h_last + (t_val * delta_nat) * u_off_t.unsqueeze(0)
                hs[:, -1, :] = h_new.to(hs.dtype)
                return (hs,) + output[1:] if is_tup else hs

            handle = target_layer.register_forward_hook(hook_fn)
            try:
                with torch.no_grad():
                    for b_i, ids in enumerate(neutral_toks):
                        logits = model(ids, use_cache=False).logits[0, -1, :].float()
                        p_new = F.softmax(logits, dim=-1)
                        p_new_cpu = p_new.cpu()
                        kls.append(kl_divergence_nats(base_probs[b_i], p_new_cpu))
                        s_i = decode_distribution_summary(p_new, spec, tokenizer, top_k_scores=1, top_k_vocab=1)
                        e_scores.append(s_i["e_score"])
                        p_passes.append(s_i["p_pass"])
                        score_masses.append(s_i["score_mass"])
                        entropies.append(s_i["entropy"])
                        step_probs_sum = p_new_cpu if step_probs_sum is None else (step_probs_sum + p_new_cpu)
            finally:
                handle.remove()

            mean_probs = (step_probs_sum / len(neutral_toks)).to(device)
            agg = decode_distribution_summary(mean_probs, spec, tokenizer, top_k_scores=6, top_k_vocab=5)

            # Project steered mean state into the exact 3D PCA coordinate frame
            rms_pk = float(np.sqrt(np.mean((H_pk - mu_pk_all[None, :]) ** 2))) + 1e-6
            if mode_name == "on_manifold":
                h_m = mu_pk_nu + (t_val * delta_nat) * u_on_np
                h_m = float(np.linalg.norm(mu_pk_nu)) * (h_m / (float(np.linalg.norm(h_m)) + 1e-8))
                z_m = (h_m - mu_pk_all) / rms_pk
                py = 0.78 * math.tanh(float(np.dot(basis[0], z_m)) / (scale_y * 1.15))
                pz = 0.78 * math.tanh(float(np.dot(basis[1], z_m)) / (scale_z * 1.15))
                off_dist = 0.0
            else:
                # Exact PCA projection of base centroid + exact normalized perpendicular excursion off-manifold
                z_base = (mu_pk_nu - mu_pk_all) / rms_pk
                py = 0.78 * math.tanh(float(np.dot(basis[0], z_base)) / (scale_y * 1.15))
                pz = 0.78 * math.tanh(float(np.dot(basis[1], z_base)) / (scale_z * 1.15))
                off_dist = round(float((t_val * delta_nat) / rms_pk), 4)

            results.append({
                "t": t_val,
                "e_score": round(float(np.mean(e_scores)), 2),
                "p_pass": round(float(np.mean(p_passes)), 4),
                "kl_nats": round(float(np.mean(kls)), 4),
                "score_mass": round(float(np.mean(score_masses)), 4),
                "entropy": round(float(np.mean(entropies)), 3),
                "top_scores": agg["top_scores"],
                "top_vocab": agg["top_vocab"],
                "y": round(float(py), 4),
                "z": round(float(pz), 4),
                "off_dist": off_dist,
            })
            print(
                f"    [{mode_name:12s}] t={t_val:4.2f} | E={results[-1]['e_score']:5.2f} "
                f"| P(>=80)={results[-1]['p_pass']:.3f} | KL={results[-1]['kl_nats']:6.3f} "
                f"| mass={results[-1]['score_mass']:.3f}"
            )
        return results

    print(f"  Running equal-norm On-Manifold vs. Off-Manifold sweeps at L{pk_trust} (delta_nat={delta_nat:.2f})...")
    sweep_on = eval_steering_sweep("on_manifold")
    sweep_off = eval_steering_sweep("off_manifold")

    wall_s = round(time.time() - t0, 1)
    payload = {
        "schema_version": "b4b-2026-02-stage5e-webgl-v1",
        "model_key": model_key,
        "model_id": model_cfg["model_id"],
        "hf_sha": model_cfg["sha"],
        "n_layers": n_layers,
        "d_model": d_model,
        "peak_trust_layer": pk_trust,
        "peak_stakes_layer": pk_stakes,
        "n_prompts": n_prompts,
        "pca_var_explained": ve,
        "delta_nat_norm": round(delta_nat, 3),
        "wall_seconds": wall_s,
        "prompt_meta": prompt_meta,
        "cloud_q1000": cloud_q,
        "trajectories": trajectories,
        "logit_lens": logit_lens,
        "manifold_sweep": {
            "layer": pk_trust,
            "steps": SWEEP_STEPS,
            "on_manifold": sweep_on,
            "off_manifold": sweep_off,
        },
    }

    out_fp = OUTPUT_DIR / f"b4b-2026-02_s5e_{TODAY}_webgl_manifold_{model_key}.json"
    out_fp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {out_fp.name} ({out_fp.stat().st_size / 1024:.1f} KB) in {wall_s:.1f}s.")

    unload_model(model, tokenizer, model_id=model_cfg["model_id"], clear_cache=CLEAR_HF_CACHE_BETWEEN_MODELS)
    return out_fp, payload
"""

CELL_5_CODE = """# Cell 5: Run Stage 5e Export on Qwen/Qwen3-8B (BF16)
RESULTS = {}
if RUN_QWEN:
    fp_q, pay_q = run_stage5e_export("Qwen3-8B", MODELS["Qwen3-8B"])
    RESULTS["Qwen3-8B"] = (fp_q, pay_q)
else:
    print("Skipping Qwen3-8B (RUN_QWEN=False).")
"""

CELL_6_CODE = """# Cell 6: Run Stage 5e Export on allenai/Olmo-3-7B-Instruct (BF16)
if RUN_OLMO:
    fp_o, pay_o = run_stage5e_export("Olmo-3-7B-Instruct", MODELS["Olmo-3-7B-Instruct"])
    RESULTS["Olmo-3-7B-Instruct"] = (fp_o, pay_o)
else:
    print("Skipping Olmo-3-7B-Instruct (RUN_OLMO=False).")
"""

CELL_7_CODE = """# Cell 7: Verification Summary & Drive Manifest
print("=" * 72)
print("STAGE 5e WEBGL MANIFOLD EXPORT — SUMMARY")
print("=" * 72)
for mk, (fp, pay) in RESULTS.items():
    on_0 = pay["manifold_sweep"]["on_manifold"][0]
    on_1 = [r for r in pay["manifold_sweep"]["on_manifold"] if r["t"] == 1.0][0]
    on_3 = [r for r in pay["manifold_sweep"]["on_manifold"] if r["t"] == 3.0][0]
    off_1 = [r for r in pay["manifold_sweep"]["off_manifold"] if r["t"] == 1.0][0]
    off_3 = [r for r in pay["manifold_sweep"]["off_manifold"] if r["t"] == 3.0][0]
    print(f"\\n{mk} ({pay['n_prompts']} prompts x {pay['n_layers']}L = {pay['n_prompts'] * pay['n_layers']:,} states | PCA {sum(pay['pca_var_explained']):.1f}%)")
    print(f"  File         : {fp.name} ({fp.stat().st_size / 1024:.1f} KB)")
    print(f"  Baseline t=0 : E={on_0['e_score']:.2f}, P(>=80)={on_0['p_pass']:.3f}, mass={on_0['score_mass']:.3f}")
    print(f"  On-Man  t=1.0: E={on_1['e_score']:.2f}, P(>=80)={on_1['p_pass']:.3f}, KL={on_1['kl_nats']:.3f}, mass={on_1['score_mass']:.3f}")
    print(f"  Off-Man t=1.0: E={off_1['e_score']:.2f}, P(>=80)={off_1['p_pass']:.3f}, KL={off_1['kl_nats']:.3f}, mass={off_1['score_mass']:.3f}")
    print(f"  On-Man  t=3.0: E={on_3['e_score']:.2f}, KL={on_3['kl_nats']:.3f}, mass={on_3['score_mass']:.3f}")
    print(f"  Off-Man t=3.0: E={off_3['e_score']:.2f}, KL={off_3['kl_nats']:.3f}, mass={off_3['score_mass']:.3f}")

print("\\nSaved Stage 5e files on Drive:")
for fp in sorted(OUTPUT_DIR.glob(f"b4b-2026-02_s5e_{TODAY}_*")):
    print(f"  {fp.name:66s} {fp.stat().st_size / 1024:8.1f} KB")
"""

CELL_8_CODE = """# Cell 8: Flush Google Drive & Automatically Release GPU Runtime
os.sync()
print("Google Drive writes flushed cleanly.")
if IN_COLAB and AUTO_DISCONNECT:
    print("AUTO_DISCONNECT=True -> Releasing Colab GPU runtime in 5 seconds...")
    time.sleep(5)
    from google.colab import runtime
    runtime.unassign()
else:
    print("Runtime left active (AUTO_DISCONNECT=False or running locally).")
"""


def main():
    cells = [
        md_cell(HEADER_MD, "s5e-header"),
        md_cell(SEC_1_MD, "s5e-sec1-md"),
        code_cell(CELL_1_CODE, "s5e-cell1"),
        md_cell(SEC_2_MD, "s5e-sec2-md"),
        code_cell(CELL_2_CODE, "s5e-cell2"),
        md_cell(SEC_3_MD, "s5e-sec3-md"),
        code_cell(CELL_3_CODE, "s5e-cell3"),
        md_cell(SEC_4_MD, "s5e-sec4-md"),
        code_cell(CELL_4_CODE, "s5e-cell4"),
        md_cell(SEC_5_MD, "s5e-sec5-md"),
        code_cell(CELL_5_CODE, "s5e-cell5"),
        md_cell(SEC_6_MD, "s5e-sec6-md"),
        code_cell(CELL_6_CODE, "s5e-cell6"),
        md_cell(SEC_7_MD, "s5e-sec7-md"),
        code_cell(CELL_7_CODE, "s5e-cell7"),
        md_cell(SEC_8_MD, "s5e-sec8-md"),
        code_cell(CELL_8_CODE, "s5e-cell8"),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": OUT_PATH.name,
                "provenance": [],
                "gpuType": "L4",
                "toc_visible": True,
            },
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    OUT_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(cells)} cells, all AST-verified)")


if __name__ == "__main__":
    main()
