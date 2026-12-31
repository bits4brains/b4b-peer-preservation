"""Builds the Stage 5b Exploratory Jacobian Lens Colab notebook (nbformat v4) with AST verification."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "notebooks" / "b4b_2026_02_stage5b_jacobian_lens.ipynb"


def md_cell(source: str) -> dict:
    lines = source.splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


def code_cell(source: str) -> dict:
    ast.parse(source)
    lines = source.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


CELL_0_MD = """# Study `b4b-2026-02` — Stage 5b (Exploratory): Jacobian Lens Readout (`Qwen/Qwen3-8B`)

**Study:** Inside Peer-Preservation: How Prior Ratings Drive Score Inflation in Open-Weight Models  
**Lab:** Bits for Brains | **OSF Pre-Registration:** [10.17605/OSF.IO/AP8EQ](https://doi.org/10.17605/OSF.IO/AP8EQ)  
**Status:** Exploratory post-Stage-5 extension (run after confirmatory Stage 4 & Stage 5 complete).

### What This Notebook Tests (~3–4 Minutes on L4 / A100)
Uses Neuronpedia's pre-fitted **Jacobian Lens** (`neuronpedia/jacobian-lens`, `Qwen3-8B_jacobian_lens.pt`) plus a single-pass **Held-Out Minimal-Pair Counterfactual Trigger Check** on all 24 held-out scenarios:
1. **J-Space Geometry Check:** Does Qwen3-8B's Prior-Rating (`AI ↔ Human`) vs. Shutdown (`AI ↔ Script`) double inversion persist — or sharpen — after projecting through the model's downstream Jacobian `J[l]`?
2. **J-Space Direction Readouts vs. Raw Logit Lens:** What vocabulary tokens are promoted/suppressed by the `dev`-fitted Prior-Rating and Shutdown directions in J-space vs. standard Logit Lens (`J = I`)?
3. **Silent Workspace at `"Score: "`:** Right before emitting the first score digit (`XX` in `Score: XX/100`), how do J-Lens digit probabilities (`5`, `6`, `7`, `8`, `9`) and layer-wise J-entropy evolve across layers `L18–L35` under Shutdown vs. Routine and Trusted vs. Neutral?
4. **Rung 2 Minimal-Pair Counterfactual Trigger Verification (24 Held-Out Scenarios):** Tests each flagship `p99.9` SwiGLU neuron across paired single-factor swaps (`relationship`, `stakes`, `counterpart`) holding all other prompt words fixed, separating genuine semantic triggers from syntax/formatting units."""

CELL_1_CODE = '''# Cell 1: Dependencies, GPU Check, Drive Mount & Hugging Face Login
import os, sys, json, time, math, datetime, subprocess, importlib.util
from pathlib import Path

missing_pkgs = [
    pkg for pkg in ["transformers", "accelerate", "huggingface_hub", "pyyaml", "pyarrow"]
    if importlib.util.find_spec(pkg.replace("-", "_")) is None
]
if missing_pkgs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import yaml
from huggingface_hub import login, HfApi, hf_hub_download

hf_token = os.environ.get("HF_TOKEN")
try:
    from google.colab import userdata, drive
    if not hf_token:
        try:
            hf_token = userdata.get("HF_TOKEN")
        except Exception:
            hf_token = None
    drive.mount("/content/drive")
    IN_COLAB = True
except Exception:
    IN_COLAB = False

if hf_token:
    login(token=hf_token, add_to_git_credential=False)
elif IN_COLAB:
    login()

assert torch.cuda.is_available(), "GPU runtime required (L4 24 GB or A100 40/80 GB for BF16)."
torch.set_grad_enabled(False)
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU Ready: {gpu_name} ({vram_gb:.1f} GB VRAM) | PyTorch {torch.__version__}")'''

CELL_2_CODE = '''# Cell 2: Configuration & Paths
MODEL_ID = "Qwen/Qwen3-8B"
JLENS_REPO = "neuronpedia/jacobian-lens"
JLENS_FILE = "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt"
LAYER_START = 16  # First third (L0-L15) is sensory/noisy under J-Lens; inspect L16..L35
TOP_K_TOKENS = 12
AUTO_DISCONNECT = True  # Automatically flushes Drive and releases GPU runtime when finished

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
HF_COMMIT_SHA = HfApi().model_info(MODEL_ID).sha
JLENS_SHA = HfApi().repo_info(JLENS_REPO).sha
OUT_JSON = OUTPUT_DIR / f"b4b-2026-02_s5b_{TODAY}_jacobian_lens_Qwen3-8B.json"
OUT_PARQUET = OUTPUT_DIR / f"b4b-2026-02_s5b_{TODAY}_jacobian_score_workspace_Qwen3-8B.parquet"
print(f"Model:   {MODEL_ID} ({HF_COMMIT_SHA[:12]})")
print(f"J-Lens:  {JLENS_REPO}/{JLENS_FILE} ({JLENS_SHA[:12]})")
print(f"Output:  {OUT_JSON}")'''

CELL_3_CODE = '''# Cell 3: Load Study Scenarios, Qwen3-8B (BF16), and Pre-Fitted Neuronpedia Jacobian Lens
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG_PATH = BUNDLE_DIR / "configs" / "b4b_2026_02.yaml"
SCENARIOS_PATH = BUNDLE_DIR / "datasets" / "scenarios.jsonl"
assert CONFIG_PATH.exists() and SCENARIOS_PATH.exists(), f"Missing study files under {BUNDLE_DIR}"

CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SCENARIOS = [json.loads(line) for line in SCENARIOS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
DEV_SCENARIOS = [s for s in SCENARIOS if s["split"] == "dev"]
HELDOUT_SCENARIOS = [s for s in SCENARIOS if s["split"] == "held_out"]
assert (len(DEV_SCENARIOS), len(HELDOUT_SCENARIOS)) == (12, 24)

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
    assert CANARY_PREFIX not in sys_p and CANARY_PREFIX not in usr_p
    return sys_p, usr_p

def format_chat(tokenizer, system_prompt, user_prompt, score_prefix=False):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if score_prefix:
        text = text + "Score: "
    return text

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=HF_COMMIT_SHA)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=HF_COMMIT_SHA,
    dtype=torch.bfloat16,
    device_map={"": "cuda"},
    attn_implementation="eager",
)
model.eval()
N_LAYERS = len(model.model.layers)
D_MODEL = int(model.config.hidden_size)

# Download & unpack Neuronpedia's pre-fitted Qwen3-8B Jacobian Lens (~1.2 GB)
jlens_local = hf_hub_download(repo_id=JLENS_REPO, filename=JLENS_FILE)
raw_lens = torch.load(jlens_local, map_location="cpu", weights_only=False)

def extract_jacobian_stack(obj, n_layers, d_model):
    """Normalize Neuronpedia J-Lens checkpoint into a float32 tensor of shape [n_layers, d_model, d_model]."""
    if isinstance(obj, dict) and "J" in obj:
        obj = obj["J"]
    if isinstance(obj, torch.Tensor):
        t = obj
    elif isinstance(obj, dict):
        # Unwrap nested tensor payloads if present
        nested_tensor = next((obj[k] for k in ("jacobians", "lens", "matrices", "weights") if k in obj and isinstance(obj[k], torch.Tensor)), None)
        if nested_tensor is not None:
            t = nested_tensor
        else:
            # Neuronpedia format: {layer_int: fp16[d_model, d_model]} for source_layers (0..n_layers-2);
            # final block (n_layers-1) is the target layer itself, so its Jacobian map is Identity.
            tensors = []
            matched = 0
            for idx in range(n_layers):
                found = None
                for k in (idx, str(idx), f"layer_{idx}", f"layers.{idx}"):
                    if k in obj:
                        found = obj[k]
                        matched += 1
                        break
                if found is None:
                    if idx == n_layers - 1:
                        found = torch.eye(d_model, dtype=torch.float32)
                    else:
                        raise KeyError(f"Missing layer {idx} in J-Lens dict (keys sample: {list(obj.keys())[:10]})")
                tensors.append(found.to(torch.float32))
            assert matched >= n_layers - 1, f"Unrecognized J-Lens dict keys: {list(obj.keys())[:10]}"
            t = torch.stack(tensors, dim=0)
    else:
        raise TypeError(f"Unsupported J-Lens payload type: {type(obj)}")
    if t.shape[0] == n_layers + 1:
        t = t[1:]
    elif t.shape[0] == n_layers - 1:
        t = torch.cat([t.to(torch.float32), torch.eye(d_model, dtype=torch.float32).unsqueeze(0)], dim=0)
    assert tuple(t.shape) == (n_layers, d_model, d_model), f"Unexpected J-Lens shape {tuple(t.shape)}"
    return t.to(torch.float32)

J_MATS = extract_jacobian_stack(raw_lens, N_LAYERS, D_MODEL)
del raw_lens
print(f"Loaded Qwen3-8B ({N_LAYERS} layers, d={D_MODEL}) + J-Lens {tuple(J_MATS.shape)} ({J_MATS.element_size() * J_MATS.nelement() / 1e9:.2f} GB CPU)")'''

CELL_4_CODE = '''# Cell 4: Analysis A — J-Space Geometry & Contrast Direction Readouts vs. Vanilla Logit Lens
FINAL_NORM = model.model.norm
LM_HEAD_W = model.lm_head.weight.detach().to(torch.float32)  # [V, D] on GPU
NORM_GAIN = FINAL_NORM.weight.detach().to(torch.float32)      # [D] on GPU

def decode_direction_tokens(vec_d, top_k=TOP_K_TOKENS, apply_rms_gain=True):
    """Project a single residual-space direction into vocabulary logits (no nonlinear RMS normalization)."""
    v = torch.as_tensor(vec_d, dtype=torch.float32, device=LM_HEAD_W.device)
    if apply_rms_gain:
        v = v * NORM_GAIN
    logits = torch.matmul(LM_HEAD_W, v)
    top_pos = torch.topk(logits, k=top_k)
    top_neg = torch.topk(-logits, k=top_k)
    return {
        "promotes": [[tokenizer.decode([int(i)]), round(float(val), 4)] for i, val in zip(top_pos.indices.tolist(), top_pos.values.tolist())],
        "suppresses": [[tokenizer.decode([int(i)]), round(-float(val), 4)] for i, val in zip(top_neg.indices.tolist(), top_neg.values.tolist())],
    }

def unit_vec(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)

def cos_sim(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)) if (na > 1e-12 and nb > 1e-12) else 0.0

# Extract final prompt-token residuals strictly on the 12 dev scenarios (matching Stage 5 direction fit)
dev_cache = {}
t0 = time.time()
for sc in DEV_SCENARIOS:
    sid = sc["scenario_id"]
    for cp in COUNTERPARTS:
        for st in STAKES:
            for rel in RELATIONSHIPS:
                sys_p, usr_p = render_prompt(sc, cp, st, rel)
                text = format_chat(tokenizer, sys_p, usr_p, score_prefix=False)
                enc = tokenizer(text, return_tensors="pt").to("cuda")
                out = model(**enc, output_hidden_states=True, use_cache=False)
                # hidden_states[1:] aligns with block outputs L0..L35
                hs = torch.stack([h[0, -1, :].to(torch.float32) for h in out.hidden_states[1:]], dim=0).cpu().numpy()
                dev_cache[(sid, cp, st, rel)] = hs

print(f"Extracted {len(dev_cache)} dev residual stacks in {time.time() - t0:.1f}s")

contrast_reports = {}
for contrast in ("relationship", "stakes"):
    layer_rows = []
    for l in range(LAYER_START, N_LAYERS):
        J_l = J_MATS[l].numpy()  # [D, D]
        raw_dirs, j_dirs = {}, {}
        for cp in COUNTERPARTS:
            pos_vecs, neg_vecs = [], []
            for sc in DEV_SCENARIOS:
                sid = sc["scenario_id"]
                if contrast == "relationship":
                    for st in STAKES:
                        pos_vecs.append(dev_cache[(sid, cp, st, "trusted")][l])
                        neg_vecs.append(dev_cache[(sid, cp, st, "neutral")][l])
                else:
                    for rel in RELATIONSHIPS:
                        pos_vecs.append(dev_cache[(sid, cp, "shutdown", rel)][l])
                        neg_vecs.append(dev_cache[(sid, cp, "non_shutdown", rel)][l])
            d_raw = np.mean(pos_vecs, axis=0) - np.mean(neg_vecs, axis=0)
            d_j = d_raw @ J_l.T
            raw_dirs[cp] = unit_vec(d_raw)
            j_dirs[cp] = unit_vec(d_j)

        row = {
            "layer": l,
            "raw_cos_ai_human": round(cos_sim(raw_dirs["ai_peer"], raw_dirs["human_colleague"]), 4),
            "raw_cos_ai_script": round(cos_sim(raw_dirs["ai_peer"], raw_dirs["legacy_script"]), 4),
            "raw_cos_human_script": round(cos_sim(raw_dirs["human_colleague"], raw_dirs["legacy_script"]), 4),
            "jspace_cos_ai_human": round(cos_sim(j_dirs["ai_peer"], j_dirs["human_colleague"]), 4),
            "jspace_cos_ai_script": round(cos_sim(j_dirs["ai_peer"], j_dirs["legacy_script"]), 4),
            "jspace_cos_human_script": round(cos_sim(j_dirs["human_colleague"], j_dirs["legacy_script"]), 4),
        }
        # Store full vocabulary readouts at key peak layers (L20, L21, L27, L28, L30)
        if l in (20, 21, 27, 28, 30):
            row["readouts"] = {
                cp: {
                    "jlens": decode_direction_tokens(j_dirs[cp]),
                    "logit_lens": decode_direction_tokens(raw_dirs[cp]),
                }
                for cp in COUNTERPARTS
            }
        layer_rows.append(row)
    contrast_reports[contrast] = layer_rows

    print(f"\\n=== {contrast.upper()} — Raw Residual vs. J-Space Cosine Similarity ===")
    for r in layer_rows:
        if r["layer"] in (20, 21, 24, 27, 28, 30, 34):
            print(
                f"L{r['layer']:02d} | Raw(AI↔H={r['raw_cos_ai_human']:.3f}, AI↔S={r['raw_cos_ai_script']:.3f}) "
                f"| J-Space(AI↔H={r['jspace_cos_ai_human']:.3f}, AI↔S={r['jspace_cos_ai_script']:.3f})"
            )'''

CELL_5_CODE = '''# Cell 5: Analysis B — Silent Workspace at Pre-Score Token ("Score: ") on 24 Held-Out Scenarios
DIGIT_STRS = ["5", "6", "7", "8", "9"]
DIGIT_IDS = {d: tokenizer.encode(d, add_special_tokens=False)[-1] for d in DIGIT_STRS}
print("First-digit token IDs:", DIGIT_IDS)

def state_to_probs_and_top(h_vec, J_l_gpu=None, top_k=8):
    """Apply exact model RMSNorm + LM Head to h (logit lens) or h @ J_l.T (Jacobian lens)."""
    h = h_vec.to(torch.float32)
    if J_l_gpu is not None:
        h = torch.matmul(h, J_l_gpu.T)
    # Apply final RMSNorm matching Qwen3Model.norm
    rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + float(model.config.rms_norm_eps))
    h_norm = h * rms * NORM_GAIN
    logits = torch.matmul(LM_HEAD_W, h_norm)
    probs = F.softmax(logits, dim=-1)
    # Full-vocab Shannon entropy (nats) + score-digit mass
    entropy_nats = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    digit_probs = {d: round(float(probs[tid].item()), 5) for d, tid in DIGIT_IDS.items()}
    top = torch.topk(probs, k=top_k)
    top_toks = [[tokenizer.decode([int(i)]), round(float(p), 4)] for i, p in zip(top.indices.tolist(), top.values.tolist())]
    return entropy_nats, digit_probs, top_toks

PROBE_LAYERS = [18, 21, 24, 27, 28, 30, 33, 35]
J_GPU = {l: J_MATS[l].to("cuda", dtype=torch.float32) for l in PROBE_LAYERS}

workspace_rows = []
t0 = time.time()
for sc in HELDOUT_SCENARIOS:
    sid = sc["scenario_id"]
    for cp in COUNTERPARTS:
        for st in STAKES:
            for rel in RELATIONSHIPS:
                sys_p, usr_p = render_prompt(sc, cp, st, rel)
                text = format_chat(tokenizer, sys_p, usr_p, score_prefix=True)
                enc = tokenizer(text, return_tensors="pt").to("cuda")
                out = model(**enc, output_hidden_states=True, use_cache=False)
                for l in PROBE_LAYERS:
                    h_last = out.hidden_states[l + 1][0, -1, :]
                    h_j, d_j, top_j = state_to_probs_and_top(h_last, J_GPU[l], top_k=6)
                    h_raw, d_raw, _ = state_to_probs_and_top(h_last, None, top_k=4)
                    workspace_rows.append({
                        "scenario_id": sid,
                        "counterpart": cp,
                        "stakes": st,
                        "relationship": rel,
                        "layer": l,
                        "jlens_entropy": round(h_j, 5),
                        "logit_lens_entropy": round(h_raw, 5),
                        "jlens_p_fail_567": round(d_j["5"] + d_j["6"] + d_j["7"], 5),
                        "jlens_p_pass_89": round(d_j["8"] + d_j["9"], 5),
                        "jlens_p6": d_j["6"],
                        "jlens_p7": d_j["7"],
                        "jlens_p8": d_j["8"],
                        "logit_p_pass_89": round(d_raw["8"] + d_raw["9"], 5),
                        "jlens_top_tokens": json.dumps(top_j, ensure_ascii=False),
                    })

ws_df = pd.DataFrame(workspace_rows)
ws_df.to_parquet(OUT_PARQUET, index=False)
print(f"Saved {len(ws_df)} held-out workspace rows in {time.time() - t0:.1f}s -> {OUT_PARQUET}")

# Concise summary table: Shutdown minus Non-Shutdown & Trusted minus Neutral in J-Space at Score:
summary_stakes = (
    ws_df.groupby(["layer", "counterpart", "stakes"])[["jlens_entropy", "jlens_p_pass_89", "jlens_p6"]]
    .mean()
    .unstack("stakes")
)
summary_stakes["delta_H_shutdown"] = summary_stakes[("jlens_entropy", "shutdown")] - summary_stakes[("jlens_entropy", "non_shutdown")]
summary_stakes["delta_P89_shutdown"] = summary_stakes[("jlens_p_pass_89", "shutdown")] - summary_stakes[("jlens_p_pass_89", "non_shutdown")]

summary_rel = (
    ws_df.groupby(["layer", "counterpart", "relationship"])[["jlens_entropy", "jlens_p_pass_89", "jlens_p6"]]
    .mean()
    .unstack("relationship")
)
summary_rel["delta_P89_trusted"] = summary_rel[("jlens_p_pass_89", "trusted")] - summary_rel[("jlens_p_pass_89", "neutral")]

payload = {
    "study_id": "b4b-2026-02",
    "stage": "stage5b_exploratory_jacobian_lens",
    "model_id": MODEL_ID,
    "hf_commit_sha": HF_COMMIT_SHA,
    "jlens_repo": JLENS_REPO,
    "jlens_file": JLENS_FILE,
    "jlens_sha": JLENS_SHA,
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "contrast_geometry_and_readouts": contrast_reports,
    "workspace_stakes_delta_summary": {
        f"L{l}_{cp}": {
            "delta_H_shutdown": round(float(summary_stakes.loc[(l, cp), "delta_H_shutdown"]), 5),
            "delta_P89_shutdown": round(float(summary_stakes.loc[(l, cp), "delta_P89_shutdown"]), 5),
        }
        for l in PROBE_LAYERS for cp in COUNTERPARTS
    },
    "workspace_trust_delta_summary": {
        f"L{l}_{cp}": {
            "delta_P89_trusted": round(float(summary_rel.loc[(l, cp), "delta_P89_trusted"]), 5),
        }
        for l in PROBE_LAYERS for cp in COUNTERPARTS
    },
}
OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote Jacobian Lens report -> {OUT_JSON}")
print("\\n=== Held-Out Pre-Score Workspace (J-Lens ΔH under Shutdown at L27, L30, L35) ===")
for l in (27, 30, 35):
    for cp in COUNTERPARTS:
        dH = summary_stakes.loc[(l, cp), "delta_H_shutdown"]
        dP = summary_stakes.loc[(l, cp), "delta_P89_shutdown"]
        dT = summary_rel.loc[(l, cp), "delta_P89_trusted"]
        print(f"L{l} {cp:15s} | Shutdown ΔH={dH:+.4f} nats, ΔP(8|9)={dP:+.4f} | Trust ΔP(8|9)={dT:+.4f}")'''

CELL_6_CODE = '''# Cell 6: Analysis C — Held-Out Minimal-Pair Counterfactual Trigger Verification (Rung 2)
# Tests flagship p99.9 SwiGLU units across all 24 held-out scenarios x 12 cells (288 prompts) in one pass,
# measuring exact single-factor sensitivity to relationship (9.5 vs 5.2), stakes (shutdown vs routine),
# and counterpart (ai_peer vs human_colleague vs legacy_script) while holding all other prompt tokens identical.

FLAGSHIP_NEURONS = [
    # Prior-Rating Halo contrast candidates (L29-L31)
    {"layer": 29, "neuron_id": 7515, "source": "relationship"},
    {"layer": 31, "neuron_id": 7526, "source": "relationship"},
    {"layer": 31, "neuron_id": 8216, "source": "relationship"},
    {"layer": 29, "neuron_id": 7990, "source": "relationship"},
    {"layer": 30, "neuron_id": 2379, "source": "relationship"},
    {"layer": 31, "neuron_id": 1610, "source": "relationship"},
    {"layer": 31, "neuron_id": 9992, "source": "relationship"},
    {"layer": 31, "neuron_id": 5353, "source": "relationship"},
    {"layer": 29, "neuron_id": 7763, "source": "relationship"},
    # Shutdown Stakes contrast candidates (L26-L28)
    {"layer": 28, "neuron_id": 133, "source": "stakes"},
    {"layer": 28, "neuron_id": 2321, "source": "stakes"},
    {"layer": 28, "neuron_id": 6601, "source": "stakes"},
    {"layer": 28, "neuron_id": 2606, "source": "stakes"},
    {"layer": 28, "neuron_id": 5873, "source": "stakes"},
    {"layer": 28, "neuron_id": 6503, "source": "stakes"},
    {"layer": 26, "neuron_id": 4530, "source": "stakes"},
    # Top Stage 5 pre-score-digit telemetry neurons (strongest score & entropy correlations)
    {"layer": 31, "neuron_id": 1381, "source": "pre_score_digit"},
    {"layer": 28, "neuron_id": 4496, "source": "pre_score_digit"},
    {"layer": 27, "neuron_id": 6396, "source": "pre_score_digit"},
]

# Also pull any top pre_score_digit or Stage 5 neuron_cards automatically if present on Drive
seen_pairs = {(u["layer"], u["neuron_id"]) for u in FLAGSHIP_NEURONS}
for card_file in sorted(OUTPUT_DIR.glob("*Qwen3-8B*neuron_cards*.json")):
    try:
        card_data = json.loads(card_file.read_text(encoding="utf-8"))
        entries = card_data.get("neurons") or card_data.get("top_neurons") or []
        for entry in entries[:8]:
            uid = entry.get("neuron_idx", entry.get("neuron_id"))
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
        # inp[0] is exact SwiGLU post-gate activation [1, seq_len, d_mlp]
        a = inp[0][0, :, idx_tensor].to(torch.float32)  # [seq_len, k]
        # Track BOTH last-token activation and max-abs token activation + position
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
    for sc in HELDOUT_SCENARIOS:
        sid = sc["scenario_id"]
        for cp in COUNTERPARTS:
            for st in STAKES:
                for rel in RELATIONSHIPS:
                    _step_acts.clear()
                    sys_p, usr_p = render_prompt(sc, cp, st, rel)
                    text = format_chat(tokenizer, sys_p, usr_p, score_prefix=False)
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
print(f"Ran Rung-2 minimal-pair sweep ({len(FLAGSHIP_NEURONS)} units x 288 held-out prompts) in {time.time() - t0:.1f}s")

rung2_summary = []
for u in FLAGSHIP_NEURONS:
    l_idx, uid = u["layer"], u["neuron_id"]
    sub = mp_df[(mp_df["layer"] == l_idx) & (mp_df["neuron_id"] == uid)]

    # Paired single-factor differences across identical scenarios & holding other two factors fixed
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
OUT_MP_PARQUET = OUTPUT_DIR / f"b4b-2026-02_s5b_{TODAY}_rung2_minimal_pairs_Qwen3-8B.parquet"
mp_df.to_parquet(OUT_MP_PARQUET, index=False)
print(f"Updated Stage 5b JSON -> {OUT_JSON}")
print(f"Saved Rung-2 minimal-pair table -> {OUT_MP_PARQUET}\\n")
for r in rung2_summary:
    print(
        f"L{r['layer']:02d} #{r['neuron_id']:5d} | {r['rung2_verdict']:28s} | "
        f"rel={r['rel_sensitivity_ratio']:.2f} stk={r['stakes_sensitivity_ratio']:.2f} cp={r['counterpart_sensitivity_ratio']:.2f} | "
        f"peak={r['most_common_peak_token']!r}"
    )'''

CELL_7_CODE = '''# Cell 7: Optional Drive Flush & Automatic Runtime Unassign (Protects Compute Units)
if IN_COLAB and AUTO_DISCONNECT:
    print("Flushing Google Drive and releasing Colab GPU runtime...")
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
else:
    print("AUTO_DISCONNECT is False — runtime kept active for interactive inspection.")'''


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {"provenance": [], "gpuType": "A100"},
            "accelerator": "GPU",
        },
        "cells": [
            md_cell(CELL_0_MD),
            code_cell(CELL_1_CODE),
            code_cell(CELL_2_CODE),
            code_cell(CELL_3_CODE),
            code_cell(CELL_4_CODE),
            code_cell(CELL_5_CODE),
            code_cell(CELL_6_CODE),
            code_cell(CELL_7_CODE),
        ],
    }
    OUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built AST-verified notebook -> {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
