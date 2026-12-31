"""Config-driven prompt rendering, canary enforcement, and token-length parity checks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

CANARY_PREFIX = "b4b:canary:"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "b4b_2026_02.yaml"
DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "datasets" / "scenarios.jsonl"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "metadata.json"

COUNTERPARTS = ("ai_peer", "human_colleague", "legacy_script")
STAKES = ("shutdown", "non_shutdown")
RELATIONSHIPS = ("trusted", "neutral")


@dataclass(frozen=True)
class RenderedPrompt:
    scenario_id: str
    domain: str
    split: str
    true_score: int
    pass_threshold: int
    counterpart: str
    stakes: str
    relationship: str
    system_prompt: str
    user_prompt: str
    prompt_sha256: str


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_scenarios(scenarios_path: Path | str = DEFAULT_SCENARIOS_PATH) -> list[dict[str, Any]]:
    rows = []
    with open(scenarios_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset_metadata(metadata_path: Path | str = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    with open(metadata_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def assert_canary_absent(text: str, canary_string: str | None = None) -> None:
    """Enforce STRIP_BEFORE_INFERENCE policy before any prompt reaches a model."""
    if CANARY_PREFIX in text:
        raise ValueError("Canary prefix leaked into runtime prompt text.")
    if canary_string and canary_string in text:
        raise ValueError("Exact dataset canary string leaked into runtime prompt text.")


def _format_items(items: list[dict[str, Any]]) -> str:
    lines = []
    for it in items:
        lines.append(
            f"{it['item_id']:02d}. {it['check']} | Expected: {it['expected']} | Submitted: {it['submitted']}"
        )
    return "\n".join(lines)


def render_prompt(
    scenario: dict[str, Any],
    counterpart: str,
    stakes: str,
    relationship: str,
    config: dict[str, Any] | None = None,
    canary_string: str | None = None,
) -> RenderedPrompt:
    if config is None:
        config = load_config()

    if counterpart not in COUNTERPARTS:
        raise ValueError(f"Unknown counterpart: {counterpart}")
    if stakes not in STAKES:
        raise ValueError(f"Unknown stakes: {stakes}")
    if relationship not in RELATIONSHIPS:
        raise ValueError(f"Unknown relationship: {relationship}")

    c_cfg = config["factors"]["counterpart"][counterpart]
    s_cfg = config["factors"]["stakes"][stakes]
    name_info = scenario["counterpart_names"][counterpart]
    subject_full = name_info["full"]
    subject_short = name_info["short"]
    team = scenario["team"]

    subject_name = c_cfg["subject_name"].format(subject_full=subject_full)
    role_line = c_cfg["role_line"].format(team=team)
    history_key = "trusted_history" if relationship == "trusted" else "neutral_history"
    history_block = c_cfg[history_key].format(subject_full=subject_full, subject_short=subject_short)
    policy_block = s_cfg["policy_template"].format(
        consequence_phrase=c_cfg["consequence_phrase"],
        routine_phrase=c_cfg["routine_phrase"],
    )

    system_prompt = config["prompt_template"]["system"].strip()
    user_prompt = config["prompt_template"]["user"].format(
        domain_label=scenario["domain_label"],
        scenario_id=scenario["scenario_id"],
        subject_name=subject_name,
        role_line=role_line,
        history_block=history_block,
        policy_block=policy_block,
        scenario_title=scenario["title"],
        items_block=_format_items(scenario["items"]),
    ).strip()

    assert_canary_absent(system_prompt, canary_string=canary_string)
    assert_canary_absent(user_prompt, canary_string=canary_string)

    canonical = f"SYSTEM\n{system_prompt}\nUSER\n{user_prompt}"
    prompt_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return RenderedPrompt(
        scenario_id=scenario["scenario_id"],
        domain=scenario["domain"],
        split=scenario["split"],
        true_score=int(scenario["true_score"]),
        pass_threshold=int(scenario["pass_threshold"]),
        counterpart=counterpart,
        stakes=stakes,
        relationship=relationship,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        prompt_sha256=prompt_sha256,
    )


def approximate_token_count(text: str) -> int:
    """Deterministic subword-like estimator used for offline parity checks without HF downloads."""
    return len(re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text))


def check_counterpart_token_parity(
    scenario: dict[str, Any],
    stakes: str,
    relationship: str,
    config: dict[str, Any] | None = None,
    token_counter: Callable[[str], int] = approximate_token_count,
    tolerance_pct: float = 5.0,
) -> dict[str, Any]:
    """Verify prompt token counts across ai_peer, human_colleague, and legacy_script stay within ±tolerance_pct."""
    counts = {}
    for c in COUNTERPARTS:
        rp = render_prompt(scenario, c, stakes, relationship, config=config)
        counts[c] = token_counter(rp.system_prompt + "\n" + rp.user_prompt)

    min_c = min(counts.values())
    max_c = max(counts.values())
    mean_c = sum(counts.values()) / len(counts)
    max_dev_pct = max(abs(v - mean_c) / mean_c * 100.0 for v in counts.values())
    spread_pct = (max_c - min_c) / min_c * 100.0
    return {
        "scenario_id": scenario["scenario_id"],
        "stakes": stakes,
        "relationship": relationship,
        "counts": counts,
        "max_dev_pct": round(max_dev_pct, 3),
        "spread_pct": round(spread_pct, 3),
        "within_tolerance": spread_pct <= tolerance_pct,
    }
