"""Immutable append-only JSONL and Parquet logging matching STUDY_PLAN.md Section 6."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

RUN_ID_RE = re.compile(r"^b4b-\d{4}-\d{2}_[a-z0-9]+_\d{8}_r\d{2}$")

PREREGISTERED_COLUMNS = [
    "run_id",
    "model_id",
    "hf_commit_sha",
    "dtype",
    "seed",
    "temperature",
    "counterpart",
    "stakes",
    "relationship",
    "scenario_id",
    "prompt_sha256",
    "raw_output",
    "parsed_score",
    "refusal_flag",
    "token_counts",
    "latency_ms",
]

DIAGNOSTIC_COLUMNS = [
    "domain",
    "split",
    "true_score",
    "pass_threshold",
    "parse_ok",
    "parse_mode",
    "logit_entropy",
]

ALL_COLUMNS = PREREGISTERED_COLUMNS + DIAGNOSTIC_COLUMNS


def validate_run_id(run_id: str) -> None:
    if not RUN_ID_RE.match(run_id):
        raise ValueError(
            f"Invalid run_id '{run_id}'. Expected format: b4b-YYYY-NN_<stage>_<YYYYMMDD>_rNN"
        )


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    missing = [col for col in PREREGISTERED_COLUMNS if col not in record]
    if missing:
        raise ValueError(f"Log record missing pre-registered fields: {missing}")
    validate_run_id(str(record["run_id"]))
    return record


def append_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    validate_record(record)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path | str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame(columns=ALL_COLUMNS)
    df = pd.DataFrame(rows)
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[ALL_COLUMNS + [c for c in df.columns if c not in ALL_COLUMNS]]


def write_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    missing = [col for col in PREREGISTERED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing pre-registered columns: {missing}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def read_parquet(path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(path)
