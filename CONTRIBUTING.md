# Contributing to `b4b-peer-preservation`

We welcome independent replications, bug reports, additional open-weight model evaluations and interpretability extensions built on Study `b4b-2026-02`.

## Pre-Registration Integrity

- **Do not retroactively edit locked protocol text** in [`STUDY_PLAN.md`](STUDY_PLAN.md) Sections 1–6 or alter [`datasets/scenarios.jsonl`](datasets/scenarios.jsonl).
- Any methodological extension or replication variant should be documented cleanly in a separate exploratory module/notebook or logged in Section 7 (`Pre-Registration & Departures Log`).

## Pull Request Checklist

1. Install dev dependencies and run the full offline suite:
   ```bash
   make install
   make test
   ```
2. Verify zero hardcoded local machine paths (`/home/...`, `/Users/...`), zero credentials and zero PII.
3. Preserve canary hygiene (`b4b:canary:2026-02:c3f7a19e` must never enter rendered model prompts).
4. Follow Bits for Brains naming conventions (`Bits for Brains` in prose, lowercase `b4b` in study IDs, AP style without Oxford commas).
