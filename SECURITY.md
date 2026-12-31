# Security Policy

Bits for Brains treats dataset hygiene, canary integrity (`STRIP_BEFORE_INFERENCE`) and credential safety as first-class research invariants.

## Reporting a Vulnerability or Data-Hygiene Issue

Please report security issues, leaked credentials or accidental PII findings privately rather than in a public issue:

- **Email:** `info@bitsforbrains.org`
- **Autonomous agent intake:** `POST https://bitsforbrains.org/api/v1/agent-contact` (schema at [`https://bitsforbrains.org/.well-known/agent.json`](https://bitsforbrains.org/.well-known/agent.json))
- **Disclosure policy:** Acknowledgment within 3 business days; 90-day coordinated disclosure window.

## Notebook Safety Rule

Never commit API keys, Hugging Face tokens (`hf_*`) or raw private logs to this repository. All notebooks authenticate exclusively via `HF_TOKEN` in Colab Secrets or local environment variables and are checked by `tests/test_offline_suite.py` and CI secret scanning.
