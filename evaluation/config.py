"""Settings for GPU evaluations: prexon-evaluate and the validator's rentals.

The Evaluation section of `.env` (see `.env.example`) supplies the Lium and Vast.ai
keys, the Hugging Face token and the SSH key; miners and the owner's validator fill it in
(light validators don't need it).
"""

import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
_env = {**dotenv_values(ROOT / ".env"), **os.environ}

# .env: Evaluation section --------------------------------------------------------------
LIUM_API_KEY = _env.get("LIUM_API_KEY") or ""
LIUM_TEMPLATE_ID = _env.get("LIUM_TEMPLATE_ID") or ""
# Vast.ai key, for a validator with GPU_PROVIDER=vast (validator/config.py).
# prexon-evaluate rents on Lium.
VAST_API_KEY = _env.get("VAST_API_KEY") or ""
# Hugging Face token for every download (targets, datasets, tokenizers); read access is enough.
HF_TOKEN = _env.get("HF_TOKEN") or ""
SSH_PRIVATE_KEY = Path(_env.get("SSH_PRIVATE_KEY") or "~/.ssh/id_ed25519")
SSH_PUBLIC_KEY = Path(_env.get("SSH_PUBLIC_KEY") or "~/.ssh/id_ed25519.pub")


def hf_token() -> str:
    """The token every Hugging Face download uses; a download without it is refused."""
    if not HF_TOKEN:
        raise ValueError("Set HF_TOKEN in .env: every Hugging Face download uses it")
    return HF_TOKEN


# Values --------------------------------------------------------------------------------
LIUM_BASE_URL = "https://lium.io/api"
VAST_BASE_URL = "https://console.vast.ai/api"
# One known_hosts file per pod: a new pod on a machine:port rented before has a new host key.
SSH_KNOWN_HOSTS_DIR = ROOT / "runtime/known-hosts"
DATASET_CACHE = ROOT / "runtime/datasets"
# prexon-evaluate reports and rental records (for --cleanup-only after a crash).
EVALUATIONS_DIR = ROOT / "runtime/evaluations"
# Rental limits of a prexon-evaluate round; --session-seconds and --session-max-cost override.
SESSION_SECONDS = 14400
SESSION_MAX_COST = 100
