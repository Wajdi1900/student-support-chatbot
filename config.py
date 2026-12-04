"""Central settings for the whole project.

Everything you might want to change lives here or in the optional .env file.
This project uses ONLY local models served by Ollama: no API keys, no paid services.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # optional overrides (see .env.example)


def _flag(name: str, default: str) -> bool | str:
    """Read an on/off setting from the environment. 'true'/'false' become booleans;
    anything else (e.g. 'low', 'medium', 'high') stays a string."""
    raw = os.getenv(name, default).strip().lower()
    if raw in ("true", "1", "yes", "on"):
        return True
    if raw in ("false", "0", "no", "off"):
        return False
    return raw


# ---------------------------------------------------------------- paths
DOCUMENTS_DIR = ROOT / "documents"          # handbook text (DSSB_MSc_handbook_2024.txt, with === Page N === markers)
LOG_DIR = ROOT / "logs"                     # chat logs (JSON lines)
EXPERIMENT_DIR = ROOT / "experiment"
QUESTIONS_FILE = EXPERIMENT_DIR / "questions.csv"
RESULTS_DIR = EXPERIMENT_DIR / "results"

# ---------------------------------------------------------------- prompt
PROMPT_VERSION = "v1"   # bump this if you ever change src/prompts.py

# ---------------------------------------------------------------- Ollama (local models)
# v3 settings (laptop upgraded to 32 GB RAM, 4 GB VRAM). Reasoning stays ON, so the output
# limit and timeout are larger than in the 14 Nov pilot (8192 / 5000 / 900). Same for ALL models.
# Largest input is Q15 (~3,000 tokens) + up to 8,000 generated tokens -> fits in 12,288.
# num_ctx must hold  prompt + generated tokens (thinking + answer), see run_experiment.py check.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "12288"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "8000"))  # max generated tokens (incl. thinking)
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_SEED = int(os.getenv("OLLAMA_SEED", "42"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")   # keep the model in memory between questions
REQUEST_TIMEOUT_S = int(os.getenv("REQUEST_TIMEOUT_S", "3600"))  # one question may take minutes on CPU

# ---------------------------------------------------------------- document context
# Rough limit for how much document text the CHAT APP sends to a model.
# The EXPERIMENT does not use this: it sends manually selected pages (questions.csv).
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))   # ~3,500 tokens
CHARS_PER_TOKEN = 3.5   # conservative estimate used for warnings

# ---------------------------------------------------------------- chat app
MAX_HISTORY_TURNS = 3   # previous question/answer pairs re-sent to the model (small = less memory)

# ---------------------------------------------------------------- the three models
# "think" switches the model's internal reasoning on. Qwen3.5 accepts on/off only;
# GPT-OSS cannot be switched off and takes a level (low / medium / high).
# These are COMPARABLE but not IDENTICAL settings - report this as a limitation.
MODELS = {
    "qwen4b": {
        "label": "Qwen3.5 4B (open-weight, Ollama)",
        "short": "Qwen3.5-4B",
        "provider": "ollama",
        "kind": "open-weight",
        "model_id": os.getenv("QWEN4B_MODEL", "qwen3.5:4b"),
        "think": _flag("QWEN_THINK", "true"),
    },
    "qwen9b": {
        "label": "Qwen3.5 9B (open-weight, Ollama)",
        "short": "Qwen3.5-9B",
        "provider": "ollama",
        "kind": "open-weight",
        "model_id": os.getenv("QWEN9B_MODEL", "qwen3.5:9b"),
        "think": _flag("QWEN_THINK", "true"),
    },
    "gptoss": {
        "label": "GPT-OSS 20B (open-weight, Ollama)",
        "short": "GPT-OSS-20B",
        "provider": "ollama",
        "kind": "open-weight",
        "model_id": os.getenv("GPTOSS_MODEL", "gpt-oss:20b"),
        "think": _flag("GPTOSS_THINK", "low"),   # lowest level: saves time and memory on this laptop
    },
}
MODEL_ORDER = ["qwen4b", "qwen9b", "gptoss"]   # small -> large; also the order models are run in

# A fake model for testing the software without any AI. It exists only when ENABLE_MOCK=1
# (the test script sets this itself) and its results are labelled MOCK.
MOCK_MODEL = {
    "label": "MOCK (software test only - not a real AI)",
    "short": "MOCK",
    "provider": "mock",
    "kind": "mock",
    "model_id": "mock-1",
}
if os.getenv("ENABLE_MOCK") == "1":
    MODELS["mock"] = MOCK_MODEL
