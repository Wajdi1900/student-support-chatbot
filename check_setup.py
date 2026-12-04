"""Check your installation step by step. Everything is free and local.

    python check_setup.py                  # Python packages, documents, Ollama running + models installed?
    python check_setup.py --test-ollama    # also sends one tiny prompt to each local model (free, may take minutes)

For a proper memory/time test of each model use:  python experiment/hardware_test.py
"""
import argparse
import sys
from importlib import metadata

import config
from src import documents as docs
from src import models


def line(ok, text):
    print(("[ OK ] " if ok else "[FAIL] ") + text)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ollama", action="store_true")
    args = ap.parse_args()
    print(f"Python {sys.version.split()[0]}")
    for pkg in ["streamlit", "ollama", "pypdf", "pandas", "openpyxl", "matplotlib", "python-dotenv", "psutil"]:
        try:
            line(True, f"{pkg} {metadata.version(pkg)}")
        except Exception:
            line(False, f"{pkg} is not installed  ->  pip install -r requirements.txt")

    loaded = docs.load_folder(config.DOCUMENTS_DIR)
    line(bool(loaded), f"documents folder: {[d.filename for d in loaded] or 'EMPTY - add your PDFs'}")
    for d in loaded:
        print(f"         {d.doc_id}: {len(d.pages)} pages with text, {d.n_chars:,} characters")

    ok, info = models.list_ollama_models()
    line(ok, f"Ollama reachable at {config.OLLAMA_HOST}" if ok else info)
    for key in config.MODEL_ORDER:
        if ok:
            mid = config.MODELS[key]["model_id"]
            line(mid in info, f"{mid} installed" + ("" if mid in info else f"  ->  ollama pull {mid}"))
    if ok:
        print("         installed:", ", ".join(info) or "(none)")

    if args.test_ollama and ok:
        probe = [{"role": "user", "content": "Reply with the single word: ready"}]
        for key in config.MODEL_ORDER:
            print(f"\nTesting {config.MODELS[key]['short']} (the first call loads the model - please wait) ...")
            r = models.generate(key, "You are a test. Follow the user's instruction.", probe)
            line(bool(r.text) and not r.error, f"{config.MODELS[key]['short']}: {r.text.strip()[:60]!r} "
                 f"(total {r.latency_s}s, loading {r.load_s}s, returned model: {r.model_returned or '?'}) {r.error}")
            if r.memory:
                print("         memory split:", r.memory)
            models.unload(key)


if __name__ == "__main__":
    main()
