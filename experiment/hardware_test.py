"""Stage 2/4: does each local model run RELIABLY on this laptop? Measures time and memory.

    python experiment/hardware_test.py                     # all three models, 3 timed questions each
    python experiment/hardware_test.py --models gptoss     # only GPT-OSS 20B (the largest model)
    python experiment/hardware_test.py --models gptoss --repeats 5

What it does for each model (one model at a time; the previous one is unloaded first):
  1. checks the model is installed;
  2. warms the model up (loading time is measured separately);
  3. sends REAL study questions (the ones with the longest document context) as timed calls;
  4. while each call runs, samples free RAM, page-file/swap use and GPU memory once per second;
  5. asks Ollama how the model is split between GPU memory and normal RAM ('ollama ps');
  6. prints a verdict using the criteria below and saves everything to experiment/results/hardware_test_*.json.

Pass criteria (decided BEFORE measuring; they are pragmatic thresholds, not scientific constants):
  * every timed call finishes without error and returns a non-empty answer;
  * no call is cut off by the token limit;
  * free RAM never drops below 0.75 GB during a call;
  * the median generation time x 30 questions is below 4 hours (otherwise the experiment is impractical).
If a model fails, DO NOT change the research design on your own: send the JSON file to your assistant/supervisor.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import documents as docs  # noqa: E402
from src import models, prompts  # noqa: E402

MIN_FREE_RAM_GB = 0.75
MAX_EXPERIMENT_HOURS = 4.0
N_QUESTIONS = 30


class ResourceSampler(threading.Thread):
    """Samples free RAM, swap used and GPU memory once per second while a model call runs."""

    def __init__(self, interval: float = 1.0):
        super().__init__(daemon=True)
        self.interval, self._stop_evt = interval, threading.Event()
        self.free_ram, self.swap_used, self.gpu_used = [], [], []

    @staticmethod
    def _gpu_used_mb():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5)
            return float(out.stdout.strip().splitlines()[0]) if out.returncode == 0 else None
        except Exception:
            return None

    def run(self):
        try:
            import psutil
        except Exception:
            psutil = None
        while not self._stop_evt.is_set():
            if psutil:
                self.free_ram.append(psutil.virtual_memory().available / 1e9)
                self.swap_used.append(psutil.swap_memory().used / 1e9)
            g = self._gpu_used_mb()
            if g is not None:
                self.gpu_used.append(g)
            self._stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self._stop_evt.set()
        self.join(timeout=5)
        return {"min_free_ram_gb": round(min(self.free_ram), 2) if self.free_ram else None,
                "max_swap_used_gb": round(max(self.swap_used), 2) if self.swap_used else None,
                "max_gpu_used_mb": round(max(self.gpu_used)) if self.gpu_used else None}


def pick_questions(documents, n: int) -> list[tuple[str, str, str]]:
    """(question_id, question, context) for the n questions with the longest context; synthetic fallback."""
    try:
        import csv
        rows = list(csv.DictReader(open(config.QUESTIONS_FILE, newline="", encoding="utf-8-sig")))
        items = []
        for r in rows:
            pages = docs.select_pages(documents, r["context_doc"], r["context_pages"])
            text = docs.format_context(pages)
            items.append((len(text), r["question_id"], r["question"], text))
        items.sort(reverse=True)
        return [(qid, q, t) for _, qid, q, t in items[:n]]
    except Exception as exc:
        print(f"NOTE: could not use the real questions ({exc}); using a synthetic test prompt instead.")
        filler = "=== [test, p. 1] ===\n" + ("The programme has rules about modules and examinations. " * 120)
        return [(f"SYNTH{i}", "What do the rules say about examinations?", filler) for i in range(1, n + 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=config.MODEL_ORDER, default=config.MODEL_ORDER)
    ap.add_argument("--repeats", type=int, default=3, help="number of timed questions per model")
    args = ap.parse_args()

    ok, installed = models.list_ollama_models()
    if not ok:
        sys.exit(installed)
    loaded_now = models.ollama_ps()
    if loaded_now:
        print("NOTE: these models are already loaded and use memory:", [m["model"] for m in loaded_now])
        print("      Unloading them first ('ollama stop <name>' does the same by hand).")
        for m in loaded_now:
            for k, s in config.MODELS.items():
                if s["model_id"] == m["model"]:
                    models.unload(k)

    documents = docs.load_folder(config.DOCUMENTS_DIR)
    questions = pick_questions(documents, args.repeats)
    report = {"started": datetime.now().isoformat(timespec="seconds"),
              "settings": {"num_ctx": config.OLLAMA_NUM_CTX, "num_predict": config.OLLAMA_NUM_PREDICT,
                           "temperature": config.OLLAMA_TEMPERATURE, "seed": config.OLLAMA_SEED},
              "criteria": {"min_free_ram_gb": MIN_FREE_RAM_GB, "max_experiment_hours": MAX_EXPERIMENT_HOURS},
              "models": {}}
    try:
        import psutil
        report["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        report["free_ram_gb_at_start"] = round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:
        print("NOTE: psutil is not installed, so free RAM cannot be measured (pip install psutil).")

    for key in args.models:
        spec = config.MODELS[key]
        print(f"\n=== {spec['short']} ({spec['model_id']}) ===")
        if spec["model_id"] not in installed:
            print(f"NOT INSTALLED -> ollama pull {spec['model_id']}")
            report["models"][key] = {"verdict": "NOT INSTALLED"}
            continue
        sampler = ResourceSampler()
        sampler.start()
        warm = models.warm_up(key)
        warm_res = sampler.stop()
        entry = {"warm_up": {"error": warm.error, "load_s": warm.load_s, "total_s": warm.latency_s, **warm_res,
                             "memory_split": warm.memory}, "calls": []}
        print(f"warm-up: load {warm.load_s}s, total {warm.latency_s}s, memory split {warm.memory or 'n/a'}"
              + (f"  ERROR: {warm.error}" if warm.error else ""))
        problems = []
        if warm.error:
            problems.append(f"warm-up failed: {warm.error}")
        else:
            for qid, question, context in questions:
                sampler = ResourceSampler()
                sampler.start()
                res = models.generate(key, prompts.build_system_prompt(context), [{"role": "user", "content": question}])
                usage = sampler.stop()
                call = {"question_id": qid, "latency_s": res.latency_s, "generation_s": res.generation_s,
                        "load_s": res.load_s, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                        "tokens_per_s": res.tokens_per_s, "finish_reason": res.finish_reason, "error": res.error,
                        "answer_chars": len(res.text), "thinking_chars": res.thinking_chars, **usage}
                entry["calls"].append(call)
                print(f"  {qid}: {res.generation_s}s generation | {res.output_tokens} tokens | {res.tokens_per_s} tok/s | "
                      f"min free RAM {usage['min_free_ram_gb']} GB | swap {usage['max_swap_used_gb']} GB"
                      + (f" | ERROR: {res.error[:100]}" if res.error else ""))
            calls = entry["calls"]
            if any(c["error"] for c in calls):
                problems.append("at least one call returned an error or was cut off")
            low = [c["min_free_ram_gb"] for c in calls if c["min_free_ram_gb"] is not None]
            if low and min(low) < MIN_FREE_RAM_GB:
                problems.append(f"free RAM dropped to {min(low)} GB (< {MIN_FREE_RAM_GB} GB)")
            times = [c["generation_s"] for c in calls if c["generation_s"]]
            if times:
                med = statistics.median(times)
                est_h = med * N_QUESTIONS / 3600
                entry["median_generation_s"] = round(med, 1)
                entry["estimated_hours_for_30_questions"] = round(est_h, 2)
                print(f"  median generation time {med:.1f}s  ->  about {est_h:.1f} h for {N_QUESTIONS} questions")
                if est_h > MAX_EXPERIMENT_HOURS:
                    problems.append(f"estimated {est_h:.1f} h for 30 questions (> {MAX_EXPERIMENT_HOURS} h)")
            if not calls:
                problems.append("no timed call was made")
        entry["problems"] = problems
        entry["verdict"] = "PASS" if not problems else "PROBLEMS FOUND"
        report["models"][key] = entry
        print(f"  VERDICT: {entry['verdict']}" + ("" if not problems else " - " + "; ".join(problems)))
        models.unload(key)

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"hardware_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}\nSend this file (it contains no personal data) if any model reports problems.")


if __name__ == "__main__":
    main()
