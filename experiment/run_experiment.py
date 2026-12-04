"""Run the controlled experiment: every question x every model, each as an INDEPENDENT single-turn call.

30 questions x 3 local models = 90 responses.

Examples (run from the project folder, virtual environment active):
  python experiment/run_experiment.py --dry-run                      # no model is called: checks questions + prompt sizes
  python experiment/run_experiment.py --models qwen4b --limit 2      # small pilot
  python experiment/run_experiment.py                                # the full experiment (90 responses)
  python experiment/run_experiment.py --resume experiment/results/run_XXXX   # continue an interrupted run
  python experiment/run_experiment.py --mock                         # software test with a fake model (no real data)

How it works:
  * The same instructions (src/prompts.py) and the same manually selected pages (questions.csv) go to every model.
  * Models run one after the other. Before each model: it is WARMED UP (loaded into memory with the real settings)
    so that loading time is not counted as response time. After each model it is UNLOADED to free RAM.
  * Every response is appended to responses.jsonl immediately, so an interruption loses nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import documents as docs  # noqa: E402
from src import logger, models, parsing, prompts  # noqa: E402

REQUIRED_COLUMNS = ["question_id", "category", "question_type", "question", "reference_answer",
                    "reference_source", "context_doc", "context_pages"]
FATAL_MARKERS = ("is not installed", "Cannot reach Ollama")
MAX_CONSECUTIVE_ERRORS = 3


def read_questions(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in REQUIRED_COLUMNS if rows and c not in rows[0]]
    if missing:
        sys.exit(f"questions file is missing columns: {missing}")
    ids = [r["question_id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("question_id values must be unique.")
    for r in rows:
        if r["question_type"] not in ("answerable", "insufficient"):
            sys.exit(f"{r['question_id']}: question_type must be 'answerable' or 'insufficient'.")
    return rows


def ollama_version() -> str:
    try:
        with urllib.request.urlopen(config.OLLAMA_HOST.rstrip("/") + "/api/version", timeout=5) as r:
            return json.loads(r.read()).get("version", "?")
    except Exception:
        return "unavailable"


def package_versions() -> dict:
    from importlib import metadata
    out = {}
    for name in ["ollama", "pypdf", "pandas", "openpyxl", "matplotlib", "streamlit", "psutil"]:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = "not installed"
    return out


def hardware_info() -> dict:
    """Facts about this computer that influence response time (stored with the results)."""
    info = {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0]}
    try:
        import psutil
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_cores_logical"] = psutil.cpu_count()
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            info["gpu"] = out.stdout.strip()
    except Exception:
        pass
    return info


def free_ram_gb() -> float | None:
    try:
        import psutil
        return round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:
        return None


def flatten(rec: dict) -> dict:
    return {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in rec.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=config.MODEL_ORDER, default=config.MODEL_ORDER)
    ap.add_argument("--questions", type=Path, default=config.QUESTIONS_FILE)
    ap.add_argument("--docs", type=Path, default=config.DOCUMENTS_DIR)
    ap.add_argument("--limit", type=int, help="only the first N questions (pilot)")
    ap.add_argument("--dry-run", action="store_true", help="build prompts and check sizes; call no model")
    ap.add_argument("--mock", action="store_true", help="use the fake model (software test only)")
    ap.add_argument("--resume", type=Path, help="continue an existing run folder")
    ap.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR, help="where run folders are created")
    ap.add_argument("--keep-loaded", action="store_true", help="do not unload models afterwards")
    args = ap.parse_args()

    questions = read_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    documents = docs.load_folder(args.docs)
    if not documents:
        sys.exit(f"No documents found in {args.docs}.")
    for d in documents:
        for w in d.warnings:
            print("WARNING:", w)

    n_ans = sum(q["question_type"] == "answerable" for q in questions)
    print(f"{len(questions)} questions ({n_ans} answerable, {len(questions) - n_ans} insufficient-information).")
    if not args.limit and len(questions) != 30:
        print("WARNING: the approved design has 30 questions (25 answerable + 5 insufficient).")
    unverified = [q["question_id"] for q in questions if q["question_type"] == "answerable"
                  and not q.get("verified_by_researcher", "").strip()]
    if unverified:
        print(f"NOTE: {len(unverified)} answerable questions are not marked as verified yet "
              f"(column 'verified_by_researcher'). Verify them against the PDF before you SCORE.")

    # ---- fixed context per question (identical for every model)
    contexts = {}
    for q in questions:
        pages = docs.select_pages(documents, q["context_doc"], q["context_pages"])
        text = docs.format_context(pages)
        est = docs.estimate_tokens(len(text) + len(prompts.SYSTEM_TEMPLATE) + len(q["question"]))
        if est + config.OLLAMA_NUM_PREDICT > config.OLLAMA_NUM_CTX:
            sys.exit(f"{q['question_id']}: prompt (~{est} tokens) + OLLAMA_NUM_PREDICT ({config.OLLAMA_NUM_PREDICT}) "
                     f"does not fit OLLAMA_NUM_CTX={config.OLLAMA_NUM_CTX}. Use fewer pages or change the limits in .env.")
        contexts[q["question_id"]] = (pages, text)
    sizes = [docs.estimate_tokens(len(t) + len(prompts.SYSTEM_TEMPLATE)) for _, t in contexts.values()]
    print(f"Prompt size: ~{sum(sizes) // len(sizes)} tokens on average (max ~{max(sizes)}), "
          f"context window {config.OLLAMA_NUM_CTX}, max generated tokens {config.OLLAMA_NUM_PREDICT}.")
    if args.dry_run:
        print("Dry run finished - nothing was sent to any model.")
        return

    model_keys = ["mock"] if args.mock else args.models

    # ---- output folder
    run_dir = args.resume or (args.results_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}{'_MOCK' if args.mock else ''}")
    (run_dir / "contexts").mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "responses.jsonl"
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            # a response cut off by the token limit is a real outcome, not something to retry endlessly
            if not r.get("error") or r.get("finish_reason") == "length":
                done.add((r["question_id"], r["model_key"]))

    for qid, (pages, text) in contexts.items():
        (run_dir / "contexts" / f"{qid}.txt").write_text(text, encoding="utf-8")
    meta_path = run_dir / "run_metadata.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({
            "run_started": logger.now_utc(), "mock": args.mock, "prompt_version": config.PROMPT_VERSION,
            "system_prompt_template": prompts.SYSTEM_TEMPLATE, "system_prompt_sha256": docs.sha256(prompts.SYSTEM_TEMPLATE),
            "models": {m: models.get_spec(m) for m in model_keys},
            "ollama": {"host": config.OLLAMA_HOST, "version": ollama_version(), "temperature": config.OLLAMA_TEMPERATURE,
                       "seed": config.OLLAMA_SEED, "num_ctx": config.OLLAMA_NUM_CTX, "num_predict": config.OLLAMA_NUM_PREDICT,
                       "keep_alive": config.OLLAMA_KEEP_ALIVE},
            "hardware": hardware_info(), "packages": package_versions(),
            "documents": [{"doc_id": d.doc_id, "filename": d.filename, "pages_with_text": len(d.pages),
                           "sha256_of_text": docs.sha256("".join(p.text for p in d.pages))} for d in documents],
            "questions_file": str(args.questions), "n_questions": len(questions),
            "timing_note": "latency_s = wall-clock per call; generation_s = Ollama total minus model-load time "
                           "(use this one for response-time comparison); each model is warmed up first.",
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- the experiment: model by model (so each model is loaded only once)
    total = len(model_keys) * len(questions)
    count = 0
    for m in model_keys:
        spec = models.get_spec(m)
        todo = [q for q in questions if (q["question_id"], m) not in done]
        count += len(questions) - len(todo)
        if not todo:
            print(f"{spec['short']}: all questions already done, skipped")
            continue

        print(f"\n== {spec['short']}: warming up (loading the model; this can take a few minutes) ...")
        warm = models.warm_up(m)
        if warm.error:
            print(f"   Warm-up failed: {warm.error}\n   Skipping {spec['short']}; fix the problem and re-run with --resume {run_dir}")
            count += len(todo)
            continue
        print(f"   Loaded in {warm.load_s}s (total {warm.latency_s}s). Memory: {warm.memory or 'n/a'}")
        consecutive_errors = 0
        for q in todo:
            count += 1
            qid = q["question_id"]
            pages, text = contexts[qid]
            system = prompts.build_system_prompt(text)
            messages = [{"role": "user", "content": q["question"]}]      # a fresh single-turn conversation
            ram_before = free_ram_gb()
            result = models.generate(m, system, messages)
            ram_after = free_ram_gb()
            checked = parsing.check_response(result.text, pages)
            record = {
                "run_id": run_dir.name, "response_id": f"{qid}-{m}", "timestamp_utc": logger.now_utc(),
                "question_id": qid, "category": q["category"], "question_type": q["question_type"],
                "question": q["question"], "model_key": m, "model_label": spec["label"], "provider": spec["provider"],
                "model_requested": result.model_requested, "model_returned": result.model_returned,
                "model_info": result.model_info, "prompt_version": config.PROMPT_VERSION,
                "context_doc": q["context_doc"], "context_pages": q["context_pages"],
                "context_chars": len(text), "context_sha256": docs.sha256(text), "context_text": text,
                "answer_raw": result.text, "answer_text": checked["parsed"]["answer"],
                "sources_raw": checked["parsed"]["sources_raw"], "sources_checked": checked["source_checks"],
                "format_ok": checked["parsed"]["format_ok"], "auto_abstained": checked["auto_abstained"],
                "auto_all_quotes_verified": checked["auto_all_quotes_verified"], "auto_n_sources": checked["auto_n_sources"],
                "reasoning_text": result.reasoning, "thinking_chars": result.thinking_chars,
                "settings": result.settings, "finish_reason": result.finish_reason,
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "latency_s": result.latency_s, "load_s": result.load_s, "generation_s": result.generation_s,
                "prompt_eval_s": result.prompt_eval_s, "eval_s": result.eval_s, "tokens_per_s": result.tokens_per_s,
                "memory": result.memory, "free_ram_gb_before": ram_before, "free_ram_gb_after": ram_after,
                "error": result.error,
            }
            logger.append_jsonl(jsonl, record)
            status = "ERROR: " + result.error[:90] if result.error else f"ok  {result.generation_s}s generation, {result.output_tokens} tokens"
            print(f"[{count}/{total}] {spec['short']} {qid}: {status}")
            consecutive_errors = consecutive_errors + 1 if result.error else 0
            if result.error and any(mk in result.error for mk in FATAL_MARKERS):
                print(f"Stopping {spec['short']}: fix the problem above, then re-run with --resume {run_dir}")
                break
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"Stopping {spec['short']} after {MAX_CONSECUTIVE_ERRORS} errors in a row. "
                      f"Fix the cause, then re-run with --resume {run_dir}")
                break
        if not args.keep_loaded:
            models.unload(m)

    # ---- CSV copy for convenience
    records = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
    if records:
        flat = [flatten(r) for r in records]
        fieldnames = list(dict.fromkeys(k for r in flat for k in r))
        with open(run_dir / "responses.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(flat)
    latest = {}
    for r in records:
        latest[r["response_id"]] = r
    n_ok = sum(not r["error"] for r in latest.values())
    print(f"\nDone. {len(latest)} responses in {run_dir} ({n_ok} without errors/warnings, {len(latest) - n_ok} with).")
    print("Next: python experiment/make_evaluation_workbook.py", run_dir)


if __name__ == "__main__":
    main()
