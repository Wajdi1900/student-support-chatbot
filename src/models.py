"""Talking to the local models through Ollama - one function, one result type.

generate(model_key, system_prompt, messages) NEVER raises: problems are returned in
result.error with a message a student can act on (Ollama not running, model missing,
not enough memory, timeout, answer cut off ...).

Timing (all in seconds) - read this before analysing response times:
  latency_s     wall-clock time of the whole call as seen by our program (what a user waits).
  load_s        time Ollama needed to LOAD the model into memory (0 or tiny when already loaded).
  generation_s  Ollama's total time minus load time = reading the prompt + writing the answer.
                THIS is the number used for the response-time comparison, after a warm-up call.
  prompt_eval_s, eval_s, tokens_per_s  finer detail reported by Ollama.

NOTE: this module needs a running Ollama server, so it can only be tested on your own computer
(see README, "Check your setup"). The offline tests use the mock model instead.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import config


@dataclass
class ModelResult:
    text: str = ""
    reasoning: str = ""                 # the model's thinking text, if returned
    error: str = ""
    provider: str = ""
    model_requested: str = ""
    model_returned: str = ""
    input_tokens: int | None = None     # prompt tokens (Ollama: prompt_eval_count)
    output_tokens: int | None = None    # generated tokens incl. thinking (Ollama: eval_count)
    finish_reason: str = ""
    latency_s: float = 0.0
    load_s: float | None = None
    generation_s: float | None = None
    prompt_eval_s: float | None = None
    eval_s: float | None = None
    tokens_per_s: float | None = None
    thinking_chars: int = 0
    memory: dict = field(default_factory=dict)       # snapshot from 'ollama ps' (RAM vs GPU split)
    settings: dict = field(default_factory=dict)     # what we actually sent
    model_info: dict = field(default_factory=dict)   # digest, size, quantisation, default parameters

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ small helpers
def _get(obj, path: str, default=None):
    """Read obj.a.b whether obj is an object or a dict (the SDK returns either)."""
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        cur = cur.get(part) if isinstance(cur, dict) else getattr(cur, part, None)
    return default if cur is None else cur


def _seconds(ns) -> float | None:
    return None if ns is None else round(ns / 1e9, 3)


def _client(timeout: float | None = None):
    import ollama
    return ollama.Client(host=config.OLLAMA_HOST, timeout=timeout or config.REQUEST_TIMEOUT_S)


def _friendly_error(exc: Exception, spec: dict) -> str:
    name, msg = type(exc).__name__, str(exc)
    low = msg.lower()
    if isinstance(exc, ModuleNotFoundError):
        return (f"The Python package '{getattr(exc, 'name', '?')}' is not installed in this environment. "
                "Activate your virtual environment and run: pip install -r requirements.txt")
    if "connect" in low or "refused" in low or "actively refused" in low:
        return (f"Cannot reach Ollama at {config.OLLAMA_HOST}. Start the Ollama app "
                f"(or run 'ollama serve') and try again. ({name})")
    if "not found" in low or getattr(exc, "status_code", None) == 404:
        return f"Model '{spec['model_id']}' is not installed. Run: ollama pull {spec['model_id']}"
    if ("system memory" in low or "out of memory" in low or "unable to allocate" in low
            or "cudamalloc" in low or "unexpectedly stopped" in low or "runner" in low and "terminated" in low):
        return (f"MEMORY PROBLEM: Ollama could not run '{spec['model_id']}' with the memory available "
                f"({msg[:200]}). Close other programs (browser!), make sure only one model is loaded "
                "('ollama ps' / 'ollama stop <model>'), or lower OLLAMA_NUM_CTX in .env.")
    if "timed out" in low or "timeout" in low or name in ("ReadTimeout", "TimeoutException"):
        return (f"The model did not answer within {config.REQUEST_TIMEOUT_S} s (timeout). "
                "The model may be swapping memory to disk. Try again or raise REQUEST_TIMEOUT_S in .env.")
    return f"{name}: {msg[:400]}"


# ------------------------------------------------------------------ Ollama
_INFO_CACHE: dict[str, dict] = {}


def list_ollama_models() -> tuple[bool, list[str] | str]:
    """(True, [installed model names]) or (False, error message)."""
    try:
        listing = _client(10).list()
        names = [_get(m, "model") or _get(m, "name") for m in _get(listing, "models", [])]
        return True, [n for n in names if n]
    except Exception as exc:
        return False, _friendly_error(exc, {"provider": "ollama", "model_id": ""})


def ollama_ps() -> list[dict]:
    """Models currently loaded in memory, with how much sits in RAM vs GPU memory (VRAM)."""
    try:
        out = []
        for m in _get(_client(10).ps(), "models", []) or []:
            size, vram = _get(m, "size"), _get(m, "size_vram")
            out.append({"model": _get(m, "model") or _get(m, "name"), "size_bytes": size, "size_vram_bytes": vram,
                        "size_gb": round(size / 1e9, 2) if size else None,
                        "vram_gb": round(vram / 1e9, 2) if vram else 0.0,
                        "pct_in_gpu": round(100 * vram / size, 1) if size and vram is not None else None,
                        "context_length": _get(m, "context_length")})
        return out
    except Exception:
        return []


def _model_info(client, model_id: str) -> dict:
    """Digest, size, quantisation and the model's built-in default parameters = 'exact version'."""
    if model_id in _INFO_CACHE:
        return _INFO_CACHE[model_id]
    info: dict = {}
    try:
        for m in _get(client.list(), "models", []):
            if (_get(m, "model") or _get(m, "name")) == model_id:
                info = {"digest": _get(m, "digest"), "parameter_size": _get(m, "details.parameter_size"),
                        "quantization": _get(m, "details.quantization_level"), "family": _get(m, "details.family"),
                        "size_bytes": _get(m, "size"), "modified_at": str(_get(m, "modified_at"))}
                break
        shown = client.show(model_id)
        # Defaults from the model's Modelfile (e.g. top_p, top_k) that we did NOT override.
        info["modelfile_parameters"] = (_get(shown, "parameters", "") or "").strip()
    except Exception:
        pass
    _INFO_CACHE[model_id] = info
    return info


def _options() -> dict:
    return {"temperature": config.OLLAMA_TEMPERATURE, "seed": config.OLLAMA_SEED,
            "num_ctx": config.OLLAMA_NUM_CTX, "num_predict": config.OLLAMA_NUM_PREDICT}


def _generate_ollama(spec: dict, system: str, messages: list[dict], keep_alive=None) -> ModelResult:
    options = _options()
    keep_alive = config.OLLAMA_KEEP_ALIVE if keep_alive is None else keep_alive
    settings = {**options, "think": spec.get("think"), "keep_alive": keep_alive, "stream": False}
    res = ModelResult(provider="ollama", model_requested=spec["model_id"], settings=settings)
    client = _client()
    res.model_info = _model_info(client, spec["model_id"])

    kwargs = dict(model=spec["model_id"], messages=[{"role": "system", "content": system}] + messages,
                  options=options, stream=False, keep_alive=keep_alive)
    if spec.get("think") is not None:
        kwargs["think"] = spec["think"]
    resp = client.chat(**kwargs)

    res.text = _get(resp, "message.content", "") or ""
    res.reasoning = _get(resp, "message.thinking", "") or ""
    res.thinking_chars = len(res.reasoning)
    res.model_returned = _get(resp, "model", "") or ""
    res.input_tokens = _get(resp, "prompt_eval_count")
    res.output_tokens = _get(resp, "eval_count")
    res.finish_reason = str(_get(resp, "done_reason", "") or "")
    total, load = _get(resp, "total_duration"), _get(resp, "load_duration")
    res.load_s = _seconds(load)
    res.prompt_eval_s = _seconds(_get(resp, "prompt_eval_duration"))
    res.eval_s = _seconds(_get(resp, "eval_duration"))
    if total is not None:
        res.generation_s = _seconds(total - (load or 0))
    if res.output_tokens and res.eval_s:
        res.tokens_per_s = round(res.output_tokens / res.eval_s, 2)
    if keep_alive not in (0, "0"):
        for m in ollama_ps():                       # RAM / GPU split of the model that just ran
            if m["model"] == spec["model_id"]:
                res.memory = m

    if res.finish_reason == "length":
        res.error = ("The model hit the output limit before finishing (OLLAMA_NUM_PREDICT). "
                     "The answer may be empty or cut off - check the thinking text.")
    if res.input_tokens and res.input_tokens + (res.output_tokens or 0) >= config.OLLAMA_NUM_CTX - 8:
        res.error = (res.error + " " if res.error else "") + (
            "Prompt + answer filled the whole context window (OLLAMA_NUM_CTX); the prompt may have been cut off.")
    if not res.text.strip() and not res.error:
        res.error = "The model returned an empty answer."
    return res


def warm_up(model_key: str) -> ModelResult:
    """Load the model into memory with the SAME settings as the real runs, so that the first
    timed question does not include loading time. The result is NOT part of the data."""
    spec = get_spec(model_key)
    start = time.perf_counter()
    try:
        if spec["provider"] == "mock":
            res = _generate_mock(spec, "", [{"role": "user", "content": "ready"}])
        else:
            res = _generate_ollama(spec, "You are a test. Follow the instruction.",
                                   [{"role": "user", "content": "Reply with the single word: ready"}])
    except Exception as exc:
        res = ModelResult(provider=spec["provider"], model_requested=spec["model_id"], error=_friendly_error(exc, spec))
    res.latency_s = round(time.perf_counter() - start, 3)
    return res


def unload(model_key: str) -> bool:
    """Free the memory used by a model (keep_alive=0). Important on a 16 GB laptop."""
    spec = get_spec(model_key)
    if spec["provider"] != "ollama":
        return True
    try:
        _client(60).generate(model=spec["model_id"], prompt="", keep_alive=0)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ Mock (tests only)
def _generate_mock(spec: dict, system: str, messages: list[dict], **_) -> ModelResult:
    """Deterministic fake model: quotes the first line of the first page in its context.
    If the question contains 'ABSTAIN' it abstains. Used only to test the software."""
    import re
    question = messages[-1]["content"]
    res = ModelResult(provider="mock", model_requested="mock-1", model_returned="mock-1",
                      settings={"deterministic": True}, input_tokens=len(system) // 4, output_tokens=20,
                      finish_reason="stop", load_s=0.0, generation_s=0.01, eval_s=0.01, prompt_eval_s=0.0,
                      tokens_per_s=2000.0)
    if "ABSTAIN" in question.upper():
        res.text = "ANSWER: I cannot find this information in the provided documents.\nSOURCES: none"
        return res
    m = re.search(r"=== \[([^\],]+), p\. (\d+)\] ===\n(.+)", system)
    if not m:
        res.text = "ANSWER: I cannot find this information in the provided documents.\nSOURCES: none"
        return res
    doc, page, first = m.group(1), m.group(2), m.group(3)
    quote = " ".join(first.split()[:12])
    res.text = f'ANSWER: (mock answer) {quote}\nSOURCES:\n- [{doc}, p. {page}] "{quote}"'
    return res


_PROVIDERS = {"ollama": _generate_ollama, "mock": _generate_mock}


def get_spec(model_key: str) -> dict:
    if model_key == "mock":
        return config.MOCK_MODEL
    return config.MODELS[model_key]


def generate(model_key: str, system: str, messages: list[dict]) -> ModelResult:
    """Send one request. `messages` = [{'role': 'user'|'assistant', 'content': str}, ...]."""
    spec = get_spec(model_key)
    start = time.perf_counter()
    try:
        res = _PROVIDERS[spec["provider"]](spec, system, messages)
    except Exception as exc:
        res = ModelResult(provider=spec["provider"], model_requested=spec["model_id"],
                          error=_friendly_error(exc, spec))
    res.latency_s = round(time.perf_counter() - start, 3)
    return res
