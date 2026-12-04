"""Student-support chatbot - RESEARCH PROTOTYPE (Streamlit).  Start with:  streamlit run app.py

One app, three local models (Ollama). Each model keeps its OWN conversation history, so switching
the model in the sidebar never mixes histories. All models get the same instructions and the same
document pages. By default there is NO automatic retrieval: YOU choose which pages are sent to the model,
exactly like in the controlled experiment (see experiment/questions.csv).
Optional "Automatic (demo only)" mode: the app picks the pages from your question with a simple keyword
search. It is NOT used in the controlled experiment and every log entry records which mode was used.

This is not an official Constructor University service. Answers can be wrong.
"""

import streamlit as st

import config
from src import documents as docs
from src import logger, models, parsing, prompts

st.set_page_config(page_title="Student Support Chatbot (research prototype)", page_icon="🎓", layout="wide")

AUTO_MAX_PAGES = 5      # automatic mode: at most this many pages ...
AUTO_MAX_CHARS = 9000   # ... and at most this many characters (about 2,500 tokens: fits the 8,192-token window)


# ------------------------------------------------------------------ documents
@st.cache_data(show_spinner="Reading document...")
def cached_extract(filename: str, data: bytes):
    return docs.extract_document(filename, data)


def load_all_documents(uploads):
    loaded = []
    for path in sorted(config.DOCUMENTS_DIR.glob("*")):
        if path.suffix.lower() in {".pdf", ".txt", ".md"} and path.name.lower() != "readme.txt":
            loaded.append(cached_extract(path.name, path.read_bytes()))
    for up in uploads or []:
        loaded.append(cached_extract(up.name, up.getvalue()))
    return loaded


# ------------------------------------------------------------------ session state
if "session_id" not in st.session_state:
    st.session_state.session_id = logger.new_session_id()
if "histories" not in st.session_state:
    st.session_state.histories = {key: [] for key in config.MODEL_ORDER}   # one history per model

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🎓 Student Support")
st.sidebar.warning("Research prototype - not an official Constructor University service. "
                   "Always verify important information with the university.")
model_key = st.sidebar.selectbox("AI model (local, via Ollama)", config.MODEL_ORDER,
                                 format_func=lambda k: config.MODELS[k]["label"])
spec = config.MODELS[model_key]

st.sidebar.markdown("**Official documents**")
uploads = st.sidebar.file_uploader("Add PDF / TXT files", type=["pdf", "txt", "md"], accept_multiple_files=True)
documents = load_all_documents(uploads)
for d in documents:
    for w in d.warnings:
        st.sidebar.warning(w)

selected_pages: list[docs.Page] = []
page_error = ""
auto_mode = False
if documents:
    doc_ids = [d.doc_id for d in documents]
    doc_id = st.sidebar.selectbox("Document", doc_ids)
    doc = next(d for d in documents if d.doc_id == doc_id)
    st.sidebar.caption(f"{len(doc.pages)} pages with text, ~{docs.estimate_tokens(doc.n_chars):,} tokens in total.")
    mode_label = st.sidebar.radio(
        "Page selection", ["Manual (as in the experiment)", "Automatic (demo only)"],
        help="Manual = you choose the pages, exactly like the controlled experiment. Automatic = the app picks pages "
             "from your question with a simple keyword search; it is NOT used in the experiment.")
    auto_mode = mode_label.startswith("Automatic")
    if auto_mode:
        st.sidebar.info("Pages are chosen automatically from each question (keyword search, at most "
                        f"{AUTO_MAX_PAGES} pages). Demo only - not used in the research experiment. "
                        "The pages used are shown under every answer.")
        spec_text = ""
    else:
        spec_text = st.sidebar.text_input("Pages to send to the model", value="", placeholder="e.g. 13  or  16-17, 32",
                                          help="You choose the pages (no automatic search). Page numbers are PDF page numbers.")
    try:
        selected_pages = docs.select_pages(documents, doc_id, spec_text) if spec_text.strip() else []
    except ValueError as exc:
        page_error = str(exc)
    except Exception:
        page_error = "Please write page numbers like: 13  or  16-17, 32"
    if page_error:
        st.sidebar.error(page_error)
    elif selected_pages:
        n_chars = sum(len(p.text) for p in selected_pages)
        st.sidebar.caption(f"{len(selected_pages)} page(s) selected, ~{docs.estimate_tokens(n_chars):,} tokens.")
        if n_chars > config.MAX_CONTEXT_CHARS:
            st.sidebar.error(f"Too much text for this laptop-friendly setting (limit {config.MAX_CONTEXT_CHARS:,} "
                             f"characters). Select fewer pages.")
else:
    st.sidebar.info(f"No documents yet. Put PDFs in the '{config.DOCUMENTS_DIR.name}' folder or upload them above.")

if st.sidebar.button("Check Ollama"):
    ok, info = models.list_ollama_models()
    if not ok:
        st.sidebar.error(info)
    elif spec["model_id"] in info:
        st.sidebar.success(f"Ollama is running and '{spec['model_id']}' is installed.")
    else:
        st.sidebar.warning(f"Ollama is running, but '{spec['model_id']}' is not installed. "
                           f"Run: ollama pull {spec['model_id']}")

if st.sidebar.button("🗑️ Clear this model's chat"):
    st.session_state.histories[model_key] = []
    st.rerun()

with st.sidebar.expander("Model details"):
    st.write({"model id": spec["model_id"], "type": spec["kind"], "reasoning (think)": spec["think"],
              "temperature": config.OLLAMA_TEMPERATURE, "context window": config.OLLAMA_NUM_CTX,
              "prompt version": config.PROMPT_VERSION})

# ------------------------------------------------------------------ main page
st.title("University Student-Support Chatbot")
st.caption(f"Model: **{spec['label']}** · Answers are based only on the pages you select. "
           "The first question after switching models is slower because the model must be loaded into memory.")

history = st.session_state.histories[model_key]


def render_assistant(entry):
    meta = entry.get("meta", {})
    st.markdown(entry["content"])
    if meta.get("error"):
        st.warning(meta["error"])
    checks = meta.get("source_checks", [])
    if checks:
        with st.expander(f"Sources ({len(checks)})"):
            for c in checks:
                badge = "✅ quote found on that page" if c["quote_on_cited_page"] else "⚠️ quote NOT found on that page"
                st.markdown(f"**[{c['doc']}, p. {c['page']}]** — “{c['quote']}”  \n{badge}")
    if meta:
        st.caption(f"{meta.get('model_returned') or spec['model_id']} · response time {meta.get('generation_s')} s "
                   f"(model loading {meta.get('load_s')} s; total wait {meta.get('latency_s', 0)} s) · "
                   f"pages: {meta.get('pages_note', '')}")


for entry in history:
    with st.chat_message(entry["role"]):
        if entry["role"] == "assistant":
            render_assistant(entry)
        else:
            st.markdown(entry["content"])

question = st.chat_input("Ask a question about studying here...")
if question:
    if not documents:
        st.error("Please add at least one official document first (sidebar).")
        st.stop()
    if auto_mode:
        selected_pages = docs.rank_pages(doc, question, max_pages=AUTO_MAX_PAGES,
                                         max_chars=min(config.MAX_CONTEXT_CHARS, AUTO_MAX_CHARS))
        if not selected_pages:
            st.error("No page of this document matches your question. Rephrase it, or switch to manual page selection.")
            st.stop()
    too_long = sum(len(p.text) for p in selected_pages) > config.MAX_CONTEXT_CHARS
    if not selected_pages or page_error or too_long:
        st.error("Please select valid pages in the sidebar first (e.g. 13 or 16-17).")
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)

    context = docs.format_context(selected_pages)
    system = prompts.build_system_prompt(context)
    recent = history[-2 * config.MAX_HISTORY_TURNS:]
    messages = [{"role": e["role"], "content": e["raw"] if e["role"] == "assistant" else e["content"]}
                for e in recent] + [{"role": "user", "content": question}]
    pages_note = ", ".join(f"{p.doc_id} p. {p.page}" for p in selected_pages)
    if auto_mode:
        pages_note += " (automatically selected)"

    with st.chat_message("assistant"):
        with st.spinner(f"{spec['short']} is thinking (a local model can need a few minutes)..."):
            result = models.generate(model_key, system, messages)
        checked = parsing.check_response(result.text, selected_pages)
        shown = checked["parsed"]["answer"] if result.text else ""
        entry = {"role": "assistant", "content": shown or "_(no answer received)_", "raw": result.text,
                 "meta": {"error": result.error, "source_checks": checked["source_checks"],
                          "model_returned": result.model_returned, "latency_s": result.latency_s,
                          "generation_s": result.generation_s, "load_s": result.load_s, "pages_note": pages_note}}
        render_assistant(entry)

    # A failed request is not added to the history (so it does not confuse later turns).
    if result.text:
        history.append({"role": "user", "content": question})
        history.append(entry)

    logger.log_chat({
        "session_id": st.session_state.session_id, "model_key": model_key, "model_requested": result.model_requested,
        "model_returned": result.model_returned, "model_info": result.model_info, "prompt_version": config.PROMPT_VERSION,
        "system_prompt_chars": len(system), "question": question, "answer_raw": result.text,
        "sources": checked["source_checks"], "auto_abstained": checked["auto_abstained"],
        "pages_provided": [f"{p.doc_id}:{p.page}" for p in selected_pages],
        "page_mode": "automatic" if auto_mode else "manual",
        "latency_s": result.latency_s, "load_s": result.load_s, "generation_s": result.generation_s,
        "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
        "memory": result.memory, "error": result.error, "settings": result.settings})
