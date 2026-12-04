# Open-Weight LLMs for AI-Powered Student Support

A local student-support chatbot and a controlled comparison of three open-weight large language models (**Qwen3.5 4B**, **Qwen3.5 9B** and **GPT-OSS 20B**) on university student-support questions. Everything runs on one consumer laptop: no cloud, no paid API.

Individual project for the course *Artificial Intelligence in Business and Society*, MSc Data Science for Society and Business, Constructor University (2026). Author: **Wajdi Wahbi**.

## Research question

> How do selected open-weight large language models differ in **accuracy**, **source-groundedness** and **response time** when answering university student-support questions?

## Key findings

- **Quality is close.** Mean accuracy was 1.80–1.92 of 2 (88–92% fully correct), and all three models correctly said "I cannot find this information" on all five unanswerable questions.
- **Speed is not.** GPT-OSS 20B needed a median of **10 s** per answer, compared with 147 s for Qwen3.5 4B and 615 s for Qwen3.5 9B (about 60 times slower).
- **Reasoning length, not model size, decides the response time.** The Qwen models wrote 25–30 times more output tokens, almost all hidden reasoning. GPT-OSS 20B, the largest model, was the fastest at its "low" reasoning setting.
- **The errors differ.** Qwen3.5 4B's failures were cut-offs (reasoning hit the output limit), GPT-OSS 20B made two confident content errors on table-based questions, and Qwen3.5 9B made no wrong statements.
- **Chat history matters.** In the interactive app, earlier turns helped Qwen3.5 4B finish an answer it otherwise failed, but anchored GPT-OSS 20B to its first answer.

## Results

90 responses (3 models × 30 questions: 25 answerable, 5 with no answer in the handbook), scored blind on a 0–2 scale.

| Measure | Qwen3.5 4B | Qwen3.5 9B | GPT-OSS 20B |
| --- | --- | --- | --- |
| Mean accuracy (0–2) | 1.80 | **1.92** | 1.80 |
| Fully correct answers | 88% | **92%** | 88% |
| Mean groundedness (0–2) | 1.84 | **2.00** | 1.84 |
| Correct "not found" (of 5) | 5 | 5 | 5 |
| Median response time | 147 s | 615 s | **10 s** |
| Mean output tokens per answer | 3,813 | 4,517 | 157 |

With 25 answerable questions per model, the differences in quality are descriptive only, not statistically significant.

![Accuracy score distribution](experiment/results/run_20261128_135438/analysis/accuracy_distribution.png)

![Response time per question](experiment/results/run_20261128_135438/analysis/response_time.png)

More tables and charts: [`experiment/results/run_20261128_135438/analysis/`](experiment/results/run_20261128_135438/analysis/)

## How it works

- **Chat app** (`app.py`, Streamlit): a student asks a question, selects handbook pages in the sidebar, and chooses one of the three models. The answer shows the cited page, a supporting quote with an automatic check that the quote is really on that page, and the response time.
- **Experiment pipeline** (`experiment/`): sends all 30 questions to each model as separate requests, then builds a blind scoring workbook and the analysis tables and charts.
- **Shared core** (`src/`): page-based document loading, one prompt for all models (`src/prompts.py`), the Ollama model call with timing and token logging, and an answer parser.
- **No RAG:** pages are selected by hand, so every model sees exactly the same text.

| Setting | Value |
| --- | --- |
| Hardware | Intel Core i7-12650H, 32 GB RAM, NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), Windows |
| Software | Python 3.14, Streamlit 1.67, Ollama 0.40 |
| Context window / output limit | 20,480 / 16,000 tokens |
| Reasoning | Qwen: on · GPT-OSS: low |
| Temperature / seed | 0.2 / 42 |

## Run it yourself

Requirements: [Ollama](https://ollama.com) and Python 3.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
ollama pull gpt-oss:20b

python check_setup.py
streamlit run app.py
```

Run the experiment and the analysis:

```
python experiment\run_experiment.py
python experiment\make_evaluation_workbook.py "experiment\results\<run folder>"
python experiment\analyze.py "experiment\results\<run folder>"
```

**Note:** the university handbook used in this study is **not included** in this repository. Add your own documents to `documents/` (PDF, or text files with `=== Page N ===` markers) or upload them in the app.

## Repository contents

| Path | Content |
| --- | --- |
| `app.py`, `config.py`, `check_setup.py` | Chat app, settings, setup check |
| `src/` | Shared code: documents, prompt, model call, parser, logger |
| `experiment/questions.csv` | The 30 test questions with categories and reference answers |
| `experiment/*.py` | Hardware pilot, experiment runner, scoring workbook, analysis |
| `experiment/results/` | Pilot results, scored workbook, analysis tables and charts |

## Limitations

30 questions, one run per question, one human scorer (reviewing AI draft scores), one laptop and one source document. Reasoning settings are comparable but not identical across model families.

## Use of AI tools

ChatGPT and Claude were used as assistants for project planning, code and writing. They were not part of the evaluation. All final scores and decisions are the author's.
