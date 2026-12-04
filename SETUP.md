# Student-support chatbot – v3 (lean version)

Research project: *Comparative Evaluation of Open-Weight Large Language Models for AI-Powered
Student Support in Higher Education* (Wajdi Wahbi, AI4BS).

The old project (`student_support_chatbot_v2`) is kept unchanged. This folder is a separate copy.

## What is different from v2

| | v2 (pilot, 14 Nov) | v3 |
|---|---|---|
| Laptop RAM | 16 GB | 32 GB |
| Document | handbook PDF | `documents\DSSB_MSc_handbook_2024.txt` (cleaned, original page numbers) |
| Context window (num_ctx) | 8,192 | 12,288 |
| Output limit (num_predict) | 5,000 | 8,000 |
| Timeout | 900 s | 3,600 s |
| Questions | draft status | `verified`, verified 14.11.2026 (Q19 = p. 50 only, 30-50 pages) |
| Files | ~30 + docs + tests | only what the study needs |

Unchanged: the three models (`qwen3.5:4b`, `qwen3.5:9b`, `gpt-oss:20b`), prompt v1, reasoning ON
(GPT-OSS "low"), temperature 0.2, seed 42, fixed pages per question, scoring rubric.

## Files

```
app.py                 chat window (start this)
config.py              all settings
check_setup.py         checks Python packages, documents and Ollama
src\documents.py       reads the handbook into labelled pages
src\prompts.py         the one shared prompt (v1)
src\models.py          talks to Ollama, measures time
src\parsing.py         splits ANSWER / SOURCES, checks quotes
src\logger.py          saves chats to logs\
experiment\questions.csv               30 verified questions
experiment\hardware_test.py            pilot: does each model run?
experiment\run_experiment.py           the 90-response experiment
experiment\make_evaluation_workbook.py blind scoring sheet (Excel)
experiment\analyze.py                  tables and charts
```

## 1. Install (once)

Open **Command Prompt**:

```bat
cd /d "D:\AI_Research Paper\project_v3"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py --test-ollama
```

Keep the Ollama app running. Every time you open a new Command Prompt, run the first and third
line again (`cd /d ...` and `.venv\Scripts\activate`).

## 2. Chat app

```bat
streamlit run app.py
```

Sidebar: choose a model, the document and the pages (Manual), or switch "Page selection" to
Automatic (demo only). Stop with Ctrl+C.

## 3. Pilot (before the experiment)

```bat
python experiment\hardware_test.py
```

Close all other apps first. With reasoning on, the Qwen models may take a long time and may be
flagged "estimated time above 4 hours". That flag is expected. What matters: every call returns
an answer and none is cut off. Send the result file from `experiment\results\` to Claude.

## 4. Experiment (after a successful pilot)

```bat
python experiment\run_experiment.py --dry-run
python experiment\run_experiment.py
```

The dry run only checks prompt sizes. The real run can take one or more nights; if it stops,
continue with `--resume experiment\results\run_...`.

## 5. Scoring and analysis

```bat
python experiment\make_evaluation_workbook.py experiment\results\run_...
python experiment\analyze.py experiment\results\run_...
```

Score the Excel file blind (no model names), save it, then run `analyze.py`.

## For the report

- Hardware changed from 16 GB to 32 GB RAM after the proposal and pilot.
- Settings changed from the pilot (12,288 / 8,000 / 3,600 s) so the Qwen models can finish
  their reasoning; the same settings are used for all three models.
- The handbook text was cleaned from the PDF (formatting only, no words changed).
