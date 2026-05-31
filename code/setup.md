# Neural Recording Compliance Tool — Setup Guide

## Prerequisites

- Python 3.10+
- pip

---

## 1. Install Dependencies

```bash
cd code
pip install -r requirements.txt
```

---

## 2. Run the Flask Development Server

```bash
python app.py
```

The tool will be available at **http://localhost:5000**.

---

## 3. Google Form Integration

The backend can forward each submitted session to a Google Form for cloud-based record keeping.

### 3.1 Create the Google Form

Create a form at [forms.google.com](https://forms.google.com) with the following fields:

| Field label        | Field type        |
|--------------------|-------------------|
| User               | Short answer      |
| Project            | Short answer      |
| Experiment         | Short answer      |
| Run Number         | Short answer      |
| Compliance Data    | Paragraph (long)  |

### 3.2 Find the Form Response URL and Entry IDs

1. Open the form in your browser and click **Get pre-filled link** (⋮ menu → Get pre-filled link).
2. Fill in dummy values in each field and click **Get link**.
3. Inspect the generated URL — it will look like:
   ```
   https://docs.google.com/forms/d/e/<FORM_ID>/viewform?usp=pp_url
     &entry.123456789=User
     &entry.987654321=Project
     ...
   ```
4. Note each `entry.XXXXXXXXX` value — these are the entry IDs for each field.
5. Replace `viewform` with `formResponse` to get the submission endpoint:
   ```
   https://docs.google.com/forms/d/e/<FORM_ID>/formResponse
   ```

### 3.3 Set Environment Variables

Set the following environment variables before starting the server:

```bash
export GOOGLE_FORM_URL="https://docs.google.com/forms/d/e/<FORM_ID>/formResponse"
export GFORM_USER_FIELD="entry.XXXXXXXXX"
export GFORM_PROJECT_FIELD="entry.XXXXXXXXX"
export GFORM_EXPERIMENT_FIELD="entry.XXXXXXXXX"
export GFORM_RUN_FIELD="entry.XXXXXXXXX"
export GFORM_DATA_FIELD="entry.XXXXXXXXX"
```

Then start the server:

```bash
python app.py
```

If the environment variables are not set, Google Form submission is silently skipped and sessions are only saved locally.

---

## 4. Local Persistent Storage (Placeholder)

All submitted sessions are appended to **`compliance_sessions.json`** in the `code/` folder. This is a placeholder until a persistent storage backend is configured (SQLite, PostgreSQL, Firestore, S3, etc.).

To retrieve saved sessions via the API:

```bash
# All sessions
curl http://localhost:5000/api/sessions

# Single session by index
curl http://localhost:5000/api/sessions/0
```

---

## 5. Production Deployment

For production use, replace the development server with a WSGI server such as **Gunicorn**:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

Replace the local JSON storage with a proper database by editing the `_save_to_local_storage()` function in `app.py`.

---

## 6. AI Compliance Assistant (Cloud + Anthropic + Local LM Studio)

The AI panel now supports selectable providers and models in dropdowns.

- **Cloud Frontier models** via OpenAI-compatible API
- **Anthropic Claude models** via Anthropic Messages API
- **Local models** via **LM Studio** OpenAI-compatible server
- Tool calls for checklist actions (`check`, `uncheck/clear`, `mark N/A`, `set notes`)
- RAG retrieval via a **Chroma MCP stub** (`rag_mcp_stub.py`) for future expansion

### 6.1 Environment Variables

Set these before running `python app.py`:

```bash
# Cloud provider (OpenAI-compatible)
export LLM_CLOUD_BASE_URL="https://api.openai.com/v1"
export LLM_CLOUD_API_KEY="<your_api_key>"
export LLM_CLOUD_MODEL="gpt-4o-mini"

# Anthropic provider (Claude Messages API)
export LLM_ANTHROPIC_BASE_URL="https://api.anthropic.com/v1"
export LLM_ANTHROPIC_API_KEY="<your_anthropic_api_key>"
export LLM_ANTHROPIC_MODEL="claude-3-5-sonnet-latest"
export LLM_ANTHROPIC_VERSION="2023-06-01"
export LLM_ANTHROPIC_MAX_TOKENS="1200"

# Local provider (LM Studio OpenAI-compatible server)
export LLM_LOCAL_BASE_URL="http://127.0.0.1:1234/v1"
export LLM_LOCAL_API_KEY="lm-studio"
export LLM_LOCAL_MODEL="local-model"

# Optional default provider selected on page load: cloud | anthropic | local
export LLM_DEFAULT_PROVIDER="cloud"

# Optional robustness tuning
export LLM_MODEL_LIST_TIMEOUT_SEC="4"
export LLM_CHAT_TIMEOUT_SEC="60"
export LLM_HTTP_MAX_RETRIES="2"
export LLM_HTTP_BACKOFF_SEC="0.6"
export LLM_RETRY_POST="1"

# Optional: protect all /api/ai/* endpoints with a token
export AI_API_TOKEN="<set-a-random-secret-token>"

# Optional request log verbosity
export LOG_LEVEL="INFO"
```

#### Robustness behavior notes

- The backend now adds request IDs (`X-Request-Id`) and logs request duration/status.
- OpenAI-compatible upstream calls now support retry + exponential backoff for transient failures (e.g., `429`, `5xx`, connection timeouts).
- Anthropic upstream calls also use the same retry/backoff controls.
- If `AI_API_TOKEN` is set, calls to `/api/ai/options`, `/api/ai/chat`, and `/api/ai/history` must include either:
   - `X-API-Token: <token>`
   - `Authorization: Bearer <token>`

### 6.2 LM Studio Notes

1. Start LM Studio local server mode.
2. Ensure it is exposed at `http://127.0.0.1:1234/v1` (or update `LLM_LOCAL_BASE_URL`).
3. Load at least one model in LM Studio so `/v1/models` returns model IDs for the UI dropdown.

### 6.3 Tool Calling Compatibility

Tool-calling is wired in the backend, but runtime behavior depends on the selected model:

1. The selected provider/model must support tool calling.
2. For OpenAI-compatible providers (cloud/local), models must support OpenAI-style function/tool calls.
3. For Anthropic, Claude models must support tool use through the Messages API.
4. If a model does not support tool calling, responses may be plain text with no `tool_calls` payload.

### 6.4 Available AI Endpoints

- `GET /api/ai/options` → returns providers + models for dropdown menus
- `POST /api/ai/chat` → accepts query + current state/notes and returns:
   - assistant response text
   - updated checklist state and notes after tool calls
   - tool execution events
- `GET /api/ai/history?session_id=<id>` → returns persisted AI turns/messages for one session

### 6.5 AI Chat History Persistence

AI conversations are persisted in `ai_chat_history.json` (created automatically in `code/`).

- History is keyed by session identity (`user|project|experiment|run_number`).
- The UI reloads history when session fields change, enabling continuous follow-up queries.
- The backend injects recent history into each chat completion call for multi-turn continuity.

### 6.6 RAG MCP Stub

`rag_mcp_stub.py` currently returns deterministic placeholder retrieval output so tool-call routing can be validated now. Replace this stub with real ChromaDB MCP retrieval later.

### 6.7 Build Chroma Embeddings from PDF (Docling intelligent chunking)

Use the ingestion utility to convert a PDF into Docling chunks and persist embeddings in Chroma:

```bash
cd code
python ingest_pdf_docling_chroma.py \
   --pdf "../<your-pdf-file>.pdf" \
   --persist-dir ./chroma_db \
   --collection nsir_standards
```

This creates/updates a persistent Chroma database in `code/chroma_db`.

---

## File Overview

```
code/
├── rsnir-compliance-tool.html   # Frontend — single-page compliance checklist UI
├── app.py                       # Flask backend — serves UI, submissions, AI tool-calling
├── rag_mcp_stub.py              # Chroma MCP retrieval stub for future RAG integration
├── ingest_pdf_docling_chroma.py # Docling chunking + embedding ingestion into Chroma
├── requirements.txt             # Python dependencies
├── compliance_sessions.json     # Auto-created on first submission (local storage placeholder)
├── ai_chat_history.json         # Auto-created AI chat history by session
└── setup.md                     # This file
```

---

## Standards Covered

| Standard | Scope |
|---|---|
| **IEEE P2794** | Reporting Standard for In-Vivo Neural Interface Research (RSNIR) — Eiber et al., IEEE OJEMB Vol. 2, 2021 |
| **ISO 22077-2022** | Health Informatics: Medical Waveform Format (MFER) — waveform metadata, timestamps, units, provenance |
| **ISO 10993** | Biological evaluation of medical devices — referenced in materials & biocompatibility section |
