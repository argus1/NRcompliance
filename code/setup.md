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

## 6. AI Compliance Assistant (Placeholder)

The **AI Compliance Assistant** section in the UI is a placeholder for a RAG-limited LLM fine-tuned for neural recording standard compliance interpretation (IEEE P2794, ISO 22077-2022).

To activate it:

1. Stand up a RAG-LLM endpoint (e.g. LangChain + FAISS index over IEEE P2794 / ISO 22077-2022 source text).
2. Add a `/api/llm-query` route to `app.py` that accepts `{ "query": "...", "checklist_state": {...} }` and returns `{ "answer": "...", "citations": [...] }`.
3. Replace the disabled button in the `#section-llm` HTML section with a live `fetch('/api/llm-query', ...)` call.

---

## File Overview

```
code/
├── rsnir-compliance-tool.html   # Frontend — single-page compliance checklist UI
├── app.py                       # Flask backend — serves UI, handles submissions
├── requirements.txt             # Python dependencies
├── compliance_sessions.json     # Auto-created on first submission (local storage placeholder)
└── setup.md                     # This file
```

---

## Standards Covered

| Standard | Scope |
|---|---|
| **IEEE P2794** | Reporting Standard for In-Vivo Neural Interface Research (RSNIR) — Eiber et al., IEEE OJEMB Vol. 2, 2021 |
| **ISO 22077-2022** | Health Informatics: Medical Waveform Format (MFER) — waveform metadata, timestamps, units, provenance |
| **ISO 10993** | Biological evaluation of medical devices — referenced in materials & biocompatibility section |
