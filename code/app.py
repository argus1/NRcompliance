"""
Neural Recording Compliance Tool — Flask Backend
================================================
Serves the compliance checklist UI, accepts session submissions,
forwards data to a configured Google Form, and persists sessions
to a local JSON file (placeholder — swap for DB/cloud later).

Configuration via environment variables:
  GOOGLE_FORM_URL        Full formResponse URL of the Google Form
  GFORM_USER_FIELD       Google Form entry ID for "user"        (e.g. entry.123456789)
  GFORM_PROJECT_FIELD    Google Form entry ID for "project"
  GFORM_EXPERIMENT_FIELD Google Form entry ID for "experiment"
  GFORM_RUN_FIELD        Google Form entry ID for "run_number"
  GFORM_DATA_FIELD       Google Form entry ID for the JSON compliance blob
"""

import json
import os
from datetime import datetime, timezone

import requests
from flask import Flask, jsonify, request, send_from_directory

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=".", template_folder=".")

# ---------------------------------------------------------------------------
# Google Form configuration  (replace via env vars or edit directly)
# ---------------------------------------------------------------------------
GOOGLE_FORM_URL = os.environ.get(
    "GOOGLE_FORM_URL",
    "https://docs.google.com/forms/d/e/YOUR_FORM_ID/formResponse",
)

GOOGLE_FORM_FIELDS: dict[str, str] = {
    "user":            os.environ.get("GFORM_USER_FIELD",       "entry.XXXXXXXXX"),
    "project":         os.environ.get("GFORM_PROJECT_FIELD",    "entry.XXXXXXXXX"),
    "experiment":      os.environ.get("GFORM_EXPERIMENT_FIELD", "entry.XXXXXXXXX"),
    "run_number":      os.environ.get("GFORM_RUN_FIELD",        "entry.XXXXXXXXX"),
    "compliance_data": os.environ.get("GFORM_DATA_FIELD",       "entry.XXXXXXXXX"),
}

# ---------------------------------------------------------------------------
# Persistent storage — placeholder JSON file; swap for SQLite / Postgres etc.
# ---------------------------------------------------------------------------
STORAGE_FILE = os.path.join(os.path.dirname(__file__), "compliance_sessions.json")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the compliance tool HTML."""
    return send_from_directory(".", "rsnir-compliance-tool.html")


@app.route("/api/submit", methods=["POST"])
def submit_compliance():
    """
    Accept a JSON payload from the frontend containing:
      user, project, experiment, run_number,
      state (itemId -> 'checked' | 'na' | null),
      notes (itemId -> string),
      compliance_pct (int)
    Forwards to Google Form and saves a local copy.
    """
    data = request.get_json(force=True)

    session_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user":        data.get("user", ""),
        "project":     data.get("project", ""),
        "experiment":  data.get("experiment", ""),
        "run_number":  data.get("run_number", ""),
        "checklist_state": data.get("state", {}),
        "notes":       data.get("notes", {}),
        "compliance_pct": data.get("compliance_pct", 0),
    }

    google_result = _submit_to_google_form(session_record)
    storage_result = _save_to_local_storage(session_record)

    return jsonify(
        {
            "success": True,
            "google_form": google_result,
            "storage": storage_result,
            "message": "Compliance session recorded successfully.",
        }
    )


@app.route("/api/sessions", methods=["GET"])
def get_sessions():
    """
    Return all saved sessions.
    Placeholder endpoint — replace with proper DB query once persistent
    storage backend is determined.
    """
    try:
        if os.path.exists(STORAGE_FILE):
            with open(STORAGE_FILE, "r", encoding="utf-8") as fh:
                sessions = json.load(fh)
            return jsonify({"sessions": sessions, "count": len(sessions)})
        return jsonify({"sessions": [], "count": 0})
    except Exception as exc:
        return jsonify({"sessions": [], "count": 0, "error": str(exc)}), 500


@app.route("/api/sessions/<int:index>", methods=["GET"])
def get_session(index: int):
    """Return a single saved session by index."""
    try:
        if os.path.exists(STORAGE_FILE):
            with open(STORAGE_FILE, "r", encoding="utf-8") as fh:
                sessions = json.load(fh)
            if 0 <= index < len(sessions):
                return jsonify(sessions[index])
            return jsonify({"error": "Index out of range"}), 404
        return jsonify({"error": "No sessions found"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _submit_to_google_form(record: dict) -> dict:
    """
    POST compliance data to a Google Form response endpoint.
    Returns a dict with status information.

    Setup instructions:
      1. Create a Google Form with fields for:
         User, Project, Experiment, Run Number, Compliance Data (paragraph)
      2. Get the form's "formResponse" URL from the form's source.
      3. Identify each field's entry ID (inspect the form HTML or pre-filled URL).
      4. Set the environment variables GOOGLE_FORM_URL, GFORM_*_FIELD accordingly.
    """
    if "YOUR_FORM_ID" in GOOGLE_FORM_URL:
        return {
            "status": "not_configured",
            "message": (
                "Google Form URL not configured. "
                "Set GOOGLE_FORM_URL and GFORM_*_FIELD environment variables."
            ),
        }

    compliance_blob = json.dumps(
        {
            "timestamp":      record["timestamp"],
            "compliance_pct": record["compliance_pct"],
            "state":          record["checklist_state"],
            "notes":          record["notes"],
        },
        separators=(",", ":"),
    )

    form_data = {
        GOOGLE_FORM_FIELDS["user"]:            record["user"],
        GOOGLE_FORM_FIELDS["project"]:         record["project"],
        GOOGLE_FORM_FIELDS["experiment"]:      record["experiment"],
        GOOGLE_FORM_FIELDS["run_number"]:      record["run_number"],
        GOOGLE_FORM_FIELDS["compliance_data"]: compliance_blob,
    }

    try:
        resp = requests.post(GOOGLE_FORM_URL, data=form_data, timeout=10)
        return {"status": "ok", "http_status": resp.status_code}
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "Google Form request timed out"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def _save_to_local_storage(record: dict) -> dict:
    """
    Append the session record to a local JSON file.
    PLACEHOLDER — replace with a proper database write once the
    persistent storage backend is determined (SQLite, PostgreSQL,
    Firestore, S3, etc.).
    """
    try:
        sessions: list = []
        if os.path.exists(STORAGE_FILE):
            with open(STORAGE_FILE, "r", encoding="utf-8") as fh:
                sessions = json.load(fh)
        sessions.append(record)
        with open(STORAGE_FILE, "w", encoding="utf-8") as fh:
            json.dump(sessions, fh, indent=2)
        return {"status": "ok", "session_index": len(sessions) - 1}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug, port=port)
