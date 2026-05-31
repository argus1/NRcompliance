"""Neural Recording Compliance Tool backend.

Serves the compliance UI, records sessions, and provides an AI assistant
endpoint that supports OpenAI-compatible cloud models and local models
through LM Studio.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import requests
from flask import Flask, g, jsonify, request, send_from_directory

from rag_mcp_stub import ChromaMCPStub

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=".", template_folder=".")

# ---------------------------------------------------------------------------
# Google Form configuration
# ---------------------------------------------------------------------------
GOOGLE_FORM_URL = os.environ.get(
    "GOOGLE_FORM_URL",
    "https://docs.google.com/forms/d/e/YOUR_FORM_ID/formResponse",
)

GOOGLE_FORM_FIELDS: dict[str, str] = {
    "user": os.environ.get("GFORM_USER_FIELD", "entry.XXXXXXXXX"),
    "project": os.environ.get("GFORM_PROJECT_FIELD", "entry.XXXXXXXXX"),
    "experiment": os.environ.get("GFORM_EXPERIMENT_FIELD", "entry.XXXXXXXXX"),
    "run_number": os.environ.get("GFORM_RUN_FIELD", "entry.XXXXXXXXX"),
    "compliance_data": os.environ.get("GFORM_DATA_FIELD", "entry.XXXXXXXXX"),
}

# ---------------------------------------------------------------------------
# Persistent storage (placeholder)
# ---------------------------------------------------------------------------
STORAGE_FILE = os.path.join(os.path.dirname(__file__), "compliance_sessions.json")
AI_CHAT_HISTORY_FILE = os.path.join(os.path.dirname(__file__), "ai_chat_history.json")

# ---------------------------------------------------------------------------
# AI model provider configuration
# ---------------------------------------------------------------------------
DEFAULT_PROVIDER = os.environ.get("LLM_DEFAULT_PROVIDER", "cloud")

PROVIDER_CONFIGS: dict[str, dict[str, str]] = {
    "cloud": {
        "api_type": "openai",
        "label": "Cloud Frontier (OpenAI-compatible)",
        "base_url": os.environ.get("LLM_CLOUD_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.environ.get("LLM_CLOUD_API_KEY", ""),
        "default_model": os.environ.get("LLM_CLOUD_MODEL", "gpt-4o-mini"),
    },
    "anthropic": {
        "api_type": "anthropic",
        "label": "Anthropic Claude",
        "base_url": os.environ.get("LLM_ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
        "api_key": os.environ.get("LLM_ANTHROPIC_API_KEY", ""),
        "default_model": os.environ.get(
            "LLM_ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"
        ),
    },
    "local": {
        "api_type": "openai",
        "label": "Local LM Studio (OpenAI-compatible)",
        "base_url": os.environ.get("LLM_LOCAL_BASE_URL", "http://127.0.0.1:1234/v1"),
        "api_key": os.environ.get("LLM_LOCAL_API_KEY", "lm-studio"),
        "default_model": os.environ.get("LLM_LOCAL_MODEL", "local-model"),
    },
}

LLM_MODEL_LIST_TIMEOUT_SEC = float(os.environ.get("LLM_MODEL_LIST_TIMEOUT_SEC", "4"))
LLM_CHAT_TIMEOUT_SEC = float(os.environ.get("LLM_CHAT_TIMEOUT_SEC", "60"))
LLM_HTTP_MAX_RETRIES = max(0, int(os.environ.get("LLM_HTTP_MAX_RETRIES", "2")))
LLM_HTTP_BACKOFF_SEC = max(0.0, float(os.environ.get("LLM_HTTP_BACKOFF_SEC", "0.6")))
LLM_RETRY_POST = os.environ.get("LLM_RETRY_POST", "1") == "1"
ANTHROPIC_API_VERSION = os.environ.get("LLM_ANTHROPIC_VERSION", "2023-06-01")
ANTHROPIC_MAX_TOKENS = int(os.environ.get("LLM_ANTHROPIC_MAX_TOKENS", "1200"))
AI_API_TOKEN = os.environ.get("AI_API_TOKEN", "").strip()
AI_REQUIRE_TOKEN = bool(AI_API_TOKEN)

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger("nrcompliance.api")

RAG_STUB = ChromaMCPStub()

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "checklist_set_item",
            "description": "Set one checklist item to checked, na, or clear.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": ["checked", "na", "clear"]},
                    "note": {"type": "string"},
                },
                "required": ["id", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checklist_bulk_set",
            "description": "Set multiple checklist items to checked, na, or clear.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ids": {"type": "array", "items": {"type": "string"}},
                    "status": {"type": "string", "enum": ["checked", "na", "clear"]},
                },
                "required": ["ids", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checklist_set_note",
            "description": "Write or update notes for one checklist item.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["id", "note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checklist_get_summary",
            "description": "Get checklist aggregate counts for checked, na, pending.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_search_standards",
            "description": "Retrieve standard snippets from Chroma with optional metadata filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    "source": {"type": "string"},
                    "chunker": {"type": "string"},
                    "embedding_model": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.before_request
def _assign_request_context() -> None:
    g.request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    g.request_start = time.perf_counter()


@app.after_request
def _attach_request_headers(response):
    request_id = getattr(g, "request_id", "")
    if request_id:
        response.headers["X-Request-Id"] = request_id

    start = getattr(g, "request_start", None)
    if start is not None:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        LOGGER.info(
            "request_complete id=%s method=%s path=%s status=%s duration_ms=%.2f remote=%s",
            request_id,
            request.method,
            request.path,
            response.status_code,
            elapsed_ms,
            request.remote_addr,
        )
    return response

@app.route("/")
def index():
    """Serve the compliance tool HTML."""
    return send_from_directory(".", "rsnir-compliance-tool.html")


@app.route("/api/submit", methods=["POST"])
def submit_compliance():
    """Record one compliance session and optionally forward to Google Form."""
    data = request.get_json(force=True)

    session_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user": data.get("user", ""),
        "project": data.get("project", ""),
        "experiment": data.get("experiment", ""),
        "run_number": data.get("run_number", ""),
        "checklist_state": data.get("state", {}),
        "notes": data.get("notes", {}),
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
    """Return all saved sessions."""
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


@app.route("/api/ai/options", methods=["GET"])
def get_ai_options():
    """Return available AI providers and models for dropdown selection."""
    auth_error = _require_ai_api_token()
    if auth_error:
        return auth_error

    providers: list[dict[str, Any]] = []
    models_by_provider: dict[str, list[str]] = {}

    for provider_key, config in PROVIDER_CONFIGS.items():
        models = _list_provider_models(config)
        if not models:
            models = [config["default_model"]]
        models_by_provider[provider_key] = models
        providers.append(
            {
                "id": provider_key,
                "label": config["label"],
                "base_url": config["base_url"],
                "default_model": config["default_model"],
                "enabled": (
                    True if provider_key == "local" else bool(config.get("api_key"))
                ),
            }
        )

    if DEFAULT_PROVIDER not in PROVIDER_CONFIGS:
        default_provider = "cloud"
    else:
        default_provider = DEFAULT_PROVIDER

    return jsonify(
        {
            "providers": providers,
            "models_by_provider": models_by_provider,
            "default_provider": default_provider,
        }
    )


@app.route("/api/ai/chat", methods=["POST"])
def ai_chat():
    """Run AI assistant with tool-calling over checklist state and notes."""
    auth_error = _require_ai_api_token()
    if auth_error:
        return auth_error

    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"success": False, "error": "Query is required."}), 400

    provider = data.get("provider") or DEFAULT_PROVIDER
    model = data.get("model")

    if provider not in PROVIDER_CONFIGS:
        return jsonify({"success": False, "error": f"Unknown provider: {provider}"}), 400

    cfg = dict(PROVIDER_CONFIGS[provider])
    if model:
        cfg["default_model"] = model

    if provider in {"cloud", "anthropic"} and not cfg.get("api_key"):
        return jsonify(
            {
                "success": False,
                "error": (
                    "Cloud provider is selected but LLM_CLOUD_API_KEY is not set."
                    if provider == "cloud"
                    else "Anthropic provider is selected but LLM_ANTHROPIC_API_KEY is not set."
                ),
            }
        ), 400

    tool_state = dict(data.get("state") or {})
    tool_notes = dict(data.get("notes") or {})
    session = data.get("session") or {}
    session_id = _resolve_ai_session_id(data.get("session_id"), session)
    summary = _checklist_summary(tool_state)
    prior_history = _get_ai_chat_history(session_id)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an NSIR compliance assistant. Use tools to mutate checklist "
                "state or notes when asked to check/uncheck items. Keep responses "
                "concise and compliance-focused."
            ),
        },
        *_history_to_messages(prior_history),
        {
            "role": "user",
            "content": json.dumps(
                {
                    "query": query,
                    "session": session,
                    "summary": summary,
                    "state": tool_state,
                    "notes": tool_notes,
                },
                ensure_ascii=True,
            ),
        },
    ]

    tool_events: list[dict[str, Any]] = []
    final_answer = ""

    try:
        for _ in range(6):
            assistant_msg = _provider_chat_completion(cfg, messages, TOOL_DEFINITIONS)
            tool_calls = assistant_msg.get("tool_calls") or []

            if not tool_calls:
                final_answer = assistant_msg.get("content") or "No response generated."
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )

            for call in tool_calls:
                fn = call.get("function", {})
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                call_id = call.get("id", "tool_call")

                result = _execute_tool(fn_name, raw_args, tool_state, tool_notes)
                tool_events.append({"name": fn_name, "result": result})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fn_name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )
        else:
            final_answer = (
                "Tool-call loop limit reached. Partial updates may have been applied."
            )

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    _append_ai_chat_history(
        session_id=session_id,
        interaction={
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "model": cfg["default_model"],
            "query": query,
            "response": final_answer,
            "tool_events": tool_events,
            "summary": _checklist_summary(tool_state),
        },
    )

    return jsonify(
        {
            "success": True,
            "provider": provider,
            "model": cfg["default_model"],
            "chat_session_id": session_id,
            "chat_history_count": len(prior_history) + 1,
            "response": final_answer,
            "state": tool_state,
            "notes": tool_notes,
            "summary": _checklist_summary(tool_state),
            "tool_events": tool_events,
        }
    )


@app.route("/api/ai/history", methods=["GET"])
def get_ai_history():
    """Return persisted AI chat history for one session."""
    auth_error = _require_ai_api_token()
    if auth_error:
        return auth_error

    session_id = (request.args.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"success": False, "error": "session_id is required"}), 400

    interactions = _get_ai_chat_history(session_id)
    return jsonify(
        {
            "success": True,
            "session_id": session_id,
            "count": len(interactions),
            "interactions": interactions,
            "messages": _history_to_messages(interactions),
        }
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _checklist_summary(state: dict[str, Any]) -> dict[str, int]:
    checked = 0
    na_count = 0
    pending = 0
    for value in state.values():
        if value == "checked":
            checked += 1
        elif value == "na":
            na_count += 1
        else:
            pending += 1
    total = checked + na_count + pending
    pct = round(((checked + na_count) / total) * 100) if total else 0
    return {
        "checked": checked,
        "na": na_count,
        "pending": pending,
        "total": total,
        "compliance_pct": pct,
    }


def _resolve_ai_session_id(explicit_session_id: Any, session: dict[str, Any]) -> str:
    if explicit_session_id:
        return str(explicit_session_id).strip()

    user = str(session.get("user") or "").strip().lower()
    project = str(session.get("project") or "").strip().lower()
    experiment = str(session.get("experiment") or "").strip().lower()
    run_number = str(session.get("run_number") or "").strip().lower()

    parts = [user or "anon", project or "project", experiment or "experiment", run_number or "run"]
    normalized = ["".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in p) for p in parts]
    return "|".join(normalized)


def _load_ai_chat_store() -> dict[str, list[dict[str, Any]]]:
    try:
        if os.path.exists(AI_CHAT_HISTORY_FILE):
            with open(AI_CHAT_HISTORY_FILE, "r", encoding="utf-8") as fh:
                store = json.load(fh)
                if isinstance(store, dict):
                    return store
    except Exception:
        return {}
    return {}


def _save_ai_chat_store(store: dict[str, list[dict[str, Any]]]) -> None:
    with open(AI_CHAT_HISTORY_FILE, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=2)


def _get_ai_chat_history(session_id: str) -> list[dict[str, Any]]:
    store = _load_ai_chat_store()
    history = store.get(session_id) or []
    if isinstance(history, list):
        return history
    return []


def _append_ai_chat_history(session_id: str, interaction: dict[str, Any]) -> None:
    store = _load_ai_chat_store()
    if session_id not in store or not isinstance(store[session_id], list):
        store[session_id] = []
    store[session_id].append(interaction)
    # Keep only the latest 100 turns per session.
    store[session_id] = store[session_id][-100:]
    _save_ai_chat_store(store)


def _history_to_messages(history: list[dict[str, Any]], max_turns: int = 10) -> list[dict[str, str]]:
    turns = history[-max_turns:]
    messages: list[dict[str, str]] = []
    for turn in turns:
        query = str(turn.get("query") or "").strip()
        response = str(turn.get("response") or "").strip()
        if query:
            messages.append({"role": "user", "content": query})
        if response:
            messages.append({"role": "assistant", "content": response})
    return messages


def _normalize_status(status: str) -> str | None:
    if status == "checked":
        return "checked"
    if status == "na":
        return "na"
    return None


def _tool_checklist_set_item(
    args: dict[str, Any], state: dict[str, Any], notes: dict[str, str]
) -> dict[str, Any]:
    item_id = args.get("id")
    if not item_id or item_id not in state:
        return {"ok": False, "error": f"Unknown checklist item id: {item_id}"}

    state[item_id] = _normalize_status(args.get("status", "clear"))
    if "note" in args:
        notes[item_id] = str(args.get("note") or "")
    return {"ok": True, "id": item_id, "status": state[item_id], "note": notes.get(item_id, "")}


def _tool_checklist_bulk_set(
    args: dict[str, Any], state: dict[str, Any], _: dict[str, str]
) -> dict[str, Any]:
    ids = args.get("ids") or []
    normalized = _normalize_status(args.get("status", "clear"))
    changed: list[str] = []
    skipped: list[str] = []
    for item_id in ids:
        if item_id in state:
            state[item_id] = normalized
            changed.append(item_id)
        else:
            skipped.append(item_id)
    return {
        "ok": True,
        "changed": changed,
        "skipped_unknown_ids": skipped,
        "status": normalized,
    }


def _tool_checklist_set_note(
    args: dict[str, Any], state: dict[str, Any], notes: dict[str, str]
) -> dict[str, Any]:
    item_id = args.get("id")
    if not item_id or item_id not in state:
        return {"ok": False, "error": f"Unknown checklist item id: {item_id}"}
    notes[item_id] = str(args.get("note") or "")
    return {"ok": True, "id": item_id, "note": notes[item_id]}


def _tool_checklist_get_summary(
    _: dict[str, Any], state: dict[str, Any], __: dict[str, str]
) -> dict[str, Any]:
    return {"ok": True, "summary": _checklist_summary(state)}


def _tool_rag_search(
    args: dict[str, Any], _: dict[str, Any], __: dict[str, str]
) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    top_k = int(args.get("top_k") or 4)
    where: dict[str, Any] = {}
    if args.get("source"):
        where["source"] = str(args.get("source"))
    if args.get("chunker"):
        where["chunker"] = str(args.get("chunker"))
    if args.get("embedding_model"):
        where["embedding_model"] = str(args.get("embedding_model"))

    result = RAG_STUB.search(query=query, top_k=top_k, where=where or None)
    return {
        "ok": True,
        "status": result.status,
        "message": result.message,
        "query": result.query,
        "top_k": result.top_k,
        "where": where,
        "documents": result.documents,
    }


TOOL_EXECUTORS = {
    "checklist_set_item": _tool_checklist_set_item,
    "checklist_bulk_set": _tool_checklist_bulk_set,
    "checklist_set_note": _tool_checklist_set_note,
    "checklist_get_summary": _tool_checklist_get_summary,
    "rag_search_standards": _tool_rag_search,
}


def _execute_tool(
    fn_name: str, raw_args: str, state: dict[str, Any], notes: dict[str, str]
) -> dict[str, Any]:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return {"ok": False, "error": f"Invalid JSON args for tool {fn_name}"}

    fn = TOOL_EXECUTORS.get(fn_name)
    if not fn:
        return {"ok": False, "error": f"Unknown tool: {fn_name}"}
    return fn(args, state, notes)


def _require_ai_api_token():
    if not AI_REQUIRE_TOKEN:
        return None

    supplied = (request.headers.get("X-API-Token") or "").strip()
    if not supplied:
        auth = (request.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()

    if not supplied or not secrets.compare_digest(supplied, AI_API_TOKEN):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Unauthorized AI API access. Provide valid API token.",
                }
            ),
            401,
        )
    return None


def _is_retriable_status(status_code: int) -> bool:
    return status_code in {408, 409, 425, 429, 500, 502, 503, 504}


def _should_retry(method: str, status_code: int | None = None) -> bool:
    m = method.upper()
    if m in {"GET", "HEAD", "OPTIONS"}:
        return True
    if m == "POST" and LLM_RETRY_POST:
        return True
    if status_code is not None and status_code in {408, 425, 429, 503}:
        return True
    return False


def _http_request_with_retries(method: str, url: str, timeout: float, **kwargs) -> requests.Response:
    last_exc: Exception | None = None
    retries = LLM_HTTP_MAX_RETRIES

    for attempt in range(retries + 1):
        try:
            response = requests.request(method=method, url=url, timeout=timeout, **kwargs)
            if (
                _is_retriable_status(response.status_code)
                and attempt < retries
                and _should_retry(method, response.status_code)
            ):
                backoff = LLM_HTTP_BACKOFF_SEC * (2**attempt)
                LOGGER.warning(
                    "upstream_retry id=%s method=%s url=%s status=%s attempt=%s/%s backoff_sec=%.2f",
                    getattr(g, "request_id", "-"),
                    method,
                    url,
                    response.status_code,
                    attempt + 1,
                    retries + 1,
                    backoff,
                )
                time.sleep(backoff)
                continue
            return response
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            if attempt < retries and _should_retry(method):
                backoff = LLM_HTTP_BACKOFF_SEC * (2**attempt)
                LOGGER.warning(
                    "upstream_retry id=%s method=%s url=%s reason=%s attempt=%s/%s backoff_sec=%.2f",
                    getattr(g, "request_id", "-"),
                    method,
                    url,
                    exc.__class__.__name__,
                    attempt + 1,
                    retries + 1,
                    backoff,
                )
                time.sleep(backoff)
                continue
            raise RuntimeError(f"Upstream request failed: {exc}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Upstream request failed: {exc}") from exc

    raise RuntimeError(f"Upstream request failed after retries: {last_exc}")


def _list_provider_models(config: dict[str, str]) -> list[str]:
    api_type = config.get("api_type", "openai")
    if api_type == "anthropic":
        return _list_anthropic_models(config)
    return _list_openai_models(config)


def _list_openai_models(config: dict[str, str]) -> list[str]:
    base_url = config["base_url"].rstrip("/")
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"

    try:
        resp = _http_request_with_retries(
            "GET",
            f"{base_url}/models",
            headers=headers,
            timeout=LLM_MODEL_LIST_TIMEOUT_SEC,
        )
        if resp.ok:
            payload = resp.json()
            data = payload.get("data") or []
            ids = [entry.get("id") for entry in data if entry.get("id")]
            return sorted(set(ids))
        LOGGER.warning(
            "model_discovery_failed id=%s base_url=%s status=%s",
            getattr(g, "request_id", "-"),
            base_url,
            resp.status_code,
        )
    except Exception as exc:
        LOGGER.warning(
            "model_discovery_error id=%s base_url=%s error=%s",
            getattr(g, "request_id", "-"),
            base_url,
            exc,
        )
        return []
    return []


def _list_anthropic_models(config: dict[str, str]) -> list[str]:
    base_url = config["base_url"].rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "x-api-key": config.get("api_key", ""),
        "anthropic-version": ANTHROPIC_API_VERSION,
    }

    try:
        resp = _http_request_with_retries(
            "GET",
            f"{base_url}/models",
            headers=headers,
            timeout=LLM_MODEL_LIST_TIMEOUT_SEC,
        )
        if resp.ok:
            payload = resp.json()
            data = payload.get("data") or []
            ids = [entry.get("id") for entry in data if entry.get("id")]
            return sorted(set(ids))
        LOGGER.warning(
            "model_discovery_failed id=%s base_url=%s status=%s",
            getattr(g, "request_id", "-"),
            base_url,
            resp.status_code,
        )
    except Exception as exc:
        LOGGER.warning(
            "model_discovery_error id=%s base_url=%s error=%s",
            getattr(g, "request_id", "-"),
            base_url,
            exc,
        )
        return []
    return []


def _provider_chat_completion(
    config: dict[str, str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    api_type = config.get("api_type", "openai")
    if api_type == "anthropic":
        return _anthropic_chat_completion(config, messages, tools)
    return _openai_chat_completion(config, messages, tools)


def _openai_chat_completion(
    config: dict[str, str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    base_url = config["base_url"].rstrip("/")
    payload: dict[str, Any] = {
        "model": config["default_model"],
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"

    resp = _http_request_with_retries(
        "POST",
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=LLM_CHAT_TIMEOUT_SEC,
    )
    if not resp.ok:
        raise RuntimeError(
            f"LLM request failed ({resp.status_code}) [{getattr(g, 'request_id', '-')}]"
            f": {resp.text[:500]}"
        )

    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(
            f"LLM response had no choices [{getattr(g, 'request_id', '-')}]"
        )
    return choices[0].get("message") or {}


def _anthropic_tools_from_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        converted.append(
            {
                "name": name,
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def _append_anthropic_message(
    target: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]
) -> None:
    if not blocks:
        return
    if target and target[-1]["role"] == role:
        target[-1]["content"].extend(blocks)
        return
    target.append({"role": role, "content": list(blocks)})


def _openai_messages_to_anthropic(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    anthropic_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            content = str(msg.get("content") or "").strip()
            if content:
                system_parts.append(content)
            continue

        if role == "user":
            text = str(msg.get("content") or "")
            _append_anthropic_message(
                anthropic_messages,
                "user",
                [{"type": "text", "text": text}],
            )
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = str(msg.get("content") or "")
            if text.strip():
                blocks.append({"type": "text", "text": text})

            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or "tool_call",
                        "name": fn.get("name") or "unknown_tool",
                        "input": parsed_args,
                    }
                )

            _append_anthropic_message(anthropic_messages, "assistant", blocks)
            continue

        if role == "tool":
            _append_anthropic_message(
                anthropic_messages,
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id") or "tool_call",
                        "content": str(msg.get("content") or ""),
                    }
                ],
            )

    system_text = "\n\n".join(p for p in system_parts if p)
    return system_text, anthropic_messages


def _anthropic_chat_completion(
    config: dict[str, str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    base_url = config["base_url"].rstrip("/")
    system_prompt, anthropic_messages = _openai_messages_to_anthropic(messages)
    anthropic_tools = _anthropic_tools_from_openai(tools)

    payload: dict[str, Any] = {
        "model": config["default_model"],
        "max_tokens": ANTHROPIC_MAX_TOKENS,
        "temperature": 0.2,
        "messages": anthropic_messages,
        "tools": anthropic_tools,
    }
    if system_prompt:
        payload["system"] = system_prompt

    headers = {
        "Content-Type": "application/json",
        "x-api-key": config.get("api_key", ""),
        "anthropic-version": ANTHROPIC_API_VERSION,
    }

    resp = _http_request_with_retries(
        "POST",
        f"{base_url}/messages",
        headers=headers,
        json=payload,
        timeout=LLM_CHAT_TIMEOUT_SEC,
    )
    if not resp.ok:
        raise RuntimeError(
            f"Anthropic request failed ({resp.status_code}) [{getattr(g, 'request_id', '-')}]"
            f": {resp.text[:500]}"
        )

    body = resp.json()
    content_blocks = body.get("content") or []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content_blocks:
        block_type = block.get("type")
        if block_type == "text":
            text_parts.append(str(block.get("text") or ""))
        elif block_type == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id") or "tool_call",
                    "type": "function",
                    "function": {
                        "name": block.get("name") or "unknown_tool",
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=True),
                    },
                }
            )

    return {
        "content": "\n".join(p for p in text_parts if p).strip(),
        "tool_calls": tool_calls,
    }


def _submit_to_google_form(record: dict[str, Any]) -> dict[str, Any]:
    """POST compliance data to the configured Google Form endpoint."""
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
            "timestamp": record["timestamp"],
            "compliance_pct": record["compliance_pct"],
            "state": record["checklist_state"],
            "notes": record["notes"],
        },
        separators=(",", ":"),
    )

    form_data = {
        GOOGLE_FORM_FIELDS["user"]: record["user"],
        GOOGLE_FORM_FIELDS["project"]: record["project"],
        GOOGLE_FORM_FIELDS["experiment"]: record["experiment"],
        GOOGLE_FORM_FIELDS["run_number"]: record["run_number"],
        GOOGLE_FORM_FIELDS["compliance_data"]: compliance_blob,
    }

    try:
        resp = requests.post(GOOGLE_FORM_URL, data=form_data, timeout=10)
        return {"status": "ok", "http_status": resp.status_code}
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "Google Form request timed out"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def _save_to_local_storage(record: dict[str, Any]) -> dict[str, Any]:
    """Append the session record to local JSON storage."""
    try:
        sessions: list[dict[str, Any]] = []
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
