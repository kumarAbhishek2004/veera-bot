"""
bot.py — Vera Bot: FastAPI HTTP Server
=======================================
Implements all 5 required endpoints for the magicpin AI Challenge judge harness.

Endpoints:
  POST /v1/context   — receive context pushes (category, merchant, customer, trigger)
  POST /v1/tick      — periodic wake-up; bot decides what to send proactively
  POST /v1/reply     — receive merchant/customer reply; respond synchronously
  GET  /v1/healthz   — liveness probe
  GET  /v1/metadata  — bot identity

Run:
  uvicorn bot:app --host 0.0.0.0 --port 8080

Config via environment variables:
  LLM_PROVIDER   = gemini | openai | anthropic | deepseek | groq | openrouter
  LLM_API_KEY    = your API key
  LLM_MODEL      = (optional) specific model name
  TEAM_NAME      = your team name
  CONTACT_EMAIL  = your email
"""

import os
import time
import uuid
import logging
from datetime import datetime, timezone
from typing import Any, Optional

# Load .env file if present (before anything else reads env vars)
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("Loaded environment variables from .env file",os.getenv('LLM_API_KEY'))
except ImportError:
    pass  # python-dotenv not installed; use env vars directly

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import composer
import reply_handler

# ---------------------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("vera-bot")

app = FastAPI(title="Vera Bot", version="2.0.0")
START_TIME = time.time()

# ---------------------------------------------------------------------------
# IN-MEMORY STATE
# ---------------------------------------------------------------------------

# (scope, context_id) → {version: int, payload: dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id → {turns: list, merchant_id, trigger_id, auto_reply_count, sent_bodies}
conversations: dict[str, dict] = {}

# suppression_key → True (already sent, don't re-send)
suppressed_keys: set[str] = set()

# suppressed_merchant_ids → True (merchant opted out)
suppressed_merchants: set[str] = set()


# ---------------------------------------------------------------------------
# PYDANTIC MODELS
# ---------------------------------------------------------------------------

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str = ""
    turn_number: int = 1


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def _get_context(scope: str, context_id: str) -> dict | None:
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


def _count_contexts() -> dict:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return counts


def _resolve_merchant_and_category(merchant_id: str) -> tuple[dict | None, dict | None]:
    merchant = _get_context("merchant", merchant_id)
    if merchant is None:
        return None, None
    cat_slug = merchant.get("category_slug", "")
    category = _get_context("category", cat_slug)
    return merchant, category


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_suppressed(suppression_key: str) -> bool:
    return suppression_key in suppressed_keys


def _suppress(suppression_key: str):
    if suppression_key:
        suppressed_keys.add(suppression_key)


def _is_merchant_suppressed(merchant_id: str) -> bool:
    return merchant_id in suppressed_merchants


def _suppress_merchant(merchant_id: str):
    suppressed_merchants.add(merchant_id)


def _get_sent_bodies(conversation_id: str) -> list[str]:
    conv = conversations.get(conversation_id, {})
    return conv.get("sent_bodies", [])


def _record_sent(conversation_id: str, body: str, merchant_id: str = "", trigger_id: str = ""):
    if conversation_id not in conversations:
        conversations[conversation_id] = {
            "turns": [],
            "merchant_id": merchant_id,
            "trigger_id": trigger_id,
            "auto_reply_count": 0,
            "sent_bodies": [],
        }
    conversations[conversation_id]["sent_bodies"].append(body)


def _record_reply(conversation_id: str, role: str, msg: str):
    if conversation_id not in conversations:
        conversations[conversation_id] = {
            "turns": [],
            "merchant_id": "",
            "trigger_id": "",
            "auto_reply_count": 0,
            "sent_bodies": [],
        }
    conversations[conversation_id]["turns"].append({"from": role, "body": msg})


def _get_auto_reply_count(conversation_id: str) -> int:
    return conversations.get(conversation_id, {}).get("auto_reply_count", 0)


def _increment_auto_reply(conversation_id: str):
    if conversation_id not in conversations:
        conversations[conversation_id] = {"turns": [], "merchant_id": "", "trigger_id": "", "auto_reply_count": 0, "sent_bodies": []}
    conversations[conversation_id]["auto_reply_count"] = conversations[conversation_id].get("auto_reply_count", 0) + 1


def _reset_auto_reply(conversation_id: str):
    if conversation_id in conversations:
        conversations[conversation_id]["auto_reply_count"] = 0


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": _count_contexts()
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": os.environ.get("TEAM_NAME", "Vera Pro Bot"),
        "team_members": [os.environ.get("TEAM_MEMBER", "Devanshu Verma")],
        "model": f"{os.environ.get('LLM_PROVIDER', 'gemini')}/{os.environ.get('LLM_MODEL', 'gemini-2.0-flash')}",
        "approach": (
            "Trigger-routing composer: 16 trigger-specific prompt templates, "
            "voice enforcement per category, compulsion-lever injection, "
            "auto-reply detection, intent-transition handler, graceful exit. "
            "All 4 contexts used for every message. Atomic context versioning."
        ),
        "contact_email": os.environ.get("CONTACT_EMAIL", "devanshu2006i@gmail.com"),
        "version": "2.0.0",
        "submitted_at": _now_iso(),
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in ("category", "merchant", "customer", "trigger"):
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unknown scope: {body.scope}"}
        )

    key = (body.scope, body.context_id)
    existing = contexts.get(key)

    if existing and existing["version"] >= body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version", "current_version": existing["version"]}
        )

    contexts[key] = {"version": body.version, "payload": body.payload}
    logger.info(f"Context stored: scope={body.scope} id={body.context_id} v{body.version}")

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": _now_iso()
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []

    for trg_id in body.available_triggers:
        try:
            action = _process_trigger(trg_id, body.now)
            if action:
                actions.append(action)
        except Exception as e:
            logger.error(f"Error processing trigger {trg_id}: {e}", exc_info=True)

        # Cap at 20 actions per tick
        if len(actions) >= 20:
            break

    logger.info(f"Tick at {body.now}: {len(body.available_triggers)} triggers, {len(actions)} actions")
    return {"actions": actions}


def _process_trigger(trg_id: str, now_str: str) -> dict | None:
    """Process a single trigger and return an action dict or None."""
    trigger = _get_context("trigger", trg_id)
    if not trigger:
        return None

    merchant_id = trigger.get("merchant_id")
    customer_id = trigger.get("customer_id")

    # Suppression checks
    suppression_key = trigger.get("suppression_key", "")
    if suppression_key and _is_suppressed(suppression_key):
        logger.debug(f"Trigger {trg_id} suppressed by key {suppression_key}")
        return None

    if merchant_id and _is_merchant_suppressed(merchant_id):
        logger.debug(f"Merchant {merchant_id} suppressed (opted out)")
        return None

    # Load context
    merchant, category = _resolve_merchant_and_category(merchant_id) if merchant_id else (None, None)
    if not merchant or not category:
        logger.warning(f"Missing merchant/category for trigger {trg_id}")
        return None

    customer = _get_context("customer", customer_id) if customer_id else None

    # Compose message
    conv_id = f"conv_{merchant_id}_{trg_id}".replace(" ", "_")

    # Don't re-initiate an already-active conversation
    if conv_id in conversations:
        return None

    previous_bodies = _get_sent_bodies(conv_id)
    result = composer.compose(category, merchant, trigger, customer, previous_bodies)

    body_text = result.get("body", "")
    if not body_text:
        return None

    # Check anti-repetition
    if body_text in previous_bodies:
        logger.warning(f"Anti-repetition: same body detected for {conv_id}")
        return None

    # Determine send_as
    send_as = result.get("send_as", "vera")
    if customer_id and send_as != "merchant_on_behalf":
        send_as = "merchant_on_behalf"

    # Build template params (required for first-touch)
    name = composer._get_merchant_name(merchant)
    template_params = [name, body_text[:120], ""]

    action = {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": send_as,
        "trigger_id": trg_id,
        "template_name": f"vera_{trigger.get('kind', 'generic')}_v1",
        "template_params": template_params,
        "body": body_text,
        "cta": result.get("cta", "open_ended"),
        "suppression_key": result.get("suppression_key", suppression_key),
        "rationale": result.get("rationale", ""),
    }

    # Record the send and suppress the key
    _record_sent(conv_id, body_text, merchant_id, trg_id)
    _suppress(suppression_key)

    logger.info(f"Action composed: conv={conv_id} kind={trigger.get('kind')} send_as={send_as}")
    return action


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_id = body.merchant_id
    customer_id = body.customer_id
    msg = body.message

    # Record the incoming reply
    _record_reply(conv_id, body.from_role, msg)

    # Load contexts
    merchant, category = _resolve_merchant_and_category(merchant_id) if merchant_id else (None, None)

    if not merchant or not category:
        # Minimal fallback
        return {
            "action": "send",
            "body": "Got it! Let me pull together the best next step for you. Reply YES to continue.",
            "cta": "binary_yes_no",
            "rationale": "Missing context; minimal response."
        }

    # Find the trigger from the conversation
    conv = conversations.get(conv_id, {})
    trigger_id = conv.get("trigger_id", "")
    trigger = _get_context("trigger", trigger_id) if trigger_id else {}
    if not trigger:
        # Try to find a trigger from context
        trigger = {"kind": "unknown", "suppression_key": "", "payload": {}}

    customer = _get_context("customer", customer_id) if customer_id else None

    # Auto-reply count
    auto_reply_count = _get_auto_reply_count(conv_id)

    # Build conversation history for the handler
    history = conv.get("turns", [])

    # Delegate to reply handler
    result = reply_handler.handle_reply(
        conversation_id=conv_id,
        merchant_message=msg,
        turn_number=body.turn_number,
        conversation_history=history,
        merchant=merchant,
        category=category,
        trigger=trigger,
        customer=customer,
        auto_reply_count=auto_reply_count,
    )

    # Update auto-reply count
    if result.get("auto_reply_detected"):
        _increment_auto_reply(conv_id)
    elif not reply_handler.detect_auto_reply(msg):
        _reset_auto_reply(conv_id)

    # Handle merchant opt-out
    if result.get("action") == "end" and merchant_id:
        _suppress_merchant(merchant_id)

    # Record bot's send
    if result.get("action") == "send" and result.get("body"):
        _record_sent(conv_id, result["body"])

    # Clean up result for API response
    api_result = {
        "action": result.get("action", "send"),
        "rationale": result.get("rationale", ""),
    }
    if result.get("action") == "send":
        api_result["body"] = result.get("body", "")
        api_result["cta"] = result.get("cta", "open_ended")
    elif result.get("action") == "wait":
        api_result["wait_seconds"] = result.get("wait_seconds", 3600)
    elif result.get("action") == "end":
        # Add a polite goodbye body if not already present
        if result.get("body"):
            api_result["body"] = result["body"]

    logger.info(f"Reply handled: conv={conv_id} turn={body.turn_number} action={api_result['action']}")
    return api_result


@app.post("/v1/teardown")
async def teardown():
    """Optional endpoint: wipe all state at end of test."""
    contexts.clear()
    conversations.clear()
    suppressed_keys.clear()
    suppressed_merchants.clear()
    logger.info("State wiped via /v1/teardown")
    return {"status": "wiped"}


# ---------------------------------------------------------------------------
# ERROR HANDLERS
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "path": str(request.url)}
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
