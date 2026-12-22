"""
bot.py — Vera Bot: FastAPI HTTP Server
=======================================
Implements all required endpoints for the magicpin AI Challenge judge harness.

Endpoints:
  POST /v1/context   — receive context pushes (category, merchant, customer, trigger)
  POST /v1/tick      — periodic wake-up; composes proactive actions in parallel
  POST /v1/reply     — receive merchant/customer reply; respond synchronously
  GET  /v1/healthz   — liveness probe
  GET  /v1/metadata  — bot identity
  POST /v1/teardown  — wipe in-memory state
"""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import composer
import reply_handler

# ---------------------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("vera-bot")

app = FastAPI(title="Vera Bot", version="2.1.0")
START_TIME = time.time()

# ---------------------------------------------------------------------------
# IN-MEMORY STATE
# ---------------------------------------------------------------------------

contexts: dict[tuple[str, str], dict] = {}
conversations: dict[str, dict] = {}
suppressed_keys: set[str] = set()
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


def _record_sent(
    conversation_id: str,
    body: str,
    merchant_id: str = "",
    trigger_id: str = "",
    customer_id: str | None = None,
):
    if conversation_id not in conversations:
        conversations[conversation_id] = {
            "turns": [],
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": trigger_id,
            "auto_reply_count": 0,
            "sent_bodies": [],
        }
    conversations[conversation_id]["sent_bodies"].append(body)
    conversations[conversation_id]["turns"].append({"from": "vera", "body": body})


def _record_reply(conversation_id: str, role: str, msg: str):
    if conversation_id not in conversations:
        conversations[conversation_id] = {
            "turns": [],
            "merchant_id": "",
            "customer_id": None,
            "trigger_id": "",
            "auto_reply_count": 0,
            "sent_bodies": [],
        }
    conversations[conversation_id]["turns"].append({"from": role, "body": msg})


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": _count_contexts(),
    }


@app.get("/v1/metadata")
async def metadata():
    provider = os.environ.get("LLM_PROVIDER", "gemini")
    model = os.environ.get("LLM_MODEL") or composer.DEFAULT_MODELS.get(provider, "gemini-3-flash-preview")
    groq_key, groq_models = composer._get_groq_fallback_config()
    fb_label = f" + fallback groq/{groq_models[0]}" if groq_key and groq_models else ""
    return {
        "team_name": os.environ.get("TEAM_NAME", "Vera Pro Bot"),
        "team_members": [os.environ.get("TEAM_MEMBER", "Kumar Abhishek")],
        "model": f"{provider}/{model}{fb_label}",
        "approach": (
            "Trigger-routing composer across 25+ trigger kinds with pushed category voice "
            "enforcement, strict anti-fabrication grounding, parallel tick execution, "
            "Groq GPT-OSS automatic failover, auto-reply state machine, and instant intent handoff."
        ),
        "contact_email": os.environ.get("CONTACT_EMAIL", "abhishekkumar.ch2607@gmail.com"),
        "version": "2.1.0",
        "submitted_at": _now_iso(),
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in ("category", "merchant", "customer", "trigger"):
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unknown scope: {body.scope}"},
        )

    key = (body.scope, body.context_id)
    existing = contexts.get(key)

    if existing and existing["version"] >= body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version", "current_version": existing["version"]},
        )

    contexts[key] = {"version": body.version, "payload": body.payload}
    logger.info(f"Context stored: scope={body.scope} id={body.context_id} v{body.version}")

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": _now_iso(),
    }


def _prepare_trigger_job(trg_id: str) -> dict | None:
    """Validate suppression & gather immutable context snapshots for parallel composition."""
    trigger = _get_context("trigger", trg_id)
    if not trigger:
        return None

    merchant_id = trigger.get("merchant_id")
    customer_id = trigger.get("customer_id")

    suppression_key = trigger.get("suppression_key", "")
    if suppression_key and suppression_key in suppressed_keys:
        return None
    if merchant_id and merchant_id in suppressed_merchants:
        return None

    merchant, category = _resolve_merchant_and_category(merchant_id) if merchant_id else (None, None)
    if not merchant or not category:
        logger.warning(f"Missing merchant/category for trigger {trg_id}")
        return None

    customer = _get_context("customer", customer_id) if customer_id else None
    conv_id = f"conv_{merchant_id}_{trg_id}".replace(" ", "_")
    if conv_id in conversations:
        return None

    return {
        "trg_id": trg_id,
        "trigger": trigger,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "merchant": merchant,
        "category": category,
        "customer": customer,
        "conv_id": conv_id,
        "suppression_key": suppression_key,
        "previous_bodies": list(conversations.get(conv_id, {}).get("sent_bodies", [])),
    }


def _compose_job(job: dict) -> dict | None:
    result = composer.compose(
        job["category"],
        job["merchant"],
        job["trigger"],
        job["customer"],
        job["previous_bodies"],
    )
    body_text = result.get("body", "")
    if not body_text or body_text in job["previous_bodies"]:
        return None

    send_as = result.get("send_as", "vera")
    if job["customer_id"] and send_as != "merchant_on_behalf":
        send_as = "merchant_on_behalf"

    name = composer._get_merchant_name(job["merchant"])
    return {
        "job": job,
        "action": {
            "conversation_id": job["conv_id"],
            "merchant_id": job["merchant_id"],
            "customer_id": job["customer_id"],
            "send_as": send_as,
            "trigger_id": job["trg_id"],
            "template_name": f"vera_{job['trigger'].get('kind', 'generic')}_v1",
            "template_params": [name, body_text[:120], ""],
            "body": body_text,
            "cta": result.get("cta", "open_ended"),
            "suppression_key": result.get("suppression_key", job["suppression_key"]),
            "rationale": result.get("rationale", ""),
        },
    }


@app.post("/v1/tick")
def tick(body: TickBody):
    jobs: list[dict] = []
    for trg_id in body.available_triggers:
        job = _prepare_trigger_job(trg_id)
        if job:
            jobs.append(job)
        if len(jobs) >= 20:
            break

    actions: list[dict] = []
    if jobs:
        max_workers = min(len(jobs), 6)
        deadline = time.time() + 12.5
        pool = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = [(job, pool.submit(_compose_job, job)) for job in jobs]
            for job, fut in futures:
                remaining = max(0.1, deadline - time.time())
                try:
                    outcome = fut.result(timeout=remaining)
                except Exception as e:
                    logger.error(f"Trigger {job['trg_id']} failed/timed out ({e}); using context fallback")
                    fb = composer._build_context_fallback(
                        job["category"], job["merchant"], job["trigger"], job["customer"], str(e)
                    )
                    name = composer._get_merchant_name(job["merchant"])
                    outcome = {
                        "job": job,
                        "action": {
                            "conversation_id": job["conv_id"],
                            "merchant_id": job["merchant_id"],
                            "customer_id": job["customer_id"],
                            "send_as": fb["send_as"],
                            "trigger_id": job["trg_id"],
                            "template_name": f"vera_{job['trigger'].get('kind', 'generic')}_v1",
                            "template_params": [name, fb["body"][:120], ""],
                            "body": fb["body"],
                            "cta": fb["cta"],
                            "suppression_key": fb["suppression_key"],
                            "rationale": fb["rationale"],
                        },
                    }
                if not outcome:
                    continue
                action = outcome["action"]
                _record_sent(
                    job["conv_id"],
                    action["body"],
                    job["merchant_id"],
                    job["trg_id"],
                    job["customer_id"],
                )
                if job["suppression_key"]:
                    suppressed_keys.add(job["suppression_key"])
                actions.append(action)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    logger.info(f"Tick at {body.now}: {len(body.available_triggers)} triggers, {len(actions)} actions")
    return {"actions": actions}


@app.post("/v1/reply")
def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_id = body.merchant_id
    customer_id = body.customer_id
    msg = body.message

    _record_reply(conv_id, body.from_role, msg)

    conv = conversations.get(conv_id, {})
    if not merchant_id:
        merchant_id = conv.get("merchant_id") or None
    if not customer_id:
        customer_id = conv.get("customer_id")

    merchant, category = _resolve_merchant_and_category(merchant_id) if merchant_id else (None, None)
    if not merchant or not category:
        return {
            "action": "send",
            "body": "Got it! Reply YES to proceed or STOP to opt out.",
            "cta": "binary_yes_stop",
            "rationale": "Missing context; minimal response.",
        }

    trigger_id = conv.get("trigger_id", "")
    trigger = _get_context("trigger", trigger_id) if trigger_id else {"kind": "unknown", "suppression_key": "", "payload": {}}
    customer = _get_context("customer", customer_id) if customer_id else None
    auto_reply_count = conv.get("auto_reply_count", 0)
    history = conv.get("turns", [])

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

    if result.get("auto_reply_detected"):
        conversations[conv_id]["auto_reply_count"] = auto_reply_count + 1
    elif not reply_handler.detect_auto_reply(msg):
        conversations[conv_id]["auto_reply_count"] = 0

    if result.get("action") == "end" and merchant_id:
        suppressed_merchants.add(merchant_id)

    if result.get("action") == "send" and result.get("body"):
        _record_sent(conv_id, result["body"], merchant_id or "", trigger_id, customer_id)

    api_result: dict[str, Any] = {
        "action": result.get("action", "send"),
        "rationale": result.get("rationale", ""),
    }
    if api_result["action"] == "send":
        api_result["body"] = result.get("body", "")
        api_result["cta"] = result.get("cta", "open_ended")
    elif api_result["action"] == "wait":
        api_result["wait_seconds"] = result.get("wait_seconds", 3600)
    elif api_result["action"] == "end" and result.get("body"):
        api_result["body"] = result["body"]

    logger.info(f"Reply handled: conv={conv_id} turn={body.turn_number} action={api_result['action']}")
    return api_result


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    suppressed_keys.clear()
    suppressed_merchants.clear()
    logger.info("State wiped via /v1/teardown")
    return {"status": "wiped"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": str(exc), "path": str(request.url)})


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
