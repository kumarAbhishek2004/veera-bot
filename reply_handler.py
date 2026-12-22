"""
reply_handler.py — Multi-Turn Conversation Manager for Vera Bot
================================================================
Handles merchant/customer replies with:
- Auto-reply detection (WA Business canned responses)
- Intent transition (yes/join/go → immediate action mode)
- Graceful exit (frustrated/stop → end cleanly)
- Off-topic handling (decline + redirect)
- Context-grounded engaged replies (using shared composer LLM + Groq fallback)
"""

import json
import re

from composer import (
    _call_llm,
    _extract_json,
    _get_active_offers_str,
    _get_merchant_name,
    _get_voice_rules,
    _language_instruction,
    sanitize_body_for_category,
)


# ---------------------------------------------------------------------------
# AUTO-REPLY DETECTION
# ---------------------------------------------------------------------------

AUTO_REPLY_PATTERNS = [
    r"thank\s*you\s+for\s+contact",
    r"thank\s*you\s+for\s+reach",
    r"thank\s*you\s+for\s+your\s+(message|inquiry|interest)",
    r"our\s+team\s+will\s+respond",
    r"we\s+will\s+get\s+back\s+to\s+you",
    r"we'll\s+get\s+back\s+to\s+you",
    r"i\s+am\s+an\s+automated\s+(assistant|bot|message|response)",
    r"this\s+is\s+an\s+automated",
    r"aapki\s+jaankari\s+ke\s+liye.*shukriya",
    r"aapki\s+madad\s+ke\s+liye\s+shukriya.*automated",
    r"main\s+ek\s+automated",
    r"lekin\s+main\s+ek\s+automated",
    r"hamari\s+team.*pahuncha",
    r"team\s+tak\s+pahuncha",
    r"outside\s+(business|working)\s+hours",
    r"business\s+hours\s+are",
    r"currently\s+unavailable",
    r"will\s+respond\s+within\s+\d+\s+(hour|business\s+day)",
]

AUTO_REPLY_RE = [re.compile(p, re.IGNORECASE) for p in AUTO_REPLY_PATTERNS]


def detect_auto_reply(message: str) -> bool:
    """Return True if the message looks like a WA Business auto-reply."""
    return any(p.search(message) for p in AUTO_REPLY_RE)


# ---------------------------------------------------------------------------
# INTENT DETECTION
# ---------------------------------------------------------------------------

INTENT_YES_PATTERNS = [
    r"\byes\b",
    r"\bya\b",
    r"\bhaan\b",
    r"\bsure\b",
    r"\bok\b",
    r"\bokay\b",
    r"\blet'?s\s+do\s+it\b",
    r"\bgo\s+ahead\b",
    r"\bkarein\b",
    r"\bkar\s+do\b",
    r"\bplease\s+(do|proceed|start|send|publish|post)\b",
    r"\bproceed\b",
    r"\bconfirm\b",
    r"\bthik\s+hai\b",
    r"\bchalo\b",
    r"\bstart\s+(it|this|the)\b",
    r"\bi\s+want\s+to\s+join\b",
    r"\bjudna\s+hai\b",
    r"\bjoin\s+karna\b",
    r"\bkaro\b",
    r"\bgood\b.*\blet'?s\b",
]

INTENT_NO_PATTERNS = [
    r"\bnot\s+interested\b",
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"\bband\s+karo\b",
    r"\bmat\s+bhejo\b",
    r"\bmatlab\s+nahi\b",
    r"\bno\s+thanks\b",
    r"\bnahi\s+chahiye\b",
    r"\bblock\b",
    r"\bdo\s+not\s+contact\b",
    r"\bdon'?t\s+(message|contact|send|call)\b",
    r"\bstop\s+messaging\b",
    r"\bstop\s+sending\b",
    r"\bbother\b.*\buseless\b",
    r"\buseless\b.*\bstop\b",
]

INTENT_YES_RE = [re.compile(p, re.IGNORECASE) for p in INTENT_YES_PATTERNS]
INTENT_NO_RE = [re.compile(p, re.IGNORECASE) for p in INTENT_NO_PATTERNS]


def detect_intent(message: str) -> str:
    """Return 'yes' (ready to act), 'no' (stop/opt-out), or 'continue'."""
    for pattern in INTENT_NO_RE:
        if pattern.search(message):
            return "no"
    for pattern in INTENT_YES_RE:
        if pattern.search(message):
            return "yes"
    return "continue"


# ---------------------------------------------------------------------------
# OFF-TOPIC DETECTION
# ---------------------------------------------------------------------------

OFF_TOPIC_DOMAINS = [
    r"\bgst\b", r"\btax\b", r"\baccounting\b", r"\bca\b",
    r"\bhr\b", r"\bsalary\b", r"\bloan\b", r"\binsurance\b",
    r"\blegal\b", r"\bproperty\b", r"\brent\b", r"\blease\b",
    r"\bflight\b", r"\bhotel\b", r"\btravel\b",
]
OFF_TOPIC_RE = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_DOMAINS]


def is_off_topic(message: str) -> bool:
    return any(p.search(message) for p in OFF_TOPIC_RE)


# ---------------------------------------------------------------------------
# REPLY SYSTEM PROMPT & HANDLERS
# ---------------------------------------------------------------------------

REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant assistant in an active WhatsApp thread.

CORE RULES:
1. Never re-introduce yourself after the first message.
2. If the merchant confirmed / said YES -> move straight to ACTION (present a concrete draft, schedule, or checklist). Do NOT ask another qualifying question.
3. If off-topic -> politely decline in 1 sentence and redirect back to the business goal.
4. If frustrated or asking to stop -> return action="end" with a brief polite goodbye and no CTA.
5. Never invent stats or numbers not present in the context. No URLs. No taboo words.
6. Keep replies concise (2-4 sentences).
7. Return ONLY valid JSON: {"action": "send"|"wait"|"end", "body": "...", "cta": "...", "rationale": "..."}
   cta values: "binary_yes_no", "binary_yes_stop", "open_ended", "binary_confirm_cancel", "none"."""


def _build_conversation_summary(history: list[dict]) -> str:
    if not history:
        return "No prior turns."
    lines = []
    for turn in history[-6:]:
        role = turn.get("from", turn.get("role", "?"))
        body = turn.get("body", turn.get("msg", ""))[:140]
        lines.append(f"{role}: {body}")
    return "\n".join(lines)


def _finalize_reply(result: dict, cat_slug: str) -> dict:
    if "action" not in result:
        result["action"] = "send"
    if result.get("body"):
        result["body"] = sanitize_body_for_category(result["body"], cat_slug)
    return result


def handle_reply(
    conversation_id: str,
    merchant_message: str,
    turn_number: int,
    conversation_history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None = None,
    auto_reply_count: int = 0,
) -> dict:
    """Process a merchant (or customer) reply and decide the next action."""
    cat_slug = merchant.get("category_slug", "")

    # 1. Auto-reply detection
    if detect_auto_reply(merchant_message):
        new_auto_count = auto_reply_count + 1
        if new_auto_count == 1:
            body = sanitize_body_for_category(
                "Looks like this is an automated reply. When the owner sees this, reply YES and I'll pick it up right from here.",
                cat_slug,
            )
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "auto_reply_detected": True,
                "auto_reply_count": new_auto_count,
                "rationale": "Detected auto-reply on first occurrence; one polite probe for owner.",
            }
        if new_auto_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "auto_reply_detected": True,
                "auto_reply_count": new_auto_count,
                "rationale": "Auto-reply received twice — waiting 24h before retry.",
            }
        return {
            "action": "end",
            "auto_reply_detected": True,
            "auto_reply_count": new_auto_count,
            "rationale": f"Auto-reply {new_auto_count} times — closing conversation cleanly.",
        }

    # 2. Explicit stop/opt-out
    intent = detect_intent(merchant_message)
    if intent == "no":
        return {
            "action": "end",
            "body": "Understood — I won't message you further on this. Wishing you the very best.",
            "rationale": "Merchant opted out; closing gracefully and suppressing merchant.",
        }

    # 3. Intent transition (YES / let's go -> action mode immediately)
    if intent == "yes":
        return _compose_action_reply(
            merchant_message, conversation_history, merchant, category, trigger, customer
        )

    # 4. Off-topic handling
    if is_off_topic(merchant_message):
        return _compose_offtopic_reply(
            merchant_message, conversation_history, merchant, category, trigger, customer
        )

    # 5. Normal engaged reply
    return _compose_engaged_reply(
        merchant_message, conversation_history, merchant, category, trigger, customer, turn_number
    )


def _compose_action_reply(
    merchant_msg: str,
    history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None,
) -> dict:
    cat_slug = merchant.get("category_slug", "")
    name = _get_merchant_name(merchant)
    biz = merchant.get("identity", {}).get("name", name)
    active_offers = _get_active_offers_str(merchant)
    voice = _get_voice_rules(cat_slug, category)
    lang_instr = _language_instruction(merchant)
    conv_summary = _build_conversation_summary(history)
    kind = trigger.get("kind", "growth_campaign")

    prompt = f"""Merchant {name} ({biz}) confirmed they want to proceed: "{merchant_msg}"

Conversation so far:
{conv_summary}

CONTEXT:
- Topic/Event: {kind} | Details: {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}
- Category Voice: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}
- Active Offers: {active_offers}
- Performance: {json.dumps(merchant.get('performance', {}))}
- Customer context: {json.dumps(customer, ensure_ascii=False) if customer else 'None'}

INSTRUCTIONS:
- Move straight to ACTION: present the concrete draft/plan ready to execute (e.g., ready-to-publish post, offer copy, or checklist).
- Do NOT ask another qualifying question. End with a clear CONFIRM / CANCEL CTA.
- Language: {lang_instr}

Return JSON: {{"action": "send", "body": "...", "cta": "binary_confirm_cancel", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        return _finalize_reply(_extract_json(raw), cat_slug)
    except Exception:
        offer_note = f" featuring {active_offers}" if active_offers != "none" else ""
        return {
            "action": "send",
            "body": sanitize_body_for_category(
                f"Done, {name} — I've drafted your {biz} update{offer_note} and queued it for review. Reply CONFIRM to publish live now.",
                cat_slug,
            ),
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant confirmed; switched directly to action mode with CONFIRM CTA.",
        }


def _compose_offtopic_reply(
    merchant_msg: str,
    history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None,
) -> dict:
    cat_slug = merchant.get("category_slug", "")
    name = _get_merchant_name(merchant)
    voice = _get_voice_rules(cat_slug, category)
    kind = trigger.get("kind", "profile growth")
    conv_summary = _build_conversation_summary(history)

    prompt = f"""Merchant {name} asked an off-topic question: "{merchant_msg}"

Original thread topic: {kind}
Recent conversation:
{conv_summary}

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

Politely decline in ONE sentence and redirect straight back to {kind}. Warm and concise.
Return JSON: {{"action": "send", "body": "...", "cta": "open_ended", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        return _finalize_reply(_extract_json(raw), cat_slug)
    except Exception:
        return {
            "action": "send",
            "body": sanitize_body_for_category(
                "That's outside what I handle directly — I focus on your magicpin profile and customer growth. Ready to pick up where we left off?",
                cat_slug,
            ),
            "cta": "binary_yes_stop",
            "rationale": "Off-topic declined; redirected to original purpose.",
        }


def _compose_engaged_reply(
    merchant_msg: str,
    history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None,
    turn_number: int,
) -> dict:
    cat_slug = merchant.get("category_slug", "")
    name = _get_merchant_name(merchant)
    active_offers = _get_active_offers_str(merchant)
    voice = _get_voice_rules(cat_slug, category)
    lang_instr = _language_instruction(merchant)
    conv_summary = _build_conversation_summary(history)

    graceful_exit_note = (
        "This is turn 4+. If the merchant seems disengaged or has no clear next step, return action='end' with a polite closing line."
        if turn_number >= 4
        else ""
    )

    prompt = f"""Continue the WhatsApp conversation with {name}.

Latest message: "{merchant_msg}"

Conversation so far:
{conv_summary}

CONTEXT:
- Topic: {trigger.get('kind', '')} | Payload: {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}
- Category Voice: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}
- Active Offers: {active_offers}
- Performance: {json.dumps(merchant.get('performance', {}))}
- Signals: {json.dumps(merchant.get('signals', []))}
- Customer Aggregate: {json.dumps(merchant.get('customer_aggregate', {}))}

INSTRUCTIONS:
- Answer questions with exact numbers from context, or acknowledge their reply and propose one concrete next step.
- Keep it 2-3 sentences with a single CTA.
{graceful_exit_note}
- Language: {lang_instr}

Return JSON: {{"action": "send"|"wait"|"end", "body": "...", "cta": "...", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        return _finalize_reply(_extract_json(raw), cat_slug)
    except Exception as e:
        return {
            "action": "send",
            "body": sanitize_body_for_category(
                f"Got it, {name} — I can put that together right away for your magicpin listing. Reply YES to proceed or STOP anytime.",
                cat_slug,
            ),
            "cta": "binary_yes_stop",
            "rationale": f"Engaged reply fallback ({e})",
        }
