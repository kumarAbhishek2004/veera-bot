"""
reply_handler.py — Multi-Turn Conversation Manager for Vera Bot
================================================================
Handles merchant/customer replies with:
- Auto-reply detection (WA Business canned responses)
- Intent transition (yes/join/go → action mode immediately)
- Graceful exit (frustrated/stop → end cleanly)
- Off-topic handling (stay on mission)
- Curveball routing
"""

import json
import os
import re
import time
from typing import Any


# ---------------------------------------------------------------------------
# AUTO-REPLY DETECTION
# ---------------------------------------------------------------------------

# Patterns that indicate a WhatsApp Business auto-reply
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
    for pattern in AUTO_REPLY_RE:
        if pattern.search(message):
            return True
    return False


# ---------------------------------------------------------------------------
# INTENT DETECTION
# ---------------------------------------------------------------------------

# Patterns that signal the merchant is ready to act (intent transition)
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
    r"\bnahi\s+chahiye\b",
]

INTENT_YES_RE = [re.compile(p, re.IGNORECASE) for p in INTENT_YES_PATTERNS]
INTENT_NO_RE = [re.compile(p, re.IGNORECASE) for p in INTENT_NO_PATTERNS]


def detect_intent(message: str) -> str:
    """
    Returns: "yes" (ready to act), "no" (stop/opt-out), or "continue" (keep going).
    """
    for pattern in INTENT_NO_RE:
        if pattern.search(message):
            return "no"
    for pattern in INTENT_YES_RE:
        if pattern.search(message):
            return "yes"
    return "continue"


# ---------------------------------------------------------------------------
# LLM-POWERED REPLY COMPOSER
# ---------------------------------------------------------------------------

REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant assistant. You are in an active WhatsApp conversation.

CORE RULES:
1. Never re-introduce yourself after the first message.
2. If the merchant said YES / confirmed intent → immediately move to ACTION. Draft X, schedule Y, confirm Z. Don't ask another qualifying question.
3. If the merchant asked an off-topic question → politely decline in one sentence + redirect to the original purpose.
4. If the merchant seems frustrated or says stop → end with a one-line graceful exit (no CTA).
5. Always provide concrete next steps when the merchant is engaged.
6. Be concise (2-4 sentences). No preambles.
7. Return ONLY valid JSON: {"action": "send"|"wait"|"end", "body": "...", "cta": "...", "rationale": "..."}
   - action=end: include a "body" (one-line goodbye), no CTA needed
   - action=wait: include "wait_seconds" (number), no body needed  
   - action=send: include body + cta
   cta values: "binary_yes_no", "binary_yes_stop", "open_ended", "binary_confirm_cancel", "none"
"""

OFF_TOPIC_DOMAINS = [
    r"\bgst\b", r"\btax\b", r"\baccounting\b", r"\bca\b\b",
    r"\bhr\b", r"\bsalary\b", r"\bloan\b", r"\binsurance\b",
    r"\blegal\b", r"\bproperty\b", r"\brent\b", r"\blease\b",
    r"\bflight\b", r"\bhotel\b", r"\btravel\b",
]
OFF_TOPIC_RE = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_DOMAINS]


def is_off_topic(message: str) -> bool:
    for pattern in OFF_TOPIC_RE:
        if pattern.search(message):
            return True
    return False


def _call_llm(prompt: str, system: str = "", max_retries: int = 2) -> str:
    """Import and call the composer's LLM helper."""
    import urllib.request
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    for attempt in range(max_retries + 1):
        try:
            if provider == "gemini":
                m = model or "gemini-2.0-flash"
                full = f"{system}\n\n{prompt}" if system else prompt
                # Gemini 2.5 uses thinking tokens - needs higher budget
                is_thinking = "2.5" in m
                max_tok = 6000 if is_thinking else 600
                body = json.dumps({
                    "contents": [{"parts": [{"text": full}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": max_tok}
                }).encode()
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                resp = urllib.request.urlopen(req, timeout=30)
                data = json.loads(resp.read())
                # Safe extraction for Gemini 2.5 (filters out thought parts)
                candidate = data["candidates"][0]
                parts = candidate.get("content", {}).get("parts", [])
                text_parts = [p["text"] for p in parts if "text" in p and not p.get("thought", False)]
                if text_parts:
                    return "\n".join(text_parts)
                for p in parts:
                    if "text" in p:
                        return p["text"]
                raise ValueError(f"No text in Gemini response. finish={candidate.get('finishReason')}")
            elif provider == "openai":
                m = model or "gpt-4o-mini"
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt})
                body = json.dumps({"model": m, "messages": messages, "temperature": 0.1, "max_tokens": 600}).encode()
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions", data=body,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                )
                resp = urllib.request.urlopen(req, timeout=25)
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
            elif provider == "anthropic":
                m = model or "claude-3-5-haiku-20241022"
                body_dict = {"model": m, "max_tokens": 600, "messages": [{"role": "user", "content": prompt}]}
                if system:
                    body_dict["system"] = system
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages", data=json.dumps(body_dict).encode(),
                    headers={"x-api-key": api_key, "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
                )
                resp = urllib.request.urlopen(req, timeout=25)
                data = json.loads(resp.read())
                return data["content"][0]["text"]
            elif provider in ("deepseek", "groq", "openrouter"):
                urls = {
                    "deepseek": "https://api.deepseek.com/v1/chat/completions",
                    "groq": "https://api.groq.com/openai/v1/chat/completions",
                    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
                }
                models = {
                    "deepseek": "deepseek-chat",
                    "groq": "llama-3.3-70b-versatile",
                    "openrouter": "google/gemini-2.0-flash-exp:free",
                }
                m = model or models[provider]
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt})
                body = json.dumps({"model": m, "messages": messages, "temperature": 0.1, "max_tokens": 600}).encode()
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                if provider == "openrouter":
                    headers["HTTP-Referer"] = "https://vera-bot.magicpin.com"
                req = urllib.request.Request(urls[provider], data=body, headers=headers)
                resp = urllib.request.urlopen(req, timeout=25)
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1)
                continue
            raise


def _extract_json(text: str) -> dict:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]
    return json.loads(text)


# ---------------------------------------------------------------------------
# MAIN REPLY HANDLER
# ---------------------------------------------------------------------------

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
    """
    Process a merchant (or customer) reply and decide next action.

    Returns: {"action": "send"|"wait"|"end", "body": "...", "cta": "...", "rationale": "..."}
    or {"action": "wait", "wait_seconds": int, "rationale": "..."}
    or {"action": "end", "rationale": "..."}
    """

    # --- STEP 1: Auto-reply detection ---
    is_auto = detect_auto_reply(merchant_message)

    if is_auto:
        new_auto_count = auto_reply_count + 1
        if new_auto_count == 1:
            # First auto-reply: probe once
            body = "Looks like this is an auto-reply 😊 When the owner sees this, just reply YES and I'll pick it up from there."
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "auto_reply_detected": True,
                "auto_reply_count": new_auto_count,
                "rationale": "Detected auto-reply on first occurrence; one explicit probe for the owner."
            }
        elif new_auto_count == 2:
            # Second auto-reply: wait 24h
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "auto_reply_detected": True,
                "auto_reply_count": new_auto_count,
                "rationale": "Auto-reply received twice — owner not at phone. Waiting 24h before retry."
            }
        else:
            # Third+ auto-reply: end gracefully
            return {
                "action": "end",
                "auto_reply_detected": True,
                "auto_reply_count": new_auto_count,
                "rationale": f"Auto-reply {new_auto_count} times in a row — no real engagement signal. Closing conversation."
            }

    # --- STEP 2: Explicit stop/opt-out ---
    intent = detect_intent(merchant_message)

    if intent == "no":
        return {
            "action": "end",
            "rationale": "Merchant explicitly opted out or expressed frustration. Closing gracefully; suppressing triggers for this merchant."
        }

    # --- STEP 3: Explicit yes / intent transition ---
    if intent == "yes":
        return _compose_action_reply(
            merchant_message, conversation_history, merchant, category, trigger, customer
        )

    # --- STEP 4: Off-topic handling ---
    if is_off_topic(merchant_message):
        return _compose_offtopic_reply(
            merchant_message, conversation_history, merchant, category, trigger, customer
        )

    # --- STEP 5: Normal engaged reply ---
    return _compose_engaged_reply(
        merchant_message, conversation_history, merchant, category, trigger, customer, turn_number
    )


def _build_conversation_summary(history: list[dict]) -> str:
    if not history:
        return "No prior turns."
    lines = []
    for turn in history[-6:]:  # last 6 turns
        role = turn.get("from", turn.get("role", "?"))
        body = turn.get("body", turn.get("msg", ""))[:100]
        lines.append(f"{role}: {body}")
    return "\n".join(lines)


def _compose_action_reply(
    merchant_msg: str,
    history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None,
) -> dict:
    """Merchant said yes — take action immediately."""
    from composer import _get_merchant_name, _get_active_offer, _get_voice_rules, _language_instruction

    name = _get_merchant_name(merchant)
    active_offer = _get_active_offer(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    lang_instr = _language_instruction(merchant)
    conv_summary = _build_conversation_summary(history)
    kind = trigger.get("kind", "")

    prompt = f"""The merchant {name} has said YES / confirmed they want to proceed.
Their message: "{merchant_msg}"

Conversation so far:
{conv_summary}

TRIGGER KIND: {kind}
CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}
ACTIVE OFFER: {active_offer or 'none'}
MERCHANT PERFORMANCE: {json.dumps(merchant.get('performance', {}))}

NOW: Take action immediately. Draft X, schedule Y, or execute the plan.
Do NOT ask another qualifying question.
Be concrete: say what you are doing, give a specific deliverable, then a CONFIRM CTA.

LANGUAGE: {lang_instr}

Return JSON: {{"action": "send", "body": "...", "cta": "binary_confirm_cancel", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        result = _extract_json(raw)
        if "action" not in result:
            result["action"] = "send"
        return result
    except Exception:
        return {
            "action": "send",
            "body": f"On it, {name}! Drafting it now — I'll have it ready in 90 seconds. Reply CONFIRM to go live.",
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant confirmed; moving to action mode."
        }


def _compose_offtopic_reply(
    merchant_msg: str,
    history: list[dict],
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: dict | None,
) -> dict:
    """Handle off-topic request: decline + redirect."""
    from composer import _get_merchant_name, _get_voice_rules

    name = _get_merchant_name(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    kind = trigger.get("kind", "")
    conv_summary = _build_conversation_summary(history)

    prompt = f"""The merchant {name} asked an off-topic question: "{merchant_msg}"

The original conversation was about: {kind}
Recent conversation:
{conv_summary}

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

Politely decline the off-topic request in ONE sentence, then immediately redirect back to the original purpose.
Be warm but focused. Don't lecture them.

Return JSON: {{"action": "send", "body": "...", "cta": "open_ended", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        result = _extract_json(raw)
        if "action" not in result:
            result["action"] = "send"
        return result
    except Exception:
        return {
            "action": "send",
            "body": "That's outside what I can help with directly — let me stay focused on your magicpin profile. Coming back to where we were — want me to proceed?",
            "cta": "binary_yes_stop",
            "rationale": "Off-topic declined; redirected to original purpose."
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
    """Normal engaged reply — advance the conversation naturally."""
    from composer import _get_merchant_name, _get_active_offer, _get_voice_rules, _language_instruction

    name = _get_merchant_name(merchant)
    active_offer = _get_active_offer(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    lang_instr = _language_instruction(merchant)
    conv_summary = _build_conversation_summary(history)

    # Know when to gracefully exit (after 4+ turns with no action)
    graceful_exit_note = ""
    if turn_number >= 4:
        graceful_exit_note = "This is turn 4+. If the merchant seems uninterested or the conversation has no clear next step, consider action=end with a graceful goodbye."

    prompt = f"""Continue the WhatsApp conversation with merchant {name}.

Merchant's latest message: "{merchant_msg}"

Conversation so far:
{conv_summary}

TRIGGER KIND: {trigger.get('kind', '')}
CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}
ACTIVE OFFER: {active_offer or 'none'}
MERCHANT SIGNALS: {json.dumps(merchant.get('signals', []))}
CUSTOMER AGGREGATE: {json.dumps(merchant.get('customer_aggregate', {}))}

Advance the conversation toward a clear action. 
- If they've asked a question, answer it specifically using context data.
- If they've given information, acknowledge it and suggest the obvious next step.
- Keep it concise (2-3 sentences). End with a single CTA.
{graceful_exit_note}

LANGUAGE: {lang_instr}

Return JSON: {{"action": "send"|"wait"|"end", "body": "...", "cta": "...", "rationale": "..."}}"""

    try:
        raw = _call_llm(prompt, REPLY_SYSTEM_PROMPT)
        result = _extract_json(raw)
        if "action" not in result:
            result["action"] = "send"
        return result
    except Exception as e:
        return {
            "action": "send",
            "body": "Got it! Let me pull that together — one moment. Reply YES when you're ready to proceed.",
            "cta": "binary_yes_stop",
            "rationale": f"Engaged reply fallback (error: {e})"
        }
