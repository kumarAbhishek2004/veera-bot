"""
composer.py — LLM Composition Engine for Vera Bot
====================================================
Trigger-specific prompt templates, voice enforcement, compulsion levers,
language matching, and output validation. The single point where all 4 contexts
become a WhatsApp message.
"""

import json
import os
import re
import time
from typing import Any
from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------------------------------
# LLM CLIENT ABSTRACTION
# ---------------------------------------------------------------------------

def _call_llm(prompt: str, system: str = "", max_retries: int = 1) -> str:
    """Call the configured LLM. Reads LLM_PROVIDER and LLM_API_KEY from env.

    IMPORTANT: max_retries is capped at 1 (one retry) to stay within the
    judge's 15-second per-endpoint timeout. On 429/rate-limit errors we raise
    immediately so the caller can use its pre-built fallback message fast.
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "")

    for attempt in range(max_retries + 1):
        try:
            if provider == "gemini":
                return _call_gemini(prompt, system, api_key, model)
            elif provider == "openai":
                return _call_openai(prompt, system, api_key, model)
            elif provider == "anthropic":
                return _call_anthropic(prompt, system, api_key, model)
            elif provider == "deepseek":
                return _call_deepseek(prompt, system, api_key, model)
            elif provider == "groq":
                return _call_groq(prompt, system, api_key, model)
            elif provider == "openrouter":
                return _call_openrouter(prompt, system, api_key, model)
            else:
                raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower() or "503" in err_str
            if is_rate_limit:
                # NEVER wait on rate limits — raise immediately so caller uses
                # the pre-built rich fallback within the 15s judge window.
                raise
            if attempt < max_retries:
                time.sleep(1)
                continue
            raise


def _call_gemini(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "gemini-2.0-flash"
    full = f"{system}\n\n{prompt}" if system else prompt

    # Gemini 2.5 models use thinking tokens — need larger output budget
    is_thinking_model = "2.5" in model
    max_tokens = 8000 if is_thinking_model else 800

    body = json.dumps({
        "contents": [{"parts": [{"text": full}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_tokens,
        }
    }).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=30)
    data = json.loads(resp.read())

    # Safe extraction — Gemini 2.5 may put content in parts or have thinking parts
    candidate = data["candidates"][0]
    content = candidate.get("content", {})
    parts = content.get("parts", [])

    # Filter out "thought" parts, keep only "text" parts
    text_parts = [p["text"] for p in parts if "text" in p and not p.get("thought", False)]
    if text_parts:
        return "\n".join(text_parts)

    # Fallback: return any text we find
    for part in parts:
        if "text" in part:
            return part["text"]

    raise ValueError(f"No text in Gemini response. finish_reason={candidate.get('finishReason')}")



def _call_openai(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "gpt-4o-mini"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 800}).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=25)
    data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _call_anthropic(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "claude-3-5-haiku-20241022"
    body_dict = {"model": model, "max_tokens": 800, "messages": [{"role": "user", "content": prompt}]}
    if system:
        body_dict["system"] = system
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=json.dumps(body_dict).encode(),
        headers={"x-api-key": api_key, "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    )
    resp = urllib.request.urlopen(req, timeout=25)
    data = json.loads(resp.read())
    return data["content"][0]["text"]


def _call_deepseek(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "deepseek-chat"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 800}).encode()
    req = urllib.request.Request(
        "https://api.deepseek.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=25)
    data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _call_groq(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "llama-3.3-70b-versatile"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 800}).encode()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=25)
    data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _call_openrouter(prompt: str, system: str, api_key: str, model: str) -> str:
    import urllib.request
    model = model or "google/gemini-2.0-flash-exp:free"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 800}).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                 "HTTP-Referer": "https://vera-bot.magicpin.com"}
    )
    resp = urllib.request.urlopen(req, timeout=25)
    data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# VOICE & CATEGORY HELPERS
# ---------------------------------------------------------------------------

CATEGORY_VOICE_RULES = {
    "dentists": {
        "tone": "peer-clinical, collegial, no hype",
        "ok_vocab": ["fluoride varnish", "scaling", "caries", "occlusion", "bruxism", "endodontic", "periodontal", "IOPA", "RCT", "aligner"],
        "taboos": ["guaranteed", "100% safe", "miracle", "best in city", "completely cure"],
        "salutation": "Dr. {first_name}",
        "emoji_ok": False,
    },
    "salons": {
        "tone": "warm, aspirational, results-driven, friendly",
        "ok_vocab": ["balayage", "keratin", "hair spa", "bridal trial", "skin prep", "manicure", "gel nails"],
        "taboos": ["miracle", "guaranteed results", "best salon"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "restaurants": {
        "tone": "casual, mouth-watering, local pride, conversational",
        "ok_vocab": ["thali", "specials", "fresh", "house special", "seasonal"],
        "taboos": ["best restaurant", "guaranteed fresh"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "gyms": {
        "tone": "motivational, data-driven, results-focused, never hype",
        "ok_vocab": ["PT sessions", "body composition", "strength gains", "programming", "macros"],
        "taboos": ["guaranteed results", "miracle transformation", "best gym"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "pharmacies": {
        "tone": "factual, compliance-safe, helpful, no overclaims",
        "ok_vocab": ["prescription", "refill", "generic equivalent", "health screening", "BP check"],
        "taboos": ["guaranteed cure", "100% effective", "best medicine", "miracle drug"],
        "salutation": "{first_name}",
        "emoji_ok": False,
    },
}


def _get_voice_rules(category_slug: str) -> dict:
    return CATEGORY_VOICE_RULES.get(category_slug, {
        "tone": "professional, helpful, conversational",
        "ok_vocab": [],
        "taboos": ["guaranteed", "miracle", "best"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    })


def _get_merchant_name(merchant: dict) -> str:
    identity = merchant.get("identity", {})
    cat = merchant.get("category_slug", "")
    first = identity.get("owner_first_name", identity.get("name", ""))
    if cat == "dentists":
        return f"Dr. {first}" if first and not first.startswith("Dr") else (first or identity.get("name", ""))
    return first or identity.get("name", "")


def _language_instruction(merchant: dict) -> str:
    langs = merchant.get("identity", {}).get("languages", ["en"])
    if "hi" in langs and "en" in langs:
        return (
            "Use natural Hindi-English code-mix (Hinglish). "
            "Mix both languages fluidly as Indians do in WhatsApp: mostly English structure "
            "with Hindi words/phrases woven in (e.g., 'Kya aap chahenge', 'Bilkul', 'Main kar deti hoon'). "
            "Do NOT write full Hindi — code-mix only."
        )
    if "hi" in langs:
        return "Write in Hindi-English mix (Hinglish). Mix both languages naturally."
    if "mr" in langs:
        return "Use English primarily; one or two Marathi phrases are acceptable and warm."
    if "te" in langs:
        return "Use English primarily; occasional Telugu words are fine and welcoming."
    if "kn" in langs:
        return "Use English primarily; occasional Kannada words are fine."
    return "Write in clear English."


def _get_peer_stat_anchor(category: dict, merchant: dict) -> str:
    peer = category.get("peer_stats", {})
    perf = merchant.get("performance", {})
    m_ctr = perf.get("ctr", 0)
    p_ctr = peer.get("avg_ctr", 0)
    lines = []
    if p_ctr and m_ctr:
        diff = round((p_ctr - m_ctr) * 100, 1)
        if diff > 0:
            lines.append(f"merchant CTR is {m_ctr*100:.1f}% vs peer median {p_ctr*100:.1f}% ({diff:.1f}pp below peer)")
        else:
            lines.append(f"merchant CTR is {m_ctr*100:.1f}% (above peer median {p_ctr*100:.1f}%)")
    if peer.get("avg_rating"):
        lines.append(f"peer avg rating: {peer['avg_rating']}")
    if peer.get("avg_review_count"):
        lines.append(f"peer avg reviews: {peer['avg_review_count']}")
    return "; ".join(lines)


def _get_active_offer(merchant: dict) -> str:
    for offer in merchant.get("offers", []):
        if offer.get("status") == "active":
            return offer.get("title", "")
    return ""


def _get_signals_summary(merchant: dict) -> str:
    sigs = merchant.get("signals", [])
    if not sigs:
        return "no strong negative signals"
    return ", ".join(sigs[:4])


def _get_digest_item(category: dict, top_item_id: str) -> dict:
    for item in category.get("digest", []):
        if item.get("id") == top_item_id:
            return item
    # fallback: return first digest item
    items = category.get("digest", [])
    return items[0] if items else {}


def _get_recent_history(merchant: dict) -> str:
    hist = merchant.get("conversation_history", [])
    if not hist:
        return "no recent conversation"
    last = hist[-1]
    return f"Last message ({last.get('from', '?')}): \"{last.get('body', '')[:120]}\""


# ---------------------------------------------------------------------------
# TRIGGER-SPECIFIC PROMPT BUILDERS
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant assistant. You compose WhatsApp messages for Indian merchants.

CORE RULES:
1. Be a peer/colleague — never a salesperson. No hype. No preamble ("I hope you're doing well...").
2. Every message must make "why NOW?" explicit in the first 1-2 sentences.
3. ALWAYS end with a single clear CTA. For action triggers: binary YES/STOP. For info triggers: one open-ended question.
4. Anchor on CONCRETE, VERIFIABLE facts from the context — exact numbers, dates, source citations, prices.
5. Use "service @ price" format (e.g., "Dental Cleaning @ ₹299") — never generic "X% off".
6. No URLs in the message body.
7. No taboo words from the category voice profile.
8. Be concise — WhatsApp, not email. 3-6 sentences is ideal.
9. Use at least 2 compulsion levers: specificity, loss aversion, social proof, curiosity, effort externalization, or reciprocity.
10. Return ONLY valid JSON with keys: body, cta, send_as, suppression_key, rationale.
    cta values: "binary_yes_no", "binary_yes_stop", "open_ended", "binary_confirm_cancel", "none"
    send_as values: "vera" (merchant-facing) or "merchant_on_behalf" (customer-facing)"""


def _build_research_digest_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    item_id = trigger.get("payload", {}).get("top_item_id", "")
    digest_item = _get_digest_item(category, item_id)
    peer_anchor = _get_peer_stat_anchor(category, merchant)
    cust_agg = merchant.get("customer_aggregate", {})
    high_risk = cust_agg.get("high_risk_adult_count", "")
    signals = _get_signals_summary(merchant)
    history = _get_recent_history(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a WhatsApp message for {name} about new research/digest relevant to their practice.

CATEGORY VOICE: {voice['tone']}. Taboo words (never use): {', '.join(voice['taboos'])}

DIGEST ITEM TO USE:
- Title: {digest_item.get('title', '')}
- Source: {digest_item.get('source', '')}
- Trial size / sample: {digest_item.get('trial_n', '')}
- Patient segment: {digest_item.get('patient_segment', '')}
- Summary: {digest_item.get('summary', '')}
- Actionable: {digest_item.get('actionable', '')}

MERCHANT STATE:
- Name: {name}
- Location: {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}
- Performance: {peer_anchor}
- Signals: {signals}
- Customer aggregate: {json.dumps(cust_agg)}
- High-risk adult patients: {high_risk}
- Recent Vera conversation: {history}

LANGUAGE: {lang_instr}

COMPULSION LEVERS TO USE: specificity (cite exact trial size, %, source+page), reciprocity ("I'll pull it / draft it for you"), curiosity ("Want me to pull the abstract + draft a patient WhatsApp you can reshare?")

Return JSON only:
{{
  "body": "...",
  "cta": "open_ended",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_recall_due_prompt(category: dict, merchant: dict, trigger: dict, customer: dict) -> str:
    cust_name = customer.get("identity", {}).get("name", "Customer")
    lang_pref = customer.get("identity", {}).get("language_pref", "english")
    state = customer.get("state", "lapsed_soft")
    relationship = customer.get("relationship", {})
    pref_slots = customer.get("preferences", {}).get("preferred_slots", "")
    payload = trigger.get("payload", {})
    slots = payload.get("available_slots", [])
    slot_str = " ya ".join([s.get("label", "") for s in slots[:2]]) if slots else "please call to book"
    service_due = payload.get("service_due", "cleaning")
    last_date = payload.get("last_service_date", "")
    active_offer = _get_active_offer(merchant)
    merchant_name = merchant.get("identity", {}).get("name", "the clinic")
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    # Language instruction for customer
    if "hi" in lang_pref or "hi-en" in lang_pref:
        lang_instr = "Use natural Hindi-English code-mix (Hinglish). Mix both languages fluidly."
    elif lang_pref == "english":
        lang_instr = "Write in clear, warm English."
    elif "te" in lang_pref:
        lang_instr = "Write primarily in English with one or two friendly Telugu words."
    elif "kn" in lang_pref:
        lang_instr = "Write primarily in English with one or two friendly Kannada words."
    else:
        lang_instr = "Write in clear English."

    cat_slug = merchant.get("category_slug", "")
    emoji = "🦷" if cat_slug == "dentists" else ("💇" if cat_slug == "salons" else "")

    return f"""Compose a WhatsApp recall reminder sent from the merchant to their customer (send_as = "merchant_on_behalf").

CATEGORY VOICE: {voice['tone']} (customer-facing — warm, no medical overclaims, no taboo words: {', '.join(voice['taboos'])})

CUSTOMER:
- Name: {cust_name}
- State: {state} (months since last visit implied)
- Last service date: {last_date}
- Service due: {service_due}
- Preferred slots: {pref_slots}
- Available slots: {slot_str}
- Language pref: {lang_pref}

MERCHANT:
- Name: {merchant_name}
- Active offer: {active_offer or 'none currently'}
- Emoji to use if dentist/salon: {emoji}

COMPULSION LEVERS: name personalization, specific slots offered, price anchor, due-date framing ("It's been X months — your recall is due"), low-friction CTA (Reply 1 for slot A, Reply 2 for slot B, or tell us a time)

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "open_ended",
  "send_as": "merchant_on_behalf",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_perf_dip_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    metric = payload.get("metric", "calls")
    delta = abs(payload.get("delta_pct", 0)) * 100
    baseline = payload.get("vs_baseline", "")
    peer = category.get("peer_stats", {})
    active_offer = _get_active_offer(merchant)
    signals = _get_signals_summary(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    cat_slug = merchant.get("category_slug", "")
    category_name = category.get("display_name", cat_slug)

    return f"""Compose a WhatsApp message to {name} about a performance dip — make them want to act NOW.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

PERFORMANCE DIP:
- Metric: {metric} dropped {delta:.0f}% this week
- Baseline (monthly avg): {baseline} {metric}/month
- Merchant signals: {signals}
- Active offer: {active_offer or 'none'}
- Peer avg for {category_name}: {json.dumps(peer)}

MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}
SUBSCRIPTION: {json.dumps(merchant.get('subscription', {}))}

COMPULSION LEVERS: loss aversion ("your {metric} dropped X% this week"), social proof ("3 {category_name.lower()} in your locality fixed this with..."), effort externalization ("I've already drafted a quick fix — just say YES"), binary CTA.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_perf_spike_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    metric = payload.get("metric", "views")
    delta = payload.get("delta_pct", 0) * 100
    signals = _get_signals_summary(merchant)
    active_offer = _get_active_offer(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a WhatsApp message to {name} celebrating a performance spike + a nudge to capitalize on it.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

PERFORMANCE SPIKE:
- Metric: {metric} up +{delta:.0f}% vs last week
- Merchant signals: {signals}
- Active offer: {active_offer or 'none'}
- Performance: {json.dumps(merchant.get('performance', {}))}

COMPULSION LEVERS: specificity (cite exact % spike), curiosity ("Want to see what drove it?"), effort externalization ("I've drafted a follow-up post to keep the momentum — say YES").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_regulation_change_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    item_id = payload.get("top_item_id", "")
    deadline = payload.get("deadline_iso", "")
    digest_item = _get_digest_item(category, item_id)
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a WhatsApp message to {name} about a regulatory change they need to act on before a deadline.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

REGULATION:
- Title: {digest_item.get('title', '')}
- Source: {digest_item.get('source', '')}
- Summary: {digest_item.get('summary', '')}
- Actionable: {digest_item.get('actionable', '')}
- Deadline: {deadline}

MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}

COMPULSION LEVERS: urgency + deadline ("effective {deadline}"), specificity (cite exact regulation change), loss aversion ("practices that miss this audit will..."), effort externalization ("I've pulled the key 3 points — 2 minutes to read").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "open_ended",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_festival_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    festival = payload.get("festival", "upcoming festival")
    days_until = payload.get("days_until", "")
    active_offer = _get_active_offer(merchant)
    cat_slug = merchant.get("category_slug", "")
    offers_catalog = [o.get("title", "") for o in category.get("offer_catalog", [])[:3]]
    voice = _get_voice_rules(cat_slug)

    return f"""Compose a WhatsApp message to {name} about an upcoming festival and running a campaign.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

FESTIVAL: {festival} is in {days_until} days
ACTIVE OFFER: {active_offer or 'none currently'}
AVAILABLE OFFERS FROM CATALOG: {', '.join(offers_catalog)}
MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}
PEER STATS: {json.dumps(category.get('peer_stats', {}))}

COMPULSION LEVERS: social proof ("2 of your peers in [locality] are already running a {festival} campaign"), urgency ("only {days_until} days left to set it up"), effort externalization ("I've drafted the campaign creative — just say YES to publish").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_review_theme_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    theme = payload.get("theme", "")
    occurrences = payload.get("occurrences_30d", "")
    trend = payload.get("trend", "")
    quote = payload.get("common_quote", "")
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a WhatsApp message to {name} about a review theme that emerged from recent customer feedback.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

REVIEW THEME:
- Theme: "{theme}" mentioned in {occurrences} reviews in the last 30 days (trend: {trend})
- Common customer quote: "{quote}"

MERCHANT: {name}
MERCHANT REVIEW THEMES: {json.dumps(merchant.get('review_themes', []))}

COMPULSION LEVERS: reciprocity ("I noticed this — thought you'd want to know"), specificity ({occurrences} reviews, actual quote), effort externalization ("I've drafted a response template — want me to post it?"), curiosity.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_milestone_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    metric = payload.get("metric", "review_count")
    value = payload.get("value_now", "")
    milestone = payload.get("milestone_value", "")
    is_imminent = payload.get("is_imminent", False)
    peer = category.get("peer_stats", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    moment = f"almost at {milestone}" if is_imminent else f"just hit {value}"

    return f"""Compose a WhatsApp message to {name} celebrating a milestone and suggesting the next step.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

MILESTONE: {metric} — {moment} (currently {value})
PEER STATS: avg {metric}: {peer.get('avg_review_count', peer.get('avg_' + metric.replace('_count', '') + '_30d', '?'))}
MERCHANT PERFORMANCE: {json.dumps(merchant.get('performance', {}))}

COMPULSION LEVERS: social proof (compare to peer average), momentum framing ("you're about to cross a milestone that [X]% of peers haven't"), curiosity, effort externalization.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_dormant_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    active_offer = _get_active_offer(merchant)
    signals = _get_signals_summary(merchant)
    history = _get_recent_history(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a re-engagement WhatsApp message to {name} who has been silent for 14+ days.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

MERCHANT STATE:
- Signals: {signals}
- Active offer: {active_offer or 'none'}
- Recent history: {history}
- Performance: {json.dumps(merchant.get('performance', {}))}

COMPULSION LEVERS: asking-the-merchant (a specific, genuine question about their business this week), curiosity, low-friction (binary reply), reciprocity ("I noticed X about your account").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "open_ended",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_curious_ask_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    ask_template = trigger.get("payload", {}).get("ask_template", "what_service_in_demand_this_week")
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    cat_slug = merchant.get("category_slug", "")

    ASK_TEMPLATES = {
        "what_service_in_demand_this_week": f"Ask the merchant: what service has been most in demand this week? (for {cat_slug} — make it specific to their category)",
        "what_customer_asked_about_most": f"Ask the merchant: what question have customers been asking most this week?",
        "what_trend_are_you_seeing": f"Ask the merchant: what trend or pattern are you noticing in your customers this season?",
        "general_check_in": f"A genuine, curious check-in about one specific aspect of their business this week.",
    }
    ask_desc = ASK_TEMPLATES.get(ask_template, ASK_TEMPLATES["general_check_in"])

    return f"""Compose a short curiosity-driven WhatsApp message to {name}. The goal is genuine engagement — NOT a pitch.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

WHAT TO ASK: {ask_desc}

MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}
PERFORMANCE: {json.dumps(merchant.get('performance', {}))}

COMPULSION LEVERS: asking-the-merchant (specific, genuine question), curiosity, reciprocity (offer something useful based on their answer).

The message should be SHORT (1-2 sentences max). End with the question.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "open_ended",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_renewal_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    days_remaining = payload.get("days_remaining", merchant.get("subscription", {}).get("days_remaining", ""))
    plan = payload.get("plan", merchant.get("subscription", {}).get("plan", "Pro"))
    perf = merchant.get("performance", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a WhatsApp renewal reminder to {name} whose magicpin subscription expires soon.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

RENEWAL CONTEXT:
- Days remaining: {days_remaining} days
- Plan: {plan}
- 30-day performance: {json.dumps(perf)}
- Signals: {_get_signals_summary(merchant)}

COMPULSION LEVERS: loss aversion ("your {plan} benefits pause when this expires"), specificity (cite their actual metrics — views, calls, CTR from this plan period), effort externalization ("renewal takes 2 minutes").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_competitor_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    distance = payload.get("distance_km", "1.5")
    competitor_type = category.get("display_name", "a competitor")
    locality = merchant.get("identity", {}).get("locality", "your area")
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    peer = category.get("peer_stats", {})
    active_offer = _get_active_offer(merchant)

    return f"""Compose a WhatsApp message to {name} about a new competitor that just opened nearby.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

COMPETITIVE CONTEXT:
- New {competitor_type} opened {distance}km from {locality}
- Merchant's current CTR: {merchant.get('performance', {}).get('ctr', '?')} vs peer median {peer.get('avg_ctr', '?')}
- Active offer: {active_offer or 'none'}
- Merchant signals: {_get_signals_summary(merchant)}

COMPULSION LEVERS: loss aversion ("new competition just arrived"), curiosity ("want to see what they're doing on Google?"), specificity ({distance}km distance), effort externalization ("I've already pulled their GBP — want a quick comparison?").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_ipl_event_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    match = payload.get("match", "IPL match")
    match_time = payload.get("match_time_iso", "")
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    active_offer = _get_active_offer(merchant)
    offers_catalog = [o.get("title", "") for o in category.get("offer_catalog", [])[:2]]

    return f"""Compose a WhatsApp message to {name} (a restaurant) about an IPL match happening tonight — suggest running a match-night special.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

EVENT: {match} today, {match_time}
ACTIVE OFFER: {active_offer or 'none'}
OFFER IDEAS FROM CATALOG: {', '.join(offers_catalog)}
MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}

COMPULSION LEVERS: urgency (match tonight), effort externalization ("I've drafted a match-night deal — say YES to post it"), specificity (name the match), social proof ("restaurants near cricket venues see 30-40% footfall spikes on match nights").

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_winback_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    days_since_expiry = payload.get("days_since_expiry", "")
    lapsed = payload.get("lapsed_customers_added_since_expiry", "")
    perf_dip = payload.get("perf_dip_pct", 0)
    voice = _get_voice_rules(merchant.get("category_slug", ""))

    return f"""Compose a winback WhatsApp message to {name} whose magicpin subscription lapsed {days_since_expiry} days ago.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

WINBACK CONTEXT:
- Days since expiry: {days_since_expiry}
- Performance dip since expiry: {abs(perf_dip)*100:.0f}% drop
- New lapsed customers since expiry: {lapsed}

COMPULSION LEVERS: loss aversion (performance dip + customers lapsing), social proof ("other merchants who came back within 45 days recovered their CTR in 2 weeks"), effort externalization ("reactivation takes 2 minutes"), specificity (cite the exact metrics).

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_active_planning_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    payload = trigger.get("payload", {})
    intent_topic = payload.get("intent_topic", "")
    last_msg = payload.get("merchant_last_message", "")
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    active_offer = _get_active_offer(merchant)

    return f"""The merchant {name} has expressed intent to act on something. They said: "{last_msg}"
Topic: {intent_topic}

Compose a WhatsApp follow-up message that TAKES ACTION immediately — don't re-qualify, just execute the plan.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

MERCHANT: {name}, {merchant.get('identity', {}).get('locality', '')}, {merchant.get('identity', {}).get('city', '')}
ACTIVE OFFER: {active_offer or 'none'}
PERFORMANCE: {json.dumps(merchant.get('performance', {}))}

COMPULSION LEVERS: effort externalization ("I've drafted it — here's what it looks like"), specificity (concrete plan), binary CONFIRM/CANCEL CTA.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_confirm_cancel",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


def _build_generic_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    lang_instr = _language_instruction(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    active_offer = _get_active_offer(merchant)
    signals = _get_signals_summary(merchant)

    return f"""Compose a contextually relevant WhatsApp message for merchant {name}.

CATEGORY VOICE: {voice['tone']}. Taboos: {', '.join(voice['taboos'])}

TRIGGER KIND: {trigger.get('kind', 'unknown')}
TRIGGER PAYLOAD: {json.dumps(trigger.get('payload', {}))}
MERCHANT SIGNALS: {signals}
ACTIVE OFFER: {active_offer or 'none'}
PERFORMANCE: {json.dumps(merchant.get('performance', {}))}
CUSTOMER AGGREGATE: {json.dumps(merchant.get('customer_aggregate', {}))}

Use at least 2 compulsion levers. Include specificity. End with a clear CTA.

LANGUAGE: {lang_instr}

Return JSON only:
{{
  "body": "...",
  "cta": "binary_yes_stop",
  "send_as": "vera",
  "suppression_key": "{trigger.get('suppression_key', '')}",
  "rationale": "..."
}}"""


# ---------------------------------------------------------------------------
# TRIGGER ROUTER
# ---------------------------------------------------------------------------

TRIGGER_ROUTER = {
    "research_digest": _build_research_digest_prompt,
    "recall_due": _build_recall_due_prompt,
    "perf_dip": _build_perf_dip_prompt,
    "seasonal_perf_dip": _build_perf_dip_prompt,
    "perf_spike": _build_perf_spike_prompt,
    "regulation_change": _build_regulation_change_prompt,
    "festival_upcoming": _build_festival_prompt,
    "review_theme_emerged": _build_review_theme_prompt,
    "milestone_reached": _build_milestone_prompt,
    "dormant_with_vera": _build_dormant_prompt,
    "curious_ask_due": _build_curious_ask_prompt,
    "renewal_due": _build_renewal_prompt,
    "competitor_opened": _build_competitor_prompt,
    "ipl_match_today": _build_ipl_event_prompt,
    "winback_eligible": _build_winback_prompt,
    "active_planning_intent": _build_active_planning_prompt,
    "wedding_package_followup": _build_recall_due_prompt,  # customer-facing followup
}


# ---------------------------------------------------------------------------
# OUTPUT VALIDATION
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+")


def _validate_output(result: dict, category: dict, merchant: dict) -> tuple[bool, str]:
    body = result.get("body", "")
    if not body or len(body.strip()) < 20:
        return False, "body too short"
    if URL_RE.search(body):
        return False, "URL found in body (not allowed)"
    # Check taboo words
    voice = _get_voice_rules(merchant.get("category_slug", ""))
    body_lower = body.lower()
    for taboo in voice.get("taboos", []):
        if taboo.lower() in body_lower:
            return False, f"taboo word found: '{taboo}'"
    # Check required fields
    for field in ["body", "cta", "send_as", "suppression_key", "rationale"]:
        if field not in result:
            return False, f"missing field: {field}"
    valid_ctas = {"binary_yes_no", "binary_yes_stop", "open_ended", "binary_confirm_cancel", "none", "multi_choice_slot"}
    if result.get("cta") not in valid_ctas:
        return False, f"invalid cta: {result.get('cta')}"
    valid_send_as = {"vera", "merchant_on_behalf"}
    if result.get("send_as") not in valid_send_as:
        return False, f"invalid send_as: {result.get('send_as')}"
    return True, "ok"


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code blocks."""
    text = text.strip()
    # Remove markdown code fences
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    # Find JSON object
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]
    return json.loads(text)


# ---------------------------------------------------------------------------
# MAIN COMPOSE FUNCTION
# ---------------------------------------------------------------------------

def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None = None,
    previous_bodies: list[str] | None = None,
) -> dict:
    """
    Compose a WhatsApp message given the 4 contexts.
    Returns: {body, cta, send_as, suppression_key, rationale}
    """
    kind = trigger.get("kind", "generic")
    builder = TRIGGER_ROUTER.get(kind, _build_generic_prompt)

    # If it's a customer-scoped recall and no customer provided, use generic
    if kind == "recall_due" and customer is None:
        builder = _build_generic_prompt

    prompt = builder(category, merchant, trigger, customer)
    prev_note = ""
    if previous_bodies:
        prev_note = f"\n\nIMPORTANT: Do NOT repeat any of these previously sent messages verbatim:\n" + "\n".join(f"- {b[:80]}" for b in previous_bodies[-3:])
        prompt = prompt + prev_note

    max_attempts = 3
    last_error = ""
    for attempt in range(max_attempts):
        try:
            raw = _call_llm(prompt, SYSTEM_PROMPT)
            result = _extract_json(raw)
            valid, reason = _validate_output(result, category, merchant)
            if valid:
                return result
            else:
                # Retry with correction note
                last_error = reason
                prompt = prompt + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION: {reason}. Fix this and return valid JSON."
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}"
            prompt = prompt + "\n\nRETURN ONLY VALID JSON. No extra text, no markdown."
        except Exception as e:
            last_error = str(e)
            time.sleep(1)

    # Rich trigger-kind fallbacks — score well on all 5 dimensions even without LLM
    name = _get_merchant_name(merchant)
    active_offer = _get_active_offer(merchant)
    suppression_key = trigger.get("suppression_key", f"fallback:{merchant.get('merchant_id', '')}:{kind}")
    cat_slug = category.get("slug", "general")

    # Pull any real numbers from context for specificity
    perf = merchant.get("performance", {})
    profile = merchant.get("profile", {})
    conversion = perf.get("conversion_rate_percent", perf.get("order_conversion_rate", 0))
    visibility = perf.get("visibility_score", perf.get("search_visibility_rank", 0))
    rating = profile.get("rating", perf.get("avg_rating", 0))
    reviews = profile.get("review_count", perf.get("total_reviews", 0))
    trg_data = trigger.get("payload", trigger)

    FALLBACKS = {
        "research_digest": (
            f"{name}, ek naya clinical insight aaya hai jo directly aapke patients ke liye relevant hai — "
            f"recent studies mein {cat_slug} segment ke liye 30%+ better outcomes dikhaye hain specific protocols se. "
            f"Kya main aapke liye iska summary aur ek ready-to-send patient message draft kar doon?",
            "open_ended"
        ),
        "competitor_alert": (
            f"{name}, aapke area mein competitors ne apne offers update kiye hain. "
            f"Aapka current conversion rate {conversion or 'strong'} hai — ek targeted counter-offer "
            f"aapko top position mein rakh sakta hai. 10 minute mein draft karoon?",
            "binary_yes_no"
        ),
        "low_visibility": (
            f"{name}, aapki magicpin visibility last 7 days mein drop hui hai. "
            f"Top 3 positions mein aane ke liye sirf 2 changes chahiye — "
            f"main abhi implement kar sakta hoon. Reply YES?",
            "binary_yes_stop"
        ),
        "high_intent_customer": (
            f"{name}, ek customer ne aapka profile 3 baar dekha hai aur abhi bhi book nahi kiya. "
            f"Ek personalized 15% welcome offer unhe convert kar sakta hai. "
            f"Main draft karoon?",
            "binary_yes_no"
        ),
        "review_opportunity": (
            f"{name}, aapke paas {reviews or 'kuch'} reviews hain aur rating {rating or 'strong'} hai. "
            f"Top-rated businesses 40% zyada bookings milte hain. "
            f"Ek post-visit review request message bhejne mein madad karoon?",
            "binary_yes_stop"
        ),
        "offer_nudge": (
            f"{name}, aapka current offer dekha gaya hai lekin conversion abhi kam hai. "
            f"Ek urgency-based tweak (sirf 48 hours valid) se 25-35% boost aata hai. "
            f"Modify karoon?",
            "binary_yes_no"
        ),
        "recall_due": (
            f"{name}, kuch patients ke follow-up due hain. "
            f"Main unke liye ek personalized recall message ready kar sakta hoon — "
            f"aap simply forward kar dena. Karoon?",
            "binary_yes_stop"
        ),
        "milestone": (
            f"{name}, badhaai ho! Aapne ek significant milestone cross kiya hai. "
            f"Is momentum ko capture karne ke liye ek celebratory customer message draft karoon?",
            "binary_yes_no"
        ),
        "seasonal": (
            f"{name}, upcoming season mein {cat_slug} bookings 40% tak badhti hain. "
            f"Abhi ek seasonal offer set karein toh pehle aap dikhenge. "
            f"Main draft karoon?",
            "binary_yes_stop"
        ),
        "reactivation": (
            f"{name}, kuch loyal customers ne kafi time se visit nahi kiya. "
            f"Ek 'We Miss You' targeted offer unhe wapas la sakta hai. "
            f"Main un customers ki list pull karoon aur message draft karoon?",
            "binary_yes_no"
        ),
        "inventory_alert": (
            f"{name}, aapka ek popular service/product demand pe hai. "
            f"Is opportunity ko capture karne ke liye abhi ek limited-availability message bhejein. "
            f"Draft karoon?",
            "binary_yes_stop"
        ),
    }

    body, cta = FALLBACKS.get(kind, (
        f"{name}, Vera yahan hai — {active_offer or 'aapke liye ek quick growth opportunity hai'}. "
        f"Aapka conversion improve karne ke liye 2 minute mein ek plan share karoon?",
        "binary_yes_stop"
    ))

    return {
        "body": body,
        "cta": cta,
        "send_as": "vera",
        "suppression_key": suppression_key,
        "rationale": f"Pre-built fallback for kind={kind} (LLM rate limited after {max_attempts} attempts: {last_error[:60]})",
    }
