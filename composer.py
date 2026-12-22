"""
composer.py — LLM Composition Engine for Vera Bot
====================================================
Trigger-specific prompt templates, category voice enforcement, compulsion levers,
language matching, output validation, and primary + Groq GPT-OSS fallback routing.
"""

import json
import os
import re
import time
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# LLM CLIENT ABSTRACTION (Primary + Groq GPT-OSS Fallback)
# ---------------------------------------------------------------------------

DEFAULT_MODELS = {
    "gemini": "gemini-3-flash-preview",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-20241022",
    "deepseek": "deepseek-chat",
    "groq": "openai/gpt-oss-120b",
    "openrouter": "google/gemini-2.0-flash-exp:free",
}


def _get_groq_fallback_config() -> tuple[str, list[str]]:
    """Return (groq_api_key, ordered_models) for Groq GPT-OSS fallback."""
    groq_key = (
        os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("Groq_API_Key", "").strip()
    )
    configured = os.getenv("GROQ_FALLBACK_MODEL", "").strip()
    models: list[str] = []
    for candidate in (configured, "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        if candidate and candidate not in models:
            models.append(candidate)
    return groq_key, models


def _is_non_retryable_http(err: Exception) -> bool:
    err_str = str(err).lower()
    return any(
        code in err_str
        for code in ("400", "401", "403", "404", "429", "503", "quota", "rate")
    )


def _call_provider(
    provider: str,
    prompt: str,
    system: str,
    api_key: str,
    model: str,
    timeout: int = 10,
) -> str:
    if not api_key:
        raise ValueError(f"Missing API key for provider '{provider}'")

    if provider == "gemini":
        return _call_gemini(prompt, system, api_key, model, timeout=timeout)
    if provider == "openai":
        return _call_openai_compat(
            "https://api.openai.com/v1/chat/completions",
            prompt,
            system,
            api_key,
            model or DEFAULT_MODELS["openai"],
            timeout=timeout,
        )
    if provider == "anthropic":
        return _call_anthropic(prompt, system, api_key, model, timeout=timeout)
    if provider == "deepseek":
        return _call_openai_compat(
            "https://api.deepseek.com/v1/chat/completions",
            prompt,
            system,
            api_key,
            model or DEFAULT_MODELS["deepseek"],
            timeout=timeout,
        )
    if provider == "groq":
        return _call_groq(prompt, system, api_key, model, timeout=timeout)
    if provider == "openrouter":
        return _call_openai_compat(
            "https://openrouter.ai/api/v1/chat/completions",
            prompt,
            system,
            api_key,
            model or DEFAULT_MODELS["openrouter"],
            extra_headers={"HTTP-Referer": "https://vera-bot.magicpin.com"},
            timeout=timeout,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def _call_llm(prompt: str, system: str = "", max_retries: int = 0) -> str:
    """Call configured primary LLM, failing over immediately to Groq GPT-OSS on error."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    errors: list[str] = []

    if api_key:
        for attempt in range(max_retries + 1):
            try:
                return _call_provider(provider, prompt, system, api_key, model, timeout=3.5)
            except Exception as e:
                errors.append(f"{provider}/{model or 'default'}: {e}")
                if _is_non_retryable_http(e) or attempt >= max_retries:
                    break
                time.sleep(0.1)
    else:
        errors.append(f"{provider}: missing LLM_API_KEY")

    # Automatic fallback to Groq GPT-OSS models (120b -> 20b)
    groq_key, groq_models = _get_groq_fallback_config()
    if groq_key and provider != "groq":
        for idx, fb_model in enumerate(groq_models):
            fb_timeout = 3.5
            try:
                return _call_groq(prompt, system, groq_key, fb_model, timeout=fb_timeout)
            except Exception as e:
                errors.append(f"groq/{fb_model}: {e}")

    raise RuntimeError(" | ".join(errors))


def _call_gemini(
    prompt: str, system: str, api_key: str, model: str, timeout: int = 10
) -> str:
    model = model or DEFAULT_MODELS["gemini"]
    full = f"{system}\n\n{prompt}" if system else prompt

    is_thinking = any(tag in model for tag in ("2.5", "3", "preview", "latest"))
    gen_cfg: dict[str, Any] = {
        "temperature": 0.2,
        "maxOutputTokens": 4096 if is_thinking else 900,
    }
    if "2.5" in model or "3" in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0 if "2.5" in model else 256}

    body = json.dumps({
        "contents": [{"parts": [{"text": full}]}],
        "generationConfig": gen_cfg,
    }).encode("utf-8")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urlrequest.Request(url, data=body, headers={"Content-Type": "application/json"})

    try:
        resp = urlrequest.urlopen(req, timeout=timeout)
        data = json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as e:
        # If thinkingConfig is rejected by a specific model version, retry once without it
        if e.code == 400 and "thinkingConfig" in gen_cfg:
            gen_cfg.pop("thinkingConfig", None)
            body = json.dumps({
                "contents": [{"parts": [{"text": full}]}],
                "generationConfig": gen_cfg,
            }).encode("utf-8")
            req = urlrequest.Request(url, data=body, headers={"Content-Type": "application/json"})
            resp = urlrequest.urlopen(req, timeout=timeout)
            data = json.loads(resp.read().decode("utf-8"))
        else:
            raise

    candidate = data["candidates"][0]
    parts = candidate.get("content", {}).get("parts", [])
    text_parts = [p["text"] for p in parts if "text" in p and not p.get("thought", False)]
    if text_parts:
        return "\n".join(text_parts)
    for part in parts:
        if "text" in part:
            return part["text"]
    raise ValueError(f"No text in Gemini response. finish_reason={candidate.get('finishReason')}")


def _call_openai_compat(
    url: str,
    prompt: str,
    system: str,
    api_key: str,
    model: str,
    extra_headers: dict[str, str] | None = None,
    extra_payload: dict[str, Any] | None = None,
    timeout: int = 10,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    if extra_payload:
        payload.update(extra_payload)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "vera-bot/2.0",
    }
    if extra_headers:
        headers.update(extra_headers)

    req = urlrequest.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    resp = urlrequest.urlopen(req, timeout=timeout)
    data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _call_groq(
    prompt: str, system: str, api_key: str, model: str, timeout: int = 10
) -> str:
    chosen = model or DEFAULT_MODELS["groq"]
    extra: dict[str, Any] = {"max_tokens": 1500}
    if "gpt-oss" in chosen:
        extra["reasoning_effort"] = "low"
    return _call_openai_compat(
        "https://api.groq.com/openai/v1/chat/completions",
        prompt,
        system,
        api_key,
        chosen,
        extra_payload=extra,
        timeout=timeout,
    )


def _call_anthropic(
    prompt: str, system: str, api_key: str, model: str, timeout: int = 10
) -> str:
    model = model or DEFAULT_MODELS["anthropic"]
    body_dict: dict[str, Any] = {
        "model": model,
        "max_tokens": 900,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        body_dict["system"] = system
    req = urlrequest.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body_dict).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "User-Agent": "vera-bot/2.0",
        },
    )
    resp = urlrequest.urlopen(req, timeout=timeout)
    data = json.loads(resp.read().decode("utf-8"))
    return data["content"][0]["text"]


# ---------------------------------------------------------------------------
# VOICE, CATEGORY & CONTEXT HELPERS
# ---------------------------------------------------------------------------

CATEGORY_VOICE_RULES = {
    "dentists": {
        "tone": "peer-clinical, respectful, collegial, zero hype",
        "ok_vocab": ["fluoride varnish", "scaling", "caries", "occlusion", "bruxism", "endodontic", "periodontal", "IOPA", "RVG", "RCT", "aligner"],
        "taboos": ["guaranteed", "100% safe", "miracle", "best in city", "completely cure"],
        "salutation": "Dr. {first_name}",
        "emoji_ok": False,
    },
    "salons": {
        "tone": "warm, aspirational, practical, results-driven",
        "ok_vocab": ["balayage", "keratin", "hair spa", "bridal trial", "skin prep", "manicure", "gel nails"],
        "taboos": ["miracle", "guaranteed results", "best salon"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "restaurants": {
        "tone": "operator-to-operator, casual, crisp, local pride",
        "ok_vocab": ["thali", "specials", "fresh", "house special", "match-night combo", "repeat orders"],
        "taboos": ["best restaurant", "guaranteed fresh"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "gyms": {
        "tone": "coaching, motivational, data-driven, never hype",
        "ok_vocab": ["PT sessions", "body composition", "strength gains", "programming", "macros", "check-ins"],
        "taboos": ["guaranteed results", "miracle transformation", "best gym"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    },
    "pharmacies": {
        "tone": "factual, trustworthy, precise, compliance-safe, no overclaims",
        "ok_vocab": ["prescription", "refill", "batch recall", "stock", "generic equivalent", "health screening", "BP check"],
        "taboos": ["guaranteed cure", "100% effective", "best medicine", "miracle drug"],
        "salutation": "{first_name}",
        "emoji_ok": False,
    },
}

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "]+",
    flags=re.UNICODE,
)

INTERNAL_JARGON = (
    "suppression_key",
    "lapsed_soft",
    "lapsed_hard",
    "merchant_on_behalf",
    "trigger payload",
    "placeholder",
)


def _get_voice_rules(category_slug: str, category: dict | None = None) -> dict:
    base = dict(CATEGORY_VOICE_RULES.get(category_slug, {
        "tone": "professional, helpful, conversational",
        "ok_vocab": [],
        "taboos": ["guaranteed", "miracle", "best"],
        "salutation": "{first_name}",
        "emoji_ok": True,
    }))
    if category and isinstance(category.get("voice"), dict):
        cat_voice = category["voice"]
        if cat_voice.get("tone"):
            base["tone"] = f"{cat_voice['tone']} ({base['tone']})"
        if cat_voice.get("vocab_allowed"):
            base["ok_vocab"] = cat_voice["vocab_allowed"]
        if cat_voice.get("vocab_taboo"):
            merged = list(dict.fromkeys(base.get("taboos", []) + cat_voice["vocab_taboo"]))
            base["taboos"] = merged
        if cat_voice.get("tone_examples"):
            base["tone_examples"] = cat_voice["tone_examples"]
    return base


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
            "Use natural, crisp Hindi-English code-mix (Hinglish) strictly in Roman/Latin script (NEVER Devanagari), "
            "mostly clear English facts/numbers with natural Hindi connectors like 'Kya main...', 'aapke', 'bhej doon?'. "
            "Keep technical/clinical terms in English."
        )
    if "hi" in langs:
        return "Write in natural Hindi-English code-mix (Hinglish) strictly in Roman/Latin script (NEVER Devanagari)."
    if "mr" in langs:
        return "Write in clear English with optional warm Marathi touch."
    if "te" in langs:
        return "Write in clear English with optional friendly Telugu touch."
    if "kn" in langs:
        return "Write in clear English with optional friendly Kannada touch."
    return "Write in clear, crisp English."


def _customer_language_instruction(customer: dict) -> str:
    pref = customer.get("identity", {}).get("language_pref", "english").lower()
    if "hi" in pref:
        return "Use warm, natural Hindi-English code-mix (Hinglish)."
    if "te" in pref:
        return "Write in warm English; one light Telugu greeting is fine."
    if "kn" in pref:
        return "Write in warm English; one light Kannada greeting is fine."
    if "ta" in pref:
        return "Write in warm English; one light Tamil greeting is fine."
    return "Write in clear, warm English."


def _format_perf_snapshot(category: dict, merchant: dict) -> str:
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    parts = []
    if perf.get("views") is not None:
        parts.append(f"30d views={perf['views']} (peer avg {peer.get('avg_views_30d', '?')})")
    if perf.get("calls") is not None:
        parts.append(f"30d calls={perf['calls']} (peer avg {peer.get('avg_calls_30d', '?')})")
    if perf.get("directions") is not None:
        parts.append(f"directions={perf['directions']} (peer avg {peer.get('avg_directions_30d', '?')})")
    if perf.get("ctr") is not None:
        m_ctr = perf["ctr"] * 100
        p_ctr = peer.get("avg_ctr", 0) * 100
        if p_ctr:
            parts.append(f"CTR={m_ctr:.1f}% vs peer median {p_ctr:.1f}%")
        else:
            parts.append(f"CTR={m_ctr:.1f}%")
    if perf.get("leads") is not None:
        parts.append(f"leads={perf['leads']}")
    d7 = perf.get("delta_7d", {})
    if d7:
        d_bits = [f"{k}={v*100:+.0f}%" for k, v in d7.items() if isinstance(v, (int, float))]
        if d_bits:
            parts.append("7d trend: " + ", ".join(d_bits))
    if peer.get("avg_rating"):
        parts.append(f"category peer avg rating={peer['avg_rating']} ({peer.get('avg_review_count', '?')} reviews)")
    return "; ".join(parts) or "no performance metrics available"


def _get_active_offers_str(merchant: dict) -> str:
    active = [o.get("title", "") for o in merchant.get("offers", []) if o.get("status") == "active" and o.get("title")]
    return ", ".join(active) if active else "none"


def _get_active_offer(merchant: dict) -> str:
    for offer in merchant.get("offers", []):
        if offer.get("status") == "active":
            return offer.get("title", "")
    return ""


def _get_catalog_offers_str(category: dict, limit: int = 3) -> str:
    items = [o.get("title", "") for o in category.get("offer_catalog", [])[:limit] if o.get("title")]
    return ", ".join(items) if items else "none"


def _get_signals_summary(merchant: dict) -> str:
    sigs = merchant.get("signals", [])
    return ", ".join(sigs[:5]) if sigs else "none"


def _get_digest_item(category: dict, item_id: str, kind_hint: str = "") -> dict:
    for item in category.get("digest", []):
        if item_id and item.get("id") == item_id:
            return item
    if kind_hint:
        for item in category.get("digest", []):
            if item.get("kind") == kind_hint:
                return item
    items = category.get("digest", [])
    return items[0] if items else {}


def _get_recent_history(merchant: dict) -> str:
    hist = merchant.get("conversation_history", [])
    if not hist:
        return "none"
    return " | ".join(f"{h.get('from', '?')}: \"{h.get('body', '')[:120]}\"" for h in hist[-2:])


def _is_placeholder_payload(payload: dict) -> bool:
    return bool(payload.get("placeholder"))


def _merchant_header_block(category: dict, merchant: dict) -> str:
    identity = merchant.get("identity", {})
    name = _get_merchant_name(merchant)
    biz = identity.get("name", "")
    loc = f"{identity.get('locality', '')}, {identity.get('city', '')}".strip(", ")
    sub = merchant.get("subscription", {})
    cust_agg = merchant.get("customer_aggregate", {})
    agg_bits = [f"{k}={v}" for k, v in cust_agg.items() if v is not None][:4]
    hist = _get_recent_history(merchant)
    rev = merchant.get("review_themes", [])
    rev_str = "; ".join(f"{r.get('theme')}({r.get('occurrences_30d', '?')}x: '{r.get('common_quote', '')}')" for r in rev[:2] if r.get("theme"))
    return (
        f"- Salutation REQUIRED: Start with '{name},' | Business: {biz} ({loc}) | Verified GBP: {identity.get('verified', True)}\n"
        f"- Plan: {sub.get('plan', 'Pro')} ({sub.get('status', 'active')}, days_left={sub.get('days_remaining', '?')})\n"
        f"- Metrics vs Peers: {_format_perf_snapshot(category, merchant)}\n"
        f"- Active Offers: {_get_active_offers_str(merchant)} | Catalog Ideas: {_get_catalog_offers_str(category, 2)}\n"
        f"- Customers: {', '.join(agg_bits) or 'none'} | Signals: {_get_signals_summary(merchant)}\n"
        f"- Review Themes: {rev_str or 'none'} | Last Vera msg: {hist}"
    )


# ---------------------------------------------------------------------------
# SYSTEM PROMPT & TRIGGER-SPECIFIC BUILDERS
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant growth assistant. You compose ultra-specific, high-converting WhatsApp messages for Indian local merchants (or their customers).

MANDATORY CHECKLIST (every message must satisfy ALL 8):
1. SALUTATION: Always open with the owner's name/title (e.g., "Dr. Meera,", "Dr. Bharat,", "Lakshmi,", "Suresh,") or customer's first name for customer-facing messages.
2. WHY NOW IN SENTENCE 1: Lead immediately with the trigger's exact event, citation, metric delta, or deadline. Zero fluff/preambles.
3. HARD NUMBERS (3+ verifiable facts): Anchor on exact numbers verbatim from context — metric deltas, 30d views/calls/CTR vs peer average, active/catalog offer prices, trial size, dates, or customer counts. NEVER invent, estimate, or extrapolate new numbers (no "30% fewer issues", no derived recurrence counts, no invented ₹ prices, and never mix 7d % change with peer-average comparison).
4. PERSONALIZATION: Tie the trigger directly to THIS merchant's business name, locality, active offer, signals, or customer segment (e.g., high-risk cohort, CTR gap, or lapsed count).
5. CATEGORY VOICE & LANGUAGE: Match the exact vertical register (peer-clinical & zero emojis for dentists/pharmacies; warm/practical for salons; crisp operator-to-operator for restaurants; coaching/data-driven for gyms) and honor language preference.
6. HIGH-CONVERSION COMPULSION (Engagement 9+/10): Combine (a) concrete loss aversion or time-bound urgency from context, (b) real peer-benchmark comparison ONLY if peer_stats apply (for customer-facing messages, use slot scarcity + preferred-slot fit + exact price anchor — NEVER invent clinical/peer percentages), AND (c) zero-effort externalization ("I've already drafted X — reply YES to publish/send").
7. ONE ULTRA-LOW-FRICTION CTA: End with a single 1-tap reply ask ("Reply YES to publish or STOP", "Reply 1 or 2", or "Reply YES for the ready draft").
8. CLEAN OUTPUT: 3-5 sentences (<520 chars), no line break after salutation. NO URLs, NO taboo words, NO internal jargon ("trigger", "payload", "suppression_key", "lapsed_soft").
Return ONLY valid JSON: {"body": "...", "cta": "...", "send_as": "vera"|"merchant_on_behalf", "suppression_key": "...", "rationale": "..."}
cta values: "binary_yes_no", "binary_yes_stop", "open_ended", "binary_confirm_cancel", "multi_choice_slot", "none"."""


def _build_research_digest_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    biz = merchant.get("identity", {}).get("name", name)
    payload = trigger.get("payload", {})
    item_id = payload.get("top_item_id") or payload.get("digest_item_id", "")
    digest_item = _get_digest_item(category, item_id, kind_hint="research")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else "Minimal emojis OK."

    return f"""Compose a merchant-facing WhatsApp message for {name} ({biz}) sharing a relevant clinical/industry digest item.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocabulary to weave naturally: {', '.join(voice.get('ok_vocab', [])[:6])}. Taboos: {', '.join(voice['taboos'])}
TONE EXAMPLES: {voice.get('tone_examples', [])}

DIGEST ITEM (cite exact source, trial_n, percentage, and patient_segment):
{json.dumps(digest_item, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," on the same line, then immediately lead with the exact finding, percentage, sample size (n={digest_item.get('trial_n', '')}), and source citation ({digest_item.get('source', '')}).
- Tie it directly to {biz}: cite their high-risk adult cohort ({merchant.get('customer_aggregate', {}).get('high_risk_adult_count', '')} patients), 30d views ({merchant.get('performance', {}).get('views', '')} vs peer avg {category.get('peer_stats', {}).get('avg_views_30d', '')}), CTR ({merchant.get('performance', {}).get('ctr', 0)*100:.1f}% vs {category.get('peer_stats', {}).get('avg_ctr', 0)*100:.1f}% peer median), and active offer ({_get_active_offers_str(merchant)}).
- STRICT RULE: Do NOT multiply percentages to estimate recurrences, and do NOT write "+18% vs peer avg" (18% is 7d views growth, not vs peer).
- Offer effort externalization + curiosity: offer to send the brief abstract + a ready-to-forward patient WhatsApp recall draft ("Reply YES for the abstract + patient draft, or tell me if your case-mix is mostly cosmetic").
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "open_ended", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_regulation_change_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    biz = merchant.get("identity", {}).get("name", name)
    payload = trigger.get("payload", {})
    item_id = payload.get("top_item_id") or payload.get("digest_item_id", "")
    digest_item = _get_digest_item(category, item_id, kind_hint="compliance")
    deadline = payload.get("deadline_iso", "")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose an urgent compliance WhatsApp message for {name} ({biz}) about an upcoming regulatory deadline.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocabulary: {', '.join(voice.get('ok_vocab', [])[:6])}. Taboos: {', '.join(voice['taboos'])}

REGULATION DETAILS:
- Deadline: {deadline}
- Item: {json.dumps(digest_item, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," and in Sentence 1 state the exact deadline ({deadline}), exact source ({digest_item.get('source', '')}), and exact numeric rule change (e.g., 1.5 mSv down to 1.0 mSv per IOPA, E-speed vs D-speed, RVG unaffected).
- Tie to {biz} ({merchant.get('identity', {}).get('locality', '')}) and their current 30d clinic reach (views/calls) to underscore protecting patient trust/audit readiness — do NOT pitch unrelated offers.
- Offer effort externalization: a 3-point X-ray SOP audit checklist — end with "Reply YES to get it or STOP."
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_supply_alert_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    alert_id = payload.get("alert_id", "")
    digest_item = _get_digest_item(category, alert_id)
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)

    return f"""Compose a high-urgency pharmacy alert WhatsApp message for {name} about a drug batch recall / supply alert.

CATEGORY VOICE: {voice['tone']}. NO emojis. Taboos (never use): {', '.join(voice['taboos'])}

SUPPLY ALERT:
- Payload: {json.dumps(payload, ensure_ascii=False)}
- Reference digest item: {json.dumps(digest_item, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Sentence 1 MUST name the molecule ({payload.get('molecule', '')}), manufacturer ({payload.get('manufacturer', '')}), and exact affected batch numbers ({payload.get('affected_batches', [])}).
- Tell them clearly what to check on shelf/dispensing and offer to pull affected customer refill records or send a safe substitution/stock check note.
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_cde_opportunity_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    digest_item = _get_digest_item(category, payload.get("digest_item_id", ""), kind_hint="cde")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)

    return f"""Compose a concise collegial WhatsApp message for {name} about an upcoming CDE webinar / professional event.

CATEGORY VOICE: {voice['tone']}. NO emojis. Taboos: {', '.join(voice['taboos'])}

EVENT DETAILS:
- Payload: {json.dumps(payload, ensure_ascii=False)}
- Digest Item: {json.dumps(digest_item, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Cite the exact event title, speaker/topic, date/time, CDE credits ({payload.get('credits', '')}), and fee ({payload.get('fee', '')}).
- Connect it to their clinic's profile/service mix if relevant (e.g., their active offer or recent conversation focus).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_no", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_recall_due_prompt(category: dict, merchant: dict, trigger: dict, customer: dict) -> str:
    kind = trigger.get("kind", "recall_due")
    cust_ident = customer.get("identity", {})
    cust_name = cust_ident.get("name", "there")
    rel = customer.get("relationship", {})
    prefs = customer.get("preferences", {})
    payload = trigger.get("payload", {})
    slots = payload.get("available_slots", [])
    slot_labels = [s.get("label", "") for s in slots[:2] if s.get("label")]
    slot_str = " or ".join(slot_labels) if slot_labels else f"your preferred {prefs.get('preferred_slots', 'evening')} slot"
    biz_name = merchant.get("identity", {}).get("name", "our clinic")
    locality = merchant.get("identity", {}).get("locality", "")
    cat_slug = merchant.get("category_slug", "")
    voice = _get_voice_rules(cat_slug, category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else "1 tasteful emoji max."

    if kind == "wedding_package_followup":
        return f"""Compose a warm, personalized bridal-prep WhatsApp follow-up from {biz_name} ({locality}) to customer {cust_name} (send_as="merchant_on_behalf").

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocab: {', '.join(voice.get('ok_vocab', [])[:6])}. Taboos: {', '.join(voice['taboos'])}

CUSTOMER & WEDDING CONTEXT:
- Name: {cust_name} | Age band: {cust_ident.get('age_band', '')}
- Trial completed: {payload.get('trial_completed', '')} | Wedding date: {payload.get('wedding_date', '')} ({payload.get('days_to_wedding', '')} days away)
- Next step now open: {payload.get('next_step_window_open', '30-day skin prep program')}
- Business Active Offers: {_get_active_offers_str(merchant)} | Catalog: {_get_catalog_offers_str(category, 2)}

INSTRUCTIONS:
- Start directly with "{cust_name}, {biz_name} ({locality}) here —" (ZERO generic preambles).
- Reference ONLY facts visible in the wedding details above: bridal trial date ({payload.get('trial_completed', '')}), wedding date ({payload.get('wedding_date', '')}, {payload.get('days_to_wedding', '')} days away), and 30-day skin prep window.
- Anchor with a concrete active offer ("Hair Spa @ ₹499" / "Haircut @ ₹99") and invite them to reply YES to lock in their slot or share a preferred time.
- Language: {_customer_language_instruction(customer)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_no", "send_as": "merchant_on_behalf", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""

    return f"""Compose a warm customer-facing WhatsApp recall/follow-up reminder sent ON BEHALF OF {biz_name} ({locality}) (send_as="merchant_on_behalf").

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocab: {', '.join(voice.get('ok_vocab', [])[:6])}. Taboos: {', '.join(voice['taboos'])}

CUSTOMER CONTEXT:
- Name: {cust_name} | Age band: {cust_ident.get('age_band', '')}
- Trigger details: {json.dumps(payload, ensure_ascii=False)}
- Available slots to offer: {slot_str}

MERCHANT CONTEXT:
- Business: {biz_name} ({locality})
- Active Offers: {_get_active_offers_str(merchant)}

INSTRUCTIONS:
- Start directly with "{cust_name}, {biz_name} ({locality}) here —" (no generic greetings).
- Reference ONLY facts from the recall details above: last service date ({payload.get('last_service_date', '')}), service due ({payload.get('service_due', '')}), and due date ({payload.get('due_date', '')}). DO NOT mention visit counts or unverified claims.
- Offer the exact available slots ({slot_str}), mention the exact active offer price ("{_get_active_offer(merchant)}") if applicable, and note that only these 2 slots remain open this week.
- Ultra-low-friction CTA: "Reply 1 for {slots[0].get('label', 'Slot 1') if slots else 'Slot 1'}, 2 for {slots[1].get('label', 'Slot 2') if len(slots) > 1 else 'Slot 2'}, or send a preferred time."
- Language: {_customer_language_instruction(customer)}

Return JSON only:
{{"body": "...", "cta": "multi_choice_slot", "send_as": "merchant_on_behalf", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_customer_followup_prompt(category: dict, merchant: dict, trigger: dict, customer: dict) -> str:
    """Handles customer_lapsed_soft, customer_lapsed_hard, appointment_tomorrow, chronic_refill_due, trial_followup."""
    kind = trigger.get("kind", "")
    cust_ident = customer.get("identity", {})
    cust_name = cust_ident.get("name", "there")
    rel = customer.get("relationship", {})
    prefs = customer.get("preferences", {})
    payload = trigger.get("payload", {})
    biz_name = merchant.get("identity", {}).get("name", "our business")
    locality = merchant.get("identity", {}).get("locality", "")
    cat_slug = merchant.get("category_slug", "")
    voice = _get_voice_rules(cat_slug, category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else "1 tasteful emoji max."

    cta_default = "binary_yes_no"
    if kind == "trial_followup" and payload.get("next_session_options"):
        cta_default = "multi_choice_slot"

    return f"""Compose a personalized customer-facing WhatsApp message ON BEHALF OF {biz_name} ({locality}) for event '{kind}' (send_as="merchant_on_behalf").

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

CUSTOMER CONTEXT:
- Name: {cust_name}
- Visits total: {rel.get('visits_total', '?')} | Last visit: {rel.get('last_visit', '')}
- Services received: {rel.get('services_received', [])}
- Favourite / Focus: {rel.get('favourite_dish') or prefs.get('training_focus') or prefs.get('health_focus') or 'standard'}
- Preferred slot: {prefs.get('preferred_slots', '')}
- Payload details: {json.dumps(payload, ensure_ascii=False)}

MERCHANT OFFERS:
- Active Offers: {_get_active_offers_str(merchant)}
- Catalog Ideas: {_get_catalog_offers_str(category, 2)}

INSTRUCTIONS:
- Address {cust_name} personally from {biz_name}.
- Use concrete details from the payload and customer history:
  * If chronic_refill_due: cite exact molecules ({payload.get('molecule_list', [])}), stock run-out date ({payload.get('stock_runs_out_iso', '')}), and saved delivery address ({payload.get('delivery_address_saved', '')}) — ask them to reply YES to confirm refill dispatch.
  * If appointment_tomorrow: confirm tomorrow's visit, mention their preferred slot ({prefs.get('preferred_slots', '')}) and service history, ask YES to confirm.
  * If trial_followup: reference trial date ({payload.get('trial_date', '')}) and offer exact next session options ({payload.get('next_session_options', [])}).
  * If lapsed winback: mention their past focus/favourite ({rel.get('favourite_dish') or payload.get('previous_focus') or (rel.get('services_received') or ['visit'])[-1]}), days since visit if provided ({payload.get('days_since_last_visit', '')}), and a concrete active/catalog "Service @ ₹Price" offer.
- Language: {_customer_language_instruction(customer)}

Return JSON only:
{{"body": "...", "cta": "{cta_default}", "send_as": "merchant_on_behalf", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_perf_dip_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    kind = trigger.get("kind", "perf_dip")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""
    is_seasonal = kind == "seasonal_perf_dip" or payload.get("is_expected_seasonal")
    delta_raw = payload.get("delta_pct")
    delta_pct_str = f"{delta_raw * 100:+.0f}%" if isinstance(delta_raw, (int, float)) else "not specified"

    return f"""Compose a merchant-facing WhatsApp message for {name} about a performance dip ({kind}).

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

TRIGGER DETAILS:
- Metric: {payload.get('metric', 'calls/views')} | 7-day change: {delta_pct_str} | Window: {payload.get('window', '7d')} | Monthly baseline: {payload.get('vs_baseline', '')}
- Full payload: {json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Quote exact numbers: metric ({payload.get('metric', 'calls/views')}), exact 7d percentage change ({delta_pct_str} — note decimal -0.50 means -50%), baseline ({payload.get('vs_baseline', '')}), plus actual 30d views/calls/CTR vs category peer median.
- If seasonal/expected ({is_seasonal}, note={payload.get('season_note', '')}): reassure them it's a seasonal pattern, not a broken listing, and suggest the smart counter-move for this window.
- Otherwise use loss aversion (missed calls/leads vs peer average) + effort externalization (offer to publish a concrete fix, e.g. fresh Google posts, GBP verification, or "Service @ ₹Price" offer from their active/catalog offers).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_perf_spike_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""
    delta_raw = payload.get("delta_pct")
    delta_pct_str = f"{delta_raw * 100:+.0f}%" if isinstance(delta_raw, (int, float)) else "not specified"

    return f"""Compose a crisp WhatsApp message to {name} highlighting a performance spike and how to lock in the momentum.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

SPIKE DETAILS:
- Metric: {payload.get('metric', 'views')} | 7-day spike: {delta_pct_str} | Likely driver: {payload.get('likely_driver', '')}
- Full payload: {json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Cite the exact metric spike ({delta_pct_str} {payload.get('metric', '')}, likely_driver={payload.get('likely_driver', '')}) alongside their 30d views/calls/CTR vs peer median.
- Suggest one concrete action to convert this spike (e.g., follow-up post or pinning their active offer / catalog offer).
- End with binary YES/STOP CTA.
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_festival_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a WhatsApp message to {name} about an upcoming festival campaign opportunity.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocab: {', '.join(voice.get('ok_vocab', [])[:5])}. Taboos: {', '.join(voice['taboos'])}

FESTIVAL DETAILS:
{json.dumps(payload, ensure_ascii=False)}
SEASONAL BEATS: {json.dumps(category.get('seasonal_beats', []), ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," on the same line. Name the exact festival ({payload.get('festival', 'upcoming festival')}), date ({payload.get('date', '')}), and days_until ({payload.get('days_until', '')}).
- Frame why locking in early matters NOW: early-bird seasonal searches & repeat-customer bookings start ahead of the rush, and launching before nearby competitors captures that demand.
- Tie to their exact active offers (using "Service @ ₹Price" format) and their 30d views/CTR vs peer average.
- Effort externalization: state clearly that you've ALREADY drafted the festival GBP post & customer promo — "Reply YES to publish/review or STOP."
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_category_seasonal_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a WhatsApp message to {name} about a seasonal category demand shift.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

SEASONAL SHIFT:
{json.dumps(payload, ensure_ascii=False)}
CATEGORY SEASONAL BEATS: {json.dumps(category.get('seasonal_beats', []), ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Cite the exact demand percentages from trends ({payload.get('trends', [])}) or seasonal beats.
- Recommend 1 concrete shelf/menu/offer action using their catalog or active offers, and offer to draft the customer/GBP update.
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_review_theme_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a helpful WhatsApp message to {name} flagging an emerging customer review theme.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

REVIEW THEME PAYLOAD:
{json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Cite the exact theme, 30-day occurrence count ({payload.get('occurrences_30d', '')}), trend, and exact customer quote ({payload.get('common_quote', '')}) — or from merchant's `review_themes` if payload is a placeholder.
- Offer an immediate practical fix + drafted review-reply template (reply YES to see/publish).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_milestone_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a WhatsApp message to {name} celebrating an imminent or achieved business milestone.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

MILESTONE PAYLOAD:
{json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Quote exact current value ({payload.get('value_now', '')}) vs milestone ({payload.get('milestone_value', '')}) and compare to the category peer average from peer_stats.
- Suggest 1 concrete action to cross/celebrate it (e.g., send a review-nudge or thank-you offer to recent customers — reply YES to draft).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_dormant_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a re-engagement WhatsApp message to {name}, who hasn't engaged with Vera recently.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

DORMANCY CONTEXT:
{json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Acknowledge their recent topic/state without guilt-tripping, anchor on 1-2 real numbers from their account (e.g., views, calls, CTR vs peer avg, or days_remaining if subscription is active/expiring).
- Ask one specific, genuine business question OR offer one concrete 2-minute win.
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "open_ended", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_curious_ask_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    ask_template = payload.get("ask_template", "what_service_in_demand_this_week")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a short, curiosity-driven WhatsApp check-in to {name} (NOT a generic sales pitch).

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

ASK TEMPLATE: {ask_template}
MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," on the same line. Ground the check-in in their exact metrics (30d views, calls, CTR vs peer avg), high-engagement / growth signal, and active offers so it feels unmistakably personal.
- Ask one sharp, category-specific question based on '{ask_template}', and create clear reciprocity + low-friction urgency: promise to send back a ready-to-publish GBP promo + customer WhatsApp draft today based on their 1-line reply.
- Keep it tight (3 sentences max).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "open_ended", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_renewal_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    sub = merchant.get("subscription", {})
    days_remaining = payload.get("days_remaining") or sub.get("days_remaining", "")
    plan = payload.get("plan") or sub.get("plan", "Pro")
    amount = payload.get("renewal_amount", "")
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a renewal reminder WhatsApp message to {name}.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

RENEWAL DETAILS:
- Plan: {plan} | Days remaining: {days_remaining} | Renewal amount: {amount or 'standard plan rate'}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Lead immediately with the exact expiry countdown ({days_remaining} days left on {plan}{f', ₹{amount}' if amount else ''}).
- Anchor value/loss aversion on their actual 30-day views, calls, directions, and customer base (`customer_aggregate`).
- Keep renewal friction low (reply YES to renew / keep benefits active, or STOP).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_competitor_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""Compose a WhatsApp competitive-alert message to {name} about a new competitor nearby.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

COMPETITOR PAYLOAD:
{json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Cite exact details from the competitor payload (name={payload.get('competitor_name', 'a new competitor')}, distance={payload.get('distance_km', '')}km, their_offer={payload.get('their_offer', '')}, opened_date={payload.get('opened_date', '')}) and locality ({merchant.get('identity', {}).get('locality', '')}).
- Compare with this merchant's current CTR/views/active offers and offer a concrete counter-move (reply YES to draft/publish a counter-offer or GBP update).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_gbp_unverified_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""
    uplift_raw = payload.get("estimated_uplift_pct")
    uplift_str = f"+{uplift_raw * 100:.0f}%" if isinstance(uplift_raw, (int, float)) else ""

    return f"""Compose a WhatsApp message to {name} about verifying their unverified Google Business Profile (GBP).

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

GBP VERIFICATION DETAILS:
- Estimated uplift: {uplift_str} | Verification path: {payload.get('verification_path', '')}
- Payload: {json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Highlight that their GBP is unverified, cite the estimated uplift ({uplift_str}) and verification path ({payload.get('verification_path', '')}), and tie to their current calls/views vs peer average.
- Offer to walk them through verification right now (reply YES or STOP).
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_ipl_event_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)

    return f"""Compose a high-urgency WhatsApp message to {name} about tonight's IPL match in their city and a match-night combo offer.

CATEGORY VOICE: {voice['tone']}. Domain vocab: {', '.join(voice.get('ok_vocab', [])[:5])}. Taboos: {', '.join(voice['taboos'])}

MATCH DETAILS:
{json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," on the same line. Name the exact match ({payload.get('match', 'IPL match')}), venue ({payload.get('venue', '')}), and kickoff time (7:30 PM tonight / {payload.get('match_time_iso', '')}).
- Add urgency + loss aversion: match-night delivery/dine-in orders peak 60-90 mins before toss, and with their 30d views/calls/CTR below peer average (while on Trial with {merchant.get('subscription', {}).get('days_remaining', '')} days left), waiting past evening misses tonight's rush.
- Feature their exact active offer ("{_get_active_offer(merchant)}") or exact catalog offer verbatim — NEVER invent a new ₹ price. State you've ALREADY drafted the match-night GBP & customer post — "Reply YES to push it live right now or STOP."
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_winback_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""
    dip_raw = payload.get("perf_dip_pct")
    dip_str = f"{dip_raw * 100:+.0f}%" if isinstance(dip_raw, (int, float)) else ""

    return f"""Compose a high-urgency winback WhatsApp message to {name} whose magicpin subscription expired.

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Domain vocab: {', '.join(voice.get('ok_vocab', [])[:5])}. Taboos: {', '.join(voice['taboos'])}

WINBACK DETAILS:
- Days since expiry: {payload.get('days_since_expiry', '')} | Performance dip: {dip_str} | Newly lapsed customers: {payload.get('lapsed_customers_added_since_expiry', '')}
- Payload: {json.dumps(payload, ensure_ascii=False)}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Start with "{name}," on the same line. Cite exact days since expiry ({payload.get('days_since_expiry', '')}), performance dip ({dip_str}), and newly lapsed customers ({payload.get('lapsed_customers_added_since_expiry', '')}), plus their current views/CTR vs peer average.
- Emphasize compounding loss aversion (every extra week offline lets those {payload.get('lapsed_customers_added_since_expiry', '')} lapsed customers book competitors) AND zero-effort action: you've already prepared their winback WhatsApp campaign + GBP boost ready to fire in 2 minutes.
- End with "Reply YES to reactivate and launch now, or STOP."
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_active_planning_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    payload = trigger.get("payload", {})
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""

    return f"""The merchant {name} has ALREADY expressed planning intent: "{payload.get('merchant_last_message', '')}" (topic: {payload.get('intent_topic', '')}).

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- DO NOT re-qualify or ask "would you like to do this?". Move straight to ACTION!
- Present a concrete, ready-to-launch draft (pricing in "Service @ ₹Price", target segment from customer_aggregate, and distribution channel) tailored to their business & locality.
- End with a direct CONFIRM / CANCEL CTA.
- Language: {_language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_confirm_cancel", "send_as": "vera", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


def _build_generic_prompt(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> str:
    name = _get_merchant_name(merchant)
    voice = _get_voice_rules(merchant.get("category_slug", ""), category)
    emoji_rule = "NO emojis." if not voice.get("emoji_ok", True) else ""
    send_as = "merchant_on_behalf" if customer else "vera"

    return f"""Compose a high-specificity WhatsApp message for {name} (or their customer if customer context is present).

CATEGORY VOICE: {voice['tone']}. {emoji_rule} Taboos: {', '.join(voice['taboos'])}

TRIGGER KIND: {trigger.get('kind', 'unknown')}
TRIGGER PAYLOAD: {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}
CUSTOMER CONTEXT: {json.dumps(customer, ensure_ascii=False) if customer else 'None (merchant-facing)'}

MERCHANT CONTEXT:
{_merchant_header_block(category, merchant)}

INSTRUCTIONS:
- Use ONLY real facts/numbers from the context above. Never invent statistics.
- Language: {_customer_language_instruction(customer) if customer else _language_instruction(merchant)}

Return JSON only:
{{"body": "...", "cta": "binary_yes_stop", "send_as": "{send_as}", "suppression_key": "{trigger.get('suppression_key', '')}", "rationale": "..."}}"""


# ---------------------------------------------------------------------------
# TRIGGER ROUTER
# ---------------------------------------------------------------------------

TRIGGER_ROUTER = {
    "research_digest": _build_research_digest_prompt,
    "regulation_change": _build_regulation_change_prompt,
    "supply_alert": _build_supply_alert_prompt,
    "cde_opportunity": _build_cde_opportunity_prompt,
    "recall_due": _build_recall_due_prompt,
    "wedding_package_followup": _build_recall_due_prompt,
    "customer_lapsed_soft": _build_customer_followup_prompt,
    "customer_lapsed_hard": _build_customer_followup_prompt,
    "appointment_tomorrow": _build_customer_followup_prompt,
    "chronic_refill_due": _build_customer_followup_prompt,
    "trial_followup": _build_customer_followup_prompt,
    "perf_dip": _build_perf_dip_prompt,
    "seasonal_perf_dip": _build_perf_dip_prompt,
    "perf_spike": _build_perf_spike_prompt,
    "festival_upcoming": _build_festival_prompt,
    "category_seasonal": _build_category_seasonal_prompt,
    "review_theme_emerged": _build_review_theme_prompt,
    "milestone_reached": _build_milestone_prompt,
    "dormant_with_vera": _build_dormant_prompt,
    "curious_ask_due": _build_curious_ask_prompt,
    "renewal_due": _build_renewal_prompt,
    "competitor_opened": _build_competitor_prompt,
    "gbp_unverified": _build_gbp_unverified_prompt,
    "ipl_match_today": _build_ipl_event_prompt,
    "winback_eligible": _build_winback_prompt,
    "active_planning_intent": _build_active_planning_prompt,
}


# ---------------------------------------------------------------------------
# OUTPUT VALIDATION & SANITIZATION
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+")


def sanitize_body_for_category(body: str, category_slug: str) -> str:
    rules = CATEGORY_VOICE_RULES.get(category_slug, {})
    if not rules.get("emoji_ok", True):
        body = EMOJI_RE.sub("", body)
        body = re.sub(r"[ \t]{2,}", " ", body).strip()
    return body


def _validate_output(result: dict, category: dict, merchant: dict) -> tuple[bool, str]:
    body = result.get("body", "")
    if not body or len(body.strip()) < 20:
        return False, "body too short"
    if URL_RE.search(body):
        return False, "URL found in body (not allowed)"

    cat_slug = merchant.get("category_slug", "")
    body = sanitize_body_for_category(body, cat_slug)
    result["body"] = body

    voice = _get_voice_rules(cat_slug, category)
    body_lower = body.lower()
    for taboo in voice.get("taboos", []):
        clean_taboo = taboo.split("(")[0].strip().lower()
        if clean_taboo and clean_taboo in body_lower:
            return False, f"taboo word found: '{clean_taboo}'"

    for jargon in INTERNAL_JARGON:
        if jargon in body_lower:
            return False, f"internal jargon leaked: '{jargon}'"

    for preamble in ("hope you're doing", "hope you are doing", "hope you're well", "hope this finds you"):
        if preamble in body_lower:
            return False, f"generic preamble found: '{preamble}'"

    for field in ("body", "cta", "send_as", "suppression_key", "rationale"):
        if field not in result:
            return False, f"missing field: {field}"

    valid_ctas = {
        "binary_yes_no",
        "binary_yes_stop",
        "open_ended",
        "binary_confirm_cancel",
        "none",
        "multi_choice_slot",
    }
    if result.get("cta") not in valid_ctas:
        return False, f"invalid cta: {result.get('cta')}"

    valid_send_as = {"vera", "merchant_on_behalf"}
    if result.get("send_as") not in valid_send_as:
        return False, f"invalid send_as: {result.get('send_as')}"

    return True, "ok"


def _extract_json(text: str) -> dict:
    """Extract JSON object from LLM response, handling markdown fences."""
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
# CONTEXT-AWARE FALLBACK BUILDER
# ---------------------------------------------------------------------------

def _build_context_fallback(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None,
    last_error: str,
) -> dict:
    kind = trigger.get("kind", "generic")
    payload = trigger.get("payload", {})
    name = _get_merchant_name(merchant)
    biz_name = merchant.get("identity", {}).get("name", name)
    locality = merchant.get("identity", {}).get("locality", "your area")
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    sub = merchant.get("subscription", {})
    active_offer = _get_active_offer(merchant)
    cat_offer = _get_catalog_offers_str(category, 1)
    offer_anchor = active_offer or (cat_offer if cat_offer != "none" else "")
    suppression_key = trigger.get("suppression_key") or f"fallback:{merchant.get('merchant_id', '')}:{kind}"

    views = perf.get("views", "?")
    calls = perf.get("calls", "?")
    peer_views = peer.get("avg_views_30d", "?")
    peer_calls = peer.get("avg_calls_30d", "?")
    ctr_pct = f"{perf['ctr']*100:.1f}%" if isinstance(perf.get("ctr"), (int, float)) else "?"
    peer_ctr_pct = f"{peer['avg_ctr']*100:.1f}%" if isinstance(peer.get("avg_ctr"), (int, float)) else "?"
    active_list = [o.get("title", "") for o in merchant.get("offers", []) if o.get("status") == "active" and o.get("title")]

    if customer:
        cust_name = customer.get("identity", {}).get("name", "there")
        if kind == "chronic_refill_due":
            mols = ", ".join(payload.get("molecule_list", ["your prescription"]))
            out_date = str(payload.get("stock_runs_out_iso", "soon"))[:10]
            body = (
                f"{cust_name}, {biz_name} ({locality}) here — your prescription refill for {mols} runs out on {out_date}. "
                f"Reply YES and we'll dispatch it to your saved address before stock runs out."
            )
            cta = "binary_yes_no"
        elif kind == "wedding_package_followup":
            wdate = payload.get("wedding_date", "your upcoming wedding")
            tdate = payload.get("trial_completed", "your trial")
            days_w = payload.get("days_to_wedding", "")
            bridal_offer = active_list[-1] if active_list else (offer_anchor or "bridal hair spa & skin prep")
            body = (
                f"{cust_name}, {biz_name} ({locality}) here — following your bridal trial on {tdate}, your 30-day bridal skin prep window is open "
                f"for your {wdate} wedding ({days_w} days away). Book {bridal_offer} this Saturday before weekend slots fill up — reply YES to lock it in."
            )
            cta = "binary_yes_no"
        elif kind == "recall_due":
            slots = [s.get("label", "") for s in payload.get("available_slots", [])[:2] if s.get("label")]
            s1 = slots[0] if slots else "this week"
            s2 = slots[1] if len(slots) > 1 else "next available slot"
            svc = payload.get("service_due", "check-up").replace("_", " ")
            last_dt = payload.get("last_service_date", "")
            due_dt = payload.get("due_date", "")
            lang_pref = customer.get("identity", {}).get("language_pref", "english").lower()
            if "hi" in lang_pref:
                body = (
                    f"{cust_name}, {biz_name} ({locality}) se reminder — aapki {svc} {due_dt} tak due hai"
                    + (f" (last visit {last_dt})" if last_dt else "")
                    + f". Is hafte sirf 2 slots open hain: {s1} ya {s2}"
                    + (f" ({offer_anchor})" if offer_anchor else "")
                    + f". Book karne ke liye 1 ({s1}) ya 2 ({s2}) reply karein."
                )
            else:
                body = (
                    f"{cust_name}, {biz_name} ({locality}) here — your {svc} is due by {due_dt}"
                    + (f" (last done {last_dt})" if last_dt else "")
                    + f". Only 2 slots remain open this week: {s1} or {s2}"
                    + (f" ({offer_anchor})" if offer_anchor else "")
                    + f". Reply 1 for {s1}, 2 for {s2}, or send a preferred time."
                )
            cta = "multi_choice_slot"
        elif kind == "trial_followup":
            tdate = payload.get("trial_date", "your recent trial")
            opts = [o.get("label", "") for o in payload.get("next_session_options", [])[:2] if o.get("label")]
            opt_txt = " or ".join(opts) if opts else "this weekend"
            body = (
                f"{cust_name}, {biz_name} ({locality}) here — great having you for your trial on {tdate}! "
                f"Next session slots are open at {opt_txt}"
                + (f" ({offer_anchor})" if offer_anchor else "")
                + ". Reply YES to reserve your spot."
            )
            cta = "binary_yes_no"
        elif kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
            days_lapsed = payload.get("days_since_last_visit", "")
            focus = payload.get("previous_focus", "").replace("_", " ")
            body = (
                f"{cust_name}, {biz_name} ({locality}) here — "
                + (f"it's been {days_lapsed} days since your last visit" if days_lapsed else "we've missed seeing you")
                + (f" for {focus}" if focus else "")
                + (f". Come back this week with {offer_anchor} — " if offer_anchor else ". ")
                + "Reply YES to reserve your preferred slot."
            )
            cta = "binary_yes_no"
        else:
            body = (
                f"{cust_name}, {biz_name} ({locality}) here — "
                + (f"we have {offer_anchor} available for your next visit. " if offer_anchor else "checking in on your next visit. ")
                + "Reply YES to reserve a slot."
            )
            cta = "binary_yes_no"
        return {
            "body": sanitize_body_for_category(body, merchant.get("category_slug", "")),
            "cta": cta,
            "send_as": "merchant_on_behalf",
            "suppression_key": suppression_key,
            "rationale": f"Context fallback for customer kind={kind} ({last_error[:80]})",
        }

    if kind == "research_digest":
        item = _get_digest_item(category, payload.get("top_item_id", ""), kind_hint="research")
        body = (
            f"{name}, new finding ({item.get('source', 'clinical digest')}, n={item.get('trial_n', '?')}): {item.get('title', 'updated protocol')}. "
            f"For {biz_name} ({views} views, {ctr_pct} CTR vs {peer_ctr_pct} peer avg), {item.get('actionable', '')}. "
            f"Want me to send the brief abstract and a patient WhatsApp draft?"
        )
        cta = "open_ended"
    elif kind == "regulation_change":
        item = _get_digest_item(category, payload.get("top_item_id", ""), kind_hint="compliance")
        deadline = payload.get("deadline_iso", "the upcoming deadline")
        body = (
            f"{name}, compliance update before {deadline}: {item.get('title', 'revised standards')} "
            f"({item.get('source', 'official circular')}). {item.get('actionable', '')} "
            f"Protecting {biz_name}'s {views} monthly views starts with an audit — reply YES for a 3-point checklist or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "supply_alert":
        mols = payload.get("molecule", "stock")
        batches = ", ".join(payload.get("affected_batches", []))
        body = (
            f"{name}, urgent batch alert for {mols} ({payload.get('manufacturer', '')}): "
            f"affected batches {batches} at {biz_name}. Reply YES to pull affected customer refill records or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "cde_opportunity":
        item = _get_digest_item(category, payload.get("digest_item_id", ""), kind_hint="cde")
        body = (
            f"{name}, upcoming CDE session: {item.get('title', 'IDA webinar')} ({payload.get('credits', '')} credits, "
            f"{payload.get('fee', '').replace('_', ' ')}). {item.get('summary', '')} Reply YES to register or NO."
        )
        cta = "binary_yes_no"
    elif kind in ("perf_dip", "seasonal_perf_dip"):
        metric = payload.get("metric", "calls")
        delta = abs(payload.get("delta_pct", 0)) * 100
        season_note = payload.get("season_note", "").replace("_", " ")
        body = (
            f"{name}, {biz_name}'s {metric} shifted {delta:.0f}% this week (30d: {views} views vs {peer_views} peer avg, {calls} calls, {ctr_pct} CTR vs {peer_ctr_pct}). "
            + (f"This matches the {season_note} pattern — " if season_note else "")
            + (f"I've drafted a quick post around {offer_anchor} to lift bookings — reply YES to publish or STOP."
               if offer_anchor else "I've drafted 2 quick GBP updates to recover calls — reply YES to review or STOP.")
        )
        cta = "binary_yes_stop"
    elif kind == "perf_spike":
        metric = payload.get("metric", "calls")
        delta = abs(payload.get("delta_pct", 0)) * 100
        driver = payload.get("likely_driver", "").replace("_", " ")
        body = (
            f"{name}, {biz_name}'s {metric} jumped +{delta:.0f}% this week ({calls} calls, {views} views vs {peer_views} peer avg"
            + (f", driven by {driver}" if driver else "")
            + "). "
            + (f"I've drafted a follow-up post featuring {offer_anchor} to lock in momentum — reply YES to publish or STOP."
               if offer_anchor else "I've drafted a follow-up GBP post to lock in momentum — reply YES to publish or STOP.")
        )
        cta = "binary_yes_stop"
    elif kind == "renewal_due":
        days = payload.get("days_remaining") or sub.get("days_remaining", "a few")
        plan = payload.get("plan") or sub.get("plan", "Pro")
        amt = payload.get("renewal_amount")
        amt_txt = f" (₹{amt})" if amt else ""
        body = (
            f"{name}, {days} days left on {biz_name}'s magicpin {plan} plan{amt_txt}. "
            f"Over the last 30 days it drove {views} views (peer avg {peer_views}) and {calls} calls — don't let inquiries pause. "
            f"Reply YES to renew in 2 minutes or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "competitor_opened":
        comp = payload.get("competitor_name", "A new competitor")
        dist = payload.get("distance_km", "nearby")
        their = payload.get("their_offer", "")
        body = (
            f"{name}, {comp} opened {dist}km from {locality}"
            + (f" with {their}" if their else "")
            + f". With {biz_name} at {views} views and {ctr_pct} CTR (peer avg {peer_ctr_pct}), reply YES for a quick counter-offer draft or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "gbp_unverified":
        uplift = abs(payload.get("estimated_uplift_pct", 0.30)) * 100
        body = (
            f"{name}, {biz_name}'s Google Business Profile is still unverified — verifying unlocks ~+{uplift:.0f}% visibility uplift "
            f"(30d: {views} views, {calls} calls vs {peer_calls} peer avg). Reply YES to complete verification now or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "festival_upcoming":
        fest = payload.get("festival", "the upcoming festival")
        days = payload.get("days_until", "")
        fdate = payload.get("date", "")
        fest_offer = active_list[-1] if active_list else offer_anchor
        body = (
            f"{name}, {fest} ({fdate}) is {days} days away — early-bird seasonal & bridal prep bookings start before nearby {locality} salons launch theirs. "
            f"With {biz_name}'s {views} views (peer avg {peer_views}), {calls} calls (peer avg {peer_calls}), and {ctr_pct} CTR, "
            + (f"I've drafted your {fest} Hair Spa & festive post featuring {fest_offer} — reply YES to publish or STOP."
               if fest_offer else f"I've drafted your {fest} promo post — reply YES to publish or STOP.")
        )
        cta = "binary_yes_stop"
    elif kind == "category_seasonal":
        trends = ", ".join(payload.get("trends", [])[:3]).replace("_", " ")
        body = (
            f"{name}, seasonal demand shifts are live for {biz_name}: {trends}. "
            f"With {views} views and {calls} calls (peer avg {peer_calls}), I've drafted a quick shelf/promo update — reply YES to review or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "curious_ask_due":
        body = (
            f"{name}, {biz_name} hit {views} views (peer avg {peer_views}) and {calls} calls (peer avg {peer_calls}) over 30 days ({ctr_pct} CTR). "
            f"Quick question — which service are walk-in customers asking for most this week"
            + (f" alongside {offer_anchor}" if offer_anchor else "")
            + "? Reply with one line and I'll draft a matching GBP promo today."
        )
        cta = "open_ended"
    elif kind == "winback_eligible":
        days_exp = payload.get("days_since_expiry", "")
        dip = abs(payload.get("perf_dip_pct", 0)) * 100
        lapsed = payload.get("lapsed_customers_added_since_expiry", "")
        body = (
            f"{name}, it's been {days_exp} days since {biz_name}'s Pro plan expired — performance dipped {dip:.0f}% ({views} views, {ctr_pct} CTR) and {lapsed} customers went quiet. "
            + (f"Reactivating lets me launch a targeted winback campaign with {offer_anchor} in 2 minutes. "
               if offer_anchor else "Reactivating lets me launch a winback campaign for those customers in 2 minutes. ")
            + "Reply YES to restart or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "review_theme_emerged":
        theme = payload.get("theme", "customer feedback").replace("_", " ")
        occ = payload.get("occurrences_30d", "multiple")
        quote = payload.get("common_quote", "")
        body = (
            f"{name}, '{theme}' came up in {occ} reviews for {biz_name} over the last 30 days"
            + (f" (\"{quote}\")" if quote else "")
            + f" ({views} views, {calls} calls vs {peer_calls} peer avg). I've drafted a customer-friendly response template — reply YES to review or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "milestone_reached":
        val = payload.get("value_now", "")
        ms = payload.get("milestone_value", "")
        metric = payload.get("metric", "reviews").replace("_", " ")
        body = (
            f"{name}, {biz_name} is at {val} {metric} — just short of {ms} "
            f"(category peer avg: {peer.get('avg_review_count', '?')})! "
            f"I've drafted a quick review-nudge message for recent guests — reply YES to send or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "ipl_match_today":
        match = payload.get("match", "tonight's IPL match")
        venue = payload.get("venue", locality)
        mtime = str(payload.get("match_time_iso", "7:30 PM"))[11:16] or "19:30"
        trial_days = sub.get("days_remaining")
        trial_note = f" (with {trial_days} days left on Trial)" if sub.get("status") == "trial" and trial_days else ""
        body = (
            f"{name}, {match} kicks off at {mtime} tonight at {venue} — fresh match-night combo orders peak 60-90 mins before toss. "
            f"{biz_name} ({locality}) is at {views} views (peer avg {peer_views}), {calls} calls (peer avg {peer_calls}), and {ctr_pct} CTR{trial_note}. "
            f"I've already drafted your match-night house-special post"
            + (f" featuring {offer_anchor}" if offer_anchor else "")
            + " — reply YES to push it live before tonight's dinner rush or STOP."
        )
        cta = "binary_yes_stop"
    elif kind == "active_planning_intent":
        topic = payload.get("intent_topic", "your campaign").replace("_", " ")
        body = (
            f"{name}, drafted your {topic} plan for {biz_name} ({locality})"
            + (f" anchored on {offer_anchor}" if offer_anchor else "")
            + f" to target your {views} monthly viewers and {calls} call leads. Reply CONFIRM to publish or CANCEL."
        )
        cta = "binary_confirm_cancel"
    else:
        body = (
            f"{name}, quick update for {biz_name} ({locality}): 30d views={views} (peer avg {peer_views}), calls={calls} (peer avg {peer_calls}), CTR={ctr_pct} (peer avg {peer_ctr_pct}). "
            + (f"I've drafted a fresh campaign for {offer_anchor} — reply YES to publish or STOP."
               if offer_anchor else "I've drafted a 2-minute growth plan for this week — reply YES to review or STOP.")
        )
        cta = "binary_yes_stop"

    return {
        "body": sanitize_body_for_category(body, merchant.get("category_slug", "")),
        "cta": cta,
        "send_as": "vera",
        "suppression_key": suppression_key,
        "rationale": f"Context fallback for kind={kind} ({last_error[:80]})",
    }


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
    """Compose a WhatsApp message given the 4 contexts."""
    kind = trigger.get("kind", "generic")
    builder = TRIGGER_ROUTER.get(kind, _build_generic_prompt)

    customer_scoped_kinds = {
        "recall_due",
        "wedding_package_followup",
        "customer_lapsed_soft",
        "customer_lapsed_hard",
        "appointment_tomorrow",
        "chronic_refill_due",
        "trial_followup",
    }
    if kind in customer_scoped_kinds and customer is None:
        builder = _build_generic_prompt

    prompt = builder(category, merchant, trigger, customer)
    if previous_bodies:
        prompt += "\n\nDo NOT repeat these prior messages:\n" + "\n".join(
            f"- {b[:80]}" for b in previous_bodies[-3:]
        )

    max_attempts = 2
    deadline = time.time() + 11.0
    last_error = ""
    for attempt in range(max_attempts):
        if attempt > 0 and time.time() > deadline - 4.0:
            break
        try:
            raw = _call_llm(prompt, SYSTEM_PROMPT)
            result = _extract_json(raw)
            if "suppression_key" not in result:
                result["suppression_key"] = trigger.get("suppression_key", "")
            if "send_as" not in result:
                result["send_as"] = "merchant_on_behalf" if customer else "vera"
            valid, reason = _validate_output(result, category, merchant)
            if valid:
                return result
            last_error = reason
            prompt += f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION: {reason}. Fix this and return valid JSON."
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}"
            prompt += "\n\nRETURN ONLY VALID JSON. No markdown, no extra text."
        except Exception as e:
            last_error = str(e)
            # _call_llm already tried primary + Groq GPT-OSS fallback; don't loop again on provider failure
            break

    return _build_context_fallback(category, merchant, trigger, customer, last_error)
