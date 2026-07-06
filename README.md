# Vera Bot — magicpin AI Challenge Submission

## Approach

We built a **trigger-routing LLM composer** with 16 trigger-specific prompt templates, voice enforcement per category, and systematic compulsion-lever injection.

### Architecture

```
FastAPI Bot (port 8080)
├── POST /v1/context   — versioned context store (idempotent, atomic replace on version bump)
├── POST /v1/tick      — trigger router → LLM composer → action array
├── POST /v1/reply     — auto-reply detector → intent classifier → LLM reply handler
├── GET  /v1/healthz   — liveness probe
└── GET  /v1/metadata  — bot identity
```

### What makes it different

**1. Trigger-specific prompts (not one generic prompt)**  
Each of the 16 trigger kinds (`research_digest`, `recall_due`, `perf_dip`, `perf_spike`, `regulation_change`, `festival_upcoming`, `review_theme_emerged`, `milestone_reached`, `dormant_with_vera`, `curious_ask_due`, `renewal_due`, `competitor_opened`, `ipl_match_today`, `winback_eligible`, `active_planning_intent`, and more) gets a prompt specifically framed for that moment. Research digests lead with source citations. Recall reminders lead with the specific slot and price. Performance dips lead with the exact number and social proof of how peers fixed it.

**2. Systematic compulsion levers**  
Every message is required to use at least 2 of the 8 compulsion levers from the brief. The two levers that production Vera misses most — **social proof** ("3 dentists in your locality...") and **asking the merchant** — are used in `curious_ask_due` and `dormant_with_vera` triggers respectively.

**3. Category voice enforcement**  
After LLM generation, a post-processing validator checks for taboo words (e.g., "guaranteed", "miracle" for dentists), URL presence, and CTA shape. If validation fails, we re-prompt the LLM with the specific failure reason (up to 3 attempts).

**4. Auto-reply detection**  
12+ regex patterns detect WhatsApp Business canned auto-replies. On 1st detect: one polite probe for the owner. On 2nd detect: wait 24h. On 3rd detect: end gracefully. This saves 2-3 wasted turns per interaction.

**5. Intent transition**  
When a merchant says "yes", "let's do it", "karo", or any equivalent, the bot immediately switches from pitch mode to action mode — drafting X, scheduling Y, asking for CONFIRM not another question. This directly fixes production Vera's biggest intent-handoff failure.

**6. Adaptive context**  
Context is stored versioned; a higher version atomically replaces the prior version. When the judge injects new digest items mid-test, the next `/v1/tick` call uses the updated data transparently.

### Tradeoffs

- **Speed vs. quality**: We use a fast LLM (Gemini 2.0 Flash / GPT-4o-mini) to stay under the 30s response budget. A frontier model (Claude Opus, GPT-4o) would produce richer messages but risks timeout. We mitigate this by keeping prompts tight and setting `max_tokens=800`.
- **In-memory state**: All context is stored in memory (no database). Fine for a 60-minute test window; not suitable for multi-day production.
- **One LLM call per trigger per tick**: We don't batch. Each trigger gets its own focused call. This produces better messages at the cost of more API calls.

### What additional context would have helped most

1. **Real available slots per merchant** — the dataset doesn't have actual appointment availability; we use slots from the trigger payload when present, but for merchant-facing messages we can't offer specific times.
2. **Conversation history from prior sessions** — knowing what Vera said 3 weeks ago would let us reference it naturally ("Last time you mentioned wanting to run a whitening campaign...").
3. **Merchant's preferred engagement time** — some merchants reply at 9am, some at 9pm. Knowing this would let us time the first message for maximum open rate.

## Running the bot

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the full dataset
cd dataset && python generate_dataset.py && cd ..

# 3. Configure
cp .env.example .env
# Edit .env — set LLM_PROVIDER and LLM_API_KEY

# 4. Start the bot
uvicorn bot:app --host 0.0.0.0 --port 8080

# 5. Test with judge simulator
python judge_simulator.py
```

## Files

| File | Purpose |
|---|---|
| `bot.py` | FastAPI server — all 5 endpoints |
| `composer.py` | LLM composition engine — 16 trigger templates |
| `reply_handler.py` | Multi-turn handler — auto-reply, intent, exit |
| `requirements.txt` | Python dependencies |
| `.env.example` | Config template |
