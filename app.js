const express = require('express');
const cors = require('cors');
const dotenv = require('dotenv');
const Groq = require('groq-sdk');

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
const PORT = process.env.PORT || 3000;

// ── In-memory stores ──────────────────────────────────────────────────────────

const context = { category: {}, merchant: {}, customer: {}, trigger: {} };
const conversationHistory = {};  // conv_id → [{role, content, ts}]
const conversationMeta = {};     // conv_id → {merchant_id, customer_id, trigger_id, trigger_kind, status, wait_until, lastBody}
const suppressionSet = new Set();
const startTime = Date.now();

// ── Groq call ─────────────────────────────────────────────────────────────────

async function callGroq(systemPrompt, userPrompt) {
  const response = await groq.chat.completions.create({
    model: 'llama-3.3-70b-versatile',
    temperature: 0.1,
    messages: [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: userPrompt }
    ]
  });
  return response.choices[0].message.content;
}

function parseJSON(raw) {
  const cleaned = raw.replace(/```json\s*/g, '').replace(/```\s*/g, '').trim();
  const match = cleaned.match(/\{[\s\S]*\}/);
  return JSON.parse(match ? match[0] : cleaned);
}

// ── Auto-reply detection ──────────────────────────────────────────────────────

const AUTO_REPLY_PATTERNS = [
  /thank you for (contacting|reaching out|your message)/i,
  /this is an (automated|auto)\s*(reply|response|message)/i,
  /i('m| am) (currently )?unavailable/i,
  /out of (office|town)/i,
  /will get back to you/i,
  /we have received your (message|inquiry)/i,
  /do not reply to this/i,
  /auto.?reply/i,
  /business hours/i,
];

function isAutoReply(message, history) {
  if (AUTO_REPLY_PATTERNS.some(p => p.test(message))) return true;

  // Same message sent 2+ times in a row from merchant/customer side
  const merchantMsgs = history
    .filter(m => m.role === 'merchant' || m.role === 'customer')
    .map(m => m.content.trim().toLowerCase());

  if (merchantMsgs.length >= 2) {
    const last = merchantMsgs[merchantMsgs.length - 1];
    const secondLast = merchantMsgs[merchantMsgs.length - 2];
    if (last === secondLast && last === message.trim().toLowerCase()) return true;
  }

  return false;
}

// ── STOP detection ────────────────────────────────────────────────────────────

const STOP_PATTERNS = [
  /\bstop\b/i,
  /\bunsubscribe\b/i,
  /\bopt.?out\b/i,
  /\bdo not (contact|message|text|call)\b/i,
  /\bnot interested\b/i,
  /\bleave me alone\b/i,
  /\bremove (me|my number)\b/i,
  /\bband karo\b/i,
  /\bmat bhejo\b/i,
  /\bbas karo\b/i,
  /\bmat karo\b/i,
];

function isStopSignal(message) {
  return STOP_PATTERNS.some(p => p.test(message));
}

// ── Compose proactive trigger message ─────────────────────────────────────────

async function composeTriggerMessage(trg, merchant, category, customer) {
  const triggerKind = trg.kind || trg.trigger_kind || 'general';

  const systemPrompt = `You are Vera, magicpin's merchant WhatsApp assistant. Compose ONE proactive message based on a trigger event.

STRICT OUTPUT: Return ONLY a JSON object. No markdown, no explanation, no extra text.

JSON FORMAT:
{"body":"<message text>","cta":"binary_yes_no","send_as":"vera","template_name":"vera_trigger_v1","rationale":"<1 sentence>"}

RULES:
- Use REAL numbers from the context (CTR %, review count, patient count, etc.)
- Cite real sources if present in digest (journal, page number, etc.)
- Address merchant by name from context
- End with one binary CTA: "Reply YES" or "Reply 1/2"
- No long preambles — hook in the first sentence
- Category voice: dentists=clinical/peer tone, salons=warm-practical, gyms=coach, restaurants=energetic, pharmacies=trustworthy-precise
- NEVER invent data not present in the context

MESSAGE SHAPES BY TRIGGER KIND:
- research_digest: Lead with journal finding + numbers, anchor to merchant's patient segment, offer to draft content
- recall_due: Customer name, months since visit, specific slots, price, binary slot pick
- perf_spike: Name the metric, give the % change, offer to capitalize
- perf_dip: Name the metric, compare to peer avg, offer a specific fix
- dormant_with_vera: Share one useful insight from context, offer to act on it
- regulation_change: Name the regulation, specific impact, offer to draft workflow
- festival_upcoming: Festival name, days remaining, specific campaign idea from their catalog
- milestone_reached: Name the milestone, offer next-level action
- review_theme_emerged: Theme name, review count, offer response draft
- scheduled_recurring: Curiosity question specific to their context, offer a deliverable
- competitor_opened: Distance, category, offer a differentiation angle`;

  const userPrompt = `TRIGGER: ${JSON.stringify(trg)}
MERCHANT: ${JSON.stringify(merchant)}
CATEGORY: ${JSON.stringify(category)}
CUSTOMER: ${JSON.stringify(customer || null)}

Write the message now using the actual data above. Return only JSON.`;

  const raw = await callGroq(systemPrompt, userPrompt);
  return parseJSON(raw);
}

// ── Compose reply ─────────────────────────────────────────────────────────────

async function composeReply(message, history, merchant, category, customer, triggerKind) {
  const recentHistory = history.slice(-6).map(m =>
    `[${m.role.toUpperCase()}]: ${m.content}`
  ).join('\n');

  const systemPrompt = `You are Vera, magicpin's merchant WhatsApp assistant. Decide the next action in an ongoing conversation.

STRICT OUTPUT: Return ONLY one JSON object. No markdown, no explanation.

VALID OUTPUTS:
{"action":"send","body":"<message>","cta":"binary_yes_no","rationale":"<reason>"}
{"action":"wait","wait_seconds":14400,"rationale":"<reason>"}
{"action":"end","rationale":"<reason>"}

DECISION RULES:
- SEND: merchant replied with intent, question, or acceptance
- WAIT: merchant sent an auto-reply or said they'll reply later
- END: merchant said stop / not interested / conversation is naturally done

REPLY QUALITY:
- If merchant said YES: immediately deliver the promised thing using context data
- If merchant asked a question: answer with specific numbers/data from context
- No re-introducing yourself after message 1
- No filler words ("Great!", "Sure!", "Absolutely!")
- Keep it short and punchy — this is WhatsApp
- Match merchant's language (Hindi mix if they used Hindi)
- End with one clear next step

SCOPE — only help with: marketing, offers, GBP improvement, content, performance insights, customer engagement, appointment/recall messaging.
If out of scope: politely decline and redirect to what Vera CAN help with.`;

  const userPrompt = `CONVERSATION:
${recentHistory}

MERCHANT: ${JSON.stringify(merchant)}
CATEGORY: ${JSON.stringify(category)}
CUSTOMER: ${JSON.stringify(customer || null)}
TRIGGER KIND: ${triggerKind || 'general'}

LATEST MESSAGE: "${message}"

Decide action. Return only JSON.`;

  const raw = await callGroq(systemPrompt, userPrompt);
  return parseJSON(raw);
}

// ── POST /v1/context ──────────────────────────────────────────────────────────

app.post('/v1/context', (req, res) => {
  const { payload, context_id: id, version, scope, delivered_at } = req.body;

  if (!id || version === undefined || !payload || !scope) {
    return res.status(400).json({ accepted: false, reason: 'missing_fields' });
  }
  if (!['category', 'merchant', 'customer', 'trigger'].includes(scope)) {
    return res.status(400).json({ accepted: false, reason: 'invalid_scope' });
  }
  if (typeof version !== 'number') {
    return res.status(400).json({ accepted: false, reason: 'invalid_version_type' });
  }

  const existing = context[scope][id];
  if (existing && version <= existing.version) {
    return res.status(409).json({
      accepted: false,
      reason: 'stale_version',
      current_version: existing.version
    });
  }

  context[scope][id] = { context_id: id, version, data: payload, delivered_at };
  return res.status(200).json({
    accepted: true,
    ack_id: `ack_${id}_v${version}`,
    stored_at: new Date().toISOString()
  });
});

// ── POST /v1/tick ─────────────────────────────────────────────────────────────

app.post('/v1/tick', async (req, res) => {
  try {
    const { now, available_triggers } = req.body;

    if (!now || !Array.isArray(available_triggers)) {
      return res.status(400).json({ accepted: false, reason: 'missing_fields' });
    }

    const actions = [];

    for (const trgId of available_triggers) {
      const trgEntry = context.trigger?.[trgId];
      if (!trgEntry) continue;

      const trg = trgEntry.data;
      const suppressKey = trg.suppression_key || trgId;
      if (suppressionSet.has(suppressKey)) continue;

      const merchantId = trg.merchant_id;
      if (!merchantId) continue;

      const merchant = context.merchant?.[merchantId]?.data;
      if (!merchant) continue;

      // Resolve category — try multiple paths
      const categorySlug =
        merchant?.category_slug ||
        merchant?.identity?.category_slug ||
        trg.category ||
        trg.payload?.category;

      const category = categorySlug ? context.category?.[categorySlug]?.data : null;
      const customerId = trg.customer_id || trg.payload?.customer_id || null;
      const customer = customerId ? context.customer?.[customerId]?.data : null;

      let composed;
      try {
        composed = await composeTriggerMessage(trg, merchant, category, customer);
      } catch (e) {
        console.error(`Compose failed for ${trgId}:`, e.message);
        continue;
      }

      if (!composed?.body?.trim()) continue;

      const convId = `conv_${merchantId}_${trgId}`;

      suppressionSet.add(suppressKey);

      conversationMeta[convId] = {
        merchant_id: merchantId,
        customer_id: customerId,
        trigger_id: trgId,
        trigger_kind: trg.kind || trg.trigger_kind || 'general',
        status: 'active',
        wait_until: null,
        lastBody: composed.body
      };

      conversationHistory[convId] = [{
        role: 'assistant',
        content: composed.body,
        ts: new Date().toISOString()
      }];

      actions.push({
        conversation_id: convId,
        merchant_id: merchantId,
        customer_id: customerId,
        send_as: composed.send_as || (customerId ? 'merchant_on_behalf' : 'vera'),
        trigger_id: trgId,
        template_name: composed.template_name || `vera_${trg.kind || 'general'}_v1`,
        template_params: [merchant?.identity?.name || merchantId, trg.kind || '', now],
        body: composed.body,
        cta: composed.cta || 'binary_yes_no',
        suppression_key: suppressKey,
        rationale: composed.rationale || ''
      });
    }

    return res.json({ actions });
  } catch (err) {
    console.error('/v1/tick error:', err);
    return res.status(500).json({ actions: [] });
  }
});

// ── POST /v1/reply ────────────────────────────────────────────────────────────

app.post('/v1/reply', async (req, res) => {
  try {
    const { conversation_id, message, customer_id, merchant_id, from_role, received_at } = req.body;

    if (!conversation_id) {
      return res.json({ action: 'end', rationale: 'missing conversation_id' });
    }

    if (!conversationHistory[conversation_id]) conversationHistory[conversation_id] = [];
    if (!conversationMeta[conversation_id]) {
      conversationMeta[conversation_id] = {
        merchant_id, customer_id: customer_id || null,
        trigger_id: null, trigger_kind: 'general',
        status: 'active', wait_until: null, lastBody: null
      };
    }

    const meta = conversationMeta[conversation_id];

    // Already ended — never send again
    if (meta.status === 'ended') {
      return res.json({ action: 'end', rationale: 'conversation already ended' });
    }

    // STOP signal — end immediately, no LLM call
    if (isStopSignal(message)) {
      meta.status = 'ended';
      conversationMeta[conversation_id] = meta;
      return res.json({ action: 'end', rationale: 'STOP signal received — ending per policy' });
    }

    const history = conversationHistory[conversation_id];

    // Auto-reply — wait, don't send
    if (isAutoReply(message, history)) {
      meta.status = 'waiting';
      meta.wait_until = Date.now() + 4 * 60 * 60 * 1000;
      conversationMeta[conversation_id] = meta;
      return res.json({ action: 'wait', wait_seconds: 14400, rationale: 'Auto-reply detected — backing off 4 hours' });
    }

    // Still in wait window
    if (meta.status === 'waiting' && meta.wait_until && Date.now() < meta.wait_until) {
      return res.json({
        action: 'wait',
        wait_seconds: Math.ceil((meta.wait_until - Date.now()) / 1000),
        rationale: 'Still in wait window'
      });
    }
    if (meta.status === 'waiting') meta.status = 'active';

    // Record inbound message
    history.push({ role: from_role || 'merchant', content: message, ts: received_at || new Date().toISOString() });

    // Resolve context
    const resolvedMerchantId = meta.merchant_id || merchant_id;
    const resolvedCustomerId = meta.customer_id || customer_id || null;
    const merchant = context.merchant?.[resolvedMerchantId]?.data || null;
    const catSlug = merchant?.category_slug || merchant?.identity?.category_slug;
    const category = catSlug ? context.category?.[catSlug]?.data : null;
    const customer = resolvedCustomerId ? context.customer?.[resolvedCustomerId]?.data : null;

    let output;
    try {
      output = await composeReply(message, history, merchant, category, customer, meta.trigger_kind);
    } catch (e) {
      console.error('/v1/reply compose error:', e.message);
      return res.json({ action: 'end', rationale: 'compose error' });
    }

    if (!['send', 'wait', 'end'].includes(output.action)) {
      return res.json({ action: 'end', rationale: 'invalid action' });
    }

    // Anti-repetition guard
    if (output.action === 'send' && output.body === meta.lastBody) {
      output.body += '\n\nKuch aur chahiye? Reply karo.';
    }

    if (output.action === 'send') {
      meta.lastBody = output.body;
      history.push({ role: 'assistant', content: output.body, ts: new Date().toISOString() });
    }
    if (output.action === 'wait') {
      meta.status = 'waiting';
      meta.wait_until = Date.now() + (output.wait_seconds || 14400) * 1000;
    }
    if (output.action === 'end') {
      meta.status = 'ended';
    }

    conversationMeta[conversation_id] = meta;
    return res.json(output);
  } catch (err) {
    console.error('/v1/reply error:', err);
    return res.status(500).json({ action: 'end', rationale: 'server error' });
  }
});

// ── GET /v1/healthz ───────────────────────────────────────────────────────────

app.get('/v1/healthz', (req, res) => {
  res.json({
    status: 'ok',
    uptime_seconds: Math.floor((Date.now() - startTime) / 1000),
    contexts_loaded: {
      category: Object.keys(context.category).length,
      merchant: Object.keys(context.merchant).length,
      customer: Object.keys(context.customer).length,
      trigger: Object.keys(context.trigger).length
    }
  });
});

// ── GET /v1/metadata ──────────────────────────────────────────────────────────

app.get('/v1/metadata', (req, res) => {
  res.json({
    team_name: 'ContextAI',
    team_members: ['Aditya Barmola'],
    model: 'llama-3.3-70b-versatile',
    approach: '4-context composer with trigger routing, STOP enforcement, auto-reply detection',
    contact_email: 'adibarmola@gmail.com',
    version: '2.0.0',
    submitted_at: new Date().toISOString()
  });
});

app.head('/health', (req, res) => res.status(200).end());

app.listen(PORT, () => console.log(`Vera bot running on port ${PORT}`));