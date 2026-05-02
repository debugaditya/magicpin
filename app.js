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

const context = {
  category: {},
  merchant: {},
  customer: {},
  trigger: {}
};

const conversationHistory = {};
const conversations = {};
const suppressionSet = new Set();
const startTime = Date.now();

app.post("/v1/context", async (req, res) => {
  const { payload, context_id: id, version, scope, delivered_at } = req.body;

  if (!id || version === undefined || !payload || !scope ) {
    return res.status(400).json({
      accepted: false,
      reason: "missing_fields"
    });
  }

  if (!["category", "merchant", "customer", "trigger"].includes(scope)) {
    return res.status(400).json({
      accepted: false,
      reason: "invalid_scope"
    });
  }

  if (typeof version !== "number") {
    return res.status(400).json({
      accepted: false,
      reason: "invalid_version_type"
    });
  }

  const existing = context[scope][id];

  if (existing && version <= existing.version) {
    return res.status(409).json({
      accepted: false,
      reason: "stale_version",
      current_version: existing.version
    });
  }

  context[scope][id] = {
    context_id: id,
    version,
    data: payload,
    delivered_at
  };

  return res.status(200).json({
    accepted: true,
    ack_id: `ack_${id}_v${version}`,
    stored_at: new Date().toISOString()
  });
});

app.post("/v1/tick", async (req, res) => {
  try {
    const { now, available_triggers } = req.body;

    if (!now || !Array.isArray(available_triggers)) {
      return res.status(400).json({
        accepted: false,
        reason: "missing_fields"
      });
    }

    const triggers = [];

    for (const trgId of available_triggers) {
      const trg = context.trigger?.[trgId]?.data;
      if (trg) triggers.push(trg);
    }

    if (triggers.length === 0) {
      return res.json({ actions: [] });
    }

    const relevantMerchants = {};
    const relevantCategories = {};
    const relevantCustomers = {};

    for (const t of triggers) {
      if (t.merchant_id && context.merchant[t.merchant_id]) {
        relevantMerchants[t.merchant_id] = context.merchant[t.merchant_id].data;
        const slug = context.merchant[t.merchant_id].data.category_slug;
        if (slug && context.category[slug]) {
          relevantCategories[slug] = context.category[slug].data;
        }
      }
      if (t.customer_id && context.customer[t.customer_id]) {
        relevantCustomers[t.customer_id] = context.customer[t.customer_id].data;
      }
    }

    const systemPrompt = `
You are Vera, an AI assistant for merchants.

Do NOT send messages unless they are high value.

Use:
- trigger reason
- merchant signals
- category voice

Must include:
- numbers, facts, specificity
- personalization

If nothing useful:
{"actions":[]}

Return strict JSON only.
`;

    const userPrompt = `
Time: ${now}

Triggers:
${JSON.stringify(triggers)}

Merchants:
${JSON.stringify(relevantMerchants)}

Categories:
${JSON.stringify(relevantCategories)}

Customers:
${JSON.stringify(relevantCustomers)}
`;

    const response = await groq.chat.completions.create({
      model: "llama-3.1-8b-instant",
      temperature: 0,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt }
      ]
    });

    let output;

    try {
      const raw = response.choices[0].message.content;
      const match = raw.match(/\{[\s\S]*\}/);
      output = JSON.parse(match ? match[0] : raw);
    } catch {
      return res.json({ actions: [] });
    }

    if (!output.actions || !Array.isArray(output.actions)) {
      return res.json({ actions: [] });
    }

    const finalActions = [];

    for (let i = 0; i < output.actions.length; i++) {
      const a = output.actions[i];
      if (!a || suppressionSet.has(a.suppression_key)) continue;

      suppressionSet.add(a.suppression_key);

      const convId = a.conversation_id || `conv_${Date.now()}_${i}`;

      conversations[convId] = {
        merchant_id: a.merchant_id,
        customer_id: a.customer_id || null,
        trigger_id: a.trigger_id,
        status: "active",
        wait_until: null
      };

      conversationHistory[convId] = [
        {
          role: "assistant",
          content: a.body || "",
          ts: new Date().toISOString()
        }
      ];

      finalActions.push({
        conversation_id: convId,
        merchant_id: a.merchant_id,
        customer_id: a.customer_id || null,
        send_as: a.send_as || "vera",
        trigger_id: a.trigger_id,
        template_name: a.template_name || "default_template",
        template_params: a.template_params || [],
        body: a.body || "",
        cta: a.cta || "open_ended",
        suppression_key: a.suppression_key,
        rationale: a.rationale || ""
      });
    }

    return res.json({ actions: finalActions });
  } catch {
    return res.status(500).json({ actions: [] });
  }
});

app.post("/v1/reply", async (req, res) => {
  try {
    const {
      conversation_id,
      message,
      customer_id,
      merchant_id,
      from_role,
      received_at
    } = req.body;

    if (!conversation_id) {
      return res.json({ action: "end", rationale: "missing conversation_id" });
    }

    if (!conversationHistory[conversation_id]) {
      conversationHistory[conversation_id] = [];
    }

    if (!conversations[conversation_id]) {
      conversations[conversation_id] = {
        status: "active",
        wait_until: null
      };
    }

    const conv = conversations[conversation_id];

    if (conv.status === "ended") {
      return res.json({ action: "end", rationale: "conversation ended" });
    }

    if (conv.status === "waiting" && conv.wait_until && Date.now() < conv.wait_until) {
      return res.json({
        action: "wait",
        wait_seconds: Math.ceil((conv.wait_until - Date.now()) / 1000),
        rationale: "still waiting"
      });
    }

    conversationHistory[conversation_id].push({
      role: from_role,
      content: message,
      ts: received_at
    });

    const contxt = {};

    if (customer_id && context.customer?.[customer_id]) {
      contxt.customer = context.customer[customer_id].data;
    }

    if (merchant_id && context.merchant?.[merchant_id]) {
      contxt.merchant = context.merchant[merchant_id].data;
      const slug = contxt.merchant.category_slug;
      if (slug && context.category?.[slug]) {
        contxt.category = context.category[slug].data;
      }
    }

    const history = conversationHistory[conversation_id]
      .slice(-6)
      .map(m => ({
        role: m.role === "merchant" ? "user" : "assistant",
        content: m.content
      }));

    const systemPrompt = `
You are Vera, a merchant assistant.

You must return EXACTLY ONE JSON action:
send / wait / end

----------------------------------------

SCOPE:

You ONLY help with:
- marketing
- customer engagement
- offers
- content
- performance insights
- appointment / recall messaging

----------------------------------------

OUT-OF-SCOPE REQUESTS:

If user asks for things like:
- GST filing
- legal work
- accounting
- unrelated services

You MUST:
- NOT perform the task
- NOT pretend action is done
- Politely decline
- Redirect to relevant domain

----------------------------------------

EXAMPLE:

User: "file my gst"

Correct response:
{
  "action": "send",
  "body": "I can’t help with GST filing, but I can assist with getting more customers or improving your clinic’s outreach. Want help with that?",
  "cta": "binary_yes_no",
  "rationale": "Request is outside scope, redirected to supported tasks"
}

----------------------------------------

ACTION RULES:

SEND:
- user intent
- valid request
- OR out-of-scope → decline + redirect

WAIT:
- auto replies

END:
- stop / hostile

----------------------------------------

QUALITY RULES:
- no hallucination
- no fake execution
- no generic fluff
- practical responses only

----------------------------------------

OUTPUT FORMAT:

send:
{"action":"send","body":"...","cta":"binary_yes_no","rationale":"..."}

wait:
{"action":"wait","wait_seconds":14400,"rationale":"..."}

end:
{"action":"end","rationale":"..."}

----------------------------------------

STRICT:
- only JSON
- one action
`;

    const userPrompt = `
History:
${JSON.stringify(history)}

Context:
${JSON.stringify(contxt)}

Message:
"${message}"
`;

    const response = await groq.chat.completions.create({
      model: "llama-3.1-8b-instant",
      temperature: 0,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt }
      ]
    });

    let output;

    try {
      const raw = response.choices[0].message.content;
      const match = raw.match(/\{[\s\S]*\}/);
      output = JSON.parse(match ? match[0] : raw);
    } catch {
      return res.json({ action: "end", rationale: "invalid output" });
    }

    if (!["send", "wait", "end"].includes(output.action)) {
      return res.json({ action: "end", rationale: "invalid action" });
    }

    if (output.action === "send") {
      conversationHistory[conversation_id].push({
        role: "assistant",
        content: output.body || "",
        ts: new Date().toISOString()
      });
    }

    if (output.action === "wait") {
      conv.status = "waiting";
      conv.wait_until = Date.now() + (output.wait_seconds || 14400) * 1000;
    }

    if (output.action === "end") {
      conv.status = "ended";
    }

    conversations[conversation_id] = conv;

    return res.json(output);
  } catch {
    return res.status(500).json({
      action: "end",
      rationale: "server error"
    });
  }
});

app.get("/v1/healthz", (req, res) => {
  res.json({
    status: "ok",
    uptime_seconds: Math.floor((Date.now() - startTime) / 1000),
    contexts_loaded: {
      category: Object.keys(context.category).length,
      merchant: Object.keys(context.merchant).length,
      customer: Object.keys(context.customer).length,
      trigger: Object.keys(context.trigger).length
    }
  });
});

app.get("/v1/metadata", (req, res) => {
  res.json({
    team_name: "ContextAI",
    team_members: ["Aditya Barmola"],
    model: "llama-3.1-8b-instant",
    approach: "context aware trigger driven messaging",
    contact_email: "adibarmola@gmail.com",
    version: "1.0.0",
    submitted_at: new Date().toISOString()
  });
});
app.head("/health", (req, res) => {
  res.status(200).end();
});

app.listen(PORT, () => {
  console.log("server running on port " + PORT);
});