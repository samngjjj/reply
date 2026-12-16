export const NEURAL_VOICES = {
  zh: {
    female: 'zh-TW-HsiaoChenNeural',
    male: 'zh-CN-YunjianNeural',
  },
  yue: {
    female: 'zh-HK-HiuGaaiNeural',
    male: 'zh-HK-WanLungNeural',
  },
  en: {
    female: 'en-US-AvaMultilingualNeural',
    male: 'en-US-AndrewMultilingualNeural',
  },
};

export const COACH_NAMES = {
  zh: { female: '小喬', male: '阿威' },
  yue: { female: '琪琪', male: '阿強' },
  en: { female: 'Jennifer', male: 'Aiden' },
};

export const VALID_SEMANTIC_INTENTS = new Set([
  'RECOMMEND_ROUTINE',
  'CONFIRM_START_WORKOUT',
  'CONFIRM_PENDING_ACTION',
  'FINISH_WORKOUT',
  'NUTRITION_RECOMMEND_MEAL',
  'RECOVERY_DELOAD_PLAN',
  'UPDATE_PROFILE_GOAL',
  'CUSTOMIZE_ROUTINE',
  'STORE_GEAR_RECOMMEND',
  'CREATE_WORKOUT',
  'MODIFY_ACTIVE_WORKOUT',
  'LOG_MEAL',
  'NAVIGATE_PAGE',
  'LOG_RECOVERY',
  'SKIP_OR_REST',
  'EMERGENCY_STOP_WORKOUT',
  'GENERAL_CHAT',
]);

const STATIC_FALLBACK_MODELS = [
  'gemini-2.5-flash-lite',
  'gemini-2.5-flash',
  'gemini-flash-lite-latest',
  'gemini-flash-latest',
  'gemini-3.8-flash',
  'gemini-2.0-flash',
  'gemini-2.0-flash-lite',
];

const EXCLUDE_MODEL_TOKENS = [
  'embedding',
  'imagen',
  'veo',
  'aqa',
  'tts',
  'audio',
  'image',
  'robotics',
  'computer-use',
  'deep-research',
  'learnlm',
  'pro',
];

let _lastWorkingModel = '';
let _lastWorkingFullFlashModel = '';
let _discoveredModels = [];
let _discoveredAt = 0;

export function getGeminiKey() {
  return (process.env.GEMINI_API_KEY || '').trim();
}

export function getCloudflareConfig() {
  const accountId = (process.env.CLOUDFLARE_ACCOUNT_ID || '').trim();
  const apiToken = (process.env.CLOUDFLARE_API_TOKEN || '').trim();
  const model = (process.env.CLOUDFLARE_LLM_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast').trim();
  if (!accountId || !apiToken) return null;
  return { accountId, apiToken, model };
}

const _CLOUD_QUOTA_COOLDOWN = globalThis.__REPLY_CLOUD_COOLDOWN__ || (globalThis.__REPLY_CLOUD_COOLDOWN__ = new Map());

function isProviderCoolingDown(name) {
  const rec = _CLOUD_QUOTA_COOLDOWN.get(name);
  if (!rec) return false;
  if (rec.until > Date.now()) return true;
  _CLOUD_QUOTA_COOLDOWN.delete(name);
  return false;
}

function markProviderCooldown(name, seconds, reason) {
  _CLOUD_QUOTA_COOLDOWN.set(name, {
    until: Date.now() + Math.max(5, seconds) * 1000,
    reason: String(reason || '').slice(0, 180),
  });
}

export function getCloudProviderHealth() {
  const configured = [];
  if (getCloudflareConfig()) configured.push('cloudflare');
  if (getGeminiKey()) configured.push('gemini');
  const cooldowns = {};
  const now = Date.now();
  for (const [k, v] of _CLOUD_QUOTA_COOLDOWN.entries()) {
    if (v.until > now) {
      cooldowns[k] = { remainingSeconds: Math.round((v.until - now) / 100) / 10, reason: v.reason };
    } else {
      _CLOUD_QUOTA_COOLDOWN.delete(k);
    }
  }
  return { configured, cooldowns };
}

export function getGeminiModel() {
  return (process.env.GEMINI_MODEL || 'gemini-3.8-flash').trim();
}

export function getActiveModel() {
  return _lastWorkingModel || getGeminiModel();
}

export async function discoverFlashModels(apiKey) {
  if (!apiKey) return [];
  if (_discoveredModels.length > 0 && Date.now() - _discoveredAt < 600000) {
    return _discoveredModels;
  }
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), 2500);
  try {
    const url = `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(apiKey)}&pageSize=100`;
    const resp = await fetch(url, { signal: ctrl.signal });
    if (!resp.ok) return _discoveredModels;
    const data = await resp.json().catch(() => ({}));
    const rawList = Array.isArray(data?.models) ? data.models : [];

    const filtered = rawList
      .filter((m) => Array.isArray(m?.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map((m) => String(m.name || '').replace(/^models\//, ''))
      .filter((id) => id && !EXCLUDE_MODEL_TOKENS.some((tok) => id.toLowerCase().includes(tok)));

    const scoreModel = (id) => {
      const s = id.toLowerCase();
      if (s.includes('flash-lite') && !s.includes('preview') && !s.includes('exp')) return 0;
      if (s.includes('flash-lite')) return 1;
      if (s === 'gemini-flash-latest' || s === 'gemini-flash-lite-latest') return 2;
      if (s.includes('flash') && !s.includes('preview') && !s.includes('exp')) return 3;
      if (s.includes('flash')) return 4;
      return 5;
    };

    filtered.sort((a, b) => scoreModel(a) - scoreModel(b) || b.localeCompare(a));
    _discoveredModels = filtered;
    _discoveredAt = Date.now();
    return filtered;
  } catch {
    return _discoveredModels;
  } finally {
    clearTimeout(tid);
  }
}

function isFlashLiteModel(id) {
  return String(id || '').toLowerCase().includes('flash-lite');
}

async function getCandidateModels(apiKey, { preferFullFlash = false } = {}) {
  const discovered = await discoverFlashModels(apiKey);
  const envExplicit = (process.env.GEMINI_MODEL || '').trim();

  let ordered;
  let maxCount = 6;
  if (preferFullFlash) {
    maxCount = 5;
    ordered = [
      _lastWorkingFullFlashModel,
      'gemini-2.5-flash',
      'gemini-2.5-flash-lite',
      'gemini-2.0-flash',
      'gemini-flash-lite-latest',
      ...discovered.filter((m) => /2\.5-flash|2\.0-flash/i.test(m)),
    ].filter(Boolean);
  } else {
    ordered = [
      _lastWorkingModel,
      envExplicit,
      ...discovered,
      ...STATIC_FALLBACK_MODELS,
    ].filter(Boolean);
  }

  const unique = [];
  for (const m of ordered) {
    if (!unique.includes(m)) unique.push(m);
    if (unique.length >= maxCount) break;
  }
  return unique;
}

export function setCors(res, req = null) {
  const origin = req?.headers?.origin;
  if (origin) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Access-Control-Allow-Credentials', 'true');
  } else {
    res.setHeader('Access-Control-Allow-Origin', '*');
  }
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-User-Id, X-Admin-Token, X-Agent-Role, Authorization');
}

export function normalizeLang(rawLang) {
  const val = String(rawLang || 'zh').trim().toLowerCase();
  if (['yue', 'hk', 'cantonese', '粵', '粤', '廣東話', '广东话'].some((k) => val.includes(k))) {
    return 'yue';
  }
  if (['en', 'eng', 'us', 'gb'].some((k) => val.includes(k))) {
    return 'en';
  }
  return 'zh';
}

export function resolvePersona(rawLang, rawGender, coachPersona = '') {
  const personaStr = String(coachPersona || '').trim();
  let langKey;
  let genderKey;

  if (['阿強', '阿强', 'Rocky', 'rocky'].includes(personaStr)) {
    langKey = 'yue';
    genderKey = 'male';
  } else if (['琪琪', 'Kiki', 'kiki'].includes(personaStr)) {
    langKey = 'yue';
    genderKey = 'female';
  } else if (['小喬', '小乔', 'Qiao', 'qiao'].includes(personaStr)) {
    langKey = 'zh';
    genderKey = 'female';
  } else if (['阿威', 'Wil', 'wil'].includes(personaStr)) {
    langKey = 'zh';
    genderKey = 'male';
  } else if (personaStr.toLowerCase() === 'jennifer') {
    langKey = 'en';
    genderKey = 'female';
  } else if (personaStr.toLowerCase() === 'aiden') {
    langKey = 'en';
    genderKey = 'male';
  } else {
    langKey = normalizeLang(rawLang);
    genderKey = String(rawGender || '').trim().toLowerCase() === 'female' ? 'female' : 'male';
  }

  return {
    langKey,
    genderKey,
    coachName: COACH_NAMES[langKey][genderKey],
    voiceId: NEURAL_VOICES[langKey][genderKey],
  };
}

export function cleanSpeechText(raw) {
  if (!raw) return '';
  return String(raw)
    .replace(/https?:\/\/\S+/g, '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[`*_~#>|[\]]+/g, ' ')
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function extractJsonObject(text) {
  const raw = String(text || '').trim();
  if (!raw) return {};
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : raw;
  try {
    return JSON.parse(candidate);
  } catch {
    const start = candidate.indexOf('{');
    const end = candidate.lastIndexOf('}');
    if (start !== -1 && end > start) {
      try {
        return JSON.parse(candidate.slice(start, end + 1));
      } catch {
        return {};
      }
    }
    return {};
  }
}

export async function readRawBody(req) {
  if (Buffer.isBuffer(req.body)) return req.body;
  if (typeof req.body === 'string') return Buffer.from(req.body, 'utf8');
  const chunks = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  return Buffer.concat(chunks);
}

export async function readJsonBody(req) {
  if (req.body && typeof req.body === 'object' && !Buffer.isBuffer(req.body)) {
    return req.body;
  }
  const raw = (await readRawBody(req)).toString('utf8').trim();
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return {};
  }
}

export function intentToAgentRouting(semantic) {
  let intent = String(semantic?.intent || 'GENERAL_CHAT').toUpperCase();
  if (!VALID_SEMANTIC_INTENTS.has(intent)) {
    intent = 'GENERAL_CHAT';
  }
  const requiresPrescription = intent === 'CREATE_WORKOUT' || intent === 'MODIFY_ACTIVE_WORKOUT';
  let confidence = Number(semantic?.confidence ?? 0.75);
  if (Number.isNaN(confidence)) confidence = 0.75;
  confidence = Math.max(0, Math.min(1, Math.round(confidence * 100) / 100));

  let route = 'SUPERVISOR_AGENT';
  let involvedAgents = [];
  if (intent === 'RECOMMEND_ROUTINE') {
    route = 'TRAINING_AGENT';
    involvedAgents = ['recovery', 'training'];
  } else if (intent === 'CONFIRM_START_WORKOUT' || intent === 'CUSTOMIZE_ROUTINE') {
    route = 'TRAINING_AGENT';
    involvedAgents = ['training'];
  } else if (intent === 'CONFIRM_PENDING_ACTION') {
    route = 'SUPERVISOR_AGENT';
    involvedAgents = ['training'];
  } else if (intent === 'FINISH_WORKOUT') {
    route = 'TRAINING_AGENT';
    involvedAgents = ['training', 'nutrition'];
  } else if (intent === 'NUTRITION_RECOMMEND_MEAL' || intent === 'LOG_MEAL') {
    route = 'NUTRITION_AGENT';
    involvedAgents = ['nutrition'];
  } else if (intent === 'RECOVERY_DELOAD_PLAN') {
    route = 'RECOVERY_AGENT';
    involvedAgents = ['recovery', 'training'];
  } else if (intent === 'UPDATE_PROFILE_GOAL') {
    route = 'SUPERVISOR_AGENT';
    involvedAgents = ['nutrition', 'training'];
  } else if (intent === 'STORE_GEAR_RECOMMEND') {
    route = 'SUPERVISOR_AGENT';
    involvedAgents = ['recovery', 'training'];
  } else if (intent === 'CREATE_WORKOUT' || intent === 'MODIFY_ACTIVE_WORKOUT') {
    route = 'SUPERVISOR_AGENT';
    involvedAgents = ['recovery', 'training'];
  } else if (intent === 'NAVIGATE_PAGE') {
    route = 'SUPERVISOR_AGENT';
    involvedAgents = [];
  } else if (intent === 'LOG_RECOVERY') {
    route = 'RECOVERY_AGENT';
    involvedAgents = ['recovery'];
  } else if (intent === 'SKIP_OR_REST') {
    route = 'RECOVERY_AGENT';
    involvedAgents = ['recovery'];
  } else if (intent === 'EMERGENCY_STOP_WORKOUT') {
    route = 'RECOVERY_AGENT';
    involvedAgents = ['recovery', 'training'];
  }

  const out = {
    intent,
    confidence,
    requires_prescription: requiresPrescription,
    route,
    involvedAgents,
    flags: intent === 'EMERGENCY_STOP_WORKOUT' ? ['EMERGENCY_SAFETY_STOP'] : (intent === 'SKIP_OR_REST' ? ['REST_DAY_SKIP'] : []),
  };
  if (semantic?.targetFocus) {
    out.targetFocus = String(semantic.targetFocus).trim().toLowerCase();
  }
  if (semantic?.actionParams && typeof semantic.actionParams === 'object' && !Array.isArray(semantic.actionParams)) {
    out.actionParams = semantic.actionParams;
  }
  if (typeof semantic?.coachReply === 'string' && semantic.coachReply.trim()) {
    out.coachReply = semantic.coachReply.trim();
  }
  if (semantic?.routerSource) {
    out.routerSource = String(semantic.routerSource);
  }
  return out;
}

export function buildCoachSystemPrompt(langKey, coachName, context = {}, agentRole = 'SUPERVISOR_AGENT', mcpPrescription = null, ragResults = []) {
  const langInstruction =
    langKey === 'en'
      ? 'Respond in concise, natural, encouraging American English like a real strength coach beside the rack.'
      : '請一律使用自然流暢的標準繁體中文國語書面語回覆（必須聽懂廣東話與中英夾雜輸入，但回覆嚴禁使用「嘅、唔、咗、啲、係、冇、睇、開波、搞掂、尋晚、依家、咩」等廣東話口語詞彙，亦嚴禁使用簡體字），語氣像身旁專業的真人私人健身教練一樣簡潔明確。';

  const workout = context?.workout && typeof context.workout === 'object' ? context.workout : null;
  let workoutLine = 'User is currently outside an active set or browsing.';
  if (workout?.inWorkout) {
    const last = workout.lastCompletedSet && typeof workout.lastCompletedSet === 'object' ? workout.lastCompletedSet : null;
    const lastTxt = last ? `, last set: ${last.tag === 'W' ? 'warm-up' : 'working'} ${last.weight ?? '?'} kg x ${last.reps ?? '?'}` : '';
    const up = workout.upcomingSet && typeof workout.upcomingSet === 'object' ? workout.upcomingSet : null;
    const upTxt = up ? `, next set: ${up.tag === 'W' ? 'warm-up' : 'working'} ${up.weight ?? '?'} kg x ${up.reps ?? '?'}` : '';
    const remTxt = workout.remainingSets !== undefined ? `, remaining sets: ${workout.remainingSets}` : '';
    const restTxt = workout.exerciseRestSetting ? `, rest: ${workout.exerciseRestSetting}s` : '';
    workoutLine = `Active workout: ${workout.exerciseName || 'strength session'} (sets done: ${workout.completedSets ?? 0}${lastTxt}${upTxt}${remTxt}${restTxt}).`;
  }

  const rxLine = mcpPrescription
    ? `Safety/prescription guidance to respect verbatim: ${JSON.stringify(mcpPrescription)}`
    : '';

  const ragLine = Array.isArray(ragResults) && ragResults.length > 0
    ? `Verified sports-science references (cite facts naturally, never read kb:// URIs aloud): ${ragResults
        .slice(0, 2)
        .map((r) => `[${r.uri || r.id || 'kb'}] ${r.title}: ${String(r.recommendation || '').slice(0, 90)}`)
        .join(' ; ')}`
    : '';

  return [
    `You are ${coachName}, a real human personal strength and nutrition coach inside Reply (role: ${agentRole}).`,
    langInstruction,
    'Rules: Keep answers tight (2 to 4 short sentences), actionable, and natural for voice playback. Never mention AI, models, algorithms, coefficients, prompts, APIs, kb:// URIs, or MCP, and never use generic customer-service filler phrases.',
    workoutLine,
    rxLine,
    ragLine,
  ]
    .filter(Boolean)
    .join('\n');
}

export function formatGeminiHistory(history) {
  if (!Array.isArray(history)) return [];
  const filtered = history.filter((m) => {
    if (!m || typeof m !== 'object') return false;
    if (m.isWelcome || m.meta?.isWelcome) return false;
    const txt = String(m.content || m.text || '').trim();
    if (!txt) return false;
    if (txt.includes('準備開練了嗎')) return false;
    return true;
  });

  return filtered.slice(-8).map((m) => ({
    role: m.role === 'assistant' || m.role === 'model' ? 'model' : 'user',
    parts: [{ text: String(m.content || m.text || '').trim() }],
  }));
}

function isRetryableStatus(status) {
  return status === 404 || status === 429 || status === 500 || status === 503;
}

export async function callGeminiGenerate({
  contents,
  systemInstruction,
  temperature = 0.4,
  responseMimeType,
  preferFullFlash = false,
  disableThinking = false,
  maxOutputTokens = null,
  timeoutMs = 12000,
  maxTotalMs = 22000,
}) {
  const apiKey = getGeminiKey();
  if (!apiKey) {
    const err = new Error('GEMINI_API_KEY is not configured');
    err.code = 'NO_KEY';
    throw err;
  }

  const deadline = Date.now() + maxTotalMs;
  const candidates = await getCandidateModels(apiKey, { preferFullFlash });
  const basePayload = {
    contents,
    generationConfig: {
      temperature,
      ...(responseMimeType ? { responseMimeType } : {}),
    },
  };
  if (systemInstruction) {
    basePayload.systemInstruction = { parts: [{ text: systemInstruction }] };
  }

  const attemptErrors = [];
  let lastError = new Error('No Gemini model available');
  for (const model of candidates) {
    const remaining = deadline - Date.now();
    if (remaining < 1500) break;

    const payload = {
      ...basePayload,
      generationConfig: { ...basePayload.generationConfig },
    };
    if (maxOutputTokens) {
      payload.generationConfig.maxOutputTokens = maxOutputTokens;
    }
    if (disableThinking && /2\.5/i.test(model)) {
      payload.generationConfig.thinkingConfig = { thinkingBudget: 0 };
    }

    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), Math.min(timeoutMs, remaining));
    let resp;
    let data = {};
    try {
      resp = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      data = await resp.json().catch(() => ({}));
    } catch (err) {
      const msg = err?.name === 'AbortError' ? 'timeout' : (err?.message || String(err));
      attemptErrors.push(`${model}: ${msg}`);
      lastError = new Error(attemptErrors.join(' | '));
      if (_lastWorkingFullFlashModel === model) _lastWorkingFullFlashModel = '';
      if (_lastWorkingModel === model) _lastWorkingModel = '';
      continue;
    } finally {
      clearTimeout(tid);
    }

    if (resp.ok) {
      if (preferFullFlash && !isFlashLiteModel(model)) {
        _lastWorkingFullFlashModel = model;
      } else {
        _lastWorkingModel = model;
      }
      const parts = data?.candidates?.[0]?.content?.parts || [];
      return parts.map((p) => p.text || '').join('').trim();
    }

    const msg = data?.error?.message || `Gemini HTTP ${resp.status}`;
    attemptErrors.push(`${model}: ${msg}`);
    lastError = new Error(attemptErrors.join(' | '));
    if (isRetryableStatus(resp.status)) {
      if (_lastWorkingFullFlashModel === model) _lastWorkingFullFlashModel = '';
      if (_lastWorkingModel === model) _lastWorkingModel = '';
      continue;
    }
    throw lastError;
  }
  throw lastError;
}

export async function openGeminiStream({ contents, systemInstruction, temperature = 0.45 }) {
  const apiKey = getGeminiKey();
  if (!apiKey) {
    const err = new Error('GEMINI_API_KEY is not configured');
    err.code = 'NO_KEY';
    throw err;
  }

  const candidates = await getCandidateModels(apiKey);
  const payload = {
    contents,
    generationConfig: { temperature },
  };
  if (systemInstruction) {
    payload.systemInstruction = { parts: [{ text: systemInstruction }] };
  }

  let lastError = new Error('No Gemini stream model available');
  for (const model of candidates) {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`;
    const upstream = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (upstream.ok && upstream.body) {
      _lastWorkingModel = model;
      return { upstream, model };
    }

    const errText = await upstream.text().catch(() => '');
    lastError = new Error(`Gemini stream HTTP ${upstream.status} (${model}): ${errText.slice(0, 180)}`);
    if (isRetryableStatus(upstream.status)) {
      if (_lastWorkingModel === model) _lastWorkingModel = '';
      continue;
    }
    throw lastError;
  }
  throw lastError;
}

function geminiHistoryToOpenAiMessages(systemInstruction, contents) {
  const msgs = [];
  if (systemInstruction) msgs.push({ role: 'system', content: systemInstruction });
  for (const c of contents || []) {
    const role = c.role === 'model' ? 'assistant' : 'user';
    const text = (c.parts || []).map((p) => p.text || '').join('');
    if (text) msgs.push({ role, content: text });
  }
  return msgs;
}

export async function callCloudLlmWithFallback({ contents, systemInstruction, temperature = 0.45, maxTokens = 180 }) {
  const warnings = [];
  const cf = getCloudflareConfig();
  if (cf) {
    if (isProviderCoolingDown('cloudflare')) {
      warnings.push({ code: 'CLOUD_QUOTA_COOLDOWN', source: 'cloud:cloudflare', message: 'Cloudflare Workers AI 額度冷卻中，已自動切換備援模型。' });
    } else {
      try {
        const resp = await fetch(`https://api.cloudflare.com/client/v4/accounts/${cf.accountId}/ai/v1/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${cf.apiToken}` },
          body: JSON.stringify({
            model: cf.model,
            messages: geminiHistoryToOpenAiMessages(systemInstruction, contents),
            temperature,
            max_tokens: maxTokens,
          }),
        });
        if (resp.ok) {
          const data = await resp.json().catch(() => ({}));
          const text = String(data?.choices?.[0]?.message?.content || '').trim();
          if (text) return { reply: text, llmBackend: 'cloud:cloudflare', model: cf.model, warnings };
        } else {
          const isQ = resp.status === 429 || resp.status === 402;
          markProviderCooldown('cloudflare', isQ ? 300 : 60, `HTTP ${resp.status}`);
          warnings.push({
            code: isQ ? 'CLOUD_QUOTA_FALLBACK' : 'CLOUD_ERROR_FALLBACK',
            source: 'cloud:cloudflare',
            message: isQ ? 'Cloudflare Workers AI 額度已達上限，已自動切換備援模型。' : 'Cloudflare Workers AI 暫時無回應，已自動切換備援模型。',
          });
        }
      } catch (err) {
        markProviderCooldown('cloudflare', 60, err.message);
        warnings.push({ code: 'CLOUD_ERROR_FALLBACK', source: 'cloud:cloudflare', message: 'Cloudflare Workers AI 連線逾時，已自動切換備援模型。' });
      }
    }
  }

  if (getGeminiKey() && !isProviderCoolingDown('gemini')) {
    try {
      const reply = await callGeminiGenerate({ contents, systemInstruction, temperature });
      if (reply) return { reply, llmBackend: 'cloud:gemini', model: getActiveModel(), warnings };
    } catch (err) {
      const msg = String(err?.message || '');
      const isQ = /429|quota|resource_exhausted/i.test(msg);
      markProviderCooldown('gemini', isQ ? 300 : 60, msg);
      warnings.push({
        code: isQ ? 'CLOUD_QUOTA_FALLBACK' : 'CLOUD_ERROR_FALLBACK',
        source: 'cloud:gemini',
        message: isQ ? 'Gemini 雲端額度已達上限，已自動降級為確定性安全教練回覆。' : 'Gemini 雲端暫時無法連線，已自動降級為確定性安全教練回覆。',
      });
    }
  }
  return { reply: '', llmBackend: 'deterministic:fallback', model: 'deterministic', warnings };
}

export async function openCloudStreamWithFallback({ contents, systemInstruction, temperature = 0.45 }) {
  const warnings = [];
  const cf = getCloudflareConfig();
  if (cf && !isProviderCoolingDown('cloudflare')) {
    try {
      const upstream = await fetch(`https://api.cloudflare.com/client/v4/accounts/${cf.accountId}/ai/v1/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${cf.apiToken}` },
        body: JSON.stringify({
          model: cf.model,
          messages: geminiHistoryToOpenAiMessages(systemInstruction, contents),
          temperature,
          max_tokens: 180,
          stream: true,
        }),
      });
      if (upstream.ok && upstream.body) {
        return { upstream, kind: 'openai_sse', model: cf.model, llmBackend: 'cloud:cloudflare', warnings };
      }
      const isQ = upstream.status === 429 || upstream.status === 402;
      markProviderCooldown('cloudflare', isQ ? 300 : 60, `HTTP ${upstream.status}`);
      warnings.push({
        code: isQ ? 'CLOUD_QUOTA_FALLBACK' : 'CLOUD_ERROR_FALLBACK',
        source: 'cloud:cloudflare',
        message: isQ ? 'Cloudflare Workers AI 額度已達上限，已自動切換備援模型。' : 'Cloudflare Workers AI 暫時無回應，已自動切換備援模型。',
      });
    } catch (err) {
      markProviderCooldown('cloudflare', 60, err.message);
      warnings.push({ code: 'CLOUD_ERROR_FALLBACK', source: 'cloud:cloudflare', message: 'Cloudflare Workers AI 連線逾時，已自動切換備援模型。' });
    }
  }

  if (getGeminiKey() && !isProviderCoolingDown('gemini')) {
    try {
      const { upstream, model } = await openGeminiStream({ contents, systemInstruction, temperature });
      return { upstream, kind: 'gemini_sse', model, llmBackend: 'cloud:gemini', warnings };
    } catch (err) {
      const msg = String(err?.message || '');
      const isQ = /429|quota|resource_exhausted/i.test(msg);
      markProviderCooldown('gemini', isQ ? 300 : 60, msg);
      warnings.push({
        code: isQ ? 'CLOUD_QUOTA_FALLBACK' : 'CLOUD_ERROR_FALLBACK',
        source: 'cloud:gemini',
        message: isQ ? 'Gemini 雲端額度已達上限，已自動降級為確定性安全教練回覆。' : 'Gemini 雲端暫時無法連線，已自動降級為確定性安全教練回覆。',
      });
    }
  }
  return { upstream: null, kind: 'deterministic', model: 'deterministic', llmBackend: 'deterministic:fallback', warnings };
}

const ALLOWED_GEMINI_LIVE_MODELS = new Set(['gemini-4-live']);

function _getQuotaState() {
  const today = new Date().toISOString().slice(0, 10);
  const g = globalThis.__REPLY_VERCEL_QUOTA__;
  if (!g || g.date !== today) {
    globalThis.__REPLY_VERCEL_QUOTA__ = {
      date: today,
      liveSessionsUsed: 0,
      liveMinutesUsed: 0,
      lastLiveAtMs: 0,
    };
  }
  return globalThis.__REPLY_VERCEL_QUOTA__;
}

function _quotaCaps() {
  const toInt = (k, d) => {
    const n = Number(process.env[k]);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : d;
  };
  return {
    liveSessionsRpdCap: toInt('GEMINI_LIVE_SESSIONS_RPD_CAP', 60),
    liveMinutesRpdCap: toInt('GEMINI_LIVE_MINUTES_RPD_CAP', 180),
    liveMinIntervalSec: toInt('GEMINI_LIVE_MIN_INTERVAL_SEC', 3),
  };
}

export function getQuotaGuardSnapshot() {
  const st = _getQuotaState();
  const caps = _quotaCaps();
  return {
    reservePolicy: '50%_tier1_reserve',
    date: st.date,
    providers: {
      gemini: {
        live: {
          sessionsUsed: st.liveSessionsUsed,
          sessionsCap: caps.liveSessionsRpdCap,
          minutesUsed: Math.round(st.liveMinutesUsed * 100) / 100,
          minutesCap: caps.liveMinutesRpdCap,
          minIntervalSec: caps.liveMinIntervalSec,
        },
      },
    },
  };
}

export function tryAcquireLiveQuota(userId = '', reserveMinutes = 12.0) {
  const st = _getQuotaState();
  const caps = _quotaCaps();
  const now = Date.now();
  if (st.lastLiveAtMs > 0 && now - st.lastLiveAtMs < caps.liveMinIntervalSec * 1000) {
    return { ok: false, reason: 'Live 連線過於頻繁，請稍候再試' };
  }
  if (st.liveSessionsUsed + 1 > caps.liveSessionsRpdCap) {
    return { ok: false, reason: 'Live 每日保留額度已達上限 (50% Tier-1 保護)' };
  }
  if (st.liveMinutesUsed + reserveMinutes > caps.liveMinutesRpdCap) {
    return { ok: false, reason: 'Live 每日分鐘數保留額度已達上限 (50% Tier-1 保護)' };
  }
  st.liveSessionsUsed += 1;
  st.liveMinutesUsed += reserveMinutes;
  st.lastLiveAtMs = now;
  return { ok: true, userId };
}

export function releaseLiveQuota(reservedMinutes = 12.0) {
  const st = _getQuotaState();
  st.liveSessionsUsed = Math.max(0, st.liveSessionsUsed - 1);
  st.liveMinutesUsed = Math.max(0, Math.round((st.liveMinutesUsed - reservedMinutes) * 100) / 100);
}

export function reconcileLiveMinutes(reservedMinutes = 12.0, actualMinutes = 0) {
  const st = _getQuotaState();
  const safeActual = Math.max(0, Math.min(reservedMinutes, Number(actualMinutes) || 0));
  const delta = reservedMinutes - safeActual;
  if (delta > 0) {
    st.liveMinutesUsed = Math.max(0, Math.round((st.liveMinutesUsed - delta) * 100) / 100);
  }
}

export async function createGeminiLiveEphemeralToken(model = 'gemini-4-live', userId = '') {
  const apiKey = getGeminiKey();
  if (!apiKey) {
    return { success: false, status: 503, fallbackToLocalVoice: true, error: 'GEMINI_API_KEY not configured' };
  }
  const targetModel = String(model || process.env.GEMINI_LIVE_MODEL || 'gemini-4-live').trim();
  if (!ALLOWED_GEMINI_LIVE_MODELS.has(targetModel)) {
    return { success: false, status: 400, fallbackToLocalVoice: true, error: `Unsupported Gemini Live model: ${targetModel}` };
  }
  if (isProviderCoolingDown('gemini')) {
    return {
      success: false,
      status: 429,
      code: 'LIVE_QUOTA_COOLDOWN',
      fallbackToLocalVoice: true,
      error: 'Gemini 處於冷卻保護中，已切換本機語音模式',
    };
  }
  const acq = tryAcquireLiveQuota(userId, 12.0);
  if (!acq.ok) {
    return {
      success: false,
      status: 429,
      code: 'LIVE_QUOTA_RESERVE_REACHED',
      fallbackToLocalVoice: true,
      error: acq.reason,
    };
  }

  const nowMs = Date.now();
  const payload = {
    uses: 1,
    expireTime: new Date(nowMs + 15 * 60 * 1000).toISOString(),
    newSessionExpireTime: new Date(nowMs + 60 * 1000).toISOString(),
  };
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), 10000);
  try {
    const resp = await fetch('https://generativelanguage.googleapis.com/v1beta/auth_tokens', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    const respData = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      releaseLiveQuota(12.0);
      const errMsg = String(respData?.error?.message || `HTTP ${resp.status}`);
      const isQ = resp.status === 429 || /quota|resource_exhausted/i.test(errMsg);
      if (isQ) markProviderCooldown('gemini', 300, `auth_tokens HTTP ${resp.status}`);
      return {
        success: false,
        status: isQ ? 429 : 503,
        code: isQ ? 'LIVE_UPSTREAM_QUOTA' : 'LIVE_TOKEN_ERROR',
        fallbackToLocalVoice: true,
        error: 'Gemini Live 暫時無法取得連線憑證，已自動切換本機語音模式',
      };
    }
    const tokenName = String(respData?.name || '').trim();
    if (!tokenName) {
      releaseLiveQuota(12.0);
      return { success: false, status: 503, fallbackToLocalVoice: true, error: 'Empty ephemeral token response' };
    }
    return {
      success: true,
      token: tokenName,
      model: targetModel,
      wsUrl:
        'wss://generativelanguage.googleapis.com/ws/' +
        'google.ai.generativelanguage.v1beta.GenerativeService.' +
        `BidiGenerateContentConstrained?access_token=${encodeURIComponent(tokenName)}`,
      expiresInSec: 900,
    };
  } catch {
    releaseLiveQuota(12.0);
    return {
      success: false,
      status: 503,
      code: 'LIVE_TOKEN_ERROR',
      fallbackToLocalVoice: true,
      error: 'Gemini Live 連線初始化失敗，已自動切換本機語音模式',
    };
  } finally {
    clearTimeout(tid);
  }
}
