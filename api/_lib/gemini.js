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

export const COACH_PERSONA_STYLES = {
  zh: {
    female: '溫潤親切、直接俐落的專業女教練',
    male: '陽光沉穩、鼓勵帶節奏的男教練',
  },
  yue: {
    female: '爽快貼地、關心安全嘅粵語女教練',
    male: '紮實可靠、像兄弟一樣提醒動作的粵語男教練',
  },
  en: {
    female: 'Warm, sharp, encouraging hypertrophy coach',
    male: 'Grounded, upbeat, direct strength coach',
  },
};

// Layer-0 Safety Keyword Whitelist: ANY match MUST bypass cache & fast-track strictly
export const SAFETY_RISK_KEYWORDS_RE = /痛|酸|痠|刺痛|劇痛|拉傷|扭傷|扭到|抽筋|頭暈|暈|唔舒服|不舒服|手腕|腰|下背|膊頭|肩膀|肩|膝頭|膝蓋|手肘|胸悶|發麻|受傷|\b(?:pain|hurt|ache|aching|dizzy|strain|sprain|wrist|shoulder|elbow|knee|lower\s*back)\b/i;

export function hasSafetyRiskKeyword(text) {
  return SAFETY_RISK_KEYWORDS_RE.test(String(text || ''));
}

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
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash-lite',
  'gemini-flash-lite-latest',
  'gemini-2.5-flash',
  'gemini-flash-latest',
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
  return (process.env.GEMINI_CHAT_MODEL || process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite').trim();
}

export function getGeminiSttModel() {
  return (process.env.GEMINI_STT_MODEL || 'gemini-3.5-transcribe-live').trim();
}

export function getGeminiDecisionModel() {
  return (process.env.GEMINI_DECISION_MODEL || 'gemini-decision-1').trim();
}

export function getUserMonthlyTokenSoftCap() {
  const n = Number(process.env.USER_MONTHLY_TOKEN_SOFT_CAP);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 500000;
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
  const envExplicit = (process.env.GEMINI_CHAT_MODEL || process.env.GEMINI_MODEL || '').trim();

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
  } else if (['琪琪', '阿清', 'Kiki', 'kiki'].includes(personaStr)) {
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

export function sanitizeCoachReply(raw, langKey = 'zh') {
  let reply = String(raw || '').trim();
  reply = reply.replace(/<think>[\s\S]*?<\/think>/g, '');
  reply = reply.replace(/\*\*([^*]+)\*\*/g, '$1').replace(/[*`#]+/g, '');
  reply = reply.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F000}-\u{1F2FF}]/gu, '');
  reply = reply.replace(/(?:按|照|根據|依)?\s*MCP\s*(?:處方|工具|建議|系統)?[：:，,\s]*/gi, '');
  reply = reply.replace(/\[?(?:kb|memory):\/\/[^\s\]）)]+\]?/gi, '');
  reply = reply.replace(/[（(][^（）()]{1,60}[)）]/g, '');
  reply = reply.replace(/^(?:好的[，,]\s*沒問題[！!，,\s]*|沒問題[！!，,\s]*|身為你的?AI教練[，,\s]*)/, '');
  reply = reply.replace(/[\r\n]+/g, langKey === 'en' ? ' ' : '，');
  return reply.replace(/\s{2,}/g, ' ').trim();
}

export function buildCoachSystemPrompt(langKey, coachName, context = {}, agentRole = 'SUPERVISOR_AGENT', mcpPrescription = null, ragResults = [], orch = null) {
  const genderKey = (coachName === '小喬' || coachName === '琪琪' || coachName === 'Jennifer') ? 'female' : 'male';
  const coachStyle = (COACH_PERSONA_STYLES[langKey] && COACH_PERSONA_STYLES[langKey][genderKey]) || '親切直接、像真人站在旁邊的專業健身教練';

  const mcpResultObj = {};
  if (mcpPrescription && typeof mcpPrescription === 'object') {
    mcpResultObj.prescription = {
      exercise: mcpPrescription.exerciseName || '',
      weightKg: mcpPrescription.targetWeight,
      reps: mcpPrescription.targetReps,
      sets: mcpPrescription.sets,
      restSec: mcpPrescription.restSeconds || 120,
      swappedFrom: mcpPrescription.swappedFrom || null,
      prRejected: Boolean(mcpPrescription.prRejected),
      gearTip: mcpPrescription.gearTip || null,
    };
  }
  if (orch?.jointFallback?.success) {
    mcpResultObj.jointFallback = {
      tier: orch.jointFallback.tier,
      stopped: orch.jointFallback.previousExercise,
      replacedWith: orch.jointFallback.swappedExercise,
      weightKg: orch.jointFallback.convertedWeight,
      reps: orch.jointFallback.targetReps,
    };
  }
  if (orch?.workoutUpdate?.success) {
    mcpResultObj.workoutUpdated = {
      exercise: orch.workoutUpdate.exerciseName,
      weightKg: orch.workoutUpdate.weightKg,
      sets: orch.workoutUpdate.sets,
    };
  }
  if (orch?.mealLogged?.success) {
    mcpResultObj.mealLogged = {
      meal: orch.mealLogged.mealName,
      proteinG: orch.mealLogged.protein,
      calories: orch.mealLogged.calories,
    };
  }
  const mcpResultJson = Object.keys(mcpResultObj).length > 0 ? JSON.stringify(mcpResultObj) : '{}';
  const ragTxt = Array.isArray(ragResults) && ragResults.length > 0
    ? ragResults.slice(0, 2).map((r) => `${r.title}:${String(r.recommendation || '').slice(0, 70)}`).join('；')
    : '無';

  const workout = context?.workout && typeof context.workout === 'object' ? context.workout : null;
  const workoutLine = workout?.inWorkout
    ? `訓練中：${workout.exerciseName || '訓練動作'}（已完成 ${workout.completedSets ?? 0} 組）`
    : '目前非訓練組間。';

  if (langKey === 'en') {
    return [
      `You are HoldOn Coach's voice trainer (${coachName}, style: ${coachStyle}).`,
      'Your only job is to speak the backend-calculated result or knowledge like a real trainer standing next to the user.',
      'Rules:',
      '1. 1-2 spoken sentences only, 12-30 words max (up to 40 words for injury warnings).',
      '2. Pure spoken plain text ONLY. No Markdown, no emoji, no parentheses.',
      '3. Keep the first clause short (4-8 words) ending in comma or period so TTS starts instantly.',
      '4. NEVER do math. Copy ALL numbers from mcp_result_json verbatim.',
      "5. Jump straight to the point—never say 'As an AI coach'.",
      `mcp_result_json: ${mcpResultJson}`,
      `rag_context: ${ragTxt}`,
      workoutLine,
    ].join('\n');
  }

  const cantoneseNote = langKey === 'yue' ? '用自然廣東話口語回覆。' : '用自然繁體中文口語回覆，禁簡體字。';
  return [
    `你是 HoldOn Coach 的專屬語音健身教練（當前人設：${coachName}，語氣風格：${coachStyle}）。`,
    `你的唯一任務，是把後端系統已經計算好的結果（${mcpResultJson}）或查詢到的知識（${ragTxt}），用最自然、像真人教練站在旁邊講話的口吻轉述給學員。${cantoneseNote}`,
    '嚴格規則（違反會導致語音卡頓與爆預算）：',
    '1. 長度硬限制：每次回覆只能 1 至 2 句口語，總字數嚴格控制在 20 至 45 字內（除非涉及傷患警示，最多放寬至 60 字）。',
    '2. 純口語、禁格式：只輸出可以直接朗讀的純文字。禁止使用 Markdown（如星號、條列、標題）、禁止 Emoji、禁止括號補充說明。',
    '3. 標點切句優化：第一句請控制在 8 至 15 字內並以逗號或句號結束，方便語音系統立刻開始發聲。',
    '4. 絕不自行算數：所有重量、組數、卡路里數字必須 100% 照搬 mcp_result_json，不得自行加減或修改安全降載建議；若無數字則不要亂猜。',
    '5. 語氣自然：不要每次都講「好的，沒問題」「身為你的AI教練」，直接切入重點，像熟人對話。',
    workoutLine,
  ].join('\n');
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
    if (/2\.5/i.test(model)) {
      payload.generationConfig.thinkingConfig = { thinkingBudget: 0 };
    } else if (disableThinking || /3\.|flash-lite/i.test(model)) {
      payload.generationConfig.thinkingConfig = { thinkingLevel: 'minimal' };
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

export async function openGeminiStream({ contents, systemInstruction, temperature = 0.45, maxOutputTokens = 85 }) {
  const apiKey = getGeminiKey();
  if (!apiKey) {
    const err = new Error('GEMINI_API_KEY is not configured');
    err.code = 'NO_KEY';
    throw err;
  }

  const candidates = await getCandidateModels(apiKey);
  let lastError = new Error('No Gemini stream model available');
  for (const model of candidates) {
    const genCfg = { temperature, maxOutputTokens };
    if (/2\.5/i.test(model)) {
      genCfg.thinkingConfig = { thinkingBudget: 0 };
    } else {
      genCfg.thinkingConfig = { thinkingLevel: 'minimal' };
    }
    const payload = {
      contents,
      generationConfig: genCfg,
    };
    if (systemInstruction) {
      payload.systemInstruction = { parts: [{ text: systemInstruction }] };
    }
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

export async function openCloudStreamWithFallback({ contents, systemInstruction, temperature = 0.45, maxOutputTokens = 85 }) {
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
          max_tokens: maxOutputTokens,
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
      const { upstream, model } = await openGeminiStream({ contents, systemInstruction, temperature, maxOutputTokens });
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

export function getGeminiLiveModel() {
  return String(process.env.GEMINI_LIVE_MODEL || 'gemini-4-live').trim();
}

export function getQuotaGuardSnapshot() {
  const st = _getQuotaState();
  const caps = _quotaCaps();
  return {
    reservePolicy: '50%_tier1_reserve',
    date: st.date,
    monthlySoftCap: getUserMonthlyTokenSoftCap(),
    providers: {
      gemini: {
        live: {
          sessionsUsed: st.liveSessionsUsed,
          sessionsCap: caps.liveSessionsRpdCap,
          minutesUsed: Math.round(st.liveMinutesUsed * 100) / 100,
          minutesCap: caps.liveMinutesRpdCap,
          minIntervalSec: caps.liveMinIntervalSec,
        },
        chatModel: getGeminiModel(),
        sttModel: getGeminiSttModel(),
        decisionModel: getGeminiDecisionModel(),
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
  const targetModel = String(model || getGeminiLiveModel() || 'gemini-4-live').trim();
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

export async function createSttStreamToken(userId = '', capExceeded = false) {
  const apiKey = getGeminiKey();
  if (!apiKey) {
    return { success: false, status: 503, fallbackToLocalStt: true, error: 'GEMINI_API_KEY not configured' };
  }
  if (capExceeded) {
    return { success: false, status: 429, fallbackToLocalStt: true, textOnlyMode: true, error: '已達本月語音轉寫軟上限，改用本機辨識' };
  }
  if (isProviderCoolingDown('gemini')) {
    return { success: false, status: 429, fallbackToLocalStt: true, error: 'Gemini 冷卻保護中，改用本機 STT' };
  }
  const targetModel = getGeminiSttModel();
  const nowMs = Date.now();
  const payload = {
    uses: 1,
    expireTime: new Date(nowMs + 3 * 60 * 1000).toISOString(),
    newSessionExpireTime: new Date(nowMs + 45 * 1000).toISOString(),
  };
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), 8000);
  try {
    const resp = await fetch('https://generativelanguage.googleapis.com/v1beta/auth_tokens', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    const respData = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const errMsg = String(respData?.error?.message || ('HTTP ' + resp.status));
      if (resp.status === 429 || /quota|resource_exhausted/i.test(errMsg)) {
        markProviderCooldown('gemini', 180, 'stt auth_tokens HTTP ' + resp.status);
      }
      return { success: false, status: 503, fallbackToLocalStt: true, error: '串流 STT 憑證暫時無法取得，自動使用本機 STT' };
    }
    const tokenName = String(respData?.name || '').trim();
    if (!tokenName) {
      return { success: false, status: 503, fallbackToLocalStt: true, error: 'Empty STT token response' };
    }
    return {
      success: true,
      token: tokenName,
      model: targetModel,
      mode: 'transcribe_only',
      wsUrl:
        'wss://generativelanguage.googleapis.com/ws/' +
        'google.ai.generativelanguage.v1beta.GenerativeService.' +
        'BidiGenerateContentConstrained?access_token=' + encodeURIComponent(tokenName),
      expiresInSec: 180,
    };
  } catch {
    return { success: false, status: 503, fallbackToLocalStt: true, error: '串流 STT 初始化失敗，自動使用本機 STT' };
  } finally {
    clearTimeout(tid);
  }
}

export async function classifyWithGeminiDecisions(userMessage) {
  const apiKey = getGeminiKey();
  const msg = String(userMessage || '').trim();
  if (!apiKey || !msg || isProviderCoolingDown('gemini')) return null;

  const model = getGeminiDecisionModel();
  const payload = {
    model,
    input: msg,
    questions: {
      primary_intent: {
        type: 'choice',
        instructions: '使用者這句話最主要想做什麼？',
        criteria: {
          log_workout: '紀錄剛完成的組數、重量、次數或開始休息計時。',
          log_food: '陳述剛吃過或喝過的餐點與食物。',
          ask_training_plan: '詢問今天怎麼練、調整課表、換動作、降載或衝重量。',
          ask_nutrition: '詢問飲食選擇、熱量、蛋白質缺口或下一餐吃什麼。',
          casual_chat: '打招呼、閒聊、一般健身觀念或回顧問答。',
          undo_or_edit: '要求撤銷、取消或修改上一筆紀錄。',
        },
      },
      has_joint_pain: {
        type: 'noul',
        instructions: '使用者是否提到任何關節、肌肉的疼痛、發酸、緊繃、拉傷、頭暈或身體不適？',
        criteria: {
          true_description: '提到任何痛、酸、刺痛、拉傷、扭到、頭暈、唔舒服、手腕/腰/膊頭/膝頭不適。',
          false_description: '完全沒有提到身體疼痛、發酸或不適。',
        },
      },
      pain_area: {
        type: 'choice',
        instructions: '若有提到不適，最接近哪個部位？（沒有請選 none）',
        criteria: {
          none: '沒有提到任何不適部位。',
          wrist: '手腕、腕關節。',
          shoulder: '肩膀、膊頭、前三角。',
          elbow: '手肘、肘關節。',
          lower_back: '腰、下背、腰椎。',
          knee: '膝蓋、膝頭。',
          other: '其他身體部位或全身性頭暈。',
        },
      },
      has_fatigue_signal: {
        type: 'noul',
        instructions: '使用者是否提到沒睡飽、熬夜、很累、精神差或恢復不足？',
        criteria: {
          true_description: '提及睡眠不足、熬夜、沒力、很累、疲勞、精神差。',
          false_description: '沒有提及疲勞或睡眠不足。',
        },
      },
      has_low_appetite: {
        type: 'noul',
        instructions: '使用者是否提到胃口不好、吃不下或進食不足？',
        criteria: {
          true_description: '提及胃口差、吃不下、今天吃很少、少吃、沒食慾。',
          false_description: '沒有提及食慾差或進食不足。',
        },
      },
      needs_mcp_calculation: {
        type: 'noul',
        instructions: '這句話是否需要查詢歷史數據、計算重量組數、降載建議或計算營養熱量？',
        criteria: {
          true_description: '需要系統計算重量/組數/降載/關節替代/熱量或蛋白質缺口。',
          false_description: '純打招呼、閒聊或無需計算的短回覆。',
        },
      },
      needs_spoken_reply: {
        type: 'noul',
        instructions: '是否需要語音教練開口回覆（單純報組數或記食物若無風險可為 no，詢問或閒聊為 yes）？',
        criteria: {
          true_description: '使用者在提問、尋求建議、閒聊或表達不適，需要教練說話。',
          false_description: '單純報組數、計時或重複記食物且無風險，只需提示音與確認卡。',
        },
      },
      cacheable_command: {
        type: 'noul',
        instructions: '這是否為不含身體不適、且未來可重複使用的標準短指令？',
        criteria: {
          true_description: '標準短紀錄指令，例如固定餐點、報重量組數、休息計時，且無疼痛風險。',
          false_description: '開放問題、閒聊、含任何身體不適或高度一次性語句。',
        },
      },
    },
  };

  const t0 = Date.now();
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), 5000);
  try {
    const resp = await fetch('https://generativelanguage.googleapis.com/v1beta/decisions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!resp.ok) return null;
    const data = await resp.json().catch(() => ({}));
    const answers = data?.answers;
    if (!answers || typeof answers !== 'object') return null;
    const noul = (k, th = 0.5) => Number(answers[k]?.noul ?? 0) >= th;
    const choice = (k, d) => String(answers[k]?.choice || d);
    const hasPain = noul('has_joint_pain', 0.35) || hasSafetyRiskKeyword(msg);
    const cacheable = !hasPain && noul('cacheable_command', 0.65);
    return {
      source: 'gemini_decision',
      model,
      latencyMs: Date.now() - t0,
      inputTokens: Number(data?.usage?.total_input_tokens || data?.usage?.input_tokens || 0),
      primary_intent: choice('primary_intent', 'casual_chat'),
      confidence: Number(answers.primary_intent?.confidence || 0.75),
      has_joint_pain: hasPain,
      pain_area: hasPain ? choice('pain_area', 'none') : 'none',
      has_fatigue_signal: noul('has_fatigue_signal', 0.5),
      has_low_appetite: noul('has_low_appetite', 0.5),
      needs_mcp_calculation: noul('needs_mcp_calculation', 0.45),
      needs_spoken_reply: noul('needs_spoken_reply', 0.5),
      cacheable_command: cacheable,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(tid);
  }
}
