import crypto from 'node:crypto';
import { getUserMonthlyTokenSoftCap, hasSafetyRiskKeyword } from './gemini.js';
import {
  listMcpResources,
  normalizeRoleForRag,
  readMcpResource,
  retrieveRagWithDiagnostics,
} from './rag.js';

const JWT_SECRET = (
  process.env.JWT_SECRET ||
  process.env.HOLDON_JWT_SECRET ||
  process.env.GEMINI_API_KEY ||
  'reply-vercel-isolation-jwt-secret-v2'
).trim();

const ADMIN_SECRET = `${JWT_SECRET}::admin_rbac`;
const DEFAULT_ADMIN_PIN = (process.env.COACH_ADMIN_PIN || '8888').trim();

// Global warm-container isolated partition store (keyed strictly by user_id)
const GLOBAL_STORE = globalThis.__REPLY_ISOLATION_STORE__ || (globalThis.__REPLY_ISOLATION_STORE__ = {
  usersById: new Map(),
  userIdByUsername: new Map(),
  workoutLogs: new Map(),
  dietLogs: new Map(),
  restLogs: new Map(),
  chatHistory: new Map(),
  episodicMemory: new Map(),
  telemetryLogs: new Map(),
  coachProfiles: new Map(),
  apiUsageLogs: new Map(),
  utteranceCache: new Map(),
  undoRegistry: new Map(),
  voiceInteractionLogs: new Map(),
});

export const BIOMECHANICS_GLOBAL = {
  scope: 'global',
  readOnly: true,
  exercises: {
    bp: { id: 'bp', name: '平躺槓鈴臥推', cat: 'chest', jointStress: { wrist: 3, shoulder: 3, elbow: 2 }, fallbackTier2: 'chest_machine', loadRatio: 0.9 },
    db_press: { id: 'db_press', name: '平躺啞鈴臥推', cat: 'chest', jointStress: { wrist: 2, shoulder: 2, elbow: 2 }, fallbackTier2: 'chest_machine', loadRatio: 1.15 },
    chest_machine: { id: 'chest_machine', name: '座姿器械推胸', cat: 'chest', jointStress: { wrist: 1, shoulder: 1, elbow: 1 }, fallbackTier2: 'chest_machine', loadRatio: 1.0 },
    lat_pulldown: { id: 'lat_pulldown', name: '滑輪下拉', cat: 'back', jointStress: { wrist: 1, shoulder: 1, elbow: 2 }, fallbackTier2: 'seated_row', loadRatio: 1.0 },
    seated_row: { id: 'seated_row', name: '坐姿滑輪划船', cat: 'back', jointStress: { wrist: 1, shoulder: 1, elbow: 1 }, fallbackTier2: 'seated_row', loadRatio: 1.0 },
    sq: { id: 'sq', name: '槓鈴深蹲', cat: 'legs', jointStress: { knee: 3, lowerBack: 3 }, fallbackTier2: 'leg_press', loadRatio: 1.4 },
    leg_press: { id: 'leg_press', name: '器械腿推', cat: 'legs', jointStress: { knee: 2, lowerBack: 1 }, fallbackTier2: 'leg_press', loadRatio: 1.0 },
  },
};

function b64urlEncode(buf) {
  return Buffer.from(buf).toString('base64').replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function b64urlDecode(str) {
  const pad = str.length % 4 === 0 ? '' : '='.repeat(4 - (str.length % 4));
  return Buffer.from(str.replace(/-/g, '+').replace(/_/g, '/') + pad, 'base64');
}

export function hashPassword(password, saltHex = '') {
  const salt = saltHex || crypto.randomBytes(16).toString('hex');
  const dk = crypto.pbkdf2Sync(String(password), Buffer.from(salt, 'hex'), 120000, 32, 'sha256').toString('hex');
  return `pbkdf2_sha256$120000$${salt}$${dk}`;
}

export function verifyPassword(password, storedHash) {
  if (!storedHash || !String(storedHash).startsWith('pbkdf2_sha256$')) return false;
  const parts = String(storedHash).split('$');
  if (parts.length !== 4) return false;
  const [, iterStr, salt, expectedHex] = parts;
  const dk = crypto.pbkdf2Sync(String(password), Buffer.from(salt, 'hex'), Number(iterStr) || 120000, 32, 'sha256').toString('hex');
  try {
    return crypto.timingSafeEqual(Buffer.from(dk, 'utf8'), Buffer.from(expectedHex, 'utf8'));
  } catch {
    return false;
  }
}

export function issueAuthJwt(userId, role = 'user', ttlSec = 86400 * 14) {
  const now = Math.floor(Date.now() / 1000);
  const header = b64urlEncode(JSON.stringify({ alg: 'HS256', typ: 'JWT' }));
  const payload = b64urlEncode(
    JSON.stringify({
      sub: String(userId),
      role: role === 'admin' ? 'admin' : 'user',
      iat: now,
      exp: now + ttlSec,
      jti: crypto.randomBytes(8).toString('hex'),
    })
  );
  const sig = b64urlEncode(crypto.createHmac('sha256', JWT_SECRET).update(`${header}.${payload}`).digest());
  return `${header}.${payload}.${sig}`;
}

export function verifyAuthJwt(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.trim().split('.');
  if (parts.length !== 3) return null;
  const [h, p, s] = parts;
  const expected = b64urlEncode(crypto.createHmac('sha256', JWT_SECRET).update(`${h}.${p}`).digest());
  try {
    if (!crypto.timingSafeEqual(Buffer.from(s, 'utf8'), Buffer.from(expected, 'utf8'))) return null;
    const claims = JSON.parse(b64urlDecode(p).toString('utf8'));
    if (!claims?.sub || Number(claims.exp || 0) < Math.floor(Date.now() / 1000)) return null;
    return { userId: String(claims.sub), role: claims.role === 'admin' ? 'admin' : 'user' };
  } catch {
    return null;
  }
}

export function buildSessionCookie(token, maxAgeSec = 86400 * 14) {
  if (!token || maxAgeSec <= 0) {
    return 'holdon_session=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax';
  }
  return `holdon_session=${token}; Path=/; Max-Age=${maxAgeSec}; HttpOnly; SameSite=Lax; Secure`;
}

export function issueAdminToken(actorId = 'admin_console') {
  const exp = Math.floor(Date.now() / 1000) + 86400;
  const raw = `${actorId}:${exp}`;
  const sig = crypto.createHmac('sha256', ADMIN_SECRET).update(raw).digest('hex');
  return `${Buffer.from(raw, 'utf8').toString('base64url')}.${sig}`;
}

export function verifyAdminAccess(req) {
  const admHdr = String(req.headers['x-admin-token'] || '').trim();
  if (admHdr && admHdr.includes('.')) {
    const [b64, sig] = admHdr.split('.', 2);
    try {
      const raw = Buffer.from(b64, 'base64url').toString('utf8');
      const [, expStr] = raw.split(':');
      const expected = crypto.createHmac('sha256', ADMIN_SECRET).update(raw).digest('hex');
      if (Number(expStr) >= Math.floor(Date.now() / 1000) && crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(expected))) {
        return true;
      }
    } catch {
      // fall through
    }
  }
  const auth = extractAuthenticatedUser(req);
  return Boolean(auth.userId && auth.role === 'admin');
}

export function verifyAdminPin(pin) {
  const p = String(pin || '').trim();
  if (!p || p.length !== DEFAULT_ADMIN_PIN.length) return false;
  return crypto.timingSafeEqual(Buffer.from(p, 'utf8'), Buffer.from(DEFAULT_ADMIN_PIN, 'utf8'));
}

export function extractTokenFromReq(req) {
  const authHdr = String(req.headers['authorization'] || '').trim();
  if (authHdr.toLowerCase().startsWith('bearer ')) {
    const t = authHdr.slice(7).trim();
    if (t) return t;
  }
  const cookieRaw = String(req.headers['cookie'] || '');
  for (const seg of cookieRaw.split(';')) {
    const trimmed = seg.trim();
    if (trimmed.startsWith('holdon_session=')) {
      return decodeURIComponent(trimmed.slice('holdon_session='.length).trim());
    }
  }
  return '';
}

export function extractAuthenticatedUser(req) {
  const tok = extractTokenFromReq(req);
  if (!tok) {
    return { userId: null, role: null, status: 401, error: '未登入或缺少驗證 Token，請先登入帳號' };
  }
  const verified = verifyAuthJwt(tok);
  if (!verified) {
    return { userId: null, role: null, status: 401, error: '登入憑證已過期或無效，請重新登入' };
  }
  return { userId: verified.userId, role: verified.role, status: 200, error: null };
}

export function enforceUserIsolation(req, requestedUserId = '') {
  const auth = extractAuthenticatedUser(req);
  if (auth.error) {
    if (verifyAdminAccess(req)) {
      const target = String(requestedUserId || req.headers['x-user-id'] || 'admin_console').trim();
      return { userId: target, role: 'admin', status: 200, error: null };
    }
    return auth;
  }
  const reqUid = String(requestedUserId || '').trim();
  const hdrUid = String(req.headers['x-user-id'] || '').trim();
  for (const cand of [reqUid, hdrUid]) {
    if (cand && cand !== auth.userId && auth.role !== 'admin') {
      return { userId: null, role: null, status: 403, error: `權限拒絕：嚴禁越權存取其他帳號資料 (${cand})` };
    }
  }
  return { userId: auth.userId, role: auth.role, status: 200, error: null };
}

export function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

export function nowIso() {
  return new Date().toISOString().replace('T', ' ').slice(0, 19);
}

export function getOrInitUser(userId, defaults = {}) {
  let u = GLOBAL_STORE.usersById.get(userId);
  if (!u) {
    u = {
      user_id: userId,
      username: defaults.username || '',
      password_hash: defaults.password_hash || '',
      name: defaults.name || defaults.username || '學員',
      role: defaults.role === 'admin' ? 'admin' : 'user',
      gender: defaults.gender || 'male',
      age: Number(defaults.age || 25),
      weight: Number(defaults.weight || 70),
      height: Number(defaults.height || 175),
      body_fat: defaults.body_fat ?? null,
      goal: defaults.goal || 'muscle',
      experience: defaults.experience || 'intermediate',
      frame_type: defaults.frame_type || 'medium',
      weekly_days: Number(defaults.weekly_days || 4),
      diet_style: defaults.diet_style || 'eating_out',
      diet_restrictions: defaults.diet_restrictions || '[]',
      preferred_lang: defaults.preferred_lang || 'zh',
      preferred_voice: defaults.preferred_voice || 'Qiao',
      onboarding_completed: defaults.onboarding_completed ? 1 : 0,
      target_calories: Number(defaults.target_calories || 2200),
      target_protein: Number(defaults.target_protein || 140),
      routines_json: defaults.routines_json || '[]',
      history_json: defaults.history_json || '[]',
      updated_at: nowIso(),
    };
    GLOBAL_STORE.usersById.set(userId, u);
    if (u.username) GLOBAL_STORE.userIdByUsername.set(u.username.toLowerCase(), userId);
  }
  return u;
}

export function safeUserDict(u) {
  if (!u) return null;
  const copy = { ...u, has_password: Boolean(u.password_hash) };
  delete copy.password_hash;
  return copy;
}

export function getStoreLists(userId) {
  if (!GLOBAL_STORE.workoutLogs.has(userId)) GLOBAL_STORE.workoutLogs.set(userId, []);
  if (!GLOBAL_STORE.dietLogs.has(userId)) GLOBAL_STORE.dietLogs.set(userId, []);
  if (!GLOBAL_STORE.restLogs.has(userId)) GLOBAL_STORE.restLogs.set(userId, []);
  if (!GLOBAL_STORE.chatHistory.has(userId)) GLOBAL_STORE.chatHistory.set(userId, []);
  if (!GLOBAL_STORE.episodicMemory.has(userId)) GLOBAL_STORE.episodicMemory.set(userId, []);
  if (!GLOBAL_STORE.telemetryLogs.has(userId)) GLOBAL_STORE.telemetryLogs.set(userId, []);
  if (!GLOBAL_STORE.coachProfiles.has(userId)) {
    GLOBAL_STORE.coachProfiles.set(userId, {
      userId,
      anthropometrics: { wristCircumferenceCm: null, injuryHistory: [] },
      episodicExceptions: [],
      recoveryBaseline: { avgSleepHours: 7.5 },
    });
  }
  return {
    workoutLogs: GLOBAL_STORE.workoutLogs.get(userId),
    dietLogs: GLOBAL_STORE.dietLogs.get(userId),
    restLogs: GLOBAL_STORE.restLogs.get(userId),
    chatHistory: GLOBAL_STORE.chatHistory.get(userId),
    episodicMemory: GLOBAL_STORE.episodicMemory.get(userId),
    telemetryLogs: GLOBAL_STORE.telemetryLogs.get(userId),
    coachProfile: GLOBAL_STORE.coachProfiles.get(userId),
  };
}

export function upsertEpisodicMemory(userId, category, memKey, content, ruleObj = {}) {
  if (!userId || !content) return;
  const { episodicMemory } = getStoreLists(userId);
  const id = crypto.createHash('md5').update(`${userId}::${category}::${memKey}`).digest('hex').slice(0, 16);
  const entry = {
    id,
    user_id: userId,
    record_date: todayIso(),
    scope: 'user',
    category,
    mem_key: memKey,
    content: String(content).trim(),
    rule_json: JSON.stringify(ruleObj || {}),
    source: 'mcp_auto',
    updated_at: nowIso(),
  };
  const idx = episodicMemory.findIndex((m) => m.category === category && m.mem_key === memKey);
  if (idx >= 0) episodicMemory[idx] = entry;
  else episodicMemory.unshift(entry);
}

export function commitEpisodicException(userId, rule) {
  const { coachProfile } = getStoreLists(userId);
  const clean = {
    exerciseId: String(rule.exerciseId || 'bp'),
    rule: rule.rule || 'ban',
    joint: rule.joint || '',
    reason: rule.reason || '關節安全保護例外規則',
    updatedAt: nowIso(),
  };
  coachProfile.episodicExceptions = [
    clean,
    ...(coachProfile.episodicExceptions || []).filter((e) => !(e.exerciseId === clean.exerciseId && e.rule === clean.rule)),
  ].slice(0, 30);
  upsertEpisodicMemory(userId, 'exercise_preference', `episodic_${clean.exerciseId}_${clean.rule}`, `[${clean.exerciseId}] ${clean.rule}: ${clean.reason}`, clean);
  return coachProfile;
}

export function appendChatTurn(userId, role, text, agent = '') {
  if (!userId || !text) return;
  const clean = String(text).trim();
  const isWelcome = /準備開練了嗎|準備好開練|我是你的私人教練|歡迎回來|Ready to train/i.test(clean) ? 1 : 0;
  const { chatHistory } = getStoreLists(userId);
  const last = chatHistory[chatHistory.length - 1];
  if (last && last.role === role && last.text === clean) return;
  chatHistory.push({
    id: chatHistory.length + 1,
    user_id: userId,
    record_date: todayIso(),
    role,
    text: clean,
    agent,
    is_welcome: isWelcome,
    created_at: nowIso(),
  });
}

export function getStatelessRecentTurns(userId, maxTurns = 4) {
  const { chatHistory } = getStoreLists(userId);
  return chatHistory
    .filter((c) => !c.is_welcome && c.text)
    .slice(-maxTurns * 2)
    .map((c) => ({ role: c.role === 'user' ? 'user' : 'assistant', content: c.text }));
}

export function buildBootstrapPayload(userId) {
  const existed = GLOBAL_STORE.usersById.has(userId);
  const u = getOrInitUser(userId);
  const lists = getStoreLists(userId);
  const dStr = todayIso();
  let routines = [];
  let history = [];
  try { routines = JSON.parse(u.routines_json || '[]'); } catch {}
  try { history = JSON.parse(u.history_json || '[]'); } catch {}

  const todayMeals = lists.dietLogs.filter((d) => d.record_date === dStr);
  const cCal = todayMeals.reduce((s, m) => s + Number(m.calories || 0), 0);
  const cProt = todayMeals.reduce((s, m) => s + Number(m.protein || 0), 0);
  const todayRest = lists.restLogs.find((r) => r.record_date === dStr) || null;

  return {
    success: true,
    coldStartHydration: !existed,
    userId,
    dateStr: dStr,
    user: safeUserDict(u),
    routines,
    history,
    todayWorkouts: lists.workoutLogs.filter((w) => w.record_date === dStr),
    todayNutrition: {
      userId,
      dateStr: dStr,
      mealCount: todayMeals.length,
      meals: todayMeals,
      consumedCalories: Math.round(cCal),
      targetCalories: Number(u.target_calories || 2200),
      proteinConsumed: Math.round(cProt),
      proteinTarget: Number(u.target_protein || 140),
      proteinGapG: Math.max(0, Math.round(Number(u.target_protein || 140) - cProt)),
    },
    todayRecovery: todayRest
      ? {
          userId,
          dateStr: dStr,
          sleepHours: todayRest.sleep_hours,
          sleepQuality: todayRest.sleep_quality,
          readinessScore: todayRest.readiness_score,
          soreness: {},
        }
      : null,
    workoutLogs: lists.workoutLogs.slice(0, 50),
    dietLogs: lists.dietLogs.slice(0, 50),
    restLogs: lists.restLogs.slice(0, 30),
    memories: lists.episodicMemory,
    episodicMemories: lists.episodicMemory,
    coachProfile: lists.coachProfile,
    conversations: lists.chatHistory.filter((c) => !c.is_welcome).slice(-12),
    snapshots: [],
  };
}

export function evaluateServerCoachOrchestration(userId, message, agentRole = 'SUPERVISOR_AGENT', options = {}) {
  const t = String(message || '').trim();
  const lists = getStoreLists(userId);
  const u = getOrInitUser(userId);
  const banned = new Set((lists.coachProfile.episodicExceptions || []).filter((e) => e.rule === 'ban').map((e) => e.exerciseId));
  const normRole = normalizeRoleForRag(agentRole);

  let ragDiag = { results: [], warnings: [], sourcesQueried: [] };
  if (t.length >= 2) {
    try {
      ragDiag = retrieveRagWithDiagnostics(t, {
        topK: 2,
        userId,
        userMemories: lists.episodicMemory || [],
        scopeFilter: 'global',
        agentRole: normRole,
      });
    } catch (err) {
      ragDiag = {
        results: [],
        warnings: [{ code: 'RAG_DEGRADED', source: 'rag', message: `知識檢索暫時異常（${err.message}），已切換為確定性處方規則。` }],
        sourcesQueried: [],
      };
    }
  }
  const ragResults = ragDiag.results || [];
  const ragTitles = ragResults.map((r) => r.title).filter(Boolean);
  const ragUris = ragResults.map((r) => r.uri).filter(Boolean);
  const ragExtras = {
    ragResults,
    ragTitles,
    ragUris,
    degradationWarnings: ragDiag.warnings || [],
  };
  const ragToolTag = ragResults.length > 0 ? ['mcp_query_coach_rag'] : [];

  // 1. Refuse / Rest intent
  if (/(?:好攰|好累|唔練|不練|唔去|不去|休息一天|今日算了|skip|rest today)/i.test(t) && !/(?:點解|為什麼|\?|？)/.test(t)) {
    return {
      semanticIntent: { intent: 'SKIP_OR_REST', confidence: 0.96, requires_prescription: false, route: 'SUPERVISOR_AGENT', involvedAgents: ['recovery'] },
      mcpPrescription: null,
      jointFallback: null,
      system2Intervened: false,
      mcpToolsCalled: ['mcp_get_holistic_readiness', ...ragToolTag],
      ...ragExtras,
    };
  }

  // 2. Clear Wrist / Joint Pain -> Tier 2 Fallback + Permanent User-Scoped Episodic Memory
  const decSig = (options && options.decisionSignals) || {};
  const isWristPain = (/(?:手腕|腕|wrist)/i.test(t) && /(?:痛|刺痛|酸|痠|好幼|偏細|折腕|唔舒服|不舒服|hurt|pain|ache)/i.test(t))
    || (Boolean(decSig.has_joint_pain) && decSig.pain_area === 'wrist');
  const isShoulderPain = (/(?:肩|膊頭|shoulder)/i.test(t) && /(?:痛|刺痛|酸|痠|拉傷|唔舒服|不舒服|hurt|pain|ache)/i.test(t))
    || (Boolean(decSig.has_joint_pain) && decSig.pain_area === 'shoulder');
  if (isWristPain || isShoulderPain) {
    const joint = isWristPain ? 'wrist' : 'shoulder';
    const prevExId = /啞鈴/.test(t) ? 'db_press' : 'bp';
    const prevName = prevExId === 'db_press' ? '平躺啞鈴臥推' : '平躺槓鈴臥推';
    const convWeight = Math.max(15, Math.round((Number(u.weight || 70) * 0.45) / 2.5) * 2.5);
    commitEpisodicException(userId, {
      exerciseId: prevExId,
      rule: 'ban',
      joint,
      reason: `${joint === 'wrist' ? '手腕' : '肩關節'}保護：避開${prevName}，改用座姿器械推胸`,
    });
    if (isWristPain) {
      upsertEpisodicMemory(userId, 'injury_history', 'wrist_pain', '手腕較幼／臥推易痛，已永久避開槓鈴臥推並改用座姿器械推胸');
    }
    lists.workoutLogs.unshift({
      id: Date.now(),
      user_id: userId,
      record_date: todayIso(),
      routine_name: 'AI 安全調整課表',
      exercise_id: 'chest_machine',
      exercise_name: '座姿器械推胸',
      weight_kg: convWeight,
      sets: 3,
      reps_min: 10,
      reps_max: 12,
      status: 'active',
      replaced_exercise_id: prevExId,
      updated_at: nowIso(),
    });
    const jointFallback = {
      success: true,
      tier: 2,
      joint,
      previousExerciseId: prevExId,
      previousExercise: prevName,
      swappedExerciseId: 'chest_machine',
      swappedExercise: '座姿器械推胸',
      convertedWeight: convWeight,
      targetReps: [10, 12],
      memoryCommitted: true,
      dbUpdated: true,
      message: `已將「${prevName}」替換為「座姿器械推胸」(${convWeight}kg × 10–12下) 並寫入個人長期保護記憶`,
    };
    return {
      semanticIntent: { intent: 'MODIFY_ACTIVE_WORKOUT', confidence: 0.96, requires_prescription: true, route: 'SUPERVISOR_AGENT', involvedAgents: ['recovery', 'training'] },
      mcpPrescription: null,
      jointFallback,
      system2Intervened: true,
      mcpToolsCalled: ['mcp_execute_joint_fallback', 'mcp_commit_episodic_memory', 'mcp_update_workout_plan', ...ragToolTag],
      ...ragExtras,
    };
  }

  // 3. Create Workout Intent (Chest / Back / Legs) respecting isolated user episodic bans!
  if (/(?:練胸|胸推|推胸|推日|chest|練背|拉日|back|練腿|深蹲|leg)/i.test(t)) {
    let exId = 'bp';
    if (/(?:練背|拉日|滑輪|back)/i.test(t)) exId = 'lat_pulldown';
    else if (/(?:練腿|深蹲|leg)/i.test(t)) exId = 'sq';
    if (exId === 'bp' && (banned.has('bp') || u.frame_type === 'small')) {
      exId = 'chest_machine';
    }
    const meta = BIOMECHANICS_GLOBAL.exercises[exId] || BIOMECHANICS_GLOBAL.exercises.bp;
    const baseKg = exId === 'sq' ? 60 : 50;
    const rx = {
      exerciseId: meta.id,
      exerciseName: meta.name,
      targetWeight: baseKg,
      sets: 3,
      targetReps: [8, 12],
      restSeconds: 120,
      jointStress: meta.jointStress,
      gearTip: banned.has('bp') ? '配戴護腕穩定腕關節' : '',
    };
    lists.workoutLogs.unshift({
      id: Date.now(),
      user_id: userId,
      record_date: todayIso(),
      routine_name: `今日${meta.name}課表`,
      exercise_id: meta.id,
      exercise_name: meta.name,
      weight_kg: rx.targetWeight,
      sets: rx.sets,
      reps_min: 8,
      reps_max: 12,
      status: 'active',
      updated_at: nowIso(),
    });
    return {
      semanticIntent: { intent: 'CREATE_WORKOUT', confidence: 0.94, requires_prescription: true, route: 'SUPERVISOR_AGENT', involvedAgents: ['recovery', 'training'] },
      mcpPrescription: rx,
      jointFallback: null,
      system2Intervened: false,
      mcpToolsCalled: ['mcp_get_holistic_readiness', 'mcp_compute_double_progression', 'mcp_update_workout_plan', ...ragToolTag],
      ...ragExtras,
    };
  }

  return {
    semanticIntent: { intent: 'GENERAL_CHAT', confidence: 0.8, requires_prescription: false, route: 'SUPERVISOR_AGENT', involvedAgents: [] },
    mcpPrescription: null,
    jointFallback: null,
    system2Intervened: false,
    mcpToolsCalled: [...ragToolTag],
    ...ragExtras,
  };
}

export function buildDeterministicCoachReply(langKey, coachName, orch, userMessage) {
  if (orch?.jointFallback) {
    const fb = orch.jointFallback;
    return langKey === 'yue'
      ? `收到，手腕痛千祈唔好硬推！我已經幫你記低並永久避開「${fb.previousExercise}」，今日改做手腕零壓迫嘅【${fb.swappedExercise}】（${fb.convertedWeight}kg × 10–12 下），記得戴埋護腕保護關節！`
      : `收到，關節不適千萬別硬撐！已經幫你記下並避開「${fb.previousExercise}」，改換關節壓力最低的【${fb.swappedExercise}】（${fb.convertedWeight}kg × 10–12 下）並寫入你的專屬安全記憶！`;
  }
  if (orch?.semanticIntent?.intent === 'SKIP_OR_REST') {
    return langKey === 'yue'
      ? `收到，今日覺得攰就好好休息充電啦！補夠水份同蛋白質、早啲瞓，身體恢復好我哋下次再戰。`
      : `沒問題，今天覺得累就安心休息充電！把蛋白質和睡眠補足，等恢復到位我們下次再練。`;
  }
  if (orch?.mcpPrescription) {
    const rx = orch.mcpPrescription;
    return langKey === 'yue'
      ? `好呀！今日幫你安排咗【${rx.exerciseName}】主項，目標 ${rx.targetWeight}kg 做 ${rx.sets} 組 × 8–12 下，組間休 ${rx.restSeconds} 秒，熱好身就可以開波！`
      : `沒問題！今天幫你排好【${rx.exerciseName}】，目標 ${rx.targetWeight}kg × ${rx.sets} 組 × 8–12 下（組間休息 ${rx.restSeconds} 秒），先從熱身組開始吧！`;
  }
  return langKey === 'yue'
    ? `我係${coachName}，隨時同我講今日想練咩部位、改重量或者記錄飲食都得！`
    : `我是${coachName}，隨時告訴我今天想練哪裡、調整重量或記錄飲食都可以！`;
}

// Server-Injected MCP JSON-RPC 2.0 Registry (ZERO userId in inputSchema!)
const ROLE_TOOL_ALLOWLIST = {
  SUPERVISOR_AGENT: new Set([
    'mcp_get_holistic_readiness',
    'mcp_compute_double_progression',
    'mcp_execute_joint_fallback',
    'mcp_commit_episodic_memory',
    'mcp_query_nutrition_status',
    'mcp_query_coach_rag',
    'mcp_update_workout_plan',
    'mcp_log_meal',
  ]),
  TRAINING_AGENT: new Set([
    'mcp_get_holistic_readiness',
    'mcp_compute_double_progression',
    'mcp_execute_joint_fallback',
    'mcp_commit_episodic_memory',
    'mcp_query_coach_rag',
    'mcp_update_workout_plan',
  ]),
  DIET_AGENT: new Set([
    'mcp_query_nutrition_status',
    'mcp_commit_episodic_memory',
    'mcp_query_coach_rag',
    'mcp_log_meal',
  ]),
  RECOVERY_AGENT: new Set([
    'mcp_get_holistic_readiness',
    'mcp_commit_episodic_memory',
    'mcp_query_coach_rag',
  ]),
};

const MCP_TOOLS_SCHEMA = [
  { name: 'mcp_get_holistic_readiness', description: 'Read holistic readiness for current session user', inputSchema: { type: 'object', properties: { targetMuscleGroup: { type: 'string' } }, required: [] } },
  { name: 'mcp_compute_double_progression', description: 'Compute 8-12 double progression for current session user', inputSchema: { type: 'object', properties: { exerciseId: { type: 'string' } }, required: ['exerciseId'] } },
  { name: 'mcp_execute_joint_fallback', description: 'Execute Two-Tier joint safety fallback for current session user', inputSchema: { type: 'object', properties: { exerciseId: { type: 'string' }, painLevel: { type: 'number' }, jointName: { type: 'string' } }, required: ['exerciseId'] } },
  { name: 'mcp_commit_episodic_memory', description: 'Commit user-isolated episodic exception rule', inputSchema: { type: 'object', properties: { exceptionRule: { type: 'object' } }, required: ['exceptionRule'] } },
  { name: 'mcp_query_nutrition_status', description: 'Evaluate isolated daily macro status and allergy restrictions', inputSchema: { type: 'object', properties: { consumedCalories: { type: 'number' }, targetCalories: { type: 'number' } }, required: [] } },
  { name: 'mcp_query_coach_rag', description: 'Retrieve source-verified sports science & gear guidance with Jaccard x priority ranking', inputSchema: { type: 'object', properties: { query: { type: 'string' }, topK: { type: 'integer' }, simulateBrokenBackend: { type: 'boolean' } }, required: ['query'] } },
  { name: 'mcp_update_workout_plan', description: 'Persist workout prescription under current session user', inputSchema: { type: 'object', properties: { exerciseId: { type: 'string' }, weightKg: { type: 'number' }, sets: { type: 'number' } }, required: ['exerciseId'] } },
  { name: 'mcp_log_meal', description: 'Persist structured meal entry under current session user', inputSchema: { type: 'object', properties: { mealName: { type: 'string' }, calories: { type: 'number' }, protein: { type: 'number' } }, required: ['mealName'] } },
];

export function handleMcpJsonRpc(body, sessionUserId, defaultRole = 'SUPERVISOR_AGENT') {
  const id = body?.id ?? null;
  const method = body?.method || '';
  const params = body?.params || {};
  const role = normalizeRoleForRag(params.agentRole || defaultRole || 'SUPERVISOR_AGENT');
  const allowed = ROLE_TOOL_ALLOWLIST[role] || ROLE_TOOL_ALLOWLIST.SUPERVISOR_AGENT;

  if (method === 'initialize') {
    return {
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion: '2025-03-26',
        capabilities: {
          tools: { listChanged: true },
          resources: { subscribe: false, listChanged: true },
        },
        serverInfo: { name: 'reply-coach-mcp', version: '1.2.0' },
        agentRole: role,
      },
    };
  }
  if (method === 'notifications/initialized') {
    return null;
  }
  if (method === 'tools/list') {
    return {
      jsonrpc: '2.0',
      id,
      result: {
        tools: MCP_TOOLS_SCHEMA.filter((t) => allowed.has(t.name)),
        agentRole: role,
      },
    };
  }
  if (method === 'resources/list') {
    const mems = sessionUserId ? getStoreLists(sessionUserId).episodicMemory : [];
    const resources = listMcpResources(sessionUserId || '', role, mems);
    return { jsonrpc: '2.0', id, result: { resources, agentRole: role } };
  }
  if (method === 'resources/read') {
    const uri = String(params.uri || '').trim();
    const mems = sessionUserId ? getStoreLists(sessionUserId).episodicMemory : [];
    try {
      const contentObj = readMcpResource(uri, sessionUserId || '', role, mems);
      return { jsonrpc: '2.0', id, result: { contents: [contentObj], agentRole: role } };
    } catch (err) {
      return { jsonrpc: '2.0', id, error: { code: err.rpcCode || -32000, message: err.message } };
    }
  }
  if (method === 'tools/call') {
    if (!sessionUserId) {
      return { jsonrpc: '2.0', id, error: { code: -32001, message: 'UNAUTHORIZED_MCP_SESSION' } };
    }
    const args = { ...(params.arguments || {}) };
    if ((args.userId && args.userId !== sessionUserId) || (args.user_id && args.user_id !== sessionUserId)) {
      return { jsonrpc: '2.0', id, error: { code: -32003, message: 'FORBIDDEN_SCOPE: Cross-user MCP call blocked' } };
    }
    delete args.userId;
    delete args.user_id;
    const toolName = params.name;
    if (!toolName || !MCP_TOOLS_SCHEMA.some((t) => t.name === toolName)) {
      return { jsonrpc: '2.0', id, error: { code: -32601, message: `Unknown MCP tool: ${toolName}` } };
    }
    if (!allowed.has(toolName)) {
      return { jsonrpc: '2.0', id, error: { code: -32003, message: `FORBIDDEN_SCOPE: role '${role}' cannot invoke '${toolName}'` } };
    }
    if (toolName === 'mcp_commit_episodic_memory' && args.exceptionRule) {
      const profile = commitEpisodicException(sessionUserId, args.exceptionRule);
      return { jsonrpc: '2.0', id, result: { structuredContent: { success: true, profile } } };
    }
    if (toolName === 'mcp_query_coach_rag') {
      const mems = getStoreLists(sessionUserId).episodicMemory || [];
      const diag = retrieveRagWithDiagnostics(String(args.query || ''), {
        topK: Number(args.topK || 3),
        userId: sessionUserId,
        userMemories: mems,
        scopeFilter: 'both',
        agentRole: role,
        simulateBrokenBackend: Boolean(args.simulateBrokenBackend),
      });
      const sc = {
        success: true,
        userId: sessionUserId,
        agentRole: role,
        query: args.query,
        results: diag.results,
        titles: diag.results.map((h) => h.title).filter(Boolean),
        uris: diag.results.map((h) => h.uri).filter(Boolean),
        warnings: diag.warnings,
        sourcesQueried: diag.sourcesQueried,
      };
      return { jsonrpc: '2.0', id, result: { structuredContent: sc } };
    }
    return { jsonrpc: '2.0', id, result: { structuredContent: { success: true, userId: sessionUserId, readinessFactor: 0.95 } } };
  }
  return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
}

export function getAllAdminUsers() {
  const out = [];
  for (const [uid, u] of GLOBAL_STORE.usersById.entries()) {
    const lists = getStoreLists(uid);
    out.push({
      ...safeUserDict(u),
      memory_count: lists.episodicMemory.length,
      chat_count: lists.chatHistory.filter((c) => !c.is_welcome).length,
      workout_count: lists.workoutLogs.length,
      diet_count: lists.dietLogs.length,
      rest_count: lists.restLogs.length,
      telemetry_count: lists.telemetryLogs.length,
    });
  }
  return out;
}

export function recordTelemetry(userId, record) {
  const { telemetryLogs } = getStoreLists(userId);
  const entry = {
    trace_id: record.trace_id || `tr_${Date.now().toString(36)}`,
    user_id: userId,
    record_date: todayIso(),
    detected_intent: record.detected_intent || 'GENERAL_CHAT',
    triggered_agents: record.triggered_agents || [],
    system2_intervened: Boolean(record.system2_intervened),
    mcp_tools_called: record.mcp_tools_called || [],
    e2e_latency_ms: Number(record.e2e_latency_ms || 120),
    created_at: nowIso(),
  };
  telemetryLogs.unshift(entry);
  return entry;
}

// ============================================================
// Phase 1 & 2: API Usage Logs, Monthly Soft Cap, Utterance Cache & Undo
// ============================================================
function ensureExtraMaps() {
  if (!GLOBAL_STORE.apiUsageLogs) GLOBAL_STORE.apiUsageLogs = new Map();
  if (!GLOBAL_STORE.utteranceCache) GLOBAL_STORE.utteranceCache = new Map();
  if (!GLOBAL_STORE.undoRegistry) GLOBAL_STORE.undoRegistry = new Map();
}

export function logApiUsage(userId, stage, model, inputTokens = 0, outputTokens = 0, latencyMs = 0) {
  ensureExtraMaps();
  const uid = String(userId || 'system');
  const month = todayIso().slice(0, 7);
  if (!GLOBAL_STORE.apiUsageLogs.has(uid)) GLOBAL_STORE.apiUsageLogs.set(uid, []);
  GLOBAL_STORE.apiUsageLogs.get(uid).unshift({
    user_id: uid,
    usage_month: month,
    stage: String(stage || 'unknown'),
    model: String(model || ''),
    input_tokens: Math.max(0, Math.floor(Number(inputTokens) || 0)),
    output_tokens: Math.max(0, Math.floor(Number(outputTokens) || 0)),
    latency_ms: Math.round(Math.max(0, Number(latencyMs) || 0) * 100) / 100,
    created_at: nowIso(),
  });
}

export function checkUserMonthlySoftCap(userId) {
  ensureExtraMaps();
  const uid = String(userId || 'guest');
  const month = todayIso().slice(0, 7);
  const softCap = getUserMonthlyTokenSoftCap();
  const logs = (GLOBAL_STORE.apiUsageLogs.get(uid) || []).filter((l) => l.usage_month === month);
  let inputTokens = 0;
  let outputTokens = 0;
  for (const l of logs) {
    inputTokens += l.input_tokens || 0;
    outputTokens += l.output_tokens || 0;
  }
  const usedTokens = inputTokens + outputTokens;
  const exceeded = softCap > 0 && usedTokens >= softCap;
  return { userId: uid, month, inputTokens, outputTokens, usedTokens, softCap, exceeded, textOnlyMode: exceeded };
}

export function getUserUsageSummary(userId) {
  ensureExtraMaps();
  const cap = checkUserMonthlySoftCap(userId);
  const logs = (GLOBAL_STORE.apiUsageLogs.get(cap.userId) || []).filter((l) => l.usage_month === cap.month);
  const byKey = new Map();
  for (const l of logs) {
    const k = `${l.stage}::${l.model}`;
    if (!byKey.has(k)) byKey.set(k, { stage: l.stage, model: l.model, count: 0, inputTokens: 0, outputTokens: 0, totalMs: 0 });
    const row = byKey.get(k);
    row.count += 1;
    row.inputTokens += l.input_tokens || 0;
    row.outputTokens += l.output_tokens || 0;
    row.totalMs += l.latency_ms || 0;
  }
  const breakdown = Array.from(byKey.values()).map((r) => ({
    stage: r.stage,
    model: r.model,
    count: r.count,
    inputTokens: r.inputTokens,
    outputTokens: r.outputTokens,
    avgLatencyMs: Math.round((r.totalMs / Math.max(1, r.count)) * 10) / 10,
  }));
  return { ...cap, breakdown };
}

const SAFE_CACHE_TOOLS = new Set(['mcp_update_workout_plan', 'mcp_log_meal', 'local_rest_timer']);

export function normalizeUtteranceForCache(text) {
  return String(text || '')
    .trim()
    .toLowerCase()
    .replace(/[\s，。！？、；：,.!?;:"'「」『』()（）\[\]【】~～…—\-]+/g, '')
    .replace(/(?:呀|啊|啦|喇|囉|喔|哦|嗎|吧|呢|哈|嘅)+$/g, '');
}

export function lookupUserUtteranceCache(userId, rawText) {
  ensureExtraMaps();
  if (hasSafetyRiskKeyword(rawText)) return null;
  const norm = normalizeUtteranceForCache(rawText);
  if (!norm || norm.length < 2) return null;
  const map = GLOBAL_STORE.utteranceCache.get(userId);
  if (!map || !map.has(norm)) return null;
  const entry = map.get(norm);
  if (!SAFE_CACHE_TOOLS.has(entry.toolName)) return null;
  entry.hitCount = (entry.hitCount || 1) + 1;
  entry.updatedAt = nowIso();
  return { ...entry, payload: { ...(entry.payload || {}) } };
}

export function upsertUserUtteranceCache(userId, rawText, intentType, toolName, payload) {
  ensureExtraMaps();
  if (hasSafetyRiskKeyword(rawText)) return false;
  if (!SAFE_CACHE_TOOLS.has(toolName)) return false;
  const norm = normalizeUtteranceForCache(rawText);
  if (!norm || norm.length < 2 || norm.length > 64) return false;
  if (!GLOBAL_STORE.utteranceCache.has(userId)) GLOBAL_STORE.utteranceCache.set(userId, new Map());
  const map = GLOBAL_STORE.utteranceCache.get(userId);
  const existing = map.get(norm);
  map.set(norm, {
    normalizedText: norm,
    intentType: String(intentType || ''),
    toolName,
    payload: { ...(payload || {}) },
    hitCount: existing ? (existing.hitCount || 1) + 1 : 1,
    updatedAt: nowIso(),
  });
  return true;
}

export function registerUndoAction(userId, actionType, meta) {
  ensureExtraMaps();
  const now = Date.now();
  for (const [k, v] of GLOBAL_STORE.undoRegistry.entries()) {
    if (now - (v.createdAt || 0) > 15000) GLOBAL_STORE.undoRegistry.delete(k);
  }
  const token = `undo_${crypto.randomBytes(8).toString('hex')}`;
  GLOBAL_STORE.undoRegistry.set(token, { userId: String(userId), actionType, meta: { ...(meta || {}) }, createdAt: now });
  return token;
}

export function executeUndoAction(userId, token) {
  ensureExtraMaps();
  const tok = String(token || '').trim();
  if (!tok) return { success: false, status: 400, error: 'Missing undoToken' };
  const entry = GLOBAL_STORE.undoRegistry.get(tok);
  GLOBAL_STORE.undoRegistry.delete(tok);
  if (!entry) return { success: false, status: 404, error: '撤銷已逾時或不存在' };
  if (entry.userId !== String(userId)) return { success: false, status: 403, error: '無權撤銷其他用戶的紀錄' };
  if (Date.now() - (entry.createdAt || 0) > 15000) return { success: false, status: 410, error: '已超過撤銷有效時間' };

  const lists = getStoreLists(userId);
  if (entry.actionType === 'mcp_log_meal') {
    const idx = lists.dietLogs.findIndex((m) => m.id === entry.meta.recordId);
    if (idx >= 0) lists.dietLogs.splice(idx, 1);
    return { success: true, undone: true, actionType: entry.actionType, message: '已撤銷剛剛記錄的飲食 ✓' };
  }
  if (entry.actionType === 'mcp_update_workout_plan') {
    const idx = lists.workoutLogs.findIndex((w) => w.id === entry.meta.recordId);
    if (idx >= 0) lists.workoutLogs.splice(idx, 1);
    return { success: true, undone: true, actionType: entry.actionType, message: '已撤銷剛剛的訓練紀錄 ✓' };
  }
  if (entry.actionType === 'local_rest_timer') {
    return { success: true, undone: true, actionType: entry.actionType, message: '已取消剛剛啟動的計時器 ✓' };
  }
  return { success: false, status: 400, error: `Unsupported undo action: ${entry.actionType}` };
}

export function parseFastTrackCommand(text, workoutCtx = {}) {
  const t = String(text || '').trim();
  if (!t || hasSafetyRiskKeyword(t)) return null;

  if (/(?:計時|倒數|休息|timer|rest)/i.test(t) && !/(?:一天|一整天|唔練|不練|不去|唔去)/.test(t)) {
    const secM = t.match(/(\d+)\s*(?:秒|s|sec|seconds?)/i);
    const minM = t.match(/(\d+(?:\.\d+)?)\s*(?:分鐘?|m|min|minutes?)/i);
    if (secM) return { intentType: 'start_timer', toolName: 'local_rest_timer', payload: { seconds: Math.max(15, Math.min(600, Number(secM[1]))) } };
    if (minM) return { intentType: 'start_timer', toolName: 'local_rest_timer', payload: { seconds: Math.max(15, Math.min(600, Math.round(Number(minM[1]) * 60))) } };
    if (/^(?:開始計時|休息計時|幫我計時|計時|start\s*timer)$/i.test(t)) return { intentType: 'start_timer', toolName: 'local_rest_timer', payload: { seconds: 90 } };
  }

  if (/(?:嗎|呢|可以|行不行|好不好|夠不夠|夠唔夠|\?|？)/.test(t)) return null;

  if (/(?:記低|記錄|記下|記帳|補登|剛吃|剛喝|剛剛吃|剛剛喝|吃了|喝了|食咗|飲咗|log\s*(?:my|a)?)/i.test(t)) {
    const protM = t.match(/(\d+(?:\.\d+)?)\s*(?:g|克)\s*蛋白|蛋白(?:質)?\s*(\d+(?:\.\d+)?)\s*(?:g|克)?/i);
    const calM = t.match(/(\d{2,4})\s*(?:kcal|大卡|卡)/i);
    if (/(?:protein\s*shake|蛋白粉|乳清|奶昔|shake)/i.test(t)) {
      const protein = protM ? Number(protM[1] || protM[2]) : 25;
      const calories = calM ? Number(calM[1]) : 120;
      return { intentType: 'log_food', toolName: 'mcp_log_meal', payload: { mealName: 'Protein Shake (乳清蛋白)', calories, protein, carbs: 3, fat: 1 } };
    }
    if (/(?:雞胸|chicken\s*breast)/i.test(t)) {
      const protein = protM ? Number(protM[1] || protM[2]) : 32;
      const calories = calM ? Number(calM[1]) : 190;
      return { intentType: 'log_food', toolName: 'mcp_log_meal', payload: { mealName: '雞胸肉', calories, protein, carbs: 2, fat: 4 } };
    }
    if (calM || protM) {
      const protein = protM ? Number(protM[1] || protM[2]) : Math.round(Number(calM[1]) * 0.08);
      const calories = calM ? Number(calM[1]) : Math.round(protein * 6);
      return { intentType: 'log_food', toolName: 'mcp_log_meal', payload: { mealName: '飲食紀錄餐點', calories, protein, carbs: 20, fat: 8 } };
    }
  }

  const wM = t.match(/(\d+(?:\.\d+)?)\s*(?:kg|公斤)/i);
  const sM = t.match(/(\d+)\s*(?:組|sets?)/i);
  if ((wM || sM) && /(?:改|調|降|減|加|設|drop|set|record|記|推|蹲|拉|划船|臥推)/i.test(t)) {
    let exId = workoutCtx?.exerciseId || 'bp';
    if (/滑輪下拉|lat\s*pulldown/i.test(t)) exId = 'lat_pulldown';
    else if (/器械推胸|chest\s*machine/i.test(t)) exId = 'chest_machine';
    else if (/啞鈴臥推|db\s*press/i.test(t)) exId = 'db_press';
    else if (/深蹲|squat/i.test(t)) exId = 'sq';
    else if (/腿推|leg\s*press/i.test(t)) exId = 'leg_press';
    else if (/划船|row/i.test(t)) exId = 'seated_row';
    return {
      intentType: 'log_workout',
      toolName: 'mcp_update_workout_plan',
      payload: {
        exerciseId: exId,
        weightKg: wM ? Number(wM[1]) : Number(workoutCtx?.weight || 50),
        sets: sM ? Number(sM[1]) : Number(workoutCtx?.sets || 4),
        routineName: String(workoutCtx?.routineName || '快軌訓練紀錄'),
        status: 'active',
      },
    };
  }
  return null;
}

export function executeFastTrackTool(userId, toolName, payload) {
  const lists = getStoreLists(userId);
  if (toolName === 'local_rest_timer') {
    const secs = Number(payload.seconds || 90);
    return {
      mcpResult: { success: true, seconds: secs, message: `已啟動 ${secs} 秒休息計時 ✓` },
      cardTitle: '休息計時已啟動',
      cardSummary: `倒數 ${secs} 秒`,
      undoMeta: { seconds: secs },
    };
  }
  if (toolName === 'mcp_log_meal') {
    const id = Date.now() + Math.floor(Math.random() * 1000);
    const entry = {
      id,
      user_id: userId,
      record_date: todayIso(),
      meal_name: String(payload.mealName || '營養補給'),
      calories: Math.round(Number(payload.calories || 0)),
      protein: Math.round(Number(payload.protein || 0)),
      carbs: Math.round(Number(payload.carbs || 0)),
      fat: Math.round(Number(payload.fat || 0)),
      created_at: nowIso(),
    };
    lists.dietLogs.unshift(entry);
    return {
      mcpResult: {
        success: true,
        dbUpdated: true,
        recordId: id,
        mealName: entry.meal_name,
        calories: entry.calories,
        protein: entry.protein,
        message: `已紀錄飲食【${entry.meal_name}】（蛋白質 ${entry.protein}g · ${entry.calories} kcal）✓`,
      },
      cardTitle: '飲食已快速入庫',
      cardSummary: `${entry.meal_name} · ${entry.protein}g 蛋白 · ${entry.calories} kcal`,
      undoMeta: { recordId: id },
    };
  }
  if (toolName === 'mcp_update_workout_plan') {
    const meta = BIOMECHANICS_GLOBAL.exercises[payload.exerciseId] || BIOMECHANICS_GLOBAL.exercises.bp;
    const id = Date.now() + Math.floor(Math.random() * 1000);
    const entry = {
      id,
      user_id: userId,
      record_date: todayIso(),
      routine_name: String(payload.routineName || '快軌訓練紀錄'),
      exercise_id: meta.id,
      exercise_name: meta.name,
      weight_kg: Number(payload.weightKg || 50),
      sets: Number(payload.sets || 4),
      reps_min: 8,
      reps_max: 12,
      status: 'active',
      updated_at: nowIso(),
    };
    lists.workoutLogs.unshift(entry);
    return {
      mcpResult: {
        success: true,
        dbUpdated: true,
        recordId: id,
        exerciseId: meta.id,
        exerciseName: meta.name,
        weightKg: entry.weight_kg,
        sets: entry.sets,
        message: `已更新訓練課表【${meta.name}】為 ${entry.weight_kg}kg × ${entry.sets} 組 ✓`,
      },
      cardTitle: '課表已快速更新',
      cardSummary: `${meta.name} · ${entry.weight_kg}kg × ${entry.sets} 組`,
      undoMeta: { recordId: id },
    };
  }
  return null;
}

export function saveVoiceInteractionLog(userId, payload = {}) {
  const uid = String(userId || '').trim();
  if (!uid) return { success: false, error: 'Missing userId' };
  const p = payload && typeof payload === 'object' ? payload : {};
  if (!GLOBAL_STORE.voiceInteractionLogs) GLOBAL_STORE.voiceInteractionLogs = new Map();
  const logId = String(p.logId || p.log_id || `vlog_${crypto.randomBytes(7).toString('hex')}`).trim();
  const ts = nowIso();
  const existing = GLOBAL_STORE.voiceInteractionLogs.get(logId);
  if (existing && existing.userId !== uid) {
    return { success: false, status: 403, error: '無權修改其他用戶的語音紀錄' };
  }
  const incomingStatus = String(p.status || 'ok').slice(0, 40);
  const rec = {
    logId,
    userId: uid,
    sessionId: String(p.sessionId || p.session_id || existing?.sessionId || '').slice(0, 80),
    source: String(p.source || existing?.source || 'gemini_live').slice(0, 40),
    userText: String(p.userText ?? p.user_text ?? existing?.userText ?? '').slice(0, 4000),
    aiText: String(p.aiText ?? p.ai_text ?? existing?.aiText ?? '').slice(0, 4000),
    toolCalls: Array.isArray(p.toolCalls) ? p.toolCalls : (existing?.toolCalls || []),
    status: existing?.status === 'user_flagged' && incomingStatus === 'ok' ? 'user_flagged' : incomingStatus,
    failureReasons: Array.isArray(p.failureReasons) ? p.failureReasons : (existing?.failureReasons || []),
    appContext: p.appContext && typeof p.appContext === 'object' ? p.appContext : (existing?.appContext || {}),
    userNote: String(p.userNote ?? p.user_note ?? existing?.userNote ?? '').slice(0, 1000),
    resolved: p.resolved !== undefined ? Boolean(p.resolved) : Boolean(existing?.resolved),
    createdAt: String(p.createdAt || p.created_at || existing?.createdAt || ts).slice(0, 40),
    updatedAt: ts,
  };
  GLOBAL_STORE.voiceInteractionLogs.set(logId, rec);
  return { success: true, ...rec };
}

export function flagVoiceInteractionLog(userId, logId, note = '', reason = 'user_flagged', fallbackPayload = null) {
  const uid = String(userId || '').trim();
  const lid = String(logId || '').trim();
  if (!uid || !lid) return { success: false, status: 400, error: 'Missing userId or logId' };
  if (!GLOBAL_STORE.voiceInteractionLogs) GLOBAL_STORE.voiceInteractionLogs = new Map();
  const existing = GLOBAL_STORE.voiceInteractionLogs.get(lid);
  if (existing && existing.userId !== uid) {
    return { success: false, status: 403, error: '無權標記其他用戶的語音紀錄' };
  }
  const base = existing || (fallbackPayload && typeof fallbackPayload === 'object' ? { ...fallbackPayload } : {});
  const reasons = Array.isArray(base.failureReasons) ? [...base.failureReasons] : [];
  const cleanReason = String(reason || 'user_flagged').slice(0, 80);
  if (!reasons.includes(cleanReason)) reasons.push(cleanReason);
  const saved = saveVoiceInteractionLog(uid, {
    ...base,
    logId: lid,
    status: 'user_flagged',
    failureReasons: reasons,
    userNote: String(note || base.userNote || '').trim(),
    resolved: false,
  });
  return saved;
}

export function listVoiceInteractionLogs({ userId = '', onlyFailed = false, unresolvedOnly = false, limit = 100 } = {}) {
  if (!GLOBAL_STORE.voiceInteractionLogs) GLOBAL_STORE.voiceInteractionLogs = new Map();
  const safeLimit = Math.max(1, Math.min(500, Number(limit) || 100));
  const uid = String(userId || '').trim();
  let all = Array.from(GLOBAL_STORE.voiceInteractionLogs.values());
  if (uid) all = all.filter((x) => x.userId === uid);
  all.sort((a, b) => String(b.createdAt || '').localeCompare(String(a.createdAt || '')));

  const byStatus = {};
  const failingTools = {};
  let failed = 0;
  let unresolved = 0;
  for (const item of all) {
    const st = String(item.status || 'ok');
    byStatus[st] = (byStatus[st] || 0) + 1;
    if (st !== 'ok') {
      failed += 1;
      if (!item.resolved) unresolved += 1;
    }
    if (Array.isArray(item.toolCalls)) {
      for (const tc of item.toolCalls) {
        if (tc && (tc.success === false || tc.error)) {
          const nm = String(tc.name || 'unknown');
          failingTools[nm] = (failingTools[nm] || 0) + 1;
        }
      }
    }
  }

  let filtered = all;
  if (onlyFailed) filtered = filtered.filter((x) => x.status && x.status !== 'ok');
  if (unresolvedOnly) filtered = filtered.filter((x) => !x.resolved && x.status !== 'ok');

  return {
    logs: filtered.slice(0, safeLimit),
    summary: {
      total: all.length,
      failed,
      unresolved,
      byStatus,
      topFailingTools: Object.entries(failingTools)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10)
        .map(([tool, count]) => ({ tool, count })),
    },
  };
}

export function setVoiceLogResolved(logId, resolved = true) {
  const lid = String(logId || '').trim();
  if (!lid) return { success: false, status: 400, error: 'Missing logId' };
  if (!GLOBAL_STORE.voiceInteractionLogs) GLOBAL_STORE.voiceInteractionLogs = new Map();
  const existing = GLOBAL_STORE.voiceInteractionLogs.get(lid);
  if (!existing) return { success: false, status: 404, error: '找不到該筆語音紀錄' };
  existing.resolved = Boolean(resolved);
  existing.updatedAt = nowIso();
  GLOBAL_STORE.voiceInteractionLogs.set(lid, existing);
  return { success: true, logId: lid, resolved: existing.resolved, updatedAt: existing.updatedAt };
}

export function exportVoiceLogsCsv(logs = []) {
  const esc = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const rows = [
    ['log_id', 'created_at', 'user_id', 'session_id', 'source', 'status', 'resolved', 'failure_reasons', 'user_text', 'ai_text', 'tool_calls_json', 'app_context_json', 'user_note'].join(','),
  ];
  for (const item of logs || []) {
    rows.push(
      [
        item.logId || '',
        item.createdAt || '',
        item.userId || '',
        item.sessionId || '',
        item.source || '',
        item.status || '',
        item.resolved ? 1 : 0,
        Array.isArray(item.failureReasons) ? item.failureReasons.join('; ') : '',
        item.userText || '',
        item.aiText || '',
        JSON.stringify(item.toolCalls || []),
        JSON.stringify(item.appContext || {}),
        item.userNote || '',
      ]
        .map(esc)
        .join(',')
    );
  }
  return `\ufeff${rows.join('\n')}`;
}

export { GLOBAL_STORE };
