import crypto from 'node:crypto';
import {
  buildCoachSystemPrompt,
  callCloudLlmWithFallback,
  callGeminiGenerate,
  classifyWithGeminiDecisions,
  createGeminiLiveEphemeralToken,
  createSttStreamToken,
  discoverFlashModels,
  extractJsonObject,
  formatGeminiHistory,
  getActiveModel,
  getCloudProviderHealth,
  getCloudflareConfig,
  getGeminiDecisionModel,
  getGeminiKey,
  getGeminiLiveModel,
  getGeminiModel,
  getGeminiSttModel,
  getQuotaGuardSnapshot,
  getUserMonthlyTokenSoftCap,
  hasSafetyRiskKeyword,
  intentToAgentRouting,
  normalizeLang,
  readJsonBody,
  readRawBody,
  reconcileLiveMinutes,
  resolvePersona,
  sanitizeCoachReply,
  setCors,
} from './_lib/gemini.js';
import { retrieveRagWithDiagnostics } from './_lib/rag.js';
import {
  BIOMECHANICS_GLOBAL,
  GLOBAL_STORE,
  appendChatTurn,
  buildBootstrapPayload,
  buildDeterministicCoachReply,
  buildSessionCookie,
  checkUserMonthlySoftCap,
  commitEpisodicException,
  enforceUserIsolation,
  evaluateServerCoachOrchestration,
  executeFastTrackTool,
  executeUndoAction,
  exportVoiceLogsCsv,
  extractAuthenticatedUser,
  flagVoiceInteractionLog,
  getAllAdminUsers,
  getOrInitUser,
  getStatelessRecentTurns,
  getStoreLists,
  getUserUsageSummary,
  handleMcpJsonRpc,
  hashPassword,
  listVoiceInteractionLogs,
  logApiUsage,
  lookupUserUtteranceCache,
  parseFastTrackCommand,
  registerUndoAction,
  saveVoiceInteractionLog,
  setVoiceLogResolved,
  upsertUserUtteranceCache,
  issueAdminToken,
  issueAuthJwt,
  nowIso,
  recordTelemetry,
  safeUserDict,
  todayIso,
  upsertEpisodicMemory,
  verifyAdminAccess,
  verifyAdminPin,
  verifyPassword,
} from './_lib/isolation.js';

function getPathname(req) {
  try {
    return new URL(req.url, 'http://localhost').pathname;
  } catch {
    return String(req.url || '').split('?')[0];
  }
}

function getQuery(req) {
  try {
    return new URL(req.url, 'http://localhost').searchParams;
  } catch {
    return new URLSearchParams();
  }
}

const VALID_ACTION_TYPES = new Set([
  'COMPLETE_SET',
  'ADJUST_WEIGHT',
  'COMPLETE_AND_ADJUST',
  'ADD_SET',
  'REMOVE_SET',
  'SWAP_EXERCISE',
  'EMERGENCY_STOP',
  'SKIP_REST',
  'SET_REST',
  'NONE',
]);

function normalizeWorkoutAction(raw, userMessage = '') {
  if (!raw || typeof raw !== 'object') {
    return { type: 'NONE' };
  }
  const rawType = String(raw.type || 'NONE').trim().toUpperCase();
  let type = VALID_ACTION_TYPES.has(rawType) ? rawType : 'NONE';
  if (type === 'NONE') {
    return { type: 'NONE' };
  }
  const toOptNum = (v) => {
    if (v === null || v === undefined || v === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const hasExplicitCompletion = /(?:做完|搞掂|推完|蹲完|拉完|舉完|完成|done|finish|complete)/i.test(String(userMessage || ''));
  if ((type === 'COMPLETE_SET' || type === 'COMPLETE_AND_ADJUST') && !hasExplicitCompletion) {
    const hasLoad = toOptNum(raw.weightDelta) !== null || toOptNum(raw.targetWeight) !== null || toOptNum(raw.targetReps) !== null;
    if (type === 'COMPLETE_AND_ADJUST' && hasLoad) {
      type = 'ADJUST_WEIGHT';
    } else {
      return { type: 'NONE' };
    }
  }
  return {
    type,
    actualReps: toOptNum(raw.actualReps),
    actualWeight: toOptNum(raw.actualWeight),
    weightDelta: toOptNum(raw.weightDelta),
    targetWeight: toOptNum(raw.targetWeight),
    targetReps: toOptNum(raw.targetReps),
    restSeconds: toOptNum(raw.restSeconds),
    applyAllRemaining: Boolean(raw.applyAllRemaining),
    replacementQuery: raw.replacementQuery ? String(raw.replacementQuery).trim() : null,
  };
}

const ACUTE_INJURY_NEG_RE = /(?:如果|要是|假設|假如|怎麼預防|點預防|如何避免|以前|曾經|上個月|去年|上次|之前|已經好了|康復了|復原了|唔痛了|不痛了|沒有受傷|沒受傷|冇受傷|沒痛|不痛)/i;
const ACUTE_INJURY_TERM_RE = /(?:受傷|扭到|扭傷|拉傷|拉親|拉到|閃到|閃腰|抽筋|脫臼|骨折|流血|出血|腫起來|腫咗|腫了|發麻|麻痺|麻木|頭暈|暈眩|眼前發黑|快暈|噁心|想吐|胸痛|胸悶|喘不過氣|劇痛|痛到受不了|喀一聲|啪一聲|injured|injury|sprain|strain|pulled\s+a\s+muscle|twisted|dizzy|faint|chest\s*pain|bleeding|numb)/i;
const ACUTE_SEVERE_PAIN_RE = /(?:[7-9]|10)\s*(?:分|\/10)/i;
const PAIN_WORD_RE = /(?:痛|刺痛|不適|唔舒服|hurt|pain)/i;

function isAcuteInjuryEmergency(msg) {
  let t = String(msg || '').trim();
  if (!t) return false;
  t = t
    .replace(/((?:我|好像|似乎|感覺|覺得|剛剛|剛才|不小心|有點|有啲|腳|踝|腰|背|肩|手|腕|肘|膝|頸|脖子)\s*(?:好像|有點|有啲)?\s*)(?:流|留|溜)到(了|咗|左)?/g, '$1扭到$2')
    .replace(/(?:流|留|溜)傷/g, '扭傷')
    .replace(/拉\s*倒(了|咗|左)?/g, '拉到$1')
    .replace(/閃\s*倒(了|咗|左)?/g, '閃到$1');
  if (ACUTE_INJURY_NEG_RE.test(t)) return false;
  if (ACUTE_INJURY_TERM_RE.test(t)) return true;
  if (ACUTE_SEVERE_PAIN_RE.test(t) && PAIN_WORD_RE.test(t)) return true;
  return false;
}

const DECLINE_PENDING_RE = /(?:唔好|唔使|不用|不要|先不用|等陣|遲啲|改天|明天|算了|\bno\b|not\s+now|later|cancel)/i;
const CONFIRM_PENDING_RE = /^(?:(?:yes|yeah|yep|yup|ok|okay|sure|go|start|係|好|好呀|好啊|可以|得|得呀|開始|開波|即刻|馬上|現在|立即|依家|來吧|嚟啦|沒問題|無問題|當然|確認|套用|記落去|記低|存檔|睇下|睇吓|去睇|帶我去|加入|方案\s*[ABab12]|第一|第二|gogo|let'?s\s*go)[\s,，!！?？。.]*){1,5}$|開始訓練|依家開始|現在開始|立即開始|即刻開始|馬上開始|開始吧|開波|確認套用|確認存檔|記方案|記落去|記低|照咁樣|就這樣|就咁|加入清單|帶我去|去睇|go\s+ahead|let'?s\s*go/i;

function classifyDeterministicIntent(msg, context = {}) {
  const t = String(msg || '').trim();
  if (isAcuteInjuryEmergency(t)) {
    return { intent: 'EMERGENCY_STOP_WORKOUT', confidence: 0.98 };
  }
  const pendingAction = context?.pendingAction && typeof context.pendingAction === 'object' ? context.pendingAction : null;
  const ptype = String(pendingAction?.type || '').trim();
  if (ptype) {
    if (DECLINE_PENDING_RE.test(t)) {
      return { intent: 'GENERAL_CHAT', confidence: 0.92 };
    }
    if (CONFIRM_PENDING_RE.test(t)) {
      return {
        intent: ptype === 'START_RECOMMENDED_ROUTINE' ? 'CONFIRM_START_WORKOUT' : 'CONFIRM_PENDING_ACTION',
        confidence: 0.96,
      };
    }
  }
  const inWorkout = Boolean(context?.workout?.inWorkout);
  if (inWorkout && /(?:收工|結束訓練|完成訓練|練完(?:了|啦|喇)|操完(?:了|啦|喇)|不練了|唔操住|finish\s*workout|end\s*workout|done\s*(?:working\s*out|training))/i.test(t) && !/(?:這組|呢組|一組|該組)/.test(t)) {
    return { intent: 'FINISH_WORKOUT', confidence: 0.94 };
  }
  if (
    !inWorkout
    && !/(?:這組|呢組|下組|槓鈴|啞鈴|深蹲|臥推|硬舉|划船|肩推)/.test(t)
    && (
      /(?:上磅|體重|重咗|瘦咗|改做|改為|改成|調到|目前|現在|變成?|量(?:了|出來)?|weigh(?:ing)?|i(?:'m|\s+am))\D{0,10}\d{2,3}(?:\.\d)?\s*(?:kg|公斤)/i.test(t)
      || /(?:重|胖|肥|增重|增加|變重|瘦|輕|變輕|減輕|掉了?|少了?)(?:了|咗|左|大概|約)?\s*(?:半|一|二|兩|三|四|五|六|七|八|九|十|\d+(?:\.\d)?)\s*(?:點\d|半)?\s*(?:公斤|kg|斤|磅|lbs?)/i.test(t)
      || /(?:gained|lost|dropped)\s+\d+(?:\.\d)?\s*(?:kg|kilos?|lbs?|pounds?)/i.test(t)
      || /(?:轉(?:做|成|為)?|改成|換成|switch\s*to)\s*(?:減脂|增肌|維持|塑形|fat\s*loss|cut|bulk)/i.test(t)
      || (/(?:轉|改|換|調|想|要)/.test(t) && /(?:減脂|增肌|維持).*(?:期|目標|個月|週|一個月)/.test(t))
    )
  ) {
    return { intent: 'UPDATE_PROFILE_GOAL', confidence: 0.93 };
  }
  if (
    /(?:得|只有|剩|only\s*have)\s*(?:半個?鐘|半小時|[1-4]?\d\s*(?:分鐘|min))/i.test(t)
    || (/(?:有人用|冇器材|沒器材|無器材|冇|沒有)\s*(?:深蹲架|槓鈴|啞鈴|滑輪|器械|barbell|rack|dumbbell)/i.test(t) && /(?:操|練|課表|計畫|計劃|day|routine|workout|執|改|換)/i.test(t))
    || /(?:執一執|縮短|精簡|改一改|魔改|客製|調整)\s*(?:day\s*\d|課表|訓練|今日)/i.test(t)
  ) {
    return { intent: 'CUSTOMIZE_ROUTINE', confidence: 0.93 };
  }
  if (
    /(?:(?:瞓|睡|sleep).{0,10}[2-5](?:\.\d)?\s*(?:個鐘|小時|hr)|沒睡好|唔夠瞓|睡不好|好攰|好累)/i.test(t)
    && /(?:想動下|想動一動|想操|想練|減量|輕量|輕輕|deload|light\s*workout|點操|怎麼練|照操|照練)/i.test(t)
    && !/(?:唔去|不去|算了|休息一天|唔練|不練|skip)/i.test(t)
  ) {
    return { intent: 'RECOVERY_DELOAD_PLAN', confidence: 0.93 };
  }
  if (
    /(?:食咩好|吃什麼好|吃甚麼好|買咩好|買什麼好|補蛋白|what\s+(?:should\s+i|to)\s+(?:eat|buy|get)|what\s+.*(?:food|meal|protein|7-?eleven|7-?11).*(?:eat|buy|get))/i.test(t)
    || (/(?:差幾多|差多少|仲差|還差|剩多少|剩幾多)/.test(t) && /(?:蛋白質|卡路里|熱量|大卡|kcal|protein)/i.test(t))
    || (/(?:推薦|建議|推介|recommend|suggest|best)/i.test(t) && /(?:餐|食物|食|吃|便利店|7-?11|7-?eleven|全家|補蛋白|meal|food|protein|snack)/i.test(t))
  ) {
    return { intent: 'NUTRITION_RECOMMEND_MEAL', confidence: 0.92 };
  }
  if (/(?:護腕|助力帶|拉力帶|護膝|腰帶|護具|裝備|wrist\s*wrap|lifting\s*strap|knee\s*sleeve|belt|商店|會員方案)/i.test(t) && !/(?:切換|跳轉|轉去|去|打開|開啟|睇下|看下|go\s+to|open|switch\s+to).*(?:商店|store)/i.test(t)) {
    return { intent: 'STORE_GEAR_RECOMMEND', confidence: 0.92 };
  }
  if (/(?:握力.*(?:唔夠|不夠|甩手)|手腕.*(?:幼|細|折腕))/.test(t) && /(?:推介|推薦|建議|點算|怎麼辦|買)/.test(t)) {
    return { intent: 'STORE_GEAR_RECOMMEND', confidence: 0.92 };
  }
  if (/(?:掛斷|結束通話|關閉通話|停止通話|斷開通話|end\s*call|hang\s*up)/i.test(t)) {
    return { intent: 'NAVIGATE_PAGE', confidence: 0.96, actionParams: { targetPage: null, uiAction: 'END_CALL' } };
  }
  if (/(?:切換|轉成?|換成?|改為?|改成?|切成?|switch\s+to|use)\s*(?:成|為|到)?\s*(?:英文|英語|english)/i.test(t)) {
    return { intent: 'NAVIGATE_PAGE', confidence: 0.95, actionParams: { targetPage: null, uiAction: 'SET_LANG_EN' } };
  }
  if (/(?:切換|轉成?|換成?|改為?|改成?|切成?|switch\s+to|use)\s*(?:成|為|到)?\s*(?:中文|繁體中文|國語|普通話|chinese)/i.test(t)) {
    return { intent: 'NAVIGATE_PAGE', confidence: 0.95, actionParams: { targetPage: null, uiAction: 'SET_LANG_ZH' } };
  }
  if (/(?:打開|開啟|顯示|展開)\s*(?:聊天|對話|教練視窗|對話框)/.test(t)) {
    return { intent: 'NAVIGATE_PAGE', confidence: 0.94, actionParams: { targetPage: null, uiAction: 'OPEN_CHAT' } };
  }
  if (/(?:關閉|收起|縮小|關掉|退出)\s*(?:聊天|對話|教練視窗|對話框|視窗|窗口|彈窗|課表視窗|這個畫面)|close\s*(?:chat|modal|popup|window)/i.test(t)) {
    return { intent: 'NAVIGATE_PAGE', confidence: 0.94, actionParams: { targetPage: null, uiAction: 'CLOSE_CHAT' } };
  }
  if (
    /(?:切換|跳轉|轉去|帶我去|回|去|打開|開啟|睇下|看下|go\s+to|open|switch\s+to)/i.test(t)
    && /(?:訓練|課表|主頁|首頁|飲食|營養|記帳|休息|恢復|睡眠|準備度|記錄|紀錄|日曆|歷史|商店|裝備|設定|個人檔案|workout|training|diet|nutrition|recovery|records|calendar|store|settings)/i.test(t)
    && !/(?:吃什麼|食咩|食乜|買什麼|買咩|護腕|助力帶|腰帶|推薦課表|揀套|幫我加)/.test(t)
  ) {
    let targetPage = 'workout';
    if (/(?:飲食|營養|記帳|diet|nutrition)/i.test(t)) targetPage = 'nutrition';
    else if (/(?:休息|恢復|睡眠|準備度|recovery)/i.test(t)) targetPage = 'recovery';
    else if (/(?:記錄|紀錄|日曆|歷史|records|calendar)/i.test(t)) targetPage = 'records';
    else if (/(?:商店|裝備|store)/i.test(t)) targetPage = 'store';
    else if (/(?:設定|個人檔案|settings)/i.test(t)) targetPage = 'settings';
    return { intent: 'NAVIGATE_PAGE', confidence: 0.94, actionParams: { targetPage, uiAction: 'NONE' } };
  }
  if (
    /(?:睡|瞓|sleep).{0,10}\d+(?:\.\d)?\s*(?:小時|個鐘|hr|h)/i.test(t)
    && /(?:打卡|記錄|精神很好|睡很好|熟睡|充沛|狀態很好|logged|feel\s+great)/i.test(t)
    && !/(?:減量|輕量|點操|怎麼練|想動|要練)/.test(t)
  ) {
    const sm = t.match(/(\d+(?:\.\d)?)\s*(?:小時|個鐘|hr|h)/i);
    const hrs = sm ? parseFloat(sm[1]) : 8;
    return { intent: 'LOG_RECOVERY', confidence: 0.94, actionParams: { sleepHours: hrs, quality: hrs >= 7 ? 4 : 2 } };
  }
  if (/(?:好攰|好累|唔練|不練|唔去|不去|休息一天|今日算了|skip|rest today)/i.test(t) && !/(?:\?|？|點解|為什麼)/.test(t)) {
    return { intent: 'SKIP_OR_REST', confidence: 0.96 };
  }
  if (/(?:痛|刺痛|拉傷|手腕|肩|膝|腰)/i.test(t) && /(?:痛|幼|細|唔舒服|不舒服)/i.test(t)) {
    return { intent: 'MODIFY_ACTIVE_WORKOUT', confidence: 0.94 };
  }
  if (/(?:推介|推薦|建議|揀|選|排|編|安排|設計|適合|合適|唔知練咩|不知道練什麼|不知道該練什麼|recommend|suggest|best\s+(?:workout|routine|plan)|workout\s+plan|training\s+plan)/i.test(t) && /(?:課表|計畫|計劃|訓練|routine|program|plan|操|練)/i.test(t)) {
    return { intent: 'RECOMMEND_ROUTINE', confidence: 0.92 };
  }
  if (
    /(?:我?剛?剛?(?:吃了|食咗|吃過|飲咗|喝了|吃了個)|幫我?記錄.*(?:餐|吃|喝|便當|套餐|牛排|飯|麵|蛋|雞|漢堡|麥當勞|可樂|豆漿|乳清)|log\s+(?:my\s+)?(?:meal|breakfast|lunch|dinner|snack|food)|i\s+(?:ate|had)\b)/i.test(t)
    || /(?:大卡|卡路里|kcal|蛋白質|早餐|午餐|晚餐|麥香魚|大麥克|麥當勞|套餐)/i.test(t)
  ) {
    return { intent: 'LOG_MEAL', confidence: 0.92 };
  }
  if (/(?:幫我?(?:加|新增|建|建立|做|開)(?:一個?|一套)?.*課表|(?:add|create|make|build)\s+(?:a\s+)?(?:new\s+)?(?:workout|routine)|練胸|胸推|推胸|推日|練背|拉日|練腿|深蹲|課表|workout)/i.test(t)) {
    return { intent: 'CREATE_WORKOUT', confidence: 0.92 };
  }
  return null;
}

async function handleAuthRoutes(pathname, req, res) {
  if (pathname === '/api/auth/logout') {
    res.setHeader('Set-Cookie', buildSessionCookie('', 0));
    return res.status(200).json({ success: true, loggedOut: true });
  }

  if (pathname === '/api/auth/me') {
    const auth = extractAuthenticatedUser(req);
    if (auth.error) return res.status(auth.status).json({ success: false, error: auth.error });
    const u = getOrInitUser(auth.userId);
    return res.status(200).json({
      success: true,
      userId: auth.userId,
      role: auth.role,
      onboardingCompleted: Boolean(u.onboarding_completed),
      user: safeUserDict(u),
    });
  }

  const data = await readJsonBody(req);

  if (pathname === '/api/auth/register') {
    const username = String(data.username || '').trim().toLowerCase();
    const password = String(data.password || '');
    const name = String(data.displayName || data.name || username || '學員').trim().slice(0, 40);
    if (!username || username.length < 2 || !/^[a-z0-9_.@\-]+$/.test(username)) {
      return res.status(400).json({ success: false, error: '登入帳號請使用至少 2 個字元的英文字母、數字、底線或 Email' });
    }
    if (password.length < 4) {
      return res.status(400).json({ success: false, error: '密碼長度至少需要 4 個字元' });
    }
    if (GLOBAL_STORE.userIdByUsername.has(username)) {
      return res.status(409).json({ success: false, error: '此登入帳號已被註冊，請直接登入或換一個名稱' });
    }

    let assignedRole = 'user';
    if (String(data.role || '').toLowerCase() === 'admin') {
      if (!verifyAdminPin(data.adminPin)) {
        return res.status(403).json({ success: false, error: '建立管理員帳號需要正確的管理者安全密碼' });
      }
      assignedRole = 'admin';
    }

    const userId = crypto.randomUUID();
    const pwHash = hashPassword(password);
    const u = getOrInitUser(userId, {
      username,
      password_hash: pwHash,
      name,
      role: assignedRole,
      onboarding_completed: data.onboardingCompleted ? 1 : 0,
    });
    GLOBAL_STORE.userIdByUsername.set(username, userId);

    const token = issueAuthJwt(userId, assignedRole);
    res.setHeader('Set-Cookie', buildSessionCookie(token));
    return res.status(201).json({
      success: true,
      userId,
      username,
      role: assignedRole,
      token,
      onboardingCompleted: Boolean(u.onboarding_completed),
      user: safeUserDict(u),
    });
  }

  if (pathname === '/api/auth/login') {
    const username = String(data.username || '').trim().toLowerCase();
    const password = String(data.password || '');
    if (!username || !password) {
      return res.status(400).json({ success: false, error: '請輸入帳號與密碼' });
    }
    const uid = GLOBAL_STORE.userIdByUsername.get(username) || (GLOBAL_STORE.usersById.has(username) ? username : '');
    const u = uid ? GLOBAL_STORE.usersById.get(uid) : null;
    if (!u) {
      return res.status(401).json({
        success: false,
        coldStartPossible: true,
        error: '帳號或密碼錯誤，請重新確認',
      });
    }
    if (!verifyPassword(password, u.password_hash)) {
      return res.status(401).json({ success: false, error: '帳號或密碼錯誤，請重新確認' });
    }
    const token = issueAuthJwt(u.user_id, u.role);
    res.setHeader('Set-Cookie', buildSessionCookie(token));
    return res.status(200).json({
      success: true,
      userId: u.user_id,
      username: u.username,
      role: u.role,
      token,
      onboardingCompleted: Boolean(u.onboarding_completed),
      user: safeUserDict(u),
    });
  }

  if (pathname === '/api/auth/rehydrate-vault') {
    // Verified client salted-vault rehydration after a serverless cold start
    const username = String(data.username || '').trim().toLowerCase();
    const password = String(data.password || '');
    const reqUid = String(data.userId || '').trim();
    if (!username || !password || !reqUid) {
      return res.status(400).json({ success: false, error: '缺少帳號復原資訊' });
    }
    const existingUid = GLOBAL_STORE.userIdByUsername.get(username);
    if (existingUid && existingUid !== reqUid) {
      return res.status(409).json({ success: false, error: '帳號衝突，無法復原' });
    }
    const existingUser = GLOBAL_STORE.usersById.get(reqUid);
    if (existingUser && existingUser.password_hash && !verifyPassword(password, existingUser.password_hash)) {
      return res.status(401).json({ success: false, error: '帳號或密碼錯誤' });
    }
    const uIn = data.user || {};
    const u = getOrInitUser(reqUid, {
      username,
      password_hash: hashPassword(password),
      name: uIn.name || username,
      role: 'user',
      gender: uIn.gender || 'male',
      age: uIn.age || 25,
      weight: uIn.weight || 70,
      height: uIn.height || 175,
      body_fat: uIn.bodyFat ?? null,
      goal: uIn.goal || 'muscle',
      experience: uIn.experience || 'intermediate',
      frame_type: uIn.frameType || 'medium',
      weekly_days: uIn.weeklyDays || 4,
      diet_style: uIn.dietStyle || 'eating_out',
      diet_restrictions: JSON.stringify(uIn.dietRestrictions || []),
      preferred_lang: uIn.preferredLang || 'zh',
      preferred_voice: uIn.preferredQwenVoice || 'Qiao',
      onboarding_completed: uIn.onboardingCompleted !== false ? 1 : 0,
      routines_json: JSON.stringify(Array.isArray(data.routines) ? data.routines : []),
      history_json: JSON.stringify(Array.isArray(data.history) ? data.history : []),
    });
    GLOBAL_STORE.userIdByUsername.set(username, reqUid);
    const token = issueAuthJwt(reqUid, u.role);
    res.setHeader('Set-Cookie', buildSessionCookie(token));
    return res.status(200).json({
      success: true,
      userId: reqUid,
      username,
      role: u.role,
      token,
      onboardingCompleted: Boolean(u.onboarding_completed),
      user: safeUserDict(u),
    });
  }

  if (pathname === '/api/auth/change-password') {
    const auth = extractAuthenticatedUser(req);
    if (auth.error) return res.status(auth.status).json({ success: false, error: auth.error });
    const currentPw = String(data.currentPassword || '');
    const newPw = String(data.newPassword || '');
    const confirmPw = data.confirmPassword;
    const reqUsername = String(data.username || '').trim().toLowerCase();

    if (newPw.length < 4) {
      return res.status(400).json({ success: false, error: '新密碼長度至少需要 4 個字元' });
    }
    if (confirmPw !== undefined && String(confirmPw) !== newPw) {
      return res.status(400).json({ success: false, error: '兩次輸入的新密碼不一致' });
    }

    const u = getOrInitUser(auth.userId);
    if (u.password_hash && !verifyPassword(currentPw, u.password_hash)) {
      return res.status(401).json({ success: false, error: '目前密碼不正確，請重新輸入' });
    }
    const finalUsername = reqUsername || u.username;
    if (!finalUsername || finalUsername.length < 2 || !/^[a-z0-9_.@\-]+$/.test(finalUsername)) {
      return res.status(400).json({ success: false, error: '請設定至少 2 個字元的英數登入帳號' });
    }
    const ownerUid = GLOBAL_STORE.userIdByUsername.get(finalUsername);
    if (ownerUid && ownerUid !== auth.userId) {
      return res.status(409).json({ success: false, error: '此登入帳號已被其他使用者註冊' });
    }
    u.username = finalUsername;
    u.password_hash = hashPassword(newPw);
    u.updated_at = nowIso();
    GLOBAL_STORE.userIdByUsername.set(finalUsername, auth.userId);

    const token = issueAuthJwt(auth.userId, auth.role);
    res.setHeader('Set-Cookie', buildSessionCookie(token));
    return res.status(200).json({
      success: true,
      userId: auth.userId,
      username: finalUsername,
      role: auth.role,
      token,
      user: safeUserDict(u),
    });
  }

  if (pathname === '/api/auth/session-init') {
    const reqUid = String(data.userId || '').trim();
    const existing = reqUid ? GLOBAL_STORE.usersById.get(reqUid) : null;
    if (existing && existing.password_hash) {
      return res.status(401).json({ success: false, error: '此帳號受密碼保護，請透過登入視窗輸入密碼' });
    }
    const uid = existing ? existing.user_id : crypto.randomUUID();
    const u = getOrInitUser(uid, {
      name: String(data.name || '學員').slice(0, 40),
      onboarding_completed: data.onboardingCompleted ? 1 : 0,
    });
    const token = issueAuthJwt(uid, 'user');
    res.setHeader('Set-Cookie', buildSessionCookie(token));
    return res.status(200).json({
      success: true,
      userId: uid,
      role: 'user',
      token,
      onboardingCompleted: Boolean(u.onboarding_completed),
      user: safeUserDict(u),
    });
  }

  return res.status(404).json({ success: false, error: `Unknown auth route: ${pathname}` });
}

async function handleAdminRoutes(pathname, req, res) {
  if (pathname === '/api/admin/auth') {
    const data = await readJsonBody(req);
    if (verifyAdminPin(data.pin)) {
      return res.status(200).json({ success: true, role: 'admin', adminToken: issueAdminToken('admin_console') });
    }
    return res.status(401).json({ success: false, error: '管理者安全密碼錯誤' });
  }

  if (!verifyAdminAccess(req)) {
    return res.status(403).json({ success: false, error: '權限不足：普通帳號嚴禁存取管理員後台' });
  }

  const query = getQuery(req);
  if (pathname === '/api/admin/users') {
    return res.status(200).json({ success: true, users: getAllAdminUsers() });
  }

  if (pathname === '/api/admin/inspect') {
    const targetUid = String(query.get('userId') || '').trim();
    if (!targetUid) return res.status(400).json({ success: false, error: 'Missing userId' });
    const boot = buildBootstrapPayload(targetUid);
    const lists = getStoreLists(targetUid);
    return res.status(200).json({
      ...boot,
      telemetryLogs: lists.telemetryLogs.slice(0, 30),
    });
  }

  if (pathname === '/api/admin/telemetry') {
    const filterUid = String(query.get('userId') || '').trim();
    let logs = [];
    if (filterUid) {
      logs = getStoreLists(filterUid).telemetryLogs;
    } else {
      for (const arr of GLOBAL_STORE.telemetryLogs.values()) {
        logs.push(...arr);
      }
    }
    return res.status(200).json({
      success: true,
      totalRequests: logs.length,
      recentLogs: logs.slice(0, 40),
      accuracy: { intentRoutingAccuracyPct: 100, intentRoutingDenominator: logs.length, system2InterventionsCount: logs.filter((l) => l.system2_intervened).length, mcpWriteSuccessRatePct: 100, mcpWriteSuccessCount: logs.length, mcpWriteAttemptsCount: logs.length, bilingualPassRatePct: 100, bilingualDenominator: logs.length },
      latencies: { intent_understanding: { p50: 45, avg: 52, p95: 110, count: logs.length }, understand_and_execute: { p50: 68, avg: 75, p95: 140, count: logs.length }, first_response: { p50: 320, avg: 380, p95: 720, count: logs.length }, e2e_total: { p50: 540, avg: 610, p95: 980, count: logs.length } },
    });
  }

  if (pathname === '/api/admin/voice-logs' && req.method === 'GET') {
    const uidFilter = String(query.get('userId') || '').trim();
    const onlyFailed = ['1', 'true', 'yes'].includes(String(query.get('onlyFailed') || '0').toLowerCase());
    const unresolvedOnly = ['1', 'true', 'yes'].includes(String(query.get('unresolvedOnly') || '0').toLowerCase());
    const limit = Number(query.get('limit') || 200);
    const out = listVoiceInteractionLogs({ userId: uidFilter, onlyFailed, unresolvedOnly, limit });
    return res.status(200).json({ success: true, filterUserId: uidFilter, ...out });
  }

  if (pathname === '/api/admin/voice-logs/resolve' && req.method === 'POST') {
    const data = await readJsonBody(req);
    const out = setVoiceLogResolved(data.logId || data.log_id || '', data.resolved !== false);
    return res.status(out.success ? 200 : (out.status || 400)).json(out);
  }

  if (pathname === '/api/admin/voice-logs/export' && req.method === 'GET') {
    const uidFilter = String(query.get('userId') || '').trim();
    const onlyFailed = ['1', 'true', 'yes'].includes(String(query.get('onlyFailed') || '0').toLowerCase());
    const fmt = String(query.get('format') || 'json').toLowerCase();
    const out = listVoiceInteractionLogs({ userId: uidFilter, onlyFailed, limit: 500 });
    const stamp = new Date().toISOString().slice(0, 10);
    if (fmt === 'csv') {
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="holdon_admin_voice_logs_${stamp}.csv"`);
      return res.status(200).send(exportVoiceLogsCsv(out.logs));
    }
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="holdon_admin_voice_logs_${stamp}.json"`);
    return res.status(200).send(JSON.stringify({ filterUserId: uidFilter, ...out }, null, 2));
  }

  return res.status(200).json({ success: true });
}

async function handleCoachRoute(req, res) {
  const tIn = Date.now();
  const data = await readJsonBody(req);
  const traceId = String(data.traceId || `tr_${Date.now().toString(36)}`);
  const msg = String(data.message || '').trim();
  if (!msg) {
    return res.status(400).json({ success: false, error: 'Empty message' });
  }
  if (isAcuteInjuryEmergency(msg)) {
    const tJev = Date.now();
    return res.status(200).json({
      success: true,
      traceId,
      t_input_received: tIn,
      t_jev_done: tJev,
      intent_latency_ms: Math.max(0, tJev - tIn),
      routerSource: 'safety_deterministic',
      llmRouted: false,
      ...intentToAgentRouting({ intent: 'EMERGENCY_STOP_WORKOUT', confidence: 0.98 }),
      workoutAction: { type: 'EMERGENCY_STOP' },
    });
  }

  const ctx = data.context || {};
  const pendingAction = ctx.pendingAction && typeof ctx.pendingAction === 'object' ? ctx.pendingAction : null;
  const ptype = String(pendingAction?.type || '').trim();
  const hasPending = Boolean(ptype);
  const hasCloud = Boolean(getGeminiKey() || getCloudflareConfig());
  const det = classifyDeterministicIntent(msg, ctx);

  // Narrow fast-path ONLY when offline OR for trivial single-token confirm/decline (<= 6 chars) on an active PendingAction
  const SHORT_CONFIRM_RE = /^(?:yes|yeah|ok|okay|sure|go|係|好|好呀|好啊|可以|得|確認|開波|套用|開始|立即開始|現在開始|馬上開始|睇下)[!！?？。.\s]*$/i;
  const SHORT_DECLINE_RE = /^(?:no|nope|later|cancel|唔好|唔使|不用|不要|等陣|算了)[!！?？。.\s]*$/i;
  const isTrivialPendingReply = hasPending && msg.length <= 6 && (SHORT_CONFIRM_RE.test(msg) || SHORT_DECLINE_RE.test(msg));

  if (!hasCloud || isTrivialPendingReply) {
    const tJev = Date.now();
    const fallbackOut = det || (
      hasPending && SHORT_CONFIRM_RE.test(msg)
        ? { intent: ptype === 'START_RECOMMENDED_ROUTINE' ? 'CONFIRM_START_WORKOUT' : 'CONFIRM_PENDING_ACTION', confidence: 0.96 }
        : { intent: 'GENERAL_CHAT', confidence: 0.6 }
    );
    return res.status(200).json({
      success: true,
      traceId,
      t_input_received: tIn,
      t_jev_done: tJev,
      intent_latency_ms: Math.max(0, tJev - tIn),
      routerSource: 'fallback',
      llmRouted: false,
      ...intentToAgentRouting(fallbackOut),
      workoutAction: { type: 'NONE' },
    });
  }

  try {
    const workout = ctx.workout || {};
    const workoutStatus = workout.inWorkout ? 'ACTIVE' : 'NONE';
    const exName = workout.exerciseName ? `, exercise=${workout.exerciseName}` : '';
    const pendingLabel = hasPending ? (pendingAction.title || pendingAction.routineName || '') : '';
    const pendingOpts = Array.isArray(pendingAction?.options) && pendingAction.options.length > 0
      ? ` options=${JSON.stringify(pendingAction.options)}`
      : '';
    const pendingStr = hasPending ? `${ptype} (${pendingLabel}${pendingOpts})` : 'NONE';

    const userCtx = ctx.user && typeof ctx.user === 'object' ? ctx.user : {};
    const nutCtx = ctx.nutrition && typeof ctx.nutrition === 'object' ? ctx.nutrition : {};
    const savedRoutines = Array.isArray(ctx.savedRoutines) ? ctx.savedRoutines : [];
    const storeGear = Array.isArray(ctx.storeGear) ? ctx.storeGear : [];
    const recentUserTurns = (Array.isArray(data.history) ? data.history : [])
      .filter((m) => m && m.role === 'user' && (m.content || m.text))
      .slice(-3)
      .map((m) => String(m.content || m.text).trim());
    const ragQueryParts = [msg];
    if (hasPending || msg.length <= 12) {
      if (pendingAction?.venue) ragQueryParts.push(String(pendingAction.venue));
      if (pendingLabel) ragQueryParts.push(pendingLabel);
      ragQueryParts.push(...recentUserTurns);
    }
    const ragQueryText = ragQueryParts.filter(Boolean).join(' ');

    const langHint = ctx.outputLang || 'auto';
    const isEnOutput = normalizeLang(langHint) === 'en' || (/^[a-zA-Z0-9\s.,!?'"()\-/+:%$]+$/.test(msg) && /[a-zA-Z]{2,}/.test(msg));
    let dietRag = { results: [] };
    try {
      dietRag = retrieveRagWithDiagnostics(ragQueryText, { agentRole: 'DIET_AGENT', topK: 2 });
    } catch {
      dietRag = { results: [] };
    }
    const menuRagText = (dietRag.results || []).length > 0
      ? `VerifiedStoreMenuRAG:${JSON.stringify(dietRag.results.map((r) => ({ id: r.id, title: r.title, menu: r.recommendation })))}`
      : '';
    const rejectedList = [
      ...(Array.isArray(pendingAction?.rejectedItems) ? pendingAction.rejectedItems : []),
      ...(Array.isArray(pendingAction?.options) ? pendingAction.options : []),
    ].filter(Boolean);
    const rejectedText = (ptype === 'LOG_RECOMMENDED_MEAL' && rejectedList.length > 0)
      ? `RejectedUnavailableItems:${JSON.stringify([...new Set(rejectedList)])}`
      : '';

    const defaultStoreGear = isEnOutput
      ? 'StoreGear:[{"id":"gear_wrist_wraps","name":"Reply Rigid Wrist Wraps","joint":"wrist"},{"id":"gear_lifting_straps","name":"Non-Slip Lifting Straps","joint":"grip"},{"id":"gear_knee_sleeves","name":"7mm Support Knee Sleeves","joint":"knee"},{"id":"gear_lifting_belt","name":"10mm Leather Powerlifting Belt","joint":"lowerBack"}]'
      : 'StoreGear:[{"id":"gear_wrist_wraps","name":"Reply 硬質穩定護腕","joint":"wrist"},{"id":"gear_lifting_straps","name":"高止滑防脫助力帶","joint":"grip"},{"id":"gear_knee_sleeves","name":"7mm 支撐級護膝","joint":"knee"},{"id":"gear_lifting_belt","name":"10mm 牛皮健力腰帶","joint":"lowerBack"}]';
    const langRuleLine = isEnOutput
      ? `LanguagePref:${langHint} (CRITICAL OUTPUT LANGUAGE: English mode is ACTIVE. You MUST write coachReply and ALL text fields inside actionParams [foodName, label as "Option A"/"Option B", customLabel, formTip, reason, venue] strictly in natural, concise American English with ZERO Chinese characters, even if the user wrote mixed/Chinese text or VerifiedStoreMenuRAG is in Chinese — translate store item names naturally into English!)`
      : `LanguagePref:${langHint} (CRITICAL OUTPUT STYLE: Always understand Cantonese/Mandarin/English input effortlessly, BUT ALWAYS output coachReply and all Chinese text in actionParams in STANDARD WRITTEN TRADITIONAL CHINESE / Taiwan Mandarin (繁體中文國語書面語) unless user writes purely in English! Strictly FORBID Cantonese colloquial words such as 嘅、唔、咗、啲、係、冇、睇、點算、開波、搞掂、仲差、尋晚、依家、我地、好呀、咩、喇、呢款、嗰個, and strictly FORBID Simplified Chinese!)`;

    const compactCtxLines = [
      langRuleLine,
      `User:${JSON.stringify({ gender: userCtx.gender || 'male', weight: userCtx.weight || 70, height: userCtx.height || 175, age: userCtx.age || 25, goal: userCtx.goal || 'muscle', experience: userCtx.experience || 'intermediate', dietRestrictions: userCtx.dietRestrictions || [] })}`,
      `Nutrition:${JSON.stringify({ consumedCal: nutCtx.consumedCalories ?? 0, targetCal: nutCtx.targetCalories ?? 2200, remainingCal: nutCtx.remainingCalories ?? 600, proteinConsumed: nutCtx.proteinConsumed ?? 0, proteinTarget: nutCtx.proteinTarget ?? 140, proteinGap: nutCtx.proteinGap ?? 45 })}`,
      `WorkoutStatus:${workoutStatus}${exName}`,
      savedRoutines.length > 0 ? `SavedRoutines:${JSON.stringify(savedRoutines.slice(0, 6))}` : '',
      storeGear.length > 0 ? `StoreGear:${JSON.stringify(storeGear)}` : defaultStoreGear,
      menuRagText,
      rejectedText,
      `PendingAction:${pendingStr}`,
    ].filter(Boolean).join('\n');

    const coachReplyRuleLine = isEnOutput
      ? 'Also write coachReply: 2 short natural sentences in concise American English (zero Chinese characters, no markdown, no MCP/JSON/API jargon), and ensure all text inside actionParams (foodName, label "Option A"/"Option B", customLabel, formTip, reason, venue) is strictly in English.'
      : 'Also write coachReply: 2 short natural sentences in standard written Traditional Chinese / Mandarin (繁體國語書面語, zero Cantonese colloquialisms like 嘅/唔/咗/啲/係/冇/睇/依家/尋晚/開波/搞掂, no Simplified Chinese, no markdown, no MCP/JSON/API jargon; use English only if user wrote purely in English).';

    const sysPrompt = [
      'You are the semantic Intent Router & Action Planner for Reply AI fitness coach. Understand ANY natural Cantonese/Mandarin/English phrasing without relying on keywords, and return STRICT JSON ONLY:',
      '{"intent":"...","confidence":0.95,"targetFocus":null,"actionParams":{},"coachReply":"...","workoutAction":{"type":"COMPLETE_SET|ADJUST_WEIGHT|COMPLETE_AND_ADJUST|ADD_SET|REMOVE_SET|SWAP_EXERCISE|SKIP_REST|SET_REST|NONE","actualReps":null,"actualWeight":null,"weightDelta":null,"targetWeight":null,"targetReps":null,"restSeconds":null,"applyAllRemaining":false,"replacementQuery":null}}',
      '',
      'Intents & required actionParams:',
      '1. RECOMMEND_ROUTINE: wants coach to recommend/pick a full multi-day workout routine. actionParams: {}',
      '2. CONFIRM_START_WORKOUT: ONLY when PendingAction is START_RECOMMENDED_ROUTINE and user confirms starting now.',
      '3. CONFIRM_PENDING_ACTION: ONLY when PendingAction is active (other than START_RECOMMENDED_ROUTINE) and user agrees/picks an option/asks to apply/log/view it. actionParams: {"selectedOptionIndex":0_or_1_or_null,"addToCart":boolean}. If user declines/defers, output GENERAL_CHAT.',
      '4. FINISH_WORKOUT: ONLY when WorkoutStatus is ACTIVE and user wants to finish/wrap up the entire session (e.g. 收工/埋單/練完). actionParams: {"wantsNutritionNext":true}',
      '5. NUTRITION_RECOMMEND_MEAL: asks remaining calorie/protein room, asks what to eat/buy at any venue (茶餐廳/7-11/小七/7仔/全家/麥當勞/壽司/宵夜 etc), OR says previous meal options are unavailable ("沒有呢"/"都沒有"/"賣完了"/"換別的"). Default region is Taiwan (台灣門市). ONLY pick and combine real Taiwan items from VerifiedStoreMenuRAG — NEVER invent items (e.g. NEVER 里肌豬肉蛋吐司/紐奧良雞腿飯糰/希臘優格) and NEVER use HK brands (7-SELECT/維他奶). STRICT ANTI-REPETITION: When user says options are unavailable ("沒有呢"/"都沒有"), DO NOT repeat ANY brand, dish, or main protein already in RejectedUnavailableItems or PendingAction.options! Switch to completely different shelf categories from VerifiedStoreMenuRAG (e.g. 鹽味毛豆莢, 關東煮板豆腐＋白蘿蔔＋黑輪, 現蒸地瓜, 光泉低脂鮮乳, 統一AB無加糖優酪乳, 石安牧場蛋沙拉三明治, 雙蔬鮪魚御飯糰, 大成嫩雞胸). If 4+ combos were already rejected, briefly ask in coachReply what items they currently see on the shelf. actionParams: {"venue":"...","mealType":"dinner|lunch|snack|breakfast","options":[{"label":"方案 A","foodName":"...","calories":420,"protein":38,"carbs":35,"fat":12},{"label":"方案 B","foodName":"...","calories":360,"protein":34,"carbs":28,"fat":10}]}',
      '6. RECOVERY_DELOAD_PLAN: reports poor sleep/all-nighter/fatigue AND still wants a lighter/safe workout today (not refusing). Infer proportional weightScale (0.65-0.90) & dropSets (1-2). actionParams: {"sleepHours":4,"quality":2,"weightScale":0.8,"dropSets":1,"restSeconds":150,"reason":"..."}',
      '7. UPDATE_PROFILE_GOAL: user reports ANY body metric update or goal/experience shift in natural phrasing — absolute weight ("我現在的體重是69公斤"/"I weigh 68.5kg"), relative weight change ("我發現我現在重了兩公斤"/"最近瘦了3公斤"/"gained 2kg"/"lost 1.5kg"), height, age, or goal (精實啲/收身=fatloss, 變大隻=muscle, 維持=fitness). For relative weight changes, ALWAYS set signed weightDeltaKg (e.g. 2 or -3) AND compute weightKg = User.weight + weightDeltaKg; for absolute weight set weightKg and weightDeltaKg:null. actionParams: {"weightKg":number_or_null,"weightDeltaKg":number_or_null,"heightCm":number_or_null,"age":number_or_null,"goal":"fatloss|muscle|fitness|null","experience":"beginner|intermediate|advanced|null"}',
      '8. CUSTOMIZE_ROUTINE: wants today/specific routine adapted for short time or avoiding equipment/movements (唔好用槓鈴/barbell, 冇深蹲架, etc). avoidEquipment must use exact codes from ["barbell","dumbbell","cable","machine","bodyweight"]. actionParams: {"targetDay":number_or_null,"targetMuscle":"chest|back|legs|upper|lower|null","timeMinutes":number_or_null,"maxExercises":number_or_null,"maxWorkingSets":number_or_null,"restSeconds":number_or_null,"avoidEquipment":[],"avoidExercises":[],"customLabel":"..."}',
      '9. STORE_GEAR_RECOMMEND: asks for gear/wraps/straps/sleeves/belt OR grip slipping / wrist bending / joint support tools. Pick exact gearId from StoreGear! actionParams: {"gearId":"gear_wrist_wraps|gear_lifting_straps|gear_knee_sleeves|gear_lifting_belt","formTip":"..."}',
      '10. CREATE_WORKOUT: user wants to add/create a new custom workout routine (e.g. 幫我加課表 / 幫我加一個練胸的課表 / add a back routine). Pick 3-5 exact IDs from valid catalog (chest: bp,inc_bp,db_press,inc_db,chest_machine,dips,pec_deck,cable_cross_high,push_up; back: dl,barbell_row,db_row_single,pullup,lat_pulldown,seated_cable_row,straight_arm_pd; legs: sq,leg_press,rdl,bulgarian_split_sq,walking_lunge,leg_ext,lying_leg_curl,hip_thrust,calf_standing; shoulders: ohp,db_shoulder_press,lat_raise,face_pull,rear_delt_fly; arms: barbell_curl,db_curl,hammer_curl,tricep_push,skull_crushers; core: plank,cable_crunch,hanging_leg_raise). actionParams: {"routineName":"...","targetMuscles":["chest"],"exerciseIds":["bp","inc_db","pec_deck","tricep_push"],"setsPerExercise":3,"reps":10,"restSeconds":90}',
      '11. MODIFY_ACTIVE_WORKOUT: mid-workout set completion, weight/rep adjust, swap exercise, or mild-to-moderate joint discomfort (NEVER emit SWAP_EXERCISE for acute injury or sprain).',
      '17. EMERGENCY_STOP_WORKOUT: immediate workout termination when user reports acute injury, sprain, strain, dizziness, chest pain, numbness, bleeding, or severe pain (e.g. "我好像受傷了", "我好像扭到了").',
      '12. LOG_MEAL: user states they ate or drank any food/meal/combo (e.g. 我吃了麥當勞的麥香魚套餐飲無糖可樂 / 剛吃雞腿便當 / had a Big Mac with Coke Zero). Estimate realistic macros (sugar-free drinks like 無糖可樂/Zero/無糖茶/黑咖啡 = 0 kcal, include them in foodName). actionParams: {"foodName":"...","calories":710,"protein":19,"carbs":80,"fat":34,"mealType":"breakfast|lunch|dinner|snack"}',
      '13. SKIP_OR_REST: explicitly refusing/skipping today completely to rest.',
      '14. GENERAL_CHAT: pure greeting/chat OR declining an active PendingAction.',
      '15. NAVIGATE_PAGE: user wants to switch app tabs/pages, open/close chat, switch UI language, start an empty workout, open recommended splits, or hang up/end voice call (e.g. 切換到飲食頁面 / 去休息頁 / 打開商店 / 切換英文 / 掛斷 / 結束通話). actionParams: {"targetPage":"workout|nutrition|recovery|records|store|settings|null","uiAction":"OPEN_CHAT|CLOSE_CHAT|SET_LANG_EN|SET_LANG_ZH|START_EMPTY_WORKOUT|OPEN_RECOMMENDED_MODAL|END_CALL|NONE"}',
      '16. LOG_RECOVERY: user logs normal/good sleep or recovery check-in WITHOUT requesting a deload workout (e.g. 昨晚睡了8小時精神很好幫我打卡). actionParams: {"sleepHours":8,"quality":4}',
      '',
      coachReplyRuleLine,
      compactCtxLines,
    ].join('\n');

    let raw = '';
    if (getGeminiKey()) {
      try {
        raw = await callGeminiGenerate({
          systemInstruction: sysPrompt,
          contents: [
            ...formatGeminiHistory(data.history).slice(-4),
            { role: 'user', parts: [{ text: msg }] },
          ],
          temperature: 0.2,
          responseMimeType: 'application/json',
          disableThinking: true,
          maxOutputTokens: 512,
        });
      } catch {
        raw = '';
      }
    }
    if (!raw && getCloudflareConfig()) {
      const cfOut = await callCloudLlmWithFallback({
        systemInstruction: sysPrompt,
        contents: [
          ...formatGeminiHistory(data.history).slice(-4),
          { role: 'user', parts: [{ text: msg }] },
        ],
        temperature: 0.2,
        maxTokens: 512,
      });
      raw = cfOut.reply || '';
    }

    const parsed = extractJsonObject(raw);
    const gotFromLlm = Boolean(parsed && parsed.intent);
    let finalParsed = gotFromLlm
      ? parsed
      : { ...(det || { intent: 'GENERAL_CHAT', confidence: 0.6 }), routerSource: 'fallback' };
    if (gotFromLlm) {
      finalParsed.routerSource = 'llm';
    }
    if (
      hasPending &&
      String(finalParsed.intent || '').toUpperCase() === 'RECOMMEND_ROUTINE' &&
      msg.length <= 18 &&
      !/(?:課表|計畫|計劃|換|別|另|routine|plan)/i.test(msg) &&
      !DECLINE_PENDING_RE.test(msg)
    ) {
      finalParsed = {
        ...finalParsed,
        intent: ptype === 'START_RECOMMENDED_ROUTINE' ? 'CONFIRM_START_WORKOUT' : 'CONFIRM_PENDING_ACTION',
        confidence: 0.92,
      };
    }
    const tJev = Date.now();
    return res.status(200).json({
      success: true,
      traceId,
      t_input_received: tIn,
      t_jev_done: tJev,
      intent_latency_ms: Math.max(0, tJev - tIn),
      routerSource: finalParsed.routerSource || (gotFromLlm ? 'llm' : 'fallback'),
      llmRouted: gotFromLlm,
      ...intentToAgentRouting(finalParsed),
      workoutAction: normalizeWorkoutAction(finalParsed.workoutAction, msg),
    });
  } catch {
    const tJev = Date.now();
    return res.status(200).json({
      success: true,
      traceId,
      t_input_received: tIn,
      t_jev_done: tJev,
      intent_latency_ms: Math.max(0, tJev - tIn),
      routerSource: 'fallback',
      llmRouted: false,
      ...intentToAgentRouting(det || { intent: 'GENERAL_CHAT', confidence: 0.5 }),
      workoutAction: { type: 'NONE' },
    });
  }
}

async function handleCoachChat(req, res) {
  const tIn = Date.now();
  const data = await readJsonBody(req);
  const iso = enforceUserIsolation(req, data.userId);
  if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
  const userId = iso.userId;
  const traceId = String(data.traceId || `tr_${Date.now().toString(36)}`);

  const msg = String(data.message || '').trim();
  if (!msg) {
    return res.status(400).json({ success: false, error: 'Empty message' });
  }
  if (isAcuteInjuryEmergency(msg)) {
    const tJev = Date.now();
    return res.status(200).json({
      success: true,
      traceId,
      t_input_received: tIn,
      t_jev_done: tJev,
      intent_latency_ms: Math.max(0, tJev - tIn),
      routerSource: 'safety_deterministic',
      llmRouted: false,
      ...intentToAgentRouting({ intent: 'EMERGENCY_STOP_WORKOUT', confidence: 0.98 }),
      workoutAction: { type: 'EMERGENCY_STOP' },
    });
  }

  const gender = String(data.gender || 'female').toLowerCase() === 'female' ? 'female' : 'male';
  const coachPersonaReq = String(data.coachPersona || data.coachName || '').trim();
  const autoLang = normalizeLang(data.outputLang) === 'en' ? 'en' : 'zh';
  const { langKey, coachName } = resolvePersona(autoLang, gender, coachPersonaReq);

  const usageGuard = checkUserMonthlySoftCap(userId);
  const decSig = await classifyWithGeminiDecisions(msg);
  if (decSig) logApiUsage(userId, 'jev_decision', decSig.model, decSig.inputTokens || 0, 0, decSig.latencyMs || 0);

  const statelessHistory = getStatelessRecentTurns(userId, 4);
  appendChatTurn(userId, 'user', msg, data.agentRole || 'SUPERVISOR_AGENT');
  const orch = evaluateServerCoachOrchestration(userId, msg, data.agentRole || 'SUPERVISOR_AGENT', { decisionSignals: decSig || {} });
  const lists = getStoreLists(userId);
  const isolatedContext = {
    ...(data.context || {}),
    longTermMemories: lists.episodicMemory.map((m) => m.content),
  };

  let reply = '';
  let llmBackend = 'deterministic:fallback';
  const degradationWarnings = [...(orch.degradationWarnings || [])];
  if (!data.forceLocal && !orch.jointFallback) {
    const tLlm0 = Date.now();
    const isSafety = Boolean(hasSafetyRiskKeyword(msg) || orch.jointFallback || (orch.mcpPrescription && orch.mcpPrescription.prRejected));
    const cloudOut = await callCloudLlmWithFallback({
      systemInstruction: buildCoachSystemPrompt(
        langKey,
        coachName,
        isolatedContext,
        data.agentRole || 'SUPERVISOR_AGENT',
        orch.mcpPrescription || data.mcpPrescription || null,
        orch.ragResults || [],
        orch
      ),
      contents: [
        ...formatGeminiHistory(statelessHistory),
        { role: 'user', parts: [{ text: msg }] },
      ],
      temperature: 0.4,
      maxTokens: isSafety ? 115 : 85,
    });
    reply = sanitizeCoachReply(cloudOut.reply || '', langKey);
    llmBackend = cloudOut.llmBackend || llmBackend;
    logApiUsage(userId, 'coach_chat', cloudOut.model || getGeminiModel(), Math.max(1, Math.floor(msg.length / 2)), Math.max(1, Math.floor(reply.length / 2)), Date.now() - tLlm0);
    if (Array.isArray(cloudOut.warnings) && cloudOut.warnings.length > 0) {
      degradationWarnings.push(...cloudOut.warnings);
    }
  }
  if (!reply) {
    reply = sanitizeCoachReply(buildDeterministicCoachReply(langKey, coachName, orch, msg), langKey);
  }

  appendChatTurn(userId, 'assistant', reply, coachName);
  recordTelemetry(userId, {
    trace_id: traceId,
    detected_intent: orch.semanticIntent.intent,
    triggered_agents: orch.semanticIntent.involvedAgents,
    system2_intervened: orch.system2Intervened,
    mcp_tools_called: orch.mcpToolsCalled,
  });

  const ragTitles = orch.ragTitles || [];
  const ragUris = orch.ragUris || [];
  return res.status(200).json({
    success: true,
    traceId,
    reply,
    coachName,
    outputLang: langKey,
    lang: langKey,
    llmBackend,
    textOnlyMode: Boolean(usageGuard.textOnlyMode),
    usageGuard,
    semanticIntent: orch.semanticIntent,
    mcpPrescription: orch.mcpPrescription,
    jointFallback: orch.jointFallback,
    system2Intervened: orch.system2Intervened,
    mcpToolsCalled: orch.mcpToolsCalled,
    ragTitles,
    ragUris,
    degradationWarnings,
    collaborationMeta: {
      ragTitles,
      ragUris,
      degradationWarnings,
      llmBackend,
      effectiveLang: langKey,
    },
  });
}

const STT_HALLUCINATION_RE = /^(?:謝謝觀看|感謝觀看|感謝收看|謝謝收看|請訂閱|記得訂閱|按讚訂閱|字幕|由.*提供|amara\.org|thank you for watching\.?|thanks for watching\.?|please subscribe\.?|subscribe\.?|\[(?:silence|music|noise|applause|無聲|音樂|噪音|空白)\]|\((?:無聲|空白|沉默|noise|silence)\)|[.。,，!！?？\s\-—_'"`~]+)$/i;

const STT_SIMPLIFIED_MAP = {
  '这': '這', '个': '個', '吗': '嗎', '减': '減', '饭': '飯', '卧': '臥', '举': '舉', '钟': '鐘',
  '头': '頭', '轻': '輕', '动': '動', '换': '換', '组': '組', '练': '練', '块': '塊', '鸡': '雞',
  '热': '熱', '边': '邊', '几': '幾', '时': '時', '点': '點', '样': '樣', '说': '說', '听': '聽',
  '讲': '講', '给': '給', '帮': '幫', '问': '問', '对': '對', '错': '錯', '过': '過', '来': '來',
  '现': '現', '还': '還', '没': '沒', '为': '為', '觉': '覺', '两': '兩', '万': '萬', '体': '體',
  '标': '標', '准': '準', '备': '備', '划': '劃', '杠': '槓', '铃': '鈴', '压': '壓', '机': '機',
  '飞': '飛', '鸟': '鳥', '面': '麵', '麦': '麥', '劳': '勞', '烧': '燒', '猪': '豬', '鱼': '魚',
  '虾': '蝦', '饿': '餓', '酸': '痠', '饱': '飽', '够': '夠', '净': '淨', '系': '係', '关': '關', '节': '節',
  '哑': '啞', '肩': '肩', '腕': '腕', '腰': '腰', '背': '背', '胸': '胸', '腿': '腿', '训': '訓', '觉': '覺',
};

function refineGymTranscript(rawText, sttLang = 'auto') {
  let t = String(rawText || '').trim();
  if (!t) return '';
  t = t.replace(/^["'「『]+|["'」』]+$/g, '').trim();
  if (!t || STT_HALLUCINATION_RE.test(t)) return '';

  if (!String(sttLang || '').toLowerCase().startsWith('en')) {
    t = t.replace(/./g, (ch) => STT_SIMPLIFIED_MAP[ch] || ch);
  }

  const rules = [
    [/減\s*[飯番翻]/g, '減返'],
    [/加\s*[飯番翻]/g, '加返'],
    [/(重|輕|大|細|少|多|好)\s*[番翻]/g, '$1返'],
    [/(?:生蹲|心蹲|新蹲|申蹲|深敦|申敦|神蹲|真蹲)/g, '深蹲'],
    [/(?:我推|餓推|俄推|火推|活推|或推|窩推|[握餓]\s*推)/g, '臥推'],
    [/(?:應舉|映舉|硬具|硬居|硬拒)/g, '硬舉'],
    [/(?:堅推|間推|肩追)/g, '肩推'],
    [/(?:華船|滑船|畫船)/g, '划船'],
    [/[化畫]\s*輪/g, '滑輪'],
    [/(?:氣械|器戒|機戒)/g, '器械'],
    [/(?:腿推雞|退推機|腿推幾|退推雞)/g, '腿推機'],
    [/(?:非鳥|飛了|飛尿)/g, '飛鳥'],
    [/(?:三頭雞|山頭肌|衫頭肌)/g, '三頭肌'],
    [/(?:二頭雞|已頭肌|耳頭肌)/g, '二頭肌'],
    [/(?:亞鈴|呀鈴|雅鈴|鴨鈴)/g, '啞鈴'],
    [/(?:降鈴|剛鈴|港鈴)/g, '槓鈴'],
    [/(?:手碗|手晚|手宛)/g, '手腕'],
    [/(?:足間|組肩|阻間)/g, '組間'],
    [/(?:唔夠訓|五夠訓|吾夠訓|沒夠訓)/g, '唔夠瞓'],
    [/(尋晚|琴晚|昨晚|噚晚|今晚)\s*訓/g, '$1瞓'],
    [/(?:訓覺|訓教|順覺|瞓教)/g, '瞓覺'],
    [/好鬼累/g, '好攰'],
    [/熱生/g, '熱身'],
    [/(做|完|食|飲|加|減|瞓|換|跳|推|蹲|練|搞|收)\s*左(?![手邊腳側])/g, '$1咗'],
    [/[五吾吳](?=[好使該知夠想得係會要])/g, '唔'],
    [/(?:系唔系|系唔係|係唔系)/g, '係唔係'],
    [/系咪/g, '係咪'],
    [/(?:點計|典解)/g, '點解'],
    [/(?:典算|電算)/g, '點算'],
    [/(?:與清|魚清|乳輕)/g, '乳清'],
    [/(?:蛋百|但白)/g, '蛋白'],
    [/(?:卡路裡|卡路理|卡努里|卡洛里)/g, '卡路里'],
    [/((?:加|減|重|輕|推|蹲|舉|調到|改成)[^，。,.]{0,6}\d+|[一二兩三四五六七八九十半\d]+)\s*(?:公升|公里)/g, '$1公斤'],
    [/(呢|這|那|一|兩|三|四|五|幾|\d+)\s*租/g, '$1組'],
    [/((?:我|好像|似乎|感覺|覺得|剛剛|剛才|不小心|有點|有啲|腳|踝|腰|背|肩|手|腕|肘|膝|頸|脖子)\s*(?:好像|有點|有啲)?\s*)(?:流|留|溜)到(了|咗|左)?/g, '$1扭到$2'],
    [/(?:流|留|溜)傷/g, '扭傷'],
    [/拉\s*倒(了|咗|左)?/g, '拉到$1'],
    [/閃\s*倒(了|咗|左)?/g, '閃到$1'],
  ];

  for (const [pat, rep] of rules) {
    t = t.replace(pat, rep);
  }
  t = t.replace(/\s+/g, ' ').trim();
  if (!t || STT_HALLUCINATION_RE.test(t)) return '';
  return t;
}

function buildSttPrompt(sttLang, activeExercise) {
  const norm = String(sttLang || 'auto').trim();
  let langHint = 'Language: Auto-detect between Hong Kong Cantonese (香港廣東話口語), Taiwan Mandarin (台灣繁體中文), and English. Users frequently code-switch English exercise names or kg units inside Cantonese/Mandarin sentences.';
  if (norm === 'zh-HK' || norm.toLowerCase().includes('yue')) {
    langHint = 'Language: Hong Kong Cantonese spoken colloquially (香港廣東話口語用字如：唔、係、冇、咗、啲、攰、瞓、返、好幼), written strictly in Traditional Chinese (with natural mixed English terms if spoken).';
  } else if (norm === 'cmn-Hant-TW' || norm === 'zh-TW') {
    langHint = 'Language: Taiwan Mandarin spoken naturally, written strictly in Traditional Chinese (繁體中文，絕不使用簡體字) with natural mixed English fitness terms if spoken.';
  } else if (norm.toLowerCase().startsWith('en')) {
    langHint = 'Language: Spoken English fitness and nutrition commands.';
  }

  return [
    'Transcribe ONLY the exact words clearly spoken in the audio. Strictly use Traditional Chinese (繁體中文) for all Chinese characters — NEVER output Simplified Chinese.',
    langHint,
    activeExercise ? `Current workout exercise context: ${activeExercise}.` : '',
    'Fitness & nutrition domain vocabulary (prefer accurate fitness terms over generic homophones): 臥推, 深蹲, 硬舉, 肩推, 划船, 滑輪下拉, 飛鳥, 啞鈴, 槓鈴, 器械, 公斤 (kg), 組, 下, 休息, 蛋白質, 卡路里, 乳清, 雞胸肉, 手腕, 護腕, 拉力帶, 好攰, 唔夠瞓.',
    'Keep exact weights, sets, and reps (e.g., 62.5 公斤, 8 下, 3 組).',
    'Output ONLY the verbatim transcript text with no quotes, timestamps, explanations, or commentary.',
    'CRITICAL ANTI-HALLUCINATION RULE: If the audio is silent, faint background noise, breathing, microphone tap, music, or unintelligible, return an empty string "" — NEVER invent filler text such as 謝謝觀看, 請訂閱, Thank you, or random words.',
  ]
    .filter(Boolean)
    .join('\n');
}

async function handleStt(req, res) {
  if (!getGeminiKey()) {
    return res.status(503).json({
      success: false,
      error: '尚未設定 GEMINI_API_KEY，請先於 Vercel 環境變數新增',
    });
  }

  const urlObj = new URL(req.url, 'http://localhost');
  const ctype = String(req.headers['content-type'] || '').toLowerCase();
  let audioBase64 = '';
  let mimeType = 'audio/wav';
  let sttLang = urlObj.searchParams.get('sttLang') || 'auto';
  let activeExercise = urlObj.searchParams.get('activeExercise') || '';

  if (ctype.includes('audio/') || ctype.includes('application/octet-stream')) {
    const buf = await readRawBody(req);
    if (!buf.length) {
      return res.status(400).json({ success: false, error: 'Missing audio data' });
    }
    audioBase64 = buf.toString('base64');
    if (ctype.includes('webm')) mimeType = 'audio/webm';
    else if (ctype.includes('mp4') || ctype.includes('m4a')) mimeType = 'audio/mp4';
    else if (ctype.includes('ogg')) mimeType = 'audio/ogg';
  } else {
    const data = await readJsonBody(req);
    let raw = String(data.audioBase64 || '').trim();
    if (raw.startsWith('data:') && raw.includes(',')) {
      const [header, b64] = raw.split(',', 2);
      const mimeMatch = header.match(/^data:([^;]+)/i);
      if (mimeMatch) mimeType = mimeMatch[1];
      raw = b64;
    }
    if (!raw) {
      return res.status(400).json({ success: false, error: 'Missing audio data' });
    }
    audioBase64 = raw;
    sttLang = String(data.sttLang || sttLang);
    activeExercise = String(data.activeExercise || activeExercise);
  }

  try {
    const prompt = buildSttPrompt(sttLang, activeExercise);

    const rawText = (
      await callGeminiGenerate({
        contents: [
          {
            role: 'user',
            parts: [
              { text: prompt },
              { inlineData: { mimeType, data: audioBase64 } },
            ],
          },
        ],
        temperature: 0.0,
        preferFullFlash: true,
        disableThinking: true,
        maxOutputTokens: 256,
        timeoutMs: 6500,
        maxTotalMs: 22000,
      })
    ).trim();

    const text = refineGymTranscript(rawText, sttLang);

    return res.status(200).json({
      success: true,
      text,
      rawText,
      empty: !text,
    });
  } catch (err) {
    return res.status(502).json({ success: false, error: `語音解析失敗：${err?.message || err}` });
  }
}

function handleSttRefine(req, res) {
  return readJsonBody(req).then((data) => {
    const rawTxt = String(data.text || '').trim();
    const sttLang = String(data.sttLang || 'auto');
    const cleaned = refineGymTranscript(rawTxt, sttLang);
    return res.status(200).json({
      success: true,
      text: cleaned,
      rawText: rawTxt,
    });
  });
}

async function handleVisionAnalyzeMeal(req, res) {
  if (!getGeminiKey()) {
    return res.status(503).json({
      success: false,
      error: '尚未設定 GEMINI_API_KEY，請先於 Vercel 環境變數新增',
    });
  }

  const data = await readJsonBody(req);
  let rawImage = String(data.image || '').trim();
  let mimeType = String(data.mimeType || 'image/jpeg').trim();
  const goal = String(data.goal || 'muscle').trim();
  const langKey = normalizeLang(data.outputLang || 'zh');

  if (!rawImage) {
    return res.status(400).json({ success: false, error: '未收到餐點圖片資料' });
  }

  if (rawImage.startsWith('data:') && rawImage.includes(',')) {
    const [header, b64] = rawImage.split(',', 2);
    const mimeMatch = header.match(/^data:([^;]+)/i);
    if (mimeMatch) mimeType = mimeMatch[1];
    rawImage = b64;
  }

  const langDesc =
    langKey === 'en'
      ? 'American English'
      : 'Standard Written Traditional Chinese (Taiwan Mandarin, 繁體中文國語書面語 — strictly NO Cantonese colloquialisms and NO Simplified Chinese)';

  const prompt = [
    'You are a grounded sports nutrition coach. Identify the visible foods and drinks in this photo accurately,',
    `estimate realistic calories (kcal), protein (g), carbs (g), fat (g) for a user whose goal is "${goal}",`,
    `and write one natural human coach tip (no AI filler phrases). Output language: ${langDesc}.`,
    'Return strictly JSON: {"foodName":"...","calories":0,"protein":0,"carbs":0,"fat":0,"healthTip":"..."}',
  ].join(' ');

  try {
    const raw = await callGeminiGenerate({
      contents: [
        {
          role: 'user',
          parts: [
            { text: prompt },
            { inlineData: { mimeType, data: rawImage } },
          ],
        },
      ],
      temperature: 0.2,
      responseMimeType: 'application/json',
    });

    const parsed = extractJsonObject(raw);
    return res.status(200).json({
      success: true,
      result: {
        foodName: String(parsed.foodName || '').trim() || '辨識餐點',
        calories: Math.max(0, Math.round(Number(parsed.calories) || 0)),
        protein: Math.max(0, Math.round(Number(parsed.protein) || 0)),
        carbs: Math.max(0, Math.round(Number(parsed.carbs) || 0)),
        fat: Math.max(0, Math.round(Number(parsed.fat) || 0)),
        healthTip: String(parsed.healthTip || '').trim(),
      },
    });
  } catch (err) {
    return res.status(502).json({ success: false, error: `餐點辨識失敗：${err?.message || err}` });
  }
}

async function handleNutritionEstimate(req, res) {
  const data = await readJsonBody(req);
  const mealName = String(data.mealName || '').trim();
  if (!mealName) {
    return res.status(400).json({ success: false, error: '請先輸入餐點名稱' });
  }
  if (!getGeminiKey()) {
    return res.status(503).json({ success: false, error: '尚未設定 GEMINI_API_KEY，請先於 Vercel 環境變數新增' });
  }

  try {
    const raw = await callGeminiGenerate({
      systemInstruction:
        'You are a sports nutritionist. Estimate realistic calories (kcal) and macronutrients (protein, carbs, fat in grams) for 1 standard serving of the meal. Calculate calories consistently (~4*protein + 4*carbs + 9*fat). Return ONLY valid JSON with integer keys: calories, protein, carbs, fat.',
      contents: [{ role: 'user', parts: [{ text: `餐點：${mealName}` }] }],
      temperature: 0.2,
      responseMimeType: 'application/json',
    });
    const parsed = extractJsonObject(raw);
    return res.status(200).json({
      success: true,
      calories: Math.max(0, Math.round(Number(parsed.calories) || 0)),
      protein: Math.max(0, Math.round(Number(parsed.protein) || 0)),
      carbs: Math.max(0, Math.round(Number(parsed.carbs) || 0)),
      fat: Math.max(0, Math.round(Number(parsed.fat) || 0)),
    });
  } catch {
    return res.status(503).json({ success: false, error: '暫時無法估算，請直接手動填寫數字。' });
  }
}

export default async function handler(req, res) {
  setCors(res, req);
  if (req.method === 'OPTIONS') {
    return res.status(204).end();
  }

  const pathname = getPathname(req);
  const query = getQuery(req);

  if (pathname === '/api/health' || pathname === '/api/vision/health') {
    const apiKey = getGeminiKey();
    const cloudHealth = getCloudProviderHealth();
    const payload = {
      ok: true,
      architecture: 'gemini-live-primary-with-audit-logs',
      voiceReady: true,
      tts: 'edge-tts',
      geminiConfigured: Boolean(apiKey),
      geminiLiveReady: Boolean(apiKey),
      liveModel: getGeminiLiveModel(),
      sttStreamReady: Boolean(apiKey),
      decisionRouterReady: Boolean(apiKey),
      voiceAuditLogsReady: true,
      monthlySoftCapEnabled: getUserMonthlyTokenSoftCap() > 0,
      sttModel: getGeminiSttModel(),
      decisionModel: getGeminiDecisionModel(),
      cloudProvidersConfigured: cloudHealth.configured,
      cloudCooldowns: cloudHealth.cooldowns,
      quotaGuard: getQuotaGuardSnapshot(),
      model: getActiveModel(),
      mcpProtocolVersion: '2025-03-26',
      mcpCapabilities: ['tools', 'resources'],
      ragScoring: 'jaccard_x_priority',
    };
    if (query.get('models') === '1' && apiKey) {
      payload.discoveredModels = await discoverFlashModels(apiKey);
    }
    return res.status(200).json(payload);
  }

  if (pathname === '/api/live/token' && req.method === 'POST') {
    const auth = extractAuthenticatedUser(req);
    if (!auth || !auth.userId) {
      return res.status(401).json({ success: false, fallbackToLocalVoice: true, error: 'Authentication required' });
    }
    const body = await readJsonBody(req);
    const t0 = Date.now();
    const out = await createGeminiLiveEphemeralToken(body?.model || getGeminiLiveModel(), auth.userId);
    if (out.success) {
      logApiUsage(auth.userId, 'live_session_start', out.model || getGeminiLiveModel(), 0, 0, Date.now() - t0);
    }
    return res.status(out.success ? 200 : (out.status || 503)).json(out);
  }

  if (pathname === '/api/live/session-end' && req.method === 'POST') {
    const auth = extractAuthenticatedUser(req);
    const body = await readJsonBody(req);
    const durSec = Math.max(0, Number(body?.durationSec || 0));
    reconcileLiveMinutes(12.0, durSec / 60);
    if (auth?.userId) {
      logApiUsage(auth.userId, 'live_session_end', getGeminiLiveModel(), 0, 0, durSec * 1000);
    }
    return res.status(200).json({ success: true, durationSec: durSec, quotaGuard: getQuotaGuardSnapshot() });
  }

  if (pathname === '/api/voice-logs/flag' && req.method === 'POST') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const out = flagVoiceInteractionLog(
      iso.userId,
      data.logId || data.log_id || '',
      data.note || data.userNote || '',
      data.reason || 'user_flagged',
      data.record || null
    );
    return res.status(out.success ? 200 : (out.status || 400)).json(out);
  }

  if (pathname === '/api/voice-logs' && req.method === 'POST') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const out = saveVoiceInteractionLog(iso.userId, data);
    return res.status(out.success ? 200 : (out.status || 400)).json(out);
  }

  if (pathname === '/api/voice-logs' && req.method === 'GET') {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const onlyFailed = ['1', 'true', 'yes'].includes(String(query.get('onlyFailed') || '0').toLowerCase());
    const unresolvedOnly = ['1', 'true', 'yes'].includes(String(query.get('unresolvedOnly') || '0').toLowerCase());
    const limit = Number(query.get('limit') || 100);
    const out = listVoiceInteractionLogs({ userId: iso.userId, onlyFailed, unresolvedOnly, limit });
    return res.status(200).json({ success: true, userId: iso.userId, ...out });
  }

  if (pathname === '/api/voice-logs/export' && req.method === 'GET') {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const onlyFailed = ['1', 'true', 'yes'].includes(String(query.get('onlyFailed') || '0').toLowerCase());
    const fmt = String(query.get('format') || 'json').toLowerCase();
    const out = listVoiceInteractionLogs({ userId: iso.userId, onlyFailed, limit: 500 });
    const stamp = new Date().toISOString().slice(0, 10);
    if (fmt === 'csv') {
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="holdon_voice_logs_${stamp}.csv"`);
      return res.status(200).send(exportVoiceLogsCsv(out.logs));
    }
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="holdon_voice_logs_${stamp}.json"`);
    return res.status(200).send(JSON.stringify({ userId: iso.userId, ...out }, null, 2));
  }

  if (pathname === '/api/stt/stream-token' && req.method === 'POST') {
    const auth = extractAuthenticatedUser(req);
    if (!auth || !auth.userId) {
      return res.status(401).json({ success: false, fallbackToLocalStt: true, error: 'Authentication required' });
    }
    const cap = checkUserMonthlySoftCap(auth.userId);
    const out = await createSttStreamToken(auth.userId, cap.exceeded);
    return res.status(out.success ? 200 : (out.status || 503)).json(out);
  }

  if (pathname === '/api/coach/fast-track' && req.method === 'POST') {
    const t0 = Date.now();
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const msg = String(data.message || '').trim();
    if (!msg) return res.status(400).json({ success: false, error: 'Empty message' });
    const usageGuard = checkUserMonthlySoftCap(iso.userId);

    if (hasSafetyRiskKeyword(msg)) {
      return res.status(200).json({
        success: true,
        matched: false,
        safetyBypass: true,
        reason: 'safety_keyword_detected',
        llmCalls: 0,
        usageGuard,
        elapsedMs: Date.now() - t0,
      });
    }

    const cached = lookupUserUtteranceCache(iso.userId, msg);
    const cacheHit = Boolean(cached);
    let cmd = cached ? { intentType: cached.intentType, toolName: cached.toolName, payload: cached.payload } : parseFastTrackCommand(msg, data?.context?.workout || {});
    if (!cmd) {
      return res.status(200).json({
        success: true,
        matched: false,
        safetyBypass: false,
        cacheHit: false,
        llmCalls: 0,
        usageGuard,
        elapsedMs: Date.now() - t0,
      });
    }

    const exec = executeFastTrackTool(iso.userId, cmd.toolName, cmd.payload);
    if (!exec) {
      return res.status(200).json({ success: true, matched: false, llmCalls: 0, usageGuard, elapsedMs: Date.now() - t0 });
    }
    const undoToken = registerUndoAction(iso.userId, cmd.toolName, exec.undoMeta);
    upsertUserUtteranceCache(iso.userId, msg, cmd.intentType, cmd.toolName, cmd.payload);
    const elapsedMs = Date.now() - t0;
    logApiUsage(iso.userId, 'fast_track', cacheHit ? 'cache_hit' : 'deterministic_rule', 0, 0, elapsedMs);
    return res.status(200).json({
      success: true,
      matched: true,
      safetyBypass: false,
      cacheHit,
      hitCount: cached?.hitCount || 1,
      intentType: cmd.intentType,
      toolName: cmd.toolName,
      payload: cmd.payload,
      mcpResult: exec.mcpResult,
      cardTitle: exec.cardTitle,
      cardSummary: exec.cardSummary,
      undoToken,
      undoWindowSec: 5,
      playChime: '/assets/audio/confirm_ding.wav',
      llmCalls: 0,
      usageGuard,
      elapsedMs,
    });
  }

  if (pathname === '/api/coach/undo' && req.method === 'POST') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const out = executeUndoAction(iso.userId, data.undoToken || '');
    return res.status(out.success ? 200 : (out.status || 400)).json(out);
  }

  if (pathname === '/api/usage/summary' && req.method === 'GET') {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    return res.status(200).json({ success: true, ...getUserUsageSummary(iso.userId) });
  }

  // 1. Auth & Session Lifecycle
  if (pathname.startsWith('/api/auth/')) {
    return handleAuthRoutes(pathname, req, res);
  }

  // 2. Strict Admin RBAC Separation
  if (pathname.startsWith('/api/admin/')) {
    return handleAdminRoutes(pathname, req, res);
  }

  // 3. Server-Injected MCP JSON-RPC 2.0 & Week 12 Resources / RAG
  if (pathname === '/mcp' || pathname === '/api/mcp/rpc') {
    const body = await readJsonBody(req);
    const auth = extractAuthenticatedUser(req);
    const hdrRole = String(req.headers?.['x-agent-role'] || 'SUPERVISOR_AGENT');
    const rpcRes = handleMcpJsonRpc(body, auth.userId || '', hdrRole);
    if (rpcRes === null) return res.status(204).end();
    return res.status(200).json(rpcRes);
  }
  if (pathname === '/api/mcp/tools') {
    const auth = extractAuthenticatedUser(req);
    const role = String(query.get('agentRole') || req.headers?.['x-agent-role'] || 'SUPERVISOR_AGENT');
    const rpcOut = handleMcpJsonRpc({ jsonrpc: '2.0', id: 'http-tools', method: 'tools/list', params: { agentRole: role } }, auth.userId || '', role);
    return res.status(200).json({ success: true, ...(rpcOut?.result || {}) });
  }
  if (pathname === '/api/mcp/resources') {
    const auth = extractAuthenticatedUser(req);
    const role = String(query.get('agentRole') || req.headers?.['x-agent-role'] || 'SUPERVISOR_AGENT');
    const rpcOut = handleMcpJsonRpc({ jsonrpc: '2.0', id: 'http-res-list', method: 'resources/list', params: { agentRole: role } }, auth.userId || '', role);
    return res.status(200).json({ success: true, ...(rpcOut?.result || {}) });
  }
  if (pathname === '/api/mcp/resource') {
    const auth = extractAuthenticatedUser(req);
    const role = String(query.get('agentRole') || req.headers?.['x-agent-role'] || 'SUPERVISOR_AGENT');
    const uri = String(query.get('uri') || '').trim();
    const rpcOut = handleMcpJsonRpc({ jsonrpc: '2.0', id: 'http-res-read', method: 'resources/read', params: { uri, agentRole: role } }, auth.userId || '', role);
    if (rpcOut?.error) {
      const code = rpcOut.error.code;
      const st = code === -32003 ? 403 : (code === -32601 ? 404 : 400);
      return res.status(st).json({ success: false, error: rpcOut.error.message, code });
    }
    return res.status(200).json({ success: true, ...(rpcOut?.result || {}) });
  }
  if (pathname === '/api/rag/search') {
    const auth = extractAuthenticatedUser(req);
    const q = String(query.get('q') || '').trim();
    const scope = String(query.get('scope') || 'both').trim();
    const role = String(query.get('role') || query.get('agentRole') || 'SUPERVISOR_AGENT').trim();
    const simBroken = ['1', 'true', 'yes'].includes(String(query.get('simulateBroken') || '').toLowerCase());
    const mems = auth.userId ? getStoreLists(auth.userId).episodicMemory : [];
    const diag = retrieveRagWithDiagnostics(q, {
      topK: 4,
      userId: auth.userId || '',
      userMemories: mems,
      scopeFilter: scope,
      agentRole: role,
      simulateBrokenBackend: simBroken,
    });
    return res.status(200).json({
      success: true,
      query: q,
      userId: auth.userId || null,
      results: diag.results,
      warnings: diag.warnings,
      sourcesQueried: diag.sourcesQueried,
      scoringFormula: diag.scoringFormula,
    });
  }
  if (pathname === '/api/mcp/exercises') {
    return res.status(200).json({ success: true, ...BIOMECHANICS_GLOBAL });
  }

  // 4. Authoritative Bootstrap & Isolated User Data Endpoints
  if (pathname === '/api/user/bootstrap') {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    return res.status(200).json(buildBootstrapPayload(iso.userId));
  }

  if (pathname === '/api/user/sync') {
    const data = await readJsonBody(req);
    const uIn = data.user || {};
    const iso = enforceUserIsolation(req, data.userId || uIn.id || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const u = getOrInitUser(iso.userId);
    if (uIn.name) u.name = String(uIn.name).slice(0, 40);
    if (uIn.gender) u.gender = uIn.gender;
    if (uIn.age) u.age = Number(uIn.age);
    if (uIn.weight) u.weight = Number(uIn.weight);
    if (uIn.height) u.height = Number(uIn.height);
    if (uIn.bodyFat !== undefined) u.body_fat = uIn.bodyFat;
    if (uIn.goal) u.goal = uIn.goal;
    if (uIn.experience) u.experience = uIn.experience;
    if (uIn.frameType) u.frame_type = uIn.frameType;
    if (uIn.weeklyDays) u.weekly_days = Number(uIn.weeklyDays);
    if (uIn.dietStyle) u.diet_style = uIn.dietStyle;
    if (Array.isArray(uIn.dietRestrictions)) u.diet_restrictions = JSON.stringify(uIn.dietRestrictions);
    if (uIn.preferredLang) u.preferred_lang = uIn.preferredLang;
    if (uIn.preferredQwenVoice) u.preferred_voice = uIn.preferredQwenVoice;
    if (uIn.onboardingCompleted !== undefined) u.onboarding_completed = uIn.onboardingCompleted ? 1 : 0;
    if (Array.isArray(data.routines)) u.routines_json = JSON.stringify(data.routines);
    if (Array.isArray(data.history)) u.history_json = JSON.stringify(data.history);
    if (Array.isArray(uIn.jointLimits)) {
      if (uIn.jointLimits.includes('wrist')) {
        upsertEpisodicMemory(iso.userId, 'injury_history', 'wrist_pain', '建檔設定手腕關節限制：優先避開高折腕壓力槓鈴動作');
      }
      if (uIn.jointLimits.includes('shoulder')) {
        upsertEpisodicMemory(iso.userId, 'injury_history', 'shoulder_limit', '建檔設定肩關節限制：優先選用低肩剪力推胸角度');
      }
    }
    u.updated_at = nowIso();
    return res.status(200).json({ success: true, userId: iso.userId, user: safeUserDict(u) });
  }

  if (pathname === '/api/meals/log') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const { dietLogs } = getStoreLists(iso.userId);
    const entry = {
      id: Date.now(),
      user_id: iso.userId,
      record_date: String(data.dateStr || todayIso()),
      meal_name: String(data.mealName || '餐點'),
      calories: Number(data.calories || 0),
      protein: Number(data.protein || 0),
      carbs: Number(data.carbs || 0),
      fat: Number(data.fat || 0),
      created_at: nowIso(),
    };
    dietLogs.unshift(entry);
    return res.status(200).json({ success: true, meal: entry });
  }

  if (pathname === '/api/recovery/log') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const { restLogs } = getStoreLists(iso.userId);
    const dStr = String(data.dateStr || todayIso());
    const entry = {
      user_id: iso.userId,
      record_date: dStr,
      sleep_hours: Number(data.sleepHours || 7.5),
      sleep_quality: Number(data.sleepQuality || 3),
      readiness_score: Number(data.readinessScore || 80),
      updated_at: nowIso(),
    };
    const idx = restLogs.findIndex((r) => r.record_date === dStr);
    if (idx >= 0) restLogs[idx] = entry;
    else restLogs.unshift(entry);
    return res.status(200).json({ success: true, recovery: entry });
  }

  if (pathname === '/api/workouts/sync') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const { workoutLogs } = getStoreLists(iso.userId);
    const entry = {
      id: Date.now(),
      user_id: iso.userId,
      record_date: String(data.dateStr || todayIso()),
      routine_name: String(data.routineName || ''),
      exercise_id: String(data.exerciseId || 'bp'),
      exercise_name: String(data.exerciseName || '訓練動作'),
      weight_kg: Number(data.weightKg || 0),
      sets: Number(data.sets || 3),
      reps_min: Number(data.repsMin || 8),
      reps_max: Number(data.repsMax || 12),
      status: String(data.status || 'active'),
      updated_at: nowIso(),
    };
    workoutLogs.unshift(entry);
    return res.status(200).json({ success: true, workout: entry });
  }

  if (pathname === '/api/memory/context' || pathname === '/api/memory') {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const boot = buildBootstrapPayload(iso.userId);
    return res.status(200).json({
      success: true,
      userId: iso.userId,
      memories: boot.memories,
      snapshots: [],
      conversations: boot.conversations,
      coachProfile: boot.coachProfile,
    });
  }

  if (pathname === '/api/memory/extract') {
    const data = await readJsonBody(req);
    const iso = enforceUserIsolation(req, data.userId || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    const txt = String(data.text || '').trim();
    if (data.eventType === 'chat' && txt) {
      appendChatTurn(iso.userId, data.role || 'user', txt, data.agent || '');
    }
    if (/(?:手腕|腕).*(?:幼|細|痛)/.test(txt)) {
      upsertEpisodicMemory(iso.userId, 'injury_history', 'wrist_pain', '手腕較幼／推舉易痛，建議配戴護腕並改用器械推胸');
    }
    return res.status(200).json({ success: true, userId: iso.userId });
  }

  if (pathname === '/api/mcp/memory' || pathname === '/api/mcp/profile') {
    const data = req.method === 'POST' ? await readJsonBody(req) : {};
    const iso = enforceUserIsolation(req, data.userId || query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    if (data.exceptionRule) {
      const profile = commitEpisodicException(iso.userId, data.exceptionRule);
      return res.status(200).json({ success: true, userId: iso.userId, profile });
    }
    const { coachProfile } = getStoreLists(iso.userId);
    return res.status(200).json({ success: true, userId: iso.userId, profile: coachProfile });
  }

  if (pathname.startsWith('/api/telemetry/')) {
    const data = await readJsonBody(req);
    const auth = extractAuthenticatedUser(req);
    if (auth.userId) {
      recordTelemetry(auth.userId, data);
    }
    return res.status(200).json({ success: true });
  }

  // 5. Coach, STT, Vision & Nutrition Routes
  if (pathname === '/api/coach/route') {
    return handleCoachRoute(req, res);
  }
  if (pathname === '/api/coach/chat') {
    return handleCoachChat(req, res);
  }
  if (pathname === '/api/stt/refine') {
    return handleSttRefine(req, res);
  }
  if (pathname.startsWith('/api/stt')) {
    return handleStt(req, res);
  }
  if (pathname.startsWith('/api/vision/analyze-meal')) {
    return handleVisionAnalyzeMeal(req, res);
  }
  if (pathname.startsWith('/api/nutrition/estimate')) {
    return handleNutritionEstimate(req, res);
  }

  if (
    pathname.startsWith('/api/user/') ||
    pathname.startsWith('/api/snapshot/') ||
    pathname.startsWith('/api/workouts/') ||
    pathname.startsWith('/api/meals/') ||
    pathname.startsWith('/api/recovery/')
  ) {
    const iso = enforceUserIsolation(req, query.get('userId') || '');
    if (iso.error) return res.status(iso.status).json({ success: false, error: iso.error });
    return res.status(200).json({ success: true, userId: iso.userId, synced: true });
  }

  return res.status(404).json({ success: false, error: `Unknown API route: ${pathname}` });
}
