import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const RAG_DIR = path.resolve(__dirname, '../../data/rag_knowledge');

const STOPWORDS_EN = new Set([
  'the', 'is', 'are', 'am', 'was', 'were', 'be', 'been', 'in', 'on', 'at',
  'to', 'for', 'of', 'and', 'or', 'but', 'if', 'my', 'me', 'you', 'your',
  'how', 'what', 'when', 'where', 'why', 'who', 'which', 'this', 'that',
  'today', 'tomorrow', 'yesterday', 'can', 'should', 'do', 'does', 'did',
  'have', 'has', 'had', 'with', 'from', 'about', 'into', 'want', 'feel',
]);

const STOPWORDS_CJK = new Set([
  '今天', '今日', '明天', '昨天', '現在', '目前', '請問', '可以', '怎麼', '什麼',
  '多少', '如何', '幫我', '覺得', '有點', '有些', '非常', '比較', '還是', '如果',
  '因為', '所以', '我們', '你們', '他們', '這個', '那個', '一個', '一下', '這樣',
  '的話', '而已', '應該', '需要', '想要', '沒有', '不會', '是不是', '有沒有',
  '大家', '其實', '而且', '或者', '已經', '正在', '之後', '之前', '時候',
  '台北', '天氣', '股價', '新聞', '電影', '音樂',
]);

const SYNONYM_EXPANSION = [
  [/手腕|腕|wrist/i, ['手腕', '腕關節', '護腕', '折腕', 'wrist']],
  [/膊頭|肩膀|肩部|三角肌|shoulder/i, ['肩膀', '肩部', '肩推', '側平舉', '面拉', 'shoulder']],
  [/操胸|推胸|胸推|臥推|平胸|上胸|夾胸|bench|chest/i, ['臥推', '胸推', '平胸', '上斜', '夾胸', 'bench']],
  [/操背|練背|背闊|下拉|划船|引體|pulldown|pullup|row/i, ['練背', '背闊肌', '滑輪下拉', '划船', '引體向上', 'pulldown', 'row']],
  [/手先酸|手先痠|前臂先|握不住|握唔住|握力|滑掉|strap/i, ['手先酸', '前臂', '握不住', '拉力帶', 'strap']],
  [/唔夠瞓|瞓唔夠|睡不夠|沒睡好|睡眠|失眠|sleep|insomnia/i, ['睡不夠', '睡眠', '恢復', '失眠']],
  [/蛋白質|蛋白|protein|乳清|雞胸/i, ['蛋白質', '飲食', '外食', '恢復']],
  [/爆卡|外食|麥當勞|速食|飲食|熱量|diet|calor/i, ['外食', '蛋白質', '恢復', '麥當勞']],
  [/7仔|7-?11|7-?eleven|小七|超商|便利店|便利商店/i, ['711', '7-11', '7-eleven', '小七', '7仔', '超商', '便利商店', '21plus', '雞胸肉', '統一陽光', '無糖豆漿', '茶葉蛋', '健康志向']],
  [/全家|family\s*mart/i, ['全家', 'familymart', '超商', '便利商店', '夯番薯', '舒肥雞胸', '義美豆漿']],
  [/茶餐廳|港式/i, ['茶餐廳', '港式', '白切雞飯', '鮮茄牛肉通粉', '蒸水蛋']],
  [/麥當勞|mcdonald/i, ['麥當勞', '嫩煎雞腿堡', '四季沙拉', '去皮麥脆雞腿']],
  [/深蹲|蹲|屁股眨眼|腳跟|squat/i, ['深蹲', '屁股眨眼', '舉重鞋', '護膝', 'squat']],
  [/硬舉|直膝|rdl|deadlift/i, ['硬舉', '傳統硬舉', '相撲硬舉', 'rdl', '羅馬尼亞', 'deadlift']],
  [/腿推|蹬腿|leg\s*press/i, ['腿推', '腿部推舉', '腳位']],
  [/分腿蹲|弓步|箭步|split\s*squat|lunge/i, ['保加利亞', '分腿蹲', '弓步蹲']],
  [/臀推|翹臀|臀大肌|hip\s*thrust/i, ['臀推', '臀大肌', '骨盆後傾']],
  [/小腿|提踵|腿屈伸|腿後屈|calf/i, ['小腿', '提踵', '腿屈伸', '腿後屈']],
  [/二頭|彎舉|三頭|下壓|手臂|curl|tricep/i, ['二頭', '彎舉', '三頭', '下壓', '手臂']],
  [/核心|腹肌|健腹輪|捲腹|平板|plank|core|ab/i, ['核心', '腹肌', '健腹輪', '捲腹', '平板支撐']],
  [/刺痛|關節痛|拉傷|受傷|拉親|痛|痠痛|pain|hurt|sore|doms/i, ['刺痛', '關節痛', '痠痛', '拉傷', '安全']],
  [/熱身|暖身|ramping|warm\s*up|warmup/i, ['熱身', '暖身', 'ramp']],
  [/雙重漸進|肌肥大|加重|卡關|沒進步|rir|rpe|hypertrophy/i, ['雙重漸進', '肌肥大', '加重', 'rir']],
  [/護腕|腕帶/i, ['護腕', 'wrist']],
  [/拉力帶/i, ['拉力帶', 'strap']],
  [/腰帶|護腰|belt/i, ['腰帶', '護腰', 'belt']],
];

let _seedCache = null;
let _mdCache = null;

export function normalizeRoleForRag(rawRole) {
  const r = String(rawRole || 'SUPERVISOR_AGENT').trim().toUpperCase();
  if (r === 'NUTRITION_AGENT') return 'DIET_AGENT';
  if (['SUPERVISOR_AGENT', 'TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT'].includes(r)) {
    return r;
  }
  return 'SUPERVISOR_AGENT';
}

export function isAudienceAllowed(annotations, agentRole) {
  if (!agentRole) return true;
  const norm = normalizeRoleForRag(agentRole);
  if (norm === 'SUPERVISOR_AGENT') return true;
  const aud = annotations?.audience;
  if (!Array.isArray(aud) || aud.length === 0) return true;
  return aud.map((a) => String(a).toUpperCase()).includes(norm);
}

export function tokenizeForJaccard(text) {
  const raw = String(text || '').toLowerCase();
  if (!raw.trim()) return new Set();
  const tokens = new Set();
  for (const w of raw.match(/[a-z0-9]{2,}/g) || []) {
    if (!STOPWORDS_EN.has(w)) tokens.add(w);
  }
  for (const run of raw.match(/[\u4e00-\u9fff]{2,}/g) || []) {
    if (run.length <= 4 && !STOPWORDS_CJK.has(run)) {
      tokens.add(run);
    }
    for (let i = 0; i < run.length - 1; i += 1) {
      const bg = run.slice(i, i + 2);
      if (!STOPWORDS_CJK.has(bg)) tokens.add(bg);
    }
  }
  return tokens;
}

export function expandRagQueryTokens(query) {
  const base = tokenizeForJaccard(query);
  const qLow = String(query || '').toLowerCase();
  for (const [pat, synonyms] of SYNONYM_EXPANSION) {
    if (pat.test(qLow)) {
      for (const syn of synonyms) {
        for (const tk of tokenizeForJaccard(syn)) base.add(tk);
        if (syn.length >= 2) base.add(syn.toLowerCase());
      }
    }
  }
  return base;
}

export function computeJaccardSimilarity(qTokens, dTokens) {
  if (!qTokens?.size || !dTokens?.size) return 0;
  let inter = 0;
  for (const tk of qTokens) {
    if (dTokens.has(tk)) inter += 1;
  }
  if (inter === 0) return 0;
  const union = qTokens.size + dTokens.size - inter;
  return union > 0 ? inter / union : 0;
}

function inferMdAnnotations(filename, mtimeIso) {
  const low = String(filename || '').toLowerCase();
  if (low.includes('04_flexible_diet_and_recovery')) {
    return { audience: ['DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'], priority: 0.92, lastModified: mtimeIso };
  }
  if (low.includes('03_biomechanics_and_compensations')) {
    return { audience: ['TRAINING_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'], priority: 0.90, lastModified: mtimeIso };
  }
  if (low.includes('01_frame_and_gear_guide')) {
    return { audience: ['TRAINING_AGENT', 'SUPERVISOR_AGENT'], priority: 0.90, lastModified: mtimeIso };
  }
  return { audience: ['TRAINING_AGENT', 'SUPERVISOR_AGENT'], priority: 0.84, lastModified: mtimeIso };
}

export function loadRagSeed() {
  if (_seedCache) return _seedCache;
  const seedPath = path.join(RAG_DIR, 'rag_seed.json');
  const raw = fs.readFileSync(seedPath, 'utf-8');
  const parsed = JSON.parse(raw);
  const mtimeIso = fs.statSync(seedPath).mtime.toISOString().replace(/\.\d{3}Z$/, 'Z');
  _seedCache = (Array.isArray(parsed) ? parsed : []).map((item) => {
    const it = { ...item };
    it.uri = it.uri || `kb://sports-science/seed/${it.id}`;
    it.annotations = {
      audience: ['TRAINING_AGENT', 'SUPERVISOR_AGENT'],
      priority: 0.85,
      lastModified: mtimeIso,
      ...(it.annotations || {}),
    };
    const blob = [it.topic || '', it.title || '', (it.keywords || []).join(' '), it.recommendation || ''].join(' ');
    const tks = tokenizeForJaccard(blob);
    for (const kw of it.keywords || []) {
      const k = String(kw).trim().toLowerCase();
      if (k.length >= 2) tks.add(k);
    }
    it._tokens = tks;
    return it;
  });
  return _seedCache;
}

export function loadRagMarkdownSections() {
  if (_mdCache) return _mdCache;
  const files = fs.readdirSync(RAG_DIR).filter((fn) => fn.endsWith('.md')).sort();
  const sections = [];
  for (const fn of files) {
    const fpath = path.join(RAG_DIR, fn);
    const raw = fs.readFileSync(fpath, 'utf-8');
    const mtimeIso = fs.statSync(fpath).mtime.toISOString().replace(/\.\d{3}Z$/, 'Z');
    const ann = inferMdAnnotations(fn, mtimeIso);
    let curTitle = fn;
    let curBuf = [];
    const fileSecs = [];
    const fileRefs = [];
    let inRefs = false;
    for (const line of raw.split(/\r?\n/)) {
      if (line.startsWith('## ') || line.startsWith('### ')) {
        if (curBuf.length > 0) {
          const body = curBuf.join(' ').replace(/\s+/g, ' ').trim();
          if (inRefs) fileRefs.push(body);
          else if (body.length > 20) fileSecs.push({ file: fn, title: curTitle, body });
        }
        curTitle = line.replace(/^#+\s*/, '').trim();
        inRefs = curTitle.includes('參考來源') || curTitle.includes('Verified Sources');
        curBuf = [];
      } else {
        const cleanL = line.replace(/^[-*]\s*/, '').replace(/\*\*/g, '').trim();
        if (cleanL && !cleanL.startsWith('# ') && !cleanL.startsWith('>') && cleanL !== '---') {
          curBuf.push(cleanL);
        }
      }
    }
    if (curBuf.length > 0) {
      const body = curBuf.join(' ').replace(/\s+/g, ' ').trim();
      if (inRefs) fileRefs.push(body);
      else if (body.length > 20) fileSecs.push({ file: fn, title: curTitle, body });
    }
    const refSummary = fileRefs.length > 0 ? fileRefs.join(' | ').slice(0, 260) : fn;
    fileSecs.forEach((sec, idx) => {
      sections.push({
        ...sec,
        citation: refSummary,
        uri: `kb://sports-science/guides/${fn}#section-${idx + 1}`,
        annotations: { ...ann },
        _tokens: tokenizeForJaccard(`${sec.title} ${sec.body}`),
      });
    });
  }
  _mdCache = sections;
  return _mdCache;
}

export function retrieveRagWithDiagnostics(
  query,
  {
    topK = 3,
    userId = '',
    userMemories = [],
    scopeFilter = 'both',
    agentRole = 'SUPERVISOR_AGENT',
    simulateBrokenBackend = false,
  } = {}
) {
  const warnings = [];
  const sourcesQueried = [];
  const qTokens = expandRagQueryTokens(query);
  const isolatedMems = Array.isArray(userMemories) ? userMemories : [];
  const memKeys = new Set(isolatedMems.map((m) => String(m?.mem_key || '').toLowerCase()).filter(Boolean));

  if (simulateBrokenBackend) {
    try {
      throw new Error('Simulated Broken External KB offline (503)');
    } catch (err) {
      sourcesQueried.push({ name: 'broken-external-kb', status: 'degraded' });
      warnings.push({
        code: 'BACKEND_DEGRADED',
        source: 'broken-external-kb',
        message: `部分外部知識來源暫時無法連線（${err.message}），系統已自動降級並繼續查詢其餘可用資料庫。`,
      });
    }
  }

  const candidates = [];
  if (scopeFilter !== 'user') {
    try {
      const seedItems = loadRagSeed();
      sourcesQueried.push({ name: 'sports-science-seed-kb', status: 'ok' });
      for (const item of seedItems) {
        const ann = item.annotations || {};
        if (!isAudienceAllowed(ann, agentRole)) continue;
        const jaccard = computeJaccardSimilarity(qTokens, item._tokens);
        if (jaccard <= 0) continue; // Strict zero-overlap gate
        const priority = Number(ann.priority || 0.85);
        const trigHit = (item.memory_triggers || []).some((t) => memKeys.has(String(t).toLowerCase()));
        const memBonus = trigHit ? 0.08 : 0;
        const finalScore = Number((jaccard * priority + memBonus).toFixed(6));
        const matched = [...qTokens].filter((t) => item._tokens.has(t)).sort().slice(0, 6);
        const { _tokens, ...cleanItem } = item;
        candidates.push({
          finalScore,
          priority,
          doc: {
            ...cleanItem,
            scope: 'global',
            readOnly: true,
            sourceServer: 'sports-science-seed-kb',
            scoring: {
              jaccard: Number(jaccard.toFixed(4)),
              priorityWeight: priority,
              memoryBonus: memBonus,
              finalScore,
              matchedTokens: matched,
            },
          },
        });
      }
    } catch (err) {
      sourcesQueried.push({ name: 'sports-science-seed-kb', status: 'degraded' });
      warnings.push({
        code: 'BACKEND_DEGRADED',
        source: 'sports-science-seed-kb',
        message: `核心運動科學知識庫讀取異常（${err.message}），已自動切換查詢指南文件庫。`,
      });
    }

    try {
      const mdSections = loadRagMarkdownSections();
      sourcesQueried.push({ name: 'biomechanics-md-kb', status: 'ok' });
      let bestMd = null;
      for (const sec of mdSections) {
        const ann = sec.annotations || {};
        if (!isAudienceAllowed(ann, agentRole)) continue;
        const jaccard = computeJaccardSimilarity(qTokens, sec._tokens);
        if (jaccard <= 0) continue;
        const priority = Number(ann.priority || 0.84);
        const finalScore = Number((jaccard * priority).toFixed(6));
        if (!bestMd || finalScore > bestMd.finalScore) {
          bestMd = {
            finalScore,
            priority,
            doc: {
              id: `md_${sec.file}`,
              uri: sec.uri,
              scope: 'global',
              readOnly: true,
              sourceServer: 'biomechanics-md-kb',
              topic: '實證動作細節',
              title: sec.title,
              recommendation: sec.body.slice(0, 260),
              source: sec.citation || sec.file,
              annotations: ann,
              scoring: {
                jaccard: Number(jaccard.toFixed(4)),
                priorityWeight: priority,
                memoryBonus: 0,
                finalScore,
                matchedTokens: [...qTokens].filter((t) => sec._tokens.has(t)).sort().slice(0, 6),
              },
            },
          };
        }
      }
      if (bestMd && bestMd.finalScore >= 0.02) {
        candidates.push(bestMd);
      }
    } catch (err) {
      sourcesQueried.push({ name: 'biomechanics-md-kb', status: 'degraded' });
      warnings.push({
        code: 'BACKEND_DEGRADED',
        source: 'biomechanics-md-kb',
        message: `動作生物力學指南庫暫時不可用（${err.message}），已略過該來源。`,
      });
    }
  }

  candidates.sort((a, b) => (b.finalScore - a.finalScore) || (b.priority - a.priority));
  const lim = Math.max(1, Number(topK || 3));
  const results = candidates.slice(0, lim).map((c) => c.doc);

  if (userId && (scopeFilter === 'user' || scopeFilter === 'both')) {
    for (const m of isolatedMems) {
      const mTokens = tokenizeForJaccard(`${m?.mem_key || ''} ${m?.content || ''}`);
      if (qTokens.size > 0 && computeJaccardSimilarity(qTokens, mTokens) <= 0) continue;
      results.push({
        id: `usr_${m?.mem_key || 'mem'}`,
        uri: `memory://user/${userId}/${m?.mem_key || 'mem'}`,
        scope: 'user',
        userId,
        readOnly: false,
        sourceServer: 'user-episodic-memory-db',
        topic: `個人專屬記憶 (${m?.category || ''})`,
        title: m?.mem_key || 'user_memory',
        recommendation: m?.content || '',
        source: `episodic_memory[user_id=${userId}]`,
        annotations: {
          audience: ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
          priority: 1.0,
          lastModified: String(m?.updated_at || ''),
        },
      });
      if (results.length >= lim + 2) break;
    }
  }

  return {
    results: results.slice(0, lim + 2),
    warnings,
    sourcesQueried,
    scoringFormula: 'jaccard_x_priority',
  };
}

export function listMcpResources(userId = '', agentRole = 'SUPERVISOR_AGENT', userMemories = []) {
  const resources = [];
  try {
    for (const item of loadRagSeed()) {
      if (!isAudienceAllowed(item.annotations, agentRole)) continue;
      resources.push({
        uri: item.uri,
        name: item.title || item.id,
        description: `${item.topic || ''} — ${item.source || ''}`,
        mimeType: 'application/json',
        annotations: item.annotations,
      });
    }
  } catch {
    // ignore seed error
  }

  try {
    const files = fs.readdirSync(RAG_DIR).filter((fn) => fn.endsWith('.md')).sort();
    for (const fn of files) {
      const mtimeIso = fs.statSync(path.join(RAG_DIR, fn)).mtime.toISOString().replace(/\.\d{3}Z$/, 'Z');
      const ann = inferMdAnnotations(fn, mtimeIso);
      if (!isAudienceAllowed(ann, agentRole)) continue;
      resources.push({
        uri: `kb://sports-science/guides/${fn}`,
        name: fn.replace('.md', '').replace(/_/g, ' '),
        description: `Reply 實證運動科學指南：${fn}`,
        mimeType: 'text/markdown',
        annotations: ann,
      });
    }
  } catch {
    // ignore md listing error
  }

  if (userId && Array.isArray(userMemories)) {
    for (const m of userMemories) {
      resources.push({
        uri: `memory://user/${userId}/${m.mem_key}`,
        name: `User Memory: ${m.mem_key}`,
        description: String(m.content || '').slice(0, 100),
        mimeType: 'application/json',
        annotations: {
          audience: ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
          priority: 1.0,
          lastModified: String(m.updated_at || ''),
        },
      });
    }
  }

  resources.sort((a, b) => Number(b.annotations?.priority || 0.5) - Number(a.annotations?.priority || 0.5));
  return resources;
}

export function readMcpResource(uri, userId = '', agentRole = 'SUPERVISOR_AGENT', userMemories = []) {
  const targetUri = String(uri || '').trim();
  if (!targetUri) {
    const err = new Error('Missing resource URI');
    err.rpcCode = -32602;
    throw err;
  }

  if (targetUri.startsWith('kb://sports-science/seed/')) {
    const docId = targetUri.slice('kb://sports-science/seed/'.length);
    const hit = loadRagSeed().find((item) => item.id === docId || item.uri === targetUri);
    if (!hit) {
      const err = new Error(`Resource not found: ${targetUri}`);
      err.rpcCode = -32601;
      throw err;
    }
    if (!isAudienceAllowed(hit.annotations, agentRole)) {
      const err = new Error(`FORBIDDEN_SCOPE: role '${normalizeRoleForRag(agentRole)}' cannot read '${targetUri}'`);
      err.rpcCode = -32003;
      throw err;
    }
    const { _tokens, ...cleanDoc } = hit;
    return {
      uri: hit.uri,
      mimeType: 'application/json',
      text: JSON.stringify(cleanDoc, null, 2),
      annotations: hit.annotations,
      provenance: { sourceServer: 'sports-science-seed-kb', citation: hit.source || '' },
    };
  }

  if (targetUri.startsWith('kb://sports-science/guides/')) {
    const fn = targetUri.slice('kb://sports-science/guides/'.length).split('#')[0];
    if (!fn || fn.includes('/') || fn.includes('\\') || fn.includes('..') || !fn.endsWith('.md')) {
      const err = new Error(`Invalid guide resource URI: ${targetUri}`);
      err.rpcCode = -32602;
      throw err;
    }
    const fpath = path.join(RAG_DIR, fn);
    if (!fs.existsSync(fpath)) {
      const err = new Error(`Guide resource not found: ${targetUri}`);
      err.rpcCode = -32601;
      throw err;
    }
    const mtimeIso = fs.statSync(fpath).mtime.toISOString().replace(/\.\d{3}Z$/, 'Z');
    const ann = inferMdAnnotations(fn, mtimeIso);
    if (!isAudienceAllowed(ann, agentRole)) {
      const err = new Error(`FORBIDDEN_SCOPE: role '${normalizeRoleForRag(agentRole)}' cannot read '${targetUri}'`);
      err.rpcCode = -32003;
      throw err;
    }
    return {
      uri: targetUri,
      mimeType: 'text/markdown',
      text: fs.readFileSync(fpath, 'utf-8'),
      annotations: ann,
      provenance: { sourceServer: 'biomechanics-md-kb', file: fn },
    };
  }

  if (targetUri.startsWith('memory://user/')) {
    const rest = targetUri.slice('memory://user/'.length);
    const slashIdx = rest.indexOf('/');
    if (slashIdx <= 0 || slashIdx === rest.length - 1) {
      const err = new Error(`Invalid user memory URI: ${targetUri}`);
      err.rpcCode = -32602;
      throw err;
    }
    const ownerUid = rest.slice(0, slashIdx);
    const memKey = rest.slice(slashIdx + 1);
    if (!userId || ownerUid !== userId) {
      const err = new Error(`FORBIDDEN_SCOPE: Cross-user memory resource read denied (${ownerUid})`);
      err.rpcCode = -32003;
      throw err;
    }
    const mem = (Array.isArray(userMemories) ? userMemories : []).find((m) => m.mem_key === memKey);
    if (!mem) {
      const err = new Error(`User memory resource not found: ${targetUri}`);
      err.rpcCode = -32601;
      throw err;
    }
    return {
      uri: targetUri,
      mimeType: 'application/json',
      text: JSON.stringify(mem, null, 2),
      annotations: {
        audience: ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
        priority: 1.0,
        lastModified: String(mem.updated_at || ''),
      },
      provenance: { sourceServer: 'user-episodic-memory-db', userId },
    };
  }

  const err = new Error(`Unsupported resource URI scheme: ${targetUri}`);
  err.rpcCode = -32601;
  throw err;
}
