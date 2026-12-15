import {
  buildCoachSystemPrompt,
  formatGeminiHistory,
  normalizeLang,
  openCloudStreamWithFallback,
  readJsonBody,
  resolvePersona,
  setCors,
} from '../../_lib/gemini.js';
import {
  appendChatTurn,
  buildDeterministicCoachReply,
  enforceUserIsolation,
  evaluateServerCoachOrchestration,
  getStatelessRecentTurns,
  getStoreLists,
  recordTelemetry,
} from '../../_lib/isolation.js';

function writeSse(res, eventName, payload) {
  res.write(`event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`);
}

export default async function handler(req, res) {
  setCors(res, req);
  if (req.method === 'OPTIONS') {
    return res.status(204).end();
  }
  if (req.method !== 'POST') {
    return res.status(405).json({ success: false, error: 'Method not allowed' });
  }

  const data = await readJsonBody(req);
  const iso = enforceUserIsolation(req, data.userId || '');
  if (iso.error) {
    return res.status(iso.status).json({ success: false, error: iso.error });
  }
  const userId = iso.userId;

  const traceId = String(data.traceId || `tr_${Date.now().toString(36)}`);
  const msg = String(data.message || '').trim();
  if (!msg) {
    return res.status(400).json({ success: false, error: 'Empty message' });
  }

  const autoLang = normalizeLang(data.outputLang) === 'en' ? 'en' : 'zh';
  const gender = String(data.gender || 'female').toLowerCase() === 'female' ? 'female' : 'male';
  const coachPersonaReq = String(data.coachPersona || data.coachName || '').trim();
  const { langKey, coachName } = resolvePersona(autoLang, gender, coachPersonaReq);

  const statelessHistory = getStatelessRecentTurns(userId, 4);
  appendChatTurn(userId, 'user', msg, data.agentRole || 'SUPERVISOR_AGENT');
  const orch = evaluateServerCoachOrchestration(userId, msg, data.agentRole || 'SUPERVISOR_AGENT');
  const lists = getStoreLists(userId);
  const isolatedContext = {
    ...(data.context || {}),
    longTermMemories: lists.episodicMemory.map((m) => m.content),
  };

  res.statusCode = 200;
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-store');
  res.setHeader('X-Accel-Buffering', 'no');

  writeSse(res, 'status', {
    traceId,
    state: 'SINGLE_THINKING',
    text: langKey === 'en' ? 'Understanding command...' : '理解指令中...',
  });

  const ragTitles = orch.ragTitles || [];
  const ragUris = orch.ragUris || [];
  const degradationWarnings = [...(orch.degradationWarnings || [])];
  const mcpTelemetry = {
    protocol: 'MCP-JSONRPC-2.0',
    triggeredAgents: orch.semanticIntent.involvedAgents,
    system2Intervened: orch.system2Intervened,
    mcpToolsCalled: orch.mcpToolsCalled,
  };

  const tStart = Date.now();
  if (data.forceLocal || orch.jointFallback) {
    const reply = buildDeterministicCoachReply(langKey, coachName, orch, msg);
    appendChatTurn(userId, 'assistant', reply, coachName);
    recordTelemetry(userId, {
      trace_id: traceId,
      detected_intent: orch.semanticIntent.intent,
      triggered_agents: orch.semanticIntent.involvedAgents,
      system2_intervened: orch.system2Intervened,
      mcp_tools_called: orch.mcpToolsCalled,
      e2e_latency_ms: Date.now() - tStart,
    });
    writeSse(res, 'meta', {
      traceId,
      coachName,
      outputLang: langKey,
      lang: langKey,
      llmBackend: 'deterministic:safety',
      semanticIntent: orch.semanticIntent,
      mcpPrescription: orch.mcpPrescription,
      jointFallback: orch.jointFallback,
      degradationWarnings,
      mcpTelemetry,
      collaborationMeta: { ragTitles, ragUris, degradationWarnings, effectiveLang: langKey, mcpTelemetry },
    });
    writeSse(res, 'delta', { token: reply });
    writeSse(res, 'done', {
      success: true,
      reply,
      fullText: reply,
      traceId,
      coachName,
      outputLang: langKey,
      lang: langKey,
      llmBackend: 'deterministic:safety',
      ragTitles,
      ragUris,
      degradationWarnings,
      semanticIntent: orch.semanticIntent,
      mcpPrescription: orch.mcpPrescription,
      jointFallback: orch.jointFallback,
      mcpTelemetry,
    });
    return res.end();
  }

  try {
    const systemInstruction = buildCoachSystemPrompt(
      langKey,
      coachName,
      isolatedContext,
      data.agentRole || 'SUPERVISOR_AGENT',
      orch.mcpPrescription || data.mcpPrescription || null,
      orch.ragResults || []
    );
    const contents = [
      ...formatGeminiHistory(statelessHistory),
      { role: 'user', parts: [{ text: msg }] },
    ];

    const streamRes = await openCloudStreamWithFallback({
      systemInstruction,
      contents,
      temperature: 0.45,
    });
    if (Array.isArray(streamRes.warnings) && streamRes.warnings.length > 0) {
      degradationWarnings.push(...streamRes.warnings);
    }

    writeSse(res, 'meta', {
      traceId,
      coachName,
      outputLang: langKey,
      lang: langKey,
      llmBackend: streamRes.llmBackend,
      semanticIntent: orch.semanticIntent,
      mcpPrescription: orch.mcpPrescription,
      jointFallback: orch.jointFallback,
      degradationWarnings,
      mcpTelemetry,
      collaborationMeta: { ragTitles, ragUris, degradationWarnings, llmBackend: streamRes.llmBackend, effectiveLang: langKey, mcpTelemetry },
    });

    if (!streamRes.upstream) {
      const fallbackReply = buildDeterministicCoachReply(langKey, coachName, orch, msg);
      appendChatTurn(userId, 'assistant', fallbackReply, coachName);
      writeSse(res, 'delta', { token: fallbackReply });
      writeSse(res, 'done', {
        success: true,
        reply: fallbackReply,
        fullText: fallbackReply,
        traceId,
        coachName,
        outputLang: langKey,
        lang: langKey,
        llmBackend: streamRes.llmBackend,
        ragTitles,
        ragUris,
        degradationWarnings,
        semanticIntent: orch.semanticIntent,
        mcpPrescription: orch.mcpPrescription,
        jointFallback: orch.jointFallback,
        mcpTelemetry,
      });
      return res.end();
    }

    const reader = streamRes.upstream.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let fullReply = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr || jsonStr === '[DONE]') continue;
        try {
          const parsed = JSON.parse(jsonStr);
          let token = '';
          if (streamRes.kind === 'openai_sse') {
            token = String(parsed?.choices?.[0]?.delta?.content || '');
          } else {
            const parts = parsed?.candidates?.[0]?.content?.parts || [];
            token = parts.map((p) => p.text || '').join('');
          }
          if (token) {
            fullReply += token;
            writeSse(res, 'delta', { token });
          }
        } catch {
          // ignore partial SSE JSON
        }
      }
    }

    const finalReply = fullReply.trim() || buildDeterministicCoachReply(langKey, coachName, orch, msg);
    if (!fullReply.trim()) {
      writeSse(res, 'delta', { token: finalReply });
    }
    appendChatTurn(userId, 'assistant', finalReply, coachName);
    recordTelemetry(userId, {
      trace_id: traceId,
      detected_intent: orch.semanticIntent.intent,
      triggered_agents: orch.semanticIntent.involvedAgents,
      system2_intervened: orch.system2Intervened,
      mcp_tools_called: orch.mcpToolsCalled,
      e2e_latency_ms: Date.now() - tStart,
    });
    writeSse(res, 'done', {
      success: true,
      reply: finalReply,
      fullText: finalReply,
      traceId,
      coachName,
      outputLang: langKey,
      lang: langKey,
      llmBackend: streamRes.llmBackend,
      ragTitles,
      ragUris,
      degradationWarnings,
      semanticIntent: orch.semanticIntent,
      mcpPrescription: orch.mcpPrescription,
      jointFallback: orch.jointFallback,
      mcpTelemetry,
      model: streamRes.model,
    });
    return res.end();
  } catch {
    const fallbackReply = buildDeterministicCoachReply(langKey, coachName, orch, msg);
    appendChatTurn(userId, 'assistant', fallbackReply, coachName);
    writeSse(res, 'delta', { token: fallbackReply });
    writeSse(res, 'done', {
      success: true,
      reply: fallbackReply,
      fullText: fallbackReply,
      traceId,
      coachName,
      outputLang: langKey,
      lang: langKey,
      llmBackend: 'deterministic:fallback',
      ragTitles,
      ragUris,
      degradationWarnings,
      semanticIntent: orch.semanticIntent,
      mcpPrescription: orch.mcpPrescription,
      jointFallback: orch.jointFallback,
      mcpTelemetry,
    });
    return res.end();
  }
}
