#!/usr/bin/env python3
"""
Week 12 MCP + RAG Architecture & Quantitative Evaluation Suite (tests/eval_week12_mcp_rag.py)

Verifies:
1. Decoupled `stdio` MCP Server (`mcp_stdio_server.py`): `initialize`, `tools/list`, `resources/list`, `resources/read`, `tools/call`.
2. Context-Aware MCP `annotations` (`audience`, `priority`, `lastModified`) & `-32003 FORBIDDEN_SCOPE` isolation.
3. Lexical Jaccard x Priority ranking & strict Zero-Overlap Gate (`similarity == 0` -> 0 hits).
4. Graceful Degradation (`simulateBrokenBackend=True` + failing async task isolation via `asyncio.gather(..., return_exceptions=True)`).
5. Cloud-First -> Local Ollama Quota Fallback circuit breaker (simulated HTTP 429 -> cooldown + local fallback).
6. Quantitative RAG Retrieval Benchmark (Macro Precision, Macro Recall, Macro F1 >= 0.80) -> `data/week12_rag_eval_report.json`.
"""

import asyncio
import json
import os
import subprocess
import sys
import urllib.error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import mcp_protocol  # noqa: E402
import server  # noqa: E402

REPORT_PATH = os.path.join(BASE_DIR, "data", "week12_rag_eval_report.json")


def _stdio_roundtrip(requests: list, user_id: str = "eval_stdio_user") -> list:
    proc = subprocess.Popen(
        [sys.executable, os.path.join(BASE_DIR, "mcp_stdio_server.py"), "--user-id", user_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=BASE_DIR,
    )
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
    out_txt, err_txt = proc.communicate(input=payload, timeout=20)
    assert proc.returncode == 0, f"stdio server exited {proc.returncode}: {err_txt}"
    responses = []
    for line in out_txt.splitlines():
        line = line.strip()
        if line:
            responses.append(json.loads(line))
    return responses


def test_1_stdio_transport():
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"agentRole": "SUPERVISOR_AGENT"}},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {"agentRole": "SUPERVISOR_AGENT"}},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "kb://sports-science/seed/gear_wrist_wraps", "agentRole": "TRAINING_AGENT"}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"agentRole": "TRAINING_AGENT", "name": "mcp_query_coach_rag", "arguments": {"query": "手腕細臥推折腕", "topK": 3}}},
    ]
    resps = _stdio_roundtrip(reqs)
    assert len(resps) == 5, f"Expected 5 JSON-RPC responses over stdio, got {len(resps)}: {resps}"
    by_id = {r["id"]: r for r in resps}

    init_caps = (by_id[1].get("result") or {}).get("capabilities") or {}
    assert "tools" in init_caps and "resources" in init_caps, f"Missing tools/resources capabilities: {init_caps}"

    tools = (by_id[2].get("result") or {}).get("tools") or []
    assert len(tools) >= 8, f"Expected >= 8 tools, got {len(tools)}"
    for t in tools:
        props = (t.get("inputSchema") or {}).get("properties") or {}
        assert "userId" not in props and "user_id" not in props, f"Tool {t['name']} leaked userId into schema"

    resources = (by_id[3].get("result") or {}).get("resources") or []
    assert len(resources) >= 25, f"Expected >= 25 resources (21 seed + guides), got {len(resources)}"
    for r in resources[:5]:
        ann = r.get("annotations") or {}
        assert ann.get("audience") and ann.get("priority") is not None and ann.get("lastModified"), f"Missing MCP annotations: {r}"

    contents = (by_id[4].get("result") or {}).get("contents") or []
    assert len(contents) == 1 and "護腕" in contents[0].get("text", ""), f"Unexpected resource read payload: {contents}"
    assert (contents[0].get("provenance") or {}).get("sourceServer") == "sports-science-seed-kb"

    rag_sc = (by_id[5].get("result") or {}).get("structuredContent") or {}
    assert rag_sc.get("success") and rag_sc.get("uris"), f"stdio tools/call mcp_query_coach_rag failed: {rag_sc}"
    return f"stdio 5-step JSON-RPC passed ({len(tools)} tools, {len(resources)} resources)"


def test_2_annotations_and_isolation():
    tok_a = server.issue_auth_jwt("user_eval_a", "user")
    auth_a = {"sessionUserId": "user_eval_a", "headers": {"Authorization": f"Bearer {tok_a}"}}

    # DIET_AGENT resource discovery excludes training-only bench press doc
    diet_list = server.MCP_SERVER.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": "a1", "method": "resources/list", "params": {"agentRole": "DIET_AGENT"}},
        auth_ctx=auth_a,
    )
    diet_uris = {r["uri"] for r in (diet_list.get("result") or {}).get("resources") or []}
    assert "kb://sports-science/seed/diet_recovery_flexible" in diet_uris
    assert "kb://sports-science/seed/tech_bench_press" not in diet_uris

    # DIET_AGENT reading training-only doc -> -32003 FORBIDDEN_SCOPE
    denied_role = server.MCP_SERVER.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": "a2", "method": "resources/read", "params": {"agentRole": "DIET_AGENT", "uri": "kb://sports-science/seed/tech_bench_press"}},
        auth_ctx=auth_a,
    )
    assert (denied_role.get("error") or {}).get("code") == mcp_protocol.FORBIDDEN_SCOPE, f"Expected -32003, got {denied_role}"

    # Cross-user memory resource read -> -32003 FORBIDDEN_SCOPE
    denied_user = server.MCP_SERVER.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": "a3", "method": "resources/read", "params": {"agentRole": "SUPERVISOR_AGENT", "uri": "memory://user/user_eval_b/wrist_pain"}},
        auth_ctx=auth_a,
    )
    assert (denied_user.get("error") or {}).get("code") == mcp_protocol.FORBIDDEN_SCOPE, f"Expected -32003 cross-user block, got {denied_user}"
    return "Role audience filtering + cross-user memory:// FORBIDDEN_SCOPE (-32003) verified"


def test_3_jaccard_and_zero_overlap():
    # Even with active user memories & priority=1.0 docs, zero-overlap query MUST return []
    fake_mems = [{"mem_key": "wrist_pain", "content": "手腕痛 護腕 折腕"}]
    neg = server.retrieve_rag_with_diagnostics("今天台北天氣和股價多少", user_memories=fake_mems, top_k=3)
    assert neg["results"] == [], f"Zero-overlap query returned unexpected hits: {neg['results']}"

    neg_en = server.retrieve_rag_with_diagnostics("how is the weather in Taipei today", user_memories=fake_mems, top_k=3)
    assert neg_en["results"] == [], f"English zero-overlap query returned unexpected hits: {neg_en['results']}"

    pos = server.retrieve_rag_with_diagnostics("手腕細臥推折腕點算", user_memories=fake_mems, top_k=3)
    assert len(pos["results"]) >= 1
    top_hit = pos["results"][0]
    sc = top_hit.get("scoring") or {}
    assert sc.get("jaccard", 0) > 0 and sc.get("priorityWeight", 0) > 0 and sc.get("finalScore", 0) > 0
    return f"Zero-overlap gate returned 0 hits; positive hit={top_hit['id']} (jaccard={sc['jaccard']}, final={sc['finalScore']})"


def test_4_graceful_degradation():
    tok = server.issue_auth_jwt("eval_deg_user", "user")
    auth_ctx = {"sessionUserId": "eval_deg_user", "headers": {"Authorization": f"Bearer {tok}"}}
    res = server.MCP_SERVER.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "deg1",
            "method": "tools/call",
            "params": {
                "agentRole": "TRAINING_AGENT",
                "name": "mcp_query_coach_rag",
                "arguments": {"query": "練背手先酸握不住點算", "topK": 3, "simulateBrokenBackend": True},
            },
        },
        auth_ctx=auth_ctx,
    )
    sc = (res.get("result") or {}).get("structuredContent") or {}
    assert sc.get("success") and len(sc.get("results") or []) >= 1, f"Healthy results lost during degradation: {sc}"
    warns = sc.get("warnings") or []
    assert any(w.get("source") == "broken-external-kb" for w in warns), f"Missing broken-external-kb warning: {warns}"

    # Verify AsyncMCPClient orchestration survives a failing backend tool via asyncio.gather(..., return_exceptions=True)
    orig_call_tool = mcp_protocol.AsyncMCPClient.call_tool

    async def flaky_call_tool(self, tool_name, arguments, agent_role):
        if tool_name == "mcp_get_holistic_readiness":
            raise RuntimeError("Simulated Broken Recovery Sensor offline")
        return await orig_call_tool(self, tool_name, arguments, agent_role)

    mcp_protocol.AsyncMCPClient.call_tool = flaky_call_tool
    try:
        orch = asyncio.run(
            mcp_protocol.orchestrate_with_mcp_async(
                server.MCP_SERVER,
                user_id="eval_deg_user",
                user_message="今日想練背但係唔夠瞓",
                agent_role="SUPERVISOR_AGENT",
                runtime_context={},
                headers={"Authorization": f"Bearer {tok}"},
                semantic_intent={"intent": "CREATE_WORKOUT", "confidence": 0.9, "requires_prescription": True},
            )
        )
    finally:
        mcp_protocol.AsyncMCPClient.call_tool = orig_call_tool

    assert orch.get("mcpPrescription"), "Training prescription should still succeed when recovery sensor fails"
    assert any(w.get("source") == "readiness" for w in (orch.get("degradationWarnings") or [])), (
        f"Missing isolated tool degradation warning: {orch.get('degradationWarnings')}"
    )
    return "Broken backend & async tool failure isolated; healthy results + transparent warnings preserved"


def test_5_cloud_quota_fallback():
    prev_gem = os.environ.get("GEMINI_API_KEY")
    orig_call_cloud = server.call_cloud_llm_chat
    with server._CLOUD_COOLDOWN_LOCK:
        prev_cooldown = dict(server._CLOUD_QUOTA_COOLDOWN)
        server._CLOUD_QUOTA_COOLDOWN.clear()

    def quota_429(provider, messages, **kwargs):
        raise urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/test",
            code=429,
            msg="Too Many Requests (Quota Exceeded)",
            hdrs={},
            fp=None,
        )

    os.environ["GEMINI_API_KEY"] = "dummy-quota-test-key"
    server.call_cloud_llm_chat = quota_429
    try:
        out = server.chat_with_cloud_or_local(
            [{"role": "user", "content": "Say ok in 1 word."}],
            server.PREFERRED_ROUTER_MODELS,
            max_tokens=16,
            temperature=0.0,
            timeout=30.0,
        )
        assert out.get("provider") == "local:ollama", f"Expected local:ollama fallback, got {out}"
        assert server._is_provider_cooling_down("gemini"), "Expected gemini provider to enter quota cooldown"
        assert any(w.get("code") == "CLOUD_QUOTA_FALLBACK" for w in (out.get("warnings") or [])), (
            f"Missing CLOUD_QUOTA_FALLBACK warning: {out}"
        )
        return f"HTTP 429 triggered cooldown + automatic fallback to {out.get('provider')} ({out.get('model')})"
    finally:
        server.call_cloud_llm_chat = orig_call_cloud
        if prev_gem is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = prev_gem
        with server._CLOUD_COOLDOWN_LOCK:
            server._CLOUD_QUOTA_COOLDOWN.clear()
            server._CLOUD_QUOTA_COOLDOWN.update(prev_cooldown)


def test_6_rag_precision_recall_f1():
    benchmark = [
        {"query": "手腕好細做臥推成日折腕痛", "expected": {"gear_wrist_wraps", "tech_bench_press"}},
        {"query": "練背做划船前臂手先酸握不住槓鈴", "expected": {"gear_lifting_straps", "tech_rows_cable_barbell"}},
        {"query": "上斜啞鈴臥推椅背幾度練上胸最好", "expected": {"tech_incline_chest_fly"}},
        {"query": "側平舉肩胛平面 30 度同面拉外旋", "expected": {"tech_lateral_raise_face_pull"}},
        {"query": "傳統硬舉點樣 pull the slack out 避免圓背", "expected": {"tech_deadlift_slack"}},
        {"query": "羅馬尼亞硬舉 RDL 練腿後膕繩肌", "expected": {"tech_rdl_hamstring"}},
        {"query": "深蹲腳跟離地屁股眨眼要唔要穿舉重鞋護膝", "expected": {"tech_squat_mechanics"}},
        {"query": "保加利亞分腿蹲直立練腿定前傾練臀", "expected": {"tech_bulgarian_split_squat"}},
        {"query": "雙重漸進加重卡關 RIR 組間休息", "expected": {"hypertrophy_double_progression"}},
        {"query": "尋晚只睡 5 個鐘唔夠瞓加上麥當勞外食爆卡蛋白質點補", "expected": {"diet_recovery_flexible"}},
        {"query": "今天台北天氣和股價多少", "expected": set()},
        {"query": "how is the weather in Taipei today", "expected": set()},
    ]

    per_query = []
    prec_sum = 0.0
    rec_sum = 0.0
    f1_sum = 0.0

    for item in benchmark:
        q = item["query"]
        exp = item["expected"]
        diag = server.retrieve_rag_with_diagnostics(q, top_k=2, scope_filter="global")
        # Evaluate seed IDs cleanly (markdown hits are supplementary)
        ret_seed_ids = [r["id"] for r in diag["results"] if not str(r.get("id", "")).startswith("md_")]
        ret_set = set(ret_seed_ids)

        if not exp and not ret_set:
            p = r = f1 = 1.0
        elif not exp or not ret_set:
            p = r = f1 = 0.0
        else:
            tp = len(exp & ret_set)
            p = tp / len(ret_set)
            r = tp / len(exp)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        prec_sum += p
        rec_sum += r
        f1_sum += f1
        per_query.append({
            "query": q,
            "expected": sorted(exp),
            "retrieved": ret_seed_ids,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        })

    n = len(benchmark)
    macro_p = round(prec_sum / n, 4)
    macro_r = round(rec_sum / n, 4)
    macro_f1 = round(f1_sum / n, 4)

    report = {
        "queriesEvaluated": n,
        "macroPrecision": macro_p,
        "macroRecall": macro_r,
        "macroF1": macro_f1,
        "perQuery": per_query,
    }
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    assert macro_f1 >= 0.80, f"Macro F1 {macro_f1} below 0.80 threshold: {per_query}"
    return f"Macro Precision={macro_p}, Macro Recall={macro_r}, Macro F1={macro_f1} (n={n})"


def main():
    tests = [
        ("1. Decoupled stdio MCP Transport", test_1_stdio_transport),
        ("2. MCP Annotations & FORBIDDEN_SCOPE (-32003)", test_2_annotations_and_isolation),
        ("3. Jaccard x Priority & Zero-Overlap Gate", test_3_jaccard_and_zero_overlap),
        ("4. Graceful Degradation & Exception Isolation", test_4_graceful_degradation),
        ("5. Cloud-First -> Local Ollama Quota Fallback", test_5_cloud_quota_fallback),
        ("6. RAG Quantitative Evaluation (P/R/F1)", test_6_rag_precision_recall_f1),
    ]
    failed = 0
    for name, fn in tests:
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {exc}")
    if failed:
        sys.exit(1)
    print("\nAll 6 Week 12 MCP + RAG checks passed!")


if __name__ == "__main__":
    main()
