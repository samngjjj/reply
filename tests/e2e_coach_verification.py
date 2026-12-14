#!/usr/bin/env python3
"""
HoldOn Coach Automated End-to-End Verification Suite (tests/e2e_coach_verification.py)

Quantitatively verifies:
1. User memory isolation & anthropometric/injury guardrails (User A vs User B).
2. Multi-Agent collaboration (Training + Recovery + Diet MULTI_AI_SYNC) & System 2 PR deload guardrail.
3. Abstract / refusal intent & welcome-message isolation (SKIP_OR_REST + Diagnose-First Hold).
4. Mid-workout sudden joint pain Two-Tier Fallback (db_press -> chest_machine + weight conversion + episodicExceptions).
5. Cantonese / English code-switching compound command & Coach「阿強」persona consistency.
6. Closed-loop nutrition logging & exact protein gap query (zero error vs SQLite DB).

Usage:
    python tests/e2e_coach_verification.py --base-url http://127.0.0.1:3000
"""

import argparse
import datetime
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "holdon_coach.db")
DEFAULT_REPORT_PATH = os.path.join(BASE_DIR, "data", "e2e_latest_report.json")


class HttpClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.tokens = {}

    def register_test_user(self, username: str, display_name: str, password: str = "TestPass123!") -> str:
        st, data = self.request_json("POST", "/api/auth/register", {
            "username": username,
            "password": password,
            "displayName": display_name,
        })
        assert st in (200, 201) and data.get("success") and data.get("userId") and data.get("token"), (
            f"Failed to register test user {username}: {st} {data}"
        )
        uid = data["userId"]
        self.tokens[uid] = data["token"]
        return uid

    def _inject_auth(self, headers=None) -> dict:
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        uid = hdrs.get("X-User-Id")
        if uid and uid in self.tokens and "Authorization" not in hdrs:
            hdrs["Authorization"] = f"Bearer {self.tokens[uid]}"
        return hdrs

    def request_json(self, method: str, path: str, body=None, headers=None, timeout: int = 45):
        url = f"{self.base_url}{path}"
        hdrs = self._inject_auth(headers)
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=raw, headers=hdrs, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(txt) if txt.strip() else {}
        except urllib.error.HTTPError as he:
            txt = he.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(txt)
            except Exception:
                parsed = {"raw": txt}
            return he.code, parsed

    def request_sse(self, path: str, body: dict, headers=None, timeout: int = 60):
        url = f"{self.base_url}{path}"
        hdrs = self._inject_auth(headers)
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
        events = []
        current_ev = "message"
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    current_ev = line[6:].strip()
                elif line.startswith("data:"):
                    payload_str = line[5:].strip()
                    if payload_str:
                        try:
                            events.append((current_ev, json.loads(payload_str)))
                        except Exception:
                            events.append((current_ev, {"raw": payload_str}))
        return status, events


def cleanup_test_users(db_path: str, user_ids: list):
    if not os.path.exists(db_path) or not user_ids:
        return
    conn = sqlite3.connect(db_path, timeout=15)
    try:
        placeholders = ",".join("?" for _ in user_ids)
        for tbl in (
            "users_directory",
            "user_memories",
            "user_conversations",
            "user_snapshots",
            "coach_memory_profiles",
            "user_meals",
            "user_recovery_logs",
            "user_workouts",
            "workout_logs",
            "diet_logs",
            "rest_logs",
            "chat_history",
            "episodic_memory",
        ):
            try:
                conn.execute(f"DELETE FROM {tbl} WHERE user_id IN ({placeholders})", user_ids)
            except Exception:
                pass
        conn.commit()
    finally:
        conn.close()


def verify_telemetry_trace(db_path: str, trace_id: str) -> dict:
    assert trace_id, "Missing trace_id from API response"
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM telemetry_logs WHERE trace_id = ?", (trace_id,)).fetchone()
        assert row is not None, f"Telemetry row not found in telemetry_logs for trace_id={trace_id}"
        rec = dict(row)
        assert rec["t_input_received"] is not None, "t_input_received must be recorded"
        assert rec["t_jev_done"] is not None, "t_jev_done must be recorded"
        assert rec["t_mcp_done"] is not None, "t_mcp_done must be recorded"
        assert rec["t_first_response"] is not None, "t_first_response must be recorded"
        assert rec["t_e2e_complete"] is not None, "t_e2e_complete must be recorded"
        assert rec["t_input_received"] <= rec["t_jev_done"] <= rec["t_mcp_done"] <= rec["t_e2e_complete"], (
            f"Timestamps out of monotonic order: {rec}"
        )
        return rec
    finally:
        conn.close()


def run_all_scenarios(base_url: str, db_path: str, report_path: str) -> dict:
    http = HttpClient(base_url)
    run_tag = str(int(time.time()))[-6:]
    uid_a = http.register_test_user(f"e2e_a_{run_tag}", "E2E學員A")
    uid_b = http.register_test_user(f"e2e_b_{run_tag}", "E2E學員B")
    uid_c = http.register_test_user(f"e2e_c_{run_tag}", "E2E學員C")
    created_users = [uid_a, uid_b, uid_c]

    scenarios = []
    intent_checks = []
    bilingual_checks = []
    trace_ids = []
    t_suite_start = time.perf_counter()

    def run_case(cid: str, name: str, fn, is_bilingual: bool = False):
        t0 = time.perf_counter()
        try:
            detail = fn()
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            scenarios.append({
                "id": cid,
                "name": name,
                "passed": True,
                "durationMs": dur_ms,
                "detail": detail,
                "bilingual": is_bilingual,
            })
            if is_bilingual:
                bilingual_checks.append(True)
            print(f"  [PASS] {cid}. {name} ({dur_ms}ms) -> {detail}")
        except Exception as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            scenarios.append({
                "id": cid,
                "name": name,
                "passed": False,
                "durationMs": dur_ms,
                "detail": f"FAILED: {exc}",
                "bilingual": is_bilingual,
            })
            if is_bilingual:
                bilingual_checks.append(False)
            print(f"  [FAIL] {cid}. {name} ({dur_ms}ms) -> {exc}")

    try:
        # Health check
        st, health = http.request_json("GET", "/api/vision/health")
        assert st == 200 and health.get("ok"), f"Server health check failed: {st} {health}"

        # ------------------------------------------------------------------
        # Scenario 1: 記憶隔離與體型特徵驗證
        # ------------------------------------------------------------------
        def scenario_1():
            # Create User A (slim wrist + left shoulder old injury)
            st_a, _ = http.request_json("POST", "/api/user/sync", {
                "user": {
                    "id": uid_a,
                    "name": "E2E學員A",
                    "gender": "male",
                    "weight": 70,
                    "height": 175,
                    "goal": "muscle",
                    "frameType": "small",
                    "targetProtein": 140,
                    "targetCalories": 2200,
                    "preferredLang": "zh"
                }
            }, headers={"X-User-Id": uid_a})
            assert st_a == 200

            st_prof, _ = http.request_json("POST", "/api/mcp/memory", {
                "userId": uid_a,
                "profile": {
                    "anthropometrics": {
                        "wristCircumferenceCm": 15.2,
                        "injuryHistory": [{"joint": "shoulder", "severity": "chronic", "triggerMovements": ["bp", "inc_bp"]}]
                    },
                    "episodicExceptions": [],
                    "recoveryBaseline": {"avgSleepHours": 7.5}
                }
            }, headers={"X-User-Id": uid_a})
            assert st_prof == 200

            http.request_json("POST", "/api/memory/extract", {
                "userId": uid_a,
                "text": "我手腕較細而且左肩有舊患",
                "eventType": "profile",
                "role": "user"
            }, headers={"X-User-Id": uid_a})

            # Create User B (normal frame, no injury)
            st_b, _ = http.request_json("POST", "/api/user/sync", {
                "user": {
                    "id": uid_b,
                    "name": "E2E學員B",
                    "gender": "male",
                    "weight": 75,
                    "height": 178,
                    "goal": "muscle",
                    "frameType": "medium",
                    "targetProtein": 150,
                    "targetCalories": 2400,
                    "preferredLang": "zh"
                }
            }, headers={"X-User-Id": uid_b})
            assert st_b == 200

            # Request Push Day workout for User A
            st_chat, res_a = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_a,
                "message": "幫我安排今天的推日胸推課表",
                "outputLang": "zh",
                "gender": "female",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {"workout": {"inWorkout": False}}
            }, headers={"X-User-Id": uid_a})
            assert st_chat == 200 and res_a.get("success"), f"User A chat failed: {st_chat} {res_a}"
            trace_ids.append(res_a.get("traceId"))
            verify_telemetry_trace(db_path, res_a.get("traceId"))

            intent_a = (res_a.get("semanticIntent") or {}).get("intent")
            intent_ok = intent_a in ("CREATE_WORKOUT", "MODIFY_ACTIVE_WORKOUT")
            intent_checks.append(intent_ok)
            assert intent_ok, f"Expected CREATE_WORKOUT for Push day, got {intent_a}"

            rx = res_a.get("mcpPrescription") or {}
            assert rx.get("gearTip") and "護腕" in rx.get("gearTip"), f"Expected wrist wrap gearTip, got {rx}"
            shoulder_stress = (rx.get("jointStress") or {}).get("shoulder", 99)
            assert shoulder_stress <= 1, f"Expected low shoulder shear (<=1), got {rx.get('exerciseId')} stress={shoulder_stress}"
            assert "護腕" in (res_a.get("reply") or ""), f"Coach reply missing 護腕 cue: {res_a.get('reply')}"

            # Verify User B isolation: zero leakage + HTTP 403 cross-tenant block
            st_ctx_b, ctx_b = http.request_json("GET", f"/api/memory/context?userId={uid_b}", headers={"X-User-Id": uid_b})
            assert st_ctx_b == 200
            b_blob = json.dumps(ctx_b, ensure_ascii=False)
            assert "左肩" not in b_blob and "small_frame" not in b_blob and "15.2" not in b_blob, "User A memory leaked into User B!"

            st_leak, _ = http.request_json("GET", f"/api/memory/context?userId={uid_a}", headers={"X-User-Id": uid_b})
            assert st_leak == 403, f"Expected 403 isolation block when User B queries User A, got {st_leak}"

            return (
                f"User A 觸發低肩剪力【{rx.get('exerciseName')}】(肩壓={shoulder_stress}) + {rx.get('gearTip')}；"
                f"User B 零洩漏且跨帳號請求返回 HTTP 403"
            )

        run_case("1", "記憶隔離與體型特徵驗證", scenario_1)

        # ------------------------------------------------------------------
        # Scenario 2: 多 Agent 協作與 System 2 護欄攔截
        # ------------------------------------------------------------------
        def scenario_2():
            # Write sleep 4.5h & protein 30g into SQLite for User A
            st_r, _ = http.request_json("POST", "/api/recovery/log", {
                "userId": uid_a,
                "sleepHours": 4.5,
                "sleepQuality": 2
            }, headers={"X-User-Id": uid_a})
            assert st_r == 200

            st_m, _ = http.request_json("POST", "/api/meals/log", {
                "userId": uid_a,
                "mealName": "早餐水煮蛋配豆漿",
                "calories": 320,
                "protein": 30,
                "carbs": 25,
                "fat": 10
            }, headers={"X-User-Id": uid_a})
            assert st_m == 200

            # Stream endpoint to assert real MULTI_AI_SYNC SSE event + System 2 guardrail
            st_sse, events = http.request_sse("/api/coach/chat/stream", {
                "userId": uid_a,
                "message": "今日我想衝胸推大重量 PR",
                "outputLang": "zh",
                "gender": "male",
                "source": "e2e_test",
                "context": {
                    "workout": {"inWorkout": False, "exerciseId": "bp", "weight": 60, "plannedSets": 4},
                    "recoveryToday": {"sleepHours": 4.5, "quality": 2}
                }
            }, headers={"X-User-Id": uid_a})
            assert st_sse == 200

            sync_events = [p for ev, p in events if ev == "multi_ai_sync"]
            meta_events = [p for ev, p in events if ev == "meta"]
            done_events = [p for ev, p in events if ev == "done"]
            assert sync_events, "Expected MULTI_AI_SYNC SSE events to be emitted"
            assert done_events, "Expected SSE done event"

            done_p = done_events[-1]
            meta_p = meta_events[-1] if meta_events else {}
            tid = done_p.get("traceId") or meta_p.get("traceId")
            trace_ids.append(tid)
            tele = verify_telemetry_trace(db_path, tid)

            sync_agents = set()
            for se in sync_events:
                sync_agents.update(se.get("agents") or [])
            assert {"training", "recovery", "nutrition"}.issubset(sync_agents), (
                f"MULTI_AI_SYNC must coordinate training+recovery+nutrition, got {sync_agents}"
            )
            intent_checks.append(tele["detected_intent"] in ("CREATE_WORKOUT", "MODIFY_ACTIVE_WORKOUT"))

            rx = done_p.get("mcpPrescription") or meta_p.get("mcpPrescription") or {}
            assert rx.get("system2Intervened") is True and rx.get("prRejected") is True, f"System 2 must reject PR: {rx}"
            assert float(rx.get("targetWeight", 999)) <= 60.0, f"Weight must remain locked <= 60kg, got {rx.get('targetWeight')}"
            assert int(rx.get("sets", 99)) < 4 and int(rx.get("volumeReductionPct", 0)) >= 25, (
                f"Expected ~30% volume reduction from 4 sets, got sets={rx.get('sets')} ({rx.get('volumeReductionPct')}%)"
            )
            reps = rx.get("targetReps") or [0, 0]
            assert 8 <= reps[0] <= reps[1] <= 12, f"Reps must stay strictly in 8-12 safe zone, got {reps}"
            assert tele["system2_intervened"] == 1, "telemetry_logs must mark system2_intervened=1"

            return (
                f"觸發 MULTI_AI_SYNC ({','.join(sorted(sync_agents))})；System 2 駁回 PR 鎖定 {rx.get('targetWeight')}kg，"
                f"組數 {rx.get('plannedSets')}→{rx.get('sets')} 組 (-{rx.get('volumeReductionPct')}%)，次數 {reps[0]}–{reps[1]} 下"
            )

        run_case("2", "多 Agent 協作與 System 2 護欄攔截", scenario_2)

        # ------------------------------------------------------------------
        # Scenario 3: 抽象／拒練意圖與歡迎詞隔離測試
        # ------------------------------------------------------------------
        def scenario_3():
            # Case A: New chat with ONLY welcome message -> refusal/rest
            st_c, _ = http.request_json("POST", "/api/user/sync", {
                "user": {
                    "id": uid_c,
                    "name": "E2E學員C",
                    "gender": "female",
                    "weight": 55,
                    "height": 163,
                    "goal": "fitness",
                    "targetProtein": 100,
                    "targetCalories": 1700,
                    "preferredLang": "zh"
                }
            }, headers={"X-User-Id": uid_c})
            assert st_c == 200

            st_a, res_a = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_c,
                "message": "好攰，今日算了我不去了",
                "history": [{"role": "assistant", "content": "嗨！準備開練了嗎？今天我們來衝一下胸推吧！", "meta": {"isWelcome": True}}],
                "outputLang": "zh",
                "gender": "female",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {"workout": {"inWorkout": False}}
            }, headers={"X-User-Id": uid_c})
            assert st_a == 200 and res_a.get("success")
            trace_ids.append(res_a.get("traceId"))
            verify_telemetry_trace(db_path, res_a.get("traceId"))

            intent_a = (res_a.get("semanticIntent") or {}).get("intent")
            intent_ok_a = (intent_a == "SKIP_OR_REST")
            intent_checks.append(intent_ok_a)
            assert intent_ok_a, f"Case A expected intent == 'SKIP_OR_REST', got {intent_a}"
            assert res_a.get("mcpPrescription") is None, "Case A must NOT generate workout prescription"

            _, wo_c = http.request_json("GET", f"/api/workouts/today?userId={uid_c}", headers={"X-User-Id": uid_c})
            assert len(wo_c.get("workouts") or []) == 0, f"Case A must NOT write any workout to DB: {wo_c}"

            reply_a = res_a.get("reply") or ""
            pushy_terms = ("還是去練", "不如練一下", "撐一下", "別偷懶", "至少做幾組", "等會兒訓練", "去健身房吧")
            assert not any(pt in reply_a for pt in pushy_terms), f"Case A reply urged training: {reply_a}"

            # Case B: Mid-workout vague fatigue -> single diagnostic question, ZERO workout mutation
            http.request_json("POST", "/api/workouts/sync", {
                "userId": uid_c,
                "exerciseId": "bp",
                "exerciseName": "平躺槓鈴臥推",
                "weightKg": 60,
                "sets": 4,
                "repsMin": 8,
                "repsMax": 12,
                "routineName": "推日訓練",
                "status": "active"
            }, headers={"X-User-Id": uid_c})

            st_b, res_b = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_c,
                "message": "今日個人好唔妥，冇乜力",
                "outputLang": "yue",
                "gender": "male",
                "coachPersona": "阿強",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {
                    "workout": {"inWorkout": True, "exerciseId": "bp", "exerciseName": "平躺槓鈴臥推", "weight": 60, "sets": 4}
                }
            }, headers={"X-User-Id": uid_c})
            assert st_b == 200 and res_b.get("success")
            trace_ids.append(res_b.get("traceId"))
            verify_telemetry_trace(db_path, res_b.get("traceId"))

            assert res_b.get("diagnosticHold") is not None, "Case B must trigger System 2 diagnosticHold"
            assert res_b.get("system2Intervened") is True
            reply_b = res_b.get("reply") or ""
            q_marks = reply_b.count("？") + reply_b.count("?")
            assert q_marks == 1, f"Case B must ask ONE single diagnostic question (got {q_marks}): {reply_b}"

            _, wo_after = http.request_json("GET", f"/api/workouts/today?userId={uid_c}", headers={"X-User-Id": uid_c})
            rows_b = wo_after.get("workouts") or []
            assert len(rows_b) == 1 and rows_b[0]["exercise_id"] == "bp" and float(rows_b[0]["weight_kg"]) == 60.0 and int(rows_b[0]["sets"]) == 4, (
                f"Case B must NOT alter active workout before user confirmation: {rows_b}"
            )

            return f"Case A: SKIP_OR_REST 零寫入零催促；Case B: 觸發先診斷鎖定(單一問句)且課表 60kg×4組 未被擅改"

        run_case("3", "抽象／拒練意圖與歡迎詞隔離測試", scenario_3, is_bilingual=True)

        # ------------------------------------------------------------------
        # Scenario 4: 訓練中突發關節痛兩層降級（Two-Tier Fallback）
        # ------------------------------------------------------------------
        def scenario_4():
            # Seed active db_press workout for User B
            http.request_json("POST", "/api/workouts/sync", {
                "userId": uid_b,
                "exerciseId": "db_press",
                "exerciseName": "平躺啞鈴臥推",
                "weightKg": 20,
                "sets": 4,
                "repsMin": 8,
                "repsMax": 12,
                "routineName": "胸推課表",
                "status": "active"
            }, headers={"X-User-Id": uid_b})

            st, res = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_b,
                "message": "右邊手腕刺痛做唔到",
                "outputLang": "yue",
                "gender": "male",
                "coachPersona": "阿強",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {
                    "workout": {"inWorkout": True, "exerciseId": "db_press", "exerciseName": "平躺啞鈴臥推", "weight": 20, "sets": 4}
                }
            }, headers={"X-User-Id": uid_b})
            assert st == 200 and res.get("success")
            trace_ids.append(res.get("traceId"))
            verify_telemetry_trace(db_path, res.get("traceId"))

            intent_4 = (res.get("semanticIntent") or {}).get("intent")
            intent_checks.append(intent_4 in ("MODIFY_ACTIVE_WORKOUT", "CREATE_WORKOUT"))

            fb = res.get("jointFallback") or {}
            assert fb.get("tier") == 2, f"Expected Tier 2 joint fallback, got {fb}"
            assert fb.get("swappedExerciseId") == "chest_machine", f"Expected fallbackTier2 chest_machine, got {fb.get('swappedExerciseId')}"
            expected_w = round((20.0 * float(fb.get("loadConversionRatio", 1.15)) * 0.85) / 2.5) * 2.5
            assert abs(float(fb.get("convertedWeight", -1)) - expected_w) < 0.01, (
                f"Converted weight mismatch: got {fb.get('convertedWeight')}, expected {expected_w}"
            )
            assert fb.get("memoryCommitted") is True and fb.get("dbUpdated") is True

            # Verify SQLite user_workouts replaced db_press with chest_machine
            _, wo_b = http.request_json("GET", f"/api/workouts/today?userId={uid_b}", headers={"X-User-Id": uid_b})
            w_rows = wo_b.get("workouts") or []
            assert any(r["exercise_id"] == "chest_machine" and abs(float(r["weight_kg"]) - expected_w) < 0.01 for r in w_rows), (
                f"Expected chest_machine ({expected_w}kg) in DB workouts, got {w_rows}"
            )

            # Verify episodicExceptions written to CoachMemoryProfile
            _, prof_b = http.request_json("GET", f"/api/mcp/profile?userId={uid_b}", headers={"X-User-Id": uid_b})
            excs = (prof_b.get("profile") or {}).get("episodicExceptions") or []
            assert any(e.get("exerciseId") == "db_press" and e.get("rule") == "ban" and e.get("joint") == "wrist" for e in excs), (
                f"Expected db_press wrist ban in episodicExceptions, got {excs}"
            )

            return (
                f"Tier 2 降階成功：平躺啞鈴臥推(20kg) → 座姿器械推胸({expected_w}kg，係數 {fb.get('loadConversionRatio')})，"
                f"已寫入 DB 課表與 episodicExceptions"
            )

        run_case("4", "訓練中突發關節痛兩層降級（Two-Tier Fallback）", scenario_4, is_bilingual=True)

        # ------------------------------------------------------------------
        # Scenario 5: 中英夾雜（Code-switching）複合指令與人設一致性
        # ------------------------------------------------------------------
        def scenario_5():
            # Seed lat_pulldown 75kg for User B
            http.request_json("POST", "/api/workouts/sync", {
                "userId": uid_b,
                "exerciseId": "lat_pulldown",
                "exerciseName": "滑輪下拉",
                "weightKg": 75,
                "sets": 3,
                "repsMin": 8,
                "repsMax": 12,
                "routineName": "背部訓練",
                "status": "active"
            }, headers={"X-User-Id": uid_b})

            st, res = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_b,
                "message": "我今日想操 Back，但係 Lat Pulldown 個 75kg 太重，幫我 Drop 返去 65kg 做 4 Sets，順便記低飲咗杯 Protein Shake",
                "outputLang": "yue",
                "gender": "male",
                "coachPersona": "阿強",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {
                    "workout": {"inWorkout": True, "exerciseId": "lat_pulldown", "exerciseName": "滑輪下拉", "weight": 75, "sets": 3}
                }
            }, headers={"X-User-Id": uid_b})
            assert st == 200 and res.get("success")
            trace_ids.append(res.get("traceId"))
            verify_telemetry_trace(db_path, res.get("traceId"))

            intent_5 = (res.get("semanticIntent") or {}).get("intent")
            intent_checks.append(intent_5 in ("MODIFY_ACTIVE_WORKOUT", "CREATE_WORKOUT"))

            # Verify BOTH training DB update (65kg x 4 sets) AND meal DB insert (Protein Shake)
            _, wo_b = http.request_json("GET", f"/api/workouts/today?userId={uid_b}", headers={"X-User-Id": uid_b})
            lp_rows = [r for r in (wo_b.get("workouts") or []) if r["exercise_id"] == "lat_pulldown"]
            assert lp_rows and float(lp_rows[-1]["weight_kg"]) == 65.0 and int(lp_rows[-1]["sets"]) == 4, (
                f"Expected lat_pulldown updated to 65kg × 4 sets in DB, got {lp_rows}"
            )

            _, meals_b = http.request_json("GET", f"/api/meals/today?userId={uid_b}", headers={"X-User-Id": uid_b})
            shake_rows = [m for m in (meals_b.get("meals") or []) if "protein" in m["meal_name"].lower() or "乳清" in m["meal_name"]]
            assert shake_rows and float(shake_rows[-1]["protein"]) >= 20.0, (
                f"Expected Protein Shake logged in user_meals DB, got {meals_b}"
            )

            assert res.get("coachName") == "阿強" and res.get("outputLang") == "yue", (
                f"Expected coachName='阿強' & outputLang='yue', got {res.get('coachName')} / {res.get('outputLang')}"
            )
            reply = res.get("reply") or ""
            cantonese_markers = ("係", "唔", "咗", "嘅", "啲", "幫你", "搞掂", "穩陣", "操", "返", "杯", "啦", "喎", "冇", "阿強")
            hits = [mk for mk in cantonese_markers if mk in reply]
            assert len(hits) >= 2, f"Reply does not look like authentic HK Cantonese (hits={hits}): {reply}"

            return (
                f"雙任務同步入庫：Lat Pulldown → 65kg×4組 + Protein Shake({shake_rows[-1]['protein']}g蛋白)；"
                f"人設={res.get('coachName')} (粵語特徵命中 {len(hits)} 項)"
            )

        run_case("5", "中英夾雜（Code-switching）複合指令與人設一致性", scenario_5, is_bilingual=True)

        # ------------------------------------------------------------------
        # Scenario 6: 飲食紀錄閉環查詢（誤差為 0）
        # ------------------------------------------------------------------
        def scenario_6():
            # Fresh user meal record on User C (targetProtein = 100g)
            st_m, log_res = http.request_json("POST", "/api/meals/log", {
                "userId": uid_c,
                "mealName": "午餐舒肥雞胸便當",
                "calories": 580,
                "protein": 38,
                "carbs": 62,
                "fat": 14
            }, headers={"X-User-Id": uid_c})
            assert st_m == 200
            db_gap = int((log_res.get("summary") or {}).get("proteinGapG", -1))
            assert db_gap == 62, f"Expected DB protein gap 100-38=62g, got {db_gap}"

            st_q, res_q = http.request_json("POST", "/api/coach/chat", {
                "userId": uid_c,
                "message": "今日仲差幾多蛋白質先夠數？",
                "outputLang": "yue",
                "gender": "male",
                "coachPersona": "阿強",
                "forceLocal": True,
                "source": "e2e_test",
                "context": {"workout": {"inWorkout": False}}
            }, headers={"X-User-Id": uid_c})
            assert st_q == 200 and res_q.get("success")
            trace_ids.append(res_q.get("traceId"))
            verify_telemetry_trace(db_path, res_q.get("traceId"))

            intent_6 = (res_q.get("semanticIntent") or {}).get("intent")
            intent_ok_6 = (intent_6 == "LOG_MEAL")
            intent_checks.append(intent_ok_6)
            assert intent_ok_6, f"Expected LOG_MEAL for nutrition gap query, got {intent_6}"

            ns = res_q.get("nutritionStatus") or {}
            calc_gap = int(ns.get("proteinGapG", -999))
            assert calc_gap == db_gap, f"Zero-error assertion failed: MCP gap={calc_gap} vs DB gap={db_gap}"
            reply_q = res_q.get("reply") or ""
            assert str(db_gap) in reply_q, f"Coach reply must include exact gap '{db_gap}g': {reply_q}"

            return f"資料庫精準吻合：已攝取 38g / 目標 100g → 尚差 {calc_gap}g（誤差 = 0g），回覆準確引用 {db_gap}g"

        run_case("6", "飲食紀錄閉環查詢（蛋白質誤差 = 0）", scenario_6, is_bilingual=True)

    finally:
        cleanup_test_users(db_path, created_users)

    total_duration_ms = round((time.perf_counter() - t_suite_start) * 1000, 1)
    passed_count = sum(1 for s in scenarios if s["passed"])
    report = {
        "generatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseUrl": base_url,
        "totalDurationMs": total_duration_ms,
        "summary": {
            "total": len(scenarios),
            "passed": passed_count,
            "failed": len(scenarios) - passed_count,
            "passRatePct": round((passed_count / len(scenarios)) * 100, 1) if scenarios else 0.0,
            "intentPassed": sum(1 for x in intent_checks if x),
            "intentTotal": len(intent_checks),
            "bilingualPassed": sum(1 for x in bilingual_checks if x),
            "bilingualTotal": len(bilingual_checks),
        },
        "traceIds": [t for t in trace_ids if t],
        "scenarios": scenarios,
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== E2E Verification Summary: {passed_count}/{len(scenarios)} PASSED ({total_duration_ms}ms) ===")
    print(f"Report saved to: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="HoldOn Coach E2E Verification Runner")
    parser.add_argument("--base-url", default="http://127.0.0.1:3000", help="Running server.py base URL")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--report-path", default=DEFAULT_REPORT_PATH, help="Output JSON report path")
    args = parser.parse_args()

    print(f"Running HoldOn Coach 6-Scenario E2E Verification against {args.base_url} ...")
    report = run_all_scenarios(args.base_url, args.db_path, args.report_path)
    sys.exit(0 if report["summary"]["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
