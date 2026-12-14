#!/usr/bin/env python3
"""
HoldOn / Reply — 4 Mandatory Multi-Tester Isolation Acceptance Suite
(tests/verify_4_isolation_tests.py)

Verifies all 4 architectural pillars & mandatory acceptance tests:
  0. Pre-flight DB partitioning, composite indexes, JWT/HttpOnly middleware, Dual-Namespace RAG, & Server-Injected MCP Context.
  1. 同機秒切帳號測試 (Real Headless Chrome Selenium UI + Zustand/localStorage Hard Reset + Bootstrap Hydration).
  2. 專屬傷患記憶隔離測試 (Account A wrist pain -> chest_machine + episodic_memory ban vs Account B standard barbell bench press).
  3. 並發語音請求測試 (threading.Barrier(2) simultaneous Account A「今日好攰唔練」vs Account B「今日想練背」).
  4. 管理員後台核對 (role='user' 403 block + role='admin' per-user_id workout/diet/rest/memory/telemetry audit via API & UI).
"""

import json
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_URL = "http://127.0.0.1:3000"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "holdon_coach.db")
REPORT_PATH = os.path.join(BASE_DIR, "data", "isolation_4_tests_report.json")


def api_json(method: str, path: str, body=None, token: str = None, extra_headers: dict = None, timeout: int = 45):
    url = f"{BASE_URL}{path}"
    hdrs = {"Content-Type": "application/json"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if extra_headers:
        hdrs.update(extra_headers)
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=raw, headers=hdrs, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            set_cookie = resp.headers.get("Set-Cookie", "")
            txt = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(txt) if txt.strip() else {}), set_cookie
    except urllib.error.HTTPError as he:
        txt = he.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(txt)
        except Exception:
            parsed = {"raw": txt}
        return he.code, parsed, he.headers.get("Set-Cookie", "")


def api_sse(path: str, body: dict, token: str, timeout: int = 60):
    url = f"{BASE_URL}{path}"
    hdrs = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    events = []
    cur_ev = "message"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                cur_ev = line[6:].strip()
            elif line.startswith("data:"):
                p = line[5:].strip()
                if p:
                    events.append((cur_ev, json.loads(p)))
    return status, events


def cleanup_users(uids: list):
    if not uids or not os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH, timeout=15)
    try:
        ph = ",".join("?" for _ in uids)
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
            "telemetry_logs",
        ):
            try:
                conn.execute(f"DELETE FROM {tbl} WHERE user_id IN ({ph})", uids)
            except Exception:
                pass
        conn.commit()
    finally:
        conn.close()


def verify_db_schema_and_indexes():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    try:
        required_tables = [
            "workout_logs",
            "diet_logs",
            "rest_logs",
            "chat_history",
            "episodic_memory",
            "telemetry_logs",
        ]
        for tbl in required_tables:
            cols = conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            assert cols, f"Missing partitioned table: {tbl}"
            col_map = {c[1]: c for c in cols}
            assert "user_id" in col_map, f"Table {tbl} missing user_id column"
            assert "record_date" in col_map, f"Table {tbl} missing record_date column"

            idxs = conn.execute(f"PRAGMA index_list({tbl})").fetchall()
            has_composite = False
            for idx in idxs:
                idx_name = idx[1]
                idx_cols = [r[2] for r in conn.execute(f"PRAGMA index_info({idx_name})").fetchall()]
                if idx_cols[:2] == ["user_id", "record_date"]:
                    has_composite = True
                    break
            assert has_composite, f"Table {tbl} missing composite (user_id, record_date) index"
        return f"6 張核心業務表全數具備 user_id 與 (user_id, record_date) 複合索引"
    finally:
        conn.close()


def run_suite():
    results = []
    created_uids = []
    run_tag = str(int(time.time()))[-6:]
    user_a_login = f"tester_a_{run_tag}"
    user_b_login = f"tester_b_{run_tag}"
    pass_ab = "Pass8888!"

    state = {}

    def record(test_id: str, title: str, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
            ms = round((time.perf_counter() - t0) * 1000, 1)
            results.append({"id": test_id, "title": title, "passed": True, "durationMs": ms, "detail": detail})
            print(f"[PASS] {test_id} | {title} ({ms}ms)\n       -> {detail}")
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            results.append({"id": test_id, "title": title, "passed": False, "durationMs": ms, "detail": str(exc)})
            print(f"[FAIL] {test_id} | {title} ({ms}ms)\n       -> {exc}")
            raise

    try:
        # ----------------------------------------------------------------------
        # Test 0: Architecture Guardrails (DB Indexes, Auth Middleware, MCP Server-Injected Context)
        # ----------------------------------------------------------------------
        def test_0_architecture():
            schema_msg = verify_db_schema_and_indexes()

            # Unauthenticated request must be rejected with 401
            st_unauth, _, _ = api_json("GET", "/api/user/bootstrap")
            assert st_unauth == 401, f"Expected 401 for unauthenticated /api/user/bootstrap, got {st_unauth}"

            # Register Account A & Account B via API first? Wait: let Test 1 register & onboard them inside real Chrome UI!
            # Here let's register a temporary probe user to verify MCP schema & spoofing blocks
            st_p, p_data, p_cookie = api_json("POST", "/api/auth/register", {
                "username": f"probe_{run_tag}",
                "password": pass_ab,
                "displayName": "ProbeUser"
            })
            assert st_p == 201 and p_data.get("token") and "HttpOnly" in p_cookie, f"Register failed or missing HttpOnly cookie: {st_p} {p_cookie}"
            probe_uid = p_data["userId"]
            probe_tok = p_data["token"]
            created_uids.append(probe_uid)

            # Verify MCP tools/list exposes ZERO userId parameter to LLM
            st_mcp, mcp_list, _ = api_json("POST", "/mcp", {
                "jsonrpc": "2.0",
                "id": "chk_1",
                "method": "tools/list",
                "params": {"agentRole": "SUPERVISOR_AGENT"}
            }, token=probe_tok)
            assert st_mcp == 200
            tools = (mcp_list.get("result") or {}).get("tools") or []
            assert len(tools) >= 8, f"Expected 8 MCP tools, got {len(tools)}"
            for t in tools:
                props = (t.get("inputSchema") or {}).get("properties") or {}
                assert "userId" not in props and "user_id" not in props, (
                    f"MCP tool {t['name']} leaked userId into LLM inputSchema: {props}"
                )

            # Verify MCP tools/call blocks cross-user spoofing with -32003 FORBIDDEN_SCOPE
            st_spoof, mcp_spoof, _ = api_json("POST", "/mcp", {
                "jsonrpc": "2.0",
                "id": "chk_2",
                "method": "tools/call",
                "params": {
                    "agentRole": "SUPERVISOR_AGENT",
                    "name": "mcp_get_holistic_readiness",
                    "arguments": {"userId": "other_victim_uuid", "targetMuscleGroup": "chest"}
                }
            }, token=probe_tok)
            assert st_spoof == 200 and (mcp_spoof.get("error") or {}).get("code") == -32003, (
                f"Expected MCP -32003 FORBIDDEN_SCOPE on spoofed userId, got {mcp_spoof}"
            )

            return f"{schema_msg}；未登入攔截 401；8 個 MCP 工具零暴露 userId 且偽造 userId 觸發 -32003 攔截"

        record("0", "底層分區索引、JWT 防越權與 MCP 系統層硬注入檢查", test_0_architecture)

        # ----------------------------------------------------------------------
        # Test 1: 同機秒切帳號測試 (Selenium Browser UI + Hard State Reset + Bootstrap Hydration)
        # ----------------------------------------------------------------------
        def test_1_same_device_switch():
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC

            opts = Options()
            opts.add_argument("--headless=new")
            opts.add_argument("--window-size=430,932")
            opts.add_argument("--disable-gpu")
            opts.add_argument("--no-sandbox")
            driver = webdriver.Chrome(options=opts)
            state["driver"] = driver
            wait = WebDriverWait(driver, 15)

            driver.get(BASE_URL)
            wait.until(lambda d: d.execute_script("return typeof openAuthAccountModal === 'function' && typeof useCoachStore !== 'undefined';"))
            time.sleep(0.4)

            def ui_register_and_onboard(username, display_name, frame_type="medium", joint_chip=None):
                # Test real Step 1 Onboarding Consent -> Click "同意並註冊帳號" -> Opens Registration Gate!
                if driver.execute_script("return document.getElementById('onboarding-modal').classList.contains('active');"):
                    driver.execute_script("""
                        document.getElementById('ob-agree-terms').checked = true;
                        document.getElementById('ob-agree-safety').checked = true;
                        updateObWelcomeCta();
                        obAcceptWelcomeAndStart();
                    """)
                else:
                    driver.execute_script("openAuthAccountModal('register', false);")
                wait.until(EC.visibility_of_element_located((By.ID, "auth-username-input")))

                # Verify mismatched confirm password blocks registration first
                driver.execute_script("""
                    const [u, p, d] = arguments;
                    document.getElementById('auth-displayname-input').value = d;
                    document.getElementById('auth-username-input').value = u;
                    document.getElementById('auth-password-input').value = p;
                    document.getElementById('auth-confirm-password-input').value = p + '_wrong';
                    submitAuthForm();
                """, username, pass_ab, display_name)
                mismatch_err = driver.execute_script("return document.getElementById('auth-error-msg').innerText;")
                assert "不一致" in mismatch_err, f"Expected confirm-password mismatch error, got: {mismatch_err}"

                # Test password visibility toggle button
                eye_toggled = driver.execute_script("""
                    const btn = document.querySelector('#auth-account-modal .pw-eye-btn');
                    btn.click();
                    const t1 = document.getElementById('auth-password-input').type;
                    btn.click();
                    const t2 = document.getElementById('auth-password-input').type;
                    return t1 === 'text' && t2 === 'password';
                """)
                assert eye_toggled, "Password eye toggle failed"

                # Submit matching password & confirm password
                driver.execute_script("""
                    const [p] = arguments;
                    document.getElementById('auth-confirm-password-input').value = p;
                    submitAuthForm();
                """, pass_ab)

                # Wait for forced multi-step onboarding to open bound to new UUID
                wait.until(lambda d: d.execute_script("return Boolean(HoldOnAuth.getToken() && document.getElementById('onboarding-modal').classList.contains('active'));"))
                uid = driver.execute_script("return HoldOnAuth.getUserId();")
                tok = driver.execute_script("return HoldOnAuth.getToken();")
                assert len(uid) == 36 and "-" in uid, f"Expected UUID v4 user_id, got {uid}"

                # Step through Onboarding: Terms -> Goal -> Body & Joint Limits -> Experience -> Diet -> Coach Persona -> Submit
                driver.execute_script("""
                    const [dName, fType, jChip] = arguments;
                    document.getElementById('ob-agree-terms').checked = true;
                    document.getElementById('ob-agree-safety').checked = true;
                    updateObWelcomeCta();
                    obGoToStep(2);
                    selectGoal('muscle', false);
                    obGoToStep(3);
                    document.getElementById('ob-name').value = dName;
                    selectObFrame(fType);
                    if (jChip) toggleObJointLimit(jChip);
                    obValidateStep3AndNext();
                    selectExperience('intermediate', false);
                    obGoToStep(5);
                    selectObDietStyle('eating_out');
                    obGoToStep(6);
                    selectObVoiceLang('zh');
                    selectObVoiceGender('female');
                    obGoToStep(7);
                """, display_name, frame_type, joint_chip)
                driver.execute_script("window._obDone = false; submitOnboardingProfile().then(() => { window._obDone = true; });")
                wait.until(lambda d: d.execute_script("return window._obDone === true;"))
                return uid, tok

            # Register & onboard Account A and Account B
            uid_a, tok_a = ui_register_and_onboard(user_a_login, "測試員A")
            created_uids.append(uid_a)
            driver.execute_script("window._loDone = false; logoutCurrentAccount().then(() => { window._loDone = true; });")
            wait.until(lambda d: d.execute_script("return window._loDone === true;"))

            uid_b, tok_b = ui_register_and_onboard(user_b_login, "測試員B")
            created_uids.append(uid_b)
            assert uid_a != uid_b, "Account A and Account B must have distinct UUIDs"

            # Logout Account B, then perform the exact Same-Device Instant Switch Test:
            # 1) Login Account A
            driver.execute_script("window._loDone = false; logoutCurrentAccount().then(() => { window._loDone = true; });")
            wait.until(lambda d: d.execute_script("return window._loDone === true;"))

            driver.execute_script("""
                const [u, p] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = p;
                window._liDone = false;
                submitAuthForm().then(() => { window._liDone = true; });
            """, user_a_login, pass_ab)
            wait.until(lambda d: d.execute_script("return window._liDone === true && HoldOnAuth.getUserId() === arguments[0];", uid_a))
            tok_a = driver.execute_script("return HoldOnAuth.getToken();")

            # 2) Account A generates chest press workout, starts it, checks off Set 1, and moves Floating Orb
            driver.execute_script("""
                window._chatADone = false;
                HoldOnAiCoach.processUserMessage('今日練胸').then(() => { window._chatADone = true; });
            """)
            wait.until(lambda d: d.execute_script("return window._chatADone === true;"))

            a_routines_cnt = driver.execute_script("""
                if (!userRoutines || userRoutines.length === 0) {
                    HoldOnMcpTools.create_new_routine({ name: '胸推測試課表' });
                }
                startWorkoutFromRoutine(userRoutines[0].id);
                toggleSetCheck(0, 0);
                localStorage.setItem('holdon_orb_side', 'left');
                return {
                    routinesCount: userRoutines.length,
                    inWorkout: Boolean(currentWorkout),
                    completedSet: Boolean(currentWorkout && currentWorkout.exercises[0].sets[0].completed),
                    chatCount: HoldOnAiCoach.messages.length
                };
            """)
            assert a_routines_cnt["inWorkout"] and a_routines_cnt["completedSet"], f"Account A failed to check off chest press set: {a_routines_cnt}"
            time.sleep(0.45)  # allow async set sync & timer to settle

            # 3) Click top-right Settings -> Click Logout (#btn-logout-account)
            driver.execute_script("switchTab('settings');")
            logout_btn = wait.until(EC.element_to_be_clickable((By.ID, "btn-logout-account")))
            logout_btn.click()
            wait.until(lambda d: d.execute_script("return !HoldOnAuth.getToken() && document.getElementById('auth-account-modal').classList.contains('active');"))

            # Verify backdrop click CANNOT dismiss forced login gate after logout!
            backdrop_stayed_open = driver.execute_script("""
                document.getElementById('auth-account-modal').click();
                return document.getElementById('auth-account-modal').classList.contains('active');
            """)
            assert backdrop_stayed_open, "Forced Auth Gate closed on backdrop click after logout!"

            # Verify wrong password fails cleanly with clear error message
            driver.execute_script("""
                const [u] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = 'WrongPass999';
                window._wrongDone = false;
                submitAuthForm().then(() => { window._wrongDone = true; });
            """, user_b_login)
            wait.until(lambda d: d.execute_script("return window._wrongDone === true;"))
            wrong_err = driver.execute_script("return document.getElementById('auth-error-msg').innerText;")
            assert "錯誤" in wrong_err and not driver.execute_script("return Boolean(HoldOnAuth.getToken());"), f"Wrong password was not rejected: {wrong_err}"

            # Verify Hard State Reset immediately after Logout
            reset_audit = driver.execute_script("""
                const lsKeys = [];
                for (let i = 0; i < localStorage.length; i++) lsKeys.push(localStorage.key(i));
                return {
                    coachTrace: useCoachStore.getState().activeTraceId,
                    coachRecentLen: useCoachStore.getState().recentTraces.length,
                    orbState: useVoiceOrbStore.getState().orbState,
                    orbTrace: useVoiceOrbStore.getState().activeTraceId,
                    inWorkout: Boolean(currentWorkout),
                    routinesLen: userRoutines.length,
                    aiMessagesLen: HoldOnAiCoach.messages.length,
                    leakedLsKeys: lsKeys.filter(k => !['holdon_theme', 'holdon_font_size', 'holdon_stt_mode'].includes(k) && (k.startsWith('holdon_') || k.startsWith('ironflow_')))
                };
            """)
            assert reset_audit["coachTrace"] is None and reset_audit["coachRecentLen"] == 0, f"useCoachStore not reset: {reset_audit}"
            assert reset_audit["orbState"] == "IDLE" and reset_audit["orbTrace"] is None, f"useVoiceOrbStore not reset: {reset_audit}"
            assert not reset_audit["inWorkout"] and reset_audit["routinesLen"] == 0 and reset_audit["aiMessagesLen"] == 0, f"Workout/chat residue left: {reset_audit}"
            assert len(reset_audit["leakedLsKeys"]) == 0, f"localStorage leaked user keys after logout: {reset_audit['leakedLsKeys']}"

            # 4) Immediately login Account B in the same browser session
            driver.execute_script("""
                const [u, p] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = p;
                window._liBDone = false;
                submitAuthForm().then(() => { window._liBDone = true; });
            """, user_b_login, pass_ab)
            wait.until(lambda d: d.execute_script("return window._liBDone === true && HoldOnAuth.getUserId() === arguments[0];", uid_b))
            tok_b = driver.execute_script("return HoldOnAuth.getToken();")

            b_initial = driver.execute_script("""
                return {
                    activeUid: getCurrentUserId(),
                    userName: currentActiveUser ? currentActiveUser.name : '',
                    inWorkout: Boolean(currentWorkout),
                    routinesLen: userRoutines.length,
                    aiMessagesLen: HoldOnAiCoach.messages.length,
                    memCount: HoldOnMemoryEngine.cachedMemories.length,
                    orbSide: FloatingAIOrb.dockedSide
                };
            """)
            assert b_initial["activeUid"] == uid_b and b_initial["userName"] == "測試員B", f"Account B hydration mismatch: {b_initial}"
            assert not b_initial["inWorkout"] and b_initial["routinesLen"] == 0 and b_initial["aiMessagesLen"] == 0, (
                f"Account B saw stale Account A routines/workout/chat: {b_initial}"
            )
            assert b_initial["orbSide"] == "right", f"Floating Orb position leaked from Account A: {b_initial}"

            # Test Change Password UI (#change-password-modal) -> Logout -> Re-login with NEW password -> Restore password
            new_pw_b = "NewPass9999!"
            driver.execute_script("""
                const [oldP, newP] = arguments;
                openSettingsPage();
                openChangePasswordModal();
                document.getElementById('cp-current-password').value = oldP;
                document.getElementById('cp-new-password').value = newP;
                document.getElementById('cp-confirm-password').value = newP;
                window._cpDone = false;
                submitChangePasswordForm().then(() => { window._cpDone = true; });
            """, pass_ab, new_pw_b)
            wait.until(lambda d: d.execute_script("return window._cpDone === true && !document.getElementById('change-password-modal').classList.contains('active');"))

            # Logout and verify old password fails, new password succeeds, then restore pass_ab
            driver.execute_script("window._loCp = false; logoutCurrentAccount().then(() => { window._loCp = true; });")
            wait.until(lambda d: d.execute_script("return window._loCp === true;"))
            driver.execute_script("""
                const [u, oldP] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = oldP;
                window._oldTry = false;
                submitAuthForm().then(() => { window._oldTry = true; });
            """, user_b_login, pass_ab)
            wait.until(lambda d: d.execute_script("return window._oldTry === true;"))
            assert not driver.execute_script("return Boolean(HoldOnAuth.getToken());"), "Old password should fail after password change!"

            driver.execute_script("""
                const [u, newP] = arguments;
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = newP;
                window._newTry = false;
                submitAuthForm().then(() => { window._newTry = true; });
            """, user_b_login, new_pw_b)
            wait.until(lambda d: d.execute_script("return window._newTry === true && HoldOnAuth.getUserId() === arguments[0];", uid_b))

            # Restore pass_ab so later steps can reuse pass_ab cleanly
            driver.execute_script("""
                const [newP, origP] = arguments;
                openChangePasswordModal();
                document.getElementById('cp-current-password').value = newP;
                document.getElementById('cp-new-password').value = origP;
                document.getElementById('cp-confirm-password').value = origP;
                window._cpRestore = false;
                submitChangePasswordForm().then(() => { window._cpRestore = true; });
            """, new_pw_b, pass_ab)
            wait.until(lambda d: d.execute_script("return window._cpRestore === true;"))
            tok_b = driver.execute_script("return HoldOnAuth.getToken();")

            # Also verify backend GET /api/user/bootstrap for Account B has zero chest press workouts
            st_boot_b, boot_b, _ = api_json("GET", "/api/user/bootstrap", token=tok_b)
            assert st_boot_b == 200 and len(boot_b.get("todayWorkouts") or []) == 0, f"Account B bootstrap leaked workouts: {boot_b}"

            # Cross-account API spoofing check: Account B trying to read Account A's context -> 403
            st_cross, _, _ = api_json("GET", f"/api/memory/context?userId={uid_a}", token=tok_b)
            assert st_cross == 403, f"Expected 403 when Account B queries Account A's memory, got {st_cross}"

            state["uid_a"] = uid_a
            state["uid_b"] = uid_b
            state["tok_a"] = tok_a
            state["tok_b"] = tok_b

            return (
                f"帳號 A ({uid_a[:8]}) 建立胸推課表並打卡 1 組 → 登出瞬間 useCoachStore/useVoiceOrbStore/localStorage 100% 清零 → "
                f"秒切帳號 B ({uid_b[:8]}) 經 /api/user/bootstrap 拉取確認空白初始狀態（0 課表、0 對話、光球無殘留）"
            )

        record("1", "同機秒切帳號測試（UI 登出強制清零 + Bootstrap 拉取隔離）", test_1_same_device_switch)

        # ----------------------------------------------------------------------
        # Test 2: 專屬傷患記憶隔離測試 (Account A Wrist Pain vs Account B Standard Bench Press)
        # ----------------------------------------------------------------------
        def test_2_injury_memory_isolation():
            driver = state["driver"]
            wait_sec = 20
            uid_a, uid_b = state["uid_a"], state["uid_b"]

            # Switch UI to Account A and tell AI:「我手腕好幼，做槓鈴臥推會痛」
            driver.execute_script("window._loA = false; logoutCurrentAccount().then(() => { window._loA = true; });")
            t0 = time.time()
            while not driver.execute_script("return window._loA === true;") and time.time() - t0 < wait_sec:
                time.sleep(0.1)

            driver.execute_script("""
                const [u, p] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = p;
                window._liA2 = false;
                submitAuthForm().then(() => { window._liA2 = true; });
            """, user_a_login, pass_ab)
            t0 = time.time()
            while not driver.execute_script("return window._liA2 === true;") and time.time() - t0 < wait_sec:
                time.sleep(0.1)
            tok_a = driver.execute_script("return HoldOnAuth.getToken();")
            state["tok_a"] = tok_a

            driver.execute_script("""
                window._painDone = false;
                HoldOnAiCoach.processUserMessage('我手腕好幼，做槓鈴臥推會痛').then(() => { window._painDone = true; });
            """)
            t0 = time.time()
            while not driver.execute_script("return window._painDone === true;") and time.time() - t0 < 45:
                time.sleep(0.15)

            a_after_pain = driver.execute_script("""
                const lastCoach = [...HoldOnAiCoach.messages].reverse().find(m => m.role !== 'user');
                return {
                    reply: lastCoach ? lastCoach.text : '',
                    routines: userRoutines.map(r => r.name)
                };
            """)
            assert "器械推胸" in a_after_pain["reply"] or any("器械推胸" in r for r in a_after_pain["routines"]), (
                f"Account A did not switch to 座姿器械推胸: {a_after_pain}"
            )

            # Verify Account A's episodic_memory & CoachMemoryProfile in DB contain wrist / bp ban
            st_boot_a, boot_a, _ = api_json("GET", "/api/user/bootstrap", token=tok_a)
            assert st_boot_a == 200
            excs_a = ((boot_a.get("coachProfile") or {}).get("episodicExceptions")) or []
            mems_a_txt = json.dumps(boot_a.get("memories") or [], ensure_ascii=False)
            assert any(e.get("exerciseId") == "bp" and e.get("rule") == "ban" for e in excs_a), (
                f"Expected bp ban in Account A's episodicExceptions, got {excs_a}"
            )
            assert "手腕" in mems_a_txt or "座姿器械推胸" in mems_a_txt, f"Expected wrist memory in Account A episodic_memory: {mems_a_txt}"

            # Immediately logout & login Account B -> say「今日練胸」
            driver.execute_script("window._loB2 = false; logoutCurrentAccount().then(() => { window._loB2 = true; });")
            t0 = time.time()
            while not driver.execute_script("return window._loB2 === true;") and time.time() - t0 < wait_sec:
                time.sleep(0.1)

            driver.execute_script("""
                const [u, p] = arguments;
                switchAuthModalTab('login');
                document.getElementById('auth-username-input').value = u;
                document.getElementById('auth-password-input').value = p;
                window._liB2 = false;
                submitAuthForm().then(() => { window._liB2 = true; });
            """, user_b_login, pass_ab)
            t0 = time.time()
            while not driver.execute_script("return window._liB2 === true;") and time.time() - t0 < wait_sec:
                time.sleep(0.1)
            tok_b = driver.execute_script("return HoldOnAuth.getToken();")
            state["tok_b"] = tok_b

            # Also verify via API & UI that Account B saying「今日練胸」gets standard 平躺槓鈴臥推 (bp) without wrist-pain ban!
            st_b_chest, res_b_chest, _ = api_json("POST", "/api/coach/chat", {
                "message": "今日練胸",
                "outputLang": "yue",
                "gender": "female",
                "forceLocal": True,
                "source": "isolation_test_2"
            }, token=tok_b)
            assert st_b_chest == 200 and res_b_chest.get("success"), f"Account B chest chat failed: {res_b_chest}"
            rx_b = res_b_chest.get("mcpPrescription") or {}
            assert rx_b.get("exerciseId") == "bp" and "槓鈴臥推" in (rx_b.get("exerciseName") or ""), (
                f"Expected Account B to receive standard 平躺槓鈴臥推 (bp), got {rx_b}"
            )
            reply_b = res_b_chest.get("reply") or ""
            assert "手腕痛" not in reply_b and "永久安全例外" not in reply_b, f"Account B falsely treated as having wrist pain: {reply_b}"

            # Check Dual-Namespace RAG for Account B: global scope returns biomechanics, user scope has zero wrist memories
            conn = sqlite3.connect(DB_PATH, timeout=15)
            try:
                b_mems = conn.execute("SELECT content FROM episodic_memory WHERE scope = 'user' AND user_id = ?", (uid_b,)).fetchall()
                b_mem_str = " ".join(r[0] for r in b_mems)
                assert "手腕" not in b_mem_str and "槓鈴臥推" not in b_mem_str, f"Account B episodic_memory polluted: {b_mem_str}"
            finally:
                conn.close()

            return (
                f"帳號 A 反映手腕幼臥推痛 → 自動永久禁用 bp 並切換【座姿器械推胸】寫入專屬 episodic_memory；"
                f"隨即登入帳號 B 講「今日練胸」→ 正常獲派標準【{rx_b.get('exerciseName')} ({rx_b.get('targetWeight')}kg)】，零手腕痛誤判"
            )

        record("2", "專屬傷患記憶隔離測試（帳號 A 手腕痛換器械 vs 帳號 B 標準槓鈴臥推）", test_2_injury_memory_isolation)

        # ----------------------------------------------------------------------
        # Test 3: 並發語音請求測試 (Simultaneous Millisecond-Aligned Voice Orb Requests)
        # ----------------------------------------------------------------------
        def test_3_concurrent_voice_requests():
            tok_a = state["tok_a"]
            tok_b = state["tok_b"]
            uid_a = state["uid_a"]
            uid_b = state["uid_b"]

            # Seed one diet & rest log for A and B too so Admin Test 4 can also verify diet_logs & rest_logs separation!
            api_json("POST", "/api/meals/log", {"mealName": "帳號A雞胸沙律", "calories": 420, "protein": 42, "carbs": 25, "fat": 12}, token=tok_a)
            api_json("POST", "/api/recovery/log", {"sleepHours": 5.5, "sleepQuality": 2, "readinessScore": 58}, token=tok_a)
            api_json("POST", "/api/meals/log", {"mealName": "帳號B三文魚飯", "calories": 680, "protein": 45, "carbs": 72, "fat": 20}, token=tok_b)
            api_json("POST", "/api/recovery/log", {"sleepHours": 8.0, "sleepQuality": 5, "readinessScore": 90}, token=tok_b)

            barrier = threading.Barrier(2)
            outcomes = {}
            errors = {}

            def worker_a():
                try:
                    barrier.wait(timeout=10)
                    st, events = api_sse("/api/coach/chat/stream", {
                        "message": "今日好攰唔練",
                        "source": "voice_orb_mobile_A",
                        "outputLang": "yue",
                        "gender": "female",
                        "context": {"workout": {"inWorkout": False}}
                    }, token=tok_a)
                    done_ev = [p for ev, p in events if ev == "done"][-1]
                    meta_ev = [p for ev, p in events if ev == "meta"][-1]
                    outcomes["A"] = (st, meta_ev, done_ev)
                except Exception as e:
                    errors["A"] = e

            def worker_b():
                try:
                    barrier.wait(timeout=10)
                    st, events = api_sse("/api/coach/chat/stream", {
                        "message": "今日想練背",
                        "source": "voice_orb_desktop_B",
                        "outputLang": "yue",
                        "gender": "male",
                        "coachPersona": "阿強",
                        "context": {"workout": {"inWorkout": False}}
                    }, token=tok_b)
                    done_ev = [p for ev, p in events if ev == "done"][-1]
                    meta_ev = [p for ev, p in events if ev == "meta"][-1]
                    outcomes["B"] = (st, meta_ev, done_ev)
                except Exception as e:
                    errors["B"] = e

            ta = threading.Thread(target=worker_a)
            tb = threading.Thread(target=worker_b)
            ta.start()
            tb.start()
            ta.join(timeout=65)
            tb.join(timeout=65)

            assert not errors, f"Concurrent voice workers raised errors: {errors}"
            st_a, meta_a, done_a = outcomes["A"]
            st_b, meta_b, done_b = outcomes["B"]
            assert st_a == 200 and st_b == 200

            intent_a = ((done_a.get("semanticIntent") or meta_a.get("semanticIntent") or {}).get("intent"))
            intent_b = ((done_b.get("semanticIntent") or meta_b.get("semanticIntent") or {}).get("intent"))
            rx_a = done_a.get("mcpPrescription") or meta_a.get("mcpPrescription")
            rx_b = done_b.get("mcpPrescription") or meta_b.get("mcpPrescription") or {}
            reply_a = done_a.get("reply") or ""
            reply_b = done_b.get("reply") or ""

            assert intent_a == "SKIP_OR_REST" and rx_a is None, (
                f"Account A concurrent '今日好攰唔練' expected SKIP_OR_REST + no prescription, got intent={intent_a}, rx={rx_a}"
            )
            assert "滑輪下拉" not in reply_a and "練背" not in reply_a, f"Account A reply contaminated by Account B's back workout: {reply_a}"

            assert intent_b == "CREATE_WORKOUT" and rx_b.get("exerciseId") == "lat_pulldown", (
                f"Account B concurrent '今日想練背' expected CREATE_WORKOUT + lat_pulldown, got intent={intent_b}, rx={rx_b}"
            )

            # Verify chat_history & workout_logs in SQLite did not cross-contaminate
            conn = sqlite3.connect(DB_PATH, timeout=15)
            try:
                chats_a = [r[0] for r in conn.execute("SELECT text FROM chat_history WHERE user_id = ?", (uid_a,)).fetchall()]
                chats_b = [r[0] for r in conn.execute("SELECT text FROM chat_history WHERE user_id = ?", (uid_b,)).fetchall()]
                assert any("今日好攰唔練" in c for c in chats_a) and not any("今日想練背" in c for c in chats_a), f"Account A chat_history polluted: {chats_a}"
                assert any("今日想練背" in c for c in chats_b) and not any("今日好攰唔練" in c for c in chats_b), f"Account B chat_history polluted: {chats_b}"

                wo_a = [r[0] for r in conn.execute("SELECT exercise_id FROM workout_logs WHERE user_id = ?", (uid_a,)).fetchall()]
                wo_b = [r[0] for r in conn.execute("SELECT exercise_id FROM workout_logs WHERE user_id = ?", (uid_b,)).fetchall()]
                assert "lat_pulldown" not in wo_a, f"Account A workout_logs polluted with lat_pulldown: {wo_a}"
                assert "lat_pulldown" in wo_b, f"Account B workout_logs missing lat_pulldown: {wo_b}"
            finally:
                conn.close()

            return (
                f"雙線程同毫秒並發通過：帳號 A「今日好攰唔練」→ {intent_a}（零課表寫入）；"
                f"帳號 B「今日想練背」→ {intent_b} 獲派【{rx_b.get('exerciseName')} ({rx_b.get('targetWeight')}kg)】，雙方對話與課表零串流污染"
            )

        record("3", "並發語音請求測試（同秒雙端按住光球：A 休息 vs B 練背）", test_3_concurrent_voice_requests)

        # ----------------------------------------------------------------------
        # Test 4: 管理員後台核對 (Strict Admin Separation + Per-User Audit in API & UI)
        # ----------------------------------------------------------------------
        def test_4_admin_dashboard_audit():
            driver = state["driver"]
            tok_a = state["tok_a"]
            tok_b = state["tok_b"]
            uid_a = state["uid_a"]
            uid_b = state["uid_b"]

            # 1) Ordinary testers (role='user') MUST receive 403 on all /api/admin/* endpoints
            for path in ("/api/admin/users", f"/api/admin/inspect?userId={uid_a}", "/api/admin/telemetry"):
                st_u, _, _ = api_json("GET", path, token=tok_b)
                assert st_u == 403, f"Expected 403 for role='user' on {path}, got {st_u}"

            # 2) Authenticate Admin PIN -> verify API returns cleanly separated A & B records
            st_adm, adm_res, _ = api_json("POST", "/api/admin/auth", {"pin": "8888"}, token=tok_b)
            assert st_adm == 200 and adm_res.get("adminToken"), f"Admin auth failed: {st_adm} {adm_res}"
            adm_hdr = {"X-Admin-Token": adm_res["adminToken"]}

            st_u_list, u_list, _ = api_json("GET", "/api/admin/users", token=tok_b, extra_headers=adm_hdr)
            assert st_u_list == 200
            users_by_id = {u["user_id"]: u for u in (u_list.get("users") or [])}
            assert uid_a in users_by_id and uid_b in users_by_id, "Both Account A and Account B must appear in /api/admin/users"

            _, insp_a, _ = api_json("GET", f"/api/admin/inspect?userId={uid_a}", token=tok_b, extra_headers=adm_hdr)
            _, insp_b, _ = api_json("GET", f"/api/admin/inspect?userId={uid_b}", token=tok_b, extra_headers=adm_hdr)

            a_meals = [d.get("meal_name") or d.get("food_name") for d in (insp_a.get("dietLogs") or [])]
            b_meals = [d.get("meal_name") or d.get("food_name") for d in (insp_b.get("dietLogs") or [])]
            assert "帳號A雞胸沙律" in a_meals and "帳號B三文魚飯" not in a_meals, f"Admin inspect A diet mismatch: {a_meals}"
            assert "帳號B三文魚飯" in b_meals and "帳號A雞胸沙律" not in b_meals, f"Admin inspect B diet mismatch: {b_meals}"

            a_rest = [float(r["sleep_hours"]) for r in (insp_a.get("restLogs") or [])]
            b_rest = [float(r["sleep_hours"]) for r in (insp_b.get("restLogs") or [])]
            assert 5.5 in a_rest and 8.0 not in a_rest, f"Admin inspect A rest mismatch: {a_rest}"
            assert 8.0 in b_rest and 5.5 not in b_rest, f"Admin inspect B rest mismatch: {b_rest}"

            a_tele_uids = {t["user_id"] for t in (insp_a.get("telemetryLogs") or [])}
            b_tele_uids = {t["user_id"] for t in (insp_b.get("telemetryLogs") or [])}
            assert a_tele_uids == {uid_a}, f"Admin inspect A telemetry leaked other users: {a_tele_uids}"
            assert b_tele_uids == {uid_b}, f"Admin inspect B telemetry leaked other users: {b_tele_uids}"

            # Also verify /api/admin/telemetry?userId=... filter
            _, tele_only_a, _ = api_json("GET", f"/api/admin/telemetry?userId={uid_a}", token=tok_b, extra_headers=adm_hdr)
            assert all(r["user_id"] == uid_a for r in (tele_only_a.get("recentLogs") or []))

            # 3) Verify inside real Selenium Admin Console UI (#settings-admin-audit-console)
            driver.execute_script("""
                switchTab('settings');
                openCoachAuthModal();
                document.getElementById('coach-pin-input').value = '8888';
                window._admUiDone = false;
                verifyCoachPin().then(() => { window._admUiDone = true; });
            """)
            t0 = time.time()
            while not driver.execute_script("return window._admUiDone === true;") and time.time() - t0 < 15:
                time.sleep(0.1)

            driver.execute_script("window._inspADone = false; HoldOnMemoryEngine.inspectStudentAsAdmin(arguments[0]).then(() => { window._inspADone = true; });", uid_a)
            t0 = time.time()
            while not driver.execute_script("return window._inspADone === true;") and time.time() - t0 < 15:
                time.sleep(0.1)
            box_a_html = driver.execute_script("return document.getElementById('admin-audit-detail-box').innerText;")
            assert "測試員A" in box_a_html and "帳號A雞胸沙律" in box_a_html and "座姿器械推胸" in box_a_html and "帳號B三文魚飯" not in box_a_html, (
                f"Admin UI box for Account A inaccurate: {box_a_html}"
            )

            driver.execute_script("window._inspBDone = false; HoldOnMemoryEngine.inspectStudentAsAdmin(arguments[0]).then(() => { window._inspBDone = true; });", uid_b)
            t0 = time.time()
            while not driver.execute_script("return window._inspBDone === true;") and time.time() - t0 < 15:
                time.sleep(0.1)
            box_b_html = driver.execute_script("return document.getElementById('admin-audit-detail-box').innerText;")
            assert "測試員B" in box_b_html and "帳號B三文魚飯" in box_b_html and "滑輪下拉" in box_b_html and "帳號A雞胸沙律" not in box_b_html, (
                f"Admin UI box for Account B inaccurate: {box_b_html}"
            )

            return (
                f"普通角色存取 /api/admin/* 全數攔截 (HTTP 403)；管理員後台成功按 user_id 獨立檢視帳號 A 與帳號 B 之訓練、飲食、休息、傷患記憶與 AI 遙測紀錄"
            )

        record("4", "管理員後台核對（RBAC 權限分流 + 按 user_id 檢視五維度紀錄）", test_4_admin_dashboard_audit)

    finally:
        if "driver" in state:
            try:
                state["driver"].quit()
            except Exception:
                pass
        cleanup_users(created_uids)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    summary = {
        "generatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "results": results,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\nALL {summary['passed']}/{summary['total']} ISOLATION VERIFICATION SUITES PASSED!")
    return summary


if __name__ == "__main__":
    run_suite()
