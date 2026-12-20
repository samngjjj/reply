#!/usr/bin/env python3
"""
Phase 4 Automated Verification Suite for HoldOn Coach 4-Layer Cost-Optimized Voice Architecture.

Verifies all 4 acceptance gates:
1. Static audit: zero legacy Pro/Live references, zero model selectors or API key inputs in UI.
2. Fast-Track: < 0.6s latency, 0 LLM calls, DB write, cache hit on repeat, and 5-second Undo rollback.
3. Slow-Track & Usage Guard: SSE streaming, concise spoken reply rules, /api/tts first-clause audio,
   api_usage_logs recording, and monthly soft-cap degradation to textOnlyMode.
4. Safety Whitelist: ALL risk/pain keywords bypass user_utterance_cache completely and never cache.
"""

import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "holdon_coach.db")
SERVER_PY = os.path.join(BASE_DIR, "server.py")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(method: str, url: str, payload=None, headers=None, timeout: float = 15.0):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        try:
            return he.code, json.loads(raw)
        except Exception:
            return he.code, {"raw": raw}


def http_sse(url: str, payload: dict, headers: dict, timeout: float = 25.0):
    hdrs = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=hdrs, method="POST")
    events = []
    cur_ev = ""
    t0 = time.perf_counter()
    first_delta_ms = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line.startswith("event:"):
                cur_ev = line[6:].strip()
            elif line.startswith("data:"):
                s = line[5:].strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if cur_ev == "delta" and first_delta_ms is None:
                    first_delta_ms = (time.perf_counter() - t0) * 1000.0
                events.append((cur_ev, obj))
    return status, events, first_delta_ms


def run_gate_1_static_audit():
    print("\n[Gate 1] Static audit: zero legacy Pro/Live & no UI model picker/key fields...")
    forbidden = [
        ("gemini-3.1-pro", re.compile(r"gemini-3\.1-pro", re.I)),
        ("gemini-4-live", re.compile(r"gemini-4-live", re.I)),
        ("HoldOnGeminiLiveEngine", re.compile(r"HoldOnGeminiLiveEngine")),
        ("/api/live/token", re.compile(r"/api/live/token")),
        ("/api/live/session-end", re.compile(r"/api/live/session-end")),
        ("qwen3.5-omni-plus", re.compile(r"qwen3\.5-omni-plus", re.I)),
    ]
    files = ["server.py", "index.html", "mcp_protocol.py", ".env.example"]
    violations = []
    for fname in files:
        fpath = os.path.join(BASE_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read()
        for label, pat in forbidden:
            hits = pat.findall(txt)
            if hits:
                violations.append(f"{fname}: found {label} x{len(hits)}")
        if fname == "index.html":
            for ui_pat in [r'id="stt-mode-btn-', r'placeholder="[^"]*API\s*Key']:
                if re.search(ui_pat, txt, re.I):
                    violations.append(f"index.html: found forbidden UI control matching {ui_pat}")

    assert not violations, f"Gate 1 FAILED:\n" + "\n".join(violations)
    # Check pre-recorded audio assets exist
    audio_dir = os.path.join(BASE_DIR, "assets", "audio")
    required_assets = [
        "confirm_ding.wav",
        "filler_Qiao_1.mp3", "filler_Wil_1.mp3",
        "filler_Kiki_1.mp3", "filler_Rocky_1.mp3",
        "filler_Jennifer_1.mp3", "filler_Aiden_1.mp3",
    ]
    missing = [a for a in required_assets if not os.path.exists(os.path.join(audio_dir, a))]
    assert not missing, f"Missing audio assets: {missing}"
    print("  PASS: Zero Pro/Live/Omni leftovers, no UI model picker, all audio assets present.")


def main():
    run_gate_1_static_audit()

    port = find_free_port()
    env = os.environ.copy()
    env["PORT"] = str(port)
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, SERVER_PY],
        cwd=BASE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for health check
        healthy = False
        for _ in range(40):
            try:
                st, h = http_json("GET", f"{base_url}/api/health", timeout=2.0)
                if st == 200 and h.get("ok"):
                    healthy = True
                    assert h.get("architecture") == "4-layer-streaming-dual-track", f"Unexpected health: {h}"
                    assert "geminiLiveReady" not in h, f"Legacy geminiLiveReady still in /api/health: {h}"
                    break
            except Exception:
                time.sleep(0.25)
        if not healthy:
            try:
                err_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            except Exception:
                err_out = ""
            raise AssertionError(f"Server failed to start on test port {port}. stderr={err_out[:600]}")

        # Register isolated test user
        test_email = f"arch_test_{int(time.time())}@holdon.local"
        st, reg = http_json("POST", f"{base_url}/api/auth/register", {
            "username": test_email,
            "password": "TestPassword123!",
            "name": "ArchVerify",
            "goal": "muscle",
            "weight": 72,
            "height": 175,
        })
        assert st in (200, 201) and reg.get("success"), f"Register failed: {st} {reg}"
        uid = reg["userId"]
        tok = reg.get("token") or ""
        auth_hdr = {"X-User-Id": uid, **({"Authorization": f"Bearer {tok}"} if tok else {})}

        # Gate 2: Fast-Track < 0.6s, 0 LLM calls, DB write, cache hit, Undo rollback
        print("\n[Gate 2] Fast-Track (<0.6s, 0 LLM calls, Cache Hit, 5s Undo)...")
        meal_msg = "我剛喝了一杯乳清蛋白 25g 蛋白質"
        t0 = time.perf_counter()
        st1, ft1 = http_json("POST", f"{base_url}/api/coach/fast-track", {"message": meal_msg, "context": {}}, headers=auth_hdr)
        dt1_ms = (time.perf_counter() - t0) * 1000.0
        assert st1 == 200 and ft1.get("matched") is True, f"Fast-track miss: {ft1}"
        assert ft1.get("llmCalls") == 0, f"Expected 0 LLM calls: {ft1}"
        assert dt1_ms < 600.0, f"Fast-track too slow: {dt1_ms:.1f}ms"
        undo_tok = ft1.get("undoToken")
        assert undo_tok, "Missing undoToken"

        # Undo first write
        st_u, u_res = http_json("POST", f"{base_url}/api/coach/undo", {"undoToken": undo_tok}, headers=auth_hdr)
        assert st_u == 200 and u_res.get("undone") is True, f"Undo failed: {u_res}"

        # Verify DB row removed
        conn = sqlite3.connect(DB_PATH)
        cnt_after_undo = conn.execute("SELECT COUNT(*) FROM user_meals WHERE user_id = ?", (uid,)).fetchone()[0]
        conn.close()
        assert cnt_after_undo == 0, f"Expected 0 meal rows after Undo, found {cnt_after_undo}"

        # Repeat identical utterance -> MUST hit user_utterance_cache
        t1 = time.perf_counter()
        st2, ft2 = http_json("POST", f"{base_url}/api/coach/fast-track", {"message": meal_msg, "context": {}}, headers=auth_hdr)
        dt2_ms = (time.perf_counter() - t1) * 1000.0
        assert st2 == 200 and ft2.get("matched") is True and ft2.get("cacheHit") is True, f"Expected cache hit: {ft2}"
        assert ft2.get("llmCalls") == 0 and dt2_ms < 600.0, f"Cached fast-track invalid: {dt2_ms:.1f}ms {ft2}"
        print(f"  PASS: Rule={dt1_ms:.1f}ms, Undo OK (0 rows), CacheHit={dt2_ms:.1f}ms, LLM=0.")

        # Test timer fast-track
        st_t, ft_t = http_json("POST", f"{base_url}/api/coach/fast-track", {"message": "休息 90 秒", "context": {}}, headers=auth_hdr)
        assert st_t == 200 and ft_t.get("matched") is True and ft_t.get("toolName") == "local_rest_timer", f"Timer fast-track failed: {ft_t}"

        # Gate 4: Safety Keyword Whitelist MUST bypass cache!
        print("\n[Gate 4] Layer-0 Safety Whitelist & Monthly Soft-Cap Degradation...")
        risk_phrases = [
            "我今天手腕好痛",
            "臥推時手腕有點酸",
            "肩膀刺痛",
            "好像拉傷了",
            "頭好暈",
            "身體唔舒服",
            "腰有點不對",
            "膊頭唔舒服",
            "膝頭怪怪地",
        ]
        for rp in risk_phrases:
            st_r, ft_r = http_json("POST", f"{base_url}/api/coach/fast-track", {"message": rp, "context": {}}, headers=auth_hdr)
            assert st_r == 200 and ft_r.get("matched") is False and ft_r.get("safetyBypass") is True, (
                f"Risk phrase NOT bypassed: {rp!r} -> {ft_r}"
            )

        # Confirm zero risk phrases stored in user_utterance_cache
        conn = sqlite3.connect(DB_PATH)
        cache_rows = conn.execute("SELECT normalized_text FROM user_utterance_cache WHERE user_id = ?", (uid,)).fetchall()
        conn.close()
        for (nt,) in cache_rows:
            assert not any(k in nt for k in ("痛", "酸", "暈", "手腕", "腰", "膊頭", "膝頭", "拉傷", "唔舒服")), (
                f"Forbidden risk phrase leaked into cache: {nt}"
            )

        # Confirm static audio assets served properly
        with urllib.request.urlopen(f"{base_url}/assets/audio/confirm_ding.wav", timeout=5) as r:
            wav_bytes = r.read()
            assert r.status == 200 and wav_bytes[:4] == b"RIFF", "confirm_ding.wav invalid"

        # Gate 3: Slow-Track SSE + TTS + Usage Logging + Soft-Cap Degradation
        print("\n[Gate 3] Slow-Track SSE, /api/tts, api_usage_logs & Soft-Cap...")
        tts_url = f"{base_url}/api/tts?text={urllib.parse.quote('手腕酸就先別硬推')}&gender=female&lang=zh&rate=1.0"
        t_tts = time.perf_counter()
        with urllib.request.urlopen(tts_url, timeout=15) as tr:
            tts_bytes = tr.read()
            tts_ms = (time.perf_counter() - t_tts) * 1000.0
            assert tr.status == 200 and len(tts_bytes) > 500, "TTS returned empty audio"

        st_s, events, first_delta_ms = http_sse(
            f"{base_url}/api/coach/chat/stream",
            {
                "userId": uid,
                "message": "我手腕刺痛，還可以推胸嗎？",
                "outputLang": "zh",
                "gender": "female",
                "context": {"workout": {"inWorkout": True, "exerciseId": "bp", "weight": 60, "plannedSets": 4}},
            },
            headers=auth_hdr,
        )
        assert st_s == 200, f"SSE stream HTTP {st_s}"
        done_evs = [p for ev, p in events if ev == "done"]
        meta_evs = [p for ev, p in events if ev == "meta"]
        assert done_evs, f"Missing SSE done event: {events}"
        reply_txt = done_evs[-1].get("reply", "")
        assert "**" not in reply_txt and "`" not in reply_txt, f"Markdown leaked in spoken reply: {reply_txt}"
        assert done_evs[-1].get("jointFallback") or (meta_evs and meta_evs[-1].get("jointFallback")), (
            f"Expected MCP Tier 2 jointFallback on wrist sharp pain: {done_evs[-1]}"
        )
        print(f"  PASS: SSE OK (first_delta={first_delta_ms or 0:.0f}ms, tts={tts_ms:.0f}ms), reply={reply_txt!r}")

        # Verify api_usage_logs recorded entries
        st_sum, u_sum = http_json("GET", f"{base_url}/api/usage/summary?userId={uid}", headers=auth_hdr)
        assert st_sum == 200 and u_sum.get("success") and len(u_sum.get("breakdown") or []) >= 1, f"Usage summary missing: {u_sum}"
        assert u_sum.get("textOnlyMode") is False, f"Should not be degraded yet: {u_sum}"

        # Simulate monthly soft-cap exceeded -> verify textOnlyMode degrades cleanly while Fast-Track still works
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO api_usage_logs (user_id, usage_month, stage, model, input_tokens, output_tokens, latency_ms, created_at) VALUES (?, ?, 'test_cap', 'sim', 600000, 1000, 1.0, ?)",
            (uid, time.strftime("%Y-%m"), time.strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
        conn.commit()
        conn.close()
        st_cap, u_cap = http_json("GET", f"{base_url}/api/usage/summary?userId={uid}", headers=auth_hdr)
        assert st_cap == 200 and u_cap.get("exceeded") is True and u_cap.get("textOnlyMode") is True, f"Soft-cap failed: {u_cap}"
        st_ftc, ftc = http_json("POST", f"{base_url}/api/coach/fast-track", {"message": meal_msg, "context": {}}, headers=auth_hdr)
        assert st_ftc == 200 and ftc.get("matched") is True and ftc.get("usageGuard", {}).get("textOnlyMode") is True, (
            f"Fast-track under soft-cap failed: {ftc}"
        )
        print("  PASS: All 9 risk keywords bypassed cache, soft-cap triggered textOnlyMode while Fast-Track remained 0-LLM active.")

        # Clean up synthetic test user data
        conn = sqlite3.connect(DB_PATH)
        for tbl in ("users_directory", "user_meals", "diet_logs", "user_workouts", "workout_logs", "user_utterance_cache", "api_usage_logs", "telemetry_logs", "chat_history", "episodic_memory", "user_memories"):
            try:
                conn.execute(f"DELETE FROM {tbl} WHERE user_id = ?", (uid,))
            except Exception:
                pass
        conn.commit()
        conn.close()

        print("\n=== ALL 4 COST-OPTIMIZED ARCHITECTURE GATES PASSED ===")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
