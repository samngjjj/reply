import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = pathlib.Path(r'c:\Users\samng\Desktop\新增資料夾 (8)')
PORT = 3021
BASE = f'http://127.0.0.1:{PORT}'


def http_json(method: str, path: str, body=None, headers=None):
    hdrs = {'Content-Type': 'application/json'}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode('utf-8') if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read().decode('utf-8', errors='replace')
            return r.status, json.loads(raw) if raw.strip().startswith(('{', '[')) else raw
    except urllib.error.HTTPError as he:
        raw = he.read().decode('utf-8', errors='replace')
        try:
            return he.code, json.loads(raw)
        except Exception:
            return he.code, raw


def http_raw(method: str, path: str, headers=None):
    req = urllib.request.Request(BASE + path, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.status, r.headers.get('Content-Type', ''), r.read()


def wait_for_server():
    for _ in range(40):
        try:
            st, d = http_json('GET', '/api/health')
            if st == 200 and isinstance(d, dict) and d.get('ok'):
                return d
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError('Server did not become healthy in time')


def run_tests():
    env = os.environ.copy()
    env['PORT'] = str(PORT)
    env['PYTHONUTF8'] = '1'
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / 'server.py')],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    try:
        health = wait_for_server()
        print('[Gate 1] /api/health:', json.dumps({
            'ok': health.get('ok'),
            'architecture': health.get('architecture'),
            'geminiLiveReady': health.get('geminiLiveReady'),
            'liveModel': health.get('liveModel'),
            'voiceAuditLogsReady': health.get('voiceAuditLogsReady'),
        }, ensure_ascii=False))
        assert health.get('liveModel') == 'gemini-4-live'
        assert health.get('voiceAuditLogsReady') is True

        # Register two isolated test users
        u1_name = f'live_test_u1_{uuid.uuid4().hex[:6]}'
        u2_name = f'live_test_u2_{uuid.uuid4().hex[:6]}'
        st1, reg1 = http_json('POST', '/api/auth/register', {'username': u1_name, 'password': 'Password123!'})
        assert st1 in (200, 201) and reg1.get('token'), f'register u1 failed: {st1} {reg1}'
        u1_hdr = {'Authorization': f"Bearer {reg1['token']}", 'X-User-Id': reg1['userId']}

        st2, reg2 = http_json('POST', '/api/auth/register', {'username': u2_name, 'password': 'Password123!'})
        assert st2 in (200, 201) and reg2.get('token'), f'register u2 failed: {st2} {reg2}'
        u2_hdr = {'Authorization': f"Bearer {reg2['token']}", 'X-User-Id': reg2['userId']}

        # Gate 2: Live token & session-end
        st_tok, tok_res = http_json('POST', '/api/live/token', {'model': 'gemini-4-live'}, headers=u1_hdr)
        print(f'[Gate 2] /api/live/token -> HTTP {st_tok}, success={tok_res.get("success")}, fallback={tok_res.get("fallbackToLocalVoice")}')
        if health.get('geminiLiveReady'):
            assert st_tok == 200 and tok_res.get('success') is True
            assert 'BidiGenerateContentConstrained' in tok_res.get('wsUrl', '')
            assert tok_res.get('model') == 'gemini-4-live'
        else:
            assert tok_res.get('fallbackToLocalVoice') is True

        st_end, end_res = http_json('POST', '/api/live/session-end', {'durationSec': 45}, headers=u1_hdr)
        assert st_end == 200 and end_res.get('success') is True
        print(f'[Gate 2] /api/live/session-end -> HTTP {st_end}, durationSec={end_res.get("durationSec")}')

        # Gate 3: Voice interaction logs CRUD, flag, isolation, admin resolve, JSON/CSV export
        lid_ok = f'vlog_ok_{uuid.uuid4().hex[:8]}'
        lid_err = f'vlog_err_{uuid.uuid4().hex[:8]}'
        lid_u2 = f'vlog_u2_{uuid.uuid4().hex[:8]}'

        st, s_ok = http_json('POST', '/api/voice-logs', {
            'logId': lid_ok,
            'sessionId': 'live_test_sess',
            'source': 'gemini_live',
            'userText': '幫我加一組',
            'aiText': '已幫你加一組！',
            'toolCalls': [{'name': 'modify_sets_count', 'args': {'delta': 1}, 'result': {'success': True}, 'success': True, 'durationMs': 12}],
            'status': 'ok',
            'failureReasons': [],
            'appContext': {'tab': 'workout', 'inWorkout': True, 'exerciseName': '平躺槓鈴臥推'},
        }, headers=u1_hdr)
        assert st == 200 and s_ok.get('success') is True

        st, s_err = http_json('POST', '/api/voice-logs', {
            'logId': lid_err,
            'sessionId': 'live_test_sess',
            'source': 'gemini_live',
            'userText': '幫我把深蹲改成80公斤',
            'aiText': '我找不到這個動作。',
            'toolCalls': [{'name': 'adjust_next_set', 'args': {'targetWeight': 80, 'exerciseQuery': '深蹲'}, 'result': {'success': False, 'error': 'Exercise not found'}, 'success': False, 'error': 'Exercise not found', 'durationMs': 18}],
            'status': 'tool_error',
            'failureReasons': ['tool_error:adjust_next_set:Exercise not found'],
            'appContext': {'tab': 'workout', 'inWorkout': True},
        }, headers=u1_hdr)
        assert st == 200 and s_err.get('success') is True

        # u2 logs own entry
        st, _ = http_json('POST', '/api/voice-logs', {
            'logId': lid_u2,
            'source': 'gemini_live',
            'userText': '記一下晚餐雞胸肉',
            'aiText': '好的',
            'status': 'missed_action',
            'failureReasons': ['missed_action:no_tool_called'],
        }, headers=u2_hdr)
        assert st == 200

        # Flag lid_ok by u1
        st_f, f_res = http_json('POST', '/api/voice-logs/flag', {
            'logId': lid_ok,
            'note': '其實畫面冇多出一組',
            'reason': 'user_flagged',
        }, headers=u1_hdr)
        assert st_f == 200 and f_res.get('status') == 'user_flagged'

        # Verify cross-user isolation on flag
        st_cross, _ = http_json('POST', '/api/voice-logs/flag', {'logId': lid_ok, 'note': 'hack'}, headers=u2_hdr)
        assert st_cross == 403, f'Expected 403 for cross-user flag, got {st_cross}'

        # Verify GET /api/voice-logs?onlyFailed=1 returns u1's 2 failed logs only (not u2's)
        st_list, l_res = http_json('GET', '/api/voice-logs?onlyFailed=1', headers=u1_hdr)
        assert st_list == 200
        ids_u1 = {x['logId'] for x in l_res.get('logs', [])}
        assert lid_ok in ids_u1 and lid_err in ids_u1 and lid_u2 not in ids_u1, f'Isolation check failed: {ids_u1}'
        print(f'[Gate 3] User-isolated failed logs OK: {len(ids_u1)} logs, cross-user flag HTTP {st_cross}')

        # User export JSON & CSV
        st_ej, ct_ej, body_ej = http_raw('GET', '/api/voice-logs/export?format=json&onlyFailed=1', headers=u1_hdr)
        assert st_ej == 200 and 'application/json' in ct_ej and lid_err.encode() in body_ej
        st_ec, ct_ec, body_ec = http_raw('GET', '/api/voice-logs/export?format=csv&onlyFailed=1', headers=u1_hdr)
        assert st_ec == 200 and 'text/csv' in ct_ec and lid_err.encode() in body_ec

        # Admin login -> list all -> resolve -> export
        admin_pin = os.environ.get('COACH_ADMIN_PIN', '8888')
        st_ap, ap_res = http_json('POST', '/api/admin/auth', {'pin': admin_pin})
        assert st_ap == 200 and ap_res.get('adminToken'), f'Admin verify failed: {st_ap} {ap_res}'
        adm_hdr = {'X-Admin-Token': ap_res['adminToken']}

        st_al, al_res = http_json('GET', '/api/admin/voice-logs?onlyFailed=1', headers=adm_hdr)
        assert st_al == 200
        adm_ids = {x['logId'] for x in al_res.get('logs', [])}
        assert lid_ok in adm_ids and lid_err in adm_ids and lid_u2 in adm_ids
        assert al_res['summary']['topFailingTools'][0]['tool'] == 'adjust_next_set'

        st_rv, rv_res = http_json('POST', '/api/admin/voice-logs/resolve', {'logId': lid_err, 'resolved': True}, headers=adm_hdr)
        assert st_rv == 200 and rv_res.get('resolved') is True
        print(f'[Gate 3] Admin voice-logs list ({len(adm_ids)}), resolve, JSON & CSV exports OK')

        # Gate 4: Frontend static checks
        html = (ROOT / 'index.html').read_text(encoding='utf-8')
        for marker in [
            'const HoldOnGeminiLiveEngine = {',
            'const HoldOnVoiceAuditLogger = {',
            'admin-tab-btn-voicelogs',
            'admin-subpanel-voicelogs',
            'settings-voice-audit-section',
            'flagMessageIssue(',
            '/api/live/token',
            '/api/voice-logs/flag',
        ]:
            assert marker in html, f'Missing frontend marker: {marker}'
        for forbidden in ['model-selector', 'api-key-input', 'enter-api-key']:
            assert forbidden not in html.lower(), f'Forbidden UI element found: {forbidden}'
        print('[Gate 4] Frontend static checks OK (Live + Audit UI present, no model/key UI pickers)')
        print('\nALL 4 LOCAL GATES PASSED!')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == '__main__':
    run_tests()
