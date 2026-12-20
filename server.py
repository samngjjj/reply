import asyncio
import base64
import collections
import csv
import datetime
import hashlib
import hmac
import io
import json
import math
import os
import re
import secrets
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import edge_tts
import numpy as np
import mcp_protocol

try:
    import whisper as openai_whisper
except Exception:
    openai_whisper = None

try:
    import sherpa_onnx
    from huggingface_hub import hf_hub_download
except Exception:
    sherpa_onnx = None
    hf_hub_download = None

try:
    from opencc import OpenCC
    _opencc_tw = OpenCC('s2tw')
except Exception:
    _opencc_tw = None

PORT = int(os.environ.get('PORT', '3000'))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, '_tts_cache')
DB_PATH = os.path.join(BASE_DIR, 'holdon_coach.db')
RAG_DIR = os.path.join(BASE_DIR, 'data', 'rag_knowledge')
E2E_REPORT_PATH = os.path.join(BASE_DIR, 'data', 'e2e_latest_report.json')
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RAG_DIR, exist_ok=True)


def load_env_file(env_path: str):
    """Load key=value pairs from .env into os.environ without external dependencies."""
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, 'r', encoding='utf-8') as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


load_env_file(os.path.join(BASE_DIR, '.env'))
OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')

# Locked Display Name <-> Voice ID Mapping (preserves Qiao/Wil/Kiki/Rocky/Jennifer/Aiden; aliases 阿清 -> 琪琪)
COACH_PERSONAS = {
    'zh': {
        'female': {'displayName': '小喬', 'voiceId': 'Qiao', 'personaStyle': '溫潤親切、直接俐落的專業女教練'},
        'male': {'displayName': '阿威', 'voiceId': 'Wil', 'personaStyle': '陽光沉穩、鼓勵帶節奏的男教練'}
    },
    'yue': {
        'female': {'displayName': '琪琪', 'voiceId': 'Kiki', 'personaStyle': '爽快貼地、關心安全嘅粵語女教練'},
        'male': {'displayName': '阿強', 'voiceId': 'Rocky', 'personaStyle': '紮實可靠、像兄弟一樣提醒動作的粵語男教練'}
    },
    'en': {
        'female': {'displayName': 'Jennifer', 'voiceId': 'Jennifer', 'personaStyle': 'Warm, sharp, encouraging hypertrophy coach'},
        'male': {'displayName': 'Aiden', 'voiceId': 'Aiden', 'personaStyle': 'Grounded, upbeat, direct strength coach'}
    }
}

QWEN_OMNI_VOICES = {
    lang: {g: info['voiceId'] for g, info in genders.items()}
    for lang, genders in COACH_PERSONAS.items()
}

# Local Neural TTS Voices (Mandarin, Cantonese, English - 100% Free)
NEURAL_VOICES = {
    'zh': {
        'female': 'zh-TW-HsiaoChenNeural',
        'male': 'zh-CN-YunjianNeural'
    },
    'yue': {
        'female': 'zh-HK-HiuGaaiNeural',
        'male': 'zh-HK-WanLungNeural'
    },
    'en': {
        'female': 'en-US-AvaMultilingualNeural',
        'male': 'en-US-AndrewMultilingualNeural'
    }
}

DEFAULT_TTS_MODEL = os.environ.get('DASHSCOPE_TTS_MODEL', 'qwen-audio-3.1-tts-next')
DEFAULT_DASHSCOPE_BASE_URL = os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
DEFAULT_GEMINI_CHAT_MODEL = os.environ.get('GEMINI_CHAT_MODEL', 'gemini-3.5-flash-lite')
DEFAULT_GEMINI_STT_MODEL = os.environ.get('GEMINI_STT_MODEL', 'gemini-3.5-transcribe-live')
DEFAULT_GEMINI_DECISION_MODEL = os.environ.get('GEMINI_DECISION_MODEL', 'gemini-decision-1')
DEFAULT_USER_MONTHLY_TOKEN_SOFT_CAP = 500000


def normalize_output_lang(raw_lang: str) -> str:
    val = str(raw_lang or 'zh').strip().lower()
    if any(k in val for k in ('yue', 'hk', 'cantonese', '粵', '粤', '廣東話', '广东话')):
        return 'yue'
    if any(k in val for k in ('en', 'eng', 'us', 'gb')):
        return 'en'
    return 'zh'


def resolve_coach_persona(raw_lang: str, raw_gender: str, coach_persona: str = ''):
    persona_str = str(coach_persona or '').strip()
    if persona_str in ('阿強', '阿强', 'Rocky', 'rocky'):
        lang_key, gender_key = 'yue', 'male'
    elif persona_str in ('琪琪', '阿清', 'Kiki', 'kiki'):
        lang_key, gender_key = 'yue', 'female'
    elif persona_str in ('小喬', '小乔', 'Qiao', 'qiao'):
        lang_key, gender_key = 'zh', 'female'
    elif persona_str in ('阿威', 'Wil', 'wil'):
        lang_key, gender_key = 'zh', 'male'
    elif persona_str.lower() == 'jennifer':
        lang_key, gender_key = 'en', 'female'
    elif persona_str.lower() == 'aiden':
        lang_key, gender_key = 'en', 'male'
    else:
        lang_key = normalize_output_lang(raw_lang)
        gender_key = 'female' if str(raw_gender or '').strip().lower() == 'female' else 'male'
    persona = COACH_PERSONAS[lang_key][gender_key]
    fallback_voice = NEURAL_VOICES[lang_key][gender_key]
    return lang_key, gender_key, persona['displayName'], persona['voiceId'], fallback_voice


def get_coach_persona_style(raw_lang: str, raw_gender: str, coach_persona: str = '') -> str:
    lang_key, gender_key, _, _, _ = resolve_coach_persona(raw_lang, raw_gender, coach_persona=coach_persona)
    return COACH_PERSONAS[lang_key][gender_key].get('personaStyle', '親切直接、像真人站在旁邊的專業健身教練')


def resolve_qwen_voice(raw_lang: str, raw_gender: str):
    lang_key, gender_key, _, qwen_voice, fallback_voice = resolve_coach_persona(raw_lang, raw_gender)
    return lang_key, gender_key, qwen_voice, fallback_voice

PREFERRED_VLM_MODELS = ['qwen2.5vl:7b', 'gemma3:12b', 'gemma4:e4b', 'gemma4:26b']
PREFERRED_CHAT_MODELS = ['qwen2.5:7b', 'qwen2.5:3b']
PREFERRED_FAST_CHAT_MODELS = ['qwen2.5:3b', 'qwen2.5:7b']
PREFERRED_ROUTER_MODELS = ['qwen2.5:3b', 'qwen2.5:7b']

_LIVE_CHAT_LOCK = threading.Lock()
_LIVE_CHAT_ACTIVE = 0


def _begin_live_chat():
    global _LIVE_CHAT_ACTIVE
    with _LIVE_CHAT_LOCK:
        _LIVE_CHAT_ACTIVE += 1


def _end_live_chat():
    global _LIVE_CHAT_ACTIVE
    with _LIVE_CHAT_LOCK:
        _LIVE_CHAT_ACTIVE = max(0, _LIVE_CHAT_ACTIVE - 1)


# ============================================================
# SQLITE USER-ISOLATED MEMORY & RBAC DATABASE LAYER
# ============================================================
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users_directory (
                user_id TEXT PRIMARY KEY,
                username TEXT,
                password_hash TEXT DEFAULT '',
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                gender TEXT DEFAULT 'male',
                age INTEGER DEFAULT 25,
                weight REAL DEFAULT 70.0,
                height REAL DEFAULT 175.0,
                body_fat REAL,
                goal TEXT DEFAULT 'muscle',
                experience TEXT DEFAULT 'intermediate',
                frame_type TEXT DEFAULT 'medium',
                weekly_days INTEGER DEFAULT 4,
                diet_style TEXT DEFAULT 'eating_out',
                diet_restrictions TEXT DEFAULT '[]',
                preferred_lang TEXT DEFAULT 'zh',
                preferred_voice TEXT DEFAULT 'Qiao',
                onboarding_completed INTEGER DEFAULT 0,
                target_calories REAL DEFAULT 2000,
                target_protein REAL DEFAULT 140,
                routines_json TEXT DEFAULT '[]',
                history_json TEXT DEFAULT '[]',
                updated_at TEXT NOT NULL
            )
        """)
        for col_sql in [
            "ALTER TABLE users_directory ADD COLUMN username TEXT",
            "ALTER TABLE users_directory ADD COLUMN password_hash TEXT DEFAULT ''",
            "ALTER TABLE users_directory ADD COLUMN frame_type TEXT DEFAULT 'medium'",
            "ALTER TABLE users_directory ADD COLUMN weekly_days INTEGER DEFAULT 4",
            "ALTER TABLE users_directory ADD COLUMN diet_style TEXT DEFAULT 'eating_out'",
            "ALTER TABLE users_directory ADD COLUMN diet_restrictions TEXT DEFAULT '[]'",
            "ALTER TABLE users_directory ADD COLUMN preferred_lang TEXT DEFAULT 'zh'",
            "ALTER TABLE users_directory ADD COLUMN preferred_voice TEXT DEFAULT 'Qiao'",
            "ALTER TABLE users_directory ADD COLUMN onboarding_completed INTEGER DEFAULT 0",
            "ALTER TABLE users_directory ADD COLUMN target_calories REAL DEFAULT 2000",
            "ALTER TABLE users_directory ADD COLUMN target_protein REAL DEFAULT 140",
            "ALTER TABLE users_directory ADD COLUMN routines_json TEXT DEFAULT '[]'",
            "ALTER TABLE users_directory ADD COLUMN history_json TEXT DEFAULT '[]'",
        ]:
            try:
                cur.execute(col_sql)
            except Exception:
                pass
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users_directory(username) WHERE username IS NOT NULL AND username != ''"
        )

        # Canonical Partitioned Tables with NOT NULL user_id and (user_id, record_date) composite indexes
        cur.execute("""
            CREATE TABLE IF NOT EXISTS workout_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                record_date TEXT NOT NULL,
                routine_name TEXT DEFAULT '',
                exercise_id TEXT NOT NULL,
                exercise_name TEXT NOT NULL,
                weight_kg REAL DEFAULT 0,
                sets INTEGER DEFAULT 3,
                reps_min INTEGER DEFAULT 8,
                reps_max INTEGER DEFAULT 12,
                sets_json TEXT DEFAULT '[]',
                completed_sets_json TEXT DEFAULT '[]',
                status TEXT DEFAULT 'active',
                replaced_exercise_id TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
        """)
        for wl_sql in [
            "ALTER TABLE workout_logs ADD COLUMN sets_json TEXT DEFAULT '[]'",
            "ALTER TABLE workout_logs ADD COLUMN completed_sets_json TEXT DEFAULT '[]'",
            "ALTER TABLE workout_logs ADD COLUMN routine_name TEXT DEFAULT ''",
            "ALTER TABLE workout_logs ADD COLUMN status TEXT DEFAULT 'active'",
            "ALTER TABLE workout_logs ADD COLUMN replaced_exercise_id TEXT DEFAULT ''",
        ]:
            try:
                cur.execute(wl_sql)
            except Exception:
                pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_workout_logs_uid_date ON workout_logs(user_id, record_date)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS diet_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                record_date TEXT NOT NULL,
                meal_name TEXT NOT NULL,
                calories REAL DEFAULT 0,
                protein REAL DEFAULT 0,
                carbs REAL DEFAULT 0,
                fat REAL DEFAULT 0,
                source TEXT DEFAULT 'manual',
                created_at TEXT NOT NULL
            )
        """)
        for dl_sql in [
            "ALTER TABLE diet_logs ADD COLUMN source TEXT DEFAULT 'manual'",
            "ALTER TABLE diet_logs ADD COLUMN carbs REAL DEFAULT 0",
            "ALTER TABLE diet_logs ADD COLUMN fat REAL DEFAULT 0",
        ]:
            try:
                cur.execute(dl_sql)
            except Exception:
                pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_diet_logs_uid_date ON diet_logs(user_id, record_date)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS rest_logs (
                user_id TEXT NOT NULL,
                record_date TEXT NOT NULL,
                sleep_hours REAL,
                sleep_quality INTEGER DEFAULT 3,
                soreness_json TEXT DEFAULT '[]',
                readiness_score REAL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, record_date)
            )
        """)
        for rl_sql in [
            "ALTER TABLE rest_logs ADD COLUMN soreness_json TEXT DEFAULT '[]'",
            "ALTER TABLE rest_logs ADD COLUMN readiness_score REAL",
        ]:
            try:
                cur.execute(rl_sql)
            except Exception:
                pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rest_logs_uid_date ON rest_logs(user_id, record_date)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                record_date TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                agent TEXT DEFAULT '',
                route TEXT DEFAULT '',
                is_welcome INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        for ch_sql in [
            "ALTER TABLE chat_history ADD COLUMN agent TEXT DEFAULT ''",
            "ALTER TABLE chat_history ADD COLUMN route TEXT DEFAULT ''",
            "ALTER TABLE chat_history ADD COLUMN is_welcome INTEGER DEFAULT 0",
        ]:
            try:
                cur.execute(ch_sql)
            except Exception:
                pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_uid_date ON chat_history(user_id, record_date)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS episodic_memory (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                record_date TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT 'user',
                category TEXT NOT NULL,
                mem_key TEXT NOT NULL,
                content TEXT NOT NULL,
                rule_json TEXT DEFAULT '{}',
                source TEXT DEFAULT 'auto',
                updated_at TEXT NOT NULL
            )
        """)
        for em_sql in [
            "ALTER TABLE episodic_memory ADD COLUMN scope TEXT NOT NULL DEFAULT 'user'",
            "ALTER TABLE episodic_memory ADD COLUMN rule_json TEXT DEFAULT '{}'",
            "ALTER TABLE episodic_memory ADD COLUMN source TEXT DEFAULT 'auto'",
        ]:
            try:
                cur.execute(em_sql)
            except Exception:
                pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_episodic_memory_uid_date ON episodic_memory(user_id, record_date)")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_episodic_uid_cat_key ON episodic_memory(user_id, category, mem_key)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                category TEXT NOT NULL,
                mem_key TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT DEFAULT 'auto',
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_mem_user_id ON user_memories(user_id)")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_user_cat_key ON user_memories(user_id, category, mem_key)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                agent TEXT,
                route TEXT,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conv_user_id ON user_conversations(user_id)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_snapshots (
                user_id TEXT NOT NULL,
                date_str TEXT NOT NULL,
                workout_summary TEXT,
                nutrition_summary TEXT,
                recovery_summary TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, date_str)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_snap_user_date ON user_snapshots(user_id, date_str)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS coach_memory_profiles (
                user_id TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS system_config (
                cfg_key TEXT PRIMARY KEY,
                cfg_value TEXT NOT NULL
            )
        """)
        cur.execute("INSERT OR IGNORE INTO system_config (cfg_key, cfg_value) VALUES ('coach_pin', '8888')")
        cur.execute("INSERT OR IGNORE INTO system_config (cfg_key, cfg_value) VALUES ('admin_hmac_secret', ?)", (secrets.token_hex(32),))
        cur.execute("INSERT OR IGNORE INTO system_config (cfg_key, cfg_value) VALUES ('jwt_hmac_secret', ?)", (secrets.token_hex(32),))

        cur.execute("""
            CREATE TABLE IF NOT EXISTS telemetry_logs (
                trace_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT 'system',
                record_date TEXT NOT NULL DEFAULT '',
                source TEXT DEFAULT 'chat',
                input_text TEXT,
                t_input_received INTEGER,
                t_jev_done INTEGER,
                t_mcp_done INTEGER,
                t_first_response INTEGER,
                t_e2e_complete INTEGER,
                intent_latency_ms REAL,
                execution_latency_ms REAL,
                ttft_ms REAL,
                e2e_latency_ms REAL,
                detected_intent TEXT,
                triggered_agents TEXT DEFAULT '[]',
                system2_intervened INTEGER DEFAULT 0,
                mcp_tools_called TEXT DEFAULT '[]',
                mcp_write_success INTEGER,
                language_mode TEXT DEFAULT 'zh',
                coach_persona TEXT DEFAULT '',
                status TEXT DEFAULT 'ok',
                created_at TEXT NOT NULL
            )
        """)
        try:
            cur.execute("ALTER TABLE telemetry_logs ADD COLUMN record_date TEXT NOT NULL DEFAULT ''")
        except Exception:
            pass
        cur.execute("UPDATE telemetry_logs SET record_date = substr(created_at, 1, 10) WHERE record_date = '' OR record_date IS NULL")
        cur.execute("UPDATE telemetry_logs SET user_id = 'system' WHERE user_id IS NULL OR user_id = ''")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tele_created ON telemetry_logs(created_at DESC)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tele_user ON telemetry_logs(user_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_uid_date ON telemetry_logs(user_id, record_date)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS cloud_quota_daily (
                usage_date TEXT NOT NULL,
                provider TEXT NOT NULL,
                kind TEXT NOT NULL,
                req_count INTEGER DEFAULT 0,
                minutes_used REAL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (usage_date, provider, kind)
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_meals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                date_str TEXT NOT NULL,
                meal_name TEXT NOT NULL,
                calories REAL DEFAULT 0,
                protein REAL DEFAULT 0,
                carbs REAL DEFAULT 0,
                fat REAL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_meals_user_date ON user_meals(user_id, date_str)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_recovery_logs (
                user_id TEXT NOT NULL,
                date_str TEXT NOT NULL,
                sleep_hours REAL,
                sleep_quality INTEGER DEFAULT 3,
                readiness_score REAL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, date_str)
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                date_str TEXT NOT NULL,
                routine_name TEXT DEFAULT '',
                exercise_id TEXT NOT NULL,
                exercise_name TEXT NOT NULL,
                weight_kg REAL DEFAULT 0,
                sets INTEGER DEFAULT 3,
                reps_min INTEGER DEFAULT 8,
                reps_max INTEGER DEFAULT 12,
                status TEXT DEFAULT 'active',
                replaced_exercise_id TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_workouts_user_date ON user_workouts(user_id, date_str)")

        # Phase 1: Per-user API usage logs & monthly soft-cap tracking
        cur.execute("""
            CREATE TABLE IF NOT EXISTS api_usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                usage_month TEXT NOT NULL,
                stage TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                latency_ms REAL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_usage_user_month ON api_usage_logs(user_id, usage_month)")

        # Phase 2: Fast-track per-user utterance intent cache (never stores risk/pain phrases)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_utterance_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                intent_type TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                hit_count INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, normalized_text)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_utterance_cache_user_text ON user_utterance_cache(user_id, normalized_text)")

        # Voice Conversation & AI Action Failure Audit Logs
        cur.execute("""
            CREATE TABLE IF NOT EXISTS voice_interaction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                log_id TEXT UNIQUE NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT DEFAULT '',
                source TEXT DEFAULT 'gemini_live',
                user_text TEXT DEFAULT '',
                ai_text TEXT DEFAULT '',
                tool_calls_json TEXT DEFAULT '[]',
                status TEXT DEFAULT 'ok',
                failure_reasons_json TEXT DEFAULT '[]',
                app_context_json TEXT DEFAULT '{}',
                user_note TEXT DEFAULT '',
                resolved INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_voice_logs_uid_created ON voice_interaction_logs(user_id, created_at DESC)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_voice_logs_status ON voice_interaction_logs(status, resolved)")
        conn.commit()
    finally:
        conn.close()


init_db()


def get_config_value(key: str, default: str = '') -> str:
    conn = get_db()
    try:
        row = conn.execute("SELECT cfg_value FROM system_config WHERE cfg_key = ?", (key,)).fetchone()
        return row['cfg_value'] if row else default
    finally:
        conn.close()


def set_config_value(key: str, value: str):
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO system_config (cfg_key, cfg_value) VALUES (?, ?) ON CONFLICT(cfg_key) DO UPDATE SET cfg_value = excluded.cfg_value",
            (key, value)
        )
        conn.commit()
    finally:
        conn.close()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def _b64url_decode(s: str) -> bytes:
    pad = '=' * ((4 - (len(s) % 4)) % 4)
    return base64.urlsafe_b64decode((s + pad).encode('ascii'))


def hash_password(password: str, salt_hex: str = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac('sha256', str(password).encode('utf-8'), salt, 120_000)
    return f"pbkdf2_sha256${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or '$' not in stored_hash:
        return False
    try:
        algo, salt_hex, expected_hex = stored_hash.split('$', 2)
        if algo != 'pbkdf2_sha256':
            return False
        candidate = hash_password(password, salt_hex)
        return hmac.compare_digest(candidate, stored_hash)
    except Exception:
        return False


def normalize_rbac_role(raw_role: str) -> str:
    r = str(raw_role or 'user').strip().lower()
    return 'admin' if r in ('admin',) else 'user'


def issue_auth_jwt(user_id: str, role: str = 'user', ttl_sec: int = 7 * 86400) -> str:
    """Issue a standard 3-segment HS256 JWT bound to (user_id, role)."""
    secret = get_config_value('jwt_hmac_secret').encode('utf-8')
    now_s = int(time.time())
    norm_role = normalize_rbac_role(role)
    hdr = _b64url_encode(json.dumps({'alg': 'HS256', 'typ': 'JWT'}, separators=(',', ':')).encode('utf-8'))
    body = _b64url_encode(json.dumps({
        'sub': user_id,
        'user_id': user_id,
        'role': norm_role,
        'iat': now_s,
        'exp': now_s + int(ttl_sec),
        'jti': uuid.uuid4().hex[:12],
    }, separators=(',', ':')).encode('utf-8'))
    signing_input = f"{hdr}.{body}".encode('ascii')
    sig = _b64url_encode(hmac.new(secret, signing_input, hashlib.sha256).digest())
    return f"{hdr}.{body}.{sig}"


def verify_auth_jwt(token: str) -> dict | None:
    """Verify HS256 JWT signature and expiration; returns claims dict or None."""
    tok = str(token or '').strip()
    if not tok or tok.count('.') != 2:
        return None
    try:
        hdr_b64, body_b64, sig_b64 = tok.split('.', 2)
        secret = get_config_value('jwt_hmac_secret').encode('utf-8')
        signing_input = f"{hdr_b64}.{body_b64}".encode('ascii')
        expected_sig = _b64url_encode(hmac.new(secret, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            return None
        claims = json.loads(_b64url_decode(body_b64).decode('utf-8'))
        if int(claims.get('exp', 0)) <= int(time.time()):
            return None
        uid = str(claims.get('user_id') or claims.get('sub') or '').strip()
        if not uid:
            return None
        claims['user_id'] = uid
        claims['role'] = normalize_rbac_role(claims.get('role', 'user'))
        return claims
    except Exception:
        return None


def extract_auth_token_from_headers(headers) -> str:
    if not headers:
        return ''
    auth_hdr = str(headers.get('Authorization') or headers.get('authorization') or '').strip()
    if auth_hdr.lower().startswith('bearer '):
        return auth_hdr[7:].strip()
    cookie_hdr = str(headers.get('Cookie') or headers.get('cookie') or '')
    if 'holdon_session=' in cookie_hdr:
        for part in cookie_hdr.split(';'):
            kv = part.strip()
            if kv.startswith('holdon_session='):
                return urllib.parse.unquote(kv.split('=', 1)[1].strip())
    return ''


def build_session_cookie_header(token: str, max_age: int = 7 * 86400) -> str:
    if not token or max_age <= 0:
        return 'holdon_session=; HttpOnly; Path=/; Max-Age=0; SameSite=Lax'
    return f"holdon_session={urllib.parse.quote(token)}; HttpOnly; Path=/; Max-Age={int(max_age)}; SameSite=Lax"


def issue_admin_token(admin_user_id: str = 'admin_console') -> str:
    return issue_auth_jwt(admin_user_id, role='admin', ttl_sec=12 * 3600)


def verify_admin_token(headers) -> bool:
    if not headers:
        return False
    # Check X-Admin-Token OR Authorization Bearer JWT with role=='admin'
    adm_tok = str(headers.get('X-Admin-Token') or headers.get('x-admin-token') or '').strip()
    if adm_tok:
        claims = verify_auth_jwt(adm_tok)
        if claims and claims.get('role') == 'admin':
            return True
        if '.' in adm_tok and adm_tok.count('.') == 1:
            try:
                payload_b64, sig = adm_tok.split('.', 1)
                secret = get_config_value('admin_hmac_secret').encode('utf-8')
                expected_sig = hmac.new(secret, payload_b64.encode('ascii'), hashlib.sha256).hexdigest()
                if hmac.compare_digest(sig, expected_sig):
                    data = json.loads(base64.urlsafe_b64decode(payload_b64.encode('ascii')).decode('utf-8'))
                    if data.get('role') == 'admin' and int(data.get('exp', 0)) > int(time.time()):
                        return True
            except Exception:
                pass
    bearer_claims = verify_auth_jwt(extract_auth_token_from_headers(headers))
    return bool(bearer_claims and bearer_claims.get('role') == 'admin')


def extract_authenticated_user(headers) -> tuple:
    """
    Authoritative API Middleware: extract (current_user_id, role) from verified Auth Token
    (Authorization Bearer JWT or HttpOnly holdon_session cookie). NEVER trusts body/query user_id!
    """
    tok = extract_auth_token_from_headers(headers)
    if tok:
        claims = verify_auth_jwt(tok)
        if not claims:
            return None, None, 401, "驗證 Token 無效或已過期，請重新登入"
        role = 'admin' if verify_admin_token(headers) else claims['role']
        return claims['user_id'], role, 200, None
    return None, None, 401, "未提供有效登入驗證 Token (JWT / HttpOnly Session)"


def enforce_user_isolation(session_user_id: str, requested_user_id: str, headers):
    """
    Strict API & MCP Isolation Guard:
    1. Always extracts authoritative current_user_id from cryptographic Auth Token when present.
    2. Rejects any cross-account userId parameter spoofing with 403 Forbidden unless verified role=='admin'.
    3. Rejects unauthenticated requests lacking a valid token (401 Unauthorized).
    """
    tok = extract_auth_token_from_headers(headers)
    if tok:
        auth_uid, role, status, err = extract_authenticated_user(headers)
        if err:
            return None, status, err
        req_uid = str(requested_user_id or '').strip()
        hdr_uid = str((headers or {}).get('X-User-Id') or session_user_id or '').strip()
        for candidate in (req_uid, hdr_uid):
            if candidate and candidate != auth_uid and role != 'admin':
                return None, 403, f"權限拒絕：嚴禁越權存取或偽造其他帳號資料 ({candidate})"
        # Admin explicitly inspecting a specific student on admin endpoints; otherwise bind strictly to auth_uid
        if role == 'admin' and req_uid and req_uid != auth_uid:
            return req_uid, 200, None
        return auth_uid, 200, None

    # Allow verified admin token inspecting a target userId on admin routes
    if verify_admin_token(headers):
        target = str(requested_user_id or session_user_id or 'admin_console').strip()
        return target, 200, None

    return None, 401, "未登入或缺少驗證 Token，請先登入帳號"


def now_iso() -> str:
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def upsert_user_memory(user_id: str, category: str, mem_key: str, content: str, source: str = 'auto', rule_json: dict = None):
    if not user_id or not content:
        return
    mem_id = hashlib.md5(f"{user_id}::{category}::{mem_key}".encode('utf-8')).hexdigest()[:16]
    ts = now_iso()
    rec_date = ts[:10]
    r_json = json.dumps(rule_json or {}, ensure_ascii=False)
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO user_memories (id, user_id, category, mem_key, content, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, category, mem_key) DO UPDATE SET
                content = excluded.content,
                source = excluded.source,
                updated_at = excluded.updated_at
        """, (mem_id, user_id, category, mem_key, content.strip(), source, ts))
        conn.execute("""
            INSERT INTO episodic_memory (id, user_id, record_date, scope, category, mem_key, content, rule_json, source, updated_at)
            VALUES (?, ?, ?, 'user', ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, category, mem_key) DO UPDATE SET
                record_date = excluded.record_date,
                content = excluded.content,
                rule_json = excluded.rule_json,
                source = excluded.source,
                updated_at = excluded.updated_at
        """, (mem_id, user_id, rec_date, category, mem_key, content.strip(), r_json, source, ts))
        conn.commit()
    finally:
        conn.close()


def append_conversation_log(user_id: str, role: str, text: str, agent: str = '', route: str = '', is_welcome: bool = False):
    if not user_id or not text:
        return
    clean_txt = text.strip()
    ts = now_iso()
    rec_date = ts[:10]
    welcome_int = 1 if (is_welcome or any(p in clean_txt for p in ('準備開練了嗎', '準備好開練', '我是你的私人教練', '歡迎回來', 'Ready to train', '今日想操咩'))) else 0
    conn = get_db()
    try:
        # Deduplicate identical role+text logged within the last 4 seconds (e.g. when both /api/coach/chat and /api/memory/extract fire)
        recent = conn.execute(
            "SELECT role, text, created_at FROM chat_history WHERE user_id = ? ORDER BY id DESC LIMIT 2",
            (user_id,)
        ).fetchall()
        for r in recent:
            if r['role'] == role and r['text'] == clean_txt:
                try:
                    dt_prev = datetime.datetime.strptime(r['created_at'], '%Y-%m-%d %H:%M:%S')
                    dt_now = datetime.datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
                    if abs((dt_now - dt_prev).total_seconds()) <= 4:
                        return
                except Exception:
                    pass
        conn.execute(
            "INSERT INTO user_conversations (user_id, role, text, agent, route, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, role, clean_txt, agent or '', route or '', ts)
        )
        conn.execute(
            "INSERT INTO chat_history (user_id, record_date, role, text, agent, route, is_welcome, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, rec_date, role, clean_txt, agent or '', route or '', welcome_int, ts)
        )
        conn.commit()
    finally:
        conn.close()


def fetch_stateless_recent_turns(user_id: str, max_turns: int = 4) -> list:
    """
    Stateless Request-Scoped History Loader:
    Reads ONLY this user_id's most recent 3–5 real turns from chat_history (excluding welcome messages).
    """
    if not user_id:
        return []
    limit_msgs = max(2, min(10, int(max_turns) * 2))
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT role, text, is_welcome FROM chat_history WHERE user_id = ? AND is_welcome = 0 ORDER BY id DESC LIMIT ?",
            (user_id, limit_msgs)
        ).fetchall()
    finally:
        conn.close()
    turns = []
    for r in reversed(rows):
        txt = str(r['text'] or '').strip()
        if not txt:
            continue
        if any(p in txt for p in ('準備開練了嗎', '準備好開練', '我是你的私人教練', '歡迎回來', 'Ready to train', '今日想操咩')):
            continue
        norm_role = 'assistant' if r['role'] in ('assistant', 'ai', 'model') else 'user'
        turns.append({'role': norm_role, 'content': txt[:500]})
    return turns


def extract_deterministic_memories(user_id: str, text: str, event_type: str = 'chat', meal_info: dict = None, workout_info: dict = None):
    """Fast, zero-latency rule-based memory extraction with automatic deduplication per user_id."""
    t = (text or '').strip()

    # 1. Meal event patterns
    if event_type == 'meal' and isinstance(meal_info, dict):
        f_name = str(meal_info.get('name', '')).strip()
        cal = int(meal_info.get('calories', 0) or 0)
        prot = int(meal_info.get('protein', 0) or 0)
        if any(k in f_name for k in ['麥當勞', '漢堡', '薯條', '炸雞', '肯德基', '可樂', '披薩', '速食']):
            upsert_user_memory(user_id, 'diet_preference', 'fast_food_habit', f'偶爾或經常外食速食餐點（曾紀錄：{f_name}，約 {cal} 大卡）', 'meal_log')
        elif prot >= 30:
            upsert_user_memory(user_id, 'diet_preference', 'high_protein_meal', f'常吃高蛋白正餐（例如：{f_name}，蛋白質 {prot}g）', 'meal_log')

    # 2. Text / conversation facts
    if t:
        # Allergies / dietary restrictions (independent checks so multiple facts in one sentence are all captured)
        matched_specific_allergy = False
        if '海鮮過敏' in t or ('海鮮' in t and '過敏' in t):
            upsert_user_memory(user_id, 'allergy_restriction', 'seafood', '對海鮮過敏，需完全避開魚蝦貝類', 'chat_extract')
            matched_specific_allergy = True
        if '乳糖不耐' in t or ('牛奶' in t and ('拉肚子' in t or '過敏' in t or '不能喝' in t)):
            upsert_user_memory(user_id, 'allergy_restriction', 'dairy', '乳糖不耐或避免乳製品（建議選擇分離乳清或豆漿）', 'chat_extract')
            matched_specific_allergy = True
        if any(k in t for k in ['不吃牛', '不能吃牛', '忌牛', '牛肉過敏']):
            upsert_user_memory(user_id, 'allergy_restriction', 'no_beef', '飲食忌口：不吃牛肉，蛋白質建議改配雞胸、水煮蛋或植物性蛋白', 'chat_extract')
            matched_specific_allergy = True
        if '素食' in t or '吃素' in t:
            upsert_user_memory(user_id, 'allergy_restriction', 'vegetarian', '素食飲食偏好，需優先搭配豆腐、豆漿與植物性蛋白', 'chat_extract')
            matched_specific_allergy = True
        if not matched_specific_allergy:
            allergy_m = re.search(r'(?:我對|會對|不能吃|不吃|忌口|過敏)\s*([^\s，,。！!？?]{1,12})', t)
            if allergy_m:
                item = allergy_m.group(1)
                if len(item) >= 1 and item not in ('什麼', '這個', '那個', '多少'):
                    upsert_user_memory(user_id, 'allergy_restriction', f'avoid_{hashlib.md5(item.encode()).hexdigest()[:6]}', f'飲食忌口／過敏：{item}', 'chat_extract')

        # Fast food / diet preferences
        if any(k in t for k in ['麥當勞', '肯德基', '漢堡', '薯條', '炸雞', '速食']):
            upsert_user_memory(user_id, 'diet_preference', 'fast_food_habit', '外食或減壓時常接觸麥當勞等速食餐點', 'chat_extract')
        if any(k in t for k in ['高蛋白', '雞胸', '乳清', '水煮蛋']):
            upsert_user_memory(user_id, 'diet_preference', 'high_protein_preference', '主動重視並攝取雞胸肉、雞蛋或乳清等高蛋白食物', 'chat_extract')

        # Goal mentions
        if '增肌' in t:
            upsert_user_memory(user_id, 'goal', 'primary_goal', '目前處於增肌期，需要微幅熱量盈餘與高蛋白支持', 'chat_extract')
        elif '減脂' in t or '減肥' in t or '瘦身' in t:
            upsert_user_memory(user_id, 'goal', 'primary_goal', '目前處於減脂期，優先控制總熱量赤字與油脂並保住肌肉', 'chat_extract')

        # Injury / joint pain / biomechanical frame & grip history (Mandarin + HK Cantonese)
        if re.search(r'(?:骨架|手腕|腕圍|腕).{0,5}(?:細|偏細|較細|很細|好細|幼|好幼|較幼|偏幼|很幼|瘦)|(?:細骨架)|(?:四肢|手腳).{0,5}(?:長|偏長|比較長)|長手長腳', t):
            upsert_user_memory(user_id, 'injury_history', 'small_frame', '骨架偏細／手腕較幼，推類動作建議配戴護腕（橫跨腕關節）並優先使用低腕關節壓力器械', 'chat_extract')
        if re.search(r'(?:手腕|腕關節|腕).{0,14}(?:痛|會痛|好痛|刺痛|不適|唔舒服|痠|酸|怪|壓|折)|折腕', t):
            upsert_user_memory(user_id, 'injury_history', 'wrist_pain', '做槓鈴臥推或推舉時手腕容易疼痛／折腕，優先改用座姿器械推胸並配戴護腕穩定手腕', 'chat_extract')
        if re.search(r'(?:手|前臂).{0,5}(?:先酸|先痠|先累)|握不住|握力(?:不夠|不足)|滑掉', t):
            upsert_user_memory(user_id, 'exercise_preference', 'grip_bottleneck', '練背或拉類動作常出現手先酸、握不住的握力瓶頸，正式重組建議配戴拉力帶', 'chat_extract')

        for joint_kw, j_key, j_label in [
            (['肩膀痛', '肩痛', '左肩', '右肩'], 'shoulder_pain', '肩關節曾有不適或夾擠風險，推舉與臥推須注意熱身'),
            (['腰痠', '腰痛', '下背痛'], 'lower_back', '下背／腰部曾有疲勞不適，深蹲硬舉需嚴守核心張力'),
            (['膝蓋痛', '膝痛'], 'knee_pain', '膝關節曾有不適感，下肢訓練可優先考慮腿推機或調整蹲距'),
            (['手肘痛'], 'wrist_elbow', '肘關節容易受壓，建議控制離心並避免過度鎖死')
        ]:
            if any(k in t for k in joint_kw):
                upsert_user_memory(user_id, 'injury_history', j_key, j_label, 'chat_extract')

        # Exercise likes / dislikes
        dislike_m = re.search(r'(?:討厭|不喜歡|不想做|怕做)\s*(深蹲|臥推|硬舉|肩推|划船|引體向上|有氧)', t)
        if dislike_m:
            ex = dislike_m.group(1)
            upsert_user_memory(user_id, 'exercise_preference', f'dislike_{ex}', f'偏好調整：較不喜歡【{ex}】，可適時替換同肌群替代動作', 'chat_extract')

        # Sleep / routine habits
        if any(k in t for k in ['熬夜', '失眠', '只睡', '凌晨', '晚睡']):
            upsert_user_memory(user_id, 'routine_habit', 'sleep_pattern', '近期有熬夜或睡眠不足傾向，需留意神經累積疲勞', 'chat_extract')


def background_ollama_memory_extract(user_id: str, text: str):
    """Non-blocking background semantic memory extraction via fast local model without contending with live chat."""
    clean_text = (text or '').strip()
    if len(clean_text) < 8:
        return
    if not re.search(r'(?:不吃|過敏|痛|傷|目標|增肌|減脂|減重|瘦|素|睡|作息|習慣|喜歡|討厭|護腕|拉力帶|手腕|膝|腰|肩|肘|每週|一天|公斤)', clean_text, re.I):
        return
    try:
        # Defer briefly while any active user chat stream is running to avoid Ollama GPU queue contention
        for _ in range(16):
            with _LIVE_CHAT_LOCK:
                if _LIVE_CHAT_ACTIVE == 0:
                    break
            time.sleep(0.25)
        time.sleep(0.6)
        model_name = discover_ollama_model(PREFERRED_ROUTER_MODELS)
        if not model_name:
            return
        prompt = (
            "從這句使用者訊息萃取長期有效的健身/飲食/身體事實，只問一次或打招呼請回 []。\n"
            '輸出 JSON 陣列 [{"category":"diet_preference|allergy_restriction|goal|injury_history|routine_habit|exercise_preference","key":"english_key","content":"繁體中文簡述"}]\n'
            f"訊息：{clean_text}"
        )
        payload = {
            'model': model_name,
            'messages': [{'role': 'user', 'content': prompt}],
            'stream': False,
            'format': 'json',
            'keep_alive': '30m',
            'options': {'num_ctx': 1024, 'num_predict': 120, 'temperature': 0.1}
        }
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        raw = data.get('message', {}).get('content', '').strip()
        raw = re.sub(r'<think>[\s\S]*?</think>', '', raw)
        raw = re.sub(r'```(?:json)?', '', raw, flags=re.IGNORECASE).replace('```', '').strip()
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else (parsed.get('memories', []) if isinstance(parsed, dict) else [])
        valid_cats = {'diet_preference', 'allergy_restriction', 'goal', 'injury_history', 'routine_habit', 'exercise_preference'}
        for item in items[:4]:
            if isinstance(item, dict) and item.get('category') in valid_cats and item.get('content'):
                mem_key = re.sub(r'[^a-zA-Z0-9_]', '_', str(item.get('key') or 'fact'))[:32]
                upsert_user_memory(user_id, item['category'], mem_key, str(item['content']), 'ollama_extract')
    except Exception:
        pass


def load_biomechanics_meta() -> dict:
    meta_path = os.path.join(RAG_DIR, 'biomechanics_meta.json')
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


BIOMECHANICS_META = load_biomechanics_meta()


def default_coach_memory_profile(user_id: str) -> dict:
    return {
        'userId': user_id,
        'anthropometrics': {
            'wristCircumferenceCm': None,
            'injuryHistory': []
        },
        'episodicExceptions': [],
        'recoveryBaseline': {
            'avgSleepHours': 7.5,
            'muscleRecoverySpeed': {
                'chest': 'normal', 'back': 'normal', 'legs': 'normal',
                'shoulders': 'normal', 'arms': 'normal', 'core': 'normal'
            }
        }
    }


def get_coach_memory_profile(user_id: str) -> dict:
    profile = default_coach_memory_profile(user_id)
    if not user_id:
        return profile
    conn = get_db()
    try:
        row = conn.execute("SELECT profile_json FROM coach_memory_profiles WHERE user_id = ?", (user_id,)).fetchone()
        if row and row['profile_json']:
            stored = json.loads(row['profile_json'])
            if isinstance(stored, dict):
                anth = stored.get('anthropometrics') or {}
                recb = stored.get('recoveryBaseline') or {}
                profile['anthropometrics'] = {
                    'wristCircumferenceCm': anth.get('wristCircumferenceCm'),
                    'injuryHistory': anth.get('injuryHistory') if isinstance(anth.get('injuryHistory'), list) else []
                }
                profile['episodicExceptions'] = stored.get('episodicExceptions') if isinstance(stored.get('episodicExceptions'), list) else []
                spd = dict(profile['recoveryBaseline']['muscleRecoverySpeed'])
                if isinstance(recb.get('muscleRecoverySpeed'), dict):
                    spd.update(recb['muscleRecoverySpeed'])
                profile['recoveryBaseline'] = {
                    'avgSleepHours': recb.get('avgSleepHours', 7.5),
                    'muscleRecoverySpeed': spd
                }
        u_row = conn.execute("SELECT frame_type FROM users_directory WHERE user_id = ?", (user_id,)).fetchone()
        if u_row and u_row['frame_type'] == 'small' and not profile['anthropometrics'].get('wristCircumferenceCm'):
            profile['anthropometrics']['wristCircumferenceCm'] = 15.5
    except Exception:
        pass
    finally:
        conn.close()
    return profile


def save_coach_memory_profile(user_id: str, profile: dict) -> dict:
    clean = default_coach_memory_profile(user_id)
    if isinstance(profile, dict):
        anth = profile.get('anthropometrics') or {}
        recb = profile.get('recoveryBaseline') or {}
        clean['anthropometrics'] = {
            'wristCircumferenceCm': anth.get('wristCircumferenceCm'),
            'injuryHistory': anth.get('injuryHistory') if isinstance(anth.get('injuryHistory'), list) else []
        }
        clean['episodicExceptions'] = profile.get('episodicExceptions') if isinstance(profile.get('episodicExceptions'), list) else []
        spd = dict(clean['recoveryBaseline']['muscleRecoverySpeed'])
        if isinstance(recb.get('muscleRecoverySpeed'), dict):
            spd.update(recb['muscleRecoverySpeed'])
        clean['recoveryBaseline'] = {
            'avgSleepHours': recb.get('avgSleepHours', 7.5),
            'muscleRecoverySpeed': spd
        }
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO coach_memory_profiles (user_id, profile_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                profile_json = excluded.profile_json,
                updated_at = excluded.updated_at
        """, (user_id, json.dumps(clean, ensure_ascii=False), now_iso()))
        conn.commit()
    finally:
        conn.close()
    return clean


def commit_episodic_exception(user_id: str, exception_rule: dict) -> dict:
    if not user_id or not isinstance(exception_rule, dict):
        return get_coach_memory_profile(user_id)
    ex_id = str(exception_rule.get('exerciseId') or '').strip()
    rule = str(exception_rule.get('rule') or 'ban').strip()
    if rule not in ('ban', 'require_gear', 'cap_weight'):
        rule = 'ban'
    reason = str(exception_rule.get('reason') or '關節安全保護例外規則').strip()
    joint = str(exception_rule.get('joint') or '').strip()
    updated_at = str(exception_rule.get('updatedAt') or now_iso())

    profile = get_coach_memory_profile(user_id)
    ex_list = [e for e in profile.get('episodicExceptions', []) if not (isinstance(e, dict) and e.get('exerciseId') == ex_id and e.get('rule') == rule)]
    entry = {
        'exerciseId': ex_id,
        'rule': rule,
        'reason': reason,
        'updatedAt': updated_at
    }
    if joint:
        entry['joint'] = joint
    if exception_rule.get('maxWeightKg') is not None:
        entry['maxWeightKg'] = exception_rule.get('maxWeightKg')
    ex_list.insert(0, entry)
    profile['episodicExceptions'] = ex_list[:30]

    if joint and exception_rule.get('severity'):
        inj_list = [j for j in profile['anthropometrics']['injuryHistory'] if not (isinstance(j, dict) and j.get('joint') == joint)]
        inj_list.insert(0, {
            'joint': joint,
            'severity': 'chronic' if exception_rule.get('severity') == 'chronic' else 'mild',
            'triggerMovements': [ex_id] if ex_id else []
        })
        profile['anthropometrics']['injuryHistory'] = inj_list[:12]

    saved = save_coach_memory_profile(user_id, profile)
    if ex_id:
        mem_key = f"episodic_{re.sub(r'[^a-zA-Z0-9_]', '_', ex_id)}_{rule}"[:48]
        upsert_user_memory(user_id, 'exercise_preference', mem_key, f"[{ex_id}] {rule}: {reason}", 'mcp_episodic', rule_json=entry)
    return saved


def _safe_user_dict(u_row) -> dict | None:
    if not u_row:
        return None
    d = dict(u_row)
    d['has_password'] = bool(d.get('password_hash'))
    d.pop('password_hash', None)
    return d


def fetch_user_context_bundle(user_id: str):
    """Strictly retrieve only WHERE user_id = ? memories, 3-day snapshots, coach profile, and recent dialog."""
    conn = get_db()
    try:
        u_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (user_id,)).fetchone()
        m_rows = conn.execute(
            "SELECT id, category, mem_key, content, rule_json, source, updated_at FROM episodic_memory WHERE user_id = ? AND scope = 'user' ORDER BY updated_at DESC",
            (user_id,)
        ).fetchall()
        if not m_rows:
            m_rows = conn.execute(
                "SELECT id, category, mem_key, content, '{}' AS rule_json, source, updated_at FROM user_memories WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,)
            ).fetchall()
        s_rows = conn.execute(
            "SELECT date_str, workout_summary, nutrition_summary, recovery_summary, updated_at FROM user_snapshots WHERE user_id = ? ORDER BY date_str DESC LIMIT 3",
            (user_id,)
        ).fetchall()
        c_rows = conn.execute(
            "SELECT id, record_date, role, text, agent, route, is_welcome, created_at FROM chat_history WHERE user_id = ? AND is_welcome = 0 ORDER BY id DESC LIMIT 12",
            (user_id,)
        ).fetchall()
        return {
            'user': _safe_user_dict(u_row),
            'memories': [dict(r) for r in m_rows],
            'snapshots': [dict(r) for r in s_rows],
            'conversations': list(reversed([dict(r) for r in c_rows])),
            'coachProfile': get_coach_memory_profile(user_id)
        }
    finally:
        conn.close()


def fetch_user_bootstrap_payload(user_id: str) -> dict:
    """
    Authoritative Hydration Payload for GET /api/user/bootstrap:
    Strictly queries WHERE user_id = :current_user_id across all 6 partitioned tables.
    """
    d_str = today_iso()
    bundle = fetch_user_context_bundle(user_id)
    u_dict = bundle.get('user') or {}
    routines = []
    history_logs = []
    try:
        routines = json.loads(u_dict.get('routines_json') or '[]')
        if not isinstance(routines, list):
            routines = []
    except Exception:
        routines = []
    try:
        history_logs = json.loads(u_dict.get('history_json') or '[]')
        if not isinstance(history_logs, list):
            history_logs = []
    except Exception:
        history_logs = []

    conn = get_db()
    try:
        w_rows = conn.execute(
            "SELECT * FROM workout_logs WHERE user_id = ? ORDER BY record_date DESC, id DESC LIMIT 60",
            (user_id,)
        ).fetchall()
        d_rows = conn.execute(
            "SELECT * FROM diet_logs WHERE user_id = ? ORDER BY record_date DESC, id DESC LIMIT 60",
            (user_id,)
        ).fetchall()
        r_rows = conn.execute(
            "SELECT * FROM rest_logs WHERE user_id = ? ORDER BY record_date DESC LIMIT 30",
            (user_id,)
        ).fetchall()
    finally:
        conn.close()

    return {
        'userId': user_id,
        'dateStr': d_str,
        'user': u_dict,
        'routines': routines,
        'history': history_logs,
        'todayWorkouts': get_today_workouts(user_id, d_str),
        'todayNutrition': get_today_nutrition(user_id, d_str),
        'todayRecovery': get_today_recovery(user_id, d_str),
        'workoutLogs': [dict(r) for r in w_rows],
        'dietLogs': [dict(r) for r in d_rows],
        'restLogs': [dict(r) for r in r_rows],
        'memories': bundle['memories'],
        'episodicMemories': bundle['memories'],
        'coachProfile': bundle['coachProfile'],
        'conversations': bundle['conversations'],
        'snapshots': bundle['snapshots'],
    }


def now_ms() -> int:
    return int(time.time() * 1000)


def today_iso() -> str:
    return datetime.date.today().isoformat()


def insert_user_meal(user_id: str, date_str: str, meal_name: str, calories: float = 0, protein: float = 0, carbs: float = 0, fat: float = 0, source: str = 'manual') -> dict:
    d_str = (date_str or today_iso()).strip()
    ts = now_iso()
    m_name = str(meal_name).strip()
    cal_v = float(calories or 0)
    prot_v = float(protein or 0)
    carb_v = float(carbs or 0)
    fat_v = float(fat or 0)
    conn = get_db()
    try:
        cur = conn.execute(
            "INSERT INTO user_meals (user_id, date_str, meal_name, calories, protein, carbs, fat, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, d_str, m_name, cal_v, prot_v, carb_v, fat_v, ts)
        )
        dl_cur = conn.execute(
            "INSERT INTO diet_logs (user_id, record_date, meal_name, calories, protein, carbs, fat, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, d_str, m_name, cal_v, prot_v, carb_v, fat_v, source or 'manual', ts)
        )
        conn.commit()
        return {
            'id': cur.lastrowid,
            'dietLogId': dl_cur.lastrowid,
            'userId': user_id,
            'dateStr': d_str,
            'mealName': m_name,
            'calories': cal_v,
            'protein': prot_v,
            'carbs': carb_v,
            'fat': fat_v,
            'createdAt': ts,
        }
    finally:
        conn.close()


def get_today_nutrition(user_id: str, date_str: str = '') -> dict:
    d_str = (date_str or today_iso()).strip()
    conn = get_db()
    try:
        u_row = conn.execute("SELECT weight, goal, target_calories, target_protein FROM users_directory WHERE user_id = ?", (user_id,)).fetchone()
        weight = float(u_row['weight']) if (u_row and u_row['weight']) else 70.0
        goal = str(u_row['goal']) if (u_row and u_row['goal']) else 'muscle'
        target_cal = float(u_row['target_calories']) if (u_row and u_row['target_calories']) else (2200.0 if goal == 'muscle' else 1800.0)
        target_prot = float(u_row['target_protein']) if (u_row and u_row['target_protein']) else round(weight * (2.0 if goal == 'muscle' else 1.8))

        rows = conn.execute(
            "SELECT id, meal_name, calories, protein, carbs, fat, created_at FROM diet_logs WHERE user_id = ? AND record_date = ? ORDER BY id ASC",
            (user_id, d_str)
        ).fetchall()
        if not rows:
            rows = conn.execute(
                "SELECT id, meal_name, calories, protein, carbs, fat, created_at FROM user_meals WHERE user_id = ? AND date_str = ? ORDER BY id ASC",
                (user_id, d_str)
            ).fetchall()
        meals = [dict(r) for r in rows]
        c_cal = sum(float(r['calories'] or 0) for r in meals)
        c_prot = sum(float(r['protein'] or 0) for r in meals)
        c_carbs = sum(float(r['carbs'] or 0) for r in meals)
        c_fat = sum(float(r['fat'] or 0) for r in meals)
        return {
            'userId': user_id,
            'dateStr': d_str,
            'mealCount': len(meals),
            'meals': meals,
            'mealNames': [m['meal_name'] for m in meals],
            'consumedCalories': round(c_cal, 1),
            'targetCalories': round(target_cal, 1),
            'proteinConsumed': round(c_prot, 1),
            'proteinTarget': round(target_prot, 1),
            'proteinGapG': max(0, round(target_prot - c_prot)),
            'carbsConsumed': round(c_carbs, 1),
            'fatConsumed': round(c_fat, 1),
        }
    finally:
        conn.close()


def upsert_user_recovery(user_id: str, date_str: str = '', sleep_hours: float = None, sleep_quality: int = 3, readiness_score: float = None, soreness: dict = None) -> dict:
    d_str = (date_str or today_iso()).strip()
    ts = now_iso()
    sore_json = json.dumps(soreness if isinstance(soreness, dict) else {}, ensure_ascii=False)
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO user_recovery_logs (user_id, date_str, sleep_hours, sleep_quality, readiness_score, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, date_str) DO UPDATE SET
                sleep_hours = COALESCE(excluded.sleep_hours, user_recovery_logs.sleep_hours),
                sleep_quality = COALESCE(excluded.sleep_quality, user_recovery_logs.sleep_quality),
                readiness_score = COALESCE(excluded.readiness_score, user_recovery_logs.readiness_score),
                updated_at = excluded.updated_at
        """, (user_id, d_str, sleep_hours, sleep_quality, readiness_score, ts))
        conn.execute("""
            INSERT INTO rest_logs (user_id, record_date, sleep_hours, sleep_quality, soreness_json, readiness_score, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, record_date) DO UPDATE SET
                sleep_hours = COALESCE(excluded.sleep_hours, rest_logs.sleep_hours),
                sleep_quality = COALESCE(excluded.sleep_quality, rest_logs.sleep_quality),
                soreness_json = CASE WHEN excluded.soreness_json != '{}' THEN excluded.soreness_json ELSE rest_logs.soreness_json END,
                readiness_score = COALESCE(excluded.readiness_score, rest_logs.readiness_score),
                updated_at = excluded.updated_at
        """, (user_id, d_str, sleep_hours, sleep_quality, sore_json, readiness_score, ts))
        conn.commit()
    finally:
        conn.close()
    return get_today_recovery(user_id, d_str)


def get_today_recovery(user_id: str, date_str: str = '') -> dict | None:
    d_str = (date_str or today_iso()).strip()
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT user_id, record_date AS date_str, sleep_hours, sleep_quality, soreness_json, readiness_score, updated_at FROM rest_logs WHERE user_id = ? AND record_date = ?",
            (user_id, d_str)
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT user_id, date_str, sleep_hours, sleep_quality, '{}' AS soreness_json, readiness_score, updated_at FROM user_recovery_logs WHERE user_id = ? AND date_str = ?",
                (user_id, d_str)
            ).fetchone()
        if not row:
            return None
        try:
            sore_obj = json.loads(row['soreness_json'] or '{}')
        except Exception:
            sore_obj = {}
        return {
            'userId': row['user_id'],
            'dateStr': row['date_str'],
            'sleepHours': row['sleep_hours'],
            'sleepQuality': row['sleep_quality'],
            'soreness': sore_obj,
            'readinessScore': row['readiness_score'],
            'updatedAt': row['updated_at'],
        }
    finally:
        conn.close()


def upsert_workout_exercise(
    user_id: str,
    exercise_id: str,
    exercise_name: str,
    weight_kg: float = 0,
    sets: int = 3,
    reps_min: int = 8,
    reps_max: int = 12,
    routine_name: str = '',
    status: str = 'active',
    replaced_exercise_id: str = '',
    date_str: str = '',
    sets_list: list = None
) -> dict:
    d_str = (date_str or today_iso()).strip()
    ts = now_iso()
    sets_json_str = json.dumps(sets_list if isinstance(sets_list, list) else [], ensure_ascii=False)
    w_val = float(weight_kg or 0)
    s_val = int(sets or 3)
    rmin_val = int(reps_min or 8)
    rmax_val = int(reps_max or 12)
    conn = get_db()
    try:
        if replaced_exercise_id:
            existing = conn.execute(
                "SELECT id FROM user_workouts WHERE user_id = ? AND date_str = ? AND exercise_id = ? ORDER BY id DESC LIMIT 1",
                (user_id, d_str, replaced_exercise_id)
            ).fetchone()
            if existing:
                conn.execute("""
                    UPDATE user_workouts
                    SET exercise_id = ?, exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                        routine_name = ?, status = ?, replaced_exercise_id = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                """, (exercise_id, exercise_name, w_val, s_val, rmin_val, rmax_val, routine_name or '', status or 'active', replaced_exercise_id, ts, existing['id'], user_id))
            ex_wl = conn.execute(
                "SELECT id FROM workout_logs WHERE user_id = ? AND record_date = ? AND exercise_id = ? ORDER BY id DESC LIMIT 1",
                (user_id, d_str, replaced_exercise_id)
            ).fetchone()
            if ex_wl:
                conn.execute("""
                    UPDATE workout_logs
                    SET exercise_id = ?, exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                        routine_name = ?, sets_json = ?, status = ?, replaced_exercise_id = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                """, (exercise_id, exercise_name, w_val, s_val, rmin_val, rmax_val, routine_name or '', sets_json_str, status or 'active', replaced_exercise_id, ts, ex_wl['id'], user_id))
                conn.commit()
                return {'id': ex_wl['id'], 'userId': user_id, 'dateStr': d_str, 'exerciseId': exercise_id, 'exerciseName': exercise_name, 'weightKg': w_val, 'sets': s_val, 'repsMin': rmin_val, 'repsMax': rmax_val, 'replacedExerciseId': replaced_exercise_id, 'updatedAt': ts}

        existing = conn.execute(
            "SELECT * FROM user_workouts WHERE user_id = ? AND date_str = ? AND exercise_id = ? ORDER BY id DESC LIMIT 1",
            (user_id, d_str, exercise_id)
        ).fetchone()
        was_insert = existing is None
        prev_snapshot = dict(existing) if existing is not None else None
        if existing:
            conn.execute("""
                UPDATE user_workouts
                SET exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                    routine_name = COALESCE(NULLIF(?, ''), routine_name), status = ?, replaced_exercise_id = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
            """, (exercise_name, w_val, s_val, rmin_val, rmax_val, routine_name or '', status or 'active', replaced_exercise_id or '', ts, existing['id'], user_id))
            row_id = existing['id']
        else:
            cur = conn.execute("""
                INSERT INTO user_workouts (user_id, date_str, routine_name, exercise_id, exercise_name, weight_kg, sets, reps_min, reps_max, status, replaced_exercise_id, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, d_str, routine_name or '', exercise_id, exercise_name, w_val, s_val, rmin_val, rmax_val, status or 'active', replaced_exercise_id or '', ts))
            row_id = cur.lastrowid

        ex_wl = conn.execute(
            "SELECT * FROM workout_logs WHERE user_id = ? AND record_date = ? AND exercise_id = ? ORDER BY id DESC LIMIT 1",
            (user_id, d_str, exercise_id)
        ).fetchone()
        prev_wl_snapshot = dict(ex_wl) if ex_wl is not None else None
        if ex_wl:
            wl_row_id = ex_wl['id']
            conn.execute("""
                UPDATE workout_logs
                SET exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                    routine_name = COALESCE(NULLIF(?, ''), routine_name),
                    sets_json = CASE WHEN ? != '[]' THEN ? ELSE sets_json END,
                    status = ?, replaced_exercise_id = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
            """, (exercise_name, w_val, s_val, rmin_val, rmax_val, routine_name or '', sets_json_str, sets_json_str, status or 'active', replaced_exercise_id or '', ts, wl_row_id, user_id))
        else:
            wl_cur = conn.execute("""
                INSERT INTO workout_logs (user_id, record_date, routine_name, exercise_id, exercise_name, weight_kg, sets, reps_min, reps_max, sets_json, status, replaced_exercise_id, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, d_str, routine_name or '', exercise_id, exercise_name, w_val, s_val, rmin_val, rmax_val, sets_json_str, status or 'active', replaced_exercise_id or '', ts))
            wl_row_id = wl_cur.lastrowid

        conn.commit()
        return {
            'id': row_id,
            'workoutLogId': wl_row_id,
            'wasInsert': was_insert,
            'previousSnapshot': {
                'user_workouts': prev_snapshot,
                'workout_logs': prev_wl_snapshot,
            },
            'userId': user_id,
            'dateStr': d_str,
            'routineName': routine_name or '',
            'exerciseId': exercise_id,
            'exerciseName': exercise_name,
            'weightKg': w_val,
            'sets': s_val,
            'repsMin': rmin_val,
            'repsMax': rmax_val,
            'status': status or 'active',
            'replacedExerciseId': replaced_exercise_id or '',
            'updatedAt': ts,
        }
    finally:
        conn.close()


def get_today_workouts(user_id: str, date_str: str = '') -> list:
    d_str = (date_str or today_iso()).strip()
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, user_id, record_date AS date_str, routine_name, exercise_id, exercise_name, weight_kg, sets, reps_min, reps_max, sets_json, status, replaced_exercise_id, updated_at FROM workout_logs WHERE user_id = ? AND record_date = ? ORDER BY id ASC",
            (user_id, d_str)
        ).fetchall()
        if not rows:
            rows = conn.execute(
                "SELECT * FROM user_workouts WHERE user_id = ? AND date_str = ? ORDER BY id ASC",
                (user_id, d_str)
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def save_telemetry_log(record: dict) -> dict:
    trace_id = str(record.get('trace_id') or f"tr_{uuid.uuid4().hex[:12]}")
    t_in = record.get('t_input_received')
    t_jev = record.get('t_jev_done')
    t_mcp = record.get('t_mcp_done')
    t_first = record.get('t_first_response')
    t_e2e = record.get('t_e2e_complete')

    def _diff(end_ts, start_ts):
        if end_ts is None or start_ts is None:
            return None
        return max(0.0, round(float(end_ts) - float(start_ts), 2))

    intent_ms = record.get('intent_latency_ms') if record.get('intent_latency_ms') is not None else _diff(t_jev, t_in)
    exec_ms = record.get('execution_latency_ms') if record.get('execution_latency_ms') is not None else _diff(t_mcp, t_in)
    ttft_ms = record.get('ttft_ms') if record.get('ttft_ms') is not None else _diff(t_first, t_in)
    e2e_ms = record.get('e2e_latency_ms') if record.get('e2e_latency_ms') is not None else _diff(t_e2e, t_in)

    trig_agents = record.get('triggered_agents')
    if not isinstance(trig_agents, str):
        trig_agents = json.dumps(trig_agents if isinstance(trig_agents, list) else [], ensure_ascii=False)

    mcp_tools = record.get('mcp_tools_called')
    if not isinstance(mcp_tools, str):
        mcp_tools = json.dumps(mcp_tools if isinstance(mcp_tools, list) else [], ensure_ascii=False)

    mcp_write_val = record.get('mcp_write_success')
    if mcp_write_val is not None:
        mcp_write_val = 1 if bool(mcp_write_val) else 0

    ts = now_iso()
    rec_date = str(record.get('record_date') or ts[:10])
    uid_val = str(record.get('user_id') or 'anonymous').strip() or 'anonymous'
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO telemetry_logs (
                trace_id, user_id, record_date, source, input_text,
                t_input_received, t_jev_done, t_mcp_done, t_first_response, t_e2e_complete,
                intent_latency_ms, execution_latency_ms, ttft_ms, e2e_latency_ms,
                detected_intent, triggered_agents, system2_intervened, mcp_tools_called,
                mcp_write_success, language_mode, coach_persona, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trace_id) DO UPDATE SET
                record_date = COALESCE(NULLIF(telemetry_logs.record_date, ''), excluded.record_date),
                t_jev_done = COALESCE(excluded.t_jev_done, telemetry_logs.t_jev_done),
                t_mcp_done = COALESCE(excluded.t_mcp_done, telemetry_logs.t_mcp_done),
                t_first_response = COALESCE(excluded.t_first_response, telemetry_logs.t_first_response),
                t_e2e_complete = COALESCE(excluded.t_e2e_complete, telemetry_logs.t_e2e_complete),
                intent_latency_ms = COALESCE(excluded.intent_latency_ms, telemetry_logs.intent_latency_ms),
                execution_latency_ms = COALESCE(excluded.execution_latency_ms, telemetry_logs.execution_latency_ms),
                ttft_ms = COALESCE(excluded.ttft_ms, telemetry_logs.ttft_ms),
                e2e_latency_ms = COALESCE(excluded.e2e_latency_ms, telemetry_logs.e2e_latency_ms),
                detected_intent = COALESCE(NULLIF(excluded.detected_intent, ''), telemetry_logs.detected_intent),
                triggered_agents = COALESCE(NULLIF(excluded.triggered_agents, '[]'), telemetry_logs.triggered_agents),
                system2_intervened = MAX(telemetry_logs.system2_intervened, excluded.system2_intervened),
                mcp_tools_called = COALESCE(NULLIF(excluded.mcp_tools_called, '[]'), telemetry_logs.mcp_tools_called),
                mcp_write_success = COALESCE(excluded.mcp_write_success, telemetry_logs.mcp_write_success),
                language_mode = COALESCE(NULLIF(excluded.language_mode, ''), telemetry_logs.language_mode),
                coach_persona = COALESCE(NULLIF(excluded.coach_persona, ''), telemetry_logs.coach_persona),
                status = excluded.status
        """, (
            trace_id,
            uid_val,
            rec_date,
            str(record.get('source') or 'chat'),
            str(record.get('input_text') or '')[:200],
            t_in, t_jev, t_mcp, t_first, t_e2e,
            intent_ms, exec_ms, ttft_ms, e2e_ms,
            str(record.get('detected_intent') or ''),
            trig_agents,
            1 if record.get('system2_intervened') else 0,
            mcp_tools,
            mcp_write_val,
            str(record.get('language_mode') or 'zh'),
            str(record.get('coach_persona') or ''),
            str(record.get('status') or 'ok'),
            ts
        ))
        conn.commit()
    finally:
        conn.close()
    return {
        'trace_id': trace_id,
        'user_id': uid_val,
        'record_date': rec_date,
        't_input_received': t_in,
        't_jev_done': t_jev,
        't_mcp_done': t_mcp,
        't_first_response': t_first,
        't_e2e_complete': t_e2e,
        'intent_latency_ms': intent_ms,
        'execution_latency_ms': exec_ms,
        'ttft_ms': ttft_ms,
        'e2e_latency_ms': e2e_ms,
    }


def complete_telemetry_log(trace_id: str, t_e2e_complete: int = None, t_first_response: int = None, extra: dict = None) -> dict | None:
    if not trace_id:
        return None
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM telemetry_logs WHERE trace_id = ?", (trace_id,)).fetchone()
        if not row:
            return None
        t_in = row['t_input_received']
        eff_e2e = int(t_e2e_complete) if t_e2e_complete is not None else now_ms()
        eff_first = int(t_first_response) if t_first_response is not None else row['t_first_response']
        e2e_ms = max(0.0, round(float(eff_e2e - t_in), 2)) if t_in is not None else row['e2e_latency_ms']
        ttft_ms = max(0.0, round(float(eff_first - t_in), 2)) if (eff_first is not None and t_in is not None) else row['ttft_ms']
        conn.execute("""
            UPDATE telemetry_logs
            SET t_e2e_complete = ?, e2e_latency_ms = ?,
                t_first_response = COALESCE(?, t_first_response),
                ttft_ms = COALESCE(?, ttft_ms)
            WHERE trace_id = ?
        """, (eff_e2e, e2e_ms, eff_first, ttft_ms, trace_id))
        conn.commit()
        updated = conn.execute("SELECT * FROM telemetry_logs WHERE trace_id = ?", (trace_id,)).fetchone()
        return dict(updated) if updated else None
    finally:
        conn.close()


def _calc_latency_stats(values: list) -> dict:
    clean = sorted(float(v) for v in values if v is not None and float(v) >= 0)
    n = len(clean)
    if n == 0:
        return {'count': 0, 'p50': None, 'p95': None, 'avg': None, 'min': None, 'max': None}

    def _pct(p: float) -> float:
        if n == 1:
            return clean[0]
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return clean[lo]
        return clean[lo] + (clean[hi] - clean[lo]) * (idx - lo)

    return {
        'count': n,
        'p50': round(_pct(0.50), 1),
        'p95': round(_pct(0.95), 1),
        'avg': round(sum(clean) / n, 1),
        'min': round(clean[0], 1),
        'max': round(clean[-1], 1),
    }


def load_latest_e2e_report() -> dict | None:
    if not os.path.exists(E2E_REPORT_PATH):
        return None
    try:
        with open(E2E_REPORT_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def compute_telemetry_summary(limit_recent: int = 40, filter_user_id: str = '') -> dict:
    conn = get_db()
    try:
        uid_f = str(filter_user_id or '').strip()
        if uid_f:
            rows = conn.execute(
                "SELECT * FROM telemetry_logs WHERE user_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 500",
                (uid_f,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM telemetry_logs ORDER BY created_at DESC, rowid DESC LIMIT 500").fetchall()
        all_logs = [dict(r) for r in rows]
    finally:
        conn.close()

    for r in all_logs:
        try:
            r['triggered_agents'] = json.loads(r['triggered_agents'] or '[]')
        except Exception:
            r['triggered_agents'] = []
        try:
            r['mcp_tools_called'] = json.loads(r['mcp_tools_called'] or '[]')
        except Exception:
            r['mcp_tools_called'] = []
        r['system2_intervened'] = bool(r.get('system2_intervened'))

    latencies = {
        'intent_understanding': _calc_latency_stats([r['intent_latency_ms'] for r in all_logs]),
        'understand_and_execute': _calc_latency_stats([r['execution_latency_ms'] for r in all_logs]),
        'first_response': _calc_latency_stats([r['ttft_ms'] for r in all_logs]),
        'e2e_total': _calc_latency_stats([r['e2e_latency_ms'] for r in all_logs]),
    }

    total_requests = len(all_logs)
    system2_interventions = sum(1 for r in all_logs if r['system2_intervened'])
    write_attempts = [r for r in all_logs if r.get('mcp_write_success') is not None]
    write_ok = sum(1 for r in write_attempts if r.get('mcp_write_success') == 1)
    mcp_write_rate = round((write_ok / len(write_attempts)) * 100, 1) if write_attempts else None

    intent_valid_rows = [r for r in all_logs if r.get('detected_intent')]
    intent_ok_live = sum(1 for r in intent_valid_rows if r.get('status') == 'ok' and r.get('detected_intent') in VALID_SEMANTIC_INTENTS)

    e2e_report = load_latest_e2e_report()
    intent_accuracy_pct = None
    intent_denom = 0
    bilingual_pass_pct = None
    bilingual_denom = 0

    if e2e_report and isinstance(e2e_report.get('summary'), dict):
        s = e2e_report['summary']
        if s.get('intentTotal', 0) > 0:
            intent_denom = int(s['intentTotal'])
            intent_accuracy_pct = round((float(s.get('intentPassed', 0)) / intent_denom) * 100, 1)
        if s.get('bilingualTotal', 0) > 0:
            bilingual_denom = int(s['bilingualTotal'])
            bilingual_pass_pct = round((float(s.get('bilingualPassed', 0)) / bilingual_denom) * 100, 1)
    elif intent_valid_rows:
        intent_denom = len(intent_valid_rows)
        intent_accuracy_pct = round((intent_ok_live / intent_denom) * 100, 1)

    intent_dist = {}
    lang_dist = {}
    for r in all_logs:
        it = r.get('detected_intent') or 'UNKNOWN'
        intent_dist[it] = intent_dist.get(it, 0) + 1
        lg = r.get('language_mode') or 'zh'
        lang_dist[lg] = lang_dist.get(lg, 0) + 1

    return {
        'generatedAt': now_iso(),
        'totalRequests': total_requests,
        'latencies': latencies,
        'accuracy': {
            'intentRoutingAccuracyPct': intent_accuracy_pct,
            'intentRoutingDenominator': intent_denom,
            'system2InterventionsCount': system2_interventions,
            'mcpWriteSuccessRatePct': mcp_write_rate,
            'mcpWriteSuccessCount': write_ok,
            'mcpWriteAttemptsCount': len(write_attempts),
            'bilingualPassRatePct': bilingual_pass_pct,
            'bilingualDenominator': bilingual_denom,
        },
        'distributions': {
            'intents': intent_dist,
            'languages': lang_dist,
        },
        'e2eReport': e2e_report,
        'recentLogs': all_logs[:limit_recent],
    }


def export_telemetry_csv() -> bytes:
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM telemetry_logs ORDER BY created_at DESC, rowid DESC LIMIT 1000").fetchall()
        all_logs = [dict(r) for r in rows]
    finally:
        conn.close()

    buf = io.StringIO()
    cols = [
        'trace_id', 'created_at', 'user_id', 'source', 'detected_intent',
        'triggered_agents', 'system2_intervened', 'mcp_tools_called', 'mcp_write_success',
        'language_mode', 'coach_persona', 'intent_latency_ms', 'execution_latency_ms',
        'ttft_ms', 'e2e_latency_ms', 't_input_received', 't_jev_done', 't_mcp_done',
        't_first_response', 't_e2e_complete', 'status', 'input_text'
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in all_logs:
        writer.writerow({k: r.get(k, '') for k in cols})
    return ('\ufeff' + buf.getvalue()).encode('utf-8')


_E2E_RUN_LOCK = threading.Lock()


def run_e2e_suite_sync() -> dict:
    script_path = os.path.join(BASE_DIR, 'tests', 'e2e_coach_verification.py')
    if not os.path.exists(script_path):
        return {'success': False, 'error': '找不到自動化測試腳本 tests/e2e_coach_verification.py'}
    if not _E2E_RUN_LOCK.acquire(blocking=False):
        return {'success': False, 'error': 'E2E 測試目前正在執行中，請稍候再試'}
    try:
        proc = subprocess.run(
            [sys.executable, script_path, '--base-url', f'http://127.0.0.1:{PORT}', '--report-path', E2E_REPORT_PATH],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=240
        )
        report = load_latest_e2e_report()
        return {
            'success': proc.returncode == 0,
            'returnCode': proc.returncode,
            'report': report,
            'stdoutTail': (proc.stdout or '')[-2500:],
            'stderrTail': (proc.stderr or '')[-1200:],
        }
    except subprocess.TimeoutExpired:
        return {'success': False, 'error': 'E2E 測試執行逾時 (240s)'}
    except Exception as exc:
        return {'success': False, 'error': str(exc)}
    finally:
        _E2E_RUN_LOCK.release()


MCP_SERVER = None  # Initialized cleanly after RAG helper definitions below


# ============================================================
# VOICE & MULTIMODAL VISION ENGINE
# ============================================================
def clean_text_for_speech(text: str, lang: str = 'zh') -> str:
    """Format text into crisp, breathable spoken sentences suitable for natural Neural TTS."""
    if not text:
        return ""
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'[*_~`]', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[\u2600-\u27bf]', '', text)
    text = re.sub(r'【[^】]*Agent[^】]*】[:：]?', '', text)
    text = re.sub(r'[「」『』【】]', '', text)
    text = re.sub(r'✓|✕|›|‹|—>', '', text)

    if lang == 'zh':
        text = re.sub(r'(\d+(?:\.\d+)?)\s*kg\b', r'\1公斤', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+(?:\.\d+)?)\s*kcal\b', r'\1大卡', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+(?:\.\d+)?)\s*g\b', r'\1克', text, flags=re.IGNORECASE)
        text = re.sub(r'\bRPE\s*([0-9]+(?:\.[0-9]+)?)', r'自覺強度\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\bPR\b', '個人紀錄', text)
        text = re.sub(r'\bMCP\b', '系統', text)
        text = re.sub(r'\s*[•｜|;；\r\n]+\s*', '，', text)
        text = re.sub(r'\s*——\s*|\s*--\s*', '，', text)
        text = re.sub(r'，{2,}', '，', text)
    else:
        text = re.sub(r'(\d+(?:\.\d+)?)\s*kg\b', r'\1 kilograms', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+(?:\.\d+)?)\s*kcal\b', r'\1 calories', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*[•｜|;；\r\n]+\s*', ', ', text)
        text = re.sub(r',\s*,+', ', ', text)

    text = re.sub(r'\s+', ' ', text).strip(' ，,。.')
    if text and text[-1] not in ('！', '？', '!', '?', '。', '.'):
        text += '。' if lang == 'zh' else '.'
    return text


def get_dashscope_api_key() -> str:
    return os.environ.get('DASHSCOPE_API_KEY', '').strip()


def get_gemini_api_key() -> str:
    return os.environ.get('GEMINI_API_KEY', '').strip()


def get_gemini_stt_model() -> str:
    return (os.environ.get('GEMINI_STT_MODEL', '') or DEFAULT_GEMINI_STT_MODEL).strip()


def get_gemini_decision_model() -> str:
    return (os.environ.get('GEMINI_DECISION_MODEL', '') or DEFAULT_GEMINI_DECISION_MODEL).strip()


def get_gemini_chat_model() -> str:
    return (os.environ.get('GEMINI_CHAT_MODEL', '') or DEFAULT_GEMINI_CHAT_MODEL).strip()


def get_user_monthly_token_soft_cap() -> int:
    return _env_int('USER_MONTHLY_TOKEN_SOFT_CAP', DEFAULT_USER_MONTHLY_TOKEN_SOFT_CAP)


def log_api_usage(user_id: str, stage: str, model: str, input_tokens: int = 0, output_tokens: int = 0, latency_ms: float = 0.0):
    try:
        uid = str(user_id or 'system').strip() or 'system'
        month_str = today_iso()[:7]
        ts = now_iso()
        conn = get_db()
        try:
            conn.execute(
                """
                INSERT INTO api_usage_logs (user_id, usage_month, stage, model, input_tokens, output_tokens, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, month_str, str(stage or 'unknown'), str(model or ''), max(0, int(input_tokens or 0)), max(0, int(output_tokens or 0)), round(max(0.0, float(latency_ms or 0.0)), 2), ts),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[Usage Log Warning] {exc}")


def check_user_monthly_soft_cap(user_id: str) -> dict:
    uid = str(user_id or 'guest').strip() or 'guest'
    month_str = today_iso()[:7]
    soft_cap = get_user_monthly_token_soft_cap()
    used_tokens = 0
    in_tok = 0
    out_tok = 0
    try:
        conn = get_db()
        try:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0)
                FROM api_usage_logs
                WHERE user_id = ? AND usage_month = ?
                """,
                (uid, month_str),
            ).fetchone()
            if row:
                in_tok = int(row[0] or 0)
                out_tok = int(row[1] or 0)
                used_tokens = in_tok + out_tok
        finally:
            conn.close()
    except Exception:
        pass
    exceeded = (soft_cap > 0 and used_tokens >= soft_cap)
    return {
        'userId': uid,
        'month': month_str,
        'inputTokens': in_tok,
        'outputTokens': out_tok,
        'usedTokens': used_tokens,
        'softCap': soft_cap,
        'exceeded': exceeded,
        'textOnlyMode': exceeded,
    }


def get_user_usage_summary(user_id: str) -> dict:
    cap_info = check_user_monthly_soft_cap(user_id)
    uid = cap_info['userId']
    month_str = cap_info['month']
    stages = []
    try:
        conn = get_db()
        try:
            rows = conn.execute(
                """
                SELECT stage, model, COUNT(*) as cnt,
                       COALESCE(SUM(input_tokens), 0) as in_tok,
                       COALESCE(SUM(output_tokens), 0) as out_tok,
                       COALESCE(AVG(latency_ms), 0) as avg_ms
                FROM api_usage_logs
                WHERE user_id = ? AND usage_month = ?
                GROUP BY stage, model
                ORDER BY cnt DESC
                """,
                (uid, month_str),
            ).fetchall()
            stages = [
                {
                    'stage': r[0],
                    'model': r[1],
                    'count': int(r[2] or 0),
                    'inputTokens': int(r[3] or 0),
                    'outputTokens': int(r[4] or 0),
                    'avgLatencyMs': round(float(r[5] or 0.0), 1),
                }
                for r in rows
            ]
        finally:
            conn.close()
    except Exception:
        pass
    return {**cap_info, 'breakdown': stages}


# Layer-0 Safety Keyword Whitelist: ANY match MUST bypass utterance cache completely
SAFETY_RISK_KEYWORDS_RE = re.compile(
    r"痛|酸|痠|刺痛|劇痛|拉傷|扭傷|扭到|抽筋|頭暈|暈|唔舒服|不舒服|手腕|腰|下背|膊頭|肩膀|肩|膝頭|膝蓋|手肘|胸悶|發麻|受傷|"
    r"\b(?:pain|hurt|ache|aching|dizzy|strain|sprain|wrist|shoulder|elbow|knee|lower\s*back)\b",
    re.IGNORECASE,
)


def has_safety_risk_keyword(text: str) -> bool:
    return bool(SAFETY_RISK_KEYWORDS_RE.search(str(text or '')))


def normalize_utterance_for_cache(text: str) -> str:
    t = str(text or '').strip().lower()
    t = re.sub(r'[\s，。！？、；：,.!?;:"\'「」『』()（）\[\]【】~～…—\-]+', '', t)
    t = re.sub(r'(?:呀|啊|啦|喇|囉|喔|哦|嗎|吧|呢|哈|嘅)+$', '', t)
    return t


_SAFE_CACHE_TOOLS = {'mcp_update_workout_plan', 'mcp_log_meal', 'local_rest_timer'}


def lookup_user_utterance_cache(user_id: str, raw_text: str) -> dict | None:
    if has_safety_risk_keyword(raw_text):
        return None
    norm_txt = normalize_utterance_for_cache(raw_text)
    if not norm_txt or len(norm_txt) < 2:
        return None
    conn = get_db()
    try:
        row = conn.execute(
            """
            SELECT id, intent_type, tool_name, payload_json, hit_count, updated_at
            FROM user_utterance_cache
            WHERE user_id = ? AND normalized_text = ?
            LIMIT 1
            """,
            (user_id, norm_txt),
        ).fetchone()
        if not row:
            return None
        tool_name = str(row['tool_name'] or '')
        if tool_name not in _SAFE_CACHE_TOOLS:
            return None
        try:
            payload = json.loads(row['payload_json'] or '{}')
        except Exception:
            payload = {}
        conn.execute(
            "UPDATE user_utterance_cache SET hit_count = hit_count + 1, updated_at = ? WHERE id = ?",
            (now_iso(), row['id']),
        )
        conn.commit()
        return {
            'id': row['id'],
            'normalizedText': norm_txt,
            'intentType': row['intent_type'],
            'toolName': tool_name,
            'payload': payload if isinstance(payload, dict) else {},
            'hitCount': int(row['hit_count'] or 0) + 1,
        }
    finally:
        conn.close()


def upsert_user_utterance_cache(user_id: str, raw_text: str, intent_type: str, tool_name: str, payload_dict: dict) -> bool:
    if has_safety_risk_keyword(raw_text):
        return False
    if tool_name not in _SAFE_CACHE_TOOLS:
        return False
    norm_txt = normalize_utterance_for_cache(raw_text)
    if not norm_txt or len(norm_txt) < 2 or len(norm_txt) > 64:
        return False
    if not isinstance(payload_dict, dict):
        return False
    safe_payload = {k: v for k, v in payload_dict.items() if k != '_serverInjectedUserId'}
    ts = now_iso()
    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO user_utterance_cache (user_id, normalized_text, intent_type, tool_name, payload_json, hit_count, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(user_id, normalized_text) DO UPDATE SET
                intent_type = excluded.intent_type,
                tool_name = excluded.tool_name,
                payload_json = excluded.payload_json,
                hit_count = user_utterance_cache.hit_count + 1,
                updated_at = excluded.updated_at
            """,
            (user_id, norm_txt, str(intent_type or ''), tool_name, json.dumps(safe_payload, ensure_ascii=False), ts),
        )
        conn.commit()
        return True
    except Exception as exc:
        print(f"[Utterance Cache Upsert Error] {exc}")
        return False
    finally:
        conn.close()


_UNDO_REGISTRY = {}
_UNDO_LOCK = threading.Lock()
_UNDO_TTL_SEC = 15.0


def register_undo_action(user_id: str, action_type: str, meta: dict) -> str:
    token = f"undo_{uuid.uuid4().hex[:16]}"
    now_ts = time.time()
    with _UNDO_LOCK:
        for k in list(_UNDO_REGISTRY.keys()):
            if now_ts - _UNDO_REGISTRY[k].get('createdAt', 0) > _UNDO_TTL_SEC:
                _UNDO_REGISTRY.pop(k, None)
        _UNDO_REGISTRY[token] = {
            'userId': str(user_id),
            'actionType': str(action_type),
            'meta': dict(meta or {}),
            'createdAt': now_ts,
        }
    return token


def execute_undo_action(user_id: str, token: str) -> dict:
    tok = str(token or '').strip()
    if not tok:
        return {'success': False, 'status': 400, 'error': 'Missing undoToken'}
    with _UNDO_LOCK:
        entry = _UNDO_REGISTRY.pop(tok, None)
    if not entry:
        return {'success': False, 'status': 404, 'error': '撤銷已逾時或不存在'}
    if entry.get('userId') != str(user_id):
        return {'success': False, 'status': 403, 'error': '無權撤銷其他用戶的紀錄'}
    if (time.time() - entry.get('createdAt', 0)) > _UNDO_TTL_SEC:
        return {'success': False, 'status': 410, 'error': '已超過撤銷有效時間'}

    action_type = entry.get('actionType')
    meta = entry.get('meta') or {}
    conn = get_db()
    try:
        if action_type == 'mcp_log_meal':
            rec_id = meta.get('recordId')
            dl_id = meta.get('dietLogId')
            if rec_id is not None:
                conn.execute("DELETE FROM user_meals WHERE id = ? AND user_id = ?", (rec_id, user_id))
            if dl_id is not None:
                conn.execute("DELETE FROM diet_logs WHERE id = ? AND user_id = ?", (dl_id, user_id))
            conn.commit()
            return {'success': True, 'undone': True, 'actionType': action_type, 'message': '已撤銷剛剛記錄的飲食 ✓'}
        if action_type == 'mcp_update_workout_plan':
            rec_id = meta.get('recordId')
            was_insert = bool(meta.get('wasInsert', False))
            prev = meta.get('previousSnapshot') if isinstance(meta.get('previousSnapshot'), dict) else {}
            prev_uw = prev.get('user_workouts')
            prev_wl = prev.get('workout_logs')
            if was_insert:
                if rec_id is not None:
                    conn.execute("DELETE FROM user_workouts WHERE id = ? AND user_id = ?", (rec_id, user_id))
                if meta.get('workoutLogId') is not None:
                    conn.execute("DELETE FROM workout_logs WHERE id = ? AND user_id = ?", (meta['workoutLogId'], user_id))
            elif isinstance(prev_uw, dict) and prev_uw.get('id') is not None:
                conn.execute(
                    """
                    UPDATE user_workouts
                    SET exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                        routine_name = ?, status = ?, replaced_exercise_id = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        prev_uw.get('exercise_name'), prev_uw.get('weight_kg'), prev_uw.get('sets'),
                        prev_uw.get('reps_min'), prev_uw.get('reps_max'), prev_uw.get('routine_name'),
                        prev_uw.get('status'), prev_uw.get('replaced_exercise_id'), prev_uw.get('updated_at'),
                        prev_uw.get('id'), user_id,
                    ),
                )
                if isinstance(prev_wl, dict) and prev_wl.get('id') is not None:
                    conn.execute(
                        """
                        UPDATE workout_logs
                        SET exercise_name = ?, weight_kg = ?, sets = ?, reps_min = ?, reps_max = ?,
                            routine_name = ?, sets_json = ?, status = ?, replaced_exercise_id = ?, updated_at = ?
                        WHERE id = ? AND user_id = ?
                        """,
                        (
                            prev_wl.get('exercise_name'), prev_wl.get('weight_kg'), prev_wl.get('sets'),
                            prev_wl.get('reps_min'), prev_wl.get('reps_max'), prev_wl.get('routine_name'),
                            prev_wl.get('sets_json'), prev_wl.get('status'), prev_wl.get('replaced_exercise_id'),
                            prev_wl.get('updated_at'), prev_wl.get('id'), user_id,
                        ),
                    )
            conn.commit()
            return {'success': True, 'undone': True, 'actionType': action_type, 'message': '已撤銷剛剛的訓練紀錄 ✓'}
        if action_type == 'local_rest_timer':
            return {'success': True, 'undone': True, 'actionType': action_type, 'message': '已取消剛剛啟動的計時器 ✓'}
        return {'success': False, 'status': 400, 'error': f'Unsupported undo action: {action_type}'}
    finally:
        conn.close()


def parse_rest_timer_command(text: str) -> dict | None:
    t = str(text or '').strip()
    if not t or has_safety_risk_keyword(t):
        return None
    if not re.search(r"計時|倒數|休息|timer|rest", t, re.I):
        return None
    # Avoid catching full day-skip commands like "今天休息一天"
    if re.search(r"一天|一整天|唔練|不練|不去|唔去", t):
        return None
    sec_m = re.search(r"(\d+)\s*(?:秒|s|sec|seconds?)", t, re.I)
    min_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:分鐘?|m|min|minutes?)", t, re.I)
    if sec_m:
        secs = max(15, min(600, int(sec_m.group(1))))
        return {'seconds': secs}
    if min_m:
        secs = max(15, min(600, int(round(float(min_m.group(1)) * 60))))
        return {'seconds': secs}
    if re.search(r"^(?:開始計時|休息計時|幫我計時|計時|start\s*timer)$", t, re.I):
        return {'seconds': 90}
    return None


ALLOWED_GEMINI_LIVE_MODELS = {'gemini-4-live'}


def create_gemini_live_ephemeral_token(model: str = 'gemini-4-live', user_id: str = '') -> dict:
    """Provision a short-lived single-session Gemini Live API ephemeral token without exposing GEMINI_API_KEY."""
    api_key = get_gemini_api_key()
    if not api_key:
        return {'success': False, 'status': 503, 'fallbackToLocalVoice': True, 'error': 'GEMINI_API_KEY not configured'}

    target_model = str(model or os.environ.get('GEMINI_LIVE_MODEL') or 'gemini-4-live').strip()
    if target_model not in ALLOWED_GEMINI_LIVE_MODELS:
        return {'success': False, 'status': 400, 'fallbackToLocalVoice': True, 'error': f'Unsupported Gemini Live model: {target_model}'}

    if _is_provider_cooling_down('gemini'):
        return {
            'success': False,
            'status': 429,
            'code': 'LIVE_QUOTA_COOLDOWN',
            'fallbackToLocalVoice': True,
            'error': 'Gemini 處於冷卻保護中，已切換本機語音模式',
        }

    ok, reason = CLOUD_QUOTA_GUARD.try_acquire('gemini', 'live_session', minutes=12.0, user_id=user_id)
    if not ok:
        return {
            'success': False,
            'status': 429,
            'code': 'LIVE_QUOTA_RESERVE_REACHED',
            'fallbackToLocalVoice': True,
            'error': reason,
        }

    t0 = time.perf_counter()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    payload = {
        'uses': 1,
        'expireTime': (now_utc + datetime.timedelta(minutes=15)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'newSessionExpireTime': (now_utc + datetime.timedelta(seconds=60)).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    req = urllib.request.Request(
        'https://generativelanguage.googleapis.com/v1beta/auth_tokens',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp_data = json.loads(resp.read().decode('utf-8'))
        token_name = str(resp_data.get('name') or '').strip()
        if not token_name:
            CLOUD_QUOTA_GUARD.release_on_failure('gemini', 'live_session', minutes=12.0)
            return {'success': False, 'status': 503, 'fallbackToLocalVoice': True, 'error': 'Empty ephemeral token response'}
        log_api_usage(user_id, 'live_session_start', target_model, 0, 0, (time.perf_counter() - t0) * 1000)
        return {
            'success': True,
            'token': token_name,
            'model': target_model,
            'wsUrl': (
                'wss://generativelanguage.googleapis.com/ws/'
                'google.ai.generativelanguage.v1beta.GenerativeService.'
                f"BidiGenerateContentConstrained?access_token={urllib.parse.quote(token_name, safe='')}"
            ),
            'expiresInSec': 900,
        }
    except urllib.error.HTTPError as he:
        err_body = ''
        try:
            err_body = he.read().decode('utf-8', errors='replace')[:300]
        except Exception:
            pass
        print(f"[Gemini Live Token HTTPError {he.code}] {err_body or he.reason}")
        CLOUD_QUOTA_GUARD.release_on_failure('gemini', 'live_session', minutes=12.0)
        is_q = _is_quota_error(he, err_body)
        if is_q:
            _mark_provider_cooldown('gemini', 300, f"auth_tokens HTTP {he.code}")
        return {
            'success': False,
            'status': 429 if is_q else 503,
            'code': 'LIVE_UPSTREAM_QUOTA' if is_q else 'LIVE_TOKEN_ERROR',
            'fallbackToLocalVoice': True,
            'error': 'Gemini Live 暫時無法取得連線憑證，已自動切換本機語音模式',
        }
    except Exception as e:
        print(f"[Gemini Live Token Error] {e}")
        CLOUD_QUOTA_GUARD.release_on_failure('gemini', 'live_session', minutes=12.0)
        return {
            'success': False,
            'status': 503,
            'code': 'LIVE_TOKEN_ERROR',
            'fallbackToLocalVoice': True,
            'error': 'Gemini Live 連線初始化失敗，已自動切換本機語音模式',
        }


def _safe_json_loads(raw, fallback):
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw or '')
    except Exception:
        return fallback


def save_voice_interaction_log(user_id: str, payload: dict) -> dict:
    uid = str(user_id or '').strip()
    if not uid:
        return {'success': False, 'error': 'Missing user_id'}
    p = payload if isinstance(payload, dict) else {}
    log_id = str(p.get('logId') or p.get('log_id') or f"vlog_{uuid.uuid4().hex[:14]}").strip()
    session_id = str(p.get('sessionId') or p.get('session_id') or '').strip()[:80]
    source = str(p.get('source') or 'gemini_live').strip()[:40]
    user_text = str(p.get('userText') or p.get('user_text') or '')[:4000]
    ai_text = str(p.get('aiText') or p.get('ai_text') or '')[:4000]
    tool_calls = p.get('toolCalls') if isinstance(p.get('toolCalls'), list) else _safe_json_loads(p.get('tool_calls_json'), [])
    status = str(p.get('status') or 'ok').strip()[:40]
    failure_reasons = p.get('failureReasons') if isinstance(p.get('failureReasons'), list) else _safe_json_loads(p.get('failure_reasons_json'), [])
    app_context = p.get('appContext') if isinstance(p.get('appContext'), dict) else _safe_json_loads(p.get('app_context_json'), {})
    user_note = str(p.get('userNote') or p.get('user_note') or '')[:1000]
    resolved = 1 if p.get('resolved') else 0
    ts = now_iso()
    created_at = str(p.get('createdAt') or p.get('created_at') or ts)[:40]

    tc_json = json.dumps(tool_calls, ensure_ascii=False)
    fr_json = json.dumps(failure_reasons, ensure_ascii=False)
    ctx_json = json.dumps(app_context, ensure_ascii=False)

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO voice_interaction_logs (
                log_id, user_id, session_id, source, user_text, ai_text,
                tool_calls_json, status, failure_reasons_json, app_context_json,
                user_note, resolved, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(log_id) DO UPDATE SET
                session_id = excluded.session_id,
                source = excluded.source,
                user_text = CASE WHEN excluded.user_text != '' THEN excluded.user_text ELSE voice_interaction_logs.user_text END,
                ai_text = CASE WHEN excluded.ai_text != '' THEN excluded.ai_text ELSE voice_interaction_logs.ai_text END,
                tool_calls_json = excluded.tool_calls_json,
                status = CASE WHEN voice_interaction_logs.status = 'user_flagged' AND excluded.status = 'ok' THEN 'user_flagged' ELSE excluded.status END,
                failure_reasons_json = excluded.failure_reasons_json,
                app_context_json = excluded.app_context_json,
                user_note = CASE WHEN excluded.user_note != '' THEN excluded.user_note ELSE voice_interaction_logs.user_note END,
                updated_at = excluded.updated_at
            WHERE voice_interaction_logs.user_id = excluded.user_id
            """,
            (
                log_id, uid, session_id, source, user_text, ai_text,
                tc_json, status, fr_json, ctx_json,
                user_note, resolved, created_at, ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        'success': True,
        'logId': log_id,
        'userId': uid,
        'sessionId': session_id,
        'source': source,
        'userText': user_text,
        'aiText': ai_text,
        'toolCalls': tool_calls,
        'status': status,
        'failureReasons': failure_reasons,
        'appContext': app_context,
        'userNote': user_note,
        'resolved': bool(resolved),
        'createdAt': created_at,
        'updatedAt': ts,
    }


def flag_voice_interaction_log(user_id: str, log_id: str, note: str = '', reason: str = 'user_flagged', fallback_payload: dict | None = None) -> dict:
    uid = str(user_id or '').strip()
    lid = str(log_id or '').strip()
    if not uid or not lid:
        return {'success': False, 'status': 400, 'error': 'Missing userId or logId'}
    clean_note = str(note or '').strip()[:1000]
    clean_reason = str(reason or 'user_flagged').strip()[:80]
    ts = now_iso()

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT user_id, status, failure_reasons_json, user_note FROM voice_interaction_logs WHERE log_id = ?",
            (lid,),
        ).fetchone()
        if not row:
            conn.close()
            conn = None
            base = dict(fallback_payload or {})
            base['logId'] = lid
            base['status'] = 'user_flagged'
            reasons = base.get('failureReasons') if isinstance(base.get('failureReasons'), list) else []
            if clean_reason not in reasons:
                reasons.append(clean_reason)
            base['failureReasons'] = reasons
            if clean_note:
                base['userNote'] = clean_note
            return save_voice_interaction_log(uid, base)

        if str(row['user_id']) != uid:
            return {'success': False, 'status': 403, 'error': '無權標記其他用戶的語音紀錄'}

        reasons = _safe_json_loads(row['failure_reasons_json'], [])
        if not isinstance(reasons, list):
            reasons = []
        if clean_reason not in reasons:
            reasons.append(clean_reason)
        merged_note = clean_note if clean_note else str(row['user_note'] or '')
        conn.execute(
            """
            UPDATE voice_interaction_logs
            SET status = 'user_flagged',
                failure_reasons_json = ?,
                user_note = ?,
                resolved = 0,
                updated_at = ?
            WHERE log_id = ? AND user_id = ?
            """,
            (json.dumps(reasons, ensure_ascii=False), merged_note, ts, lid, uid),
        )
        conn.commit()
        return {
            'success': True,
            'logId': lid,
            'status': 'user_flagged',
            'failureReasons': reasons,
            'userNote': merged_note,
            'resolved': False,
            'updatedAt': ts,
        }
    finally:
        if conn is not None:
            conn.close()


def _row_to_voice_log(r) -> dict:
    return {
        'logId': r['log_id'],
        'userId': r['user_id'],
        'sessionId': r['session_id'] or '',
        'source': r['source'] or 'gemini_live',
        'userText': r['user_text'] or '',
        'aiText': r['ai_text'] or '',
        'toolCalls': _safe_json_loads(r['tool_calls_json'], []),
        'status': r['status'] or 'ok',
        'failureReasons': _safe_json_loads(r['failure_reasons_json'], []),
        'appContext': _safe_json_loads(r['app_context_json'], {}),
        'userNote': r['user_note'] or '',
        'resolved': bool(r['resolved']),
        'createdAt': r['created_at'],
        'updatedAt': r['updated_at'],
    }


def list_voice_interaction_logs(user_id: str | None = None, only_failed: bool = False, unresolved_only: bool = False, limit: int = 100) -> dict:
    safe_limit = max(1, min(500, int(limit or 100)))
    where = []
    params = []
    if user_id:
        where.append("user_id = ?")
        params.append(str(user_id))
    if only_failed:
        where.append("status != 'ok'")
    if unresolved_only:
        where.append("resolved = 0")
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    sum_where = "WHERE user_id = ?" if user_id else ""
    sum_params = [str(user_id)] if user_id else []

    conn = get_db()
    try:
        rows = conn.execute(
            f"""
            SELECT log_id, user_id, session_id, source, user_text, ai_text,
                   tool_calls_json, status, failure_reasons_json, app_context_json,
                   user_note, resolved, created_at, updated_at
            FROM voice_interaction_logs
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (*params, safe_limit),
        ).fetchall()
        logs = [_row_to_voice_log(r) for r in rows]

        all_rows = conn.execute(
            f"SELECT status, resolved, tool_calls_json FROM voice_interaction_logs {sum_where}",
            sum_params,
        ).fetchall()
    finally:
        conn.close()

    by_status = collections.Counter()
    failing_tools = collections.Counter()
    failed_count = 0
    unresolved_count = 0
    for ar in all_rows:
        st = str(ar['status'] or 'ok')
        by_status[st] += 1
        if st != 'ok':
            failed_count += 1
            if not ar['resolved']:
                unresolved_count += 1
        tcs = _safe_json_loads(ar['tool_calls_json'], [])
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict) and (tc.get('success') is False or tc.get('error')):
                    failing_tools[str(tc.get('name') or 'unknown')] += 1

    return {
        'logs': logs,
        'summary': {
            'total': len(all_rows),
            'failed': failed_count,
            'unresolved': unresolved_count,
            'byStatus': dict(by_status),
            'topFailingTools': [
                {'tool': k, 'count': v} for k, v in failing_tools.most_common(10)
            ],
        },
    }


def set_voice_log_resolved(log_id: str, resolved: bool = True) -> dict:
    lid = str(log_id or '').strip()
    if not lid:
        return {'success': False, 'status': 400, 'error': 'Missing logId'}
    ts = now_iso()
    val = 1 if resolved else 0
    conn = get_db()
    try:
        cur = conn.execute(
            "UPDATE voice_interaction_logs SET resolved = ?, updated_at = ? WHERE log_id = ?",
            (val, ts, lid),
        )
        conn.commit()
        if cur.rowcount == 0:
            return {'success': False, 'status': 404, 'error': '找不到該筆語音紀錄'}
    finally:
        conn.close()
    return {'success': True, 'logId': lid, 'resolved': bool(val), 'updatedAt': ts}


def export_voice_logs_csv(logs: list) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        'log_id', 'created_at', 'user_id', 'session_id', 'source',
        'status', 'resolved', 'failure_reasons', 'user_text', 'ai_text',
        'tool_calls_json', 'app_context_json', 'user_note',
    ])
    for item in (logs or []):
        writer.writerow([
            item.get('logId', ''),
            item.get('createdAt', ''),
            item.get('userId', ''),
            item.get('sessionId', ''),
            item.get('source', ''),
            item.get('status', ''),
            1 if item.get('resolved') else 0,
            '; '.join(item.get('failureReasons') or []),
            item.get('userText', ''),
            item.get('aiText', ''),
            json.dumps(item.get('toolCalls') or [], ensure_ascii=False),
            json.dumps(item.get('appContext') or {}, ensure_ascii=False),
            item.get('userNote', ''),
        ])
    return ('\ufeff' + buf.getvalue()).encode('utf-8')


def create_stt_stream_token(user_id: str = '') -> dict:
    """Provision a short-lived ephemeral token ONLY for transcription-only streaming STT (no bidirectional audio chat)."""
    api_key = get_gemini_api_key()
    if not api_key:
        return {'success': False, 'status': 503, 'fallbackToLocalStt': True, 'error': 'GEMINI_API_KEY not configured'}

    cap_info = check_user_monthly_soft_cap(user_id)
    if cap_info.get('exceeded'):
        return {'success': False, 'status': 429, 'fallbackToLocalStt': True, 'textOnlyMode': True, 'error': '已達本月語音轉寫軟上限，改用本機辨識'}

    if _is_provider_cooling_down('gemini'):
        return {'success': False, 'status': 429, 'fallbackToLocalStt': True, 'error': 'Gemini 冷卻保護中，改用本機 STT'}

    target_model = get_gemini_stt_model()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    payload = {
        'uses': 1,
        'expireTime': (now_utc + datetime.timedelta(minutes=3)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'newSessionExpireTime': (now_utc + datetime.timedelta(seconds=45)).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    req = urllib.request.Request(
        'https://generativelanguage.googleapis.com/v1beta/auth_tokens',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key},
        method='POST',
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            resp_data = json.loads(resp.read().decode('utf-8'))
        token_name = str(resp_data.get('name') or '').strip()
        if not token_name:
            return {'success': False, 'status': 503, 'fallbackToLocalStt': True, 'error': 'Empty STT token response'}
        log_api_usage(user_id, 'stt_token', target_model, 0, 0, (time.perf_counter() - t0) * 1000)
        return {
            'success': True,
            'token': token_name,
            'model': target_model,
            'mode': 'transcribe_only',
            'wsUrl': (
                'wss://generativelanguage.googleapis.com/ws/'
                'google.ai.generativelanguage.v1beta.GenerativeService.'
                f"BidiGenerateContentConstrained?access_token={urllib.parse.quote(token_name, safe='')}"
            ),
            'expiresInSec': 180,
        }
    except urllib.error.HTTPError as he:
        err_body = ''
        try:
            err_body = he.read().decode('utf-8', errors='replace')[:240]
        except Exception:
            pass
        print(f"[STT Stream Token HTTPError {he.code}] {err_body or he.reason}")
        if _is_quota_error(he, err_body):
            _mark_provider_cooldown('gemini', 180, f"stt auth_tokens HTTP {he.code}")
        return {'success': False, 'status': 503, 'fallbackToLocalStt': True, 'error': '串流 STT 憑證暫時無法取得，自動使用本機 STT'}
    except Exception as exc:
        print(f"[STT Stream Token Error] {exc}")
        return {'success': False, 'status': 503, 'fallbackToLocalStt': True, 'error': '串流 STT 初始化失敗，自動使用本機 STT'}


def get_tts_model() -> str:
    return (os.environ.get('DASHSCOPE_TTS_MODEL', '') or DEFAULT_TTS_MODEL).strip()


def get_dashscope_base_url() -> str:
    return (os.environ.get('DASHSCOPE_BASE_URL', '') or DEFAULT_DASHSCOPE_BASE_URL).strip().rstrip('/')


def build_qwen_omni_payload(messages: list, lang: str, gender: str) -> dict:
    """Build lightweight DashScope TTS payload enforcing exact voice mapping (Qiao/Wil/Kiki/Rocky/Jennifer/Aiden)."""
    _, _, qwen_voice, _ = resolve_qwen_voice(lang, gender)
    return {
        'model': get_tts_model(),
        'messages': messages,
        'modalities': ['text', 'audio'],
        'audio': {'voice': qwen_voice, 'format': 'wav'},
        'stream': True,
        'stream_options': {'include_usage': True}
    }


def _wrap_pcm16_as_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Wrap raw PCM bytes in a standard 44-byte RIFF/WAVE header if not already WAV-formatted."""
    if not pcm_bytes or pcm_bytes.startswith(b'RIFF'):
        return pcm_bytes
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    data_size = len(pcm_bytes)
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,
        b'WAVE',
        b'fmt ',
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b'data',
        data_size,
    )
    return header + pcm_bytes


def call_qwen_omni_api(messages: list, lang: str, gender: str, api_key: str = ''):
    """Invoke configurable DashScope TTS-compatible API using server .env credentials and voice ID mapping."""
    key = (api_key or get_dashscope_api_key()).strip()
    if not key:
        raise RuntimeError("Cloud voice key not set in backend environment")
    lang_key, gender_key, qwen_voice, _ = resolve_qwen_voice(lang, gender)
    payload = build_qwen_omni_payload(messages, lang_key, gender_key)
    url = f"{get_dashscope_base_url()}/chat/completions"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {key}'
        },
        method='POST'
    )
    text_parts = []
    audio_b64_parts = []
    with urllib.request.urlopen(req, timeout=35) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='ignore').strip()
            if not line.startswith('data:'):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == '[DONE]':
                continue
            try:
                chunk = json.loads(chunk_str)
            except Exception:
                continue
            choices = chunk.get('choices') or []
            if not choices:
                continue
            delta = choices[0].get('delta') or {}
            if delta.get('content'):
                text_parts.append(str(delta['content']))
            audio_obj = delta.get('audio') or {}
            if audio_obj.get('data'):
                audio_b64_parts.append(str(audio_obj['data']))
            if audio_obj.get('transcript'):
                text_parts.append(str(audio_obj['transcript']))

    audio_bytes = b''.join(base64.b64decode(p) for p in audio_b64_parts) if audio_b64_parts else b''
    if audio_bytes:
        audio_bytes = _wrap_pcm16_as_wav(audio_bytes, sample_rate=24000, channels=1, bits_per_sample=16)
    return {
        'reply': ''.join(text_parts).strip(),
        'audioBytes': audio_bytes,
        'qwenVoice': qwen_voice,
        'lang': lang_key,
        'model': payload['model']
    }


def parse_rate_string(rate_val) -> str:
    try:
        r = float(str(rate_val).replace('x', '').replace('X', '').strip())
        if r <= 0.85:
            return "-10%"
        elif r >= 1.15:
            return "+22%"
        else:
            return "+8%"
    except Exception:
        return "+8%"


async def synthesize_speech(text: str, voice: str, rate: str, pitch: str, output_path: str):
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await comm.save(output_path)


def _env_int(name: str, default_val: int) -> int:
    try:
        v = int(float(str(os.environ.get(name, '') or default_val).strip()))
        return max(0, v)
    except Exception:
        return default_val


def _env_float(name: str, default_val: float) -> float:
    try:
        v = float(str(os.environ.get(name, '') or default_val).strip())
        return max(0.0, v)
    except Exception:
        return default_val


class CloudQuotaGuard:
    """
    Thread-safe 50% Tier-1 Quota Reserve Guardrail with SQLite daily persistence
    and 60-second sliding-window RPM tracking.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._rpm_windows = collections.defaultdict(collections.deque)
        self._live_last_mint = {}

    def _caps_for(self, provider: str, kind: str) -> tuple:
        if provider == 'gemini':
            if kind == 'live_session':
                return (
                    0,
                    _env_int('GEMINI_LIVE_SESSIONS_RPD_CAP', 60),
                    float(_env_int('GEMINI_LIVE_MINUTES_RPD_CAP', 180)),
                )
            if kind == 'chat':
                return (
                    _env_int('GEMINI_CHAT_RPM_CAP', 30),
                    _env_int('GEMINI_CHAT_RPD_CAP', 500),
                    0.0,
                )
            if kind == 'vision':
                return (
                    _env_int('GEMINI_VISION_RPM_CAP', 10),
                    _env_int('GEMINI_VISION_RPD_CAP', 50),
                    0.0,
                )
        return (
            _env_int('CLOUD_CHAT_RPM_CAP', 30),
            _env_int('CLOUD_CHAT_RPD_CAP', 500),
            0.0,
        )

    def _read_daily_row(self, conn, usage_date: str, provider: str, kind: str) -> tuple:
        row = conn.execute(
            "SELECT req_count, minutes_used FROM cloud_quota_daily WHERE usage_date = ? AND provider = ? AND kind = ?",
            (usage_date, provider, kind),
        ).fetchone()
        if not row:
            return 0, 0.0
        return int(row[0] or 0), float(row[1] or 0.0)

    def try_acquire(self, provider: str, kind: str, minutes: float = 0.0, user_id: str = '') -> tuple:
        rpm_cap, rpd_cap, min_cap = self._caps_for(provider, kind)
        now = time.time()
        usage_date = today_iso()
        ts = now_iso()
        req_min = max(0.0, float(minutes or 0.0))

        with self._lock:
            if kind == 'live_session' and user_id:
                min_interval = max(0, _env_int('GEMINI_LIVE_MIN_INTERVAL_SEC', 3))
                last_mint = self._live_last_mint.get(user_id, 0.0)
                if min_interval > 0 and last_mint > 0 and (now - last_mint) < min_interval:
                    return False, 'Live 連線過於頻繁，請稍候再試'
            dq = self._rpm_windows[(provider, kind)]
            cutoff = now - 60.0
            while dq and dq[0] < cutoff:
                dq.popleft()
            if rpm_cap > 0 and len(dq) >= rpm_cap:
                return False, f"{provider} {kind} 已達每分鐘 50% 安全上限 ({len(dq)}/{rpm_cap} RPM)"

            conn = get_db()
            try:
                cur_req, cur_min = self._read_daily_row(conn, usage_date, provider, kind)
                if rpd_cap > 0 and cur_req >= rpd_cap:
                    return False, f"{provider} {kind} 已達每日 50% 安全保留上限 ({cur_req}/{rpd_cap})"
                if min_cap > 0 and (cur_min + req_min) > min_cap:
                    return False, f"{provider} Live 通話分鐘已達每日 50% 安全保留上限 ({cur_min:.1f}/{min_cap:.1f} min)"

                conn.execute(
                    """
                    INSERT INTO cloud_quota_daily (usage_date, provider, kind, req_count, minutes_used, updated_at)
                    VALUES (?, ?, ?, 1, ?, ?)
                    ON CONFLICT(usage_date, provider, kind) DO UPDATE SET
                        req_count = req_count + 1,
                        minutes_used = minutes_used + excluded.minutes_used,
                        updated_at = excluded.updated_at
                    """,
                    (usage_date, provider, kind, req_min, ts),
                )
                conn.commit()
            finally:
                conn.close()

            dq.append(now)
            if kind == 'live_session' and user_id:
                self._live_last_mint[user_id] = now
            return True, ''

    def release_on_failure(self, provider: str, kind: str, minutes: float = 0.0):
        usage_date = today_iso()
        ts = now_iso()
        req_min = max(0.0, float(minutes or 0.0))
        with self._lock:
            dq = self._rpm_windows[(provider, kind)]
            if dq:
                dq.pop()
            conn = get_db()
            try:
                conn.execute(
                    """
                    UPDATE cloud_quota_daily
                    SET req_count = MAX(0, req_count - 1),
                        minutes_used = MAX(0.0, minutes_used - ?),
                        updated_at = ?
                    WHERE usage_date = ? AND provider = ? AND kind = ?
                    """,
                    (req_min, ts, usage_date, provider, kind),
                )
                conn.commit()
            finally:
                conn.close()

    def reconcile_live_minutes(self, reserved_minutes: float = 12.0, actual_minutes: float = 0.0):
        refund = max(0.0, min(float(reserved_minutes), float(reserved_minutes) - max(0.0, float(actual_minutes))))
        if refund <= 0.0:
            return
        usage_date = today_iso()
        ts = now_iso()
        with self._lock:
            conn = get_db()
            try:
                conn.execute(
                    """
                    UPDATE cloud_quota_daily
                    SET minutes_used = MAX(0.0, minutes_used - ?),
                        updated_at = ?
                    WHERE usage_date = ? AND provider = 'gemini' AND kind = 'live_session'
                    """,
                    (round(refund, 3), ts, usage_date),
                )
                conn.commit()
            finally:
                conn.close()

    def get_snapshot(self) -> dict:
        now = time.time()
        usage_date = today_iso()
        with self._lock:
            conn = get_db()
            try:
                rows = conn.execute(
                    "SELECT provider, kind, req_count, minutes_used FROM cloud_quota_daily WHERE usage_date = ?",
                    (usage_date,),
                ).fetchall()
            finally:
                conn.close()
            db_map = {(r[0], r[1]): (int(r[2] or 0), float(r[3] or 0.0)) for r in rows}

            def _clean_rpm(prov: str, knd: str) -> int:
                dq = self._rpm_windows[(prov, knd)]
                cutoff = now - 60.0
                while dq and dq[0] < cutoff:
                    dq.popleft()
                return len(dq)

            chat_rpm = _clean_rpm('gemini', 'chat')
            chat_rpm_cap, chat_rpd_cap, _ = self._caps_for('gemini', 'chat')
            chat_rpd, _ = db_map.get(('gemini', 'chat'), (0, 0.0))

            _, vis_rpd_cap, _ = self._caps_for('gemini', 'vision')
            vis_rpd, _ = db_map.get(('gemini', 'vision'), (0, 0.0))

            _, live_rpd_cap, live_min_cap = self._caps_for('gemini', 'live_session')
            live_rpd, live_min = db_map.get(('gemini', 'live_session'), (0, 0.0))

            def _pct(used, cap):
                if cap <= 0:
                    return 100.0
                return round(max(0.0, (cap - used) / cap * 100.0), 1)

            return {
                'reservePolicy': '50%_tier1_reserve',
                'date': usage_date,
                'monthlySoftCap': get_user_monthly_token_soft_cap(),
                'providers': {
                    'gemini': {
                        'live': {
                            'sessionsUsed': live_rpd,
                            'sessionsCap': live_rpd_cap,
                            'minutesUsed': round(live_min, 2),
                            'minutesCap': live_min_cap,
                            'minIntervalSec': _env_int('GEMINI_LIVE_MIN_INTERVAL_SEC', 3),
                            'remainingPct': _pct(live_min, live_min_cap),
                        },
                        'chat': {
                            'rpmUsed': chat_rpm,
                            'rpmCap': chat_rpm_cap,
                            'rpdUsed': chat_rpd,
                            'rpdCap': chat_rpd_cap,
                            'remainingPct': _pct(chat_rpd, chat_rpd_cap),
                            'throttled': (chat_rpm_cap > 0 and chat_rpm >= chat_rpm_cap) or (chat_rpd_cap > 0 and chat_rpd >= chat_rpd_cap),
                        },
                        'vision': {
                            'rpdUsed': vis_rpd,
                            'rpdCap': vis_rpd_cap,
                            'remainingPct': _pct(vis_rpd, vis_rpd_cap),
                            'throttled': vis_rpd_cap > 0 and vis_rpd >= vis_rpd_cap,
                        },
                    }
                },
            }


CLOUD_QUOTA_GUARD = CloudQuotaGuard()
_CLOUD_QUOTA_COOLDOWN = {}
_CLOUD_COOLDOWN_LOCK = threading.Lock()


def get_configured_cloud_llm_providers() -> list:
    """Return configured cloud LLM providers in priority order (never exposes raw keys)."""
    providers = []
    cf_acc = os.environ.get('CLOUDFLARE_ACCOUNT_ID', '').strip()
    cf_tok = os.environ.get('CLOUDFLARE_API_TOKEN', '').strip()
    if cf_acc and cf_tok:
        providers.append({
            'name': 'cloudflare',
            'label': 'Cloudflare Workers AI',
            'kind': 'openai_compat',
            'url': f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/v1/chat/completions",
            'apiKey': cf_tok,
            'model': (os.environ.get('CLOUDFLARE_LLM_MODEL', '') or '@cf/meta/llama-3.3-70b-instruct-fp8-fast').strip(),
        })
    gem_key = get_gemini_api_key()
    if gem_key:
        providers.append({
            'name': 'gemini',
            'label': 'Google Gemini',
            'kind': 'gemini',
            'apiKey': gem_key,
            'model': (os.environ.get('GEMINI_CHAT_MODEL', '') or 'gemini-3.5-flash-lite').strip(),
        })
    ds_key = get_dashscope_api_key()
    if ds_key:
        providers.append({
            'name': 'dashscope',
            'label': 'Qwen Cloud (DashScope)',
            'kind': 'openai_compat',
            'url': f"{get_dashscope_base_url()}/chat/completions",
            'apiKey': ds_key,
            'model': (os.environ.get('DASHSCOPE_CHAT_MODEL', '') or 'qwen-turbo').strip(),
        })
    gen_key = os.environ.get('CLOUD_LLM_API_KEY', '').strip()
    gen_url = os.environ.get('CLOUD_LLM_BASE_URL', '').strip().rstrip('/')
    if gen_key and gen_url:
        providers.append({
            'name': 'openai_compat',
            'label': 'Cloud LLM',
            'kind': 'openai_compat',
            'url': f"{gen_url}/chat/completions" if not gen_url.endswith('/chat/completions') else gen_url,
            'apiKey': gen_key,
            'model': (os.environ.get('CLOUD_LLM_MODEL', '') or 'gpt-4o-mini').strip(),
        })
    return providers


def _is_provider_cooling_down(provider_name: str) -> bool:
    now = time.time()
    with _CLOUD_COOLDOWN_LOCK:
        info = _CLOUD_QUOTA_COOLDOWN.get(provider_name)
        if not info:
            return False
        if info.get('until', 0) > now:
            return True
        _CLOUD_QUOTA_COOLDOWN.pop(provider_name, None)
        return False


def _mark_provider_cooldown(provider_name: str, seconds: int, reason: str):
    with _CLOUD_COOLDOWN_LOCK:
        _CLOUD_QUOTA_COOLDOWN[provider_name] = {
            'until': time.time() + max(5, int(seconds)),
            'reason': str(reason)[:180],
            'at': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }


def get_cloud_cooldown_snapshot() -> dict:
    now = time.time()
    with _CLOUD_COOLDOWN_LOCK:
        out = {}
        for k, v in list(_CLOUD_QUOTA_COOLDOWN.items()):
            rem = round(v.get('until', 0) - now, 1)
            if rem > 0:
                out[k] = {'remainingSeconds': rem, 'reason': v.get('reason', '')}
            else:
                _CLOUD_QUOTA_COOLDOWN.pop(k, None)
        return out


def _is_quota_error(exc: Exception, body_text: str = '') -> bool:
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (402, 429):
        return True
    low = (str(exc) + ' ' + str(body_text or '')).lower()
    return any(tok in low for tok in ('429', 'quota', 'rate limit', 'rate_limit', 'resource_exhausted', 'insufficient_quota', 'credit'))


def _messages_to_gemini_payload(messages: list, max_tokens: int, temperature: float, json_mode: bool = False, model_name: str = '') -> dict:
    sys_parts = []
    contents = []
    for m in messages or []:
        role = m.get('role')
        txt = str(m.get('content') or '')
        if not txt:
            continue
        if role == 'system':
            sys_parts.append(txt)
        else:
            contents.append({'role': 'model' if role == 'assistant' else 'user', 'parts': [{'text': txt}]})
    if not contents:
        contents.append({'role': 'user', 'parts': [{'text': 'Hello'}]})
    gen_cfg = {'temperature': temperature, 'maxOutputTokens': max_tokens}
    m_low = str(model_name or '').lower()
    if '2.5' in m_low:
        gen_cfg['thinkingConfig'] = {'thinkingBudget': 0}
    else:
        gen_cfg['thinkingConfig'] = {'thinkingLevel': 'minimal'}
    if json_mode:
        gen_cfg['responseMimeType'] = 'application/json'
    payload = {'contents': contents, 'generationConfig': gen_cfg}
    if sys_parts:
        payload['systemInstruction'] = {'parts': [{'text': "\n".join(sys_parts)}]}
    return payload


def call_cloud_llm_chat(provider: dict, messages: list, max_tokens: int = 160, temperature: float = 0.4, json_mode: bool = False, timeout: float = 12.0, usage_out: dict = None) -> str:
    if provider['kind'] == 'gemini':
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{provider['model']}:generateContent?key={provider['apiKey']}"
        payload = _messages_to_gemini_payload(messages, max_tokens, temperature, json_mode=json_mode, model_name=provider.get('model', ''))
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        if isinstance(usage_out, dict):
            um = data.get('usageMetadata') or {}
            usage_out['input_tokens'] = int(um.get('promptTokenCount') or 0)
            usage_out['output_tokens'] = int(um.get('candidatesTokenCount') or 0)
        cands = data.get('candidates') or []
        parts = ((cands[0].get('content') or {}).get('parts') or []) if cands else []
        return ''.join(str(p.get('text') or '') for p in parts).strip()

    payload = {
        'model': provider['model'],
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'stream': False,
    }
    if json_mode:
        payload['response_format'] = {'type': 'json_object'}
    req = urllib.request.Request(
        provider['url'],
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f"Bearer {provider['apiKey']}",
        },
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    if isinstance(usage_out, dict):
        u = data.get('usage') or {}
        usage_out['input_tokens'] = int(u.get('prompt_tokens') or 0)
        usage_out['output_tokens'] = int(u.get('completion_tokens') or 0)
    choices = data.get('choices') or []
    if not choices:
        return ''
    return str(((choices[0].get('message') or {}).get('content')) or '').strip()


def stream_cloud_llm_chat(provider: dict, messages: list, max_tokens: int = 160, temperature: float = 0.4, timeout: float = 20.0, usage_out: dict = None):
    """Yield text delta chunks from a Cloud LLM provider over SSE, capturing token usage when reported."""
    if provider['kind'] == 'gemini':
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{provider['model']}:streamGenerateContent?alt=sse&key={provider['apiKey']}"
        payload = _messages_to_gemini_payload(messages, max_tokens, temperature, json_mode=False, model_name=provider.get('model', ''))
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode('utf-8', errors='ignore').strip()
                if not line.startswith('data:'):
                    continue
                chunk_str = line[5:].strip()
                if not chunk_str or chunk_str == '[DONE]':
                    continue
                try:
                    chunk_obj = json.loads(chunk_str)
                except Exception:
                    continue
                if isinstance(usage_out, dict) and isinstance(chunk_obj.get('usageMetadata'), dict):
                    um = chunk_obj['usageMetadata']
                    usage_out['input_tokens'] = int(um.get('promptTokenCount') or usage_out.get('input_tokens', 0))
                    usage_out['output_tokens'] = int(um.get('candidatesTokenCount') or usage_out.get('output_tokens', 0))
                cands = chunk_obj.get('candidates') or []
                if not cands:
                    continue
                parts = ((cands[0].get('content') or {}).get('parts') or [])
                for p in parts:
                    tok = p.get('text')
                    if tok:
                        yield str(tok)
        return

    payload = {
        'model': provider['model'],
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    req = urllib.request.Request(
        provider['url'],
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f"Bearer {provider['apiKey']}",
        },
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='ignore').strip()
            if not line.startswith('data:'):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == '[DONE]':
                continue
            try:
                chunk_obj = json.loads(chunk_str)
            except Exception:
                continue
            if isinstance(usage_out, dict) and isinstance(chunk_obj.get('usage'), dict):
                u = chunk_obj['usage']
                usage_out['input_tokens'] = int(u.get('prompt_tokens') or usage_out.get('input_tokens', 0))
                usage_out['output_tokens'] = int(u.get('completion_tokens') or usage_out.get('output_tokens', 0))
            choices = chunk_obj.get('choices') or []
            if not choices:
                continue
            delta = choices[0].get('delta') or {}
            tok = delta.get('content')
            if tok:
                yield str(tok)


def chat_with_cloud_or_local(
    messages: list,
    preferred_local_models: list,
    max_tokens: int = 140,
    temperature: float = 0.4,
    json_mode: bool = False,
    force_local: bool = False,
    timeout: float = 15.0,
    num_ctx: int = 2048,
    usage_out: dict = None,
) -> dict:
    """Try configured Cloud LLM providers first; on quota/error cool down and fall back to Local Ollama."""
    warnings = []
    if not force_local:
        for prov in get_configured_cloud_llm_providers():
            pname = prov['name']
            if _is_provider_cooling_down(pname):
                warnings.append({
                    'code': 'CLOUD_QUOTA_COOLDOWN',
                    'source': f"cloud:{pname}",
                    'message': f"{prov['label']} 目前處於額度冷卻中，已自動切換至地端模型繼續服務。",
                })
                continue
            ok_q, reason_q = CLOUD_QUOTA_GUARD.try_acquire(pname, 'chat')
            if not ok_q:
                warnings.append({
                    'code': 'CLOUD_QUOTA_RESERVE_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': f"{prov['label']} 已達 50% 安全保留額度上限（{reason_q}），自動切換至地端模型繼續服務。",
                })
                continue
            try:
                u_buf = usage_out if isinstance(usage_out, dict) else {}
                txt = call_cloud_llm_chat(prov, messages, max_tokens=max_tokens, temperature=temperature, json_mode=json_mode, timeout=timeout, usage_out=u_buf)
                if txt:
                    return {'content': txt, 'provider': f"cloud:{pname}", 'model': prov['model'], 'warnings': warnings, 'usage': u_buf}
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
            except urllib.error.HTTPError as he:
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
                body_txt = ''
                try:
                    body_txt = he.read().decode('utf-8', errors='ignore')[:240]
                except Exception:
                    pass
                is_q = _is_quota_error(he, body_txt)
                _mark_provider_cooldown(pname, 300 if is_q else 60, f"HTTP {he.code}: {body_txt or he.reason}")
                warnings.append({
                    'code': 'CLOUD_QUOTA_FALLBACK' if is_q else 'CLOUD_ERROR_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': (
                        f"{prov['label']} 額度已達上限，已自動切換為地端模型回覆。"
                        if is_q else f"{prov['label']} 暫時無回應，已自動切換為地端模型回覆。"
                    ),
                })
            except Exception as exc:
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
                is_q = _is_quota_error(exc)
                _mark_provider_cooldown(pname, 300 if is_q else 60, str(exc))
                warnings.append({
                    'code': 'CLOUD_QUOTA_FALLBACK' if is_q else 'CLOUD_ERROR_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': (
                        f"{prov['label']} 額度已達上限，已自動切換為地端模型回覆。"
                        if is_q else f"{prov['label']} 連線逾時或暫不可用，已自動切換為地端模型回覆。"
                    ),
                })

    model_name = discover_ollama_model(preferred_local_models)
    if not model_name:
        raise RuntimeError("教練服務目前忙碌中，請稍後再試。")
    is_small = '3b' in model_name.lower() or '1.5b' in model_name.lower()
    payload = {
        'model': model_name,
        'messages': messages,
        'stream': False,
        'keep_alive': '30m',
        'options': {
            'num_ctx': min(num_ctx, 1024) if is_small else num_ctx,
            'num_predict': max_tokens,
            'temperature': temperature,
            'repeat_penalty': 1.12,
        },
    }
    if json_mode:
        payload['format'] = 'json'
    if 'qwen3' in model_name.lower():
        payload['think'] = False
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=max(10.0, timeout)) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    content = str((data.get('message') or {}).get('content') or '')
    return {'content': content, 'provider': 'local:ollama', 'model': model_name, 'warnings': warnings}


def discover_ollama_model(preferred_list):
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            installed = {m.get('name') for m in data.get('models', []) if m.get('name')}
            for candidate in preferred_list:
                if candidate in installed:
                    return candidate
            for name in installed:
                for candidate in preferred_list:
                    if name.split(':')[0] == candidate.split(':')[0]:
                        return name
    except Exception:
        pass
    return None


def extract_json_object(raw_text: str) -> dict:
    cleaned = re.sub(r'```(?:json)?', '', raw_text, flags=re.IGNORECASE).replace('```', '').strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r'\{[\s\S]*\}', cleaned)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Could not parse JSON from model output: {cleaned[:160]}")


def analyze_meal_with_ollama(base64_img: str, goal: str = 'muscle', output_lang: str = 'zh'):
    model_name = discover_ollama_model(PREFERRED_VLM_MODELS)
    if not model_name:
        raise RuntimeError("找不到本地 Ollama 視覺模型（請確認 Ollama 服務已啟動並安裝 qwen2.5vl:7b）")

    goal_map = {
        'fatloss': '減脂控制熱量',
        'cut': '減脂控制熱量',
        'muscle': '增肌與高蛋白補充',
        'strength': '力量提升與肝醣回補'
    }
    goal_desc = goal_map.get(goal, '均衡運動營養')

    if lang_key := normalize_output_lang(output_lang):
        pass
    if lang_key == 'en':
        prompt = (
            f"You are an experienced, grounded personal trainer and sports nutritionist coaching a client focused on {goal_desc}. "
            "Inspect this meal photo carefully. Identify the actual visible food and drink items in English, estimate realistic total calories (kcal), protein (g), carbs (g), and fat (g) for the pictured portions, "
            "and write ONE concise, conversational coach tip directly addressing the user (no AI filler). "
            'Respond strictly with a single valid JSON object: '
            '{"foodName":"<specific meal name>","calories":<int>,"protein":<int>,"carbs":<int>,"fat":<int>,"healthTip":"<1 natural coach sentence>"}'
        )
    else:
        prompt = (
            f"你是一位經驗豐富、講話真誠自然的私人健身教練兼運動營養師，學員目前目標是「{goal_desc}」。"
            "請仔細辨識照片中實際看得見的食物與飲料，依據常見實際份量合理估算總熱量(kcal)、蛋白質(g)、碳水化合物(g)、脂肪(g)。"
            "healthTip 請用台灣繁體中文真人教練面對面聊天的口吻寫一句短評（禁止使用「好的」、「根據圖片顯示」、「建議您」、「希望對您有幫助」）。"
            "請嚴格只輸出一個合法的 JSON 物件：\n"
            '{"foodName":"具體餐點名稱","calories":整數,"protein":整數,"carbs":整數,"fat":整數,"healthTip":"真人教練口吻短評"}'
        )

    payload = {
        'model': model_name,
        'messages': [{
            'role': 'user',
            'content': prompt,
            'images': [base64_img]
        }],
        'stream': False,
        'format': 'json',
        'keep_alive': '30m',
        'options': {
            'num_ctx': 4096,
            'temperature': 0.2
        }
    }

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw_resp = json.loads(resp.read().decode('utf-8'))

    content = raw_resp.get('message', {}).get('content', '')
    parsed = extract_json_object(content)

    cal = max(0, int(round(float(parsed.get('calories', 0)))))
    prot = max(0, int(round(float(parsed.get('protein', 0)))))
    carbs = max(0, int(round(float(parsed.get('carbs', 0)))))
    fat = max(0, int(round(float(parsed.get('fat', 0)))))
    food_name = str(parsed.get('foodName') or '').strip()
    health_tip = str(parsed.get('healthTip') or '').strip()

    if not food_name:
        raise ValueError("視覺模型未回傳餐點名稱")

    return {
        'model': model_name,
        'result': {
            'foodName': food_name,
            'calories': cal,
            'protein': prot,
            'carbs': carbs,
            'fat': fat,
            'healthTip': health_tip or '份量抓得不錯，記得看整天蛋白質總量有沒有達標。'
        }
    }


def analyze_meal_with_gemini(base64_img: str, mime_type: str, api_key: str, goal: str = 'muscle', output_lang: str = 'zh'):
    vision_model = (os.environ.get('GEMINI_VISION_MODEL', '') or 'gemini-3.8-flash').strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(vision_model)}:generateContent?key={urllib.parse.quote(api_key)}"
    lang_key = normalize_output_lang(output_lang)
    lang_desc = (
        "American English" if lang_key == 'en'
        else "Standard Written Traditional Chinese (Taiwan Mandarin, 繁體中文國語書面語 — strictly NO Cantonese colloquialisms and NO Simplified Chinese)"
    )
    prompt = (
        "You are a grounded sports nutrition coach. Identify the visible foods and drinks in this photo accurately, "
        "estimate realistic calories (kcal), protein (g), carbs (g), fat (g), and write one natural human coach tip "
        f"(no AI filler phrases). Output language: {lang_desc}. "
        'Return strictly JSON: {"foodName":"...","calories":0,"protein":0,"carbs":0,"fat":0,"healthTip":"..."}'
    )
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": mime_type or "image/jpeg", "data": base64_img}}
            ]
        }]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    cands = data.get('candidates') or []
    parts = ((cands[0].get('content') or {}).get('parts') or []) if cands else []
    text = ''.join(str(p.get('text') or '') for p in parts).strip()
    if not text:
        raise ValueError("Gemini 視覺模型未回傳餐點解析結果")
    parsed = extract_json_object(text)
    return {
        'model': vision_model,
        'result': {
            'foodName': str(parsed.get('foodName', '')).strip(),
            'calories': max(0, int(round(float(parsed.get('calories', 0))))),
            'protein': max(0, int(round(float(parsed.get('protein', 0))))),
            'carbs': max(0, int(round(float(parsed.get('carbs', 0))))),
            'fat': max(0, int(round(float(parsed.get('fat', 0))))),
            'healthTip': str(parsed.get('healthTip', '')).strip()
        }
    }


_RAG_SEED_CACHE = {'mtime': None, 'data': []}
_RAG_MD_CACHE = {'sig': None, 'data': []}
_RAG_CACHE_LOCK = threading.Lock()

_RAG_STOPWORDS_EN = {
    'the', 'is', 'are', 'am', 'was', 'were', 'be', 'been', 'in', 'on', 'at',
    'to', 'for', 'of', 'and', 'or', 'but', 'if', 'my', 'me', 'you', 'your',
    'how', 'what', 'when', 'where', 'why', 'who', 'which', 'this', 'that',
    'today', 'tomorrow', 'yesterday', 'can', 'should', 'do', 'does', 'did',
    'have', 'has', 'had', 'with', 'from', 'about', 'into', 'want', 'feel',
}

_RAG_STOPWORDS_CJK = {
    '今天', '今日', '明天', '昨天', '現在', '目前', '請問', '可以', '怎麼', '什麼',
    '多少', '如何', '幫我', '覺得', '有點', '有些', '非常', '比較', '還是', '如果',
    '因為', '所以', '我們', '你們', '他們', '這個', '那個', '一個', '一下', '這樣',
    '的話', '而已', '應該', '需要', '想要', '沒有', '不會', '是不是', '有沒有',
    '大家', '其實', '而且', '或者', '已經', '正在', '之後', '之前', '時候',
    '台北', '天氣', '股價', '新聞', '電影', '音樂',
}

_RAG_SYNONYM_EXPANSION = [
    (r'手腕|腕|wrist', ['手腕', '腕關節', '護腕', '折腕', 'wrist']),
    (r'膊頭|肩膀|肩部|三角肌|shoulder', ['肩膀', '肩部', '肩推', '側平舉', '面拉', 'shoulder']),
    (r'操胸|推胸|胸推|臥推|平胸|上胸|夾胸|bench|chest', ['臥推', '胸推', '平胸', '上斜', '夾胸', 'bench']),
    (r'操背|練背|背闊|下拉|划船|引體|pulldown|pullup|row', ['練背', '背闊肌', '滑輪下拉', '划船', '引體向上', 'pulldown', 'row']),
    (r'手先酸|手先痠|前臂先|握不住|握唔住|握力|滑掉|strap', ['手先酸', '前臂', '握不住', '拉力帶', 'strap']),
    (r'唔夠瞓|瞓唔夠|睡不夠|沒睡好|睡眠|失眠|sleep|insomnia', ['睡不夠', '睡眠', '恢復', '失眠']),
    (r'蛋白質|蛋白|protein|乳清|雞胸', ['蛋白質', '飲食', '外食', '恢復']),
    (r'爆卡|外食|麥當勞|速食|飲食|熱量|diet|calor', ['外食', '蛋白質', '恢復', '麥當勞']),
    (r'7仔|7-?11|7-?eleven|小七|超商|便利店|便利商店', ['711', '7-11', '7-eleven', '小七', '7仔', '超商', '便利商店', '21plus', '雞胸肉', '統一陽光', '無糖豆漿', '茶葉蛋', '健康志向']),
    (r'全家|family\s*mart', ['全家', 'familymart', '超商', '便利商店', '夯番薯', '舒肥雞胸', '義美豆漿']),
    (r'茶餐廳|港式', ['茶餐廳', '港式', '白切雞飯', '鮮茄牛肉通粉', '蒸水蛋']),
    (r'麥當勞|mcdonald', ['麥當勞', '嫩煎雞腿堡', '四季沙拉', '去皮麥脆雞腿']),
    (r'深蹲|蹲|屁股眨眼|腳跟|squat', ['深蹲', '屁股眨眼', '舉重鞋', '護膝', 'squat']),
    (r'硬舉|直膝|rdl|deadlift', ['硬舉', '傳統硬舉', '相撲硬舉', 'rdl', '羅馬尼亞', 'deadlift']),
    (r'腿推|蹬腿|leg\s*press', ['腿推', '腿部推舉', '腳位']),
    (r'分腿蹲|弓步|箭步|split\s*squat|lunge', ['保加利亞', '分腿蹲', '弓步蹲']),
    (r'臀推|翹臀|臀大肌|hip\s*thrust', ['臀推', '臀大肌', '骨盆後傾']),
    (r'小腿|提踵|腿屈伸|腿後屈|calf', ['小腿', '提踵', '腿屈伸', '腿後屈']),
    (r'二頭|彎舉|三頭|下壓|手臂|curl|tricep', ['二頭', '彎舉', '三頭', '下壓', '手臂']),
    (r'核心|腹肌|健腹輪|捲腹|平板|plank|core|ab', ['核心', '腹肌', '健腹輪', '捲腹', '平板支撐']),
    (r'刺痛|關節痛|拉傷|受傷|拉親|痛|痠痛|pain|hurt|sore|doms', ['刺痛', '關節痛', '痠痛', '拉傷', '安全']),
    (r'熱身|暖身|ramping|warm\s*up|warmup', ['熱身', '暖身', 'ramp']),
    (r'雙重漸進|肌肥大|加重|卡關|沒進步|rir|rpe|hypertrophy', ['雙重漸進', '肌肥大', '加重', 'rir']),
    (r'護腕|腕帶', ['護腕', 'wrist']),
    (r'拉力帶', ['拉力帶', 'strap']),
    (r'腰帶|護腰|belt', ['腰帶', '護腰', 'belt']),
]


def _iso_utc_from_ts(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _infer_md_annotations(filename: str, mtime_iso: str) -> dict:
    low = str(filename or '').lower()
    if '04_flexible_diet_and_recovery' in low:
        return {'audience': ['DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'], 'priority': 0.92, 'lastModified': mtime_iso}
    if '03_biomechanics_and_compensations' in low:
        return {'audience': ['TRAINING_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'], 'priority': 0.90, 'lastModified': mtime_iso}
    if '01_frame_and_gear_guide' in low:
        return {'audience': ['TRAINING_AGENT', 'SUPERVISOR_AGENT'], 'priority': 0.90, 'lastModified': mtime_iso}
    return {'audience': ['TRAINING_AGENT', 'SUPERVISOR_AGENT'], 'priority': 0.84, 'lastModified': mtime_iso}


def tokenize_for_jaccard(text: str) -> set:
    """Tokenize mixed Traditional/Cantonese/English fitness text for zero-overlap-safe Jaccard scoring."""
    raw = str(text or '').lower()
    if not raw.strip():
        return set()
    if _opencc_tw is not None:
        try:
            raw = _opencc_tw.convert(raw)
        except Exception:
            pass
    tokens = set()
    for w in re.findall(r'[a-z0-9]{2,}', raw):
        if w not in _RAG_STOPWORDS_EN:
            tokens.add(w)
    for run in re.findall(r'[\u4e00-\u9fff]{2,}', raw):
        if len(run) <= 4 and run not in _RAG_STOPWORDS_CJK:
            tokens.add(run)
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in _RAG_STOPWORDS_CJK:
                tokens.add(bg)
    return tokens


def expand_rag_query_tokens(query: str) -> set:
    """Dynamic Query Expansion for Cantonese/Mandarin/English fitness terminology."""
    base = tokenize_for_jaccard(query)
    q_low = str(query or '').lower()
    if _opencc_tw is not None:
        try:
            q_low = _opencc_tw.convert(q_low)
        except Exception:
            pass
    for pat, synonyms in _RAG_SYNONYM_EXPANSION:
        if re.search(pat, q_low, re.I):
            for syn in synonyms:
                base.update(tokenize_for_jaccard(syn))
                if len(syn) >= 2:
                    base.add(syn.lower())
    return base


def compute_jaccard_similarity(q_tokens: set, d_tokens: set) -> float:
    if not q_tokens or not d_tokens:
        return 0.0
    inter = len(q_tokens & d_tokens)
    if inter == 0:
        return 0.0
    union = len(q_tokens | d_tokens)
    return inter / union if union > 0 else 0.0


def load_rag_knowledge_seed():
    seed_path = os.path.join(RAG_DIR, 'rag_seed.json')
    if not os.path.exists(seed_path):
        return []
    mtime = os.path.getmtime(seed_path)
    with _RAG_CACHE_LOCK:
        if _RAG_SEED_CACHE['mtime'] == mtime and _RAG_SEED_CACHE['data']:
            return _RAG_SEED_CACHE['data']
    with open(seed_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        return []
    mtime_iso = _iso_utc_from_ts(mtime)
    enriched = []
    for item in data:
        if not isinstance(item, dict):
            continue
        it = dict(item)
        it.setdefault('uri', f"kb://sports-science/seed/{it.get('id', 'doc')}")
        ann = dict(it.get('annotations') or {})
        ann.setdefault('audience', ['TRAINING_AGENT', 'SUPERVISOR_AGENT'])
        ann.setdefault('priority', 0.85)
        ann.setdefault('lastModified', mtime_iso)
        it['annotations'] = ann
        doc_blob = ' '.join([
            str(it.get('topic', '')),
            str(it.get('title', '')),
            ' '.join(str(k) for k in (it.get('keywords') or [])),
            str(it.get('recommendation', '')),
        ])
        it['_tokens'] = tokenize_for_jaccard(doc_blob)
        for kw in (it.get('keywords') or []):
            kw_s = str(kw).strip().lower()
            if len(kw_s) >= 2:
                it['_tokens'].add(kw_s)
        enriched.append(it)
    with _RAG_CACHE_LOCK:
        _RAG_SEED_CACHE['mtime'] = mtime
        _RAG_SEED_CACHE['data'] = enriched
    return enriched


def load_rag_markdown_sections():
    """Load level-2 sections and verified references from all *.md files under /data/rag_knowledge/ (mtime-cached)."""
    if not os.path.exists(RAG_DIR):
        return []
    md_files = sorted(fn for fn in os.listdir(RAG_DIR) if fn.endswith('.md'))
    sig = tuple((fn, os.path.getmtime(os.path.join(RAG_DIR, fn))) for fn in md_files)
    with _RAG_CACHE_LOCK:
        if _RAG_MD_CACHE['sig'] == sig and _RAG_MD_CACHE['data']:
            return _RAG_MD_CACHE['data']
    sections = []
    for fn, mtime in sig:
        fpath = os.path.join(RAG_DIR, fn)
        with open(fpath, 'r', encoding='utf-8') as f:
            raw = f.read()
        mtime_iso = _iso_utc_from_ts(mtime)
        ann = _infer_md_annotations(fn, mtime_iso)
        cur_title = fn
        cur_buf = []
        file_sections = []
        file_refs = []
        in_refs = False
        for line in raw.splitlines():
            if line.startswith('## ') or line.startswith('### '):
                if cur_buf:
                    body = re.sub(r'\s+', ' ', ' '.join(cur_buf)).strip()
                    if in_refs:
                        file_refs.append(body)
                    elif len(body) > 20:
                        file_sections.append({'file': fn, 'title': cur_title, 'body': body})
                cur_title = line.lstrip('# ').strip()
                in_refs = ('參考來源' in cur_title or 'Verified Sources' in cur_title)
                cur_buf = []
            else:
                clean_l = re.sub(r'^[-*]\s*', '', line).replace('**', '').strip()
                if clean_l and not clean_l.startswith('# ') and not clean_l.startswith('>') and clean_l != '---':
                    cur_buf.append(clean_l)
        if cur_buf:
            body = re.sub(r'\s+', ' ', ' '.join(cur_buf)).strip()
            if in_refs:
                file_refs.append(body)
            elif len(body) > 20:
                file_sections.append({'file': fn, 'title': cur_title, 'body': body})
        ref_summary = ' | '.join(file_refs)[:260] if file_refs else fn
        for idx, sec in enumerate(file_sections, start=1):
            sec['citation'] = ref_summary
            sec['uri'] = f"kb://sports-science/guides/{fn}#section-{idx}"
            sec['annotations'] = dict(ann)
            sec['_tokens'] = tokenize_for_jaccard(f"{sec['title']} {sec['body']}")
            sections.append(sec)
    with _RAG_CACHE_LOCK:
        _RAG_MD_CACHE['sig'] = sig
        _RAG_MD_CACHE['data'] = sections
    return sections


def _is_audience_allowed(annotations: dict, agent_role: str) -> bool:
    if not agent_role:
        return True
    norm_role = mcp_protocol.normalize_agent_role(agent_role)
    if norm_role == 'SUPERVISOR_AGENT':
        return True
    aud = (annotations or {}).get('audience') or []
    if not aud:
        return True
    return norm_role in [str(a).upper() for a in aud]


def retrieve_rag_with_diagnostics(
    query: str,
    user_memories: list = None,
    top_k: int = 3,
    user_id: str = None,
    scope_filter: str = None,
    agent_role: str = None,
    simulate_broken_backend: bool = False,
) -> dict:
    """
    Week 12 MCP + RAG Retrieval Engine:
    - Dual-Namespace isolation (global read-only KB + WHERE user_id = :current_user_id user memory)
    - Context-aware MCP annotations filtering (`audience`, `priority`, `lastModified`)
    - Dynamic query expansion + Lexical Jaccard Similarity x priority ranking
    - Strict zero-overlap gate (jaccard == 0.0 -> filtered out regardless of priority)
    - Backend-isolated try/except Graceful Degradation with transparent user-facing warnings
    """
    warnings = []
    sources_queried = []
    q_str = str(query or '').strip()
    q_tokens = expand_rag_query_tokens(q_str)

    # 1. Isolated User Episodic Memory Backend
    isolated_mems = []
    clean_uid = str(user_id or '').strip()
    if clean_uid:
        try:
            conn = get_db()
            try:
                db_mems = conn.execute(
                    "SELECT category, mem_key, content, rule_json, updated_at FROM episodic_memory WHERE scope = 'user' AND user_id = ? ORDER BY updated_at DESC",
                    (clean_uid,)
                ).fetchall()
                isolated_mems = [dict(r) for r in db_mems]
            finally:
                conn.close()
            sources_queried.append({'name': 'user-episodic-memory-db', 'status': 'ok'})
        except Exception as exc:
            sources_queried.append({'name': 'user-episodic-memory-db', 'status': 'degraded'})
            warnings.append({
                'code': 'BACKEND_DEGRADED',
                'source': 'user-episodic-memory-db',
                'message': f'個人記憶資料庫暫時無法讀取（{exc}），已改由運動科學知識庫繼續提供建議。',
            })
    elif isinstance(user_memories, list):
        isolated_mems = [m for m in user_memories if isinstance(m, dict)]

    # 2. Optional Simulated Broken Backend (for Graceful Degradation testing & Week 12 resilience verification)
    if simulate_broken_backend:
        try:
            raise RuntimeError("Simulated Broken External KB offline (503)")
        except Exception as exc:
            sources_queried.append({'name': 'broken-external-kb', 'status': 'degraded'})
            warnings.append({
                'code': 'BACKEND_DEGRADED',
                'source': 'broken-external-kb',
                'message': f'部分外部知識來源暫時無法連線（{exc}），系統已自動降級並繼續查詢其餘可用資料庫。',
            })

    mem_keys = {str(m.get('mem_key', '')).lower() for m in isolated_mems}
    candidates = []

    if scope_filter != 'user':
        # 3. Seed Knowledge Base Backend
        try:
            seed_items = load_rag_knowledge_seed()
            sources_queried.append({'name': 'sports-science-seed-kb', 'status': 'ok'})
            for item in seed_items:
                ann = item.get('annotations') or {}
                if not _is_audience_allowed(ann, agent_role):
                    continue
                d_tokens = item.get('_tokens') or set()
                jaccard = compute_jaccard_similarity(q_tokens, d_tokens)
                if jaccard <= 0.0:
                    continue  # Strict zero-overlap gate regardless of priority or user memory
                priority = float(ann.get('priority') or 0.85)
                trig_hit = any(str(t).lower() in mem_keys for t in (item.get('memory_triggers') or []))
                mem_bonus = 0.08 if trig_hit else 0.0
                final_score = round(jaccard * priority + mem_bonus, 6)
                matched = sorted(q_tokens & d_tokens)[:6]
                clean_copy = {k: v for k, v in item.items() if k != '_tokens'}
                clean_copy.update({
                    'scope': 'global',
                    'readOnly': True,
                    'sourceServer': 'sports-science-seed-kb',
                    'scoring': {
                        'jaccard': round(jaccard, 4),
                        'priorityWeight': priority,
                        'memoryBonus': mem_bonus,
                        'finalScore': final_score,
                        'matchedTokens': matched,
                    },
                })
                candidates.append((final_score, priority, clean_copy))
        except Exception as exc:
            sources_queried.append({'name': 'sports-science-seed-kb', 'status': 'degraded'})
            warnings.append({
                'code': 'BACKEND_DEGRADED',
                'source': 'sports-science-seed-kb',
                'message': f'核心運動科學知識庫讀取異常（{exc}），已自動切換查詢指南文件庫。',
            })

        # 4. Markdown Biomechanics Guides Backend
        try:
            md_sections = load_rag_markdown_sections()
            sources_queried.append({'name': 'biomechanics-md-kb', 'status': 'ok'})
            best_md = None
            best_md_score = 0.0
            for sec in md_sections:
                ann = sec.get('annotations') or {}
                if not _is_audience_allowed(ann, agent_role):
                    continue
                d_tokens = sec.get('_tokens') or set()
                jaccard = compute_jaccard_similarity(q_tokens, d_tokens)
                if jaccard <= 0.0:
                    continue
                priority = float(ann.get('priority') or 0.84)
                final_score = round(jaccard * priority, 6)
                if final_score > best_md_score:
                    best_md_score = final_score
                    best_md = (final_score, priority, {
                        'id': f"md_{sec['file']}",
                        'uri': sec['uri'],
                        'scope': 'global',
                        'readOnly': True,
                        'sourceServer': 'biomechanics-md-kb',
                        'topic': '實證動作細節',
                        'title': sec['title'],
                        'recommendation': sec['body'][:260],
                        'source': sec.get('citation', sec['file']),
                        'annotations': ann,
                        'scoring': {
                            'jaccard': round(jaccard, 4),
                            'priorityWeight': priority,
                            'memoryBonus': 0.0,
                            'finalScore': final_score,
                            'matchedTokens': sorted(q_tokens & d_tokens)[:6],
                        },
                    })
            if best_md and best_md[0] >= 0.02:
                candidates.append(best_md)
        except Exception as exc:
            sources_queried.append({'name': 'biomechanics-md-kb', 'status': 'degraded'})
            warnings.append({
                'code': 'BACKEND_DEGRADED',
                'source': 'biomechanics-md-kb',
                'message': f'動作生物力學指南庫暫時不可用（{exc}），已略過該來源。',
            })

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    results = [it for _, _, it in candidates[:max(1, int(top_k or 3))]]

    if clean_uid and scope_filter in ('user', 'both'):
        for m in isolated_mems:
            m_tokens = tokenize_for_jaccard(f"{m.get('mem_key', '')} {m.get('content', '')}")
            if q_tokens and compute_jaccard_similarity(q_tokens, m_tokens) <= 0.0:
                continue
            results.append({
                'id': f"usr_{m.get('mem_key', 'mem')}",
                'uri': f"memory://user/{clean_uid}/{m.get('mem_key', 'mem')}",
                'scope': 'user',
                'userId': clean_uid,
                'readOnly': False,
                'sourceServer': 'user-episodic-memory-db',
                'topic': f"個人專屬記憶 ({m.get('category', '')})",
                'title': m.get('mem_key', 'user_memory'),
                'recommendation': m.get('content', ''),
                'source': f"episodic_memory[user_id={clean_uid}]",
                'annotations': {
                    'audience': ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
                    'priority': 1.0,
                    'lastModified': str(m.get('updated_at') or ''),
                },
            })
            if len(results) >= int(top_k or 3) + 2:
                break

    return {
        'results': results[:max(1, int(top_k or 3)) + 2],
        'warnings': warnings,
        'sourcesQueried': sources_queried,
        'scoringFormula': 'jaccard_x_priority',
    }


def retrieve_rag_knowledge(query: str, user_memories: list = None, top_k: int = 3, user_id: str = None, scope_filter: str = None, agent_role: str = None):
    """Backward-compatible wrapper returning the ranked list of RAG hits."""
    return retrieve_rag_with_diagnostics(
        query=query,
        user_memories=user_memories,
        top_k=top_k,
        user_id=user_id,
        scope_filter=scope_filter,
        agent_role=agent_role,
    ).get('results', [])


def list_mcp_resources(user_id: str = None, agent_role: str = 'SUPERVISOR_AGENT') -> list:
    """List discoverable MCP resources (`resources/list`) with annotations & role-based audience filtering."""
    resources = []
    try:
        for item in load_rag_knowledge_seed():
            ann = item.get('annotations') or {}
            if not _is_audience_allowed(ann, agent_role):
                continue
            resources.append({
                'uri': item['uri'],
                'name': item.get('title', item.get('id', '')),
                'description': f"{item.get('topic', '')} — {item.get('source', '')}",
                'mimeType': 'application/json',
                'annotations': ann,
            })
    except Exception:
        pass

    try:
        if os.path.exists(RAG_DIR):
            for fn in sorted(os.listdir(RAG_DIR)):
                if not fn.endswith('.md'):
                    continue
                fpath = os.path.join(RAG_DIR, fn)
                ann = _infer_md_annotations(fn, _iso_utc_from_ts(os.path.getmtime(fpath)))
                if not _is_audience_allowed(ann, agent_role):
                    continue
                resources.append({
                    'uri': f"kb://sports-science/guides/{fn}",
                    'name': fn.replace('.md', '').replace('_', ' '),
                    'description': f"HoldOn 實證運動科學指南：{fn}",
                    'mimeType': 'text/markdown',
                    'annotations': ann,
                })
    except Exception:
        pass

    clean_uid = str(user_id or '').strip()
    if clean_uid:
        try:
            conn = get_db()
            try:
                rows = conn.execute(
                    "SELECT category, mem_key, content, updated_at FROM episodic_memory WHERE scope = 'user' AND user_id = ? ORDER BY updated_at DESC",
                    (clean_uid,)
                ).fetchall()
            finally:
                conn.close()
            for r in rows:
                resources.append({
                    'uri': f"memory://user/{clean_uid}/{r['mem_key']}",
                    'name': f"User Memory: {r['mem_key']}",
                    'description': str(r['content'] or '')[:100],
                    'mimeType': 'application/json',
                    'annotations': {
                        'audience': ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
                        'priority': 1.0,
                        'lastModified': str(r['updated_at'] or ''),
                    },
                })
        except Exception:
            pass

    resources.sort(key=lambda r: float((r.get('annotations') or {}).get('priority') or 0.5), reverse=True)
    return resources


def read_mcp_resource(uri: str, user_id: str = None, agent_role: str = 'SUPERVISOR_AGENT') -> dict:
    """Read a specific MCP resource (`resources/read`) with strict user isolation, audience check, and provenance."""
    target_uri = str(uri or '').strip()
    if not target_uri:
        raise mcp_protocol.MCPRpcError(mcp_protocol.INVALID_PARAMS, 'Missing resource URI')

    if target_uri.startswith('kb://sports-science/seed/'):
        doc_id = target_uri.split('kb://sports-science/seed/', 1)[1]
        for item in load_rag_knowledge_seed():
            if item.get('id') == doc_id or item.get('uri') == target_uri:
                ann = item.get('annotations') or {}
                if not _is_audience_allowed(ann, agent_role):
                    raise mcp_protocol.MCPRpcError(
                        mcp_protocol.FORBIDDEN_SCOPE,
                        f"Least-Privilege violation: role '{mcp_protocol.normalize_agent_role(agent_role)}' cannot read '{target_uri}'"
                    )
                clean_doc = {k: v for k, v in item.items() if k != '_tokens'}
                return {
                    'uri': item['uri'],
                    'mimeType': 'application/json',
                    'text': json.dumps(clean_doc, ensure_ascii=False, indent=2),
                    'annotations': ann,
                    'provenance': {'sourceServer': 'sports-science-seed-kb', 'citation': item.get('source', '')},
                }
        raise mcp_protocol.MCPRpcError(mcp_protocol.METHOD_NOT_FOUND, f"Resource not found: {target_uri}")

    if target_uri.startswith('kb://sports-science/guides/'):
        rest = target_uri.split('kb://sports-science/guides/', 1)[1]
        fn = rest.split('#', 1)[0]
        if '/' in fn or '\\' in fn or '..' in fn or not fn.endswith('.md'):
            raise mcp_protocol.MCPRpcError(mcp_protocol.INVALID_PARAMS, f"Invalid guide resource URI: {target_uri}")
        fpath = os.path.join(RAG_DIR, fn)
        if not os.path.exists(fpath):
            raise mcp_protocol.MCPRpcError(mcp_protocol.METHOD_NOT_FOUND, f"Guide resource not found: {target_uri}")
        ann = _infer_md_annotations(fn, _iso_utc_from_ts(os.path.getmtime(fpath)))
        if not _is_audience_allowed(ann, agent_role):
            raise mcp_protocol.MCPRpcError(
                mcp_protocol.FORBIDDEN_SCOPE,
                f"Least-Privilege violation: role '{mcp_protocol.normalize_agent_role(agent_role)}' cannot read '{target_uri}'"
            )
        with open(fpath, 'r', encoding='utf-8') as f:
            md_text = f.read()
        return {
            'uri': target_uri,
            'mimeType': 'text/markdown',
            'text': md_text,
            'annotations': ann,
            'provenance': {'sourceServer': 'biomechanics-md-kb', 'file': fn},
        }

    if target_uri.startswith('memory://user/'):
        parts = target_uri.split('memory://user/', 1)[1].split('/', 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise mcp_protocol.MCPRpcError(mcp_protocol.INVALID_PARAMS, f"Invalid user memory URI: {target_uri}")
        owner_uid, mem_key = parts[0], parts[1]
        clean_uid = str(user_id or '').strip()
        if not clean_uid or owner_uid != clean_uid:
            raise mcp_protocol.MCPRpcError(
                mcp_protocol.FORBIDDEN_SCOPE,
                f"Cross-user memory resource read denied: authenticated '{clean_uid or 'anonymous'}' cannot read '{owner_uid}'"
            )
        conn = get_db()
        try:
            row = conn.execute(
                "SELECT category, mem_key, content, rule_json, updated_at FROM episodic_memory WHERE scope = 'user' AND user_id = ? AND mem_key = ?",
                (clean_uid, mem_key)
            ).fetchone()
        finally:
            conn.close()
        if not row:
            raise mcp_protocol.MCPRpcError(mcp_protocol.METHOD_NOT_FOUND, f"User memory resource not found: {target_uri}")
        rec = dict(row)
        return {
            'uri': target_uri,
            'mimeType': 'application/json',
            'text': json.dumps(rec, ensure_ascii=False, indent=2),
            'annotations': {
                'audience': ['TRAINING_AGENT', 'DIET_AGENT', 'RECOVERY_AGENT', 'SUPERVISOR_AGENT'],
                'priority': 1.0,
                'lastModified': str(rec.get('updated_at') or ''),
            },
            'provenance': {'sourceServer': 'user-episodic-memory-db', 'userId': clean_uid},
        }

    raise mcp_protocol.MCPRpcError(mcp_protocol.METHOD_NOT_FOUND, f"Unsupported resource URI scheme: {target_uri}")


MCP_SERVER = mcp_protocol.HoldOnMCPServer({
    'biomechanics_meta': BIOMECHANICS_META,
    'get_coach_memory_profile': get_coach_memory_profile,
    'commit_episodic_exception': commit_episodic_exception,
    'fetch_user_context_bundle': fetch_user_context_bundle,
    'retrieve_rag_knowledge': retrieve_rag_knowledge,
    'retrieve_rag_with_diagnostics': retrieve_rag_with_diagnostics,
    'list_mcp_resources': list_mcp_resources,
    'read_mcp_resource': read_mcp_resource,
    'enforce_user_isolation': enforce_user_isolation,
    'insert_user_meal': insert_user_meal,
    'get_today_nutrition': get_today_nutrition,
    'upsert_user_recovery': upsert_user_recovery,
    'get_today_recovery': get_today_recovery,
    'upsert_workout_exercise': upsert_workout_exercise,
    'get_today_workouts': get_today_workouts,
})


def maybe_auto_cantonese(user_message: str, output_lang: str) -> str:
    """Understand Cantonese seamlessly, while keeping reply language standard Traditional Mandarin ('zh') unless English ('en') is selected."""
    lang = normalize_output_lang(output_lang)
    if lang == 'en':
        return 'en'
    msg = str(user_message or '')
    if re.match(r"^[a-zA-Z0-9\s.,!?'\"()\-/+:%$]+$", msg) and re.search(r'[a-zA-Z]{2,}', msg):
        return 'en'
    return 'zh'


def estimate_nutrition_from_text(meal_text: str) -> dict:
    """Estimate calories and macros from a meal description using the local LLM."""
    model_name = discover_ollama_model(PREFERRED_CHAT_MODELS)
    if not model_name:
        raise RuntimeError("估算服務目前忙碌中，請稍後再試或手動填寫。")

    sys_prompt = (
        "You are a sports nutritionist. Estimate realistic calories (kcal) and macronutrients (protein, carbs, fat in grams) "
        "for 1 standard serving of the meal described by the user (or the specified quantity). "
        "Calculate calories consistently (~4*protein + 4*carbs + 9*fat). "
        "Return ONLY valid JSON with integer numbers using keys: calories, protein, carbs, fat."
    )
    payload = {
        'model': model_name,
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': f"餐點：{meal_text}"}
        ],
        'stream': False,
        'keep_alive': '30m',
        'options': {'num_ctx': 2048, 'temperature': 0.2}
    }
    if 'qwen3' in model_name.lower():
        payload['think'] = False

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res_data = json.loads(resp.read().decode('utf-8'))

    raw_text = re.sub(r'<think>[\s\S]*?</think>', '', res_data.get('message', {}).get('content', '')).strip()
    m = re.search(r'\{[\s\S]*\}', raw_text)
    if not m:
        raise ValueError("無法解析營養素數值")
    parsed = json.loads(m.group(0))

    p = max(0, int(round(float(parsed.get('protein', 0)))))
    c = max(0, int(round(float(parsed.get('carbs', 0)))))
    f = max(0, int(round(float(parsed.get('fat', 0)))))
    cal = max(0, int(round(float(parsed.get('calories', 0)))))
    if cal == 0 and (p + c + f) > 0:
        cal = p * 4 + c * 4 + f * 9

    return {'calories': cal, 'protein': p, 'carbs': c, 'fat': f}


def sanitize_chat_history(history) -> list:
    cleaned = []
    if not isinstance(history, list):
        return cleaned
    for item in history[-8:]:
        if not isinstance(item, dict):
            continue
        role = 'assistant' if item.get('role') in ('assistant', 'ai', 'model') else 'user'
        content = str(item.get('content', '')).strip()
        if content:
            cleaned.append({'role': role, 'content': content[:500]})
    return cleaned


def sanitize_coach_reply(raw_reply: str, lang_key: str = 'zh') -> str:
    """Strip Markdown, internal system jargon (MCP/係數/JSON), and robotic typos so replies sound human."""
    reply = str(raw_reply or '').strip()
    reply = re.sub(r'<think>[\s\S]*?</think>', '', reply)
    reply = re.sub(r'[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]', '', reply)
    # Strip Markdown formatting (**bold**, `code`, # headings, bullet markers)
    reply = re.sub(r'\*\*([^*]+)\*\*', r'\1', reply)
    reply = reply.replace('**', '').replace('*', '').replace('`', '')
    reply = re.sub(r'^\s*[-*#•]+\s*', '', reply, flags=re.MULTILINE)
    # Strip emoji & pictographs so streaming TTS never stalls on symbols
    reply = re.sub(r'[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]+', '', reply)
    # Strip leaked internal plumbing terms & parenthetical notes (keeps voice output pure spoken prose)
    reply = re.sub(r'(?:按|照|根據|依)?\s*MCP\s*(?:處方|工具|建議|系統)?[：:，,\s]*', '', reply, flags=re.IGNORECASE)
    reply = re.sub(r'\[?(?:kb|memory)://[^\s\]）)]+\]?', '', reply, flags=re.IGNORECASE)
    reply = re.sub(r'[（(][^（）()]{1,60}[)）]', '', reply)
    reply = re.sub(r'準備度係數\s*[0-9.]+\s*', '', reply)
    reply = re.sub(r'^(?:好的[，,]\s*沒問題[！!，,\s]*|沒問題[！!，,\s]*|身為你的?AI教練[，,\s]*|唔該講咁多[，,、\s—\-]*|唔使講咁多[，,、\s—\-]*)', '', reply)
    reply = re.sub(r'[\r\n]+', '，', reply)
    if lang_key in ('zh', 'yue') and _opencc_tw is not None:
        reply = _opencc_tw.convert(reply)
    reply = re.sub(r'([：:])\s*([，,])', r'\1', reply)
    reply = re.sub(r' {2,}', ' ', reply).strip()
    return reply


VALID_SEMANTIC_INTENTS = {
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
}


def resolve_workout_day_state(intent: str, runtime_context: dict) -> str:
    ctx = runtime_context if isinstance(runtime_context, dict) else {}
    workout = ctx.get('workout') if isinstance(ctx.get('workout'), dict) else {}
    in_workout = bool(workout.get('inWorkout'))
    if intent in ('SKIP_OR_REST', 'EMERGENCY_STOP_WORKOUT'):
        return 'REST_OR_SKIPPED'
    if in_workout and intent != 'FINISH_WORKOUT':
        return 'ACTIVE'
    if intent in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT', 'RECOMMEND_ROUTINE', 'CONFIRM_START_WORKOUT', 'RECOVERY_DELOAD_PLAN', 'CUSTOMIZE_ROUTINE'):
        return 'SCHEDULED'
    return 'NONE'


def _normalize_tc_str(val):
    if not isinstance(val, str):
        return val
    s = val.strip()
    if s and _opencc_tw is not None:
        s = _opencc_tw.convert(s)
    return s


def _normalize_action_params(ap):
    if not isinstance(ap, dict):
        return None
    out = {}
    for k, v in ap.items():
        if isinstance(v, str):
            out[k] = _normalize_tc_str(v)
        elif isinstance(v, list):
            out[k] = [_normalize_action_params(item) if isinstance(item, dict) else _normalize_tc_str(item) for item in v]
        elif isinstance(v, dict):
            out[k] = _normalize_action_params(v)
        else:
            out[k] = v
    return out


def intent_to_agent_routing(semantic: dict) -> dict:
    intent = str((semantic or {}).get('intent') or 'GENERAL_CHAT').upper()
    if intent not in VALID_SEMANTIC_INTENTS:
        intent = 'GENERAL_CHAT'
    req_rx = intent in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT')
    conf = float((semantic or {}).get('confidence') or 0.75)
    conf = max(0.0, min(1.0, round(conf, 2)))

    if intent in ('RECOMMEND_ROUTINE', 'RECOVERY_DELOAD_PLAN'):
        route = 'TRAINING_AGENT' if intent == 'RECOMMEND_ROUTINE' else 'RECOVERY_AGENT'
        involved = ['recovery', 'training']
    elif intent in ('CONFIRM_START_WORKOUT', 'CUSTOMIZE_ROUTINE'):
        route = 'TRAINING_AGENT'
        involved = ['training']
    elif intent == 'CONFIRM_PENDING_ACTION':
        route = 'SUPERVISOR_AGENT'
        involved = ['training']
    elif intent == 'FINISH_WORKOUT':
        route = 'TRAINING_AGENT'
        involved = ['training', 'nutrition']
    elif intent in ('NUTRITION_RECOMMEND_MEAL', 'LOG_MEAL'):
        route = 'NUTRITION_AGENT'
        involved = ['nutrition']
    elif intent == 'UPDATE_PROFILE_GOAL':
        route = 'SUPERVISOR_AGENT'
        involved = ['nutrition', 'training']
    elif intent == 'STORE_GEAR_RECOMMEND':
        route = 'SUPERVISOR_AGENT'
        involved = ['recovery', 'training']
    elif intent in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT'):
        route = 'SUPERVISOR_AGENT'
        involved = ['recovery', 'training']
    elif intent == 'NAVIGATE_PAGE':
        route = 'SUPERVISOR_AGENT'
        involved = []
    elif intent == 'LOG_RECOVERY':
        route = 'RECOVERY_AGENT'
        involved = ['recovery']
    elif intent == 'SKIP_OR_REST':
        route = 'RECOVERY_AGENT'
        involved = ['recovery']
    elif intent == 'EMERGENCY_STOP_WORKOUT':
        route = 'RECOVERY_AGENT'
        involved = ['recovery', 'training']
    else:
        route = 'SUPERVISOR_AGENT'
        involved = []

    out = {
        'intent': intent,
        'confidence': conf,
        'requires_prescription': req_rx,
        'route': route,
        'involvedAgents': involved,
        'flags': ['EMERGENCY_SAFETY_STOP'] if intent == 'EMERGENCY_STOP_WORKOUT' else (['REST_DAY_SKIP'] if intent == 'SKIP_OR_REST' else []),
    }
    tf = (semantic or {}).get('targetFocus')
    if tf:
        out['targetFocus'] = str(tf).strip().lower()
    ap = _normalize_action_params((semantic or {}).get('actionParams'))
    if ap:
        out['actionParams'] = ap
    cr = (semantic or {}).get('coachReply')
    if isinstance(cr, str) and cr.strip():
        out['coachReply'] = sanitize_coach_reply(cr, 'zh')
    rs = (semantic or {}).get('routerSource')
    if rs:
        out['routerSource'] = str(rs)
    if (semantic or {}).get('clarifyNeeded'):
        out['clarifyNeeded'] = True
    return out


_DECLINE_PENDING_RE = re.compile(
    r'唔好|唔使|不用|不要|先不用|等陣|遲啲|改天|明天|算了|\bno\b|not\s+now|later|cancel',
    re.I,
)
_CONFIRM_PENDING_RE = re.compile(
    r'^(?:(?:yes|yeah|yep|yup|ok|okay|sure|go|start|係|好|好呀|好啊|可以|得|得呀|開始|開波|即刻|馬上|現在|立即|依家|來吧|嚟啦|沒問題|無問題|當然|確認|套用|記落去|記低|存檔|睇下|睇吓|去睇|帶我去|加入|方案\s*[ABab12]|第一|第二|gogo|let\'?s\s*go)[\s,，!！?？。.]*){1,5}$'
    r'|開始訓練|依家開始|現在開始|立即開始|即刻開始|馬上開始|開始吧|開波|確認套用|確認存檔|記方案|記落去|記低|照咁樣|就這樣|就咁|加入清單|帶我去|去睇|go\s+ahead|let\'?s\s*go',
    re.I,
)


_ACUTE_INJURY_NEG_RE = re.compile(
    r'如果|要是|假設|假如|怎麼預防|點預防|如何避免|以前|曾經|上個月|去年|上次|之前|已經好了|康復了|復原了|唔痛了|不痛了|沒有受傷|沒受傷|冇受傷|沒痛|不痛',
    re.I,
)
_ACUTE_INJURY_TERM_RE = re.compile(
    r'受傷|扭到|扭傷|拉傷|拉親|拉到|閃到|閃腰|抽筋|脫臼|骨折|流血|出血|腫起來|腫咗|腫了|發麻|麻痺|麻木|頭暈|暈眩|眼前發黑|快暈|噁心|想吐|胸痛|胸悶|喘不過氣|劇痛|痛到受不了|喀一聲|啪一聲|injured|injury|sprain|strain|pulled\s+a\s+muscle|twisted|dizzy|faint|chest\s*pain|bleeding|numb',
    re.I,
)
_ACUTE_SEVERE_PAIN_RE = re.compile(r'(?:[7-9]|10)\s*(?:分|/10)', re.I)
_PAIN_WORD_RE = re.compile(r'痛|刺痛|不適|唔舒服|hurt|pain', re.I)


def _is_acute_injury_emergency(msg: str) -> bool:
    t = str(msg or '').strip()
    if not t:
        return False
    t = re.sub(
        r'((?:我|好像|似乎|感覺|覺得|剛剛|剛才|不小心|有點|有啲|腳|踝|腰|背|肩|手|腕|肘|膝|頸|脖子)\s*(?:好像|有點|有啲)?\s*)(?:流|留|溜)到(了|咗|左)?',
        r'\1扭到\2',
        t,
    )
    t = re.sub(r'(?:流|留|溜)傷', '扭傷', t)
    t = re.sub(r'拉\s*倒(了|咗|左)?', r'拉到\1', t)
    t = re.sub(r'閃\s*倒(了|咗|左)?', r'閃到\1', t)
    if _ACUTE_INJURY_NEG_RE.search(t):
        return False
    if _ACUTE_INJURY_TERM_RE.search(t):
        return True
    if _ACUTE_SEVERE_PAIN_RE.search(t) and _PAIN_WORD_RE.search(t):
        return True
    return False


def _fallback_semantic_intent(msg: str, pending_action: dict = None, workout: dict = None) -> dict:
    t = str(msg or '').strip()
    if _is_acute_injury_emergency(t):
        return intent_to_agent_routing({'intent': 'EMERGENCY_STOP_WORKOUT', 'confidence': 0.98})
    ptype = pending_action.get('type') if isinstance(pending_action, dict) else None
    if ptype:
        if _DECLINE_PENDING_RE.search(t):
            return intent_to_agent_routing({'intent': 'GENERAL_CHAT', 'confidence': 0.92})
        if _CONFIRM_PENDING_RE.search(t):
            c_intent = 'CONFIRM_START_WORKOUT' if ptype == 'START_RECOMMENDED_ROUTINE' else 'CONFIRM_PENDING_ACTION'
            return intent_to_agent_routing({'intent': c_intent, 'confidence': 0.95})

    in_workout = bool((workout or {}).get('inWorkout'))
    if in_workout and re.search(r'(?:收工|結束訓練|完成訓練|練完(?:了|啦|喇)|操完(?:了|啦|喇)|不練了|唔操住|finish\s*workout|end\s*workout|done\s*(?:working\s*out|training))', t, re.I) and not re.search(r'(?:這組|呢組|一組|該組)', t):
        return intent_to_agent_routing({'intent': 'FINISH_WORKOUT', 'confidence': 0.94})

    if (
        not in_workout
        and not re.search(r'(?:這組|呢組|下組|槓鈴|啞鈴|深蹲|臥推|硬舉|划船|肩推)', t)
        and (
            re.search(r'(?:上磅|體重|重咗|瘦咗|改做|改為|改成|調到|目前|現在|變成?|量(?:了|出來)?|weigh(?:ing)?|i(?:\'m|\s+am))\D{0,10}\d{2,3}(?:\.\d)?\s*(?:kg|公斤)', t, re.I)
            or re.search(r'(?:重|胖|肥|增重|增加|變重|瘦|輕|變輕|減輕|掉了?|少了?)(?:了|咗|左|大概|約)?\s*(?:半|一|二|兩|三|四|五|六|七|八|九|十|\d+(?:\.\d)?)\s*(?:點\d|半)?\s*(?:公斤|kg|斤|磅|lbs?)', t, re.I)
            or re.search(r'(?:gained|lost|dropped)\s+\d+(?:\.\d)?\s*(?:kg|kilos?|lbs?|pounds?)', t, re.I)
            or re.search(r'(?:轉(?:做|成|為)?|改成|換成|switch\s*to)\s*(?:減脂|增肌|維持|塑形|fat\s*loss|cut|bulk)', t, re.I)
            or (re.search(r'(?:轉|改|換|調|想|要)', t) and re.search(r'(?:減脂|增肌|維持).*(?:期|目標|個月|週|一個月)', t))
        )
    ):
        return intent_to_agent_routing({'intent': 'UPDATE_PROFILE_GOAL', 'confidence': 0.93})

    if (
        re.search(r'(?:得|只有|剩|only\s*have)\s*(?:半個?鐘|半小時|[1-4]?\d\s*(?:分鐘|min))', t, re.I)
        or (re.search(r'(?:有人用|冇器材|沒器材|無器材|冇|沒有)\s*(?:深蹲架|槓鈴|啞鈴|滑輪|器械|barbell|rack|dumbbell)', t, re.I) and re.search(r'(?:操|練|課表|計畫|計劃|day|routine|workout|執|改|換)', t, re.I))
        or re.search(r'(?:執一執|縮短|精簡|改一改|魔改|客製|調整)\s*(?:day\s*\d|課表|訓練|今日)', t, re.I)
    ):
        return intent_to_agent_routing({'intent': 'CUSTOMIZE_ROUTINE', 'confidence': 0.93})

    if (
        re.search(r'(?:(?:瞓|睡|sleep).{0,10}[2-5](?:\.\d)?\s*(?:個鐘|小時|hr)|沒睡好|唔夠瞓|睡不好|好攰|好累)', t, re.I)
        and re.search(r'(?:想動下|想動一動|想操|想練|減量|輕量|輕輕|deload|light\s*workout|點操|怎麼練|照操|照練)', t, re.I)
        and not re.search(r'(?:唔去|不去|算了|休息一天|唔練|不練|skip)', t, re.I)
    ):
        return intent_to_agent_routing({'intent': 'RECOVERY_DELOAD_PLAN', 'confidence': 0.93})

    if (
        re.search(r'(?:食咩好|吃什麼好|吃甚麼好|買咩好|買什麼好|補蛋白|what\s+(?:should\s+i|to)\s+(?:eat|buy|get)|what\s+.*(?:food|meal|protein|7-?eleven|7-?11).*(?:eat|buy|get))', t, re.I)
        or (re.search(r'(?:差幾多|差多少|仲差|還差|剩多少|剩幾多)', t) and re.search(r'(?:蛋白質|卡路里|熱量|大卡|kcal|protein)', t, re.I))
        or (re.search(r'(?:推薦|建議|推介|recommend|suggest|best)', t, re.I) and re.search(r'(?:餐|食物|食|吃|便利店|7-?11|7-?eleven|全家|補蛋白|meal|food|protein|snack)', t, re.I))
    ):
        return intent_to_agent_routing({'intent': 'NUTRITION_RECOMMEND_MEAL', 'confidence': 0.92})

    if (
        re.search(r'(?:護腕|助力帶|拉力帶|護膝|腰帶|護具|裝備|wrist\s*wrap|lifting\s*strap|knee\s*sleeve|belt|商店|會員方案)', t, re.I)
        and not re.search(r'(?:切換|跳轉|轉去|去|打開|開啟|睇下|看下|go\s+to|open|switch\s+to).*(?:商店|store)', t, re.I)
    ) or (re.search(r'(?:握力.*(?:唔夠|不夠|甩手)|手腕.*(?:幼|細|折腕))', t) and re.search(r'(?:推介|推薦|建議|點算|怎麼辦|買)', t)):
        return intent_to_agent_routing({'intent': 'STORE_GEAR_RECOMMEND', 'confidence': 0.92})

    if re.search(r'(?:掛斷|結束通話|關閉通話|停止通話|斷開通話|end\s*call|hang\s*up)', t, re.I):
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.96, 'actionParams': {'targetPage': None, 'uiAction': 'END_CALL'}})

    if re.search(r'(?:切換|轉成?|換成?|改為?|改成?|切成?|switch\s+to|use)\s*(?:成|為|到)?\s*(?:英文|英語|english)', t, re.I):
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.95, 'actionParams': {'targetPage': None, 'uiAction': 'SET_LANG_EN'}})

    if re.search(r'(?:切換|轉成?|換成?|改為?|改成?|切成?|switch\s+to|use)\s*(?:成|為|到)?\s*(?:中文|繁體中文|國語|普通話|chinese)', t, re.I):
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.95, 'actionParams': {'targetPage': None, 'uiAction': 'SET_LANG_ZH'}})

    if re.search(r'(?:打開|開啟|顯示|展開)\s*(?:聊天|對話|教練視窗|對話框)', t, re.I):
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.94, 'actionParams': {'targetPage': None, 'uiAction': 'OPEN_CHAT'}})

    if re.search(r'(?:關閉|收起|縮小|關掉|退出)\s*(?:聊天|對話|教練視窗|對話框|視窗|窗口|彈窗|課表視窗|這個畫面)|close\s*(?:chat|modal|popup|window)', t, re.I):
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.94, 'actionParams': {'targetPage': None, 'uiAction': 'CLOSE_CHAT'}})

    if (
        re.search(r'(?:切換|跳轉|轉去|帶我去|回|去|打開|開啟|睇下|看下|go\s+to|open|switch\s+to)', t, re.I)
        and re.search(r'(?:訓練|課表|主頁|首頁|飲食|營養|記帳|休息|恢復|睡眠|準備度|記錄|紀錄|日曆|歷史|商店|裝備|設定|個人檔案|workout|training|diet|nutrition|recovery|records|calendar|store|settings)', t, re.I)
        and not re.search(r'(?:吃什麼|食咩|食乜|買什麼|買咩|護腕|助力帶|腰帶|推薦課表|揀套|幫我加)', t, re.I)
    ):
        tp = 'workout'
        if re.search(r'(?:飲食|營養|記帳|diet|nutrition)', t, re.I):
            tp = 'nutrition'
        elif re.search(r'(?:休息|恢復|睡眠|準備度|recovery)', t, re.I):
            tp = 'recovery'
        elif re.search(r'(?:記錄|紀錄|日曆|歷史|records|calendar)', t, re.I):
            tp = 'records'
        elif re.search(r'(?:商店|裝備|store)', t, re.I):
            tp = 'store'
        elif re.search(r'(?:設定|個人檔案|settings)', t, re.I):
            tp = 'settings'
        return intent_to_agent_routing({'intent': 'NAVIGATE_PAGE', 'confidence': 0.94, 'actionParams': {'targetPage': tp, 'uiAction': 'NONE'}})

    if (
        re.search(r'(?:睡|瞓|sleep).{0,10}\d+(?:\.\d)?\s*(?:小時|個鐘|hr|h)', t, re.I)
        and re.search(r'(?:打卡|記錄|精神很好|睡很好|熟睡|充沛|狀態很好|logged|feel\s+great)', t, re.I)
        and not re.search(r'(?:減量|輕量|點操|怎麼練|想動|要練)', t, re.I)
    ):
        sm = re.search(r'(\d+(?:\.\d)?)\s*(?:小時|個鐘|hr|h)', t, re.I)
        hrs = float(sm.group(1)) if sm else 8.0
        return intent_to_agent_routing({'intent': 'LOG_RECOVERY', 'confidence': 0.94, 'actionParams': {'sleepHours': hrs, 'quality': 4 if hrs >= 7 else 2}})

    if re.search(r'(?:推介|推薦|建議|揀|選|排|編|安排|設計|適合|合適|唔知練咩|不知道練什麼|不知道該練什麼|recommend|suggest|best\s+(?:workout|routine|plan)|workout\s+plan|training\s+plan)', t, re.I) and re.search(r'(?:課表|計畫|計劃|訓練|routine|program|plan|操|練)', t, re.I):
        return intent_to_agent_routing({'intent': 'RECOMMEND_ROUTINE', 'confidence': 0.9})

    if (
        re.search(r'(?:我?剛?剛?(?:吃了|食咗|吃過|飲咗|喝了|吃了個)|幫我?記錄.*(?:餐|吃|喝|便當|套餐|牛排|飯|麵|蛋|雞|漢堡|麥當勞|可樂|豆漿|乳清)|log\s+(?:my\s+)?(?:meal|breakfast|lunch|dinner|snack|food)|i\s+(?:ate|had)\b)', t, re.I)
        or re.search(r'(?:大卡|卡路里|kcal|蛋白質|早餐|午餐|晚餐|麥香魚|大麥克|麥當勞|套餐)', t, re.I)
    ):
        return intent_to_agent_routing({'intent': 'LOG_MEAL', 'confidence': 0.92})

    is_volume_or_retro_question = bool(
        re.search(r'(?:嗎|呢|[？?]|夠不夠|夠唔夠|算多|算少|太少|太多|運動量|訓練量|頻率|前一週|上一週|上週|上個禮拜|上星期|每週|一週)', t)
    )
    if not is_volume_or_retro_question and re.search(r'(?:幫我?(?:加|新增|建|建立|做|開)(?:一個?|一套)?.*課表|(?:add|create|make|build)\s+(?:a\s+)?(?:new\s+)?(?:workout|routine)|練胸|胸推|推胸|推日|練背|拉日|練腿|深蹲|課表|workout)', t, re.I):
        return intent_to_agent_routing({'intent': 'CREATE_WORKOUT', 'confidence': 0.92})

    return intent_to_agent_routing({'intent': 'GENERAL_CHAT', 'confidence': 0.5, 'requires_prescription': False})


def _is_welcome_message(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    meta = item.get('meta')
    if isinstance(meta, dict) and meta.get('isWelcome'):
        return True
    if item.get('isWelcome'):
        return True
    txt = str(item.get('content') or item.get('text') or '')
    return any(p in txt for p in ('準備開練了嗎', '準備好開練', '我是你的私人教練', '歡迎回來', 'Ready to train', '今日想操咩'))


_SHORT_CONFIRM_PENDING_RE = re.compile(
    r'^(?:yes|yeah|ok|okay|sure|go|係|好|好呀|好啊|可以|得|確認|開波|套用|開始|睇下)[!！?？。.\s]*$',
    re.I,
)
_SHORT_DECLINE_PENDING_RE = re.compile(
    r'^(?:no|nope|later|cancel|唔好|唔使|不用|不要|等陣|算了)[!！?？。.\s]*$',
    re.I,
)


HEAVY_ACTION_INTENTS = {
    'RECOMMEND_ROUTINE', 'CREATE_WORKOUT', 'CUSTOMIZE_ROUTINE', 'MODIFY_ACTIVE_WORKOUT',
    'FINISH_WORKOUT', 'LOG_MEAL', 'LOG_RECOVERY', 'RECOVERY_DELOAD_PLAN',
    'UPDATE_PROFILE_GOAL', 'NAVIGATE_PAGE', 'STORE_GEAR_RECOMMEND', 'NUTRITION_RECOMMEND_MEAL'
}


def _enforce_anti_mishear_guard(msg: str, routed: dict, has_pending: bool, is_en: bool = False) -> dict:
    """Prevent 1-char ASR mishearings, stray fragments, or low-confidence guesses from triggering heavy actions."""
    if not isinstance(routed, dict):
        return routed
    if has_pending:
        return routed

    core = re.sub(r'[\s\.,!?。，！？、…\-—~]+', '', str(msg or ''))
    router_src = routed.get('routerSource') or 'guard'

    def _clarify(reply_zh: str, reply_en: str) -> dict:
        return intent_to_agent_routing({
            'intent': 'GENERAL_CHAT',
            'confidence': 0.3,
            'clarifyNeeded': True,
            'coachReply': reply_en if is_en else reply_zh,
            'routerSource': router_src,
        })

    is_tiny_ascii = bool(re.fullmatch(r'[A-Za-z0-9]+', core)) and len(core) <= 2 and core.lower() not in ('hi', 'ok', 'no')
    if (len(core) <= 1 and core != '喂') or is_tiny_ascii:
        return _clarify(
            f'剛才只聽到「{core}」，沒太聽清楚，可以多說幾個字嗎？' if core else '剛才沒太聽清楚，可以再說一次嗎？',
            f'I only caught "{core}" — could you say a bit more?' if core else "I didn't quite catch that — could you say it again?"
        )

    intent = str(routed.get('intent') or 'GENERAL_CHAT').upper()
    conf = float(routed.get('confidence') or 0.0)
    if intent in HEAVY_ACTION_INTENTS:
        if conf < 0.72:
            return _clarify(
                '剛才沒太聽清楚，可以再說清楚一點你想做什麼嗎？',
                "I didn't quite catch that — could you clarify what you'd like to do?"
            )
        if intent == 'RECOMMEND_ROUTINE' and len(core) < 3 and not re.search(r'(?:課表|routine|plan)', core, re.I):
            return _clarify(
                '剛才沒太聽清楚，你是想請我推薦新課表嗎？',
                "I didn't quite catch that — would you like me to recommend a new workout routine?"
            )
        if intent == 'FINISH_WORKOUT' and not re.search(r'(?:收工|結束|完成|練完|操完|不練|唔操|finish|end|done)', core, re.I):
            return _clarify(
                '剛才沒太聽清楚，你是想結束今天的訓練嗎？',
                "I didn't quite catch that — did you want to finish today's workout?"
            )
        if intent in ('LOG_MEAL', 'UPDATE_PROFILE_GOAL') and len(core) < 3:
            return _clarify(
                '剛才沒太聽清楚，可以再說清楚一點嗎？',
                "I didn't quite catch that — could you say a bit more?"
            )

    return routed


def classify_with_gemini_decisions(user_message: str, user_id: str = '') -> dict | None:
    """
    New Jev Layer using official Gemini Decisions API (POST /v1beta/decisions).
    Evaluates all 8 structured questions in a single zero-output-token parallel pass.
    """
    api_key = get_gemini_api_key()
    msg = str(user_message or '').strip()
    if not api_key or not msg or _is_provider_cooling_down('gemini'):
        return None
    decision_model = get_gemini_decision_model()
    payload = {
        'model': decision_model,
        'input': msg,
        'questions': {
            'primary_intent': {
                'type': 'choice',
                'instructions': '使用者這句話最主要想做什麼？',
                'criteria': {
                    'log_workout': '紀錄剛完成的組數、重量、次數或開始休息計時。',
                    'log_food': '陳述剛吃過或喝過的餐點與食物。',
                    'ask_training_plan': '詢問今天怎麼練、調整課表、換動作、降載或衝重量。',
                    'ask_nutrition': '詢問飲食選擇、熱量、蛋白質缺口或下一餐吃什麼。',
                    'casual_chat': '打招呼、閒聊、一般健身觀念或回顧問答。',
                    'undo_or_edit': '要求撤銷、取消或修改上一筆紀錄。',
                },
            },
            'has_joint_pain': {
                'type': 'noul',
                'instructions': '使用者是否提到任何關節、肌肉的疼痛、發酸、緊繃、拉傷、頭暈或身體不適？',
                'criteria': {
                    'true_description': '提到任何痛、酸、刺痛、拉傷、扭到、頭暈、唔舒服、手腕/腰/膊頭/膝頭不適。',
                    'false_description': '完全沒有提到身體疼痛、發酸或不適。',
                },
            },
            'pain_area': {
                'type': 'choice',
                'instructions': '若有提到不適，最接近哪個部位？（沒有請選 none）',
                'criteria': {
                    'none': '沒有提到任何不適部位。',
                    'wrist': '手腕、腕關節。',
                    'shoulder': '肩膀、膊頭、前三角。',
                    'elbow': '手肘、肘關節。',
                    'lower_back': '腰、下背、腰椎。',
                    'knee': '膝蓋、膝頭。',
                    'other': '其他身體部位或全身性頭暈。',
                },
            },
            'has_fatigue_signal': {
                'type': 'noul',
                'instructions': '使用者是否提到沒睡飽、熬夜、很累、精神差或恢復不足？',
                'criteria': {
                    'true_description': '提及睡眠不足、熬夜、沒力、很累、疲勞、精神差。',
                    'false_description': '沒有提及疲勞或睡眠不足。',
                },
            },
            'has_low_appetite': {
                'type': 'noul',
                'instructions': '使用者是否提到胃口不好、吃不下或進食不足？',
                'criteria': {
                    'true_description': '提及胃口差、吃不下、今天吃很少、少吃、沒食慾。',
                    'false_description': '沒有提及食慾差或進食不足。',
                },
            },
            'needs_mcp_calculation': {
                'type': 'noul',
                'instructions': '這句話是否需要查詢歷史數據、計算重量組數、降載建議或計算營養熱量？',
                'criteria': {
                    'true_description': '需要系統計算重量/組數/降載/關節替代/熱量或蛋白質缺口。',
                    'false_description': '純打招呼、閒聊或無需計算的短回覆。',
                },
            },
            'needs_spoken_reply': {
                'type': 'noul',
                'instructions': '是否需要語音教練開口回覆（單純報組數或記食物若無風險可為 no，詢問或閒聊為 yes）？',
                'criteria': {
                    'true_description': '使用者在提問、尋求建議、閒聊或表達不適，需要教練說話。',
                    'false_description': '單純報組數、計時或重複記食物且無風險，只需提示音與確認卡。',
                },
            },
            'cacheable_command': {
                'type': 'noul',
                'instructions': '這是否為不含身體不適、且未來可重複使用的標準短指令？',
                'criteria': {
                    'true_description': '標準短紀錄指令，例如固定餐點、報重量組數、休息計時，且無疼痛風險。',
                    'false_description': '開放問題、閒聊、含任何身體不適或高度一次性語句。',
                },
            },
        },
    }
    req = urllib.request.Request(
        'https://generativelanguage.googleapis.com/v1beta/decisions',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key},
        method='POST',
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = data.get('usage') or {}
        in_tok = int(usage.get('total_input_tokens') or usage.get('input_tokens') or usage.get('promptTokenCount') or 0)
        log_api_usage(user_id, 'jev_decision', decision_model, in_tok, 0, elapsed_ms)
        answers = data.get('answers') or {}
        if not isinstance(answers, dict) or not answers:
            return None

        def _noul(qid: str, thresh: float = 0.50) -> tuple:
            a = answers.get(qid) or {}
            p = float(a.get('noul') if a.get('noul') is not None else 0.0)
            return (p >= thresh), round(p, 3)

        def _choice(qid: str, default_val: str) -> tuple:
            a = answers.get(qid) or {}
            return str(a.get('choice') or default_val), round(float(a.get('confidence') or 0.0), 3)

        primary_intent, intent_conf = _choice('primary_intent', 'casual_chat')
        pain_area, _ = _choice('pain_area', 'none')
        has_pain, pain_prob = _noul('has_joint_pain', 0.35)
        has_fatigue, fatigue_prob = _noul('has_fatigue_signal', 0.50)
        has_low_appetite, appetite_prob = _noul('has_low_appetite', 0.50)
        needs_mcp, mcp_prob = _noul('needs_mcp_calculation', 0.45)
        needs_spoken, spoken_prob = _noul('needs_spoken_reply', 0.50)
        cacheable, cache_prob = _noul('cacheable_command', 0.65)
        # Safety invariant: any risk keyword or pain signal strictly disables caching
        if has_pain or has_safety_risk_keyword(msg):
            has_pain = True
            cacheable = False
        return {
            'source': 'gemini_decision',
            'model': decision_model,
            'latencyMs': round(elapsed_ms, 1),
            'primary_intent': primary_intent,
            'confidence': intent_conf,
            'has_joint_pain': has_pain,
            'has_joint_pain_prob': pain_prob,
            'pain_area': pain_area if has_pain else 'none',
            'has_fatigue_signal': has_fatigue,
            'has_fatigue_signal_prob': fatigue_prob,
            'has_low_appetite': has_low_appetite,
            'has_low_appetite_prob': appetite_prob,
            'needs_mcp_calculation': needs_mcp,
            'needs_mcp_calculation_prob': mcp_prob,
            'needs_spoken_reply': needs_spoken,
            'needs_spoken_reply_prob': spoken_prob,
            'cacheable_command': cacheable,
            'cacheable_command_prob': cache_prob,
        }
    except urllib.error.HTTPError as he:
        body_txt = ''
        try:
            body_txt = he.read().decode('utf-8', errors='ignore')[:200]
        except Exception:
            pass
        print(f"[Gemini Decisions Fallback HTTP {he.code}] {body_txt or he.reason}")
        return None
    except Exception as exc:
        print(f"[Gemini Decisions Fallback] {exc}")
        return None


def classify_semantic_intent(user_message: str, history=None, runtime_context: dict = None, user_id: str = '') -> dict:
    """
    LLM-First Semantic JSON Intent Router & Structured Action Planner using recent turns
    (excluding welcome message) + rich live app context + pendingAction.
    """
    msg = str(user_message or '').strip()
    if _is_acute_injury_emergency(msg):
        return intent_to_agent_routing({'intent': 'EMERGENCY_STOP_WORKOUT', 'confidence': 0.98, 'routerSource': 'safety_deterministic'})
    ctx = runtime_context if isinstance(runtime_context, dict) else {}
    workout = ctx.get('workout') if isinstance(ctx.get('workout'), dict) else {}
    saved_routines = ctx.get('savedRoutines') if isinstance(ctx.get('savedRoutines'), list) else []
    workout_status = 'ACTIVE' if workout.get('inWorkout') else ('SCHEDULED' if saved_routines else 'NONE')
    pending_action = ctx.get('pendingAction') if isinstance(ctx.get('pendingAction'), dict) else None
    ptype = str(pending_action.get('type') or '').strip() if pending_action else ''
    has_pending = bool(ptype)

    fb = _fallback_semantic_intent(msg, pending_action, workout)
    fb['routerSource'] = 'fallback'
    if has_pending and len(msg) <= 6 and (_SHORT_CONFIRM_PENDING_RE.match(msg) or _SHORT_DECLINE_PENDING_RE.match(msg)):
        return _enforce_anti_mishear_guard(msg, fb, has_pending=has_pending, is_en=False)

    # Phase 2: Try new Jev (Gemini Decisions API - 0 output tokens, 8 parallel questions)
    decision_sig = classify_with_gemini_decisions(msg, user_id=user_id) if not has_pending else None
    if isinstance(decision_sig, dict):
        if decision_sig.get('has_joint_pain'):
            mapped_intent = 'MODIFY_ACTIVE_WORKOUT'
            req_rx = True
        else:
            p_map = {
                'log_workout': 'MODIFY_ACTIVE_WORKOUT',
                'log_food': 'LOG_MEAL',
                'ask_training_plan': 'CREATE_WORKOUT',
                'ask_nutrition': 'NUTRITION_RECOMMEND_MEAL',
                'casual_chat': 'GENERAL_CHAT',
                'undo_or_edit': 'MODIFY_ACTIVE_WORKOUT',
            }
            mapped_intent = p_map.get(decision_sig.get('primary_intent'), '')
            req_rx = bool(decision_sig.get('needs_mcp_calculation') or mapped_intent in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT'))
        if mapped_intent and (decision_sig.get('has_joint_pain') or decision_sig.get('confidence', 0.0) >= 0.48):
            routed_dec = intent_to_agent_routing({
                'intent': mapped_intent,
                'confidence': max(0.7, float(decision_sig.get('confidence') or 0.75)),
                'requires_prescription': req_rx,
                'routerSource': 'gemini_decision',
            })
            routed_dec['decisionSignals'] = decision_sig
            # Preserve exact structured params from fallback when applicable (e.g., food/workout/rest)
            if mapped_intent == fb.get('intent') and fb.get('actionParams'):
                routed_dec['actionParams'] = fb['actionParams']
            return _enforce_anti_mishear_guard(msg, routed_dec, has_pending=has_pending, is_en=False)

    pending_label = pending_action.get('title') or pending_action.get('routineName') or '' if has_pending else ''
    pending_opts = pending_action.get('options') if (has_pending and isinstance(pending_action.get('options'), list)) else None
    pending_str = f"{ptype} ({pending_label}{f' options={json.dumps(pending_opts, ensure_ascii=False)}' if pending_opts else ''})" if has_pending else "NONE"

    user_ctx = ctx.get('user') if isinstance(ctx.get('user'), dict) else {}
    nut_ctx = ctx.get('nutrition') if isinstance(ctx.get('nutrition'), dict) else {}
    store_gear = ctx.get('storeGear') if isinstance(ctx.get('storeGear'), list) else []
    lang_hint = str(ctx.get('outputLang') or 'auto')
    is_en_output = (normalize_output_lang(lang_hint) == 'en') or bool(
        re.match(r"^[a-zA-Z0-9\s.,!?'\"()\-/+:%$]+$", msg) and re.search(r'[a-zA-Z]{2,}', msg)
    )

    filtered_raw = [m for m in (history if isinstance(history, list) else []) if not _is_welcome_message(m)]
    clean_hist = sanitize_chat_history(filtered_raw)[-6:]
    hist_txt = "\n".join([f"{m['role']}: {m['content']}" for m in clean_hist]) or "none"

    if is_en_output:
        critical_output_line = (
            "CRITICAL OUTPUT STYLE: English mode is ACTIVE. You MUST write coachReply and ALL text fields inside actionParams "
            "(foodName, label as \"Option A\"/\"Option B\", customLabel, formTip, reason, venue) strictly in natural, concise American English "
            "with ZERO Chinese characters (even if user wrote mixed/Chinese text or VerifiedStoreMenuRAG is in Chinese — translate store item names naturally into English), no markdown, no technical jargon."
        )
    else:
        critical_output_line = (
            "CRITICAL OUTPUT STYLE: Always understand Cantonese/Mandarin/English input effortlessly, BUT ALWAYS write coachReply and Chinese text inside actionParams in STANDARD WRITTEN TRADITIONAL CHINESE / Mandarin (繁體中文國語書面語) unless user writes purely in English! Strictly FORBID Cantonese colloquial words such as 嘅/唔/咗/啲/係/冇/睇/點算/開波/搞掂/仲差/尋晚/依家/我地/好呀/咩/喇/呢款/嗰個, zero Simplified Chinese, no markdown, no technical jargon."
        )

    sys_prompt = (
        "You are the semantic Intent Router & Action Planner for Reply AI fitness coach. Understand ANY natural Cantonese/Mandarin/English phrasing without relying on keywords, and output ONE JSON object ONLY:\n"
        '{"intent":"...","confidence":0.95,"requires_prescription":false,"targetFocus":null,"actionParams":{},"coachReply":"..."}\n'
        "Intents & actionParams:\n"
        "- CONFIRM_START_WORKOUT: ONLY when PendingAction is START_RECOMMENDED_ROUTINE and user confirms starting now.\n"
        "- CONFIRM_PENDING_ACTION: ONLY when PendingAction is active (other than START_RECOMMENDED_ROUTINE) and user confirms/picks option/applies/views it. actionParams: {\"selectedOptionIndex\":0_or_1_or_null,\"addToCart\":false}. If declining/deferring, output GENERAL_CHAT.\n"
        "- RECOMMEND_ROUTINE: wants coach to recommend/pick a full multi-day workout routine.\n"
        "- FINISH_WORKOUT: ONLY when State is ACTIVE and user wants to wrap up/finish the whole workout session. actionParams: {\"wantsNutritionNext\":true}\n"
        "- NUTRITION_RECOMMEND_MEAL: asks remaining calories/protein, what to eat at any venue (茶餐廳/7-11/小七/7仔/全家/麥當勞/壽司/宵夜 etc), OR says previous meal options are unavailable ('沒有呢'/'都沒有'/'賣完了'/'換別的'). Default region is Taiwan (台灣門市). ONLY pick real Taiwan items from VerifiedStoreMenuRAG — NEVER invent items and NEVER use HK brands (7-SELECT/維他奶). STRICT ANTI-REPETITION: NEVER repeat any product/brand/main protein listed in RejectedUnavailableItems or PendingAction.options! Switch to completely different shelf categories (e.g. 鹽味毛豆莢, 關東煮板豆腐＋白蘿蔔, 現蒸地瓜, 光泉低脂鮮乳, 統一AB無加糖優酪乳, 石安牧場蛋沙拉三明治, 雙蔬鮪魚御飯糰, 大成嫩雞胸). actionParams: {\"venue\":\"...\",\"mealType\":\"dinner|lunch|snack|breakfast\",\"options\":[{\"label\":\"方案 A\",\"foodName\":\"...\",\"calories\":420,\"protein\":38,\"carbs\":35,\"fat\":12},{\"label\":\"方案 B\",\"foodName\":\"...\",\"calories\":360,\"protein\":34,\"carbs\":28,\"fat\":10}]}\n"
        "- RECOVERY_DELOAD_PLAN: reports poor sleep/all-nighter/fatigue AND still wants a lighter/safe workout today (not refusing). Infer proportional weightScale (0.65-0.90) & dropSets (1-2). actionParams: {\"sleepHours\":4,\"quality\":2,\"weightScale\":0.8,\"dropSets\":1,\"restSeconds\":150,\"reason\":\"...\"}\n"
        "- UPDATE_PROFILE_GOAL: user reports ANY body metric update or goal/experience shift in natural phrasing — absolute weight ('我現在的體重是69公斤'/'I weigh 68.5kg'), relative weight change ('我發現我現在重了兩公斤'/'最近瘦了3公斤'/'gained 2kg'/'lost 1.5kg'), height, age, or goal (精實啲=fatloss, 變大隻=muscle, 維持=fitness). For relative weight changes, ALWAYS set signed weightDeltaKg (e.g. 2 or -3) AND compute weightKg = User.weight + weightDeltaKg; for absolute weight set weightKg and weightDeltaKg:null. actionParams: {\"weightKg\":null,\"weightDeltaKg\":null,\"heightCm\":null,\"age\":null,\"goal\":\"fatloss|muscle|fitness|null\",\"experience\":null}\n"
        "- CUSTOMIZE_ROUTINE: adjusts routine for short time or avoiding equipment/movements (avoidEquipment uses [\"barbell\",\"dumbbell\",\"cable\",\"machine\",\"bodyweight\"]). actionParams: {\"targetDay\":null,\"targetMuscle\":null,\"timeMinutes\":null,\"maxExercises\":null,\"maxWorkingSets\":null,\"restSeconds\":null,\"avoidEquipment\":[],\"avoidExercises\":[],\"customLabel\":\"...\"}\n"
        "- STORE_GEAR_RECOMMEND: asks for gym gear/wraps/straps/sleeves/belt OR grip/wrist support tools from StoreGear IDs. actionParams: {\"gearId\":\"gear_wrist_wraps|gear_lifting_straps|gear_knee_sleeves|gear_lifting_belt\",\"formTip\":\"...\"}\n"
        "- CREATE_WORKOUT: user wants to add/create a new custom workout routine (e.g. 幫我加課表 / 幫我加一個練胸的課表). Pick 3-5 IDs from (chest: bp,inc_bp,db_press,inc_db,chest_machine,pec_deck,tricep_push; back: dl,barbell_row,lat_pulldown,seated_cable_row,db_curl; legs: sq,leg_press,rdl,lying_leg_curl,calf_standing; shoulders: ohp,db_shoulder_press,lat_raise,face_pull; arms: barbell_curl,hammer_curl,tricep_push; core: plank,cable_crunch,hanging_leg_raise). actionParams: {\"routineName\":\"...\",\"targetMuscles\":[\"chest\"],\"exerciseIds\":[\"bp\",\"inc_db\",\"pec_deck\",\"tricep_push\"],\"setsPerExercise\":3,\"reps\":10,\"restSeconds\":90}\n"
        "- MODIFY_ACTIVE_WORKOUT: explicit mid-workout set/weight/reps edit, swap, or mild-to-moderate joint discomfort (NEVER for general questions about past workouts or weekly training volume, and NEVER emit SWAP_EXERCISE for acute injury or sprain).\n"
        "- EMERGENCY_STOP_WORKOUT: immediate workout termination when user reports acute injury, sprain, strain, dizziness, chest pain, numbness, bleeding, or severe pain (e.g. '我好像受傷了', '我好像扭到了').\n"
        "- LOG_MEAL: user states they ate or drank any food/meal/combo (e.g. 我吃了麥當勞的麥香魚套餐飲無糖可樂 / 剛吃雞腿便當). Estimate realistic macros (sugar-free drinks like 無糖可樂/Zero/無糖茶 = 0 kcal, include them in foodName). actionParams: {\"foodName\":\"...\",\"calories\":710,\"protein\":19,\"carbs\":80,\"fat\":34,\"mealType\":\"breakfast|lunch|dinner|snack\"}\n"
        "- NAVIGATE_PAGE: switch app tabs, open/close chat, switch language, start empty workout, open recommended splits, or hang up/end call. actionParams: {\"targetPage\":\"workout|nutrition|recovery|records|store|settings|null\",\"uiAction\":\"OPEN_CHAT|CLOSE_CHAT|SET_LANG_EN|SET_LANG_ZH|START_EMPTY_WORKOUT|OPEN_RECOMMENDED_MODAL|END_CALL|NONE\"}\n"
        "- LOG_RECOVERY: log normal sleep/recovery check-in WITHOUT requesting a deload workout (e.g. 昨晚睡了8小時精神很好幫我打卡). actionParams: {\"sleepHours\":8,\"quality\":4}\n"
        "- SKIP_OR_REST: explicitly refuse/skip today completely.\n"
        "- GENERAL_CHAT: pure greeting, general fitness/training-volume/frequency/technique/retrospective Q&A (e.g. '前一週深蹲一次跑步一次這樣夠嗎運動量'), chat, or declining PendingAction.\n"
        "ANTI-MISHEAR SAFETY: NEVER guess or trigger heavy workflow/action intents (RECOMMEND_ROUTINE, CREATE_WORKOUT, MODIFY_ACTIVE_WORKOUT, FINISH_WORKOUT, LOG_MEAL, UPDATE_PROFILE_GOAL, NAVIGATE_PAGE, etc.) on 1-3 character ASR fragments, cut-off words, or unclear phrases when PendingAction is NONE. Output {\"intent\":\"GENERAL_CHAT\",\"confidence\":0.35,\"clarifyNeeded\":true,\"coachReply\":\"剛才沒太聽清楚，可以再說一次你想做什麼嗎？\"} instead.\n"
        f"{critical_output_line}"
    )
    recent_user_turns = [m['content'] for m in clean_hist if m.get('role') == 'user'][-3:]
    rag_parts = [msg]
    if has_pending or len(msg) <= 12:
        if pending_action and pending_action.get('venue'):
            rag_parts.append(str(pending_action['venue']))
        if pending_label:
            rag_parts.append(pending_label)
        rag_parts.extend(recent_user_turns)
    rag_query_text = " ".join([x for x in rag_parts if x])

    diet_rag_hits = []
    try:
        diet_rag_hits = retrieve_rag_knowledge(rag_query_text, top_k=2, agent_role='DIET_AGENT') or []
    except Exception:
        diet_rag_hits = []
    menu_rag_line = (
        f"VerifiedStoreMenuRAG:{json.dumps([{'id': r.get('id'), 'title': r.get('title'), 'menu': r.get('recommendation')} for r in diet_rag_hits], ensure_ascii=False)}"
        if diet_rag_hits
        else ""
    )
    rejected_list = []
    if ptype == 'LOG_RECOMMENDED_MEAL' and pending_action:
        if isinstance(pending_action.get('rejectedItems'), list):
            rejected_list.extend(pending_action['rejectedItems'])
        if pending_opts:
            rejected_list.extend(pending_opts)
    rejected_unique = list(dict.fromkeys([str(x) for x in rejected_list if x]))
    rejected_line = (
        f"RejectedUnavailableItems:{json.dumps(rejected_unique, ensure_ascii=False)}"
        if rejected_unique
        else ""
    )

    ctx_lines = [
        f"Lang:{lang_hint} State:{workout_status} PendingAction:{pending_str}",
        f"User:{json.dumps({'goal': user_ctx.get('goal', 'muscle'), 'weight': user_ctx.get('weight', 70), 'dietRestrictions': user_ctx.get('dietRestrictions', [])}, ensure_ascii=False)}",
        f"Nutrition:{json.dumps({'remainCal': nut_ctx.get('remainingCalories', 600), 'proteinGap': nut_ctx.get('proteinGap', 45)}, ensure_ascii=False)}",
        f"SavedRoutines:{json.dumps(saved_routines[:5], ensure_ascii=False)}" if saved_routines else "",
        f"StoreGear:{json.dumps(store_gear, ensure_ascii=False)}" if store_gear else "",
        menu_rag_line,
        rejected_line,
        f"Recent:{hist_txt}",
        f"Msg:{msg}",
    ]
    user_prompt = "\n".join([x for x in ctx_lines if x])
    messages = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_prompt}]

    try:
        res = chat_with_cloud_or_local(
            messages,
            PREFERRED_ROUTER_MODELS,
            max_tokens=360,
            temperature=0.1,
            json_mode=True,
            timeout=12.0,
            num_ctx=2048,
        )
        parsed = extract_json_object(res.get('content', ''))
        if not parsed or not parsed.get('intent'):
            return _enforce_anti_mishear_guard(msg, fb, has_pending=has_pending, is_en=is_en_output)
        parsed['routerSource'] = 'llm'
        if has_pending and str(parsed.get('intent', '')).upper() == 'RECOMMEND_ROUTINE' and len(msg) <= 18 and not re.search(r'課表|計畫|計劃|換|別|另|routine|plan', msg, re.I):
            if not _DECLINE_PENDING_RE.search(msg):
                c_intent = 'CONFIRM_START_WORKOUT' if ptype == 'START_RECOMMENDED_ROUTINE' else 'CONFIRM_PENDING_ACTION'
                return _enforce_anti_mishear_guard(msg, intent_to_agent_routing({'intent': c_intent, 'confidence': 0.92, 'routerSource': 'llm'}), has_pending=has_pending, is_en=is_en_output)
        return _enforce_anti_mishear_guard(msg, intent_to_agent_routing(parsed), has_pending=has_pending, is_en=is_en_output)
    except Exception:
        return _enforce_anti_mishear_guard(msg, fb, has_pending=has_pending, is_en=is_en_output)


def _format_compact_profile(profile: dict) -> str:
    if not isinstance(profile, dict):
        return "無"
    parts = []
    if profile.get('goal'):
        parts.append(f"目標:{profile['goal']}")
    if profile.get('experience'):
        parts.append(f"經驗:{profile['experience']}")
    if profile.get('frameType'):
        parts.append(f"體型:{profile['frameType']}")
    for k in ('injuries', 'avoidedExercises', 'dietRestrictions', 'gearPreferences'):
        val = profile.get(k)
        if isinstance(val, list) and val:
            parts.append(f"{k}:{','.join(str(x) for x in val[:4])}")
    exc = profile.get('episodicExceptions')
    if isinstance(exc, list) and exc:
        parts.append("保護例外:" + ";".join(str(x.get('reason') or x.get('exerciseId') or '') for x in exc[-3:] if isinstance(x, dict)))
    return "｜".join(parts) or "一般"


def _format_compact_runtime(ctx: dict, sem_intent_name: str) -> str:
    if not isinstance(ctx, dict):
        return "無"
    parts = []
    if ctx.get('todayDate') or ctx.get('weekday'):
        parts.append(f"今天:{ctx.get('todayDate', '')} {ctx.get('weekday', '')}".strip())
    if ctx.get('weeklyDays'):
        parts.append(f"週目標:{ctx['weeklyDays']}天")
    rec = ctx.get('recoveryToday') if isinstance(ctx.get('recoveryToday'), dict) else {}
    if rec.get('sleepHours') or rec.get('readinessScore'):
        parts.append(f"睡眠:{rec.get('sleepHours', '?')}h/準備度:{rec.get('readinessScore', '?')}")
    wo = ctx.get('workout') if isinstance(ctx.get('workout'), dict) else {}
    if wo.get('inWorkout'):
        parts.append(f"訓練中:{wo.get('exerciseName', '')} 第{wo.get('setIndex', 1)}組")
    elif sem_intent_name in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT'):
        srs = ctx.get('savedRoutines') if isinstance(ctx.get('savedRoutines'), list) else []
        if srs:
            parts.append("課表:" + ",".join(str(r.get('name', '')) for r in srs[:4] if isinstance(r, dict)))
        rws = ctx.get('recentWorkouts') if isinstance(ctx.get('recentWorkouts'), list) else []
        if rws:
            parts.append("近期:" + ",".join(str(w.get('name', '')) for w in rws[:2] if isinstance(w, dict)))
    if sem_intent_name in ('LOG_MEAL', 'SKIP_OR_REST'):
        nut = ctx.get('nutritionToday') if isinstance(ctx.get('nutritionToday'), dict) else {}
        meals = ctx.get('todayMeals') if isinstance(ctx.get('todayMeals'), list) else []
        if meals:
            m_txt = "+".join(f"{m.get('name', '')}({round(m.get('calories', 0))}kcal)" for m in meals[:3] if isinstance(m, dict))
            parts.append(f"今日餐點:{m_txt}")
        if nut.get('consumedCalories') is not None:
            parts.append(f"熱量:{round(nut.get('consumedCalories', 0))}/{round(nut.get('targetCalories', 2000))}kcal 蛋白:{round(nut.get('protein', 0))}/{round(nut.get('targetProtein', 140))}g")
    return "｜".join(parts) or "未記錄"


def prepare_coach_ollama_request(user_id: str, user_message: str, agent_role: str, runtime_context: dict, output_lang: str = 'zh', gender: str = 'female', history=None, agent_briefs=None, mcp_prescription=None, semantic_intent: dict = None, coach_persona: str = '', mcp_orch: dict = None):
    sem_intent_name = str((semantic_intent or {}).get('intent') or 'GENERAL_CHAT').upper()
    is_fast_general = (sem_intent_name == 'GENERAL_CHAT') and not (isinstance(mcp_orch, dict) and (mcp_orch.get('diagnosticHold') or mcp_orch.get('jointFallback') or mcp_orch.get('workoutUpdate') or mcp_orch.get('mealLogged')))
    preferred_local = PREFERRED_FAST_CHAT_MODELS if is_fast_general else PREFERRED_CHAT_MODELS
    has_cloud = bool(get_configured_cloud_llm_providers())
    model_name = discover_ollama_model(preferred_local)
    if not model_name and not has_cloud:
        raise RuntimeError("教練服務目前忙碌中，請稍後再試。")
    effective_local_model = model_name or preferred_local[0]

    effective_lang = maybe_auto_cantonese(user_message, output_lang)
    lang_key, gender_key, coach_name, qwen_voice, _ = resolve_coach_persona(effective_lang, gender, coach_persona=coach_persona)
    coach_style = COACH_PERSONAS[lang_key][gender_key].get('personaStyle', '溫潤親切、像真人站在旁邊的專業健身教練')
    filtered_hist = [m for m in (history if isinstance(history, list) else []) if not _is_welcome_message(m)]
    clean_history = sanitize_chat_history(filtered_hist)[-4:]
    bundle = fetch_user_context_bundle(user_id)
    coach_profile = bundle.get('coachProfile') or default_coach_memory_profile(user_id)
    memories_txt = "；".join([m['content'] for m in (bundle['memories'] or [])[:4]]) or "無"
    briefs_txt = "；".join([
        f"{b.get('summary', '')}({b.get('constraint', '')})".replace('MCP處方', '建議').replace('準備度係數', '狀態指標')
        for b in (agent_briefs or []) if isinstance(b, dict)
    ]) or "無"

    orch = mcp_orch if isinstance(mcp_orch, dict) else {}
    diag_hold = orch.get('diagnosticHold')
    joint_fb = orch.get('jointFallback')
    workout_upd = orch.get('workoutUpdate')
    meal_log = orch.get('mealLogged')
    nut_status = orch.get('nutritionStatus')

    mcp_result_obj = {}
    if isinstance(mcp_prescription, dict) and mcp_prescription:
        mcp_result_obj['prescription'] = {
            'exercise': mcp_prescription.get('exerciseName', ''),
            'weightKg': mcp_prescription.get('targetWeight'),
            'reps': mcp_prescription.get('targetReps'),
            'sets': mcp_prescription.get('sets'),
            'restSec': mcp_prescription.get('restSeconds', 120),
            'swappedFrom': mcp_prescription.get('swappedFrom'),
            'prRejected': bool(mcp_prescription.get('prRejected')),
            'volumeReductionPct': mcp_prescription.get('volumeReductionPct'),
            'gearTip': mcp_prescription.get('gearTip'),
        }
    if isinstance(joint_fb, dict) and joint_fb.get('success'):
        mcp_result_obj['jointFallback'] = {
            'tier': joint_fb.get('tier'),
            'stopped': joint_fb.get('previousExercise'),
            'replacedWith': joint_fb.get('swappedExercise'),
            'weightKg': joint_fb.get('convertedWeight'),
            'reps': joint_fb.get('targetReps'),
        }
    if isinstance(workout_upd, dict) and workout_upd.get('success'):
        mcp_result_obj['workoutUpdated'] = {
            'exercise': workout_upd.get('exerciseName'),
            'weightKg': workout_upd.get('weightKg'),
            'sets': workout_upd.get('sets'),
        }
    if isinstance(meal_log, dict) and meal_log.get('success'):
        mcp_result_obj['mealLogged'] = {
            'meal': meal_log.get('mealName'),
            'proteinG': meal_log.get('protein'),
            'calories': meal_log.get('calories'),
        }
    if isinstance(nut_status, dict) and nut_status.get('success'):
        mcp_result_obj['nutritionToday'] = {
            'proteinConsumedG': nut_status.get('proteinConsumed'),
            'proteinTargetG': nut_status.get('proteinTarget'),
            'proteinGapG': nut_status.get('proteinGapG'),
            'caloriesConsumed': nut_status.get('consumedCalories'),
            'caloriesTarget': nut_status.get('targetCalories'),
        }
    mcp_result_json = json.dumps(mcp_result_obj, ensure_ascii=False) if mcp_result_obj else '{}'

    rag_top_k = 0 if (sem_intent_name == 'GENERAL_CHAT' or diag_hold) else (1 if sem_intent_name in ('SKIP_OR_REST', 'LOG_MEAL') else 2)
    rag_hits = []
    rag_warnings = list(orch.get('degradationWarnings') or [])
    if rag_top_k > 0:
        orch_rag = orch.get('ragResults')
        if isinstance(orch_rag, list) and orch_rag:
            rag_hits = orch_rag[:rag_top_k]
        else:
            rag_query = f"{clean_history[-1]['content']} {user_message}" if (len(user_message or '') < 14 and clean_history) else user_message
            rag_diag = retrieve_rag_with_diagnostics(rag_query, bundle['memories'], top_k=rag_top_k, user_id=user_id, agent_role=agent_role)
            rag_hits = rag_diag.get('results', [])
            rag_warnings.extend(rag_diag.get('warnings', []))
    rag_txt = "；".join([
        f"{h['title']}:{str(h.get('recommendation', ''))[:70]}"
        for h in rag_hits
    ]) or "無"

    workout_day_state = resolve_workout_day_state(sem_intent_name, runtime_context)
    compact_runtime = _format_compact_runtime(runtime_context, sem_intent_name)
    is_safety_or_pain = bool(joint_fb or diag_hold or has_safety_risk_keyword(user_message) or (isinstance(mcp_prescription, dict) and mcp_prescription.get('prRejected')))

    if diag_hold:
        role_note = "先診斷後處方：禁止改課表或重量，只反問一個簡短診斷問題（句尾帶問號）。"
    elif workout_day_state == 'REST_OR_SKIPPED':
        role_note = "學員今日休息不練：溫暖認同並提醒補水早睡，嚴禁催促去練。"
    elif agent_role in ('DIET_AGENT', 'NUTRITION_AGENT'):
        role_note = "飲食重點：只講飲食、熱量與蛋白質缺口克數，不扯重訓。"
    else:
        role_note = f"狀態：{compact_runtime}｜記憶：{memories_txt}"

    if lang_key == 'en':
        system_prompt = (
            f"You are HoldOn Coach's voice trainer ({coach_name}, style: {coach_style}).\n"
            "Your only job is to speak the backend-calculated result or knowledge like a real trainer standing next to the user.\n"
            "Rules:\n"
            "1. 1-2 spoken sentences only, 12-30 words max (up to 40 words for injury warnings).\n"
            "2. Pure spoken plain text ONLY. No Markdown, no emoji, no parentheses.\n"
            "3. Keep the first clause short (4-8 words) ending in comma or period so TTS starts instantly.\n"
            "4. NEVER do math. Copy ALL numbers from mcp_result_json verbatim.\n"
            "5. Jump straight to the point—never say 'As an AI coach'.\n"
            f"mcp_result_json: {mcp_result_json}\n"
            f"rag_context: {rag_txt}\n"
            f"{role_note}"
        )
    else:
        cantonese_note = "用自然廣東話口語回覆。" if lang_key == 'yue' else "用自然繁體中文口語回覆，禁簡體字。"
        system_prompt = (
            f"你是 HoldOn Coach 的專屬語音健身教練（當前人設：{coach_name}，語氣風格：{coach_style}）。\n"
            f"你的唯一任務，是把後端系統已經計算好的結果（{mcp_result_json}）或查詢到的知識（{rag_txt}），用最自然、像真人教練站在旁邊講話的口吻轉述給學員。{cantonese_note}\n"
            "嚴格規則（違反會導致語音卡頓與爆預算）：\n"
            "1. 長度硬限制：每次回覆只能 1 至 2 句口語，總字數嚴格控制在 20 至 45 字內（除非涉及傷患警示，最多放寬至 60 字）。\n"
            "2. 純口語、禁格式：只輸出可以直接朗讀的純文字。禁止使用 Markdown（如星號、條列、標題）、禁止 Emoji、禁止括號補充說明。\n"
            "3. 標點切句優化：第一句請控制在 8 至 15 字內並以逗號或句號結束，方便語音系統立刻開始發聲。\n"
            "4. 絕不自行算數：所有重量、組數、卡路里數字必須 100% 照搬 mcp_result_json，不得自行加減或修改安全降載建議；若無數字則不要亂猜。\n"
            "5. 語氣自然：不要每次都講「好的，沒問題」「身為你的AI教練」，直接切入重點，像熟人對話。\n"
            f"補充狀態：{role_note}"
            + (f"｜顧問摘要：{briefs_txt}" if briefs_txt != "無" else "")
        )

    mem_keys_set = {str(m.get('mem_key', '')).lower() for m in bundle['memories']}
    q_low = (user_message or '').lower()
    gear_spotlight = ""
    if any(k in mem_keys_set for k in ('small_frame', 'wrist_pain')) and any(w in q_low for w in ['推', '胸', '臥推', '肩', 'bench', 'press', 'push']):
        gear_spotlight = "必答：順帶提醒戴護腕穩定手腕。\n"
    elif 'grip_bottleneck' in mem_keys_set and any(w in q_low for w in ['背', '拉', '划船', '硬舉', '手先酸', '握', 'pull', 'row', 'deadlift']):
        gear_spotlight = "必答：順帶提醒正式組用拉力帶。\n"

    ollama_messages = [{'role': 'system', 'content': gear_spotlight + system_prompt}]
    ollama_messages.extend(clean_history)
    ollama_messages.append({'role': 'user', 'content': user_message})

    is_small_model = '3b' in effective_local_model.lower() or '1.5b' in effective_local_model.lower()
    max_tokens = 115 if is_safety_or_pain else 85
    payload = {
        'model': effective_local_model,
        'messages': ollama_messages,
        'stream': False,
        'keep_alive': '30m',
        'options': {
            'num_ctx': 1024 if is_small_model else 2048,
            'num_predict': max_tokens,
            'temperature': 0.4,
            'repeat_penalty': 1.12
        }
    }
    if 'qwen3' in effective_local_model.lower():
        payload['think'] = False

    return {
        'model_name': model_name,
        'preferred_local': preferred_local,
        'max_tokens': max_tokens,
        'payload': payload,
        'lang_key': lang_key,
        'coach_name': coach_name,
        'qwen_voice': qwen_voice,
        'rag_hits': rag_hits,
        'rag_warnings': rag_warnings,
        'briefs_count': len(agent_briefs or [])
    }


def _dedupe_warnings(warnings: list) -> list:
    seen = set()
    out = []
    for w in warnings or []:
        if not isinstance(w, dict):
            continue
        key = (w.get('code', ''), w.get('source', ''), w.get('message', ''))
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


def chat_with_ollama_coach(user_id: str, user_message: str, agent_role: str, runtime_context: dict, output_lang: str = 'zh', gender: str = 'female', history=None, agent_briefs=None, mcp_prescription=None, semantic_intent: dict = None, coach_persona: str = '', mcp_orch: dict = None, force_local: bool = False):
    # Deterministic Diagnose-First fast reply when System 2 holds workout mutation
    diag_hold = (mcp_orch or {}).get('diagnosticHold') if isinstance(mcp_orch, dict) else None
    if isinstance(diag_hold, dict):
        eff_lang = maybe_auto_cantonese(user_message, output_lang)
        lang_key, _, coach_name, qwen_voice, _ = resolve_coach_persona(eff_lang, gender, coach_persona=coach_persona)
        q_key = 'question_en' if lang_key == 'en' else ('question_yue' if lang_key == 'yue' else 'question_zh')
        reply = diag_hold.get(q_key) or diag_hold.get('question_zh') or '先別急著改課表——你目前主要是沒睡好精神差，還是特定關節部位不適？'
        return {
            'model': 'system2-diagnostic-guard',
            'llmBackend': 'system2:diagnostic-guard',
            'reply': reply,
            'coachName': coach_name,
            'qwenVoice': qwen_voice,
            'outputLang': lang_key,
            'tFirstResponse': now_ms(),
            'ragHits': [],
            'ragUris': [],
            'ragSources': [],
            'degradationWarnings': _dedupe_warnings((mcp_orch or {}).get('degradationWarnings') or []),
            'collaborationMeta': {
                'ragTitles': [],
                'ragUris': [],
                'effectiveLang': lang_key,
                'briefsCount': len(agent_briefs or [])
            }
        }

    prep = prepare_coach_ollama_request(
        user_id, user_message, agent_role, runtime_context,
        output_lang=output_lang, gender=gender, history=history,
        agent_briefs=agent_briefs, mcp_prescription=mcp_prescription,
        semantic_intent=semantic_intent, coach_persona=coach_persona, mcp_orch=mcp_orch
    )
    _begin_live_chat()
    t_llm0 = time.perf_counter()
    usage_buf = {}
    try:
        llm_res = chat_with_cloud_or_local(
            prep['payload']['messages'],
            prep['preferred_local'],
            max_tokens=prep['max_tokens'],
            temperature=0.4,
            json_mode=False,
            force_local=force_local,
            timeout=15.0,
            num_ctx=prep['payload']['options']['num_ctx'],
            usage_out=usage_buf,
        )
    finally:
        _end_live_chat()
    llm_ms = (time.perf_counter() - t_llm0) * 1000.0
    t_first = now_ms()
    reply = sanitize_coach_reply(llm_res.get('content', ''), prep['lang_key'])
    log_api_usage(
        user_id,
        'coach_chat',
        llm_res.get('model') or prep['model_name'] or get_gemini_chat_model(),
        usage_buf.get('input_tokens', 0),
        usage_buf.get('output_tokens', 0),
        llm_ms,
    )
    all_warnings = _dedupe_warnings(list(prep.get('rag_warnings') or []) + list(llm_res.get('warnings') or []))
    rag_titles = [h['title'] for h in prep['rag_hits']]
    rag_uris = [h.get('uri', '') for h in prep['rag_hits'] if h.get('uri')]
    return {
        'model': llm_res.get('model') or prep['model_name'],
        'llmBackend': llm_res.get('provider', 'local:ollama'),
        'reply': reply,
        'coachName': prep['coach_name'],
        'qwenVoice': prep['qwen_voice'],
        'outputLang': prep['lang_key'],
        'tFirstResponse': t_first,
        'ragHits': rag_titles,
        'ragUris': rag_uris,
        'ragSources': [h.get('source', '') for h in prep['rag_hits'] if h.get('source')],
        'degradationWarnings': all_warnings,
        'collaborationMeta': {
            'ragTitles': rag_titles,
            'ragUris': rag_uris,
            'degradationWarnings': all_warnings,
            'llmBackend': llm_res.get('provider', 'local:ollama'),
            'effectiveLang': prep['lang_key'],
            'briefsCount': prep['briefs_count']
        }
    }


def _open_coach_token_stream(prep: dict, force_local: bool = False, usage_out: dict = None):
    """
    Try Cloud LLM SSE stream first (unless force_local=True or cooling down);
    on quota/429/error before first token, mark cooldown and seamlessly open Local Ollama stream.
    Returns (first_token, remaining_token_iter, llm_backend, warnings).
    """
    warnings = list(prep.get('rag_warnings') or [])
    messages = prep['payload']['messages']
    max_tokens = prep['max_tokens']

    if not force_local:
        for prov in get_configured_cloud_llm_providers():
            pname = prov['name']
            if _is_provider_cooling_down(pname):
                warnings.append({
                    'code': 'CLOUD_QUOTA_COOLDOWN',
                    'source': f"cloud:{pname}",
                    'message': f"{prov['label']} 目前處於額度冷卻中，已自動切換至地端模型繼續服務。",
                })
                continue
            ok_q, reason_q = CLOUD_QUOTA_GUARD.try_acquire(pname, 'chat')
            if not ok_q:
                warnings.append({
                    'code': 'CLOUD_QUOTA_RESERVE_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': f"{prov['label']} 已達 50% 安全保留額度上限（{reason_q}），自動切換至地端模型繼續服務。",
                })
                continue
            try:
                it = iter(stream_cloud_llm_chat(prov, messages, max_tokens=max_tokens, temperature=0.4, timeout=20.0, usage_out=usage_out))
                first_tok = next(it, None)
                if first_tok is not None:
                    if isinstance(usage_out, dict):
                        usage_out['model'] = prov['model']
                    return first_tok, it, f"cloud:{pname}", warnings
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
            except urllib.error.HTTPError as he:
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
                body_txt = ''
                try:
                    body_txt = he.read().decode('utf-8', errors='ignore')[:240]
                except Exception:
                    pass
                is_q = _is_quota_error(he, body_txt)
                _mark_provider_cooldown(pname, 300 if is_q else 60, f"HTTP {he.code}: {body_txt or he.reason}")
                warnings.append({
                    'code': 'CLOUD_QUOTA_FALLBACK' if is_q else 'CLOUD_ERROR_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': (
                        f"{prov['label']} 額度已達上限，已自動切換為地端模型回覆。"
                        if is_q else f"{prov['label']} 暫時無回應，已自動切換為地端模型回覆。"
                    ),
                })
            except Exception as exc:
                CLOUD_QUOTA_GUARD.release_on_failure(pname, 'chat')
                is_q = _is_quota_error(exc)
                _mark_provider_cooldown(pname, 300 if is_q else 60, str(exc))
                warnings.append({
                    'code': 'CLOUD_QUOTA_FALLBACK' if is_q else 'CLOUD_ERROR_FALLBACK',
                    'source': f"cloud:{pname}",
                    'message': (
                        f"{prov['label']} 額度已達上限，已自動切換為地端模型回覆。"
                        if is_q else f"{prov['label']} 連線逾時或暫不可用，已自動切換為地端模型回覆。"
                    ),
                })

    if not prep.get('model_name'):
        local_model = discover_ollama_model(prep['preferred_local'])
        if not local_model:
            raise RuntimeError("雲端與地端模型目前皆無法使用，請稍後再試。")
        prep['payload']['model'] = local_model
    payload = dict(prep['payload'])
    payload['stream'] = True
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    resp = urllib.request.urlopen(req, timeout=45)

    def _iter_ollama():
        with resp:
            for raw_line in resp:
                line = raw_line.decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                try:
                    chunk_obj = json.loads(line)
                except Exception:
                    continue
                tok = (chunk_obj.get('message') or {}).get('content', '')
                if tok:
                    yield tok
                if chunk_obj.get('done'):
                    break

    it = iter(_iter_ollama())
    first_tok = next(it, '')
    return first_tok, it, 'local:ollama', warnings


def stream_ollama_coach_sse(handler, user_id: str, user_message: str, agent_role: str, runtime_context: dict, output_lang: str = 'zh', gender: str = 'female', history=None, agent_briefs=None, mcp_prescription=None, mcp_telemetry=None, coach_name='', qwen_voice='', semantic_intent: dict = None, headers_sent: bool = False, coach_persona: str = '', mcp_orch: dict = None, trace_id: str = '', telemetry_ctx: dict = None, force_local: bool = False):
    """Stream Cloud-first (with Quota Fallback to Local Ollama) tokens via SSE (event: meta / delta / done)."""
    def write_sse(ev: str, obj: dict):
        chunk = f"event: {ev}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode('utf-8')
        handler.wfile.write(chunk)
        handler.wfile.flush()

    if not headers_sent:
        handler.send_response(200)
        handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        handler.send_header('Cache-Control', 'no-cache, no-store')
        handler.send_header('Access-Control-Allow-Origin', '*')
        handler.send_header('X-Accel-Buffering', 'no')
        handler.end_headers()

    diag_hold = (mcp_orch or {}).get('diagnosticHold') if isinstance(mcp_orch, dict) else None
    if isinstance(diag_hold, dict):
        eff_lang = maybe_auto_cantonese(user_message, output_lang)
        lang_key, _, eff_coach_name, eff_qwen_voice, _ = resolve_coach_persona(eff_lang, gender, coach_persona=coach_persona)
        q_key = 'question_en' if lang_key == 'en' else ('question_yue' if lang_key == 'yue' else 'question_zh')
        reply = diag_hold.get(q_key) or diag_hold.get('question_zh') or '先別急著改課表——請問你現在哪裡不舒服或疲勞原因為何？'
        t_first = now_ms()
        t_done = now_ms()
        tele_saved = None
        if isinstance(telemetry_ctx, dict):
            tele_saved = save_telemetry_log({
                **telemetry_ctx,
                'trace_id': trace_id,
                't_first_response': t_first,
                't_e2e_complete': t_done,
                'language_mode': lang_key,
                'coach_persona': eff_coach_name,
            })
        deg_w = _dedupe_warnings((mcp_orch or {}).get('degradationWarnings') or [])
        write_sse('meta', {
            'traceId': trace_id,
            'coachName': eff_coach_name,
            'qwenVoice': eff_qwen_voice,
            'outputLang': lang_key,
            'semanticIntent': semantic_intent,
            'diagnosticHold': diag_hold,
            'mcpTelemetry': mcp_telemetry,
            'degradationWarnings': deg_w,
            'telemetryTimestamps': tele_saved,
        })
        write_sse('delta', {'token': reply})
        append_conversation_log(user_id, 'assistant', reply, agent=eff_coach_name, route=str((semantic_intent or {}).get('intent') or ''))
        write_sse('done', {
            'traceId': trace_id,
            'reply': reply,
            'coachName': eff_coach_name,
            'qwenVoice': eff_qwen_voice,
            'outputLang': lang_key,
            'semanticIntent': semantic_intent,
            'diagnosticHold': diag_hold,
            'mcpTelemetry': mcp_telemetry,
            'degradationWarnings': deg_w,
            'telemetryTimestamps': tele_saved,
        })
        return

    try:
        prep = prepare_coach_ollama_request(
            user_id, user_message, agent_role, runtime_context,
            output_lang=output_lang, gender=gender, history=history,
            agent_briefs=agent_briefs, mcp_prescription=mcp_prescription,
            semantic_intent=semantic_intent, coach_persona=coach_persona, mcp_orch=mcp_orch
        )
    except Exception as prep_err:
        write_sse('error', {'error': str(prep_err)})
        return

    coach_name = prep.get('coach_name') or coach_name
    qwen_voice = prep.get('qwen_voice') or qwen_voice
    rag_titles = [h['title'] for h in prep['rag_hits']]
    rag_uris = [h.get('uri', '') for h in prep['rag_hits'] if h.get('uri')]

    full_raw = []
    in_think = False
    t_first_response = None
    _begin_live_chat()
    t_stream0 = time.perf_counter()
    stream_usage = {'input_tokens': 0, 'output_tokens': 0, 'model': get_gemini_chat_model()}
    usage_guard = check_user_monthly_soft_cap(user_id)
    llm_backend = 'local:ollama'
    deg_warnings = _dedupe_warnings(prep.get('rag_warnings') or [])
    try:
        first_tok, rest_iter, llm_backend, stream_warnings = _open_coach_token_stream(prep, force_local=force_local, usage_out=stream_usage)
        deg_warnings = _dedupe_warnings(stream_warnings)
        write_sse('meta', {
            'traceId': trace_id,
            'coachName': coach_name,
            'qwenVoice': qwen_voice,
            'outputLang': prep['lang_key'],
            'llmBackend': llm_backend,
            'textOnlyMode': bool(usage_guard.get('textOnlyMode')),
            'usageGuard': usage_guard,
            'semanticIntent': semantic_intent,
            'mcpTelemetry': mcp_telemetry,
            'mcpPrescription': mcp_prescription,
            'jointFallback': (mcp_orch or {}).get('jointFallback'),
            'workoutUpdate': (mcp_orch or {}).get('workoutUpdate'),
            'mealLogged': (mcp_orch or {}).get('mealLogged'),
            'nutritionStatus': (mcp_orch or {}).get('nutritionStatus'),
            'degradationWarnings': deg_warnings,
            'collaborationMeta': {
                'ragTitles': rag_titles,
                'ragUris': rag_uris,
                'degradationWarnings': deg_warnings,
                'llmBackend': llm_backend,
                'effectiveLang': prep['lang_key'],
                'briefsCount': prep['briefs_count'],
                'mcpTelemetry': mcp_telemetry
            }
        })

        def _emit_tok(tok: str):
            nonlocal in_think, t_first_response
            if not tok:
                return
            full_raw.append(tok)
            if '<think>' in tok:
                in_think = True
            if not in_think:
                clean_tok = tok.replace('**', '').replace('`', '')
                if prep['lang_key'] in ('zh', 'yue') and _opencc_tw is not None:
                    clean_tok = _opencc_tw.convert(clean_tok)
                if clean_tok:
                    if t_first_response is None:
                        t_first_response = now_ms()
                    write_sse('delta', {'token': clean_tok})
            if '</think>' in tok:
                in_think = False

        _emit_tok(first_tok)
        for tok in rest_iter:
            _emit_tok(tok)
    except Exception as stream_err:
        if llm_backend.startswith('cloud:') and _is_quota_error(stream_err):
            _mark_provider_cooldown(llm_backend.split(':', 1)[1], 300, str(stream_err))
        if not full_raw:
            write_sse('error', {'error': str(stream_err)})
            return
    finally:
        _end_live_chat()

    final_reply = sanitize_coach_reply(''.join(full_raw), prep['lang_key'])
    stream_elapsed_ms = (time.perf_counter() - t_stream0) * 1000.0
    in_tok_est = int(stream_usage.get('input_tokens') or max(1, sum(len(str(m.get('content', ''))) for m in prep['payload']['messages']) // 2))
    out_tok_est = int(stream_usage.get('output_tokens') or max(1, len(final_reply) // 2))
    log_api_usage(user_id, 'coach_stream', stream_usage.get('model') or llm_backend, in_tok_est, out_tok_est, stream_elapsed_ms)

    # Auto-learn safe standard log commands into user_utterance_cache so future repeats hit Fast-Track (0 LLM)
    dec_sig = (semantic_intent or {}).get('decisionSignals') if isinstance(semantic_intent, dict) else {}
    can_cache = bool(
        not has_safety_risk_keyword(user_message)
        and not (isinstance(dec_sig, dict) and dec_sig.get('has_joint_pain'))
        and (not dec_sig or dec_sig.get('cacheable_command', True))
        and not (mcp_orch or {}).get('jointFallback')
        and not (mcp_orch or {}).get('diagnosticHold')
    )
    if can_cache and isinstance(mcp_orch, dict):
        wu = mcp_orch.get('workoutUpdate')
        ml = mcp_orch.get('mealLogged')
        if isinstance(wu, dict) and wu.get('success') and wu.get('exerciseId'):
            upsert_user_utterance_cache(user_id, user_message, 'log_workout', 'mcp_update_workout_plan', {
                'exerciseId': wu.get('exerciseId'),
                'weightKg': wu.get('weightKg'),
                'sets': wu.get('sets'),
                'repsMin': wu.get('repsMin', 8),
                'repsMax': wu.get('repsMax', 12),
                'routineName': wu.get('routineName', '快軌訓練紀錄'),
                'status': 'active',
            })
        elif isinstance(ml, dict) and ml.get('success') and ml.get('mealName'):
            upsert_user_utterance_cache(user_id, user_message, 'log_food', 'mcp_log_meal', {
                'mealName': ml.get('mealName'),
                'calories': ml.get('calories'),
                'protein': ml.get('protein'),
                'carbs': ml.get('carbs', 0),
                'fat': ml.get('fat', 0),
            })

    if final_reply:
        append_conversation_log(user_id, 'assistant', final_reply, agent=coach_name, route=str((semantic_intent or {}).get('intent') or ''))
    t_done = now_ms()
    if t_first_response is None:
        t_first_response = t_done
    tele_saved = None
    if isinstance(telemetry_ctx, dict):
        tele_saved = save_telemetry_log({
            **telemetry_ctx,
            'trace_id': trace_id,
            't_first_response': t_first_response,
            't_e2e_complete': t_done,
            'language_mode': prep['lang_key'],
            'coach_persona': coach_name,
        })

    write_sse('done', {
        'traceId': trace_id,
        'reply': final_reply,
        'coachName': coach_name,
        'qwenVoice': qwen_voice,
        'outputLang': prep['lang_key'],
        'llmBackend': llm_backend,
        'textOnlyMode': bool(usage_guard.get('textOnlyMode')),
        'usageGuard': usage_guard,
        'semanticIntent': semantic_intent,
        'ragTitles': rag_titles,
        'ragUris': rag_uris,
        'degradationWarnings': deg_warnings,
        'mcpTelemetry': mcp_telemetry,
        'mcpPrescription': mcp_prescription,
        'jointFallback': (mcp_orch or {}).get('jointFallback'),
        'workoutUpdate': (mcp_orch or {}).get('workoutUpdate'),
        'mealLogged': (mcp_orch or {}).get('mealLogged'),
        'nutritionStatus': (mcp_orch or {}).get('nutritionStatus'),
        'telemetryTimestamps': tele_saved,
    })


_whisper_model = None
_whisper_lock = threading.Lock()
_sensevoice_rec = None
_sensevoice_lock = threading.Lock()

_S2T_CHAR_MAP = str.maketrans({
    '这': '這', '个': '個', '吗': '嗎', '减': '減', '饭': '飯', '卧': '臥',
    '举': '舉', '钟': '鐘', '头': '頭', '轻': '輕', '动': '動', '换': '換',
    '组': '組', '练': '練', '块': '塊', '鸡': '雞', '热': '熱', '边': '邊',
    '几': '幾', '时': '時', '点': '點', '样': '樣', '说': '說', '听': '聽',
    '讲': '講', '给': '給', '帮': '幫', '问': '問', '对': '對', '错': '錯',
    '过': '過', '来': '來', '现': '現', '还': '還', '没': '沒', '为': '為',
    '觉': '覺', '两': '兩', '万': '萬', '体': '體', '标': '標', '准': '準',
    '备': '備', '划': '劃', '杠': '槓', '铃': '鈴', '压': '壓', '机': '機',
    '飞': '飛', '鸟': '鳥', '药': '藥', '汤': '湯', '面': '麵', '麦': '麥',
    '劳': '勞', '乐': '樂', '烧': '燒', '腊': '臘', '猪': '豬', '鱼': '魚',
    '虾': '蝦', '饿': '餓', '酸': '痠', '饱': '飽', '够': '夠', '净': '淨',
    '系': '係', '张': '張', '张': '張', '实': '實', '关': '關', '节': '節',
    '腕': '腕', '腰': '腰', '背': '背', '胸': '胸', '腿': '腿', '肩': '肩'
})


def get_sensevoice_recognizer():
    global _sensevoice_rec
    if sherpa_onnx is None or hf_hub_download is None:
        return None
    if _sensevoice_rec is not None:
        return _sensevoice_rec
    with _sensevoice_lock:
        if _sensevoice_rec is None:
            try:
                model_path = hf_hub_download('csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17', 'model.int8.onnx')
                tokens_path = hf_hub_download('csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17', 'tokens.txt')
                _sensevoice_rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=model_path,
                    tokens=tokens_path,
                    num_threads=4,
                    use_itn=True,
                    language='auto'
                )
            except Exception as sv_err:
                print(f"[SenseVoice Init Fallback to Whisper] {sv_err}")
                return None
    return _sensevoice_rec


def get_whisper_model():
    global _whisper_model
    if openai_whisper is None:
        return None
    if _whisper_model is not None:
        return _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            _whisper_model = openai_whisper.load_model('base', device='cpu')
    return _whisper_model


def refine_voice_transcript(raw_text: str, stt_lang: str = 'zh-HK', active_exercise: str = '', use_llm: bool = False, detected_lang: str = '') -> str:
    """Repair Cantonese/Mandarin gym STT homophones and convert cleanly to Traditional/HK Cantonese without altering user intent."""
    text = str(raw_text or '').strip()
    if not text:
        return ''

    # Remove common Whisper/STT silence hallucination boilerplate
    for junk in ('字幕志願者', '字幕志愿者', '謝謝觀看', '感谢观看', '請不吝點贊', '这次的电影是', '這次的電影是', '《大陸》', 'Amara.org'):
        text = text.replace(junk, '').strip()
    if not text:
        return ''

    is_en_only = str(stt_lang or '').lower().startswith('en') and detected_lang in ('', '<|en|>', 'en')
    if not is_en_only:
        if _opencc_tw is not None:
            text = _opencc_tw.convert(text)
        else:
            text = text.translate(_S2T_CHAR_MAP)

    # Reject pure punctuation/noise transcripts (e.g. ".", "。")
    if not re.sub(r'[\s\.,!?。，！？、…]+', '', text):
        return ''

    # Cantonese & gym homophone repair rules (exact high-precision replacements)
    homophone_rules = [
        (r'減\s*[飯番翻]', '減返'),
        (r'加\s*[飯番翻]', '加返'),
        (r'(重|輕|大|細|少|多|好)\s*[番翻]', r'\1返'),
        (r'有啲\s*似痛', '有啲刺痛'),
        (r'似痛', '刺痛'),
        (r'亞(?=唔係|呀|嗎|啦|，|,|$)', '呀'),
        (r'(?:生蹲|心蹲|新蹲|申蹲|深敦|申敦|神蹲|真蹲)', '深蹲'),
        (r'(?:我推|餓推|俄推|火推|活推|或推|窩推)', '臥推'),
        (r'(?:應舉|映舉|硬具|硬居|硬拒)', '硬舉'),
        (r'(?:堅推|間推|肩追)', '肩推'),
        (r'(?:華船|滑船|畫船)', '划船'),
        (r'(?:腿推雞|退推機|腿推幾|退推雞)', '腿推機'),
        (r'(?:非鳥|飛了|飛尿)', '飛鳥'),
        (r'(?:三頭雞|山頭肌|衫頭肌)', '三頭肌'),
        (r'(?:二頭雞|已頭肌|耳頭肌)', '二頭肌'),
        (r'(?:啞鈴|亞鈴|呀鈴|雅鈴|鴨鈴)', '啞鈴'),
        (r'(?:槓鈴|降鈴|剛鈴|港鈴)', '槓鈴'),
        (r'(?:唔夠訓|五夠訓|吾夠訓|沒夠訓)', '唔夠瞓'),
        (r'(尋晚|琴晚|昨晚|噚晚|今晚)\s*訓', r'\1瞓'),
        (r'訓(?=[得咗好飽醒]|幾個|四個|五個|六個|七個|八個)', '瞓'),
        (r'(?:訓覺|訓教|順覺|瞓教)', '瞓覺'),
        (r'(做|完|食|飲|加|減|瞓|換|跳|推|蹲|練|搞|收)\s*左(?![手邊腳側])', r'\1咗'),
        (r'[五吾吳](?=[好使該知夠想得係會要])', '唔'),
        (r'(?:系唔系|系唔係|係唔系)', '係唔係'),
        (r'系咪', '係咪'),
        (r'(?:點計|典解)', '點解'),
        (r'(?:典算|電算)', '點算'),
        (r'(?:脈當勞|密當勞|麥當牢)', '麥當勞'),
        (r'(?:大賣客|大麥卡|大買客)', '大麥克'),
        (r'(?:與清|魚清|乳輕)', '乳清'),
        (r'(?:蛋百|但白)', '蛋白'),
        (r'(?:卡路裡|卡路理|卡努里|卡洛里)', '卡路里'),
        (r'((?:加|減|降|升|重|輕|推|蹲|舉|調到|改成|換成|設成|槓鈴|啞鈴|深蹲|臥推|硬舉|肩推|划船|腿推)[^，。,.]{0,8}[一二兩三四五六七八九十半\d]+)\s*(?:公升|公里)', r'\1公斤'),
        (r'呢租', '呢組'),
        (r'((?:我|好像|似乎|感覺|覺得|剛剛|剛才|不小心|有點|有啲|腳|踝|腰|背|肩|手|腕|肘|膝|頸|脖子)\s*(?:好像|有點|有啲)?\s*)(?:流|留|溜)到(了|咗|左)?', r'\1扭到\2'),
        (r'(?:流|留|溜)傷', '扭傷'),
        (r'拉\s*倒(了|咗|左)?', r'拉到\1'),
        (r'閃\s*倒(了|咗|左)?', r'閃到\1'),
    ]
    for pattern, repl in homophone_rules:
        text = re.sub(pattern, repl, text)

    text = re.sub(r'\s+', ' ', text).strip()

    # Optional safe LLM cleanup for ambiguous noisy utterances when warm chat model is loaded
    if use_llm and len(text) >= 4 and not re.search(r'^[\x00-\x7F\s.,?!0-9]+$', text):
        model_name = discover_ollama_model(PREFERRED_CHAT_MODELS)
        if model_name:
            try:
                ex_hint = f"目前訓練動作：{active_exercise}。" if active_exercise else ""
                prompt = (
                    f"你是香港廣東話健身語音聽寫校對員。{ex_hint}"
                    "只修正明顯因語音辨識造成的廣東話同音錯字（如：將「系」改「係」、「五」改「唔」、「訓」改「瞓」等），"
                    "嚴禁改變原句數字、單位或回答問題，只輸出校對後的單一繁體中文句子。\n"
                    f"原句：{text}"
                )
                payload = {
                    'model': model_name,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'stream': False,
                    'keep_alive': '30m',
                    'options': {'num_ctx': 1024, 'temperature': 0.0, 'num_predict': 80}
                }
                if 'qwen3' in model_name.lower():
                    payload['think'] = False
                req = urllib.request.Request(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST'
                )
                with urllib.request.urlopen(req, timeout=4.5) as resp:
                    cand = json.loads(resp.read().decode('utf-8')).get('message', {}).get('content', '').strip()
                cand = re.sub(r'<think>[\s\S]*?</think>', '', cand).strip().strip('「」"\'')
                if cand and abs(len(cand) - len(text)) <= max(4, int(len(text) * 0.35)) and '\n' not in cand:
                    text = cand
            except Exception:
                pass

    return text


def transcribe_wav_bytes(wav_bytes: bytes, stt_lang: str = 'cmn-Hant-TW', output_lang: str = 'zh', active_exercise: str = '') -> dict:
    """Decode WAV bytes directly in memory (zero ffmpeg dependency), transcribe via SenseVoice ONNX (or Whisper fallback)."""
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if not raw_frames or framerate <= 0:
        return {'text': '', 'rawText': '', 'empty': True, 'durationSec': 0.0}

    if sampwidth == 2:
        pcm = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)

    duration_sec = float(len(pcm)) / float(framerate)
    rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
    if duration_sec < 0.16 or rms < 0.0022:
        return {'text': '', 'rawText': '', 'empty': True, 'durationSec': round(duration_sec, 2), 'reason': 'silence'}

    if framerate != 16000:
        target_len = max(1, int(round(len(pcm) * 16000.0 / float(framerate))))
        pcm = np.interp(
            np.linspace(0, len(pcm) - 1, target_len, dtype=np.float32),
            np.arange(len(pcm), dtype=np.float32),
            pcm
        ).astype(np.float32)

    # Peak-normalize soft mobile microphones safely without amplifying extreme dead noise
    peak = float(np.max(np.abs(pcm))) if len(pcm) > 0 else 0.0
    if 0.006 < peak < 0.28:
        pcm = np.clip(pcm * (0.48 / peak), -1.0, 1.0)

    sv_rec = get_sensevoice_recognizer()
    if sv_rec is not None:
        with _sensevoice_lock:
            stream = sv_rec.create_stream()
            stream.accept_waveform(16000, pcm)
            sv_rec.decode_stream(stream)
            raw_text = str(getattr(stream.result, 'text', '') or '').strip()
            det_lang = str(getattr(stream.result, 'lang', '') or '').strip()
        refined = refine_voice_transcript(raw_text, stt_lang=stt_lang, active_exercise=active_exercise, use_llm=False, detected_lang=det_lang)
        return {
            'text': refined,
            'rawText': raw_text,
            'detectedLang': det_lang,
            'empty': not bool(refined),
            'durationSec': round(duration_sec, 2),
            'engine': 'sensevoice-onnx'
        }

    model = get_whisper_model()
    if model is None:
        raise RuntimeError("本機語音辨識引擎未就緒。")

    low_stt = str(stt_lang or '').lower()
    is_en = low_stt.startswith('en')
    whisper_lang = 'en' if is_en else ('zh' if (low_stt.startswith('zh') or low_stt.startswith('cmn') or low_stt.startswith('yue')) else None)
    ex_prompt = f"目前進行動作：{active_exercise}。" if active_exercise else ""
    if is_en:
        prompt = f"Gym fitness and nutrition voice command: squat, bench press, deadlift, leg press, RPE, add 5 kg, drop weight, rest timer, calories, protein. {ex_prompt}"
    else:
        prompt = f"以下是台灣繁體中文健身與飲食對話：{ex_prompt}昨晚睡不好、這組做完了、下一組幫我減五公斤、深蹲、臥推、硬舉、肩推、腿推機、組間休息、蛋白質、卡路里。"

    with _whisper_lock:
        result = model.transcribe(
            pcm,
            language=whisper_lang,
            fp16=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.55,
            logprob_threshold=-1.2,
            initial_prompt=prompt
        )

    segments = result.get('segments') or []
    if segments:
        kept = [str(s.get('text', '')).strip() for s in segments if float(s.get('no_speech_prob', 0.0)) <= 0.72]
        raw_text = ' '.join([k for k in kept if k]).strip()
    else:
        raw_text = str(result.get('text') or '').strip()

    refined = refine_voice_transcript(raw_text, stt_lang=stt_lang, active_exercise=active_exercise, use_llm=False)
    return {
        'text': refined,
        'rawText': raw_text,
        'empty': not bool(refined),
        'durationSec': round(duration_sec, 2),
        'engine': 'whisper'
    }


class HoldOnHTTPHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if hasattr(self, 'path'):
            if self.path == '/' or self.path.endswith('.html') or ('?' in self.path and '.html' in self.path):
                self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Expires', '0')
            elif self.path.startswith('/assets/audio/'):
                self.send_header('Cache-Control', 'public, max-age=604800')
        super().end_headers()

    def send_json(self, status_code: int, payload: dict, extra_headers: dict = None):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        origin = self.headers.get('Origin')
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Access-Control-Allow-Credentials', 'true')
        else:
            self.send_header('Access-Control-Allow-Origin', '*')
        if isinstance(extra_headers, dict):
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        origin = self.headers.get('Origin')
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Access-Control-Allow-Credentials', 'true')
        else:
            self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-User-Id, X-Admin-Token, X-Agent-Role')
        self.end_headers()

    def do_POST(self):
        try:
            content_len = int(self.headers.get('Content-Length', 0))
        except Exception:
            self.send_json(400, {'success': False, 'error': 'Invalid Content-Length'})
            return
        if content_len < 0 or content_len > 12 * 1024 * 1024:
            self.send_json(413, {'success': False, 'error': 'Request payload too large (max 12MB)'})
            return
        post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'

        ctype_hdr = str(self.headers.get('Content-Type', '')).lower()
        is_binary_audio = ('audio/' in ctype_hdr) or ('application/octet-stream' in ctype_hdr)
        json_parse_error = False
        if is_binary_audio:
            data = {}
        else:
            try:
                data = json.loads(post_body.decode('utf-8')) if post_body else {}
            except Exception:
                data = {}
                json_parse_error = True

        parsed_path = urllib.parse.urlparse(self.path).path
        if parsed_path in ('/mcp', '/api/mcp/rpc'):
            if json_parse_error:
                self.send_json(200, mcp_protocol.jsonrpc_error(None, mcp_protocol.PARSE_ERROR, 'Parse error: Invalid JSON'))
                return
            auth_uid, _, _, _ = extract_authenticated_user(self.headers)
            sess_uid = auth_uid or self.headers.get('X-User-Id') or ''
            hdr_role = self.headers.get('X-Agent-Role') or ''
            rpc_res = MCP_SERVER.handle_jsonrpc(data, auth_ctx={
                'sessionUserId': sess_uid,
                'agentRole': hdr_role,
                'headers': self.headers
            })
            if rpc_res is None:
                self.send_response(204)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                return
            self.send_json(200, rpc_res)
            return

        if not isinstance(data, dict):
            data = {}

        if self.path.startswith('/api/tts'):
            try:
                self.handle_tts(
                    str(data.get('text') or ''),
                    str(data.get('gender') or 'male').lower(),
                    str(data.get('lang') or 'zh'),
                    str(data.get('rate') or '1.0')
                )
            except Exception as e:
                self.send_json(500, {'error': f"TTS Server Error: {str(e)}"})

        elif self.path.startswith('/api/auth/register'):
            username = str(data.get('username') or '').strip().lower()
            password = str(data.get('password') or '')
            name = str(data.get('displayName') or data.get('name') or username or '測試學員').strip()[:40]
            if not username or len(username) < 2:
                self.send_json(400, {'success': False, 'error': '請輸入至少 2 個字元的登入帳號名稱'})
                return
            if not re.match(r'^[a-z0-9_.@\-]+$', username):
                self.send_json(400, {'success': False, 'error': '帳號請使用英文字母、數字、底線或 Email 格式'})
                return
            if len(password) < 4:
                self.send_json(400, {'success': False, 'error': '密碼長度至少需要 4 個字元'})
                return

            req_role = str(data.get('role') or 'user').strip().lower()
            assigned_role = 'user'
            if req_role == 'admin':
                admin_pin = str(data.get('adminPin') or '').strip()
                expected_pin = get_config_value('coach_pin', '8888')
                if not (admin_pin and hmac.compare_digest(admin_pin, expected_pin)):
                    self.send_json(403, {'success': False, 'error': '建立管理員帳號需要正確的管理者安全密碼'})
                    return
                assigned_role = 'admin'

            new_uid = str(uuid.uuid4())
            pw_hash = hash_password(password)
            onboarding_done = 1 if bool(data.get('onboardingCompleted', False)) else 0
            ts = now_iso()
            conn = get_db()
            try:
                dup = conn.execute("SELECT user_id FROM users_directory WHERE LOWER(username) = ?", (username,)).fetchone()
                if dup:
                    self.send_json(409, {'success': False, 'error': '此帳號名稱已被註冊，請直接登入或換一個名稱'})
                    return
                conn.execute("""
                    INSERT INTO users_directory (
                        user_id, username, password_hash, name, role, gender, age, weight, height,
                        goal, experience, frame_type, weekly_days, diet_style, diet_restrictions,
                        preferred_lang, preferred_voice, onboarding_completed, target_calories, target_protein,
                        routines_json, history_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, '[]', '[]', ?)
                """, (
                    new_uid, username, pw_hash, name, assigned_role,
                    str(data.get('gender') or 'male'),
                    int(data.get('age') or 25),
                    float(data.get('weight') or 70),
                    float(data.get('height') or 175),
                    str(data.get('goal') or 'muscle'),
                    str(data.get('experience') or 'intermediate'),
                    str(data.get('frameType') or 'medium'),
                    int(data.get('weeklyDays') or 4),
                    str(data.get('dietStyle') or 'eating_out'),
                    normalize_output_lang(data.get('preferredLang') or 'zh'),
                    str(data.get('preferredQwenVoice') or 'Qiao'),
                    onboarding_done,
                    2200.0,
                    140.0,
                    ts
                ))
                conn.commit()
                u_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (new_uid,)).fetchone()
            finally:
                conn.close()

            jwt_tok = issue_auth_jwt(new_uid, role=assigned_role)
            self.send_json(
                201,
                {
                    'success': True,
                    'userId': new_uid,
                    'username': username,
                    'role': assigned_role,
                    'token': jwt_tok,
                    'onboardingCompleted': bool(onboarding_done),
                    'user': _safe_user_dict(u_row),
                },
                extra_headers={'Set-Cookie': build_session_cookie_header(jwt_tok)}
            )

        elif self.path.startswith('/api/auth/login'):
            username = str(data.get('username') or '').strip().lower()
            password = str(data.get('password') or '')
            if not username or not password:
                self.send_json(400, {'success': False, 'error': '請輸入帳號與密碼'})
                return
            conn = get_db()
            try:
                u_row = conn.execute(
                    "SELECT * FROM users_directory WHERE LOWER(username) = ? OR user_id = ?",
                    (username, username)
                ).fetchone()
            finally:
                conn.close()
            if not u_row or not u_row['password_hash'] or not verify_password(password, u_row['password_hash']):
                self.send_json(401, {'success': False, 'error': '帳號或密碼錯誤'})
                return
            uid = str(u_row['user_id'])
            assigned_role = normalize_rbac_role(u_row['role'])
            jwt_tok = issue_auth_jwt(uid, role=assigned_role)
            self.send_json(
                200,
                {
                    'success': True,
                    'userId': uid,
                    'username': u_row['username'] or '',
                    'role': assigned_role,
                    'token': jwt_tok,
                    'onboardingCompleted': bool(u_row['onboarding_completed']),
                    'user': _safe_user_dict(u_row),
                },
                extra_headers={'Set-Cookie': build_session_cookie_header(jwt_tok)}
            )

        elif self.path.startswith('/api/auth/session-init'):
            # Mints a UUID-bound JWT session for first-time onboarding or passwordless local profile ONLY.
            req_uid = str(data.get('userId') or '').strip()
            conn = get_db()
            try:
                existing = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (req_uid,)).fetchone() if req_uid else None
                if existing and existing['password_hash']:
                    self.send_json(401, {'success': False, 'error': '此帳號受密碼保護，請透過 /api/auth/login 登入'})
                    return
                if existing:
                    uid = str(existing['user_id'])
                    assigned_role = 'user'
                    onboarding_done = bool(existing['onboarding_completed'])
                    u_row = existing
                else:
                    uid = str(uuid.uuid4())
                    assigned_role = 'user'
                    onboarding_done = 1 if bool(data.get('onboardingCompleted', False)) else 0
                    conn.execute("""
                        INSERT INTO users_directory (user_id, name, role, onboarding_completed, routines_json, history_json, updated_at)
                        VALUES (?, ?, 'user', ?, '[]', '[]', ?)
                    """, (uid, str(data.get('name') or '學員')[:40], onboarding_done, now_iso()))
                    conn.commit()
                    u_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (uid,)).fetchone()
            finally:
                conn.close()
            jwt_tok = issue_auth_jwt(uid, role='user')
            self.send_json(
                200,
                {
                    'success': True,
                    'userId': uid,
                    'role': 'user',
                    'token': jwt_tok,
                    'onboardingCompleted': bool(onboarding_done),
                    'user': _safe_user_dict(u_row),
                },
                extra_headers={'Set-Cookie': build_session_cookie_header(jwt_tok)}
            )

        elif self.path.startswith('/api/auth/change-password'):
            auth_uid, role, status, err = extract_authenticated_user(self.headers)
            if err or not auth_uid:
                self.send_json(status or 401, {'success': False, 'error': err or '請先登入帳號後再修改密碼'})
                return
            current_pw = str(data.get('currentPassword') or '')
            new_pw = str(data.get('newPassword') or '')
            confirm_pw = data.get('confirmPassword')
            req_username = str(data.get('username') or '').strip().lower()

            if len(new_pw) < 4:
                self.send_json(400, {'success': False, 'error': '新密碼長度至少需要 4 個字元'})
                return
            if confirm_pw is not None and str(confirm_pw) != new_pw:
                self.send_json(400, {'success': False, 'error': '兩次輸入的新密碼不一致'})
                return

            conn = get_db()
            try:
                u_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (auth_uid,)).fetchone()
                if not u_row:
                    self.send_json(404, {'success': False, 'error': '找不到目前登入的帳號資料'})
                    return

                existing_hash = str(u_row['password_hash'] or '')
                if existing_hash:
                    if not current_pw or not verify_password(current_pw, existing_hash):
                        self.send_json(401, {'success': False, 'error': '目前密碼不正確，請重新輸入'})
                        return

                final_username = str(u_row['username'] or '').strip().lower()
                if req_username and req_username != final_username:
                    if len(req_username) < 2 or not re.match(r'^[a-z0-9_.@\-]+$', req_username):
                        self.send_json(400, {'success': False, 'error': '登入帳號請使用至少 2 個字元的英文字母、數字、底線或 Email'})
                        return
                    dup = conn.execute(
                        "SELECT user_id FROM users_directory WHERE LOWER(username) = ? AND user_id != ?",
                        (req_username, auth_uid)
                    ).fetchone()
                    if dup:
                        self.send_json(409, {'success': False, 'error': '此登入帳號已被其他使用者註冊'})
                        return
                    final_username = req_username

                if not final_username:
                    self.send_json(400, {'success': False, 'error': '請同時設定你的登入帳號名稱'})
                    return

                new_hash = hash_password(new_pw)
                conn.execute(
                    "UPDATE users_directory SET username = ?, password_hash = ?, updated_at = ? WHERE user_id = ?",
                    (final_username, new_hash, now_iso(), auth_uid)
                )
                conn.commit()
                updated_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (auth_uid,)).fetchone()
            finally:
                conn.close()

            jwt_tok = issue_auth_jwt(auth_uid, role=role or 'user')
            self.send_json(
                200,
                {
                    'success': True,
                    'userId': auth_uid,
                    'username': final_username,
                    'role': role or 'user',
                    'token': jwt_tok,
                    'user': _safe_user_dict(updated_row),
                },
                extra_headers={'Set-Cookie': build_session_cookie_header(jwt_tok)}
            )

        elif self.path.startswith('/api/auth/logout'):
            self.send_json(
                200,
                {'success': True, 'loggedOut': True},
                extra_headers={'Set-Cookie': build_session_cookie_header('', max_age=0)}
            )

        elif self.path.startswith('/api/admin/auth'):
            pin = str(data.get('pin', '')).strip()
            expected_pin = get_config_value('coach_pin', '8888')
            if pin and hmac.compare_digest(pin, expected_pin):
                adm_tok = issue_admin_token('admin_console')
                self.send_json(200, {'success': True, 'role': 'admin', 'adminToken': adm_tok})
            else:
                self.send_json(401, {'success': False, 'error': '管理者安全密碼錯誤'})

        elif self.path.startswith('/api/admin/pin'):
            old_pin = str(data.get('oldPin', '')).strip()
            new_pin = str(data.get('newPin', '')).strip()
            expected_pin = get_config_value('coach_pin', '8888')
            if not hmac.compare_digest(old_pin, expected_pin):
                self.send_json(403, {'success': False, 'error': '原密碼驗證失敗'})
                return
            if len(new_pin) < 4:
                self.send_json(400, {'success': False, 'error': '新密碼至少需要 4 位'})
                return
            set_config_value('coach_pin', new_pin)
            self.send_json(200, {'success': True})

        elif self.path.startswith('/api/user/sync'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('user', {}).get('id'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            u = data.get('user', {})
            frame_type = str(u.get('frameType', 'medium') or 'medium')
            weekly_days = int(u.get('weeklyDays') or 4)
            diet_style = str(u.get('dietStyle', 'eating_out') or 'eating_out')
            restrictions = u.get('dietRestrictions') if isinstance(u.get('dietRestrictions'), list) else []
            pref_lang = normalize_output_lang(u.get('preferredLang', 'zh'))
            pref_voice = str(u.get('preferredQwenVoice', 'Qiao') or 'Qiao')
            onboarding_done = 1 if u.get('onboardingCompleted', True) else 0
            u_weight = float(u.get('weight') or 70)
            u_goal = str(u.get('goal', 'muscle'))
            target_cal = float(u.get('targetCalories')) if u.get('targetCalories') not in (None, '') else (2200.0 if u_goal == 'muscle' else 1800.0)
            target_prot = float(u.get('targetProtein')) if u.get('targetProtein') not in (None, '') else round(u_weight * (2.0 if u_goal == 'muscle' else 1.8))
            routines_payload = data.get('routines')
            history_payload = data.get('history')
            routines_str = json.dumps(routines_payload, ensure_ascii=False) if isinstance(routines_payload, list) else None
            history_str = json.dumps(history_payload, ensure_ascii=False) if isinstance(history_payload, list) else None

            conn = get_db()
            try:
                existing_u = conn.execute("SELECT role FROM users_directory WHERE user_id = ?", (target_uid,)).fetchone()
                preserved_role = existing_u['role'] if (existing_u and existing_u['role'] == 'admin') else 'user'
                conn.execute("""
                    INSERT INTO users_directory (
                        user_id, name, role, gender, age, weight, height, body_fat, goal, experience,
                        frame_type, weekly_days, diet_style, diet_restrictions, preferred_lang, preferred_voice, onboarding_completed,
                        target_calories, target_protein, routines_json, history_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, '[]'), COALESCE(?, '[]'), ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        name = excluded.name,
                        gender = excluded.gender,
                        age = excluded.age,
                        weight = excluded.weight,
                        height = excluded.height,
                        body_fat = excluded.body_fat,
                        goal = excluded.goal,
                        experience = excluded.experience,
                        frame_type = excluded.frame_type,
                        weekly_days = excluded.weekly_days,
                        diet_style = excluded.diet_style,
                        diet_restrictions = excluded.diet_restrictions,
                        preferred_lang = excluded.preferred_lang,
                        preferred_voice = excluded.preferred_voice,
                        onboarding_completed = excluded.onboarding_completed,
                        target_calories = excluded.target_calories,
                        target_protein = excluded.target_protein,
                        routines_json = COALESCE(?, users_directory.routines_json),
                        history_json = COALESCE(?, users_directory.history_json),
                        updated_at = excluded.updated_at
                """, (
                    target_uid,
                    str(u.get('name', '學員')),
                    preserved_role,
                    str(u.get('gender', 'male')),
                    int(u.get('age') or 25),
                    u_weight,
                    float(u.get('height') or 175),
                    float(u['bodyFat']) if u.get('bodyFat') not in (None, '') else None,
                    u_goal,
                    str(u.get('experience', 'intermediate')),
                    frame_type,
                    weekly_days,
                    diet_style,
                    json.dumps(restrictions, ensure_ascii=False),
                    pref_lang,
                    pref_voice,
                    onboarding_done,
                    target_cal,
                    target_prot,
                    routines_str,
                    history_str,
                    now_iso(),
                    routines_str,
                    history_str,
                ))
                conn.commit()
            finally:
                conn.close()

            # Also sync completed workout sets from history_payload into partitioned workout_logs table
            if isinstance(history_payload, list):
                for h_item in history_payload[-5:]:
                    if not isinstance(h_item, dict):
                        continue
                    h_date = str(h_item.get('date') or '')[:10] or today_iso()
                    r_name = str(h_item.get('name') or '')
                    for ex_obj in (h_item.get('exercises') or []):
                        if not isinstance(ex_obj, dict):
                            continue
                        sets_arr = ex_obj.get('sets') if isinstance(ex_obj.get('sets'), list) else []
                        top_w = max([float(s.get('weight') or 0) for s in sets_arr if isinstance(s, dict)] or [0.0])
                        upsert_workout_exercise(
                            user_id=target_uid,
                            exercise_id=str(ex_obj.get('id') or ex_obj.get('exerciseId') or 'custom'),
                            exercise_name=str(ex_obj.get('name') or '訓練動作'),
                            weight_kg=top_w,
                            sets=max(1, len(sets_arr)),
                            routine_name=r_name,
                            status='completed' if any(isinstance(s, dict) and s.get('completed') for s in sets_arr) else 'active',
                            date_str=h_date,
                            sets_list=sets_arr,
                        )

            joint_limits = u.get('jointLimits') if isinstance(u.get('jointLimits'), list) else []
            for jl in joint_limits:
                jl_s = str(jl).strip().lower()
                if jl_s == 'wrist':
                    upsert_user_memory(target_uid, 'injury_history', 'wrist_pain', 'Onboarding 建檔：手腕關節敏感／較幼，推胸與肩推優先使用穩定器械並配戴護腕', 'onboarding')
                elif jl_s == 'shoulder':
                    upsert_user_memory(target_uid, 'injury_history', 'shoulder_pain', 'Onboarding 建檔：肩關節曾有不適，推舉與臥推注意熱身與角度', 'onboarding')
                elif jl_s == 'knee':
                    upsert_user_memory(target_uid, 'injury_history', 'knee_pain', 'Onboarding 建檔：膝關節限制，下肢優先使用腿推機或控制蹲深', 'onboarding')
                elif jl_s in ('lower_back', 'waist'):
                    upsert_user_memory(target_uid, 'injury_history', 'lower_back', 'Onboarding 建檔：下背／腰部限制，避免大重量軸向壓迫', 'onboarding')

            goal_str = '減脂控熱量期' if u.get('goal') == 'fatloss' else ('健康維持體態期' if u.get('goal') == 'fitness' else '增肌高蛋白期')
            upsert_user_memory(target_uid, 'goal', 'primary_goal', f"個人目標設定：{goal_str}（體重 {u.get('weight', 70)}kg）", 'onboarding')

            # Sync Onboarding Frame, Training Frequency, Diet Habits, Allergies & Preferred Coach Voice
            if u.get('frameType') is not None:
                if frame_type == 'small':
                    upsert_user_memory(
                        target_uid, 'injury_history', 'small_frame',
                        '骨架偏細／手腕較細，推類動作建議配戴護腕（橫跨腕關節）並將槓壓在掌根上方保持手腕直立',
                        'onboarding'
                    )
                else:
                    frame_desc = '偏壯寬厚骨架' if frame_type == 'large' else '標準均衡骨架'
                    upsert_user_memory(target_uid, 'routine_habit', 'body_frame', f'體態骨架特徵：{frame_desc}（身高 {u.get("height", 175)}cm）', 'onboarding')

            if u.get('weeklyDays') is not None or u.get('experience') is not None:
                exp_map = {'beginner': '零基礎', 'novice': '初學者（未滿1年）', 'intermediate': '規律訓練（1–3年）', 'advanced': '進階（3年以上）'}
                exp_lbl = exp_map.get(str(u.get('experience', 'intermediate')), '規律訓練')
                upsert_user_memory(target_uid, 'routine_habit', 'training_schedule', f'每週固定訓練 {weekly_days} 天，訓練資歷：{exp_lbl}', 'onboarding')

            if u.get('dietStyle') is not None:
                style_desc = '平時以外食／超商搭配為主，需提供外食高蛋白與熱量補救選項' if diet_style == 'eating_out' else '平時以自煮備餐為主，方便精準控制蛋白質與碳水比例'
                upsert_user_memory(target_uid, 'diet_preference', 'diet_style', style_desc, 'onboarding')

            restriction_map = {
                'no_beef': ('no_beef', '飲食忌口：不吃牛肉，蛋白質優先推薦雞胸、水煮蛋或植物蛋白'),
                'seafood': ('seafood', '對海鮮過敏，必須完全避開魚蝦貝類食材'),
                'dairy': ('dairy', '乳糖不耐／避免乳製品，建議改用分離乳清、豆漿或肉蛋蛋白'),
                'vegetarian': ('vegetarian', '素食偏好，需以豆腐、毛豆、無糖豆漿與植物性蛋白補足每日需求'),
                'no_spicy': ('no_spicy', '飲食清淡／不吃辣，外食推薦以清蒸、水煮或去辣烹調為主')
            }
            for rk in restrictions:
                if rk in restriction_map:
                    mkey, mtxt = restriction_map[rk]
                    upsert_user_memory(target_uid, 'allergy_restriction', mkey, mtxt, 'onboarding')

            if u.get('preferredLang') is not None or u.get('preferredQwenVoice') is not None:
                lang_name = {'yue': '廣東話', 'en': '英文', 'zh': '普通話'}.get(pref_lang, '普通話')
                _, _, coach_disp, _, _ = resolve_coach_persona(pref_lang, u.get('preferredVoiceGender', 'female'))
                upsert_user_memory(target_uid, 'routine_habit', 'preferred_coach_voice', f'偏好教練語言：{lang_name}（教練 {coach_disp}）', 'onboarding')

            self.send_json(200, {'success': True, 'userId': target_uid})

        elif self.path.startswith('/api/snapshot/sync'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            date_str = str(data.get('dateStr', '')).strip()
            if not date_str:
                self.send_json(400, {'success': False, 'error': 'Missing dateStr'})
                return
            conn = get_db()
            try:
                conn.execute("""
                    INSERT INTO user_snapshots (user_id, date_str, workout_summary, nutrition_summary, recovery_summary, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, date_str) DO UPDATE SET
                        workout_summary = excluded.workout_summary,
                        nutrition_summary = excluded.nutrition_summary,
                        recovery_summary = excluded.recovery_summary,
                        updated_at = excluded.updated_at
                """, (
                    target_uid,
                    date_str,
                    str(data.get('workoutSummary', '')),
                    str(data.get('nutritionSummary', '')),
                    str(data.get('recoverySummary', '')),
                    now_iso()
                ))
                conn.commit()
            finally:
                conn.close()
            self.send_json(200, {'success': True, 'userId': target_uid, 'dateStr': date_str})

        elif self.path.startswith('/api/memory/extract'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            text = str(data.get('text', '')).strip()
            event_type = str(data.get('eventType', 'chat')).strip()
            meal_info = data.get('mealInfo')
            workout_info = data.get('workoutInfo')
            role = str(data.get('role', 'user')).strip()
            agent = str(data.get('agent', '')).strip()
            route = str(data.get('route', '')).strip()

            if text and event_type == 'chat':
                append_conversation_log(target_uid, role, text, agent, route)

            # Extract memories ONLY from user-originated messages or explicit user logs (never assistant replies)
            if role == 'user' or event_type in ('meal', 'workout', 'recovery', 'profile'):
                extract_deterministic_memories(target_uid, text, event_type=event_type, meal_info=meal_info, workout_info=workout_info)
                if event_type == 'chat' and len(text) >= 5:
                    threading.Thread(target=background_ollama_memory_extract, args=(target_uid, text), daemon=True).start()

            self.send_json(200, {'success': True, 'userId': target_uid})

        elif self.path.startswith('/api/vision/analyze-meal'):
            try:
                raw_image = str(data.get('image', '')).strip()
                mime_type = str(data.get('mimeType', 'image/jpeg')).strip()
                goal = str(data.get('goal', 'muscle')).strip()
                output_lang = normalize_output_lang(data.get('outputLang', 'zh'))

                if not raw_image:
                    self.send_json(400, {'success': False, 'error': '未收到餐點圖片資料'})
                    return

                if ',' in raw_image and raw_image.startswith('data:'):
                    header, b64_data = raw_image.split(',', 1)
                    if 'image/' in header and ';' in header:
                        mime_type = header.split(':', 1)[1].split(';', 1)[0]
                else:
                    b64_data = raw_image

                try:
                    out = analyze_meal_with_ollama(b64_data, goal=goal, output_lang=output_lang)
                    out.pop('model', None)
                    self.send_json(200, {'success': True, **out})
                    return
                except Exception as ollama_err:
                    print(f"[Vision Primary Error] {ollama_err}")
                    env_gem_key = get_gemini_api_key()
                    if env_gem_key and not _is_provider_cooling_down('gemini'):
                        ok_vis, reason_vis = CLOUD_QUOTA_GUARD.try_acquire('gemini', 'vision')
                        if ok_vis:
                            try:
                                out = analyze_meal_with_gemini(b64_data, mime_type, env_gem_key, goal=goal, output_lang=output_lang)
                                out.pop('model', None)
                                self.send_json(200, {'success': True, **out})
                                return
                            except urllib.error.HTTPError as ghe:
                                CLOUD_QUOTA_GUARD.release_on_failure('gemini', 'vision')
                                err_b = ''
                                try:
                                    err_b = ghe.read().decode('utf-8', errors='ignore')[:200]
                                except Exception:
                                    pass
                                if _is_quota_error(ghe, err_b):
                                    _mark_provider_cooldown('gemini', 300, f"vision HTTP {ghe.code}")
                                print(f"[Vision Fallback HTTPError] {ghe.code}: {err_b}")
                                self.send_json(502, {'success': False, 'error': '餐點影像辨識暫時無法連線，請稍後重試或手動輸入。'})
                                return
                            except Exception as gem_err:
                                CLOUD_QUOTA_GUARD.release_on_failure('gemini', 'vision')
                                if _is_quota_error(gem_err):
                                    _mark_provider_cooldown('gemini', 300, str(gem_err))
                                print(f"[Vision Fallback Error] {gem_err}")
                                self.send_json(502, {'success': False, 'error': '餐點影像辨識暫時無法連線，請稍後重試或手動輸入。'})
                                return
                        else:
                            print(f"[Vision Quota Guard] {reason_vis}")
                    self.send_json(503, {'success': False, 'error': '餐點影像辨識服務目前忙碌中，請稍後重試或手動輸入。'})
            except Exception as e:
                print(f"[Vision Server Error] {e}")
                self.send_json(500, {'success': False, 'error': '餐點影像處理發生錯誤，請重新拍攝或手動輸入。'})

        elif self.path.startswith('/api/nutrition/estimate'):
            try:
                meal_name = str(data.get('mealName', '')).strip()
                if not meal_name:
                    self.send_json(400, {'success': False, 'error': '請先輸入餐點名稱'})
                    return
                est = estimate_nutrition_from_text(meal_name)
                self.send_json(200, {'success': True, **est})
            except Exception as e:
                print(f"[Nutrition Estimate Error] {e}")
                self.send_json(503, {'success': False, 'error': '暫時無法估算，請直接手動填寫數字。'})

        elif self.path.startswith('/api/coach/route'):
            try:
                t_in = now_ms()
                trace_id = str(data.get('traceId') or f"tr_{uuid.uuid4().hex[:12]}")
                msg = str(data.get('message', '')).strip()
                if not msg:
                    self.send_json(400, {'success': False, 'error': 'Empty message'})
                    return
                auth_uid, _, _, _ = extract_authenticated_user(self.headers)
                if auth_uid:
                    history = fetch_stateless_recent_turns(auth_uid, max_turns=4)
                else:
                    history = data.get('history', [])
                context = data.get('context', {}) or {}
                routed = classify_semantic_intent(msg, history=history, runtime_context=context)
                if routed.get('intent') == 'GENERAL_CHAT' and mcp_protocol.extract_joint_and_pain(msg)[0]:
                    routed = intent_to_agent_routing({'intent': 'MODIFY_ACTIVE_WORKOUT', 'confidence': 0.92, 'requires_prescription': True})
                t_jev = now_ms()
                self.send_json(200, {
                    'success': True,
                    'traceId': trace_id,
                    't_input_received': t_in,
                    't_jev_done': t_jev,
                    'intent_latency_ms': max(0.0, round(float(t_jev - t_in), 2)),
                    **routed
                })
            except Exception as e:
                self.send_json(500, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/coach/chat/stream'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            sse_headers_sent = False
            try:
                t_input_received = int(data.get('tInputReceived')) if data.get('tInputReceived') is not None else now_ms()
                trace_id = str(data.get('traceId') or f"tr_{uuid.uuid4().hex[:12]}")
                msg = str(data.get('message', '')).strip()
                if not msg:
                    self.send_json(400, {'success': False, 'error': 'Empty message'})
                    return
                # Stateless Request-Scoped Context: strictly load ONLY target_uid's recent 3–5 non-welcome turns from DB
                stateless_history = fetch_stateless_recent_turns(target_uid, max_turns=4)
                history = stateless_history if (stateless_history or not bool(data.get('allowSyntheticHistory'))) else data.get('history', [])
                extract_deterministic_memories(target_uid, msg, event_type='chat')
                agent_briefs = data.get('agentBriefs', [])
                mcp_prescription = data.get('mcpPrescription')
                agent_role = str(data.get('agentRole', 'SUPERVISOR_AGENT')).strip()
                append_conversation_log(target_uid, 'user', msg, agent=agent_role)
                context = data.get('context', {}) or {}
                coach_persona_req = str(data.get('coachPersona') or data.get('coachName') or '').strip()
                output_lang = maybe_auto_cantonese(msg, data.get('outputLang', 'zh'))
                gender = 'female' if str(data.get('gender', 'female')).lower() == 'female' else 'male'
                lang_key, _, coach_name, qwen_voice, _ = resolve_coach_persona(output_lang, gender, coach_persona=coach_persona_req)

                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.send_header('Cache-Control', 'no-cache, no-store')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('X-Accel-Buffering', 'no')
                self.end_headers()
                sse_headers_sent = True

                def _write_stream_ev(ev_name: str, ev_obj: dict):
                    chunk = f"event: {ev_name}\ndata: {json.dumps(ev_obj, ensure_ascii=False)}\n\n".encode('utf-8')
                    self.wfile.write(chunk)
                    self.wfile.flush()

                _write_stream_ev('status', {
                    'traceId': trace_id,
                    'state': 'SINGLE_THINKING',
                    'text': 'Understanding command...' if lang_key == 'en' else '理解指令中...'
                })

                sem_in = data.get('semanticIntent')
                if isinstance(sem_in, dict) and sem_in.get('intent'):
                    semantic_intent = intent_to_agent_routing(sem_in)
                    t_jev_done = int(data.get('tJevDone')) if data.get('tJevDone') is not None else now_ms()
                else:
                    semantic_intent = classify_semantic_intent(msg, history=history, runtime_context=context, user_id=target_uid)
                    t_jev_done = now_ms()

                dec_pain = bool(((semantic_intent.get('decisionSignals') or {}).get('has_joint_pain')))
                has_joint_cue = bool(mcp_protocol.extract_joint_and_pain(msg)[0]) or has_safety_risk_keyword(msg) or dec_pain
                if semantic_intent.get('intent') == 'GENERAL_CHAT' and has_joint_cue:
                    semantic_intent = intent_to_agent_routing({'intent': 'MODIFY_ACTIVE_WORKOUT', 'confidence': 0.92, 'requires_prescription': True})

                mcp_orch = None
                diag_pre = mcp_protocol.check_diagnostic_ambiguity(msg, in_workout=bool((context.get('workout') or {}).get('inWorkout')))
                if semantic_intent.get('intent') != 'GENERAL_CHAT' or diag_pre or has_joint_cue:
                    try:
                        mcp_orch = asyncio.run(
                            mcp_protocol.orchestrate_with_mcp_async(
                                MCP_SERVER,
                                user_id=target_uid,
                                user_message=msg,
                                agent_role=agent_role,
                                runtime_context=context,
                                headers=self.headers,
                                semantic_intent=semantic_intent,
                                output_lang=lang_key,
                                on_progress=lambda prog: _write_stream_ev('multi_ai_sync', prog)
                            )
                        )
                    except Exception as mcp_err:
                        print(f"[MCP Stream Orchestration Warning] {mcp_err}")
                t_mcp_done = now_ms()

                effective_briefs = agent_briefs if (isinstance(agent_briefs, list) and len(agent_briefs) > 0) else (
                    (mcp_orch or {}).get('briefs', [])
                )
                req_rx = bool(semantic_intent.get('requires_prescription')) and semantic_intent.get('intent') in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT')
                effective_prescription = (
                    (mcp_prescription if isinstance(mcp_prescription, dict) and mcp_prescription else (mcp_orch or {}).get('mcpPrescription'))
                    if (req_rx and not (mcp_orch or {}).get('diagnosticHold')) else None
                )
                mcp_telemetry = (mcp_orch or {}).get('telemetry')

                telemetry_ctx = {
                    'trace_id': trace_id,
                    'user_id': target_uid,
                    'source': str(data.get('source') or 'chat_stream'),
                    'input_text': msg,
                    't_input_received': t_input_received,
                    't_jev_done': t_jev_done,
                    't_mcp_done': t_mcp_done,
                    'detected_intent': semantic_intent.get('intent', ''),
                    'triggered_agents': (mcp_orch or {}).get('triggeredAgents', semantic_intent.get('involvedAgents', [])),
                    'system2_intervened': bool((mcp_orch or {}).get('system2Intervened', False)),
                    'mcp_tools_called': (mcp_orch or {}).get('mcpToolsCalled', []),
                    'mcp_write_success': (mcp_orch or {}).get('mcpWriteSuccess'),
                    'language_mode': lang_key,
                    'coach_persona': coach_name,
                    'status': 'ok',
                }

                stream_ollama_coach_sse(
                    self, target_uid, msg, agent_role, context,
                    output_lang=lang_key, gender=gender, history=history,
                    agent_briefs=effective_briefs, mcp_prescription=effective_prescription,
                    mcp_telemetry=mcp_telemetry, coach_name=coach_name, qwen_voice=qwen_voice,
                    semantic_intent=semantic_intent, headers_sent=True,
                    coach_persona=coach_persona_req, mcp_orch=mcp_orch,
                    trace_id=trace_id, telemetry_ctx=telemetry_ctx,
                    force_local=bool(data.get('forceLocal'))
                )
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                return
            except Exception as e:
                if sse_headers_sent:
                    try:
                        chunk = f"event: error\ndata: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n".encode('utf-8')
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except Exception:
                        pass
                else:
                    try:
                        self.send_json(503, {'success': False, 'error': str(e)})
                    except Exception:
                        pass

        elif self.path.startswith('/api/coach/chat'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            try:
                t_input_received = int(data.get('tInputReceived')) if data.get('tInputReceived') is not None else now_ms()
                trace_id = str(data.get('traceId') or f"tr_{uuid.uuid4().hex[:12]}")
                msg = str(data.get('message', '')).strip()
                if not msg:
                    self.send_json(400, {'success': False, 'error': 'Empty message'})
                    return
                # Stateless Request-Scoped Context: strictly load ONLY target_uid's recent 3–5 non-welcome turns from DB
                stateless_history = fetch_stateless_recent_turns(target_uid, max_turns=4)
                history = stateless_history if (stateless_history or not bool(data.get('allowSyntheticHistory'))) else data.get('history', [])
                extract_deterministic_memories(target_uid, msg, event_type='chat')
                agent_briefs = data.get('agentBriefs', [])
                mcp_prescription = data.get('mcpPrescription')
                agent_role = str(data.get('agentRole', 'SUPERVISOR_AGENT')).strip()
                append_conversation_log(target_uid, 'user', msg, agent=agent_role)
                context = data.get('context', {}) or {}
                coach_persona_req = str(data.get('coachPersona') or data.get('coachName') or '').strip()
                output_lang = maybe_auto_cantonese(msg, data.get('outputLang', 'zh'))
                gender = 'female' if str(data.get('gender', 'female')).lower() == 'female' else 'male'
                lang_key, _, coach_name, qwen_voice, _ = resolve_coach_persona(output_lang, gender, coach_persona=coach_persona_req)

                sem_in = data.get('semanticIntent')
                if isinstance(sem_in, dict) and sem_in.get('intent'):
                    semantic_intent = intent_to_agent_routing(sem_in)
                    t_jev_done = int(data.get('tJevDone')) if data.get('tJevDone') is not None else now_ms()
                else:
                    semantic_intent = classify_semantic_intent(msg, history=history, runtime_context=context, user_id=target_uid)
                    t_jev_done = now_ms()

                dec_pain = bool(((semantic_intent.get('decisionSignals') or {}).get('has_joint_pain')))
                has_joint_cue = bool(mcp_protocol.extract_joint_and_pain(msg)[0]) or has_safety_risk_keyword(msg) or dec_pain
                if semantic_intent.get('intent') == 'GENERAL_CHAT' and has_joint_cue:
                    semantic_intent = intent_to_agent_routing({'intent': 'MODIFY_ACTIVE_WORKOUT', 'confidence': 0.92, 'requires_prescription': True})

                # Concurrent AsyncMCPClient pre-orchestration (runs for non-GENERAL_CHAT or diagnostic/joint/compound cues)
                mcp_orch = None
                diag_pre = mcp_protocol.check_diagnostic_ambiguity(msg, in_workout=bool((context.get('workout') or {}).get('inWorkout')))
                if semantic_intent.get('intent') != 'GENERAL_CHAT' or diag_pre or has_joint_cue:
                    try:
                        mcp_orch = asyncio.run(
                            mcp_protocol.orchestrate_with_mcp_async(
                                MCP_SERVER,
                                user_id=target_uid,
                                user_message=msg,
                                agent_role=agent_role,
                                runtime_context=context,
                                headers=self.headers,
                                semantic_intent=semantic_intent,
                                output_lang=lang_key
                            )
                        )
                    except Exception as mcp_err:
                        print(f"[MCP Async Orchestration Warning] {mcp_err}")
                t_mcp_done = now_ms()

                effective_briefs = agent_briefs if (isinstance(agent_briefs, list) and len(agent_briefs) > 0) else (
                    (mcp_orch or {}).get('briefs', [])
                )
                req_rx = bool(semantic_intent.get('requires_prescription')) and semantic_intent.get('intent') in ('CREATE_WORKOUT', 'MODIFY_ACTIVE_WORKOUT')
                effective_prescription = (
                    (mcp_prescription if isinstance(mcp_prescription, dict) and mcp_prescription else (mcp_orch or {}).get('mcpPrescription'))
                    if (req_rx and not (mcp_orch or {}).get('diagnosticHold')) else None
                )
                mcp_telemetry = (mcp_orch or {}).get('telemetry')

                # Unified Flash-Lite pipeline (legacy Omni chat branch removed)
                usage_guard = check_user_monthly_soft_cap(target_uid)
                out = chat_with_ollama_coach(
                    target_uid, msg, agent_role, context,
                    output_lang=lang_key, gender=gender, history=history,
                    agent_briefs=effective_briefs, mcp_prescription=effective_prescription,
                    semantic_intent=semantic_intent, coach_persona=coach_persona_req, mcp_orch=mcp_orch,
                    force_local=bool(data.get('forceLocal'))
                )
                out.pop('model', None)
                t_first = out.pop('tFirstResponse', None) or now_ms()
                eff_coach = out.get('coachName') or coach_name
                eff_lang = out.get('outputLang') or lang_key
                if out.get('reply'):
                    append_conversation_log(target_uid, 'assistant', out['reply'], agent=eff_coach, route=semantic_intent.get('intent', ''))
                tele_saved = save_telemetry_log({
                    'trace_id': trace_id,
                    'user_id': target_uid,
                    'source': str(data.get('source') or 'chat'),
                    'input_text': msg,
                    't_input_received': t_input_received,
                    't_jev_done': t_jev_done,
                    't_mcp_done': t_mcp_done,
                    't_first_response': t_first,
                    't_e2e_complete': now_ms(),
                    'detected_intent': semantic_intent.get('intent', ''),
                    'triggered_agents': (mcp_orch or {}).get('triggeredAgents', semantic_intent.get('involvedAgents', [])),
                    'system2_intervened': bool((mcp_orch or {}).get('system2Intervened', False)),
                    'mcp_tools_called': (mcp_orch or {}).get('mcpToolsCalled', []),
                    'mcp_write_success': (mcp_orch or {}).get('mcpWriteSuccess'),
                    'language_mode': eff_lang,
                    'coach_persona': eff_coach,
                    'status': 'ok',
                })
                if mcp_telemetry:
                    out.setdefault('collaborationMeta', {})['mcpTelemetry'] = mcp_telemetry
                    out['mcpTelemetry'] = mcp_telemetry
                self.send_json(200, {
                    'success': True,
                    'traceId': trace_id,
                    'coachName': eff_coach,
                    'qwenVoice': out.get('qwenVoice') or qwen_voice,
                    'outputLang': eff_lang,
                    'textOnlyMode': bool(usage_guard.get('textOnlyMode')),
                    'usageGuard': usage_guard,
                    'semanticIntent': semantic_intent,
                    'triggeredAgents': (mcp_orch or {}).get('triggeredAgents', semantic_intent.get('involvedAgents', [])),
                    'system2Intervened': bool((mcp_orch or {}).get('system2Intervened', False)),
                    'multiAiSyncTriggered': bool((mcp_orch or {}).get('multiAiSyncTriggered', False)),
                    'mcpToolsCalled': (mcp_orch or {}).get('mcpToolsCalled', []),
                    'mcpPrescription': effective_prescription,
                    'jointFallback': (mcp_orch or {}).get('jointFallback'),
                    'workoutUpdate': (mcp_orch or {}).get('workoutUpdate'),
                    'mealLogged': (mcp_orch or {}).get('mealLogged'),
                    'nutritionStatus': (mcp_orch or {}).get('nutritionStatus'),
                    'diagnosticHold': (mcp_orch or {}).get('diagnosticHold'),
                    'telemetryTimestamps': tele_saved,
                    **out
                })
            except Exception as e:
                self.send_json(503, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/telemetry/complete'):
            try:
                trace_id = str(data.get('traceId') or data.get('trace_id') or '').strip()
                if not trace_id:
                    self.send_json(400, {'success': False, 'error': 'Missing traceId'})
                    return
                t_e2e = data.get('t_e2e_complete') if data.get('t_e2e_complete') is not None else data.get('tE2eComplete')
                t_first = data.get('t_first_response') if data.get('t_first_response') is not None else data.get('tFirstResponse')
                updated = complete_telemetry_log(trace_id, t_e2e_complete=t_e2e, t_first_response=t_first)
                if not updated:
                    self.send_json(404, {'success': False, 'error': 'Trace not found'})
                    return
                self.send_json(200, {'success': True, 'telemetry': updated})
            except Exception as e:
                self.send_json(500, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/telemetry/record'):
            try:
                sess_uid = self.headers.get('X-User-Id') or data.get('userId') or ''
                rec = dict(data)
                if sess_uid and not rec.get('user_id'):
                    rec['user_id'] = sess_uid
                saved = save_telemetry_log(rec)
                self.send_json(200, {'success': True, 'telemetry': saved})
            except Exception as e:
                self.send_json(500, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/meals/log'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            saved = insert_user_meal(
                user_id=target_uid,
                date_str=str(data.get('dateStr') or today_iso()),
                meal_name=str(data.get('mealName') or data.get('name') or '飲食餐點'),
                calories=float(data.get('calories') or 0),
                protein=float(data.get('protein') or 0),
                carbs=float(data.get('carbs') or 0),
                fat=float(data.get('fat') or 0),
            )
            summary = get_today_nutrition(target_uid, saved['dateStr'])
            self.send_json(200, {'success': True, 'meal': saved, 'summary': summary})

        elif self.path.startswith('/api/recovery/log'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            saved = upsert_user_recovery(
                user_id=target_uid,
                date_str=str(data.get('dateStr') or today_iso()),
                sleep_hours=float(data['sleepHours']) if data.get('sleepHours') is not None else None,
                sleep_quality=int(data.get('sleepQuality') or 3),
                readiness_score=float(data['readinessScore']) if data.get('readinessScore') is not None else None,
            )
            self.send_json(200, {'success': True, 'recovery': saved})

        elif self.path.startswith('/api/workouts/sync'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            ex_id = str(data.get('exerciseId') or 'bp').strip()
            ex_name = str(data.get('exerciseName') or mcp_protocol.EXERCISE_CATALOG_INFO.get(ex_id, (ex_id, '', ''))[0])
            saved = upsert_workout_exercise(
                user_id=target_uid,
                exercise_id=ex_id,
                exercise_name=ex_name,
                weight_kg=float(data.get('weightKg') or 0),
                sets=int(data.get('sets') or 3),
                reps_min=int(data.get('repsMin') or 8),
                reps_max=int(data.get('repsMax') or 12),
                routine_name=str(data.get('routineName') or ''),
                status=str(data.get('status') or 'active'),
                date_str=str(data.get('dateStr') or today_iso()),
            )
            self.send_json(200, {'success': True, 'workout': saved})

        elif self.path.startswith('/api/live/token'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'fallbackToLocalVoice': True, 'error': err})
                return
            req_model = str(data.get('model') or os.environ.get('GEMINI_LIVE_MODEL') or 'gemini-4-live').strip()
            tok_res = create_gemini_live_ephemeral_token(model=req_model, user_id=target_uid)
            http_status = 200 if tok_res.get('success') else int(tok_res.pop('status', 503))
            tok_res.pop('status', None)
            self.send_json(http_status, tok_res)

        elif self.path.startswith('/api/live/session-end'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            try:
                dur_sec = max(0.0, float(data.get('durationSec') or 0.0))
            except Exception:
                dur_sec = 0.0
            CLOUD_QUOTA_GUARD.reconcile_live_minutes(reserved_minutes=12.0, actual_minutes=dur_sec / 60.0)
            log_api_usage(target_uid, 'live_session_end', os.environ.get('GEMINI_LIVE_MODEL', 'gemini-4-live'), 0, 0, dur_sec * 1000.0)
            self.send_json(200, {'success': True, 'durationSec': dur_sec, 'quotaGuard': CLOUD_QUOTA_GUARD.get_snapshot()})

        elif self.path.startswith('/api/voice-logs/flag'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            log_id = str(data.get('logId') or data.get('log_id') or '').strip()
            note = str(data.get('note') or data.get('userNote') or '').strip()
            reason = str(data.get('reason') or 'user_flagged').strip()
            fallback_payload = data.get('record') if isinstance(data.get('record'), dict) else None
            out = flag_voice_interaction_log(target_uid, log_id, note=note, reason=reason, fallback_payload=fallback_payload)
            st = 200 if out.get('success') else int(out.pop('status', 400))
            out.pop('status', None) if not out.get('success') else None
            self.send_json(st, out)

        elif self.path.startswith('/api/voice-logs'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            saved = save_voice_interaction_log(target_uid, data)
            self.send_json(200 if saved.get('success') else 400, saved)

        elif self.path.startswith('/api/admin/voice-logs/resolve'):
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分'})
                return
            log_id = str(data.get('logId') or data.get('log_id') or '').strip()
            resolved = bool(data.get('resolved', True))
            out = set_voice_log_resolved(log_id, resolved=resolved)
            st = 200 if out.get('success') else int(out.pop('status', 400))
            self.send_json(st, out)

        elif self.path.startswith('/api/stt/stream-token'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'fallbackToLocalStt': True, 'error': err})
                return
            tok_res = create_stt_stream_token(user_id=target_uid)
            http_status = 200 if tok_res.get('success') else int(tok_res.pop('status', 503))
            tok_res.pop('status', None)
            self.send_json(http_status, tok_res)

        elif self.path.startswith('/api/coach/fast-track'):
            t0 = time.perf_counter()
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            msg = str(data.get('message', '')).strip()
            if not msg:
                self.send_json(400, {'success': False, 'error': 'Empty message'})
                return
            usage_guard = check_user_monthly_soft_cap(target_uid)
            # Layer 0: Safety keyword whitelist MUST bypass cache & fast-track strictly!
            if has_safety_risk_keyword(msg):
                self.send_json(200, {
                    'success': True,
                    'matched': False,
                    'safetyBypass': True,
                    'reason': 'safety_keyword_detected',
                    'llmCalls': 0,
                    'usageGuard': usage_guard,
                    'elapsedMs': round((time.perf_counter() - t0) * 1000.0, 2),
                })
                return

            ctx = data.get('context') if isinstance(data.get('context'), dict) else {}
            workout_ctx = ctx.get('workout') if isinstance(ctx.get('workout'), dict) else {}
            saved_routines = ctx.get('savedRoutines') if isinstance(ctx.get('savedRoutines'), list) else []

            cached = lookup_user_utterance_cache(target_uid, msg)
            cache_hit = cached is not None
            intent_type = ''
            tool_name = ''
            payload = {}

            if cached:
                intent_type = cached['intentType']
                tool_name = cached['toolName']
                payload = cached['payload']
            else:
                timer_cmd = parse_rest_timer_command(msg)
                if timer_cmd:
                    intent_type = 'start_timer'
                    tool_name = 'local_rest_timer'
                    payload = timer_cmd
                else:
                    wo_mut = mcp_protocol.parse_explicit_workout_mutation(msg, workout_ctx, saved_routines)
                    if wo_mut:
                        intent_type = 'log_workout'
                        tool_name = 'mcp_update_workout_plan'
                        payload = {
                            'exerciseId': wo_mut['exerciseId'],
                            'weightKg': wo_mut['weightKg'],
                            'sets': wo_mut['sets'],
                            'routineName': str(workout_ctx.get('routineName') or '快軌訓練紀錄'),
                            'status': 'active',
                        }
                    else:
                        meal_mut = mcp_protocol.parse_explicit_meal_log(msg)
                        if meal_mut:
                            intent_type = 'log_food'
                            tool_name = 'mcp_log_meal'
                            payload = dict(meal_mut)

            if not tool_name:
                self.send_json(200, {
                    'success': True,
                    'matched': False,
                    'safetyBypass': False,
                    'cacheHit': False,
                    'llmCalls': 0,
                    'usageGuard': usage_guard,
                    'elapsedMs': round((time.perf_counter() - t0) * 1000.0, 2),
                })
                return

            if tool_name == 'local_rest_timer':
                secs = int(payload.get('seconds') or 90)
                mcp_res = {'success': True, 'seconds': secs, 'message': f'已啟動 {secs} 秒休息計時 ✓'}
                undo_tok = register_undo_action(target_uid, tool_name, {'seconds': secs})
                card_title = '休息計時已啟動'
                card_summary = f'倒數 {secs} 秒'
            else:
                role = 'DIET_AGENT' if tool_name == 'mcp_log_meal' else 'TRAINING_AGENT'
                rpc_out = MCP_SERVER.handle_jsonrpc(
                    {
                        'jsonrpc': '2.0',
                        'id': 'fast-track',
                        'method': 'tools/call',
                        'params': {'name': tool_name, 'arguments': payload, 'agentRole': role},
                    },
                    auth_ctx={'sessionUserId': target_uid, 'agentRole': role, 'headers': self.headers},
                )
                if not isinstance(rpc_out, dict) or rpc_out.get('error'):
                    err_msg = ((rpc_out or {}).get('error') or {}).get('message') or 'MCP fast-track execution failed'
                    self.send_json(200, {'success': True, 'matched': False, 'error': err_msg, 'llmCalls': 0})
                    return
                res_obj = rpc_out.get('result') or {}
                if isinstance(res_obj.get('structuredContent'), dict):
                    mcp_res = res_obj['structuredContent']
                elif res_obj.get('content'):
                    try:
                        mcp_res = json.loads(res_obj['content'][0].get('text', '{}'))
                    except Exception:
                        mcp_res = {'success': True}
                else:
                    mcp_res = res_obj
                undo_tok = register_undo_action(target_uid, tool_name, {
                    'recordId': mcp_res.get('recordId'),
                    'dietLogId': mcp_res.get('dietLogId'),
                    'workoutLogId': mcp_res.get('workoutLogId'),
                    'wasInsert': mcp_res.get('wasInsert', True),
                    'previousSnapshot': mcp_res.get('previousSnapshot'),
                })
                if tool_name == 'mcp_log_meal':
                    card_title = '飲食已快速入庫'
                    card_summary = f"{mcp_res.get('mealName', '')} · {mcp_res.get('protein', 0)}g 蛋白 · {mcp_res.get('calories', 0)} kcal"
                else:
                    card_title = '課表已快速更新'
                    card_summary = f"{mcp_res.get('exerciseName', '')} · {mcp_res.get('weightKg', 0)}kg × {mcp_res.get('sets', 0)} 組"

            upsert_user_utterance_cache(target_uid, msg, intent_type, tool_name, payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_api_usage(target_uid, 'fast_track', 'cache_hit' if cache_hit else 'deterministic_rule', 0, 0, elapsed_ms)
            self.send_json(200, {
                'success': True,
                'matched': True,
                'safetyBypass': False,
                'cacheHit': cache_hit,
                'hitCount': (cached or {}).get('hitCount', 1),
                'intentType': intent_type,
                'toolName': tool_name,
                'payload': payload,
                'mcpResult': mcp_res,
                'cardTitle': card_title,
                'cardSummary': card_summary,
                'undoToken': undo_tok,
                'undoWindowSec': 5,
                'playChime': '/assets/audio/confirm_ding.wav',
                'llmCalls': 0,
                'usageGuard': usage_guard,
                'elapsedMs': elapsed_ms,
            })

        elif self.path.startswith('/api/coach/undo'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            undo_res = execute_undo_action(target_uid, data.get('undoToken', ''))
            http_status = 200 if undo_res.get('success') else int(undo_res.pop('status', 400))
            undo_res.pop('status', None)
            self.send_json(http_status, undo_res)

        elif self.path.startswith('/api/admin/e2e/run'):
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分才可執行自動化 E2E 測試'})
                return
            result = run_e2e_suite_sync()
            self.send_json(200, result)

        elif self.path.startswith('/api/mcp/memory'):
            sess_uid = self.headers.get('X-User-Id') or data.get('sessionUserId') or ''
            target_uid, status, err = enforce_user_isolation(sess_uid, data.get('userId'), self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            try:
                if isinstance(data.get('exceptionRule'), dict):
                    profile = commit_episodic_exception(target_uid, data['exceptionRule'])
                elif isinstance(data.get('profile'), dict):
                    profile = save_coach_memory_profile(target_uid, data['profile'])
                else:
                    profile = get_coach_memory_profile(target_uid)
                self.send_json(200, {'success': True, 'userId': target_uid, 'profile': profile})
            except Exception as e:
                self.send_json(500, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/stt/refine'):
            try:
                raw_txt = str(data.get('text', '')).strip()
                stt_lang = str(data.get('sttLang', 'zh-HK')).strip()
                active_ex = str(data.get('activeExercise', '')).strip()
                use_llm = bool(data.get('useLlm', False))
                refined = refine_voice_transcript(raw_txt, stt_lang=stt_lang, active_exercise=active_ex, use_llm=use_llm)
                self.send_json(200, {'success': True, 'text': refined, 'rawText': raw_txt})
            except Exception as e:
                self.send_json(500, {'success': False, 'error': str(e)})

        elif self.path.startswith('/api/stt'):
            try:
                parsed_q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                ctype = str(self.headers.get('Content-Type', '')).lower()
                if 'audio/' in ctype or 'application/octet-stream' in ctype:
                    wav_bytes = post_body
                    stt_lang = parsed_q.get('sttLang', ['zh-HK'])[0]
                    output_lang = parsed_q.get('outputLang', ['zh'])[0]
                    active_ex = parsed_q.get('activeExercise', [''])[0]
                else:
                    b64_audio = str(data.get('audioBase64', '')).strip()
                    if ',' in b64_audio and b64_audio.startswith('data:'):
                        b64_audio = b64_audio.split(',', 1)[1]
                    if not b64_audio:
                        self.send_json(400, {'success': False, 'error': 'Missing audio data'})
                        return
                    try:
                        wav_bytes = base64.b64decode(b64_audio, validate=True)
                    except Exception:
                        self.send_json(400, {'success': False, 'error': 'Invalid base64 audio payload'})
                        return
                    stt_lang = str(data.get('sttLang', 'zh-HK'))
                    output_lang = str(data.get('outputLang', 'zh'))
                    active_ex = str(data.get('activeExercise', ''))

                stt_res = transcribe_wav_bytes(wav_bytes, stt_lang=stt_lang, output_lang=output_lang, active_exercise=active_ex)
                self.send_json(200, {'success': True, **stt_res})
            except (ValueError, wave.Error) as bad_wav:
                self.send_json(400, {'success': False, 'error': f"音訊格式錯誤：{bad_wav}"})
            except Exception as e:
                print(f"[STT Error] {e}")
                self.send_json(500, {'success': False, 'error': f"語音解析失敗：{e}"})
        else:
            self.send_json(404, {'error': 'Endpoint Not Found'})

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        if parsed.path == '/api/memory':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            mem_id = params.get('id', [''])[0].strip()
            conn = get_db()
            try:
                conn.execute("DELETE FROM user_memories WHERE id = ? AND user_id = ?", (mem_id, target_uid))
                conn.execute("DELETE FROM episodic_memory WHERE id = ? AND user_id = ?", (mem_id, target_uid))
                conn.commit()
            finally:
                conn.close()
            self.send_json(200, {'success': True, 'deletedId': mem_id, 'userId': target_uid})
        else:
            self.send_json(404, {'error': 'Not found'})

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == '/api/tts':
            text = params.get('text', [''])[0]
            gender = params.get('gender', ['male'])[0].lower()
            lang = params.get('lang', ['zh'])[0]
            rate = params.get('rate', ['1.0'])[0]
            self.handle_tts(text, gender, lang, rate)

        elif parsed.path == '/api/auth/me':
            auth_uid, role, status, err = extract_authenticated_user(self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            conn = get_db()
            try:
                u_row = conn.execute("SELECT * FROM users_directory WHERE user_id = ?", (auth_uid,)).fetchone()
            finally:
                conn.close()
            self.send_json(200, {
                'success': True,
                'userId': auth_uid,
                'role': role,
                'onboardingCompleted': bool(u_row['onboarding_completed']) if u_row else False,
                'user': _safe_user_dict(u_row),
            })

        elif parsed.path == '/api/user/bootstrap':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            bootstrap_data = fetch_user_bootstrap_payload(target_uid)
            self.send_json(200, {'success': True, **bootstrap_data})

        elif parsed.path == '/api/usage/summary':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            self.send_json(200, {'success': True, **get_user_usage_summary(target_uid)})

        elif parsed.path == '/api/health':
            cloud_provs = [p['name'] for p in get_configured_cloud_llm_providers()]
            quota_snap = CLOUD_QUOTA_GUARD.get_snapshot()
            gem_ready = bool(get_gemini_api_key()) and (not _is_provider_cooling_down('gemini'))
            self.send_json(200, {
                'ok': True,
                'status': 'healthy',
                'architecture': 'gemini-live-primary-with-audit-logs',
                'cloudProvidersConfigured': cloud_provs,
                'geminiLiveReady': gem_ready,
                'liveModel': os.environ.get('GEMINI_LIVE_MODEL', 'gemini-4-live'),
                'sttStreamReady': gem_ready,
                'decisionRouterReady': gem_ready,
                'voiceAuditLogsReady': True,
                'monthlySoftCapEnabled': get_user_monthly_token_soft_cap() > 0,
                'cloudCooldowns': get_cloud_cooldown_snapshot(),
                'quotaGuard': quota_snap,
                'localModel': discover_ollama_model(PREFERRED_CHAT_MODELS),
                'localRouterModel': discover_ollama_model(PREFERRED_ROUTER_MODELS),
                'mcpProtocolVersion': mcp_protocol.MCP_PROTOCOL_VERSION,
                'mcpCapabilities': ['tools', 'resources'],
            })

        elif parsed.path == '/api/voice-logs':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            only_failed = params.get('onlyFailed', ['0'])[0] in ('1', 'true', 'yes')
            unresolved_only = params.get('unresolvedOnly', ['0'])[0] in ('1', 'true', 'yes')
            limit = int(params.get('limit', ['100'])[0] or 100)
            res_data = list_voice_interaction_logs(user_id=target_uid, only_failed=only_failed, unresolved_only=unresolved_only, limit=limit)
            self.send_json(200, {'success': True, 'userId': target_uid, **res_data})

        elif parsed.path == '/api/voice-logs/export':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            only_failed = params.get('onlyFailed', ['0'])[0] in ('1', 'true', 'yes')
            fmt = (params.get('format', ['json'])[0] or 'json').strip().lower()
            res_data = list_voice_interaction_logs(user_id=target_uid, only_failed=only_failed, limit=500)
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            if fmt == 'csv':
                csv_bytes = export_voice_logs_csv(res_data['logs'])
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_voice_logs_{stamp}.csv"')
                self.send_header('Content-Length', str(len(csv_bytes)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(csv_bytes)
            else:
                body = json.dumps({'userId': target_uid, **res_data}, ensure_ascii=False, indent=2).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_voice_logs_{stamp}.json"')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(body)

        elif parsed.path == '/api/admin/voice-logs':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分'})
                return
            uid_filter = params.get('userId', [''])[0].strip() or None
            only_failed = params.get('onlyFailed', ['0'])[0] in ('1', 'true', 'yes')
            unresolved_only = params.get('unresolvedOnly', ['0'])[0] in ('1', 'true', 'yes')
            limit = int(params.get('limit', ['200'])[0] or 200)
            res_data = list_voice_interaction_logs(user_id=uid_filter, only_failed=only_failed, unresolved_only=unresolved_only, limit=limit)
            self.send_json(200, {'success': True, 'filterUserId': uid_filter or '', **res_data})

        elif parsed.path == '/api/admin/voice-logs/export':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分'})
                return
            uid_filter = params.get('userId', [''])[0].strip() or None
            only_failed = params.get('onlyFailed', ['0'])[0] in ('1', 'true', 'yes')
            fmt = (params.get('format', ['json'])[0] or 'json').strip().lower()
            res_data = list_voice_interaction_logs(user_id=uid_filter, only_failed=only_failed, limit=500)
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            if fmt == 'csv':
                csv_bytes = export_voice_logs_csv(res_data['logs'])
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_admin_voice_logs_{stamp}.csv"')
                self.send_header('Content-Length', str(len(csv_bytes)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(csv_bytes)
            else:
                body = json.dumps({'filterUserId': uid_filter or '', **res_data}, ensure_ascii=False, indent=2).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_admin_voice_logs_{stamp}.json"')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(body)

        elif parsed.path == '/api/vision/health':
            self.send_json(200, {
                'ok': True,
                'voiceReady': True,
                'sttReady': (sherpa_onnx is not None) or (openai_whisper is not None),
                'sttEngine': 'sensevoice-onnx' if sherpa_onnx is not None else ('whisper' if openai_whisper is not None else 'none')
            })

        elif parsed.path == '/api/mcp/profile':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            self.send_json(200, {'success': True, 'userId': target_uid, 'profile': get_coach_memory_profile(target_uid)})

        elif parsed.path == '/api/mcp/exercises':
            self.send_json(200, {'success': True, 'scope': 'global', 'readOnly': True, 'exercises': BIOMECHANICS_META})

        elif parsed.path == '/api/mcp/tools':
            role = (params.get('agentRole', [''])[0] or self.headers.get('X-Agent-Role') or 'SUPERVISOR_AGENT').strip()
            auth_uid, _, _, _ = extract_authenticated_user(self.headers)
            rpc_out = MCP_SERVER.handle_jsonrpc(
                {'jsonrpc': '2.0', 'id': 'http-get', 'method': 'tools/list', 'params': {'agentRole': role}},
                auth_ctx={'sessionUserId': auth_uid or self.headers.get('X-User-Id') or '', 'agentRole': role, 'headers': self.headers}
            )
            self.send_json(200, {'success': True, **(rpc_out.get('result') or {})})

        elif parsed.path == '/api/mcp/resources':
            role = (params.get('agentRole', [''])[0] or self.headers.get('X-Agent-Role') or 'SUPERVISOR_AGENT').strip()
            auth_uid, _, _, _ = extract_authenticated_user(self.headers)
            rpc_out = MCP_SERVER.handle_jsonrpc(
                {'jsonrpc': '2.0', 'id': 'http-get-res', 'method': 'resources/list', 'params': {'agentRole': role}},
                auth_ctx={'sessionUserId': auth_uid or self.headers.get('X-User-Id') or '', 'agentRole': role, 'headers': self.headers}
            )
            if 'error' in rpc_out:
                self.send_json(403, {'success': False, 'error': rpc_out['error'].get('message', 'Resource list failed')})
                return
            self.send_json(200, {'success': True, **(rpc_out.get('result') or {})})

        elif parsed.path == '/api/mcp/resource':
            uri = params.get('uri', [''])[0].strip()
            role = (params.get('agentRole', [''])[0] or self.headers.get('X-Agent-Role') or 'SUPERVISOR_AGENT').strip()
            auth_uid, _, _, _ = extract_authenticated_user(self.headers)
            rpc_out = MCP_SERVER.handle_jsonrpc(
                {'jsonrpc': '2.0', 'id': 'http-read-res', 'method': 'resources/read', 'params': {'uri': uri, 'agentRole': role}},
                auth_ctx={'sessionUserId': auth_uid or self.headers.get('X-User-Id') or '', 'agentRole': role, 'headers': self.headers}
            )
            if 'error' in rpc_out:
                code = rpc_out['error'].get('code')
                st = 403 if code == mcp_protocol.FORBIDDEN_SCOPE else (404 if code == mcp_protocol.METHOD_NOT_FOUND else 400)
                self.send_json(st, {'success': False, 'error': rpc_out['error'].get('message', 'Resource read failed'), 'code': code})
                return
            self.send_json(200, {'success': True, **(rpc_out.get('result') or {})})

        elif parsed.path == '/api/rag/search':
            q = params.get('q', [''])[0].strip()
            scope_f = (params.get('scope', [''])[0] or 'both').strip()
            role = (params.get('role', [''])[0] or params.get('agentRole', [''])[0] or '').strip() or None
            sim_broken = params.get('simulateBroken', ['0'])[0].strip() in ('1', 'true', 'yes')
            auth_uid, _, _, _ = extract_authenticated_user(self.headers)
            diag = retrieve_rag_with_diagnostics(
                q, None, top_k=4, user_id=auth_uid, scope_filter=scope_f,
                agent_role=role, simulate_broken_backend=sim_broken
            )
            self.send_json(200, {
                'success': True,
                'query': q,
                'userId': auth_uid,
                'results': diag.get('results', []),
                'warnings': diag.get('warnings', []),
                'sourcesQueried': diag.get('sourcesQueried', []),
                'scoringFormula': diag.get('scoringFormula', 'jaccard_x_priority'),
            })

        elif parsed.path == '/api/memory':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            bundle = fetch_user_context_bundle(target_uid)
            self.send_json(200, {'success': True, 'userId': target_uid, 'memories': bundle['memories']})

        elif parsed.path == '/api/memory/context':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            bundle = fetch_user_context_bundle(target_uid)
            self.send_json(200, {'success': True, 'userId': target_uid, **bundle})

        elif parsed.path == '/api/admin/users':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要教練／管理者驗證身分才能檢視所有學員名冊'})
                return
            conn = get_db()
            try:
                rows = conn.execute("""
                    SELECT u.*,
                           (SELECT COUNT(*) FROM episodic_memory m WHERE m.user_id = u.user_id AND m.scope = 'user') AS memory_count,
                           (SELECT COUNT(*) FROM chat_history c WHERE c.user_id = u.user_id AND c.is_welcome = 0) AS chat_count,
                           (SELECT COUNT(*) FROM workout_logs w WHERE w.user_id = u.user_id) AS workout_count,
                           (SELECT COUNT(*) FROM diet_logs d WHERE d.user_id = u.user_id) AS diet_count,
                           (SELECT COUNT(*) FROM rest_logs r WHERE r.user_id = u.user_id) AS rest_count,
                           (SELECT COUNT(*) FROM telemetry_logs t WHERE t.user_id = u.user_id) AS telemetry_count
                    FROM users_directory u
                    ORDER BY u.updated_at DESC
                """).fetchall()
                safe_users = [_safe_user_dict(r) for r in rows]
                self.send_json(200, {'success': True, 'users': safe_users})
            finally:
                conn.close()

        elif parsed.path == '/api/meals/today':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            date_str = params.get('dateStr', [''])[0]
            self.send_json(200, {'success': True, **get_today_nutrition(target_uid, date_str)})

        elif parsed.path == '/api/recovery/today':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            date_str = params.get('dateStr', [''])[0]
            self.send_json(200, {'success': True, 'recovery': get_today_recovery(target_uid, date_str)})

        elif parsed.path == '/api/workouts/today':
            sess_uid = self.headers.get('X-User-Id') or params.get('sessionUserId', [''])[0]
            req_uid = params.get('userId', [''])[0]
            target_uid, status, err = enforce_user_isolation(sess_uid, req_uid, self.headers)
            if err:
                self.send_json(status, {'success': False, 'error': err})
                return
            date_str = params.get('dateStr', [''])[0]
            self.send_json(200, {'success': True, 'userId': target_uid, 'workouts': get_today_workouts(target_uid, date_str)})

        elif parsed.path == '/api/admin/telemetry':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分才能檢視系統效能與準確率監控'})
                return
            limit = int(params.get('limit', ['40'])[0] or 40)
            uid_filter = params.get('userId', [''])[0].strip()
            self.send_json(200, {'success': True, 'filterUserId': uid_filter, **compute_telemetry_summary(limit_recent=min(200, max(10, limit)), filter_user_id=uid_filter)})

        elif parsed.path == '/api/admin/telemetry/export':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要管理者驗證身分才能匯出報表'})
                return
            fmt = (params.get('format', ['json'])[0] or 'json').strip().lower()
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            if fmt == 'csv':
                csv_bytes = export_telemetry_csv()
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_telemetry_{stamp}.csv"')
                self.send_header('Content-Length', str(len(csv_bytes)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(csv_bytes)
            else:
                summary = compute_telemetry_summary(limit_recent=500)
                body = json.dumps(summary, ensure_ascii=False, indent=2).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="holdon_telemetry_{stamp}.json"')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(body)

        elif parsed.path == '/api/admin/inspect':
            if not verify_admin_token(self.headers):
                self.send_json(403, {'success': False, 'error': '權限不足：需要教練／管理者驗證身分才能跨帳號稽核資料'})
                return
            target_uid = params.get('userId', [''])[0].strip()
            if not target_uid:
                self.send_json(400, {'success': False, 'error': 'Missing userId'})
                return
            bootstrap_view = fetch_user_bootstrap_payload(target_uid)
            tele_view = compute_telemetry_summary(limit_recent=30, filter_user_id=target_uid)
            self.send_json(200, {
                'success': True,
                'userId': target_uid,
                **bootstrap_view,
                'telemetryLogs': tele_view.get('recentLogs', []),
                'telemetrySummary': tele_view,
            })

        elif parsed.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()

        else:
            try:
                super().do_GET()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                return

    def handle_tts(self, raw_text: str, gender: str, lang: str, rate: str):
        lang_key, gender_key, qwen_voice_id, fallback_voice_id = resolve_qwen_voice(lang, gender)
        speech_text = clean_text_for_speech(raw_text, lang=lang_key)
        if not speech_text:
            self.send_json(400, {'error': 'Empty speech text'})
            return

        rate_str = parse_rate_string(rate)
        pitch_str = '+0Hz'

        # 1. Configurable lightweight cloud streaming TTS (e.g. Qwen-Audio-3.1-TTS Next) when DashScope key is configured
        t_tts0 = time.perf_counter()
        tts_key = get_dashscope_api_key()
        if tts_key:
            try:
                sys_prompt = (
                    "Read the user's coaching sentence naturally and directly like a live personal trainer. "
                    "Do not add extra preamble or explanation."
                )
                tts_res = call_qwen_omni_api(
                    [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': speech_text}],
                    lang_key,
                    gender_key,
                    api_key=tts_key
                )
                audio_bytes = tts_res.get('audioBytes') or b''
                if audio_bytes:
                    log_api_usage(self.headers.get('X-User-Id') or 'tts', 'tts', get_tts_model(), len(speech_text), 0, (time.perf_counter() - t_tts0) * 1000.0)
                    self.send_response(200)
                    self.send_header('Content-Type', 'audio/wav')
                    self.send_header('Content-Length', str(len(audio_bytes)))
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('X-Qwen-Omni-Voice', qwen_voice_id)
                    self.send_header('X-Qwen-Omni-Lang', lang_key)
                    self.send_header('X-Neural-Voice', fallback_voice_id)
                    self.send_header('X-Neural-Lang', lang_key)
                    self.send_header('X-Neural-Rate', rate_str)
                    self.send_header('X-TTS-Engine', get_tts_model())
                    self.end_headers()
                    self.wfile.write(audio_bytes)
                    return
            except Exception as tts_err:
                print(f"[Cloud TTS fallback to Edge Neural] {tts_err}")

        # 2. High-Naturalness Local Neural TTS Relay (preserving exact Qwen-Omni voice mapping metadata)
        cache_key = hashlib.md5(f"v3::{qwen_voice_id}::{fallback_voice_id}::{rate_str}::{pitch_str}::{speech_text}".encode('utf-8')).hexdigest()
        cache_file = os.path.join(CACHE_DIR, f"{cache_key}.mp3")

        need_synth = (not os.path.exists(cache_file)) or (os.path.getsize(cache_file) <= 0)
        if need_synth:
            tmp_file = f"{cache_file}.{uuid.uuid4().hex}.tmp"
            try:
                async def _synth_with_timeout():
                    await asyncio.wait_for(
                        synthesize_speech(speech_text, fallback_voice_id, rate_str, pitch_str, tmp_file),
                        timeout=15.0,
                    )
                asyncio.run(_synth_with_timeout())
                if not os.path.exists(tmp_file) or os.path.getsize(tmp_file) <= 0:
                    raise RuntimeError("Empty TTS output generated")
                os.replace(tmp_file, cache_file)
            except Exception as e:
                try:
                    if os.path.exists(tmp_file):
                        os.remove(tmp_file)
                except Exception:
                    pass
                print(f"[TTS Error] {e}")
                self.send_json(500, {'error': str(e)})
                return

        try:
            with open(cache_file, 'rb') as f:
                audio_bytes = f.read()
            log_api_usage(self.headers.get('X-User-Id') or 'tts', 'tts', 'edge-neural-cache' if not need_synth else 'edge-neural', len(speech_text), 0, (time.perf_counter() - t_tts0) * 1000.0)

            self.send_response(200)
            self.send_header('Content-Type', 'audio/mpeg')
            self.send_header('Content-Length', str(len(audio_bytes)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Cache-Control', 'public, max-age=604800')
            self.send_header('X-Qwen-Omni-Voice', qwen_voice_id)
            self.send_header('X-Qwen-Omni-Lang', lang_key)
            self.send_header('X-Neural-Voice', fallback_voice_id)
            self.send_header('X-Neural-Lang', lang_key)
            self.send_header('X-Neural-Rate', rate_str)
            self.send_header('X-TTS-Engine', 'edge-neural')
            self.end_headers()
            try:
                self.wfile.write(audio_bytes)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                return
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return
        except Exception as e:
            print(f"[TTS Read Cache Error] {e}")
            self.send_json(500, {'error': f"TTS cache read error: {e}"})


if __name__ == '__main__':
    print(f"Starting Hold On Coach RBAC Memory + VLM + Neural TTS Server on port {PORT}...")
    server = ThreadingHTTPServer(('0.0.0.0', PORT), HoldOnHTTPHandler)
    server.serve_forever()
