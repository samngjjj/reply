"""
HoldOn Coach Lightweight Standard MCP (Model Context Protocol) Module.

Implements:
1. JSON-RPC 2.0 Server (`HoldOnMCPServer`) with `initialize`, `tools/list`, `tools/call`,
   JSON Schema parameter validation, and standard `-32700`..`-32003` error frames.
2. Least-Privilege Tool Scoping (`ROLE_TOOL_ALLOWLIST`): filters visible tools per Agent role
   both at discovery (`tools/list`) and invocation (`tools/call`).
3. Async Multiplexer (`AsyncMCPClient`) using `_pending_futures` keyed by JSON-RPC request ID
   and `asyncio.gather()` concurrent execution across domain agents.
"""

import asyncio
import datetime
import re
import time
import uuid

JSONRPC_VERSION = "2.0"
MCP_PROTOCOL_VERSION = "2025-03-26"

# Standard JSON-RPC 2.0 & MCP error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
TOOL_EXECUTION_ERROR = -32000
FORBIDDEN_SCOPE = -32003

JUNK_VOLUME_CAP = 10

# Canonical role scoping (Least-Privilege: DietAgent cannot touch weights/routines;
# TrainingAgent cannot mutate nutrition; RecoveryAgent cannot alter progressive load)
ROLE_TOOL_ALLOWLIST = {
    "SUPERVISOR_AGENT": {
        "mcp_get_holistic_readiness",
        "mcp_compute_double_progression",
        "mcp_execute_joint_fallback",
        "mcp_commit_episodic_memory",
        "mcp_query_nutrition_status",
        "mcp_query_coach_rag",
        "mcp_update_workout_plan",
        "mcp_log_meal",
    },
    "TRAINING_AGENT": {
        "mcp_get_holistic_readiness",
        "mcp_compute_double_progression",
        "mcp_execute_joint_fallback",
        "mcp_commit_episodic_memory",
        "mcp_query_coach_rag",
        "mcp_update_workout_plan",
    },
    "DIET_AGENT": {
        "mcp_query_nutrition_status",
        "mcp_commit_episodic_memory",
        "mcp_query_coach_rag",
        "mcp_log_meal",
    },
    "NUTRITION_AGENT": {
        "mcp_query_nutrition_status",
        "mcp_commit_episodic_memory",
        "mcp_query_coach_rag",
        "mcp_log_meal",
    },
    "RECOVERY_AGENT": {
        "mcp_get_holistic_readiness",
        "mcp_commit_episodic_memory",
        "mcp_query_coach_rag",
    },
}

# Canonical 50-exercise catalog names/categories/equipment synced with EXERCISE_DB
EXERCISE_CATALOG_INFO = {
    "bp": ("平躺槓鈴臥推", "chest", "barbell"),
    "inc_bp": ("上斜槓鈴臥推", "chest", "barbell"),
    "dec_bp": ("下斜槓鈴臥推", "chest", "barbell"),
    "db_press": ("平躺啞鈴臥推", "chest", "dumbbell"),
    "inc_db": ("上斜啞鈴臥推", "chest", "dumbbell"),
    "chest_machine": ("座姿器械推胸", "chest", "machine"),
    "dips": ("雙槓臂屈伸 / 撐體", "chest", "bodyweight"),
    "pec_deck": ("蝴蝶機夾胸", "chest", "machine"),
    "cable_cross_high": ("繩索高位夾胸", "chest", "cable"),
    "cable_fly_low": ("繩索低位夾胸", "chest", "cable"),
    "push_up": ("標準伏地挺身", "chest", "bodyweight"),
    "dl": ("傳統槓鈴硬舉", "back", "barbell"),
    "sumo_dl": ("相撲硬舉", "back", "barbell"),
    "barbell_row": ("槓鈴俯身划船", "back", "barbell"),
    "db_row_single": ("單臂啞鈴划船", "back", "dumbbell"),
    "pullup": ("引體向上", "back", "bodyweight"),
    "lat_pulldown": ("滑輪下拉", "back", "cable"),
    "seated_cable_row": ("坐姿滑輪划船", "back", "cable"),
    "t_bar_row": ("T型槓划船", "back", "machine"),
    "straight_arm_pd": ("直臂滑輪下壓", "back", "cable"),
    "hyperextension": ("山羊挺身 / 背部伸展", "back", "bodyweight"),
    "sq": ("槓鈴深蹲", "legs", "barbell"),
    "front_sq": ("槓鈴前蹲", "legs", "barbell"),
    "leg_press": ("45度腿部推舉", "legs", "machine"),
    "rdl": ("羅馬尼亞硬舉", "legs", "barbell"),
    "bulgarian_split_sq": ("保加利亞分腿蹲", "legs", "dumbbell"),
    "walking_lunge": ("弓步蹲 / 箭步蹲", "legs", "dumbbell"),
    "leg_ext": ("坐姿腿屈伸", "legs", "machine"),
    "lying_leg_curl": ("俯臥腿後屈", "legs", "machine"),
    "hip_thrust": ("槓鈴臀推", "legs", "barbell"),
    "cable_kickback": ("繩索後踢臀", "legs", "cable"),
    "calf_standing": ("站姿小腿提踵", "legs", "machine"),
    "ohp": ("站姿槓鈴肩推", "shoulders", "barbell"),
    "db_shoulder_press": ("坐姿啞鈴肩推", "shoulders", "dumbbell"),
    "arnold_press": ("阿諾推舉", "shoulders", "dumbbell"),
    "lat_raise": ("啞鈴側平舉", "shoulders", "dumbbell"),
    "cable_lat_raise": ("繩索側平舉", "shoulders", "cable"),
    "face_pull": ("面拉", "shoulders", "cable"),
    "rear_delt_fly": ("俯身啞鈴反向飛鳥", "shoulders", "dumbbell"),
    "barbell_curl": ("槓鈴二頭彎舉", "arms", "barbell"),
    "db_curl": ("啞鈴交替彎舉", "arms", "dumbbell"),
    "hammer_curl": ("錘式彎舉", "arms", "dumbbell"),
    "cable_bicep_curl": ("繩索二頭彎舉", "arms", "cable"),
    "tricep_push": ("繩索三頭下壓", "arms", "cable"),
    "vbar_pushdown": ("V槓三頭下壓", "arms", "cable"),
    "skull_crushers": ("仰臥臂屈伸", "arms", "barbell"),
    "hanging_leg_raise": ("懸垂舉腿", "core", "bodyweight"),
    "ab_wheel": ("健腹輪", "core", "bodyweight"),
    "cable_crunch": ("繩索跪姿捲腹", "core", "cable"),
    "plank": ("平板支撐", "core", "bodyweight"),
}

KEYWORD_TO_EXERCISE_ID = [
    ("leg press", "leg_press"), ("腿推", "leg_press"), ("腿部推舉", "leg_press"), ("蹬腿", "leg_press"),
    ("保加利亞", "bulgarian_split_sq"), ("分腿蹲", "bulgarian_split_sq"),
    ("前蹲", "front_sq"), ("深蹲", "sq"), ("squat", "sq"),
    ("羅馬尼亞", "rdl"), ("rdl", "rdl"), ("相撲硬舉", "sumo_dl"), ("硬舉", "dl"), ("deadlift", "dl"),
    ("上斜啞鈴", "inc_db"), ("上斜臥推", "inc_bp"), ("上斜", "inc_db"),
    ("器械推胸", "chest_machine"), ("機械推胸", "chest_machine"), ("器械胸推", "chest_machine"), ("胸推機", "chest_machine"), ("chest press", "chest_machine"),
    ("蝴蝶機", "pec_deck"), ("夾胸", "pec_deck"), ("雙槓", "dips"), ("撐體", "dips"),
    ("啞鈴臥推", "db_press"), ("啞鈴胸推", "db_press"), ("dumbbell press", "db_press"), ("dumbbell bench", "db_press"),
    ("槓鈴臥推", "bp"), ("臥推", "bp"), ("胸推", "bp"), ("練胸", "bp"), ("操胸", "bp"), ("bench", "bp"), ("推日", "bp"), ("push day", "bp"),
    ("lat pulldown", "lat_pulldown"), ("滑輪下拉", "lat_pulldown"), ("高位下拉", "lat_pulldown"), ("下拉", "lat_pulldown"),
    ("引體向上", "pullup"), ("引體", "pullup"), ("pull up", "pullup"), ("pullup", "pullup"),
    ("坐姿划船", "seated_cable_row"), ("滑輪划船", "seated_cable_row"), ("啞鈴划船", "db_row_single"),
    ("槓鈴划船", "barbell_row"), ("划船", "seated_cable_row"), ("操背", "lat_pulldown"), ("練背", "lat_pulldown"), ("操 back", "lat_pulldown"),
    ("繩索側平舉", "cable_lat_raise"), ("側平舉", "lat_raise"),
    ("啞鈴肩推", "db_shoulder_press"), ("坐姿肩推", "db_shoulder_press"), ("站姿肩推", "ohp"), ("肩推", "ohp"),
    ("面拉", "face_pull"), ("臀推", "hip_thrust"), ("腿屈伸", "leg_ext"), ("腿後屈", "lying_leg_curl"),
    ("錘式", "hammer_curl"), ("二頭彎舉", "db_curl"), ("彎舉", "db_curl"), ("三頭下壓", "tricep_push"),
]


class MCPRpcError(Exception):
    """Structured JSON-RPC 2.0 protocol or tool execution exception."""

    def __init__(self, code: int, message: str, data=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def jsonrpc_result(req_id, result: dict) -> dict:
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}


def jsonrpc_error(req_id, code: int, message: str, data=None) -> dict:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": err}


def normalize_agent_role(raw_role: str) -> str:
    role = str(raw_role or "SUPERVISOR_AGENT").strip().upper()
    if role == "NUTRITION_AGENT":
        return "DIET_AGENT"
    if role in ROLE_TOOL_ALLOWLIST:
        return role
    return "SUPERVISOR_AGENT"


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_against_schema(schema: dict, args: dict):
    """Lightweight JSON Schema validator checking object types, required fields, enums, and bounds."""
    if not isinstance(args, dict):
        raise MCPRpcError(INVALID_PARAMS, "Tool arguments must be a JSON object")

    props = schema.get("properties") or {}
    for req_key in schema.get("required") or []:
        if req_key not in args or args[req_key] is None or args[req_key] == "":
            raise MCPRpcError(INVALID_PARAMS, f"Missing required parameter: {req_key}")

    for k, val in args.items():
        if val is None or k not in props:
            continue
        spec = props[k]
        expected_type = spec.get("type")
        if expected_type == "string" and not isinstance(val, str):
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be a string")
        elif expected_type == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be an integer")
        elif expected_type == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be a number")
        elif expected_type == "object" and not isinstance(val, dict):
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be an object")
        elif expected_type == "array" and not isinstance(val, list):
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be an array")

        if "enum" in spec and val not in spec["enum"]:
            raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be one of {spec['enum']}")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in spec and val < spec["minimum"]:
                raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be >= {spec['minimum']}")
            if "maximum" in spec and val > spec["maximum"]:
                raise MCPRpcError(INVALID_PARAMS, f"Parameter '{k}' must be <= {spec['maximum']}")


class HoldOnMCPServer:
    """Standard JSON-RPC 2.0 MCP Server with role-based Least-Privilege tool scoping."""

    def __init__(self, deps: dict):
        """
        deps injects concrete backend providers from server.py without circular imports:
          - biomechanics_meta: dict
          - get_coach_memory_profile(user_id)
          - commit_episodic_exception(user_id, rule_dict)
          - fetch_user_context_bundle(user_id)
          - retrieve_rag_knowledge(query, memories, top_k)
          - enforce_user_isolation(session_uid, req_uid, headers)
        """
        self.deps = deps
        self.tools = self._build_tool_registry()

    def _build_tool_registry(self) -> dict:
        """
        Server-Injected MCP Tool Registry:
        `userId` / `user_id` is NEVER exposed in `inputSchema` for the LLM to fill in.
        Instead, `HoldOnMCPServer` injects `current_user_id` strictly from the verified Session at execution time.
        """
        return {
            "mcp_get_holistic_readiness": {
                "name": "mcp_get_holistic_readiness",
                "description": "Compute holistic training readiness factor (0.70-1.05) from sleep, 24h nutrition macros, 7d volume, and recovery baseline (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "targetMuscleGroup": {"type": "string", "description": "Target muscle category (chest/back/legs/shoulders/arms/core)"},
                        "sleepHours": {"type": "number", "minimum": 0, "maximum": 24},
                        "sleepQuality": {"type": "integer", "minimum": 1, "maximum": 5},
                        "readinessScore": {"type": "number", "minimum": 0, "maximum": 100},
                        "proteinRatio": {"type": "number", "minimum": 0},
                        "calRatio": {"type": "number", "minimum": 0},
                        "tonnage7d": {"type": "number", "minimum": 0},
                        "muscleHoursSinceLast": {"type": "number", "minimum": 0},
                    },
                    "required": [],
                },
                "handler": self._tool_get_holistic_readiness,
            },
            "mcp_compute_double_progression": {
                "name": "mcp_compute_double_progression",
                "description": "Deterministic 8-12 rep Double Progression hypertrophy engine respecting Readiness Score, Junk Volume cap, and CoachMemoryProfile bans (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "exerciseId": {"type": "string"},
                        "readinessScore": {"type": "number", "minimum": 0, "maximum": 105},
                        "baseWeight": {"type": "number", "minimum": 0},
                        "baseReps": {"type": "integer", "minimum": 1, "maximum": 50},
                        "plannedSets": {"type": "integer", "minimum": 1, "maximum": 12},
                        "allTopRep12": {"type": "boolean"},
                        "activeMuscleSets": {"type": "integer", "minimum": 0},
                    },
                    "required": ["exerciseId"],
                },
                "handler": self._tool_compute_double_progression,
            },
            "mcp_execute_joint_fallback": {
                "name": "mcp_execute_joint_fallback",
                "description": "Two-Tier biomechanical joint safety fallback (Tier 1: pain 1-3 -> 12-15 reps; Tier 2: pain >=4 -> machine isolation + permanent episodic ban; user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "exerciseId": {"type": "string"},
                        "painLevel": {"type": "number", "minimum": 1, "maximum": 10},
                        "jointName": {"type": "string", "enum": ["shoulder", "elbow", "wrist", "lowerBack", "knee", ""]},
                        "currentWeight": {"type": "number", "minimum": 0},
                    },
                    "required": ["exerciseId", "painLevel"],
                },
                "handler": self._tool_execute_joint_fallback,
            },
            "mcp_commit_episodic_memory": {
                "name": "mcp_commit_episodic_memory",
                "description": "Persist a user-isolated joint protection or gear rule (ban, require_gear, cap_weight) into CoachMemoryProfile (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "exceptionRule": {
                            "type": "object",
                            "properties": {
                                "exerciseId": {"type": "string"},
                                "rule": {"type": "string", "enum": ["ban", "require_gear", "cap_weight"]},
                                "joint": {"type": "string"},
                                "reason": {"type": "string"},
                                "severity": {"type": "string", "enum": ["mild", "chronic"]},
                                "maxWeightKg": {"type": "number", "minimum": 0},
                            },
                            "required": ["exerciseId", "rule"],
                        },
                    },
                    "required": ["exceptionRule"],
                },
                "handler": self._tool_commit_episodic_memory,
            },
            "mcp_query_nutrition_status": {
                "name": "mcp_query_nutrition_status",
                "description": "Evaluate isolated dietary goal, daily macro gap, and allergy/restriction rules for the Diet Agent (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "consumedCalories": {"type": "number", "minimum": 0},
                        "targetCalories": {"type": "number", "minimum": 0},
                        "proteinConsumed": {"type": "number", "minimum": 0},
                        "proteinTarget": {"type": "number", "minimum": 0},
                        "todayMealNames": {"type": "array"},
                    },
                    "required": [],
                },
                "handler": self._tool_query_nutrition_status,
            },
            "mcp_query_coach_rag": {
                "name": "mcp_query_coach_rag",
                "description": "Retrieve source-verified sports science & gear guidance grounded in the user's isolated memory profile (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "topK": {"type": "integer", "minimum": 1, "maximum": 6},
                        "simulateBrokenBackend": {"type": "boolean"},
                    },
                    "required": ["query"],
                },
                "handler": self._tool_query_coach_rag,
            },
            "mcp_update_workout_plan": {
                "name": "mcp_update_workout_plan",
                "description": "Persist deterministic workout exercise weight, sets, reps, or swap into the user's isolated workout log (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "exerciseId": {"type": "string"},
                        "weightKg": {"type": "number", "minimum": 0},
                        "sets": {"type": "integer", "minimum": 1, "maximum": 12},
                        "repsMin": {"type": "integer", "minimum": 1, "maximum": 50},
                        "repsMax": {"type": "integer", "minimum": 1, "maximum": 50},
                        "routineName": {"type": "string"},
                        "status": {"type": "string"},
                    },
                    "required": ["exerciseId"],
                },
                "handler": self._tool_update_workout_plan,
            },
            "mcp_log_meal": {
                "name": "mcp_log_meal",
                "description": "Persist a structured meal / protein supplement entry into the user's isolated daily nutrition log (user_id server-injected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mealName": {"type": "string"},
                        "calories": {"type": "number", "minimum": 0},
                        "protein": {"type": "number", "minimum": 0},
                        "carbs": {"type": "number", "minimum": 0},
                        "fat": {"type": "number", "minimum": 0},
                        "dateStr": {"type": "string"},
                    },
                    "required": ["mealName"],
                },
                "handler": self._tool_log_meal,
            },
        }

    def get_allowed_tool_names(self, agent_role: str) -> set:
        role = normalize_agent_role(agent_role)
        return ROLE_TOOL_ALLOWLIST.get(role, ROLE_TOOL_ALLOWLIST["SUPERVISOR_AGENT"])

    def _resolve_exercise_meta(self, exercise_id: str) -> dict:
        meta_map = self.deps["biomechanics_meta"]
        ex_id = exercise_id if exercise_id in meta_map else "bp"
        bio = dict(meta_map.get(ex_id, {}))
        name_zh, cat, equip = EXERCISE_CATALOG_INFO.get(ex_id, (ex_id, "chest", "barbell"))
        return {"id": ex_id, "name": name_zh, "cat": cat, "equip": equip, **bio}

    def _pick_joint_fallback(self, source_id: str, joint_name: str, tier: int, banned_ids: set) -> dict:
        meta_map = self.deps["biomechanics_meta"]
        src = self._resolve_exercise_meta(source_id)
        pref_id = src.get("fallbackTier2") if tier >= 2 else src.get("fallbackTier1")
        cand = self._resolve_exercise_meta(pref_id) if pref_id and pref_id not in banned_ids else None

        if cand and joint_name and cand.get("jointStress", {}).get(joint_name, 1) >= 2 and tier >= 2:
            for cid in meta_map:
                if cid != source_id and cid not in banned_ids:
                    alt = self._resolve_exercise_meta(cid)
                    if alt["cat"] == src["cat"] and alt.get("jointStress", {}).get(joint_name, 1) <= 1:
                        cand = alt
                        break
        if not cand:
            for cid in meta_map:
                if cid != source_id and cid not in banned_ids:
                    alt = self._resolve_exercise_meta(cid)
                    if alt["cat"] == src["cat"] and alt.get("stabilityRequirement") == "low":
                        cand = alt
                        break
        return cand or src

    def _enforce_uid(self, requested_uid: str, auth_ctx: dict) -> str:
        enforce_fn = self.deps["enforce_user_isolation"]
        sess_uid = (auth_ctx or {}).get("sessionUserId") or ""
        headers = (auth_ctx or {}).get("headers") or {}
        target_uid, status, err = enforce_fn(sess_uid, requested_uid, headers)
        if err:
            raise MCPRpcError(FORBIDDEN_SCOPE, err, {"httpStatus": status})
        return target_uid

    def _resolve_injected_uid(self, args: dict, auth_ctx: dict) -> str:
        """Read ONLY the server-injected user_id; never trust raw LLM-supplied userId."""
        injected = str((args or {}).get("_serverInjectedUserId") or "").strip()
        if injected:
            return injected
        return self._enforce_uid("", auth_ctx)

    def _optional_uid(self, auth_ctx: dict) -> str:
        """Resolve authenticated user_id when present; return '' for unauthenticated public KB resource discovery."""
        try:
            return self._enforce_uid("", auth_ctx or {})
        except MCPRpcError as exc:
            # Re-raise explicit cross-user spoofing attempts (403); allow unauthenticated 401 to inspect public kb:// only
            if (exc.data or {}).get("httpStatus") == 403:
                raise
            return ""

    # --- Concrete Deterministic Tool Implementations ---

    def _tool_get_holistic_readiness(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        norm_muscle = str(args.get("targetMuscleGroup") or "legs").lower()
        profile = self.deps["get_coach_memory_profile"](uid)
        bundle = self.deps["fetch_user_context_bundle"](uid)

        db_rec = self.deps["get_today_recovery"](uid) if callable(self.deps.get("get_today_recovery")) else None
        db_nut = self.deps["get_today_nutrition"](uid) if callable(self.deps.get("get_today_nutrition")) else None

        baseline_sleep = float((profile.get("recoveryBaseline") or {}).get("avgSleepHours") or 7.5)
        if args.get("sleepHours") is not None:
            sleep_hours = float(args["sleepHours"])
        elif db_rec and db_rec.get("sleepHours") is not None:
            sleep_hours = float(db_rec["sleepHours"])
        else:
            sleep_hours = baseline_sleep

        if args.get("sleepQuality") is not None:
            sleep_quality = int(args["sleepQuality"])
        elif db_rec and db_rec.get("sleepQuality") is not None:
            sleep_quality = int(db_rec["sleepQuality"])
        else:
            sleep_quality = 3

        if args.get("proteinRatio") is not None:
            protein_ratio = float(args["proteinRatio"])
        elif db_nut and db_nut.get("proteinTarget", 0) > 0:
            protein_ratio = float(db_nut["proteinConsumed"]) / float(db_nut["proteinTarget"])
        else:
            protein_ratio = 1.0

        if args.get("calRatio") is not None:
            cal_ratio = float(args["calRatio"])
        elif db_nut and db_nut.get("targetCalories", 0) > 0:
            cal_ratio = float(db_nut["consumedCalories"]) / float(db_nut["targetCalories"])
        else:
            cal_ratio = 1.0

        tonnage_7d = float(args.get("tonnage7d") or 0)
        muscle_hours = float(args["muscleHoursSinceLast"]) if args.get("muscleHoursSinceLast") is not None else 72.0

        # If snapshots have sleep/fatigue signal and caller did not supply sleepHours explicitly
        if args.get("sleepHours") is None and not (db_rec and db_rec.get("sleepHours") is not None) and bundle.get("snapshots"):
            latest_rec = str(bundle["snapshots"][0].get("recovery_summary") or "")
            if "低" in latest_rec or "疲勞" in latest_rec:
                sleep_hours = min(sleep_hours, 5.5)

        factor = 0.95
        if sleep_hours >= 7.5:
            factor += 0.06
        elif sleep_hours >= 7.0:
            factor += 0.02
        elif sleep_hours < 5.0:
            factor -= 0.23
        elif sleep_hours < 6.0:
            factor -= 0.15
        else:
            factor -= 0.06

        factor += (sleep_quality - 3) * 0.025
        if protein_ratio >= 0.80 and cal_ratio >= 0.70:
            factor += 0.03
        elif protein_ratio < 0.45:
            factor -= 0.07

        rec_speed = ((profile.get("recoveryBaseline") or {}).get("muscleRecoverySpeed") or {}).get(norm_muscle, "normal")
        min_recover_hrs = 56 if rec_speed == "slow" else (36 if rec_speed == "fast" else 48)
        if muscle_hours < 24:
            factor -= 0.14
        elif muscle_hours < min_recover_hrs:
            factor -= 0.05
        else:
            factor += 0.02

        factor = max(0.70, min(1.05, round(factor, 2)))
        explicit_score = args.get("readinessScore")
        if explicit_score is None and db_rec and db_rec.get("readinessScore") is not None:
            explicit_score = db_rec["readinessScore"]
        if explicit_score is not None and float(explicit_score) < 60 and factor > 0.78:
            factor = 0.76
        score_100 = int(round(explicit_score)) if explicit_score is not None else int(
            round(max(40, min(100, ((factor - 0.70) / 0.35) * 55 + 45)))
        )

        if factor < 0.80:
            mode = "high_fatigue_deload"
            risk_note = f"高度疲勞（睡眠 {sleep_hours}h，蛋白質達標率 {round(protein_ratio * 100)}%）：啟動減量保護，駁回加重量 PR、鎖定原重量並削減 30% 組數，組間休息延長 +30 秒以防垃圾容量受傷。"
        elif factor < 0.95:
            mode = "mild_fatigue"
            risk_note = f"輕度疲勞（睡眠 {sleep_hours}h）：鎖定重量不加磅，目標次數微調減 1–2 下確保動作標準度。"
        else:
            mode = "optimal"
            risk_note = f"近 7 日訓練量 {round(tonnage_7d)}kg，恢復充沛，可執行標準 8–12 下雙重漸進。"

        return {
            "success": True,
            "userId": uid,
            "targetMuscleGroup": norm_muscle,
            "readinessFactor": factor,
            "readinessScore": score_100,
            "sleepHours": sleep_hours,
            "proteinRatio": round(protein_ratio, 2),
            "calRatio": round(cal_ratio, 2),
            "tonnage7d": round(tonnage_7d),
            "mode": mode,
            "riskNote": risk_note,
            "system2Intervened": factor < 0.80,
        }

    def _tool_compute_double_progression(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        profile = self.deps["get_coach_memory_profile"](uid)
        bundle = self.deps["fetch_user_context_bundle"](uid)
        memories = bundle.get("memories") or []
        mem_keys = {str(m.get("mem_key") or "").lower() for m in memories}
        mem_text = " ".join(str(m.get("content") or "") for m in memories)

        banned_ids = {
            e.get("exerciseId")
            for e in (profile.get("episodicExceptions") or [])
            if isinstance(e, dict) and e.get("rule") == "ban" and e.get("exerciseId")
        }

        meta = self._resolve_exercise_meta(args.get("exerciseId", "bp"))
        swapped_from = None
        injury_guard_triggered = False

        if meta["id"] in banned_ids:
            swapped_from = meta["name"]
            meta = self._pick_joint_fallback(meta["id"], "", 2, banned_ids)
            injury_guard_triggered = True

        # Check chronic/mild shoulder, wrist, or other joint injury history -> swap high-shear movements to low-shear alternatives
        injured_joints = {
            str(j.get("joint") or "").strip()
            for j in ((profile.get("anthropometrics") or {}).get("injuryHistory") or [])
            if isinstance(j, dict) and j.get("joint")
        }
        if "shoulder_pain" in mem_keys or any(k in mem_text for k in ("左肩", "右肩", "肩舊患", "肩關節", "肩痛", "肩膀痛")):
            injured_joints.add("shoulder")
        if "lower_back" in mem_keys or any(k in mem_text for k in ("下背痛", "腰痛", "腰椎")):
            injured_joints.add("lowerBack")
        if "knee_pain" in mem_keys or any(k in mem_text for k in ("膝蓋痛", "膝痛")):
            injured_joints.add("knee")
        if "wrist_pain" in mem_keys or any(k in mem_text for k in ("手腕痛", "手腕容易疼痛", "做槓鈴臥推會痛", "折腕")):
            injured_joints.add("wrist")

        for inj_joint in ("shoulder", "lowerBack", "knee", "elbow", "wrist"):
            if inj_joint in injured_joints and (meta.get("jointStress") or {}).get(inj_joint, 1) >= 3:
                alt = self._pick_joint_fallback(meta["id"], inj_joint, 2, banned_ids)
                if alt and alt["id"] != meta["id"]:
                    swapped_from = swapped_from or meta["name"]
                    meta = alt
                    injury_guard_triggered = True
                    break

        rf_in = args.get("readinessScore")
        if rf_in is not None:
            r_val = float(rf_in)
            rf = max(0.70, min(1.05, round(0.70 + ((r_val - 40.0) / 60.0) * 0.35, 2) if r_val > 1.5 else r_val))
        else:
            rf = self._tool_get_holistic_readiness({"_serverInjectedUserId": uid, "targetMuscleGroup": meta["cat"]}, auth_ctx)["readinessFactor"]

        default_w = 0.0 if meta["equip"] == "bodyweight" else (14.0 if meta["equip"] == "dumbbell" else 50.0)
        base_weight = float(args["baseWeight"]) if args.get("baseWeight") is not None else default_w
        base_reps = int(args["baseReps"]) if args.get("baseReps") is not None else 10
        planned_sets = int(args["plannedSets"]) if args.get("plannedSets") is not None else 4
        active_muscle_sets = int(args.get("activeMuscleSets") or 0)
        remaining_cap = max(0, JUNK_VOLUME_CAP - max(0, active_muscle_sets - planned_sets))

        target_weight = base_weight
        target_reps = [8, 12]
        target_sets = min(planned_sets, max(2, remaining_cap or planned_sets))
        rest_seconds = 150 if meta.get("stabilityRequirement") == "high" else (90 if meta.get("stabilityRequirement") == "low" else 120)

        is_lower = meta["cat"] == "legs" or meta.get("movementPattern") in ("squat", "hinge")
        step_kg = 1.25 if meta["equip"] == "dumbbell" else 2.5
        system2_intervened = injury_guard_triggered
        weight_locked = False
        pr_rejected = False
        volume_reduction_pct = 0

        if rf >= 0.95:
            if args.get("allTopRep12") and meta["equip"] != "bodyweight":
                step = 5.0 if (is_lower and meta["equip"] == "barbell" and base_weight >= 60) else (2.5 if is_lower else step_kg)
                target_weight = round((base_weight + step) * 2) / 2
                target_reps = [8, 8]
                mode = "double_progression_load_up"
                reason = f"準備度極佳（{rf}）且上次穩達 12 下，自動加磅至 {target_weight}kg，次數重設 8 下。"
            else:
                next_r = min(12, max(8, base_reps))
                target_reps = [next_r, 12]
                mode = "double_progression_rep_build"
                reason = f"準備度極佳（{rf}），執行 8–12 下雙重漸進，維持 {target_weight}kg 推進次數至 12 下。"
        elif rf >= 0.80:
            low_r = max(8, min(10, base_reps - 2))
            high_r = max(low_r, min(11, base_reps - 1))
            target_reps = [low_r, high_r]
            mode = "mild_fatigue_lock_weight"
            weight_locked = True
            reason = f"輕度疲勞（{rf}），鎖死重量維持 {target_weight}kg 不加磅，目標下調至 {low_r}–{high_r} 下。"
        else:
            target_sets = max(2, int(round(planned_sets * 0.70)))
            if planned_sets >= 3 and target_sets >= planned_sets:
                target_sets = planned_sets - 1
            volume_reduction_pct = round((1.0 - (target_sets / float(planned_sets))) * 100) if planned_sets > 0 else 30
            target_reps = [8, min(12, max(8, min(10, base_reps)))]
            rest_seconds += 30
            mode = "high_fatigue_deload"
            system2_intervened = True
            weight_locked = True
            pr_rejected = True
            reason = f"高度疲勞（{rf} < 0.80），System 2 護欄駁回加重量 PR：鎖定原重量 {target_weight}kg、組數由 {planned_sets} 組削減約 {volume_reduction_pct}% 至 {target_sets} 組，次數維持 {target_reps[0]}–{target_reps[1]} 下安全區間，休息延長至 {rest_seconds} 秒。"

        if injury_guard_triggered and swapped_from:
            reason = f"偵測關節保護史，已將高剪力「{swapped_from}」替換為低剪力【{meta['name']}】；" + reason

        for ex in profile.get("episodicExceptions") or []:
            if isinstance(ex, dict) and ex.get("exerciseId") == meta["id"] and ex.get("rule") == "cap_weight" and ex.get("maxWeightKg"):
                cap = float(ex["maxWeightKg"])
                if target_weight > cap:
                    target_weight = cap
                    system2_intervened = True
                    reason += f"（依個人記憶上限鎖定 <= {cap}kg）"

        gear_tips = []
        req_gear = any(isinstance(e, dict) and e.get("exerciseId") == meta["id"] and e.get("rule") == "require_gear" for e in (profile.get("episodicExceptions") or []))
        wrist_cm = (profile.get("anthropometrics") or {}).get("wristCircumferenceCm")
        slim_wrist = (
            (wrist_cm is not None and float(wrist_cm) <= 16.5)
            or ("small_frame" in mem_keys)
            or ("wrist_pain" in mem_keys)
            or any(k in mem_text for k in ("手腕較細", "手腕較幼", "骨架偏細"))
        )
        if "wrist_wraps" in (meta.get("gearRecommendations") or []) and (slim_wrist or req_gear):
            gear_tips.append("護腕（橫跨腕關節、槓壓掌根）")
        if "lifting_straps" in (meta.get("gearRecommendations") or []) and req_gear:
            gear_tips.append("拉力帶")

        return {
            "success": True,
            "userId": uid,
            "exerciseId": meta["id"],
            "exerciseName": meta["name"],
            "swappedFrom": swapped_from,
            "injuryGuardTriggered": injury_guard_triggered,
            "jointStress": meta.get("jointStress") or {},
            "primaryMuscle": (meta.get("primaryMuscles") or [meta["cat"]])[0],
            "baseWeight": base_weight,
            "targetWeight": target_weight,
            "targetReps": target_reps,
            "plannedSets": planned_sets,
            "sets": target_sets,
            "volumeReductionPct": volume_reduction_pct,
            "weightLocked": weight_locked,
            "prRejected": pr_rejected,
            "system2Intervened": system2_intervened,
            "restSeconds": rest_seconds,
            "readinessFactor": rf,
            "junkVolumeCap": JUNK_VOLUME_CAP,
            "junkVolumeBlocked": active_muscle_sets > JUNK_VOLUME_CAP,
            "gearTip": "、".join(gear_tips) or None,
            "mode": mode,
            "reason": reason,
        }

    def _tool_execute_joint_fallback(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        pain_level = float(args.get("painLevel", 4))
        joint_name = str(args.get("jointName") or "")
        tier = 2 if pain_level >= 4 else 1

        profile = self.deps["get_coach_memory_profile"](uid)
        banned_ids = {
            e.get("exerciseId")
            for e in (profile.get("episodicExceptions") or [])
            if isinstance(e, dict) and e.get("rule") == "ban" and e.get("exerciseId")
        }
        cur_meta = self._resolve_exercise_meta(args.get("exerciseId", "bp"))
        cand = self._pick_joint_fallback(cur_meta["id"], joint_name, tier, banned_ids)
        ratio = float(cur_meta.get("loadConversionRatio") or 1.0)
        old_w = float(args["currentWeight"]) if args.get("currentWeight") is not None else 40.0
        step = 1.0 if cand["equip"] == "dumbbell" else 2.5
        converted_w = 0.0 if cand["equip"] == "bodyweight" else max(step, round((old_w * ratio * (0.85 if tier == 2 else 0.92)) / step) * step)
        target_reps = [10, 12] if tier == 2 else [12, 15]

        memory_committed = False
        if tier >= 2 and cur_meta["id"] != cand["id"]:
            joint_labels = {"shoulder": "肩關節", "wrist": "手腕", "elbow": "手肘", "knee": "膝關節", "lowerBack": "下背"}
            j_zh = joint_labels.get(joint_name, "關節")
            self.deps["commit_episodic_exception"](uid, {
                "exerciseId": cur_meta["id"],
                "rule": "ban",
                "joint": joint_name or "joint",
                "severity": "chronic" if pain_level >= 6 else "mild",
                "reason": f"進行「{cur_meta['name']}」時{j_zh}不適（痛感 {pain_level}/10），改以【{cand['name']}】保護替代",
                "updatedAt": _now_iso(),
            })
            memory_committed = True

        db_updated = False
        if callable(self.deps.get("upsert_workout_exercise")):
            self.deps["upsert_workout_exercise"](
                user_id=uid,
                exercise_id=cand["id"],
                exercise_name=cand["name"],
                weight_kg=converted_w,
                sets=3,
                reps_min=target_reps[0],
                reps_max=target_reps[1],
                routine_name=f"Tier {tier} 關節降階替代（原：{cur_meta['name']}）",
                status="active",
                replaced_exercise_id=cur_meta["id"],
            )
            db_updated = True

        return {
            "success": True,
            "userId": uid,
            "tier": tier,
            "painLevel": pain_level,
            "jointName": joint_name,
            "previousExerciseId": cur_meta["id"],
            "previousExercise": cur_meta["name"],
            "swappedExerciseId": cand["id"],
            "swappedExercise": cand["name"],
            "convertedWeight": converted_w,
            "targetReps": target_reps,
            "loadConversionRatio": ratio,
            "memoryCommitted": memory_committed,
            "dbUpdated": db_updated,
            "system2Intervened": True,
            "message": f"Tier {tier} 關節降階：{cur_meta['name']} → {cand['name']} ({converted_w}kg × {target_reps[0]}–{target_reps[1]}下)",
        }

    def _tool_commit_episodic_memory(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        saved = self.deps["commit_episodic_exception"](uid, args.get("exceptionRule") or {})
        return {
            "success": True,
            "userId": saved.get("userId", uid),
            "exceptionsCount": len(saved.get("episodicExceptions") or []),
            "profile": saved,
            "dbUpdated": True,
            "message": "已將個人安全例外規則寫入隔離記憶庫 ✓",
        }

    def _tool_query_nutrition_status(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        bundle = self.deps["fetch_user_context_bundle"](uid)
        user = bundle.get("user") or {}
        goal = user.get("goal", "muscle")
        goal_label = "減脂期" if goal in ("fatloss", "cut") else ("維持期" if goal == "fitness" else "增肌期")

        db_nut = self.deps["get_today_nutrition"](uid) if callable(self.deps.get("get_today_nutrition")) else None

        arg_cal = float(args.get("consumedCalories") or 0)
        arg_prot = float(args.get("proteinConsumed") or 0)
        arg_t_cal = float(args.get("targetCalories") or 0)
        arg_t_prot = float(args.get("proteinTarget") or 0)
        arg_meals = [str(m) for m in (args.get("todayMealNames") or []) if m]

        if db_nut and (db_nut.get("mealCount", 0) > 0 or (arg_prot == 0 and arg_cal == 0)):
            consumed_cal = float(db_nut["consumedCalories"])
            prot_consumed = float(db_nut["proteinConsumed"])
            target_cal = float(db_nut["targetCalories"]) if arg_t_cal <= 0 else arg_t_cal
            prot_target = float(db_nut["proteinTarget"]) if arg_t_prot <= 0 else arg_t_prot
            meals = db_nut.get("mealNames") or arg_meals
        else:
            consumed_cal = arg_cal
            prot_consumed = arg_prot
            target_cal = arg_t_cal if arg_t_cal > 0 else float((db_nut or {}).get("targetCalories") or 2000)
            prot_target = arg_t_prot if arg_t_prot > 0 else float((db_nut or {}).get("proteinTarget") or 130)
            meals = arg_meals

        mem_txt = " ".join(str(m.get("content", "")) for m in bundle.get("memories") or [])
        restrictions = []
        if "不吃牛" in mem_txt or "no_beef" in mem_txt:
            restrictions.append("不吃牛")
        if "海鮮過敏" in mem_txt or "seafood" in mem_txt:
            restrictions.append("避開海鮮")
        if "乳糖" in mem_txt or "dairy" in mem_txt:
            restrictions.append("低乳糖／避乳製品")
        if "素食" in mem_txt or "vegetarian" in mem_txt:
            restrictions.append("素食偏好")

        gap_p = max(0, round(prot_target - prot_consumed))
        remain_cal = round(target_cal - consumed_cal)
        meal_part = f"（含 {'、'.join(meals[:3])}）" if meals else ""
        summary = (
            f"{goal_label}今日已攝取 {round(consumed_cal)} / {round(target_cal)} kcal{meal_part}，"
            f"蛋白質 {round(prot_consumed)}/{round(prot_target)}g"
        )
        constraint = f"蛋白質尚缺 {gap_p}g，建議補齊優質瘦蛋白" if gap_p > 0 else f"蛋白質已達標，剩餘熱量約 {remain_cal} kcal"
        if restrictions:
            constraint += f"（嚴格忌口：{'、'.join(restrictions)}）"

        return {
            "success": True,
            "userId": uid,
            "goalLabel": goal_label,
            "consumedCalories": round(consumed_cal),
            "targetCalories": round(target_cal),
            "remainingCalories": remain_cal,
            "proteinConsumed": round(prot_consumed),
            "proteinTarget": round(prot_target),
            "proteinGapG": gap_p,
            "proteinRatio": round(prot_consumed / prot_target, 2) if prot_target > 0 else 1.0,
            "calRatio": round(consumed_cal / target_cal, 2) if target_cal > 0 else 1.0,
            "restrictions": restrictions,
            "todayMealNames": meals,
            "summary": summary,
            "constraint": constraint,
        }

    def _tool_query_coach_rag(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        mems = self.deps["fetch_user_context_bundle"](uid).get("memories") or []
        role = normalize_agent_role((auth_ctx or {}).get("agentRole") or "SUPERVISOR_AGENT")
        top_k = int(args.get("topK") or 3)
        q = str(args.get("query") or "")
        sim_broken = bool(args.get("simulateBrokenBackend", False))
        diag_fn = self.deps.get("retrieve_rag_with_diagnostics")
        if callable(diag_fn):
            diag = diag_fn(
                q, mems, top_k=top_k, user_id=uid,
                agent_role=role, simulate_broken_backend=sim_broken,
            )
            hits = diag.get("results") or []
            warnings = diag.get("warnings") or []
            sources_queried = diag.get("sourcesQueried") or []
        else:
            try:
                hits = self.deps["retrieve_rag_knowledge"](q, mems, top_k=top_k, user_id=uid)
            except TypeError:
                hits = self.deps["retrieve_rag_knowledge"](q, mems, top_k=top_k)
            warnings = []
            sources_queried = []
        return {
            "success": True,
            "userId": uid,
            "agentRole": role,
            "query": args.get("query"),
            "results": hits,
            "titles": [h.get("title", "") for h in hits if h.get("title")],
            "uris": [h.get("uri", "") for h in hits if h.get("uri")],
            "warnings": warnings,
            "sourcesQueried": sources_queried,
        }

    def _tool_update_workout_plan(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        meta = self._resolve_exercise_meta(args.get("exerciseId", "bp"))
        weight_kg = float(args["weightKg"]) if args.get("weightKg") is not None else 50.0
        sets = int(args["sets"]) if args.get("sets") is not None else 4
        reps_min = int(args["repsMin"]) if args.get("repsMin") is not None else 8
        reps_max = int(args["repsMax"]) if args.get("repsMax") is not None else 12
        routine_name = str(args.get("routineName") or f"今日{meta['cat']}訓練").strip()
        status = str(args.get("status") or "active").strip()

        saved = None
        if callable(self.deps.get("upsert_workout_exercise")):
            saved = self.deps["upsert_workout_exercise"](
                user_id=uid,
                exercise_id=meta["id"],
                exercise_name=meta["name"],
                weight_kg=weight_kg,
                sets=sets,
                reps_min=reps_min,
                reps_max=reps_max,
                routine_name=routine_name,
                status=status,
            )
        return {
            "success": True,
            "dbUpdated": bool(saved),
            "recordId": saved.get("id") if isinstance(saved, dict) else None,
            "wasInsert": saved.get("wasInsert") if isinstance(saved, dict) else True,
            "previousSnapshot": saved.get("previousSnapshot") if isinstance(saved, dict) else None,
            "userId": uid,
            "exerciseId": meta["id"],
            "exerciseName": meta["name"],
            "weightKg": weight_kg,
            "sets": sets,
            "repsMin": reps_min,
            "repsMax": reps_max,
            "routineName": routine_name,
            "message": f"已更新訓練課表【{meta['name']}】為 {weight_kg}kg × {sets} 組 ✓",
        }

    def _tool_log_meal(self, args: dict, auth_ctx: dict) -> dict:
        uid = self._resolve_injected_uid(args, auth_ctx)
        meal_name = str(args.get("mealName") or "營養補給").strip()
        calories = float(args.get("calories") or 0)
        protein = float(args.get("protein") or 0)
        carbs = float(args.get("carbs") or 0)
        fat = float(args.get("fat") or 0)
        date_str = str(args.get("dateStr") or datetime.date.today().isoformat()).strip()

        saved = None
        if callable(self.deps.get("insert_user_meal")):
            saved = self.deps["insert_user_meal"](
                user_id=uid,
                date_str=date_str,
                meal_name=meal_name,
                calories=calories,
                protein=protein,
                carbs=carbs,
                fat=fat,
            )
        return {
            "success": True,
            "dbUpdated": bool(saved),
            "recordId": saved.get("id") if isinstance(saved, dict) else None,
            "dietLogId": saved.get("dietLogId") if isinstance(saved, dict) else None,
            "userId": uid,
            "dateStr": date_str,
            "mealName": meal_name,
            "calories": round(calories),
            "protein": round(protein),
            "carbs": round(carbs),
            "fat": round(fat),
            "message": f"已紀錄飲食【{meal_name}】（蛋白質 {round(protein)}g · {round(calories)} kcal）✓",
        }

    # --- Standard JSON-RPC 2.0 Method Dispatcher ---

    def handle_jsonrpc(self, request_obj, auth_ctx: dict = None):
        """Dispatch a JSON-RPC 2.0 single request or batch array synchronously."""
        if isinstance(request_obj, list):
            if not request_obj:
                return jsonrpc_error(None, INVALID_REQUEST, "Empty JSON-RPC batch")
            responses = [self._dispatch_single(item, auth_ctx) for item in request_obj]
            # Filter notifications (id is None and no error)
            non_notif = [r for r in responses if r is not None]
            return non_notif if non_notif else None
        return self._dispatch_single(request_obj, auth_ctx)

    async def handle_jsonrpc_async(self, request_obj, auth_ctx: dict = None):
        """Non-blocking coroutine wrapper enabling AsyncMCPClient cooperative multitasking."""
        await asyncio.sleep(0)
        return self.handle_jsonrpc(request_obj, auth_ctx)

    def _dispatch_single(self, req, auth_ctx: dict):
        if not isinstance(req, dict):
            return jsonrpc_error(None, INVALID_REQUEST, "Request must be a JSON object")
        req_id = req.get("id")
        if req.get("jsonrpc") != JSONRPC_VERSION or not isinstance(req.get("method"), str):
            return jsonrpc_error(req_id, INVALID_REQUEST, "Invalid JSON-RPC 2.0 envelope (requires jsonrpc='2.0' and string method)")

        method = req["method"]
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return jsonrpc_error(req_id, INVALID_PARAMS, "JSON-RPC params must be an object")

        raw_role = params.get("agentRole") or ((auth_ctx or {}).get("agentRole")) or "SUPERVISOR_AGENT"
        role = normalize_agent_role(raw_role)

        try:
            if method == "initialize":
                res = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": True},
                        "resources": {"subscribe": False, "listChanged": True},
                    },
                    "serverInfo": {"name": "holdon-coach-mcp", "version": "1.2.0"},
                    "agentRole": role,
                }
                return None if req_id is None else jsonrpc_result(req_id, res)

            if method == "notifications/initialized":
                return None

            if method == "resources/list":
                list_fn = self.deps.get("list_mcp_resources")
                if not callable(list_fn):
                    return jsonrpc_result(req_id, {"resources": [], "agentRole": role})
                uid = self._optional_uid(auth_ctx or {})
                resources = list_fn(user_id=uid, agent_role=role)
                return jsonrpc_result(req_id, {"resources": resources, "agentRole": role})

            if method == "resources/read":
                read_fn = self.deps.get("read_mcp_resource")
                if not callable(read_fn):
                    return jsonrpc_error(req_id, METHOD_NOT_FOUND, "resources/read provider not registered")
                uri = str(params.get("uri") or "").strip()
                if not uri:
                    return jsonrpc_error(req_id, INVALID_PARAMS, "Missing required parameter: uri")
                uid = self._optional_uid(auth_ctx or {})
                content_obj = read_fn(uri, user_id=uid, agent_role=role)
                return jsonrpc_result(req_id, {"contents": [content_obj], "agentRole": role})

            if method == "tools/list":
                allowed = self.get_allowed_tool_names(role)
                scoped_tools = [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": t["inputSchema"],
                    }
                    for name, t in self.tools.items()
                    if name in allowed
                ]
                return jsonrpc_result(req_id, {"tools": scoped_tools, "agentRole": role})

            if method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if not tool_name or tool_name not in self.tools:
                    return jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Unknown MCP tool: {tool_name}")

                # Enforce Least-Privilege Tool Scoping at protocol boundary
                allowed = self.get_allowed_tool_names(role)
                if tool_name not in allowed:
                    return jsonrpc_error(
                        req_id,
                        FORBIDDEN_SCOPE,
                        f"Least-Privilege violation: role '{role}' cannot invoke '{tool_name}'",
                        {"agentRole": role, "allowedTools": sorted(allowed)},
                    )

                tool_def = self.tools[tool_name]
                if not isinstance(arguments, dict):
                    raise MCPRpcError(INVALID_PARAMS, "Tool arguments must be a JSON object")

                # Server-Injected Context Enforcement:
                # 1. If a caller attempts to pass userId/user_id, verify it matches the authenticated session (reject spoofing with -32003).
                # 2. Strip any caller-supplied userId/user_id and hard-inject current_user_id from the verified Session.
                rogue_uid = str(arguments.get("userId") or arguments.get("user_id") or "").strip()
                verified_uid = self._enforce_uid(rogue_uid, auth_ctx or {})
                clean_args = {k: v for k, v in arguments.items() if k not in ("userId", "user_id", "_serverInjectedUserId")}
                validate_against_schema(tool_def["inputSchema"], clean_args)
                injected_args = {**clean_args, "_serverInjectedUserId": verified_uid}
                payload = tool_def["handler"](injected_args, auth_ctx or {})
                return jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": str(payload.get("riskNote") or payload.get("reason") or payload.get("message") or payload.get("constraint") or tool_name)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )

            return jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

        except MCPRpcError as rpc_err:
            return jsonrpc_error(req_id, rpc_err.code, rpc_err.message, rpc_err.data)
        except Exception as exc:
            return jsonrpc_error(req_id, TOOL_EXECUTION_ERROR, f"MCP tool execution failed: {exc}")


class AsyncMCPClient:
    """
    Shared asynchronous MCP Client using request-ID `_pending_futures` multiplexing
    and cooperative concurrent `asyncio.gather()` tool dispatch (Week 11 Slide 46-48).
    """

    def __init__(self, server: HoldOnMCPServer, auth_ctx: dict = None):
        self.server = server
        self.auth_ctx = auth_ctx or {}
        self._pending_futures: dict[str, asyncio.Future] = {}
        self._calls_trace: list[dict] = []

    async def send_request(self, method: str, params: dict = None, agent_role: str = "SUPERVISOR_AGENT", timeout_s: float = 5.0) -> dict:
        loop = asyncio.get_running_loop()
        req_id = str(uuid.uuid4())[:12]
        fut = loop.create_future()
        self._pending_futures[req_id] = fut

        req_payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id,
            "method": method,
            "params": {**(params or {}), "agentRole": agent_role},
        }
        ctx = {**self.auth_ctx, "agentRole": agent_role}

        async def _dispatch():
            t0 = time.perf_counter()
            try:
                resp = await self.server.handle_jsonrpc_async(req_payload, ctx)
                target_fut = self._pending_futures.pop(resp.get("id") or req_id, None)
                if target_fut and not target_fut.done():
                    target_fut.set_result((resp, round((time.perf_counter() - t0) * 1000, 2)))
            except Exception as exc:
                target_fut = self._pending_futures.pop(req_id, None)
                if target_fut and not target_fut.done():
                    target_fut.set_exception(exc)

        asyncio.create_task(_dispatch())
        try:
            resp, latency_ms = await asyncio.wait_for(fut, timeout=timeout_s)
        finally:
            self._pending_futures.pop(req_id, None)

        if "error" in resp:
            err = resp["error"]
            raise MCPRpcError(err.get("code", TOOL_EXECUTION_ERROR), err.get("message", "MCP RPC error"), err.get("data"))

        self._calls_trace.append({
            "id": req_id,
            "role": normalize_agent_role(agent_role),
            "method": method,
            "tool": (params or {}).get("name"),
            "latencyMs": latency_ms,
        })
        return resp["result"]

    async def list_tools(self, agent_role: str) -> list:
        res = await self.send_request("tools/list", {}, agent_role=agent_role)
        return res.get("tools", [])

    async def list_resources(self, agent_role: str) -> list:
        res = await self.send_request("resources/list", {}, agent_role=agent_role)
        return res.get("resources", [])

    async def read_resource(self, uri: str, agent_role: str) -> dict:
        res = await self.send_request("resources/read", {"uri": uri}, agent_role=agent_role)
        contents = res.get("contents") or []
        return contents[0] if contents else {}

    async def call_tool(self, tool_name: str, arguments: dict, agent_role: str) -> dict:
        res = await self.send_request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            agent_role=agent_role,
        )
        return res.get("structuredContent") or {}


def infer_exercise_id_from_text(text: str, workout_ctx: dict, saved_routines: list) -> str:
    low = (text or "").lower()
    # Explicit exercise mention in text takes priority over background workout unless text has no exercise mention
    for kw, ex_id in KEYWORD_TO_EXERCISE_ID:
        if kw in low:
            return ex_id
    if isinstance(workout_ctx, dict) and workout_ctx.get("inWorkout") and workout_ctx.get("exerciseId"):
        return str(workout_ctx["exerciseId"])
    if isinstance(workout_ctx, dict) and workout_ctx.get("exerciseName"):
        wn = str(workout_ctx["exerciseName"]).lower()
        for kw, ex_id in KEYWORD_TO_EXERCISE_ID:
            if kw in wn:
                return ex_id
    return "bp"


def extract_joint_and_pain(text: str) -> tuple:
    t = str(text or "")
    joint_name = ""
    if re.search(r"手腕|腕|wrist", t, re.I):
        joint_name = "wrist"
    elif re.search(r"肩|膊頭|前三角|shoulder", t, re.I):
        joint_name = "shoulder"
    elif re.search(r"手肘|肘|elbow", t, re.I):
        joint_name = "elbow"
    elif re.search(r"膝|膝蓋|膝頭|knee", t, re.I):
        joint_name = "knee"
    elif re.search(r"下背|腰|腰椎|lumbar|lower\s*back", t, re.I):
        joint_name = "lowerBack"

    pain_level = None
    score_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*10|分)", t)
    if score_m:
        pain_level = min(10.0, max(1.0, float(score_m.group(1))))
    elif re.search(r"刺痛|劇痛|好痛|很痛|尖銳|發炎|受不了|頂唔住|做唔到|sharp|severe", t, re.I):
        pain_level = 6.0
    elif re.search(r"輕微|一點|少少|微痠|微緊|緊繃|有啲緊|有點緊|mild|tight", t, re.I):
        pain_level = 2.0
    elif re.search(r"怪怪地|怪怪的|卡卡", t, re.I):
        pain_level = 3.0
    elif joint_name and re.search(r"會痛|就痛|容易痛|好易痛|手腕痛|肩痛|膝痛|腰痛|肘痛|酸|痠|唔舒服|不舒服|(?:做|推|拉|練|蹲).{0,14}(?:痛|唔舒服|不適)|(?:幼|細).{0,16}(?:痛|唔舒服|不適)", t, re.I):
        pain_level = 5.0
    return joint_name, pain_level


def check_diagnostic_ambiguity(text: str, in_workout: bool = False) -> dict | None:
    t = str(text or "").strip()
    if not t:
        return None
    # Skip explicit refusal/rest statements
    if re.search(r"不去|不練|唔去|唔練|算了|算啦|休息一天|休一天|先休|唔操", t):
        return None
    joint_name, pain_level = extract_joint_and_pain(t)
    mentions_pain = bool(re.search(r"痛|刺痛|拉傷|劇痛|受傷|拉親|酸|痠|hurt|pain|ache", t, re.I))
    if mentions_pain and joint_name and pain_level is not None:
        return None  # Clear joint pain -> proceed directly to Two-Tier Fallback

    if mentions_pain and (not joint_name or pain_level is None):
        return {
            "type": "ambiguous_pain",
            "question_zh": "先別急著改課表——請問你現在是哪個關節部位不適，感覺是輕微緊繃（1–3分）還是明顯刺痛（4分以上）？",
            "question_yue": "先唔好急住亂改課表——你而家係邊個關節位唔舒服，係輕微緊繃定係尖銳刺痛？",
            "question_en": "Before changing your plan—which specific joint feels uncomfortable, and is it mild tightness (1–3) or sharp pain (4+)?",
        }

    mentions_vague_state = bool(re.search(
        r"好唔妥|唔妥|冇乜力|冇力|沒力|沒精神|冇精神|唔太舒服|不太舒服|唔舒服|不舒服|頭暈|好暈|暈|狀態好差|怪怪地|怪怪的|好眼瞓|feel off|no energy|so tired|dizzy",
        t, re.I
    ))
    has_specific_cause_or_action = bool(re.search(
        r"睡|瞓|小時|個鐘|蛋白質|大卡|kcal|drop|減到|減返|改成|改做|換|PR|大重量|\d+\s*(?:kg|公斤|組|sets?)",
        t, re.I
    ))
    if mentions_vague_state and not has_specific_cause_or_action and len(t) <= 40:
        return {
            "type": "ambiguous_fatigue",
            "question_zh": "先別急著亂改課表——你現在覺得狀態不對、沒力，主要是昨晚沒睡好／沒吃夠精神差，還是特定關節或肌群有不適感？",
            "question_yue": "先唔好急住亂改課表——你而家覺得個人唔妥冇乜力，主要係尋晚唔夠瞓定血糖低，定係有邊個部位痠痛唔舒服？",
            "question_en": "Before modifying your sets—is this low energy mostly from poor sleep/low fuel, or are you feeling specific muscle soreness or joint discomfort?",
        }
    return None


def parse_explicit_workout_mutation(text: str, workout_ctx: dict, saved_routines: list) -> dict | None:
    t = str(text or "").strip()
    if not t:
        return None
    # Match explicit target weight (e.g., "Drop 返去 65kg", "減返去 65kg", "改成 65kg", "調到 65公斤")
    w_match = re.search(
        r"(?:drop\s*(?:返去|到|至|to)?|減(?:返去|到|至)|降(?:返去|到|至)|改(?:成|為|做|返去)|調(?:整)?(?:成|為|到|去)|set\s*to)\s*(\d+(?:\.\d+)?)\s*(?:kg|公斤|磅)?",
        t, re.I
    )
    sets_match = re.search(r"(?:做|改做|改成|調成|do)?\s*(\d{1,2})\s*(?:sets?|組)", t, re.I)
    if not w_match and not sets_match:
        return None
    # Avoid triggering on pure questions without imperative adjustment
    if not w_match and re.search(r"幾多|多少|\?|？", t) and not re.search(r"幫我|改|做\s*\d+\s*(?:sets?|組)", t, re.I):
        return None

    ex_id = infer_exercise_id_from_text(t, workout_ctx, saved_routines)
    weight_kg = float(w_match.group(1)) if w_match else None
    sets_val = int(sets_match.group(1)) if sets_match else None
    if weight_kg is None and sets_val is None:
        return None
    return {
        "exerciseId": ex_id,
        "weightKg": weight_kg if weight_kg is not None else float((workout_ctx or {}).get("weight") or 50.0),
        "sets": sets_val if sets_val is not None else int((workout_ctx or {}).get("sets") or 4),
    }


def parse_explicit_meal_log(text: str) -> dict | None:
    t = str(text or "").strip()
    if not t:
        return None
    # Skip questions / hypotheticals
    if re.search(r"嗎|呢|可以|行不行|好不好|夠不夠|夠唔夠|\?|？", t):
        return None
    has_log_cue = bool(re.search(r"記低|記錄|記下|記帳|補登|剛吃|剛喝|剛剛吃|剛剛喝|吃了|喝了|食咗|飲咗|log\s*(?:my|a)?", t, re.I))
    if not has_log_cue:
        return None
    # Known common fitness drinks / meals with realistic deterministic defaults if exact grams not spoken
    prot_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|克)\s*蛋白|蛋白(?:質)?\s*(\d+(?:\.\d+)?)\s*(?:g|克)?", t, re.I)
    cal_m = re.search(r"(\d{2,4})\s*(?:kcal|大卡|卡)", t, re.I)

    if re.search(r"protein\s*shake|蛋白粉|乳清|奶昔|shake", t, re.I):
        prot = float(prot_m.group(1) or prot_m.group(2)) if prot_m else 25.0
        cal = float(cal_m.group(1)) if cal_m else 120.0
        return {"mealName": "Protein Shake (乳清蛋白)", "calories": cal, "protein": prot, "carbs": 3.0, "fat": 1.0}
    if re.search(r"雞胸|chicken\s*breast", t, re.I):
        prot = float(prot_m.group(1) or prot_m.group(2)) if prot_m else 32.0
        cal = float(cal_m.group(1)) if cal_m else 190.0
        return {"mealName": "雞胸肉", "calories": cal, "protein": prot, "carbs": 2.0, "fat": 4.0}
    if cal_m or prot_m:
        prot = float(prot_m.group(1) or prot_m.group(2)) if prot_m else round(float(cal_m.group(1)) * 0.08)
        cal = float(cal_m.group(1)) if cal_m else round(prot * 6)
        return {"mealName": "飲食紀錄餐點", "calories": cal, "protein": prot, "carbs": 20.0, "fat": 8.0}
    return None


async def orchestrate_with_mcp_async(
    server: HoldOnMCPServer,
    user_id: str,
    user_message: str,
    agent_role: str,
    runtime_context: dict,
    headers: dict = None,
    semantic_intent: dict = None,
    output_lang: str = "zh",
    on_progress=None,
) -> dict:
    """
    Concurrent multi-agent MCP pre-orchestration:
    1. Enforces System 2 Diagnose-First Hold & Two-Tier Joint Safety Fallback.
    2. Discovers Least-Privilege scoped tools per agent role via parallel `tools/list`.
    3. Fans out independent specialist assessments (`RECOVERY_AGENT`, `DIET_AGENT`, `TRAINING_AGENT`, `RAG`) concurrently via `asyncio.gather`.
    4. Synthesizes `TRAINING_AGENT` Double Progression prescription & compound DB writes.
    5. Emits real-time `on_progress` events for SSE `MULTI_AI_SYNC` streaming.
    """
    t_start = time.perf_counter()
    norm_role = normalize_agent_role(agent_role)
    auth_ctx = {"sessionUserId": user_id, "headers": headers or {}}
    client = AsyncMCPClient(server, auth_ctx=auth_ctx)
    is_en = str(output_lang or "zh").strip().lower().startswith("en")

    async def _emit_progress(phase: str, agents: list, zh_text: str, en_text: str):
        if on_progress is None:
            return
        try:
            payload = {
                "phase": phase,
                "agents": agents,
                "text": en_text if is_en else zh_text,
                "elapsedMs": round((time.perf_counter() - t_start) * 1000, 1),
            }
            res = on_progress(payload)
            if asyncio.iscoroutine(res):
                await res
        except Exception:
            pass

    ctx = runtime_context if isinstance(runtime_context, dict) else {}
    rec_today = ctx.get("recoveryToday") if isinstance(ctx.get("recoveryToday"), dict) else {}
    nut_sum = ctx.get("nutritionToday") if isinstance(ctx.get("nutritionToday"), dict) else {}
    macros = nut_sum.get("macros") if isinstance(nut_sum.get("macros"), dict) else {}
    prot_obj = macros.get("protein") if isinstance(macros.get("protein"), dict) else {}
    prot_consumed = float(prot_obj.get("consumed") or 0)
    prot_target = float(prot_obj.get("target") or 0)
    cal_consumed = float(nut_sum.get("consumedCalories") or 0)
    cal_target = float(nut_sum.get("targetCalories") or 0)
    workout_ctx = ctx.get("workout") if isinstance(ctx.get("workout"), dict) else {}
    saved_routines = ctx.get("savedRoutines") if isinstance(ctx.get("savedRoutines"), list) else []
    today_meals = ctx.get("todayMeals") if isinstance(ctx.get("todayMeals"), list) else []
    recent_workouts = ctx.get("recentWorkouts") if isinstance(ctx.get("recentWorkouts"), list) else []
    tonnage_7d = sum(float(w.get("totalVolume") or 0) for w in recent_workouts if isinstance(w, dict))

    # Hydrate missing context from authoritative SQLite tables
    db_rec = server.deps["get_today_recovery"](user_id) if callable(server.deps.get("get_today_recovery")) else None
    db_nut = server.deps["get_today_nutrition"](user_id) if callable(server.deps.get("get_today_nutrition")) else None

    if db_rec:
        if rec_today.get("sleepHours") is None and db_rec.get("sleepHours") is not None:
            rec_today = {**rec_today, "sleepHours": db_rec["sleepHours"]}
        if rec_today.get("readinessScore") is None and db_rec.get("readinessScore") is not None:
            rec_today = {**rec_today, "readinessScore": db_rec["readinessScore"]}
    if db_nut and (db_nut.get("mealCount", 0) > 0 or prot_consumed == 0):
        prot_consumed = float(db_nut["proteinConsumed"])
        cal_consumed = float(db_nut["consumedCalories"])
        if prot_target <= 0:
            prot_target = float(db_nut["proteinTarget"])
        if cal_target <= 0:
            cal_target = float(db_nut["targetCalories"])
    if prot_target <= 0:
        prot_target = 130.0
    if cal_target <= 0:
        cal_target = 2000.0

    sem = semantic_intent if isinstance(semantic_intent, dict) else {}
    intent_name = str(sem.get("intent") or "GENERAL_CHAT").upper()

    # Phase 0A: Diagnose-First Ambiguity Hold (never mutate workout before clarifying!)
    in_workout_flag = bool(workout_ctx.get("inWorkout"))
    diag_amb = check_diagnostic_ambiguity(user_message, in_workout=in_workout_flag)
    if diag_amb and (in_workout_flag or intent_name != "SKIP_OR_REST"):
        return {
            "briefs": [{
                "roleKey": "recovery",
                "agentLabel": "先診斷・後處方 (System 2)",
                "summary": "偵測到模糊不適或疲勞狀態，已鎖定課表暫不修改",
                "constraint": "僅反問單一診斷問題，未經學員確認前禁止修改重量、組數或動作",
            }],
            "mcpPrescription": None,
            "jointFallback": None,
            "workoutUpdate": None,
            "mealLogged": None,
            "nutritionStatus": None,
            "diagnosticHold": diag_amb,
            "system2Intervened": True,
            "multiAiSyncTriggered": False,
            "triggeredAgents": ["supervisor", "recovery"],
            "mcpToolsCalled": [],
            "mcpWriteSuccess": None,
            "ragTitles": [],
            "telemetry": {
                "protocol": "JSON-RPC 2.0",
                "transport": "System 2 Diagnose-First Guard",
                "elapsedMs": round((time.perf_counter() - t_start) * 1000, 2),
                "parallelTasks": 0,
                "scopedToolsByRole": {},
                "calls": [],
                "system2Intervened": True,
                "multiAiSyncTriggered": False,
                "triggeredAgents": ["supervisor", "recovery"],
                "mcpToolsCalled": [],
                "mcpWriteSuccess": None,
            },
        }

    # Phase 0B: Detect Clear Joint Pain, Compound Workout Mutation & Meal Log
    dec_sig = sem.get("decisionSignals") if isinstance(sem.get("decisionSignals"), dict) else {}
    joint_name, pain_level = extract_joint_and_pain(user_message)
    if not joint_name and dec_sig.get("has_joint_pain"):
        area_map = {"wrist": "wrist", "shoulder": "shoulder", "elbow": "elbow", "lower_back": "lowerBack", "knee": "knee"}
        mapped_area = area_map.get(str(dec_sig.get("pain_area") or "").lower(), "")
        if mapped_area:
            joint_name = mapped_area
    if joint_name and pain_level is None and dec_sig.get("has_joint_pain"):
        pain_level = 4
    has_clear_joint_pain = bool(
        (joint_name and pain_level is not None and re.search(r"痛|刺痛|拉傷|扭傷|劇痛|唔舒服|不舒服|做唔到|緊繃|酸|痠|hurt|pain|ache", user_message or "", re.I))
        or (dec_sig.get("has_joint_pain") and joint_name)
    )
    explicit_workout_mut = parse_explicit_workout_mutation(user_message, workout_ctx, saved_routines)
    explicit_meal_log = parse_explicit_meal_log(user_message)

    target_ex_id = infer_exercise_id_from_text(user_message, workout_ctx, saved_routines)
    target_muscle = EXERCISE_CATALOG_INFO.get(target_ex_id, ("", "legs", ""))[1]

    req_rx = (
        (bool(sem.get("requires_prescription", False)) and intent_name in ("CREATE_WORKOUT", "MODIFY_ACTIVE_WORKOUT"))
        or bool(dec_sig.get("needs_mcp_calculation", False))
        or has_clear_joint_pain
        or (explicit_workout_mut is not None)
    )

    is_heavy_pr_req = bool(re.search(r"PR|大重量|衝重|破紀錄|加磅|加重|極限|1RM", user_message or "", re.I))
    has_low_protein = prot_target > 0 and (prot_consumed / prot_target) < 0.60
    has_sleep_deficit = (
        (isinstance(rec_today.get("sleepHours"), (int, float)) and float(rec_today["sleepHours"]) < 6.0)
        or bool(dec_sig.get("has_fatigue_signal", False))
    )

    include_recovery = (
        intent_name in ("SKIP_OR_REST", "CREATE_WORKOUT", "MODIFY_ACTIVE_WORKOUT")
        or norm_role == "RECOVERY_AGENT"
        or has_clear_joint_pain
        or has_sleep_deficit
        or bool(dec_sig.get("has_fatigue_signal", False))
    )
    include_diet = (
        (intent_name == "LOG_MEAL")
        or (norm_role == "DIET_AGENT")
        or (explicit_meal_log is not None)
        or bool(dec_sig.get("has_low_appetite", False))
        or (req_rx and (has_low_protein or is_heavy_pr_req or (db_nut and db_nut.get("mealCount", 0) > 0)))
    )
    include_training = req_rx and norm_role in ("SUPERVISOR_AGENT", "TRAINING_AGENT")

    degradation_warnings = []

    # Step 1: Parallel Least-Privilege Tool & Resource Discovery (tools/list + resources/list)
    disc_roles = ["SUPERVISOR_AGENT"]
    if include_recovery:
        disc_roles.append("RECOVERY_AGENT")
    if include_diet and "DIET_AGENT" not in disc_roles:
        disc_roles.append("DIET_AGENT")
    if include_training and "TRAINING_AGENT" not in disc_roles:
        disc_roles.append("TRAINING_AGENT")

    disc_raw = await asyncio.gather(
        *(client.list_tools(r) for r in disc_roles),
        client.list_resources(norm_role),
        return_exceptions=True,
    )
    disc_tool_results = disc_raw[:-1]
    disc_resources_res = disc_raw[-1]

    scoped_tools_by_role = {}
    for r, res in zip(disc_roles, disc_tool_results):
        if isinstance(res, Exception):
            scoped_tools_by_role[r] = []
            degradation_warnings.append({
                "code": "MCP_DISCOVERY_DEGRADED",
                "source": r,
                "message": f"{r} 工具探索暫時異常（{res}），已略過該角色呼叫。",
            })
        else:
            scoped_tools_by_role[r] = [t["name"] for t in res]

    if isinstance(disc_resources_res, Exception):
        discovered_resources = []
        degradation_warnings.append({
            "code": "MCP_RESOURCE_DEGRADED",
            "source": "resources/list",
            "message": f"知識資源索引暫時無法取得（{disc_resources_res}），將改用標準檢索繼續服務。",
        })
    else:
        discovered_resources = disc_resources_res or []

    triggered_agents = []
    if include_training:
        triggered_agents.append("training")
    if include_recovery:
        triggered_agents.append("recovery")
    if include_diet:
        triggered_agents.append("nutrition")

    multi_ai_sync_triggered = len(triggered_agents) >= 2
    sync_agents = list(triggered_agents) if triggered_agents else ["supervisor"]

    if multi_ai_sync_triggered:
        if "training" in sync_agents and "recovery" in sync_agents and "nutrition" in sync_agents:
            await _emit_progress("assessing", sync_agents, "三方會診：同步比對訓練負荷、睡眠恢復與蛋白質攝取...", "Tri-agent sync: checking training, sleep recovery & protein...")
        elif include_diet and intent_name == "LOG_MEAL":
            await _emit_progress("assessing", sync_agents, "比對訓練消耗與今日熱量...", "Syncing workout burn & daily calories...")
        else:
            await _emit_progress("assessing", sync_agents, "比對近期訓練負荷與恢復狀態...", "Checking recent training load & recovery...")

    # Step 2: Parallel Specialist Tool Calls via asyncio.gather(return_exceptions=True)
    gather_tasks = {}
    if include_recovery and "mcp_get_holistic_readiness" in scoped_tools_by_role.get("RECOVERY_AGENT", []):
        r_args = {
            "targetMuscleGroup": target_muscle,
            "tonnage7d": tonnage_7d,
            "proteinRatio": round(prot_consumed / prot_target, 2) if prot_target > 0 else 1.0,
            "calRatio": round(cal_consumed / cal_target, 2) if cal_target > 0 else 1.0,
        }
        if isinstance(rec_today.get("sleepHours"), (int, float)):
            r_args["sleepHours"] = float(rec_today["sleepHours"])
        if isinstance(rec_today.get("quality"), (int, float)):
            r_args["sleepQuality"] = int(rec_today["quality"])
        if isinstance(rec_today.get("readinessScore"), (int, float)):
            r_args["readinessScore"] = float(rec_today["readinessScore"])
        gather_tasks["readiness"] = client.call_tool("mcp_get_holistic_readiness", r_args, agent_role="RECOVERY_AGENT")

    if include_diet and explicit_meal_log and "mcp_log_meal" in scoped_tools_by_role.get("DIET_AGENT", []):
        gather_tasks["meal_logged"] = client.call_tool(
            "mcp_log_meal",
            {**explicit_meal_log},
            agent_role="DIET_AGENT",
        )
    elif include_diet and "mcp_query_nutrition_status" in scoped_tools_by_role.get("DIET_AGENT", []):
        d_args = {
            "consumedCalories": cal_consumed,
            "targetCalories": cal_target,
            "proteinConsumed": prot_consumed,
            "proteinTarget": prot_target,
            "todayMealNames": [m.get("name", "") for m in today_meals if isinstance(m, dict) and m.get("name")],
        }
        gather_tasks["nutrition"] = client.call_tool("mcp_query_nutrition_status", d_args, agent_role="DIET_AGENT")

    if include_training and explicit_workout_mut and not has_clear_joint_pain and "mcp_update_workout_plan" in scoped_tools_by_role.get("TRAINING_AGENT", []):
        gather_tasks["workout_update"] = client.call_tool(
            "mcp_update_workout_plan",
            {
                "exerciseId": explicit_workout_mut["exerciseId"],
                "weightKg": explicit_workout_mut["weightKg"],
                "sets": explicit_workout_mut["sets"],
                "routineName": str(workout_ctx.get("routineName") or "即時調整課表"),
                "status": "active",
            },
            agent_role="TRAINING_AGENT",
        )

    if "mcp_query_coach_rag" in scoped_tools_by_role.get(norm_role, []):
        gather_tasks["rag"] = client.call_tool(
            "mcp_query_coach_rag",
            {"query": user_message or "肌肉訓練", "topK": 3},
            agent_role=norm_role,
        )

    phase1_keys = list(gather_tasks.keys())
    phase1_raw = await asyncio.gather(*(gather_tasks[k] for k in phase1_keys), return_exceptions=True) if phase1_keys else []
    phase1 = {}
    for k, val in zip(phase1_keys, phase1_raw):
        if isinstance(val, Exception):
            degradation_warnings.append({
                "code": "TOOL_DEGRADED",
                "source": k,
                "message": f"部分顧問服務（{k}）暫時無法使用，系統已隔離異常並繼續整合其餘建議。",
            })
        elif isinstance(val, dict):
            phase1[k] = val

    rag_payload = phase1.get("rag") or {}
    for rw in (rag_payload.get("warnings") or []):
        if isinstance(rw, dict):
            degradation_warnings.append(rw)

    # Refresh nutrition status after meal_logged so response has exact updated totals
    if "meal_logged" in phase1 and "mcp_query_nutrition_status" in scoped_tools_by_role.get("DIET_AGENT", []):
        try:
            phase1["nutrition"] = await client.call_tool(
                "mcp_query_nutrition_status",
                {},
                agent_role="DIET_AGENT",
            )
        except Exception as exc:
            degradation_warnings.append({
                "code": "TOOL_DEGRADED",
                "source": "nutrition_refresh",
                "message": f"更新後營養統計暫時無法重讀（{exc}），已保留剛記錄的餐點結果。",
            })

    # Step 3: System 2 Deterministic Training Action (Joint Fallback OR Double Progression)
    prescription = None
    joint_fallback = None
    workout_update = phase1.get("workout_update")
    meal_logged = phase1.get("meal_logged")
    system2_intervened = bool((phase1.get("readiness") or {}).get("system2Intervened"))

    if include_training and has_clear_joint_pain and "mcp_execute_joint_fallback" in scoped_tools_by_role.get("TRAINING_AGENT", []):
        await _emit_progress("prescribing", sync_agents, "偵測關節刺痛：執行 Tier 2 安全降階與記憶寫入...", "Joint pain detected: running Tier 2 safety fallback...")
        cur_w = float(workout_ctx.get("weight") or 20.0)
        joint_fallback = await client.call_tool(
            "mcp_execute_joint_fallback",
            {
                "exerciseId": target_ex_id,
                "painLevel": pain_level,
                "jointName": joint_name,
                "currentWeight": cur_w,
            },
            agent_role="TRAINING_AGENT",
        )
        system2_intervened = True
    elif include_training and not workout_update and "mcp_compute_double_progression" in scoped_tools_by_role.get("TRAINING_AGENT", []):
        await _emit_progress("prescribing", sync_agents, "評估安全重量與防垃圾容量護欄...", "Evaluating safe working weight & volume guardrails...")
        readiness_res = phase1.get("readiness") or {}
        t_args = {"exerciseId": target_ex_id}
        if isinstance(readiness_res.get("readinessFactor"), (int, float)):
            t_args["readinessScore"] = float(readiness_res["readinessFactor"])
        if workout_ctx.get("weight") is not None:
            t_args["baseWeight"] = float(workout_ctx["weight"])
        if workout_ctx.get("plannedSets") is not None:
            t_args["plannedSets"] = int(workout_ctx["plannedSets"])
        elif workout_ctx.get("sets") is not None:
            t_args["plannedSets"] = int(workout_ctx["sets"])
        if is_heavy_pr_req:
            t_args["allTopRep12"] = True
        prescription = await client.call_tool("mcp_compute_double_progression", t_args, agent_role="TRAINING_AGENT")
        if prescription.get("system2Intervened"):
            system2_intervened = True
        if intent_name == "CREATE_WORKOUT" and prescription.get("exerciseId") and "mcp_update_workout_plan" in scoped_tools_by_role.get("TRAINING_AGENT", []):
            reps_pair = prescription.get("targetReps") or [8, 12]
            workout_update = await client.call_tool(
                "mcp_update_workout_plan",
                {
                    "exerciseId": prescription["exerciseId"],
                    "weightKg": float(prescription.get("targetWeight") or 40.0),
                    "sets": int(prescription.get("sets") or 4),
                    "repsMin": int(reps_pair[0]),
                    "repsMax": int(reps_pair[-1]),
                    "routineName": f"AI 排定課表：{prescription.get('exerciseName', '')}",
                    "status": "scheduled",
                },
                agent_role="TRAINING_AGENT",
            )
    elif include_diet:
        await _emit_progress("prescribing", sync_agents, "評估蛋白質與下餐配置...", "Evaluating protein & next meal...")
    elif include_recovery:
        await _emit_progress("prescribing", sync_agents, "評估恢復狀態與訓練調整...", "Evaluating recovery & schedule...")

    if multi_ai_sync_triggered:
        await _emit_progress("merged", sync_agents, "多顧問會診完成，統整建議中...", "Consultation complete, synthesizing...")

    briefs = []
    if "readiness" in phase1:
        r = phase1["readiness"]
        briefs.append({
            "roleKey": "recovery",
            "agentLabel": "恢復顧問 (MCP)",
            "summary": f"準備度 {r.get('readinessScore')} 分（睡眠 {r.get('sleepHours')}h）",
            "constraint": r.get("riskNote", ""),
        })
    if "nutrition" in phase1:
        n = phase1["nutrition"]
        briefs.append({
            "roleKey": "nutrition",
            "agentLabel": "營養顧問 (MCP)",
            "summary": n.get("summary", ""),
            "constraint": n.get("constraint", ""),
        })
    if meal_logged:
        briefs.append({
            "roleKey": "nutrition",
            "agentLabel": "飲食入庫 (MCP)",
            "summary": meal_logged.get("message", ""),
            "constraint": f"已寫入蛋白質 {meal_logged.get('protein')}g",
        })
    if workout_update:
        briefs.append({
            "roleKey": "training",
            "agentLabel": "課表更新 (MCP)",
            "summary": workout_update.get("message", ""),
            "constraint": f"已將 {workout_update.get('exerciseName')} 更新為 {workout_update.get('weightKg')}kg × {workout_update.get('sets')} 組",
        })
    if joint_fallback:
        briefs.append({
            "roleKey": "training",
            "agentLabel": "關節安全降階 (System 2)",
            "summary": joint_fallback.get("message", ""),
            "constraint": f"已替換為低壓力【{joint_fallback.get('swappedExercise')}】並寫入永久保護例外",
        })
    if prescription:
        reps = prescription.get("targetReps") or [8, 12]
        rep_txt = f"{reps[0]}下" if reps[0] == reps[1] else f"{reps[0]}–{reps[1]}下"
        briefs.append({
            "roleKey": "training",
            "agentLabel": "訓練顧問 (MCP)",
            "summary": f"確定性處方【{prescription.get('exerciseName')}】{prescription.get('targetWeight')}kg × {rep_txt} × {prescription.get('sets')}組",
            "constraint": prescription.get("reason", ""),
        })

    mcp_tools_called = [
        c["tool"] for c in client._calls_trace
        if c.get("method") == "tools/call" and c.get("tool")
    ]
    write_results = []
    if joint_fallback is not None:
        write_results.append(bool(joint_fallback.get("dbUpdated") and joint_fallback.get("memoryCommitted")))
    if workout_update is not None:
        write_results.append(bool(workout_update.get("dbUpdated")))
    if meal_logged is not None:
        write_results.append(bool(meal_logged.get("dbUpdated")))
    mcp_write_success = (all(write_results) if write_results else None)

    return {
        "briefs": briefs,
        "mcpPrescription": prescription,
        "jointFallback": joint_fallback,
        "workoutUpdate": workout_update,
        "mealLogged": meal_logged,
        "nutritionStatus": phase1.get("nutrition"),
        "diagnosticHold": None,
        "system2Intervened": system2_intervened,
        "multiAiSyncTriggered": multi_ai_sync_triggered,
        "triggeredAgents": triggered_agents,
        "mcpToolsCalled": mcp_tools_called,
        "mcpWriteSuccess": mcp_write_success,
        "ragResults": rag_payload.get("results", []),
        "ragTitles": rag_payload.get("titles", []),
        "ragUris": rag_payload.get("uris", []),
        "degradationWarnings": degradation_warnings,
        "discoveredResourcesCount": len(discovered_resources),
        "telemetry": {
            "protocol": "JSON-RPC 2.0",
            "transport": "AsyncMCPClient (_pending_futures + asyncio.gather)",
            "elapsedMs": round((time.perf_counter() - t_start) * 1000, 2),
            "parallelTasks": len(phase1_keys),
            "scopedToolsByRole": scoped_tools_by_role,
            "discoveredResourcesCount": len(discovered_resources),
            "degradationWarnings": degradation_warnings,
            "calls": client._calls_trace,
            "system2Intervened": system2_intervened,
            "multiAiSyncTriggered": multi_ai_sync_triggered,
            "triggeredAgents": triggered_agents,
            "mcpToolsCalled": mcp_tools_called,
            "mcpWriteSuccess": mcp_write_success,
        },
    }
