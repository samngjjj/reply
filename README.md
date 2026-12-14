# Reply — Hands-Free AI Strength Coach

**Group 06**: 吳宇燊 · 張菀庭 · 劉姿伶 · 洪立恩  
**Live Product Showcase**: https://reply-fit.vercel.app/ · **Live App**: https://reply-fit.vercel.app/app · **A3 Booth Poster**: [`docs/Group_06_Reply_Poster.pdf`](docs/Group_06_Reply_Poster.pdf)

> **Reply** is a voice-first strength training, nutrition, and recovery coach powered by **MCP (`2025-03-26`, JSON-RPC 2.0 + Resources/Annotations + Jaccard × Priority RAG)** and a **Fast-Slow System 1 / System 2 Multi-Agent Verification Pipeline** — eliminating mid-set manual typing, LLM weight/macro hallucinations, and cross-account context leakage.

---

## System Architecture

```mermaid
flowchart LR
    U["User & Voice Edge<br/>(Reply App + 3D Holographic AI Orb)"] -->|"16kHz Anti-Aliased WAV + JWT"| R["Jev Semantic Router<br/>(System 1 Fast-Path vs. System 2 Multi-Sync)"]
    R --> A1["Training Agent<br/>(6 Scoped Tools)"]
    R --> A2["Nutrition Agent<br/>(4 Scoped Tools)"]
    R --> A3["Recovery Agent<br/>(3 Scoped Tools)"]
    A1 --> C["AsyncMCPClient<br/>(asyncio.gather + _pending_futures)"]
    A2 --> C
    A3 --> C
    C -->|"JSON-RPC 2.0 + Server-Injected user_id"| S["HoldOnMCPServer<br/>(MCP 2025-03-26 · tools/* & resources/*)"]
    S -->|"-32003 FORBIDDEN_SCOPE + ROLE_TOOL_ALLOWLIST"| G["scope: global (Read-Only)<br/>(data/rag_knowledge + Annotations + 50-Exercise Meta)"]
    S <-->|"WHERE user_id = :uid"| D["scope: user (Partitioned DB)<br/>(workout_logs, diet_logs, rest_logs, chat_history, episodic_memory, telemetry_logs)"]
    S -->|"Verified Values & Citations"| SUP["Supervisor Agent<br/>(System 2 Guardrail: PR Lock, -25% Deload, Tier-2 Swap)"]
    SUP -->|"SSE Stream + Edge-TTS"| U
```

---

## 8 Deterministic MCP Tools & Week 12 MCP Resources

Every load adjustment, exercise fallback, macro computation, and database mutation executes deterministically inside MCP tools. `user_id` is **never exposed to LLM arguments** — it is injected server-side from the verified session (`-32003 FORBIDDEN_SCOPE` blocks any forged `userId`). Knowledge retrieval uses **MCP Resources (`resources/list`, `resources/read`)**, **Annotations (`audience`, `priority`, `lastModified`)**, CJK/Cantonese/English synonym expansion, and strict Zero-Overlap filtering (`api/_lib/rag.js` & `mcp_stdio_server.py`).

| MCP Tool | Purpose | Allowed Agent Roles |
| :--- | :--- | :--- |
| `mcp_get_holistic_readiness` | Aggregates sleep hours, fatigue & injury profile into recovery readiness & deload factor | `SUPERVISOR`, `TRAINING`, `RECOVERY` |
| `mcp_compute_double_progression` | Deterministic `8–12` rep double-progression load/set recommendation | `SUPERVISOR`, `TRAINING` |
| `mcp_execute_joint_fallback` | Two-tier safe exercise substitution (`Tier 1` dumbbell / `Tier 2` machine with load ratio) | `SUPERVISOR`, `TRAINING` |
| `mcp_commit_episodic_memory` | Stores long-term user-specific injuries/preferences into `episodic_memory` | `SUPERVISOR`, `TRAINING`, `DIET`, `RECOVERY` |
| `mcp_query_nutrition_status` | Queries live SQL/session calorie & protein intake and exact remaining macro gap | `SUPERVISOR`, `DIET`, `NUTRITION` |
| `mcp_query_coach_rag` | Retrieves annotated sports science rules & citations (`scope: "global"`) | `SUPERVISOR`, `TRAINING`, `DIET`, `RECOVERY` |
| `mcp_update_workout_plan` | Commits verified sets, weights, and exercise swaps into `workout_logs` | `SUPERVISOR`, `TRAINING` |
| `mcp_log_meal` | Records meal calories & macros into `diet_logs` | `SUPERVISOR`, `DIET`, `NUTRITION` |

---

## Verified Benchmark Results

All numbers below come directly from the automated benchmark reports committed in [`data/`](data/):

1. **Multi-Agent E2E Suite (`data/e2e_latest_report.json`)**:
   - **100% Pass Rate**: `6 / 6` multi-agent scenarios passed (`6 / 6` intent routing accuracy, `4 / 4` bilingual Cantonese/Mandarin tests).
   - **Real-Time Response Speed**: **`0.35 s` (`347 ms`)** fastest System 1 Fast-Path turn (`tr_40efae405e6b` in `telemetry_logs`); **`2.3 s`** average turn across all 6 E2E multi-agent verification scenarios (`13,870 ms` total).
   - **Deterministic Nutrition & Safety Guardrails**: **`0 g`** protein calculation error (`38 g / 100 g → 62 g` remaining), automatic **`-25%` set deload** (`4 → 3` sets) with PR lock under fatigue, and automatic Tier-2 joint fallback (`1.15×` coefficient).
2. **Multi-Tenant Security Isolation (`data/isolation_4_tests_report.json`)**:
   - **5 / 5 Scenarios Passed**: Zero cross-user leakage on fast account switching (`useCoachStore.resetAll()` + `/api/user/bootstrap`), isolated injury memory (`bp` permanently banned only for User A), concurrent voice requests, and strict `HTTP 401/403` + `-32003` enforcement.
3. **Week 12 MCP + RAG Evaluation (`data/week12_rag_eval_report.json`)**:
   - **12 Queries (Cantonese / Mandarin / English + Negative Samples)**: **Macro Precision `0.75` · Macro Recall `0.9167` · Macro F1 `0.8056`**.

---

## Repository Structure

```text
reply/
├── index.html                        # Reply landing page (2.5D parallax, keynote hero, 3D holographic orb)
├── app.html                          # Reply standalone mobile/web app (3D FloatingAIOrb, voice DSP, isolation)
├── icon.svg / manifest.json          # Reply vector brand mark & PWA manifest
├── vercel.json                       # Vercel static routing, rag_knowledge bundling & /api/* /mcp rewrites
├── package.json / package-lock.json  # Node >= 20 runtime & msedge-tts dependency
├── .env.example                      # Environment variable template (Gemini, Cloudflare AI, DashScope, Ollama)
├── api/
│   ├── gateway.js                    # Auth, bootstrap, admin audit, /mcp, /api/rag/search, STT & vision
│   ├── tts.js                        # Neural Edge-TTS endpoint (GET/POST /api/tts)
│   ├── coach/chat/stream.js          # Stateless SSE streaming coach endpoint + cloud quota failover
│   └── _lib/
│       ├── gemini.js                 # Gemini / Cloudflare Workers AI discovery, cooldown & failover
│       ├── isolation.js              # PBKDF2 hashing, HS256 JWT & deterministic guardrails
│       └── rag.js                    # Week 12 MCP + RAG engine (annotations, synonym expansion, Jaccard ranking)
├── mcp_protocol.py                   # Standard MCP 2025-03-26 Server, AsyncMCPClient & 8 deterministic tools
├── mcp_stdio_server.py               # Standalone stdio MCP server entry point
├── server.py                         # Full local Python server, SQLite (6 user-partitioned tables) & Ollama hub
├── data/
│   ├── rag_knowledge/                # Annotated sports science guides (8 Markdown docs + JSON seeds)
│   ├── e2e_latest_report.json        # Committed 6-scenario E2E verification report
│   ├── isolation_4_tests_report.json # Committed 5-scenario multi-tenant isolation report
│   └── week12_rag_eval_report.json   # Committed 12-query Week 12 MCP + RAG precision/recall/F1 report
├── tests/
│   ├── e2e_coach_verification.py     # Multi-agent & System 2 guardrail E2E suite
│   ├── verify_4_isolation_tests.py   # Multi-tenant & MCP security isolation suite
│   └── eval_week12_mcp_rag.py        # Week 12 MCP + RAG precision/recall/F1 evaluation script
├── docs/
│   └── Group_06_Reply_Poster.pdf     # A3 Print-Ready Booth Poster (297 × 420 mm)
└── assets/onboarding/                # Curated high-resolution training photography
```

---

## Quick Start

### Option A — Live Cloud Deployment (Vercel)
Open **[https://reply-fit.vercel.app/](https://reply-fit.vercel.app/)** (or go straight to **[https://reply-fit.vercel.app/app](https://reply-fit.vercel.app/app)**).  
If self-hosting on Vercel, configure the variables from [`.env.example`](.env.example) (`GEMINI_API_KEY`, optional Cloudflare / DashScope keys) in your Vercel Project Settings.

### Option B — Local Python + SQLite + MCP Server
```bash
# Start the local backend + SQLite + HoldOnMCPServer on http://localhost:3000
python -u server.py
```

### Run Automated Verification Suites
```bash
# 1. Multi-Agent & System 2 Safety E2E Suite (6 scenarios)
python tests/e2e_coach_verification.py

# 2. Multi-Tenant & MCP Security Isolation Suite (5 scenarios)
python tests/verify_4_isolation_tests.py

# 3. Week 12 MCP + RAG Precision / Recall / F1 Evaluation (12 queries)
python tests/eval_week12_mcp_rag.py
```
