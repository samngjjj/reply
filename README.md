# Reply — Hands-Free AI Strength Coach

Apple 官網極簡風格 × GSAP ScrollTrigger 產品介紹頁，搭配 **Reply** 免動手語音私人重訓教練應用程式、標準 **MCP (Model Context Protocol) + RAG** 多代理架構，以及 Vercel Serverless 雲端／本地 Ollama 雙模後端。

- 產品官網首頁：https://reply-fit.vercel.app/
- 行動應用程式入口：https://reply-fit.vercel.app/app

## 檔案說明
- `index.html`：Reply 產品官網首頁（GSAP 3.12 + ScrollTrigger 動效、互動式語音私教舞台、Bento 功能體驗與方案定價）。
- `app.html`：Reply 獨立行動版健身應用程式（支援獨立帳號註冊／登入／修改密碼、登出快取清零、多帳號記憶隔離、懸浮語音光球與降級提示）。
- `api/tts.js`：免費 Edge-TTS 自然神經人聲合成端點（`GET` / `POST /api/tts`，免 API Key）。
- `api/coach/chat/stream.js`：SSE 即時串流私人教練對話端點（Cloudflare Workers AI / Gemini 雲端優先 + Quota 熔斷自動降級、請求級無狀態隔離與關節保護降階）。
- `api/gateway.js`：獨立帳密驗證（`/api/auth/*`）、個人初始同步（`/api/user/bootstrap`）、管理員稽核（`/api/admin/*`）、標準 MCP JSON-RPC 2.0（`/mcp` 含 `tools/*` 與 `resources/*`）、RAG 檢索（`/api/rag/search`）、語意路由（`/api/coach/route`）、語音辨識（`/api/stt`）與餐點辨識（`/api/vision/analyze-meal`）。
- `api/_lib/rag.js`：Week 12 MCP + RAG 引擎（`annotations` 角色與優先權過濾、中英粵同義詞動態擴展、Lexical Jaccard × Priority 排序、嚴格 Zero-Overlap 過濾、Provenance 溯源與後端隔離 Graceful Degradation）。
- `api/_lib/isolation.js`：PBKDF2 密碼雜湊、HS256 JWT / HttpOnly Cookie 驗證、多帳號分區狀態、8 個 Server-Injected MCP 工具與確定性關節安全護欄。
- `api/_lib/gemini.js`：Cloudflare Workers AI / Gemini 多模型探索、429 Quota 冷卻熔斷器與故障轉移輔助函式。
- `data/rag_knowledge/`：附帶 MCP `annotations`（`audience`、`priority`、`lastModified`）與 `uri` 的運動科學種子庫、8 份實證生物力學／飲食指南 Markdown 及動作參數檔。
- `data/week12_rag_eval_report.json`：12 題中英粵＋負樣本 RAG 量化評測報表（Macro Precision / Recall / F1）。
- `server.py`、`mcp_protocol.py`、`mcp_stdio_server.py`：本地 Python Fast/Slow 後端與標準 `stdio` 解耦 MCP 伺服器（支援雲端優先＋本機 Ollama 自動降級）。
- `tests/eval_week12_mcp_rag.py`：Week 12 MCP + RAG 自動化驗證與 Precision/Recall/F1 基準測試腳本。
- `assets/onboarding/`：產品介紹與訓練情境高畫質攝影素材。
- `icon.svg`、`manifest.json`、`package.json`：Reply 品牌圖示、PWA 設定與套件宣告。
- `vercel.json`：Vercel 靜態資源、`data/rag_knowledge/**` 打包與 `/api/*`、`/mcp` Serverless Functions 路由設定。
- `.env.example`：環境變數範本（實際金鑰請設定於 Vercel 後台或本地 `.env`，切勿提交進 Git）。
