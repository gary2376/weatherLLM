# weatherLLM 專案規則

資料夾標準見 `/Volumes/gary_expand/ai-shared/標準流程/專案資料夾結構與用途.md`。

- `src/code/` 放 Streamlit 應用、RAG 與現有測試，`src/collector/` 放資料蒐集與處理程式。
- 架構文件放 `docs/ARCHITECTURE.md`，規劃與進度放 `docs/plan/`，決策放 `docs/decisions/`，量測證據放 `docs/evidence/`。本專案的 `docs/` 只留本機，受 Git 排除。
- 私人檔案與本機執行殘留放 `local/`。執行所需的本機資料使用既有的 `Data/`。環境變數名稱見 `.env.example`，真實憑證留在本機。
- 搬動文件前先查 README、程式、腳本、Dockerfile 與 CI 的引用。Dockerfile 或 CI 依賴的路徑保留原位。Streamlit Community Cloud 的主檔案路徑（目前 `src/code/app.py`）設在平台後台、不在 repo 內，搬動入口檔前先改後台，否則展示站會打不開。
- CI 在 `src/code/` 執行 `pytest -q`。本機檢查避免呼叫真實付費 API。
- GitHub 只放使用者需要的專案內容。評測題目、評測程式與結果只留本機（寫進 `.git/info/exclude`），README 不因評測而修改。
- 例外：本專案 `docs/` 不進版控，README 引用的截圖放根目錄 `assets/screenshots/`（需被 git 追蹤），不移進 `docs/diagrams/`。

## 專案地圖

- `src/code/` — Streamlit 應用、agent、RAG 與測試 — 改功能或修 bug 時先讀 `src/code/agent.py`
- `src/collector/` — 資料蒐集、處理與建索引 — 改資料來源或索引時先讀
- `evals/` — agent 評測題目與程式（只留本機） — 量 agent 工具選擇時先讀 `evals/tool_selection.py`
- `docs/ARCHITECTURE.md` — 架構與決策（只留本機） — 改設計前先讀
- `docs/plan/` — 階段與進度（只留本機） — 接續開發時先讀
- `docs/evidence/` — 量測與驗證證據（只留本機） — 引用數字前先讀
- `assets/` — README 用的截圖 — 改 README 畫面說明時看
- `README.md` — 專案介紹與執行方式 — 第一次接手時先讀
