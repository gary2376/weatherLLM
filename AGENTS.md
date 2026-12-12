# weatherLLM 專案規則

資料夾標準見 `/Volumes/gary_expand/ai-shared/標準流程/專案資料夾結構與用途.md`。

- `src/code/` 放 Streamlit 應用、RAG 與現有測試，`src/collector/` 放資料蒐集與處理程式。
- 架構文件放 `docs/ARCHITECTURE.md`，規劃與進度放 `docs/plan/`，決策放 `docs/decisions/`，量測證據放 `docs/evidence/`。本專案的 `docs/` 只留本機，受 Git 排除。
- 私人檔案與本機執行殘留放 `local/`。執行所需的本機資料使用既有的 `Data/`。環境變數名稱見 `.env.example`，真實憑證留在本機。
- 搬動文件前先查 README、程式、腳本、Dockerfile 與 CI 的引用。Dockerfile 或 CI 依賴的路徑保留原位。Streamlit Community Cloud 的主檔案路徑（目前 `src/code/app.py`）設在平台後台、不在 repo 內，搬動入口檔前先改後台，否則展示站會打不開。
- CI 在 `src/code/` 執行 `pytest -q`。本機檢查避免呼叫真實付費 API。
- 例外：本專案 `docs/` 不進版控，README 引用的截圖放根目錄 `assets/screenshots/`（需被 git 追蹤），不移進 `docs/diagrams/`。
