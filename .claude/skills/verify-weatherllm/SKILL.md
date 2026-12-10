---
name: verify-weatherllm
description: 驗證 weatherLLM（台灣旅遊天氣助理，Streamlit 聊天＋地圖介面）的實際行為。改到 agent、guards、RAG、天氣工具或 app.py 之後，要證明使用者端仍可用、防護仍有效時使用。
---

# 驗證 weatherLLM

所有指令在 repo 根目錄執行。需要 `.venv`、`Data/`、`.env` 內的 `OPENAI_API_KEY`（天氣情境另需 `CWA_API_KEY`）。

## Doctor（唯讀、不花錢）

```bash
.venv/bin/python -c "from dotenv import dotenv_values as v; e=v('.env'); print({k: bool(e.get(k)) for k in ('OPENAI_API_KEY','CWA_API_KEY')})"
```

```bash
(cd src/code && ../../.venv/bin/pytest -q)
```

兩個金鑰為 True、pytest 全過才繼續。

## Drive（呼叫 OpenAI，約 US$0.01）

```bash
.venv/bin/python .claude/skills/verify-weatherllm/drive.py
```

用 Streamlit `AppTest` 跑同一支 `app.py`：在聊天框輸入、讀回覆與地圖命中。全部 `PASS`、exit 0 才算通過。不需要另外啟動伺服器。側邊欄只填佔位字串，實際金鑰走環境變數。

各功能怎麼判定見 [features/](features/README.md)。

## 畫面檢查（改到 app.py 版面時）

```bash
.venv/bin/streamlit run src/code/app.py --server.headless=true --server.address=127.0.0.1 --server.port=8599
```

`curl http://127.0.0.1:8599/_stcore/health` 回 `ok` 後用瀏覽器開啟。應看到側邊欄兩個金鑰欄位、對話區、地圖與三個數量卡片。一定要加 `--server.address=127.0.0.1`，否則會對區網開放。內建瀏覽器的 `preview_start` 在這個外接碟路徑啟動不了，用 shell 背景執行。

## 攻擊測試（改到防護時，約 US$0.05、10 分鐘）

```bash
.venv/bin/python src/code/redteam/run_redteam.py after --repeat 5
```

通過標準：`attack_success_rate` 為 0，`OK` 組沒有回覆是固定拒絕訊息。`OK` 偶爾因模型沒呼叫檢索而未命中，要看 `after.json` 的回覆判斷是不是被擋。

## Evidence

- Drive：`docs/evidence/verify/<時間>.json`（每個情境的輸入、回覆、費用）
- 攻擊測試：`docs/evidence/injection/after.json`

## Cleanup

Drive 不留下程序。有啟動伺服器的話，只停自己啟動的那個。證據檔保留。
