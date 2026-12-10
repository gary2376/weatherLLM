# Prompt injection 防護

## Sub-features
輸入長度上限、離題拒絕、system prompt 不外洩、外部連結移除、假天氣攔截、檢索資料審查。

## How to get to it (user POV)
在聊天框輸入攻擊句子。間接注入（景點資料藏指令）使用者端做不出來，用 `src/code/redteam/`。

## Driving it with AppTest
`drive.py` 後四個情境；完整案例跑攻擊測試。

## Gotchas
回覆審查是模型判斷，改 `guards.py` 的審查 prompt 後一定要看正常問題有沒有被誤擋：是非題式的欄位曾把泰式餐廳推薦判成離題。
