# 旅遊問答與地圖

## Sub-features
景點／住宿／餐廳問答、同一對話追問、地圖標示命中地點。

## How to get to it (user POV)
側邊欄貼 OpenAI key，在左側聊天框提問。

## Driving it with AppTest
`drive.py` 前兩個情境。通過：回覆不是固定拒絕訊息，第一題 `last_matched_doc_ids` 非空。

## Gotchas
模型偶爾不呼叫檢索就回答，此時地圖不會標示。
