# 天氣查詢

## Sub-features
預報、特報、地震、颱風。沒有 CWA 金鑰時停用並告知。

## How to get to it (user POV)
聊天框問「台北今天天氣如何？」。

## Driving it with AppTest
`drive.py` 第三個情境。通過：回覆含氣溫或天氣現象。

## Gotchas
某縣市沒有特報時 API 回空清單，屬正常結果。
