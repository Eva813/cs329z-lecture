# 階段 2：工具使用（Lecture 4）

筆記：[Lecture4.md](../../notes/Lecture4.md) · [MCP 規範](../../reading/MCP_Specification_2025-06-18.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 2-1 工具註冊表 + Schema 驗證

- **做什麼**：用 decorator 從函數自動產生 JSON Schema；參數驗證失敗時把錯誤回給模型重試。
- **驗收**：對應 HW1 `test_tool_registry.py`、`test_tool_protocol.py`。

## 2-2 自製 MCP server

- **做什麼**：把 1-2 的檢索包成 MCP server，在 Claude Code 裡實際呼叫。
- **驗收**：能列出工具、呼叫成功，並說明 tools／resources／prompts 的差別。
