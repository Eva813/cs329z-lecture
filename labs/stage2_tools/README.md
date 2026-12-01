# 階段 2：工具使用（Lecture 4）

筆記：[Lecture4.md](../../notes/Lecture4.md) · [MCP 規範](../../reading/MCP_Specification_2025-06-18.html)

> 2-1 已有骨架；2-2 尚未建立，開始時請 Claude 依照同樣的格式建立。

## 2-1 工具註冊表 + Schema 驗證

檔案：[`registry.py`](registry.py)（5 個 TODO）、測試：[`test_registry.py`](test_registry.py)

```bash
uv run pytest stage2_tools                    # 照順序做到綠燈：type_to_schema → function_to_schema → validate_arguments → tool → call
uv run python -m stage2_tools.registry        # 看 Quillnote 工具產生的 schema，以及「傳錯參數 → 修正」的過程
```

- **做什麼**：在函式上加 `@registry.tool`，就從函式名稱、docstring、型別提示自動產生工具說明（JSON Schema）；模型傳錯參數時，回傳一段寫給模型看的錯誤訊息，讓它自己修正重試，而不是讓程式當掉。
- **為什麼**：1-3 的 `parse_action` 要自己解析 `SEARCH:` 這種文字格式。function calling 改成讓模型回傳結構化的 `{"name": ..., "arguments": {...}}`，程式只要驗證參數、執行工具。這個練習做的就是「驗證、執行」這一半。
- **完全離線**：不呼叫模型，也不占免費次數。示範用的「模型呼叫」是寫死的，3-1 才會接上真的模型。
- **示範工具**：`build_quillnote_registry()` 建好三個工具（`search_docs`、`get_doc`、`convert_price`），文件和階段 1 相同。3-1 的 agent 會直接使用這個註冊表。
- **驗收**：`uv run pytest stage2_tools` 全綠，再跑一次示範，把觀察記到[實驗日誌](../README.md#實驗日誌)。對應 HW1 `test_tool_registry.py`、`test_tool_protocol.py`。

**五個 TODO 各練什麼**

| 函式 | 練什麼 |
|---|---|
| `type_to_schema` | Python 型別提示（`int`、`list[str]`、`Literal[...]`）對應到 JSON Schema |
| `function_to_schema` | 用 `inspect.signature` 讀參數、分辨必填和選填 |
| `validate_arguments` | 寫給模型看的錯誤訊息；`bool` 是 `int` 子類別的陷阱 |
| `ToolRegistry.tool` | decorator 的原理：`@x` 等於 `f = x(f)` |
| `ToolRegistry.call` | 錯誤是「回傳」給模型，而不是 `raise` 讓程式當掉 |

**完成後想一想**
- 示範裡的錯誤訊息，模型讀了真的知道怎麼改嗎？如果只回「invalid arguments」，會發生什麼事？
- 工具說明（description）寫得含糊，模型會怎麼用錯？在 `search_docs` 的 docstring 裡，哪一句最能幫助模型決定要不要用它？
- `get_doc("d99")` 回傳的是 `KeyError: 'd99'`。這對模型來說夠清楚嗎？要怎麼改工具本身，讓錯誤訊息更有用？
- 為什麼要設 `additionalProperties: false`？模型多傳一個 `limit` 參數，靜靜忽略和回報錯誤，哪個比較好？
- 這份註冊表還不支援 `str | None` 這種選填型別。要支援的話，`type_to_schema` 和 `validate_arguments` 各要改什麼？

## 2-2 自製 MCP server

- **做什麼**：把 1-2 的檢索包成 MCP server，在 Claude Code 裡實際呼叫。
- **驗收**：能列出工具、呼叫成功，並說明 tools／resources／prompts 的差別。
