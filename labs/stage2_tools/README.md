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
  - **答**：應該可以，但還沒驗證。訊息有寫出哪個參數錯、期望什麼、實際收到什麼（`k: expected integer, got string`、`currency: must be one of 'USD', 'EUR', 'TWD', got 'JPY'`），幾乎就是修正的方法。不過示範裡的「修正」是我自己寫死的，模型會不會真的照著改，要等 3-1 接上真的模型才知道。如果只回「invalid arguments」，模型不知道是哪個參數錯、錯在哪，只能亂猜重試，可能一直犯同樣的錯，把步數用完。
- 工具說明（description）寫得含糊，模型會怎麼用錯？在 `search_docs` 的 docstring 裡，哪一句最能幫助模型決定要不要用它？
  - **答**：說明含糊時，模型可能在不需要的時候呼叫工具、該用的時候沒用、選錯工具（例如直接用 `get_doc` 猜 id，而不是先 `search_docs`），或是傳錯參數（不知道 `query` 要寫關鍵字還是整句問題）。最有幫助的是第一句摘要「Search the Quillnote help articles and return the top matches.」，`function_to_schema` 會把它變成 `description`，它說明了範圍（Quillnote 說明文件）和回傳什麼（最相關的幾篇），模型靠它判斷問題是不是該查文件。`Args:` 的說明則會變成各參數的 `description`，幫助模型決定怎麼填參數，例如 `get_doc` 的「Article id from search_docs, such as d09」同時告訴模型 id 從哪裡來、長什麼樣子。
- `get_doc("d99")` 回傳的是 `KeyError: 'd99'`。這對模型來說夠清楚嗎？要怎麼改工具本身，讓錯誤訊息更有用？
  - **答**：不夠清楚。`KeyError` 是 Python 的內部細節，模型只知道 d99 有問題，不知道是 id 不存在，也不知道下一步該做什麼。應該在工具裡自己檢查，回傳能照著做的訊息，例如 `No article with id 'd99'. Valid ids look like d01–d30; use search_docs to find the right one.`：說明錯在哪、正確的格式、下一步用哪個工具。不需要把整份 id 對照表放進訊息；文件很多時，指引模型回頭用 `search_docs` 比較省 token。
- 為什麼要設 `additionalProperties: false`？模型多傳一個 `limit` 參數，靜靜忽略和回報錯誤，哪個比較好？
  - **答**：設成 false 是告訴模型「參數只有這些」，並讓驗證擋下多傳的參數。回報錯誤比較好。靜靜忽略的話，模型以為 `limit: 5` 有作用，實際只拿到預設的 3 篇，它不會發現自己用錯，結果默默變差，而且很難除錯。回報錯誤時，訊息會列出可用的參數（`allowed: query, k`），模型下一次就會改用 `k`。
- 這份註冊表還不支援 `str | None` 這種選填型別。要支援的話，`type_to_schema` 和 `validate_arguments` 各要改什麼？
  - **答**：
    - `type_to_schema`：`str | None` 的 `typing.get_origin` 是 `types.UnionType`（`Optional[str]` 是 `typing.Union`），`get_args` 是 `(str, NoneType)`。在判斷 `list`、`Literal` 的地方加一個分支：拿掉 `NoneType` 後剩下剛好一個型別，就先轉那個型別，再把 `type` 改成陣列，`str | None` → `{"type": ["string", "null"]}`。剩下不只一個型別（例如 `int | str`）就照樣拋出 `TypeError`。
    - `validate_arguments`：`_check_value` 現在假設 `schema["type"]` 是單一字串，要改成也接受陣列，只要值符合其中一個型別就算對；`_ACCEPTED_TYPES` 也要加上 `"null": frozenset({"null"})`。值是 `None` 時不用檢查 `items`（沒有元素可以檢查）；`enum` 照常檢查，所以 `type_to_schema` 要把 `None` 加進 enum。
    - 注意「選填」和「可以是 null」是兩件事：`x: str | None = None` 因為有預設值，`function_to_schema` 本來就不會放進 `required`；`x: str | None` 沒有預設值時，還是必填，只是可以傳 null。

**選做：實作 `X | None`（已完成）**

```bash
uv run pytest stage2_tools -k nullable          # 選做的 14 個測試
uv run pytest stage2_tools -k "not nullable"    # 確認原本的 43 個沒被改壞
```

- **改了哪裡**：`type_to_schema` 加一個 Union 分支；`_ACCEPTED_TYPES` 加上 `"null"`；`_check_value` 把 `type` 一律轉成清單，元素檢查改看值本身（`got == "array"`）。兩個函式的 docstring 標了「選做（已完成）」。
- **練什麼**：`types.UnionType` 和 `typing.Union` 兩種 origin、遞迴（先轉 `X` 再加上 `"null"`）、`type` 從字串變成陣列後驗證要怎麼改。
- **陷阱**：`Literal[...] | None` 的 enum 要加上 `None`，否則 null 會被 enum 擋掉；`list[str] | None` 允許整個參數是 null，但元素本身還是不能是 null。

## 2-2 自製 MCP server

- **做什麼**：把 1-2 的檢索包成 MCP server，在 Claude Code 裡實際呼叫。
- **驗收**：能列出工具、呼叫成功，並說明 tools／resources／prompts 的差別。
