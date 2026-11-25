# 階段 3：框架與設計模式（Lecture 5–6）⭐

筆記：[Lecture5.md](../../notes/Lecture5.md) · [Lecture6.md](../../notes/Lecture6.md) · [Building Effective Agents](../../reading/Schluntz2024_Building_Effective_Agents_Anthropic.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 3-1 手寫 ReAct agent loop

- **做什麼**：不用框架：呼叫模型 → 解析 tool call → 執行 → 接回對話 → 判斷停止。要有最大步數與錯誤處理。
- **驗收**：用 `ScriptedLM` 寫確定性測試；對應 HW1 `test_agent_loop.py`。**整門課最重要的練習。**

## 3-2 DSPy vs LangGraph

- **做什麼**：同一個任務各寫一次。
- **驗收**：寫一頁比較：好不好 debug、好不好改、框架藏了什麼。

## 3-3 Workflow 模式

- **做什麼**：Prompt chaining、Routing、Parallelization、Orchestrator-workers、Evaluator-optimizer 選 3 種。
- **驗收**：以「每日摘要」為任務比較品質與成本（對應 HW1 `daily_digest`）。

## 3-4 上下文壓縮

- **做什麼**：超過 N tokens 時摘要舊訊息，保留關鍵事實與工具結果。
- **驗收**：第 3 輪提到的數字，第 30 輪還答得出來。對應 HW1 `test_compaction.py`。
