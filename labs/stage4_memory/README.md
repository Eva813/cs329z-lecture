# 階段 4：記憶（Lecture 7）

筆記：[Lecture7.md](../../notes/Lecture7.md) · [MemGPT](../../reading/Packer2023_MemGPT.html) · [Mem0](../../reading/Chhikara2025_Mem0.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 4-1 MemGPT 風格

- **做什麼**：給 agent `memory_write`／`memory_search`／`memory_update` 工具，自己決定存什麼。
- **驗收**：跨 session 回答依賴先前事實的問題。

## 4-2 Mem0 風格

- **做什麼**：每輪結束後，由另一個 LLM 抽出事實並決定新增、更新或刪除。
- **驗收**：使用者中途更正事實後，第二個 session 要用新值（參考 HW1 persona `memory-corrected-number`）。
