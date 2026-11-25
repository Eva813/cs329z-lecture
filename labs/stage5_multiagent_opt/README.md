# 階段 5：多 agent 與優化（Lecture 8–9）

筆記：[Lecture8.md](../../notes/Lecture8.md) · [Lecture9.md](../../notes/Lecture9.md) · [Why MAS Fail](../../reading/Cemri2025_Why_Multi_Agent_LLM_Systems_Fail.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 5-1 單 agent vs 多 agent

- **做什麼**：同任務用單 agent 與 planner + workers 各做一次。
- **驗收**：比較成功率、成本，並用 MAST 失敗分類標註錯誤。

## 5-2 Best-of-N / Self-consistency

- **做什麼**：多次取樣 + verifier 或投票。
- **驗收**：畫出 N = 1, 2, 4, 8, 16 的準確率與成本曲線。

## 5-3 Prompt 自動優化

- **做什麼**：用 DSPy MIPROv2 或 GEPA 優化 0-2 的分類器。
- **驗收**：和你手寫的最佳 prompt 比較。
