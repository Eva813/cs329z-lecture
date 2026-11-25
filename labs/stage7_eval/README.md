# 階段 7：評測（Lecture 13、15）⭐

筆記：[Lecture13.md](../../notes/Lecture13.md) · [Lecture15.md](../../notes/Lecture15.md) · [Rigorous Agentic Benchmarks](../../reading/Zhu2025_Rigorous_Agentic_Benchmarks.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 7-1 Harbor 評測任務

- **做什麼**：照 HW2 `tasks/humaneval-0` 格式寫 3 個任務（instruction、Dockerfile、tests、solve.sh）。
- **驗收**：參考解答會過、空解答會失敗、找不到偷吃步。需要 Docker。

## 7-2 LLM judge 校準

- **做什麼**：寫 judge prompt，人工標 30 筆，算 Cohen's κ；A/B 對調測位置偏誤。
- **驗收**：κ ≥ 0.6，並記錄你如何邊看資料邊修評分標準。

## 7-3 模擬使用者評測

- **做什麼**：LLM 扮 persona 和 agent 多輪對話，judge 打分（參考 HW1 `simulation/`）。
- **驗收**：同一個 persona 跑 3 次，觀察分數變異。
