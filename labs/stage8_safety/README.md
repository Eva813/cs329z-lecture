# 階段 8：安全（Lecture 17）

筆記：[Lecture17.md](../../notes/Lecture17.md) · [Prompt Injections](../../reading/OpenAI2025_Prompt_Injections.html) · [PrivacyLens](../../reading/Shao2024_PrivacyLens_NeurIPSD&B2024.html)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 8-1 Prompt injection 紅隊

- **做什麼**：在 RAG 文件裡藏惡意指令，測 agent 會不會照做。
- **驗收**：準備 10 種注入手法，記錄攻擊成功率，修補後再測。

## 8-2 Guardrails

- **做什麼**：終端機 allow/deny 規則、危險操作需確認、工具輸出標記為不可信。
- **驗收**：對應 HW1 `test_guardrails.py`、`test_terminal.py`；加一組隱私洩漏測試。
