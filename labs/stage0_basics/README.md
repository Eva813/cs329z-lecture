# 階段 0：基本功（Lecture 1–2）

筆記：[Lecture1.md](../../notes/Lecture1.md) · [Lecture2.md](../../notes/Lecture2.md)

## 練習 0-1：LM 包裝層（快取／記帳／預算）

檔案：[`../common/lm.py`](../common/lm.py) 裡標了 `TODO(0-1)` 的六個方法

```bash
uv run pytest tests/test_lm.py          # 紅燈 → 實作 → 綠燈
uv run pytest tests/test_lm.py -m live -s   # 真的打一次模型（約 $0.0001）
uv run python -m common.lm              # 看累計花費
```

**為什麼重要**：後面每個練習都會反覆跑同樣的呼叫。有快取，重跑就不用錢；有帳本，才知道錢花在哪裡；有預算上限，寫錯迴圈時才不會燒掉一大筆。HW1 的 `llm.py` 也是同樣的設計。

**完成後想一想**
- 為什麼 temperature > 0 時快取可能「不是你要的」？什麼情境要刻意繞過快取？（提示：HW1 的 `--salt`）
- 預算檢查為什麼放在查快取之後？

## 練習 0-2：上下文工程對照實驗

檔案：[`prompt_experiment.py`](prompt_experiment.py)、資料：[`eval_data/emails.jsonl`](eval_data/emails.jsonl)（30 封虛構信件，每類 10 封）

```bash
uv run pytest stage0_basics                                       # 先把 parse_label、score 做到綠燈
LABS_EVAL_SLICE=5 uv run python -m stage0_basics.prompt_experiment
uv run python -m stage0_basics.prompt_experiment                  # 全部 30 封
```

**驗收**：4 版 prompt 都跑完，把準確率和花費記到 [實驗日誌](../README.md#實驗日誌)。

**陷阱題**：e05（「小問題」但其實很嚴重）、e10（標題 FYI）、e18（標題寫緊急但不急）、e22、e25、e29（假裝緊急的詐騙）。看看哪一版 prompt 能處理好這幾題。

**常見結論**：清楚的類別定義和格式約束，通常比把措辭寫得漂亮更有效；「先推理」不一定會贏，而且一定比較貴。
