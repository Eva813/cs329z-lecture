"""練習 0-2：上下文工程對照實驗（對應 Lecture 2）。

同一個任務（信件分成 urgent / normal / spam），寫 4 版 prompt，
用 30 筆標註資料比較準確率與花費。

步驟
  1. 實作 `parse_label` 和 `score`，跑 `uv run pytest stage0_basics` 直到綠燈（不花錢）。
  2. 填完 PROMPTS 裡 4 版 prompt 的 TODO。
  3. 先用 5 筆試跑：LABS_EVAL_SLICE=5 uv run python -m stage0_basics.prompt_experiment
  4. 再跑全部 30 筆，把結果記到 labs/README.md 的實驗日誌。

注意：練習 0-1（common/lm.py）要先完成，否則這支程式無法執行。
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from common import LM

DATA = Path(__file__).parent / "eval_data" / "emails.jsonl"
LABELS = ("urgent", "normal", "spam")


def load_emails() -> list[dict]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = os.environ.get("LABS_EVAL_SLICE")
    return rows[: int(n)] if n else rows


def format_email(e: dict) -> str:
    return f"主旨：{e['subject']}\n內文：{e['body']}"


# ---- 4 版 prompt ------------------------------------------------------------
# 每一版都是「給一封信，產生 messages」的函式。只改 prompt，其他都不動，
# 這樣比較出來的差異才是 prompt 造成的。

def v1_instruction_only(e: dict) -> list[dict]:
    """V1：只有一句指令。這是 baseline。"""
    return [
        {"role": "user", "content": f"把這封信分類成 urgent、normal 或 spam。\n\n{format_email(e)}"},
    ]


def v2_few_shot(e: dict) -> list[dict]:
    """V2：加範例（few-shot）。

    TODO：在 system 或前面的 user/assistant 輪次放 3 個範例（每類一個）。
    注意：範例不要直接用 eval_data 裡的信，否則等於洩題。
    """
    raise NotImplementedError


def v3_structured(e: dict) -> list[dict]:
    """V3：要求結構化輸出。

    TODO：要求模型只輸出 JSON，例如 {"label": "spam"}，並說清楚三個類別的定義。
    想一想：「定義」寫得清楚，對 e05、e10、e18 這幾封陷阱信有沒有幫助？
    """
    raise NotImplementedError


def v4_reason_then_answer(e: dict) -> list[dict]:
    """V4：先推理再回答。

    TODO：讓模型先寫一兩句理由，最後一行才寫答案（例如 `答案：urgent`）。
    記得 parse_label 要能從這種輸出裡抓出答案。
    """
    raise NotImplementedError


PROMPTS = {
    "v1_instruction_only": v1_instruction_only,
    "v2_few_shot": v2_few_shot,
    "v3_structured": v3_structured,
    "v4_reason_then_answer": v4_reason_then_answer,
}


# ---- 解析與計分（TODO：先實作這兩個，有測試）-------------------------------

def parse_label(text: str) -> str | None:
    """TODO：從模型輸出裡抓出 urgent / normal / spam；抓不到就回傳 None。

    要能處理的輸出（見 tests/test_prompt_experiment.py）：
      "spam"、"Spam."、'{"label": "urgent"}'、"理由……\\n答案：normal"
    難點：V4 的理由裡可能提到別的類別名稱（「這不是 spam，而是……」），
    要抓的是「最後的答案」，不是第一個出現的字。
    """
    raise NotImplementedError


def score(golds: list[str], preds: list[str | None]) -> dict:
    """TODO：回傳 {"accuracy": float, "unparsed": int, "per_label": {label: recall}}。

    unparsed = 解析失敗（None）的數量，算答錯。
    per_label[label] = 該類別的 recall（金標是該類別的信裡，被答對的比例）。
    """
    raise NotImplementedError


# ---- 執行實驗（已完成）------------------------------------------------------

def run(lm: LM | None = None) -> None:
    lm = lm or LM(max_tokens=300)
    emails = load_emails()
    golds = [e["label"] for e in emails]
    print(f"model={lm.model}  共 {len(emails)} 封\n")

    for name, build in PROMPTS.items():
        try:
            build(emails[0])
        except NotImplementedError:
            print(f"{name:24s}  （尚未實作，略過）")
            continue
        before = lm.total_cost()
        outputs = [lm(build(e)) for e in emails]
        preds = [parse_label(o) for o in outputs]
        s = score(golds, preds)
        wrong = [f"{e['id']}({g}→{p})" for e, g, p in zip(emails, golds, preds) if g != p]
        per = "  ".join(f"{k}={v:.2f}" for k, v in s["per_label"].items())
        print(f"{name:24s}  acc={s['accuracy']:.2f}  {per}  無法解析={s['unparsed']}  "
              f"本次花費=${lm.total_cost() - before:.4f}")
        if wrong:
            print(f"{'':24s}  答錯：{', '.join(wrong)}")
    print(f"\n各類別分布：{dict(Counter(golds))}")


if __name__ == "__main__":
    run()
