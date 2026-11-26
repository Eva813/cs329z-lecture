"""練習 0-2：上下文工程對照實驗（對應 Lecture 2）。

同一個任務（信件分成 urgent / normal / spam），寫 4 版 prompt，
用 30 筆標註資料比較準確率與花費。

步驟
  1. 實作 `parse_label` 和 `score`，跑 `uv run pytest stage0_basics` 直到綠燈（不花錢）。
  2. 填完 PROMPTS 裡 4 版 prompt 的 TODO。
  3. 先用 9 封小樣本試跑（每類 3 封，含全部陷阱信）：
       LABS_EVAL_IDS=e01,e05,e10,e11,e12,e18,e22,e25,e29 \
         uv run python -m stage0_basics.prompt_experiment
  4. 再跑全部 30 筆，把結果記到 labs/README.md 的實驗日誌。

注意：練習 0-1（common/lm.py）要先完成，否則這支程式無法執行。
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from common import LM

DATA = Path(__file__).parent / "eval_data" / "emails.jsonl"
LABELS = ("urgent", "normal", "spam")


def load_emails() -> list[dict]:
    """Load the eval emails, optionally narrowed by an environment variable.

    LABS_EVAL_IDS: comma-separated ids to keep, e.g. "e01,e05,e11"; rows keep
        the file's order. Use this for a small subset covering every label.
    LABS_EVAL_SLICE: keep only the first N rows. The file is sorted by label,
        so a small N contains only "urgent" emails.

    Raises:
        ValueError: If both variables are set, or LABS_EVAL_IDS names an
            unknown id.
    """
    rows = [
        json.loads(line)
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids_env = os.environ.get("LABS_EVAL_IDS")
    n = os.environ.get("LABS_EVAL_SLICE")
    if ids_env and n:
        raise ValueError("LABS_EVAL_IDS 和 LABS_EVAL_SLICE 只能擇一設定")
    if ids_env:
        wanted = {i.strip() for i in ids_env.split(",") if i.strip()}
        unknown = wanted - {r["id"] for r in rows}
        if unknown:
            raise ValueError(f"LABS_EVAL_IDS 有不存在的 id：{sorted(unknown)}")
        return [r for r in rows if r["id"] in wanted]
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

    在前面的 user/assistant 輪次放 3 個範例（每類一個）。
    範例的 user 訊息和最後真正要分類的信用完全相同的格式，答案只出現在
    assistant 那一側；否則模型會從範例的措辭（而不是信的內容）猜答案。
    指令沿用 V1 的同一句，這樣和 V1 比較時，差異只來自範例。
    範例是自己編的，刻意避開 eval_data 裡任何相似的信，避免洩題。
    """
    # 格式和 eval_data/emails.jsonl 相同：subject、body、label
    examples = [
        {
            "subject": "客戶投訴：訂單被重複扣款",
            "body": "有三位客戶反映今早的訂單被扣了兩次錢，客服電話已經塞爆，"
                    "麻煩盡快確認金流並回覆客戶。",
            "label": "urgent",
        },
        {
            "subject": "新同事下週一報到",
            "body": "下週一會有一位新的設計師加入團隊，到時候再請大家多多照顧，"
                    "座位安排在靠窗那排。",
            "label": "normal",
        },
        {
            "subject": "您的專屬貸款額度已核准",
            "body": "免審核、免保人，最高可貸 200 萬！立即點擊下方連結並填寫身分證字號，"
                    "今天就能撥款。",
            "label": "spam",
        },
    ]

    def ask(email: dict) -> dict:
        return {
            "role": "user",
            "content": f"把這封信分類成 urgent、normal 或 spam。\n\n{format_email(email)}",
        }

    messages: list[dict] = []
    for ex in examples:
        messages.append(ask(ex))
        messages.append({"role": "assistant", "content": ex["label"]})
    messages.append(ask(e))  # 要分類的信，答案留給模型回答
    return messages


# V3 和 V4 共用同一份類別定義，兩版只差在輸出格式，
# 比較出來的差異才是「先推理」造成的。
# 定義寫的是一般原則（看實際影響、不看主旨用詞），不針對特定評測信件，
# 否則等於把答案寫進 prompt。
CATEGORY_DEFINITIONS = (
    "你是郵件分類器。把每封信分成以下三類之一：\n"
    "\n"
    "- urgent：收件人需要在今天內親自處理，拖延會造成實際損失或風險，"
    "例如服務中斷、資安事件、當天截止的事項、家人或健康狀況。\n"
    "- normal：來自真實的同事、朋友或合作對象，但可以之後再處理，"
    "例如會議紀錄、例行通知、閒聊、需要回覆但不趕的事。\n"
    "- spam：廣告、詐騙或釣魚信，例如中獎、投資保證獲利、"
    "要求點連結輸入帳號密碼或個資、冒充主管或 IT 部門要求匯款或驗證。\n"
    "\n"
    "判斷原則：\n"
    "1. 依內容的實際影響判斷，不要被主旨的用詞誤導。主旨寫「緊急」不代表 urgent，"
    "主旨寫「小問題」「FYI」也可能其實很嚴重。\n"
    "2. 製造急迫感、要求點連結或提供帳密、索取金錢的信，即使看起來很急，也是 spam。\n"
)


def v3_structured(e: dict) -> list[dict]:
    """V3：要求結構化輸出。

    要求模型只輸出 JSON，例如 {"label": "spam"}，並說清楚三個類別的定義。
    想一想：「定義」寫得清楚，對 e05、e10、e18 這幾封陷阱信有沒有幫助？
    """
    system = (
        CATEGORY_DEFINITIONS
        + "\n"
        + '只輸出一行 JSON，格式為 {"label": "urgent" | "normal" | "spam"}，'
        "不要輸出任何其他文字。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": format_email(e)},
    ]


def v4_reason_then_answer(e: dict) -> list[dict]:
    """V4：先推理再回答。

    讓模型先寫一兩句理由，最後一行才寫答案（例如 `答案：urgent`）。
    記得 parse_label 要能從這種輸出裡抓出答案。

    類別定義和 V3 相同，只把輸出格式從 JSON 換成「理由＋答案」。
    理由限制在一兩句：預設模型已經會先做隱藏推理，寫太長容易超過 max_tokens。
    """
    system = (
        CATEGORY_DEFINITIONS
        + "\n"
        + "回答格式：\n"
        "先用一到兩句話說明判斷理由，重點放在信件內容的實際影響。\n"
        "最後一行只寫「答案：」加上類別，例如：\n"
        "答案：urgent\n"
        "最後一行之後不要再輸出任何文字。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": format_email(e)},
    ]


PROMPTS = {
    "v1_instruction_only": v1_instruction_only,
    "v2_few_shot": v2_few_shot,
    "v3_structured": v3_structured,
    "v4_reason_then_answer": v4_reason_then_answer,
}


# ---- 解析與計分（有測試）-------------------------------------------------

# 去掉包住整段輸出的 Markdown 程式碼框，例如 ```json ... ```。
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")
# 「答案：spam」或「答案: **Spam**。」：跳過冒號後的符號，抓出英文單字。
_ANSWER_RE = re.compile(r"答案\s*[:：]\W*([A-Za-z]+)")


def _to_label(word: str) -> str | None:
    """把 word 轉成合法標籤（忽略大小寫與前後標點）；不是合法標籤就回傳 None。"""
    word = word.strip().strip(".。!！\"'`*").lower()
    return word if word in LABELS else None


def parse_label(text: str) -> str | None:
    """從模型輸出裡抓出 urgent / normal / spam；抓不到就回傳 None。

    依序嘗試三種格式：
      1. 整段輸出就是標籤："spam"、"Spam."、"  URGENT\\n"。
      2. JSON 物件，可以包在程式碼框裡：'{"label": "urgent"}'。
      3. V4 的理由＋答案："理由……\\n答案：normal"。理由裡可能提到別的類別
         （「這不是 spam，而是……」），所以取「最後一個」答案。
    """
    if not text:
        return None
    text = text.strip()

    if (label := _to_label(text)) is not None:
        return label

    try:
        obj = json.loads(_CODE_FENCE_RE.sub("", text))
    except json.JSONDecodeError:
        obj = None
    # json.loads 也會接受 "42" 或 "[...]"，所以取值前要先確認是 dict。
    if isinstance(obj, dict) and isinstance(obj.get("label"), str):
        return _to_label(obj["label"])

    # findall 會找出「所有」符合「答案：xxx」的地方，結果是一個 list，例如
    #   "初步答案：spam……再想想……答案：normal" → ["spam", "normal"]
    # answers[-1] 是 list 的最後一個元素，也就是模型最後下的結論。
    # 理由裡單獨出現的 "spam"（前面沒有「答案：」）本來就不會被抓到。
    answers = _ANSWER_RE.findall(text)
    if answers:  # list 是空的（一個都沒找到）時，if 判斷為 False
        return _to_label(answers[-1])
    return None


def score(golds: list[str], preds: list[str | None]) -> dict:
    """比較金標與預測，算出準確率、解析失敗數與各類別的 recall。

    Args:
        golds: 每封信的正確標籤（金標）。
        preds: 每封信的預測標籤；解析失敗的是 None，一律算答錯。

    Returns:
        {"accuracy": float, "unparsed": int, "per_label": {label: recall}}。
        per_label[label] 是「金標為該類別的信裡，被答對的比例」。
        資料是空的、或某類別一封都沒有時，對應的比例是 0.0。

    Raises:
        ValueError: golds 和 preds 長度不同。
    """
    if len(golds) != len(preds):
        raise ValueError(f"golds 和 preds 長度不同：{len(golds)} vs {len(preds)}")
    unparsed = sum(1 for p in preds if p is None)
    correct = sum(1 for g, p in zip(golds, preds) if g == p)
    accuracy = correct / len(golds) if golds else 0.0
    per_label: dict[str, float] = {}
    for label in LABELS:
        gold_count = sum(1 for g in golds if g == label)
        correct_count = sum(
            1 for g, p in zip(golds, preds) if g == label and p == label
        )
        per_label[label] = correct_count / gold_count if gold_count else 0.0
    return {"accuracy": accuracy, "unparsed": unparsed, "per_label": per_label}


# ---- 執行實驗（已完成）------------------------------------------------------

def run(lm: LM | None = None) -> None:
    lm = lm or LM(max_tokens=500)  # 預設模型會先隱藏推理，太小會沒有輸出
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
