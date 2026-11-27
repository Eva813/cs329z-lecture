"""練習 1-3：Agentic RAG（對應 Lecture 3）。

1-1、1-2 的檢索都是「拿問題查一次」。遇到要兩篇文件才答得出來的多跳問題
（例如：E-3307 要升級 Pro → Pro 一個月多少錢？），第二篇文件常常和問題本身不像，
查一次就漏掉。這個練習把檢索包成工具，讓模型自己決定要不要查、查什麼、要不要再查。

步驟
  1. 依序實作標了 TODO 的三個函式：
       parse_action → run_agent → check_citations
     每做完一個就跑一次測試（用假的模型和假的檢索，不花錢、不用網路）：
       uv run pytest stage1_rag/test_agentic.py
  2. 測試全綠後，先跑 2 題試試（會呼叫聊天模型，免費但有次數上限）：
       LABS_EVAL_IDS=m01,m02 uv run --system-certs python -m stage1_rag.agentic
  3. 沒問題再跑全部 8 題；某一題想看過程就用 --show：
       uv run --system-certs python -m stage1_rag.agentic
       uv run --system-certs python -m stage1_rag.agentic --show m02
  4. 把結果記到 labs/README.md 的實驗日誌。

模型和程式之間的約定（寫在 AGENT_SYSTEM 裡）：模型每一輪只能回覆其中一種

    SEARCH: <要查的關鍵字>

    ANSWER: <答案>
    SOURCES: <用到的文件 id，例如 d24, d09>

程式收到 SEARCH 就去檢索，把結果當成下一則 user 訊息送回去；收到 ANSWER 就結束。
這就是最簡單的 agent loop：模型決定動作 → 程式執行 → 結果回饋給模型 → 重複。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from common.lm import LM
from stage1_rag.bm25 import BM25, DATA_DIR, doc_tokens, load_data, load_jsonl, tokenize

# 檢索函式的型別：給 (query, k)，回傳前 k 篇文件（每篇是有 id、title、text 的 dict）。
SearchFn = Callable[[str, int], list[dict]]
# 模型的型別：給 messages，回傳文字。實際執行用 common.lm.LM，測試用 ScriptedLM。
ChatFn = Callable[[Sequence[dict]], str]

DEFAULT_K = 3  # 每次檢索給模型看幾篇；刻意設小，一次查不完才看得出多跳的差別
DEFAULT_MAX_STEPS = 4  # 一題最多呼叫模型幾次（含最後回答的那一次）

AGENT_SYSTEM = """\
You answer questions about the Quillnote note-taking app using its help articles.
You cannot see any article until you search for it.

Reply with exactly ONE of these two formats per turn, and nothing else:

SEARCH: <a few keywords>

ANSWER: <the answer in one or two sentences>
SOURCES: <comma-separated ids of the articles you used, e.g. d03, d11>

Rules:
- One question may need facts from several articles. Search again with different
  keywords when the results do not contain everything you need.
- You can search at most {max_searches} times, so make each search count.
- Only cite article ids that appeared in your search results.
- If the articles do not contain the answer, say so in ANSWER."""

ONE_SHOT_SYSTEM = """\
You answer questions about the Quillnote note-taking app using ONLY the help
articles given below the question.

Reply in exactly this format, and nothing else:

ANSWER: <the answer in one or two sentences>
SOURCES: <comma-separated ids of the articles you used, e.g. d03, d11>

If the articles do not contain the answer, say so in ANSWER."""

FORMAT_REMINDER = (
    "Your reply did not follow the format. Reply with either "
    "'SEARCH: <keywords>' or 'ANSWER: ...' followed by 'SOURCES: ...'."
)


# ---- 模型的動作 ------------------------------------------------------------

@dataclass(frozen=True)
class Search:
    """模型要求檢索。"""

    query: str


@dataclass(frozen=True)
class Answer:
    """模型給出最終答案，以及它宣稱用到的文件 id。"""

    text: str
    sources: tuple[str, ...] = ()


Action = Search | Answer


# 動作所在的那一行：關鍵字前後允許 Markdown 粗體或標題符號，例如 "**SEARCH:** ..."。
_ACTION_LINE = re.compile(r"^[\s*#>]*(SEARCH|ANSWER)[\s*]*:[\s*]*(.*)$", re.IGNORECASE)
_SOURCES_LINE = re.compile(r"^[\s*#>]*SOURCES[\s*]*:(.*)$", re.IGNORECASE)
_DOC_ID = re.compile(r"\bd\d+\b", re.IGNORECASE)


def parse_action(text: str) -> Action | None:
    """TODO：把模型的回覆解析成 Search 或 Answer；看不懂就回傳 None。

    規則：
      1. 逐行找「第一個」以 SEARCH: 或 ANSWER: 開頭的行，由它決定動作。
         關鍵字不分大小寫，前後可以有 Markdown 粗體：**SEARCH:** 也算。
         這一行之前的文字（模型自己的思考）忽略。
         這一行之後如果又出現別的 SEARCH／ANSWER，也忽略：模型有時會自己捏造
         檢索結果再接著回答，只取第一個動作才能逼它等真正的結果。
      2. SEARCH：冒號後面的文字去掉前後空白就是 query；query 是空的就回傳 None。
      3. ANSWER：答案是 ANSWER: 之後、SOURCES: 那一行之前的文字（可以跨好幾行），
         去掉前後空白。SOURCES: 那一行裡所有像 d24 的 id 轉成小寫、去掉重複、
         保留原本順序，放進 sources（tuple）。沒有 SOURCES 行就是空的 tuple。

    例：
      parse_action("SEARCH: error E-3307") == Search("error E-3307")
      parse_action("ANSWER: 5 dollars a month.\\nSOURCES: D24, d09, d24")
          == Answer("5 dollars a month.", ("d24", "d09"))
      parse_action("I am not sure.") is None

    提示：上面已經準備好 _ACTION_LINE、_SOURCES_LINE、_DOC_ID 三個正規表達式。
      _ACTION_LINE.match(line) 的 group(1) 是關鍵字、group(2) 是冒號後面的文字；
      _SOURCES_LINE.match(line) 的 group(1) 是 SOURCES: 後面的文字。
    """
    lines = text.splitlines()
    # enumerate 同時拿到行號 i，ANSWER 要從第 i + 1 行開始往下讀
    for i, line in enumerate(lines):
        match = _ACTION_LINE.match(line)
        if match is None:  # 不是動作行（例如模型的思考），跳過
            continue

        keyword = match.group(1).upper()  # "search" 也要當成 "SEARCH"
        rest = match.group(2).strip()  # 冒號後面的文字

        if keyword == "SEARCH":
            return Search(rest) if rest else None

        # 走到這裡就是 ANSWER：答案可能跨好幾行，一路收集到 SOURCES 行為止
        answer_lines = [rest]
        sources: tuple[str, ...] = ()
        for following in lines[i + 1:]:
            src = _SOURCES_LINE.match(following)
            if src is not None:
                ids = [doc_id.lower() for doc_id in _DOC_ID.findall(src.group(1))]
                # dict.fromkeys 會去掉重複、保留第一次出現的順序
                sources = tuple(dict.fromkeys(ids))
                break
            if _ACTION_LINE.match(following):  # 又出現別的動作：答案到此為止
                break
            answer_lines.append(following)
        return Answer("\n".join(answer_lines).strip(), sources)

    # 每一行都不是動作行：看不懂
    return None


# ---- agent loop ------------------------------------------------------------

@dataclass
class RunResult:
    """一題的執行紀錄。"""

    answer: Answer | None  # 模型的最終答案；步數用完還沒回答就是 None
    searches: list[str] = field(default_factory=list)  # 依序執行過的 query
    retrieved: list[str] = field(default_factory=list)  # 給模型看過的文件 id，依第一次出現的順序、不重複
    steps: int = 0  # 呼叫模型的次數
    messages: list[dict] = field(default_factory=list)  # 完整對話紀錄，--show 會印出來


def format_results(query: str, hits: list[dict]) -> str:
    """把檢索結果排成送回給模型的文字，每篇前面標上 [id]，模型才知道要引用什麼。"""
    if not hits:
        return f'Search results for "{query}": no articles found. Try different keywords.'
    body = "\n".join(f"[{d['id']}] {d['title']}: {d['text']}" for d in hits)
    return f'Search results for "{query}":\n{body}'


def run_agent(
    question: str,
    lm: ChatFn,
    search: SearchFn,
    *,
    k: int = DEFAULT_K,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> RunResult:
    """TODO：跑 agent loop，回傳 RunResult。

    做法：
      1. messages 從兩則開始：
           system：AGENT_SYSTEM，把 {max_searches} 填成 max_steps - 1
                   （最後一次呼叫要留給回答）
           user：question
      2. 最多呼叫 lm(messages) max_steps 次。每次：
           a. 把模型的回覆原封不動加進 messages（role 是 "assistant"）。
           b. 用 parse_action 解析：
              - Answer：結束，回傳結果。
              - Search：呼叫 search(query, k)，記下 query 和看過的文件 id，
                再把 format_results(query, hits) 當成 user 訊息加進 messages。
              - None（格式不對）：把 FORMAT_REMINDER 當成 user 訊息加進 messages。
      3. 次數用完還沒有 Answer，回傳 answer=None。

    RunResult 的每個欄位都要填：searches、retrieved（不重複、照第一次出現的順序）、
    steps（實際呼叫模型的次數）、messages（最後的完整對話）。

    想一想：
      - 為什麼要把模型的回覆也加回 messages？拿掉會發生什麼事？
      - 格式不對時，為什麼是提醒它重來，而不是直接結束？這一次要不要算進 max_steps？

    提示：用 isinstance(action, Answer) 判斷是哪一種動作。
    """
    messages = [
        {"role": "system", "content": AGENT_SYSTEM.format(max_searches=max_steps - 1)},
        {"role": "user", "content": question},
    ]
    # 傳入同一個 list：之後對 messages 做 append，result.messages 也會跟著變
    result = RunResult(answer=None, messages=messages)

    for _ in range(max_steps):
        reply = lm(messages)
        result.steps += 1
        # 回覆要加回對話，模型下一輪才知道自己上一步做了什麼
        messages.append({"role": "assistant", "content": reply})

        action = parse_action(reply)
        if isinstance(action, Answer):
            result.answer = action
            return result

        if isinstance(action, Search):
            hits = search(action.query, k)
            result.searches.append(action.query)
            for doc in hits:
                if doc["id"] not in result.retrieved:  # 不重複、保留第一次出現的順序
                    result.retrieved.append(doc["id"])
            messages.append({"role": "user", "content": format_results(action.query, hits)})
        else:
            # 格式不對：提醒它重來，而不是直接放棄；這一次照樣算進 max_steps，避免無限重試
            messages.append({"role": "user", "content": FORMAT_REMINDER})

    # 次數用完還沒有回答，answer 維持 None
    return result


# ---- 對照組：一次性 RAG（已完成）-------------------------------------------

def one_shot_answer(question: str, lm: ChatFn, search: SearchFn, *, k: int = DEFAULT_K) -> RunResult:
    """拿問題本身檢索一次，把前 k 篇和問題一起給模型，只回答一次。"""
    hits = search(question, k)
    messages = [
        {"role": "system", "content": ONE_SHOT_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\n{format_results(question, hits)}"},
    ]
    reply = lm(messages)
    messages.append({"role": "assistant", "content": reply})
    action = parse_action(reply)
    return RunResult(
        answer=action if isinstance(action, Answer) else None,
        searches=[question],
        retrieved=[d["id"] for d in hits],
        steps=1,
        messages=messages,
    )


# ---- 評分 ------------------------------------------------------------------

@dataclass(frozen=True)
class CitationReport:
    """引用檢查的結果。"""

    unseen: tuple[str, ...]  # 引用了、但從沒出現在檢索結果裡的 id（模型自己編的）
    support_recall: float  # 正解文件有幾成被檢索到（模型「有機會」看到證據）
    cited_gold: float  # 正解文件有幾成被模型引用


def check_citations(cited: Sequence[str], retrieved: Sequence[str], gold: Sequence[str]) -> CitationReport:
    """TODO：比對模型引用的文件、實際檢索到的文件和正解文件。

    Args:
        cited: 模型在 SOURCES 寫的 id。
        retrieved: 檢索過程中給模型看過的 id。
        gold: 正解文件的 id（每題至少一篇）。

    Returns:
        CitationReport：
          unseen：cited 裡不在 retrieved 的 id，保留 cited 的順序。
          support_recall：gold 裡有幾成出現在 retrieved。
          cited_gold：gold 裡有幾成出現在 cited。

    Raises:
        ValueError: gold 是空的（無法計算比例）。

    例：check_citations(["d24", "d99"], ["d24", "d03"], ["d24", "d09"])
        == CitationReport(unseen=("d99",), support_recall=0.5, cited_gold=0.5)

    想一想：support_recall 是 1.0、答案卻錯了，問題出在檢索還是模型？反過來呢？
    """
    if not gold:
        raise ValueError("gold 是空的（無法計算比例）")
    # 轉成 set：查「在不在裡面」比 list 快，也方便算交集
    seen = set(retrieved)
    gold_set = set(gold)
    return CitationReport(
        # 用 cited 逐一檢查，才能保留原本的順序（set 沒有順序）
        unseen=tuple(doc_id for doc_id in cited if doc_id not in seen),
        support_recall=len(gold_set & seen) / len(gold_set),
        cited_gold=len(gold_set & set(cited)) / len(gold_set),
    )


def is_correct(answer: Answer | None, must_include: Sequence[Sequence[str]]) -> bool:
    """用關鍵字判斷答案對不對（已完成）。

    must_include 的每一組都要命中至少一個詞（不分大小寫、要是完整的詞）：
    [["5", "five"], ["e-3307"]] 代表答案要提到 5 或 five，而且要提到 e-3307。
    完整的詞指前後不能緊接英數字，所以 "25" 不算命中 "5"。

    這是很粗的評分：答案提到正確數字但結論錯了也會算對。7-2 會改用 LLM judge。
    """
    if answer is None:
        return False
    return all(
        any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", answer.text, re.IGNORECASE) for word in group)
        for group in must_include
    )


# ---- 執行評估（已完成）------------------------------------------------------

def load_questions() -> list[dict]:
    """讀多跳問題；設了 LABS_EVAL_IDS（例如 "m01,m02"）就只留那幾題。"""
    rows = load_jsonl(DATA_DIR / "multihop.jsonl")
    ids_env = os.environ.get("LABS_EVAL_IDS")
    if not ids_env:
        return rows
    wanted = {i.strip() for i in ids_env.split(",") if i.strip()}
    unknown = wanted - {r["id"] for r in rows}
    if unknown:
        raise ValueError(f"LABS_EVAL_IDS 有不存在的 id：{sorted(unknown)}")
    return [r for r in rows if r["id"] in wanted]


def make_search(method: str) -> SearchFn:
    """建立檢索函式。bm25 完全離線；dense、hybrid 會呼叫 embedding API（免費，但占次數）。"""
    docs, _ = load_data()
    if method == "bm25":
        index = BM25([doc_tokens(d) for d in docs])

        def search(query: str, k: int) -> list[dict]:
            return [docs[i] for i, _ in index.search(tokenize(query), k)]

        return search

    from stage1_rag.hybrid import Embedder, Retrievers  # 只有用到時才載入

    by_id = {d["id"]: d for d in docs}
    retrievers = Retrievers(docs, Embedder())
    ranked = retrievers.dense_search if method == "dense" else retrievers.hybrid_search

    def search(query: str, k: int) -> list[dict]:
        return [by_id[i] for i in ranked(query, k)]

    return search


def evaluate(method: str, k: int, max_steps: int) -> None:
    questions = load_questions()
    lm = LM(max_tokens=800)  # 預設模型會先隱藏推理，太小會沒有輸出
    search = make_search(method)
    print(f"model={lm.model}  檢索={method}  k={k}  max_steps={max_steps}  共 {len(questions)} 題\n")
    print(f"{'id':4} {'':10}{'對':>3} {'證據':>5} {'引用':>5} {'編造':>5} {'呼叫':>4}  搜尋")

    # totals[name] = [(題型, 答對, 證據召回, 引用正解, 編造數, 呼叫次數), ...]
    totals: dict[str, list[tuple[str, bool, float, float, int, int]]] = {"one-shot": [], "agentic": []}
    before = lm.total_cost()
    for q in questions:
        runs = {
            "one-shot": one_shot_answer(q["question"], lm, search, k=k),
            "agentic": run_agent(q["question"], lm, search, k=k, max_steps=max_steps),
        }
        for name, run in runs.items():
            cited = run.answer.sources if run.answer else ()
            report = check_citations(cited, run.retrieved, q["gold_docs"])
            ok = is_correct(run.answer, q["must_include"])
            totals[name].append(
                (q["type"], ok, report.support_recall, report.cited_gold, len(report.unseen), run.steps)
            )
            label = f"{q['id']}" if name == "one-shot" else q["type"][:4]
            shown = " | ".join(run.searches) if name == "agentic" else "（問題本身）"
            print(f"{label:4} {name:10}{'✓' if ok else '✗':>3} {report.support_recall:5.2f} "
                  f"{report.cited_gold:5.2f} {len(report.unseen):5d} {run.steps:4d}  {shown}")

    print()
    for name, all_rows in totals.items():
        for kind in ("bridge", "parallel", "全部"):
            rows = all_rows if kind == "全部" else [r for r in all_rows if r[0] == kind]
            if not rows:
                continue
            n = len(rows)
            print(f"{name:10} {kind:8} n={n}  準確率 {sum(r[1] for r in rows) / n:.2f}  "
                  f"證據召回 {sum(r[2] for r in rows) / n:.2f}  引用正解 {sum(r[3] for r in rows) / n:.2f}  "
                  f"編造引用 {sum(r[4] for r in rows)} 個  模型呼叫 {sum(r[5] for r in rows)} 次")
    print(f"\n本次花費 ${lm.total_cost() - before:.6f}（快取命中的呼叫不花錢、不占次數）")
    print("證據＝正解文件被檢索到的比例；引用＝正解文件被引用的比例；編造＝引用了沒看過的文件。")


def show(question_id: str, method: str, k: int, max_steps: int) -> None:
    """印出某一題 agent 的完整對話，看它每一步查了什麼、看到什麼。"""
    q = next((r for r in load_jsonl(DATA_DIR / "multihop.jsonl") if r["id"] == question_id), None)
    if q is None:
        raise SystemExit(f"找不到題目 {question_id}")
    run = run_agent(q["question"], LM(max_tokens=800), make_search(method), k=k, max_steps=max_steps)
    for m in run.messages[1:]:  # system prompt 太長，略過
        print(f"--- {m['role']} ---\n{m['content']}\n")
    print(f"正解文件：{q['gold_docs']}（{q['hop']}）")
    print(f"答對：{is_correct(run.answer, q['must_include'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="練習 1-3：Agentic RAG")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25",
                        help="檢索方法（預設 bm25：離線、不占免費次數）")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"每次檢索取幾篇（預設 {DEFAULT_K}）")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS,
                        help=f"agent 每題最多呼叫模型幾次（預設 {DEFAULT_MAX_STEPS}）")
    parser.add_argument("--show", metavar="ID", help="只跑這一題，印出 agent 的完整對話")
    args = parser.parse_args()
    if args.show:
        show(args.show, args.retriever, args.k, args.max_steps)
    else:
        evaluate(args.retriever, args.k, args.max_steps)


if __name__ == "__main__":
    main()
