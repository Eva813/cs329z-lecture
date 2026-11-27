"""練習 1-3 的測試（用假的模型和假的檢索，不花錢、不用網路）。

    uv run pytest stage1_rag/test_agentic.py

建議照檔案順序一個一個做到綠燈：parse_action → run_agent → check_citations。
最後的資料檢查、is_correct、one_shot_answer 是已完成的部分，parse_action 做完就應該是綠燈。
"""

import pytest

from common.lm import ScriptedLM, ScriptExhausted
from stage1_rag.agentic import (
    FORMAT_REMINDER,
    Answer,
    CitationReport,
    Search,
    check_citations,
    is_correct,
    load_questions,
    one_shot_answer,
    parse_action,
    run_agent,
)
from stage1_rag.bm25 import load_data

# ---- parse_action --------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("SEARCH: error E-3307", Search("error E-3307")),
    ("search:   pro plan price  ", Search("pro plan price")),
    ("**SEARCH:** pro plan price", Search("pro plan price")),
    ("I should look up the error first.\nSEARCH: E-3307", Search("E-3307")),
    ("ANSWER: 5 dollars a month.\nSOURCES: d24, d09", Answer("5 dollars a month.", ("d24", "d09"))),
    ("**ANSWER:** It costs 5 dollars.\n**SOURCES:** d09", Answer("It costs 5 dollars.", ("d09",))),
    ("ANSWER: No sources here.", Answer("No sources here.", ())),
])
def test_parse_action_formats(text, expected):
    assert parse_action(text) == expected


def test_parse_action_multiline_answer():
    text = "ANSWER: First line.\nSecond line.\nSOURCES: d01"
    assert parse_action(text) == Answer("First line.\nSecond line.", ("d01",))


def test_parse_action_normalizes_sources():
    assert parse_action("ANSWER: x\nSOURCES: D24, d09 , d24").sources == ("d24", "d09")


def test_parse_action_first_action_wins():
    # 模型自己編了檢索結果還接著回答：只能接受第一個動作，等真正的結果。
    text = "SEARCH: pro price\nSearch results: [d09] ...\nANSWER: 5 dollars\nSOURCES: d09"
    assert parse_action(text) == Search("pro price")


@pytest.mark.parametrize("text", ["I am not sure.", "", "SEARCH:   ", "The answer is 5 dollars."])
def test_parse_action_returns_none_when_unparseable(text):
    assert parse_action(text) is None


# ---- run_agent -----------------------------------------------------------------

DOCS = {d["id"]: d for d in load_data()[0]}


class FakeSearch:
    """照 query 裡的關鍵字回傳固定文件，並記下每次被呼叫的 (query, k)。"""

    TABLE = {"e-3307": ["d24", "d03"], "price": ["d09", "d24"]}

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def __call__(self, query, k):
        self.calls.append((query, k))
        for keyword, ids in self.TABLE.items():
            if keyword in query.lower():
                return [DOCS[i] for i in ids[:k]]
        return []


def test_agent_searches_twice_then_answers():
    lm = ScriptedLM([
        "SEARCH: error E-3307",
        "SEARCH: pro plan price",
        "ANSWER: 5 dollars a month.\nSOURCES: d24, d09",
    ])
    search = FakeSearch()
    run = run_agent("How much to fix E-3307 by upgrading?", lm, search, k=2, max_steps=4)

    assert run.answer == Answer("5 dollars a month.", ("d24", "d09"))
    assert run.searches == ["error E-3307", "pro plan price"]
    assert run.retrieved == ["d24", "d03", "d09"]  # d24 第二次出現時不重複記
    assert run.steps == 3
    assert search.calls == [("error E-3307", 2), ("pro plan price", 2)]


def test_agent_feeds_back_its_reply_and_the_results():
    lm = ScriptedLM(["SEARCH: error E-3307", "ANSWER: Upgrade.\nSOURCES: d24"])
    run_agent("q", lm, FakeSearch(), k=2, max_steps=4)

    second_call = lm.calls[1]
    assert second_call[0]["role"] == "system"
    assert second_call[1] == {"role": "user", "content": "q"}
    assert second_call[2] == {"role": "assistant", "content": "SEARCH: error E-3307"}
    assert second_call[3]["role"] == "user"
    assert "[d24]" in second_call[3]["content"] and "[d03]" in second_call[3]["content"]


def test_agent_system_prompt_leaves_last_step_for_answer():
    lm = ScriptedLM(["ANSWER: x"])
    run_agent("q", lm, FakeSearch(), max_steps=4)
    assert "at most 3 times" in lm.calls[0][0]["content"]


def test_agent_can_answer_without_searching():
    lm = ScriptedLM(["ANSWER: I cannot find this.\nSOURCES:"])
    run = run_agent("q", lm, FakeSearch())
    assert run.answer == Answer("I cannot find this.", ())
    assert run.searches == [] and run.retrieved == [] and run.steps == 1


def test_agent_reminds_on_bad_format():
    lm = ScriptedLM(["Let me think about it.", "ANSWER: ok\nSOURCES: d01"])
    run = run_agent("q", lm, FakeSearch(), max_steps=4)
    assert lm.calls[1][-1] == {"role": "user", "content": FORMAT_REMINDER}
    assert run.answer == Answer("ok", ("d01",))
    assert run.steps == 2


def test_agent_stops_after_max_steps():
    # 劇本只有 3 句：多呼叫一次，ScriptedLM 就會拋出 ScriptExhausted。
    lm = ScriptedLM(["SEARCH: e-3307", "SEARCH: price", "SEARCH: e-3307 again"])
    try:
        run = run_agent("q", lm, FakeSearch(), max_steps=3)
    except ScriptExhausted:
        pytest.fail("呼叫模型超過 max_steps 次")
    assert run.answer is None
    assert run.steps == 3
    assert len(run.searches) == 3


def test_agent_records_full_transcript():
    lm = ScriptedLM(["SEARCH: price", "ANSWER: 5 dollars\nSOURCES: d09"])
    run = run_agent("q", lm, FakeSearch())
    roles = [m["role"] for m in run.messages]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert run.messages[-1]["content"] == "ANSWER: 5 dollars\nSOURCES: d09"


# ---- check_citations -----------------------------------------------------------


def test_check_citations_docstring_example():
    report = check_citations(["d24", "d99"], ["d24", "d03"], ["d24", "d09"])
    assert report == CitationReport(unseen=("d99",), support_recall=0.5, cited_gold=0.5)


def test_check_citations_perfect_and_empty():
    assert check_citations(["d24", "d09"], ["d09", "d24", "d01"], ["d24", "d09"]) == CitationReport(
        unseen=(), support_recall=1.0, cited_gold=1.0)
    assert check_citations([], [], ["d24"]) == CitationReport(unseen=(), support_recall=0.0, cited_gold=0.0)


def test_check_citations_keeps_order_of_unseen():
    assert check_citations(["d50", "d01", "d40"], ["d01"], ["d01"]).unseen == ("d50", "d40")


def test_check_citations_rejects_empty_gold():
    with pytest.raises(ValueError):
        check_citations(["d01"], ["d01"], [])


# ---- 已完成的部分：資料、評分、對照組 -------------------------------------------


def test_multihop_data_is_valid(monkeypatch):
    monkeypatch.delenv("LABS_EVAL_IDS", raising=False)
    questions = load_questions()
    assert len(questions) == 8
    assert len({q["id"] for q in questions}) == 8
    for q in questions:
        assert q["type"] in {"bridge", "parallel"}
        assert len(q["gold_docs"]) >= 2, f"{q['id']} 不是多跳題"
        assert set(q["gold_docs"]) <= DOCS.keys(), f"{q['id']} 的正解文件不存在"
        assert q["must_include"] and all(q["must_include"])


def test_is_correct_needs_every_group_and_whole_words():
    groups = [["2", "two"], ["e-3307"]]
    assert is_correct(Answer("You get two devices; going over shows E-3307."), groups)
    assert not is_correct(Answer("You get two devices."), groups)
    assert not is_correct(Answer("Up to 25 MB, error E-3307."), [["5", "five"], ["e-3307"]])
    assert not is_correct(None, groups)


def test_one_shot_searches_question_once():
    lm = ScriptedLM(["ANSWER: Upgrade to Pro.\nSOURCES: d24"])
    search = FakeSearch()
    run = one_shot_answer("What is E-3307?", lm, search, k=2)
    assert search.calls == [("What is E-3307?", 2)]
    assert run.retrieved == ["d24", "d03"]
    assert run.answer == Answer("Upgrade to Pro.", ("d24",))
    assert run.steps == 1
