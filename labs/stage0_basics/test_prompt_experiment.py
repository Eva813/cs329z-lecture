"""練習 0-2 的解析與計分測試（不花錢）。

    uv run pytest stage0_basics
"""

import pytest

from stage0_basics.prompt_experiment import load_emails, parse_label, score


@pytest.mark.parametrize("text, expected", [
    ("spam", "spam"),
    ("Spam.", "spam"),
    ("  URGENT\n", "urgent"),
    ('{"label": "urgent"}', "urgent"),
    ('```json\n{"label": "normal"}\n```', "normal"),
    ("這封信要求點連結輸入密碼，是典型釣魚。\n答案：spam", "spam"),
    ("看起來像 spam，但其實是同事的玩笑。\n答案：normal", "normal"),
    ("我不確定", None),
    ("", None),
])
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_score():
    golds = ["urgent", "urgent", "normal", "spam"]
    preds = ["urgent", "normal", "normal", None]
    s = score(golds, preds)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["unparsed"] == 1
    assert s["per_label"]["urgent"] == pytest.approx(0.5)
    assert s["per_label"]["normal"] == pytest.approx(1.0)
    assert s["per_label"]["spam"] == pytest.approx(0.0)


def test_score_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        score(["urgent", "spam"], ["urgent"])


def test_eval_data_is_balanced(monkeypatch):
    monkeypatch.delenv("LABS_EVAL_SLICE", raising=False)
    monkeypatch.delenv("LABS_EVAL_IDS", raising=False)
    rows = load_emails()
    assert len(rows) == 30
    assert len({r["id"] for r in rows}) == 30, "id 不能重複"
    for label in ("urgent", "normal", "spam"):
        assert sum(r["label"] == label for r in rows) == 10


def test_eval_ids_selects_given_emails_in_file_order(monkeypatch):
    monkeypatch.delenv("LABS_EVAL_SLICE", raising=False)
    monkeypatch.setenv("LABS_EVAL_IDS", "e22, e01,e11")
    rows = load_emails()
    assert [r["id"] for r in rows] == ["e01", "e11", "e22"]


def test_eval_ids_rejects_unknown_id(monkeypatch):
    monkeypatch.delenv("LABS_EVAL_SLICE", raising=False)
    monkeypatch.setenv("LABS_EVAL_IDS", "e01,e99")
    with pytest.raises(ValueError, match="e99"):
        load_emails()


def test_eval_ids_and_slice_cannot_both_be_set(monkeypatch):
    monkeypatch.setenv("LABS_EVAL_IDS", "e01")
    monkeypatch.setenv("LABS_EVAL_SLICE", "5")
    with pytest.raises(ValueError, match="擇一"):
        load_emails()
