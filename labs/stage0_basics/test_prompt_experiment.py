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


def test_eval_data_is_balanced(monkeypatch):
    monkeypatch.delenv("LABS_EVAL_SLICE", raising=False)
    rows = load_emails()
    assert len(rows) == 30
    assert len({r["id"] for r in rows}) == 30, "id 不能重複"
    for label in ("urgent", "normal", "spam"):
        assert sum(r["label"] == label for r in rows) == 10
