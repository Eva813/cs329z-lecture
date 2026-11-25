"""練習 0-1 的驗收測試。全部用假 provider，不連網路、不花錢。

    uv run pytest tests/test_lm.py
"""

import json

import pytest

from common.lm import LM, BudgetExceeded, ScriptedLM, ScriptExhausted, Usage

MSGS = [{"role": "system", "content": "你是助理"}, {"role": "user", "content": "1+1=?"}]


class FakeProvider:
    """每次呼叫回傳不同文字、花 0.01 美元，並記錄被呼叫了幾次。"""

    def __init__(self, cost: float = 0.01):
        self.n = 0
        self.cost = cost

    def __call__(self, model, messages, temperature, max_tokens):
        self.n += 1
        return f"reply-{self.n}", Usage(input_tokens=10, output_tokens=5, cost_usd=self.cost)


@pytest.fixture
def make_lm(tmp_path):
    def _make(**kw):
        provider = kw.pop("provider", None) or FakeProvider()
        return LM(model="test/fake", cache_dir=tmp_path, provider=provider, **kw), provider
    return _make


# ---- 快取 ------------------------------------------------------------------

def test_same_call_hits_cache(make_lm):
    lm, p = make_lm()
    assert lm(MSGS) == "reply-1"
    assert lm(MSGS) == "reply-1"
    assert p.n == 1, "同樣的呼叫第二次應該從快取拿，不該再打 provider"


def test_cache_survives_new_instance(make_lm, tmp_path):
    lm1, p = make_lm()
    lm1(MSGS)
    lm2 = LM(model="test/fake", cache_dir=tmp_path, provider=p)
    assert lm2(MSGS) == "reply-1"
    assert p.n == 1, "快取要存在磁碟上，換一個 LM 物件也要讀得到"


def test_dict_key_order_does_not_matter(make_lm):
    lm, p = make_lm()
    lm(MSGS)
    reordered = [{"content": m["content"], "role": m["role"]} for m in MSGS]
    lm(reordered)
    assert p.n == 1, "dict 的 key 順序不同，內容一樣，應該算同一個呼叫"


@pytest.mark.parametrize("change", ["content", "temperature", "max_tokens", "model"])
def test_different_call_misses_cache(make_lm, tmp_path, change):
    lm, p = make_lm()
    lm(MSGS)
    if change == "content":
        lm([MSGS[0], {"role": "user", "content": "2+2=?"}])
    elif change == "temperature":
        lm(MSGS, temperature=0.7)
    elif change == "max_tokens":
        lm(MSGS, max_tokens=50)
    else:
        LM(model="test/other", cache_dir=tmp_path, provider=p)(MSGS)
    assert p.n == 2, f"改了 {change} 就是不同的呼叫，不能拿到舊的快取"


# ---- 帳本 ------------------------------------------------------------------

def test_ledger_one_line_per_provider_call(make_lm):
    lm, _ = make_lm()
    lm(MSGS)
    lm(MSGS)  # 快取命中，不該記帳
    lm(MSGS, temperature=0.5)
    lines = lm.ledger_path.read_text().strip().splitlines()
    assert len(lines) == 2, "只有真的打到 provider 的呼叫才記帳"
    row = json.loads(lines[0])
    for field in ("model", "input_tokens", "output_tokens", "cost_usd"):
        assert field in row, f"帳本缺少欄位 {field}"
    assert row["model"] == "test/fake"


def test_total_cost(make_lm):
    lm, _ = make_lm()
    assert lm.total_cost() == 0.0, "帳本不存在時應回傳 0.0"
    lm(MSGS)
    lm(MSGS, temperature=0.3)
    assert lm.total_cost() == pytest.approx(0.02)


# ---- 預算 ------------------------------------------------------------------

def test_budget_blocks_new_calls(make_lm):
    lm, p = make_lm(budget_usd=0.02)
    lm(MSGS)
    lm(MSGS, temperature=0.1)          # 累計 0.02，達到上限
    with pytest.raises(BudgetExceeded):
        lm(MSGS, temperature=0.2)
    assert p.n == 2, "超過預算時不能再呼叫 provider"


def test_budget_still_allows_cache_hits(make_lm):
    lm, p = make_lm(budget_usd=0.01)
    lm(MSGS)                           # 累計 0.01，達到上限
    assert lm(MSGS) == "reply-1", "快取命中不花錢，超過預算也應該能拿"
    assert p.n == 1


# ---- ScriptedLM（已提供，確認行為）-------------------------------------------

def test_scripted_lm():
    lm = ScriptedLM(["a", "b"])
    assert lm(MSGS) == "a"
    assert lm(MSGS) == "b"
    assert lm.calls[0] == MSGS
    with pytest.raises(ScriptExhausted):
        lm(MSGS)


# ---- live：真的打一次模型（會花一點點錢）--------------------------------------

@pytest.mark.live
def test_live_roundtrip():
    lm = LM(max_tokens=20)
    text = lm([{"role": "user", "content": "只回答一個阿拉伯數字：1+1=?"}])
    print(f"\n模型回覆：{text!r}  累計花費 ${lm.total_cost():.5f}")
    assert "2" in text
