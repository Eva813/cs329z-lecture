"""所有練習共用的 LLM 呼叫包裝層。

    lm = LM()
    text = lm([{"role": "system", "content": "你是助理"},
               {"role": "user", "content": "1+1=?"}])

這個檔案就是 **練習 0-1**。已經寫好的部分：
  * `_openrouter_provider`：真正連到 OpenRouter 的那段（OpenAI 相容 API）
  * `LM.__call__`：整體流程（查快取 → 檢查預算 → 呼叫模型 → 寫快取 → 記帳）
  * `ScriptedLM`：測試用的假模型，照劇本回話、不連網路

你要實作的是標了 `TODO(0-1)` 的六個方法。先跑測試看紅燈：

    uv run pytest tests/test_lm.py

全部變綠燈就完成了。設計決策（快取 key 要包含哪些東西、帳本記哪些欄位）
在每個 TODO 的說明裡有提示，但怎麼寫是你的選擇。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from dotenv import load_dotenv

LABS_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(LABS_ROOT / ".env")

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}

DEFAULT_MODEL = "openai/gpt-6-luna"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    cost_usd: float


# provider 的型別：給 (model, messages, temperature, max_tokens)，回傳 (文字, 用量)。
# 測試時會換成假的 provider，所以 LM 不直接依賴 openai SDK。
Provider = Callable[[str, Sequence[Message], float, int], "tuple[str, Usage]"]


class BudgetExceeded(RuntimeError):
    """帳本累計花費達到上限時，取代真正的呼叫而拋出。"""


class ScriptExhausted(RuntimeError):
    """ScriptedLM 被呼叫的次數超過劇本長度。"""


def _openrouter_provider(model: str, messages: Sequence[Message], temperature: float, max_tokens: int):
    from openai import OpenAI

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("找不到 OPENROUTER_API_KEY：請先 `cp .env.example .env` 並填入 key。")
    client = OpenAI(base_url=OPENROUTER_URL, api_key=key)
    resp = client.chat.completions.create(
        model=model,
        messages=list(messages),
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"usage": {"include": True}},  # 請 OpenRouter 回報這次呼叫的實際花費
    )
    text = resp.choices[0].message.content or ""
    u = resp.usage
    cost = float(getattr(u, "cost", 0.0) or 0.0)
    return text, Usage(u.prompt_tokens, u.completion_tokens, cost)


class LM:
    def __init__(
        self,
        model: str | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        cache_dir: str | Path | None = None,
        budget_usd: float | None = None,
        provider: Provider | None = None,
    ):
        self.model = model or os.environ.get("LABS_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else LABS_ROOT / ".lm_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.cache_dir / "ledger.jsonl"
        env_budget = os.environ.get("LABS_BUDGET_USD")
        self.budget_usd = budget_usd if budget_usd is not None else (float(env_budget) if env_budget else None)
        self.provider = provider or _openrouter_provider

    # ---- 已完成：整體流程 -------------------------------------------------

    def __call__(self, messages: Sequence[Message], *, temperature: float | None = None,
                 max_tokens: int | None = None) -> str:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = self.max_tokens if max_tokens is None else max_tokens

        key = self._cache_key(messages, temperature, max_tokens)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        self._check_budget()
        text, usage = self.provider(self.model, messages, temperature, max_tokens)
        self._cache_put(key, text)
        self._record(key, usage)
        return text

    # ---- TODO(0-1)：以下六個方法由你實作 -----------------------------------

    def _cache_key(self, messages: Sequence[Message], temperature: float, max_tokens: int) -> str:
        """TODO(0-1) 回傳一個字串，當作這次呼叫的快取 key。

        提示：
          * 什麼情況下「同一個呼叫」應該拿到同一份快取？模型、取樣設定、訊息內容
            少了任何一個會出什麼問題？
          * dict 的 key 順序不同（{"role":..,"content":..} vs {"content":..,"role":..}）
            應該算同一個呼叫。json.dumps 有個參數可以處理。
          * 用 hashlib 把結果壓成固定長度，方便當檔名。
        """
        raise NotImplementedError

    def _cache_get(self, key: str) -> str | None:
        """TODO(0-1) 從 self.cache_dir 讀出 key 對應的回覆；沒有就回傳 None。

        提示：快取要「存在磁碟上」，換一個 LM 物件（甚至重開程式）還讀得到。
        """
        raise NotImplementedError

    def _cache_put(self, key: str, text: str) -> None:
        """TODO(0-1) 把回覆寫進 self.cache_dir。"""
        raise NotImplementedError

    def _record(self, key: str, usage: Usage) -> None:
        """TODO(0-1) 在 self.ledger_path（JSONL，一行一筆）追加一筆帳。

        至少要有：model、input_tokens、output_tokens、cost_usd。
        建議再加：時間戳、key（之後查「這筆錢花在哪個呼叫」用得到）。
        """
        raise NotImplementedError

    def total_cost(self) -> float:
        """TODO(0-1) 讀帳本，回傳累計花費（USD）。帳本不存在時回傳 0.0。"""
        raise NotImplementedError

    def _check_budget(self) -> None:
        """TODO(0-1) 設了 self.budget_usd 且累計花費 >= 上限時，拋出 BudgetExceeded。

        想一想：為什麼這個檢查放在「查快取之後」？
        """
        raise NotImplementedError


class ScriptedLM:
    """測試用假模型：依序回傳 replies 裡的字串，並記下收到的每一組 messages。"""

    def __init__(self, replies: Sequence[str]):
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def __call__(self, messages: Sequence[Message], **_: object) -> str:
        if len(self.calls) >= len(self.replies):
            raise ScriptExhausted(f"劇本只有 {len(self.replies)} 句，但被呼叫了第 {len(self.calls) + 1} 次")
        self.calls.append([dict(m) for m in messages])
        return self.replies[len(self.calls) - 1]


if __name__ == "__main__":
    # 花費報表：uv run python -m common.lm
    lm = LM()
    print(f"model={lm.model}  累計花費 ${lm.total_cost():.4f}  帳本：{lm.ledger_path}")
