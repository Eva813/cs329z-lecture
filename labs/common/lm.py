"""所有練習共用的 LLM 呼叫包裝層。

    lm = LM()
    text = lm([{"role": "system", "content": "你是助理"},
               {"role": "user", "content": "1+1=?"}])

這個檔案就是 **練習 0-1**。已經寫好的部分：
  * `_openrouter_provider`：真正連到 OpenRouter 的那段（OpenAI 相容 API）
  * `LM.__call__`：整體流程（查快取 → 檢查預算 → 呼叫模型 → 寫快取 → 記帳）
  * `ScriptedLM`：測試用的假模型，照劇本回話、不連網路

你要實作的是標了「練習 0-1」的六個方法。先跑測試看紅燈：

    uv run pytest tests/test_lm.py

全部變綠燈就完成了。設計決策（快取 key 要包含哪些東西、帳本記哪些欄位）
在每個 TODO 的說明裡有提示，但怎麼寫是你的選擇。
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Sequence

from dotenv import load_dotenv

LABS_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(LABS_ROOT / ".env")

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}

# 免費模型：價格 0，但有每分鐘／每日請求次數上限。Nvidia 會記錄使用內容（見 README）。
# 它會先做隱藏推理，max_tokens 不要設太小（建議 ≥ 500）。
# labs 練習和 HW1 開發迭代都可以繼續用這個免費模型。HW1 最後確認 live test 是否過關時，
# 再切到評分模型 "openai/gpt-6-luna"（付費，同一把 OpenRouter key 即可；在 .env 設 LABS_MODEL）。
# 原因：prompt 換模型後效果可能差很多，只有評分模型上的結果才準。
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# 單次請求的等待上限（秒）。SDK 預設 600 秒，配上重試可能卡很久。
REQUEST_TIMEOUT_S = 60.0
MAX_RETRIES = 5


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


@functools.cache
def _openrouter_client(api_key: str):
    """Return the shared OpenAI client for api_key, created on first use.

    openai is imported lazily so tests with a fake provider never load it,
    which is also why the return type is left unannotated.
    """
    from openai import OpenAI

    # max_retries：遇到 429（限流）或暫時性錯誤時，SDK 會自動等待後重試。免費模型很常被限流。
    return OpenAI(
        base_url=OPENROUTER_URL,
        api_key=api_key,
        max_retries=MAX_RETRIES,
        timeout=REQUEST_TIMEOUT_S,
    )


def _openrouter_provider(
    model: str,
    messages: Sequence[Message],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Usage]:
    """Call OpenRouter once and return the reply text and its usage."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "找不到 OPENROUTER_API_KEY：請先 `cp .env.example .env` 並填入 key。"
        )
    client = _openrouter_client(key)
    resp = client.chat.completions.create(
        model=model,
        messages=list(messages),
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"usage": {"include": True}},  # 請 OpenRouter 回報這次呼叫的實際花費
    )
    choice = resp.choices[0]
    text = choice.message.content or ""
    if choice.finish_reason == "length" and not text.strip():
        # 會推理的模型，隱藏推理也算在 max_tokens 裡，可能還沒寫出答案就用完了。
        raise RuntimeError(
            f"{model} 用完了 max_tokens={max_tokens} 卻沒有產生任何文字（多半是被隱藏推理用掉）。"
            "請把 max_tokens 調大再試。"
        )
    u = resp.usage
    if u is None:
        raise RuntimeError(f"{model} 的回應沒有 usage 欄位，無法記帳。")
    cost = float(getattr(u, "cost", 0.0) or 0.0)
    return text, Usage(u.prompt_tokens, u.completion_tokens, cost)


def _budget_from_env() -> float | None:
    """Return LABS_BUDGET_USD as a float, or None when it is unset.

    Raises:
        ValueError: If LABS_BUDGET_USD is set but is not a number.
    """
    raw = os.environ.get("LABS_BUDGET_USD")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"LABS_BUDGET_USD 必須是數字，目前是 {raw!r}") from exc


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
        self.budget_usd = (
            budget_usd if budget_usd is not None else _budget_from_env()
        )
        self.provider = provider or _openrouter_provider

    # ---- 已完成：整體流程 -------------------------------------------------

    def __call__(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = self.max_tokens if max_tokens is None else max_tokens

        key = self._cache_key(messages, temperature, max_tokens)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        self._check_budget()
        text, usage = self.provider(self.model, messages, temperature, max_tokens)
        # 空回覆多半是暫時性問題（如內容過濾），不快取，下次才會重新呼叫。
        # 但錢已經花了，照樣記帳。
        if text:
            self._cache_put(key, text)
        self._record(key, usage)
        return text

    # ---- 練習 0-1：以下六個方法由你實作（已完成） ----------------------------

    def _cache_key(
        self,
        messages: Sequence[Message],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """練習 0-1：回傳一個字串，當作這次呼叫的快取 key。

        提示：
          * 什麼情況下「同一個呼叫」應該拿到同一份快取？模型、取樣設定、訊息內容
            少了任何一個會出什麼問題？
          * dict 的 key 順序不同（{"role":..,"content":..} vs {"content":..,"role":..}）
            應該算同一個呼叫。json.dumps 有個參數可以處理。
          * 用 hashlib 把結果壓成固定長度，方便當檔名。
        """
        payload = {
            "model": self.model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "messages": [dict(m) for m in messages],
        }
        blob = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> str | None:
        """練習 0-1：從 self.cache_dir 讀出 key 對應的回覆；沒有就回傳 None。

        提示：快取要「存在磁碟上」，換一個 LM 物件（甚至重開程式）還讀得到。
        """
        try:
            return self._cache_path(key).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def _cache_put(self, key: str, text: str) -> None:
        """練習 0-1：把回覆寫進 self.cache_dir。"""
        path = self._cache_path(key)
        # 先寫暫存檔再原子替換：程式中途中斷也不會留下寫一半的快取。
        # 暫存檔名帶 process 與 thread id，平行寫同一個 key 時才不會搶同一個檔。
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _cache_path(self, key: str) -> Path:
        """Return the cache file path for key (shared by _cache_get and _cache_put)."""
        return self.cache_dir / f"{key}.txt"

    def _record(self, key: str, usage: Usage) -> None:
        """練習 0-1：在 self.ledger_path（JSONL，一行一筆）追加一筆帳。

        至少要有：model、input_tokens、output_tokens、cost_usd。
        建議再加：時間戳、key（之後查「這筆錢花在哪個呼叫」用得到）。
        """
        record = {
            "model": self.model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": usage.cost_usd,
            "key": key,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def total_cost(self) -> float:
        """練習 0-1：讀帳本，回傳累計花費（USD）。帳本不存在時回傳 0.0。

        Raises:
            ValueError: 帳本某一行不是合法 JSON（例如寫到一半被中斷）。
        """
        if not self.ledger_path.exists():
            return 0.0
        total = 0.0
        with self.ledger_path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"帳本第 {lineno} 行格式錯誤，請檢查或刪除該行：{self.ledger_path}"
                    ) from exc
                total += record["cost_usd"]  # 缺欄位就報錯，不默默少算花費
        return total

    def _check_budget(self) -> None:
        """練習 0-1：設了 self.budget_usd 且累計花費 >= 上限時，拋出 BudgetExceeded。

        想一想：為什麼這個檢查放在「查快取之後」？
        """
        if self.budget_usd is None:  # 沒設預算就不用讀帳本
            return
        spend = self.total_cost()
        if spend >= self.budget_usd:
            raise BudgetExceeded(
                f"已達預算上限：已花 {spend:.4f} / 上限 {self.budget_usd} USD"
            )


class ScriptedLM:
    """測試用假模型：依序回傳 replies 裡的字串，並記下收到的每一組 messages。"""

    def __init__(self, replies: Sequence[str]):
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def __call__(self, messages: Sequence[Message], **_: object) -> str:
        if len(self.calls) >= len(self.replies):
            raise ScriptExhausted(
                f"劇本只有 {len(self.replies)} 句，"
                f"但被呼叫了第 {len(self.calls) + 1} 次"
            )
        self.calls.append([dict(m) for m in messages])
        return self.replies[len(self.calls) - 1]


if __name__ == "__main__":
    # 花費報表：uv run python -m common.lm
    lm = LM()
    print(f"model={lm.model}  累計花費 ${lm.total_cost():.4f}  帳本：{lm.ledger_path}")
