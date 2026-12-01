"""練習 2-1：工具註冊表 + Schema 驗證（對應 Lecture 4）。

1-3 只有一個 search 工具，格式是用文字約定的（SEARCH: ...），解析起來很麻煩。
正式的作法是 function calling：先用 JSON Schema 告訴模型「有哪些工具、每個參數是什麼型別」，
模型回傳結構化的呼叫 {"name": "search_docs", "arguments": {"query": "...", "k": 3}}，
程式驗證參數、執行工具，再把結果送回去。

這個練習要做出一個工具註冊表：
  * 在函式上加 @registry.tool，就自動從「函式名稱、docstring、型別提示」產生工具說明。
  * 模型傳錯參數時不讓程式當掉，而是回傳一段清楚的錯誤訊息，讓模型自己修正重試。

步驟
  1. 依序實作標了 TODO 的五個函式：
       type_to_schema → function_to_schema → validate_arguments
       → ToolRegistry.tool → ToolRegistry.call
     每做完一個就跑一次測試（完全離線，不呼叫模型）：
       uv run pytest stage2_tools
  2. 測試全綠後，看 Quillnote 示範工具產生的 schema，以及一次「傳錯參數 → 修正」的過程：
       uv run python -m stage2_tools.registry
  3. 把觀察記到 labs/README.md 的實驗日誌。

產生出來的工具說明長這樣（和 MCP 的 tools/list 回傳的格式相同）：

    {
      "name": "search_docs",
      "description": "Search the Quillnote help articles and return the top matches.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "query": {"type": "string", "description": "Keywords to search for."},
          "k": {"type": "integer", "description": "How many articles to return.", "default": 3}
        },
        "required": ["query"],
        "additionalProperties": false
      }
    }
"""

from __future__ import annotations

import inspect
import json
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

# ---- docstring 解析（已完成）---------------------------------------------------

_ARGS_HEADER = re.compile(r"^\s*Args:\s*$")
_SECTION_HEADER = re.compile(r"^\s*(Returns|Raises|Yields|Examples?|Notes?):\s*$")
_ARG_LINE = re.compile(r"^\s+(\w+)\s*(?:\([^)]*\))?:\s*(.*)$")


def parse_docstring(fn: Callable[..., Any]) -> tuple[str, dict[str, str]]:
    """從 Google 風格的 docstring 取出（摘要, {參數名稱: 說明}）。

    摘要是第一段（第一個空行之前）合成一行；參數說明來自 Args: 區段，
    說明換行時，縮排更深的後續行會接在同一個參數後面。
    """
    doc = inspect.getdoc(fn) or ""
    lines = doc.splitlines()
    summary_lines: list[str] = []
    for line in lines:
        if not line.strip():
            break
        summary_lines.append(line.strip())

    params: dict[str, str] = {}
    in_args, current = False, None
    for line in lines:
        if _ARGS_HEADER.match(line):
            in_args = True
            continue
        if not in_args:
            continue
        if _SECTION_HEADER.match(line) or (line.strip() and not line.startswith(" ")):
            break
        if (m := _ARG_LINE.match(line)) and line.startswith("    ") and not line.startswith("        "):
            current = m.group(1)
            params[current] = m.group(2).strip()
        elif current and line.strip():
            params[current] = f"{params[current]} {line.strip()}"
    return " ".join(summary_lines), params


# ---- 型別 → JSON Schema（TODO）---------------------------------------------------

_SIMPLE_TYPES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def type_to_schema(annotation: Any) -> dict[str, Any]:
    """把一個 Python 型別提示轉成 JSON Schema。

    要支援：
      str → {"type": "string"}       int → {"type": "integer"}
      float → {"type": "number"}     bool → {"type": "boolean"}
      list[X] → {"type": "array", "items": type_to_schema(X)}
      Literal["a", "b"] → {"type": "string", "enum": ["a", "b"]}
        （Literal 裡的值都是同一種型別，type 就取那個值的型別；只需要支援字串和整數）

    Raises:
        TypeError: 其他型別（例如 dict、自訂類別、沒有寫元素型別的 list），
            錯誤訊息要包含那個型別，方便找出是哪個參數寫錯。

    提示：
      * _SIMPLE_TYPES 已經準備好四種基本型別的對照。
      * typing.get_origin(list[str]) 是 list，typing.get_args(list[str]) 是 (str,)。
      * typing.get_origin(Literal["a", "b"]) 是 Literal，get_args 是 ("a", "b")。

    選做（已完成）：可以是 null 的型別：
      X | None → 先轉 X，再把 "type" 改成 [X 的 type, "null"]：
        str | None           → {"type": ["string", "null"]}
        Optional[int]        → {"type": ["integer", "null"]}
        list[str] | None     → {"type": ["array", "null"], "items": {"type": "string"}}
        Literal["a"] | None  → {"type": ["string", "null"], "enum": ["a", None]}
          （enum 也要加上 None：JSON Schema 的 enum 會把不在清單裡的值擋掉，null 也一樣）
      拿掉 NoneType 後不是剛好剩一個型別（int | str、int | str | None）→ TypeError。

    選做提示：
      * str | None 的 origin 是 types.UnionType（要 import types）；
        Optional[str] 和 Literal["a"] | None 的 origin 卻是 typing.Union。兩種都要認得。
      * get_args(str | None) 是 (str, NoneType)；NoneType 就是 type(None)。
      * 這個分支要放在哪裡？想想 X 本身可能是 list 或 Literal，要先處理 X 再加上 "null"。
    """
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    # X | None：str | None 的 origin 是 types.UnionType，Optional[str]、Literal[...] | None 是 typing.Union
    if origin in (types.UnionType, typing.Union):
        non_null = [a for a in args if a is not type(None)]
        # 沒有 None（int | str），或拿掉 None 後不只一個型別（int | str | None），都不支援
        if len(non_null) == len(args) or len(non_null) != 1:
            raise TypeError(f"Unsupported union type: {annotation!r} (only X | None is supported)")
        schema = type_to_schema(non_null[0])  # 遞迴：X 可能是 list 或 Literal，先照原本的規則轉
        schema["type"] = [schema["type"], "null"]
        if "enum" in schema:
            # enum 會擋掉不在清單裡的值，不加 None 的話 null 會被擋下來
            schema["enum"] = [*schema["enum"], None]
        return schema

    if annotation in _SIMPLE_TYPES:
        return {"type": _SIMPLE_TYPES[annotation]}
    if origin is list and len(args) == 1:
        return {"type": "array", "items": type_to_schema(args[0])}
    if origin is Literal and args:
        first_type = type(args[0])
        if first_type not in (str, int):
            raise TypeError(f"Unsupported Literal type: {first_type!r}")
        # 用 type() is 比對而不是 isinstance：bool 是 int 的子類別，Literal[1, True] 也要算混用
        if any(type(a) is not first_type for a in args):
            raise TypeError(f"Mixed Literal types: {args!r}")
        return {"type": _SIMPLE_TYPES[first_type], "enum": list(args)}
    raise TypeError(f"Unsupported type: {annotation!r}")


def function_to_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """從函式產生工具說明：{"name", "description", "inputSchema"}。

    規則：
      1. name 是函式名稱；description 是 docstring 的摘要（用 parse_docstring 取得）。
         沒有摘要就拋出 ValueError：模型只能靠說明決定要不要用這個工具，不能空白。
      2. inputSchema 是 {"type": "object", "properties": {...}, "required": [...],
         "additionalProperties": False}。
      3. 每個參數一個 property：先用 type_to_schema 轉型別；docstring 的 Args: 有說明就加
         "description"；有預設值就加 "default"。
      4. 沒有預設值的參數放進 required，順序和函式參數相同。
      5. 參數沒有型別提示，或是 *args、**kwargs，就拋出 TypeError（模型無法知道要傳什麼）。

    提示：
      * inspect.signature(fn).parameters 依序給你每個參數；param.default 沒有預設值時是
        inspect.Parameter.empty，param.kind 可以看出是不是 *args（VAR_POSITIONAL）、
        **kwargs（VAR_KEYWORD）。
      * 這個檔案開頭有 `from __future__ import annotations`，型別提示會變成字串。
        用 typing.get_type_hints(fn) 取得真正的型別，不要直接用 param.annotation。
    """
    summary, arg_docs = parse_docstring(fn)
    if not summary:
        raise ValueError(f"Tool {fn.__name__!r} needs a docstring summary")

    hints = typing.get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in inspect.signature(fn).parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"Tool {fn.__name__!r}: *args / **kwargs are not supported ({name!r})")
        if name not in hints:
            raise TypeError(f"Tool {fn.__name__!r}: parameter {name!r} has no type hint")

        try:
            prop = type_to_schema(hints[name])
        except TypeError as exc:
            # 補上工具與參數名稱，錯誤訊息才找得到是哪裡寫錯
            raise TypeError(f"Tool {fn.__name__!r}, parameter {name!r}: {exc}") from exc

        if name in arg_docs:
            prop["description"] = arg_docs[name]
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = param.default
        properties[name] = prop

    return {
        "name": fn.__name__,
        "description": summary,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


# ---- 參數驗證 -------------------------------------------------------------------

def _json_type_name(value: Any) -> str:
    """回傳 value 在 JSON 裡的型別名稱，用在錯誤訊息的「got 什麼」。"""
    # bool 要排在 int 前面：isinstance(True, int) 也是 True
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


# 每種 JSON 型別可以接受哪些 _json_type_name 的結果；number 也接受整數
_ACCEPTED_TYPES: dict[str, frozenset[str]] = {
    "string": frozenset({"string"}),
    "integer": frozenset({"integer"}),
    "number": frozenset({"integer", "number"}),
    "boolean": frozenset({"boolean"}),
    "array": frozenset({"array"}),
    "null": frozenset({"null"}),
}


def _check_value(path: str, value: Any, schema: dict[str, Any]) -> list[str]:
    """檢查一個值符不符合一個 property schema，回傳錯誤訊息；path 是訊息開頭的參數名稱。

    選做（已完成）：可以是 null 的型別：
      schema["type"] 可能是字串 "string"，也可能是陣列 ["string", "null"]。
        * 值符合陣列裡任一個型別就算對；都不符合時，訊息用 " or " 連接：
            "lang: expected string or null, got integer"
        * _ACCEPTED_TYPES 也要加上 "null"。
        * 值是 None 而且允許 null 時，就不用再檢查 items（None 沒有元素可以檢查）。
          enum 照常檢查：type_to_schema 已經把 None 加進 enum 了。
      陣列裡的元素還是照原本的規則：list[str] | None 允許整個參數是 null，
      但 ["a", None] 的第 1 個元素仍然是錯的（"tags[1]: expected string, got null"）。
    """
    # type 可能是 "string"，也可能是 ["string", "null"]；一律轉成清單，符合任一個就算對
    raw_type = schema["type"]
    expected: list[str] = raw_type if isinstance(raw_type, list) else [raw_type]
    got = _json_type_name(value)
    if not any(got in _ACCEPTED_TYPES[t] for t in expected):
        return [f"{path}: expected {' or '.join(expected)}, got {got}"]

    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(v) for v in schema["enum"])
        return [f"{path}: must be one of {allowed}, got {value!r}"]

    # 看「值」是不是陣列，而不是看 schema：["array", "null"] 收到 None 時不用檢查元素
    if got == "array":
        errors: list[str] = []
        for i, item in enumerate(value):
            errors.extend(_check_value(f"{path}[{i}]", item, schema["items"]))
        return errors
    return []


def validate_arguments(input_schema: dict[str, Any], arguments: Any) -> list[str]:
    """檢查模型傳來的 arguments 符不符合 input_schema，回傳錯誤訊息的 list（沒錯就是空的）。

    錯誤訊息是寫給模型看的，要讓它知道哪個參數、哪裡錯、該怎麼改。每一則都以參數名稱開頭：

      arguments 不是 dict  → "arguments: expected an object, got <型別>"（只回這一則）
      多傳了沒定義的參數   → "<名稱>: unknown argument (allowed: query, k)"
      少傳必填參數        → "<名稱>: missing required argument"
      型別不對            → "<名稱>: expected integer, got string"
      不在 enum 裡        → "<名稱>: must be one of 'USD', 'EUR', got 'JPY'"
      array 裡某個元素錯了 → "<名稱>[1]: expected string, got integer"

    型別對照（JSON 的型別名稱）：string↔str、integer↔int、number↔int 或 float、
    boolean↔bool、array↔list。描述「got 什麼」時也用 JSON 的名稱（None 是 null）。

    陷阱：Python 的 bool 是 int 的子類別，isinstance(True, int) 是 True。
    但模型傳 true 給 integer 參數，一定是它搞錯了，要算型別錯誤。

    提示：把「一個值符不符合一個 property schema」寫成一個小函式，array 的元素
    就能遞迴呼叫它。
    """
    if not isinstance(arguments, dict):
        return [f"arguments: expected an object, got {_json_type_name(arguments)}"]

    properties: dict[str, Any] = input_schema["properties"]
    errors: list[str] = []
    for name, value in arguments.items():
        if name in properties:
            errors.extend(_check_value(name, value, properties[name]))
        elif input_schema.get("additionalProperties") is False:
            errors.append(f"{name}: unknown argument (allowed: {', '.join(properties)})")

    errors.extend(
        f"{name}: missing required argument"
        for name in input_schema.get("required", [])
        if name not in arguments
    )
    return errors


# ---- 工具註冊表 -----------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """註冊好的工具：產生出來的說明，加上真正要執行的函式。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]


@dataclass(frozen=True)
class ToolResult:
    """執行工具的結果。content 會原封不動送回給模型，失敗時以 "Error:" 開頭。"""

    ok: bool
    content: str


class ToolRegistry:
    """一組可以給模型使用的工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator：把 fn 註冊成工具，再把 fn 原封不動回傳。

            registry = ToolRegistry()

            @registry.tool
            def get_doc(doc_id: str) -> str:
                ...

        規則：
          1. 用 function_to_schema(fn) 產生說明，包成 Tool 存進 self._tools（key 是工具名稱）。
          2. 同名的工具已經註冊過，就拋出 ValueError（後註冊的會悄悄蓋掉前一個，很難除錯）。
          3. 回傳 fn 本身，加了 decorator 之後，get_doc("d01") 還是能照常直接呼叫。

        想一想：decorator 只是語法糖。@registry.tool 寫在 def 上面，等於定義完函式之後
        執行 get_doc = registry.tool(get_doc)。所以這個方法「回傳什麼」，名稱 get_doc
        之後就會指向什麼。
        """
        schema = function_to_schema(fn)
        name = schema["name"]
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")

        self._tools[name] = Tool(
            name=name,
            description=schema["description"],
            input_schema=schema["inputSchema"],
            fn=fn,
        )
        return fn

    def list_tools(self) -> list[dict[str, Any]]:
        """回傳所有工具的說明，格式和 MCP 的 tools/list 相同（已完成）。"""
        return [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self._tools.values()
        ]

    def call(self, name: str, arguments: Any) -> ToolResult:
        """執行模型要求的工具呼叫，回傳 ToolResult。不管模型傳什麼，都不能讓程式當掉。

        依序處理：
          1. 沒有這個工具 → ToolResult(False, "Error: unknown tool '<name>'. Available tools: a, b")
          2. 參數驗證失敗 → ToolResult(False, ...)，內容第一行是
             "Error: invalid arguments for tool '<name>':"，之後每則錯誤一行，以 "- " 開頭。
          3. 執行工具時拋出例外 → ToolResult(False, "Error: tool '<name>' failed: <例外類別>: <訊息>")
             例如 "Error: tool 'get_doc' failed: KeyError: 'd99'"。
          4. 成功 → ToolResult(True, 內容)：回傳值是 str 就直接用；其他型別用
             json.dumps(..., ensure_ascii=False) 轉成文字（模型只看得懂文字）。

        沒傳的選填參數不用自己補預設值：直接 fn(**arguments)，Python 會用函式本身的預設值。

        想一想：
          - 為什麼失敗時是「回傳錯誤訊息」，而不是 raise？誰會讀這段訊息？
          - 第 3 步捕捉的例外範圍要多大？為什麼這裡可以用比較寬的 except Exception？
        """
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools)
            return ToolResult(False, f"Error: unknown tool '{name}'. Available tools: {available}")

        errors = validate_arguments(tool.input_schema, arguments)
        if errors:
            lines = [f"Error: invalid arguments for tool '{name}':", *(f"- {e}" for e in errors)]
            return ToolResult(False, "\n".join(lines))

        # 這裡是模型和工具之間的邊界：工具可能拋出任何例外，全部轉成錯誤訊息回給模型，
        # 讓它決定要修正參數還是換別的做法。json.dumps 也包進來，回傳值無法序列化時同樣不會當掉。
        try:
            result = tool.fn(**arguments)
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 邊界：任何工具錯誤都要回給模型，不能讓 agent 當掉
            return ToolResult(False, f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}")
        return ToolResult(True, content)


# ---- 示範：Quillnote 的工具（已完成）---------------------------------------------

def build_quillnote_registry() -> ToolRegistry:
    """建立 Quillnote 說明文件的三個工具。3-1 的 agent 也會用到這個註冊表。"""
    from stage1_rag.bm25 import BM25, doc_tokens, load_data, tokenize

    docs, _ = load_data()
    by_id = {d["id"]: d for d in docs}
    index = BM25([doc_tokens(d) for d in docs])
    registry = ToolRegistry()

    @registry.tool
    def search_docs(query: str, k: int = 3) -> list[dict[str, str]]:
        """Search the Quillnote help articles and return the top matches.

        Args:
            query: Keywords to search for.
            k: How many articles to return.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        return [{"id": docs[i]["id"], "title": docs[i]["title"]} for i, _ in index.search(tokenize(query), k)]

    @registry.tool
    def get_doc(doc_id: str) -> str:
        """Return the full text of one help article.

        Args:
            doc_id: Article id from search_docs, such as d09.
        """
        doc = by_id[doc_id]
        return f"[{doc['id']}] {doc['title']}: {doc['text']}"

    @registry.tool
    def convert_price(amount: float, currency: Literal["USD", "EUR", "TWD"]) -> str:
        """Convert a price in US dollars to another currency.

        Args:
            amount: Price in US dollars.
            currency: Target currency code.
        """
        rates = {"USD": 1.0, "EUR": 0.92, "TWD": 32.0}  # 示範用的固定匯率
        return f"{amount * rates[currency]:.2f} {currency}"

    return registry


def demo() -> None:
    registry = build_quillnote_registry()
    print("=== tools/list：模型看到的工具說明 ===\n")
    print(json.dumps(registry.list_tools(), indent=2, ensure_ascii=False))

    print("\n=== tools/call：模擬模型傳錯參數，再根據錯誤訊息修正 ===")
    calls = [
        ("search_docs", {"query": "E-3307", "k": "three"}),
        ("search_docs", {"query": "E-3307", "k": 3}),
        ("get_doc", {"doc_id": "d99"}),
        ("get_doc", {"doc_id": "d24"}),
        ("convert_price", {"amount": 5, "currency": "JPY"}),
        ("convert_price", {"amount": 5, "currency": "TWD"}),
        ("delete_account", {}),
    ]
    for name, arguments in calls:
        result = registry.call(name, arguments)
        print(f"\n→ {name}({json.dumps(arguments, ensure_ascii=False)})")
        print(("  ✓ " if result.ok else "  ✗ ") + result.content.replace("\n", "\n    "))


if __name__ == "__main__":
    demo()
