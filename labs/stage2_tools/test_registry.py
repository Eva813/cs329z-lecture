"""練習 2-1 的測試（完全離線，不呼叫模型）。

    uv run pytest stage2_tools

建議照檔案順序一個一個做到綠燈：
type_to_schema → function_to_schema → validate_arguments → ToolRegistry.tool → ToolRegistry.call。
最後的 Quillnote 示範工具會用到全部五個函式，全做完才會綠燈。
"""

from typing import Literal, Optional

import pytest

from stage2_tools.registry import (
    ToolRegistry,
    ToolResult,
    build_quillnote_registry,
    function_to_schema,
    parse_docstring,
    type_to_schema,
    validate_arguments,
)

# ---- 測試用的工具 ---------------------------------------------------------------


def search(query: str, k: int = 3, tags: list[str] = []) -> list[str]:  # noqa: B006 只讀不改，測試用
    """Search the notes.

    Args:
        query: Keywords to search for.
        k: How many results to return.
    """
    return [f"{query}:{i}" for i in range(k)]


def set_theme(mode: Literal["light", "dark"], strength: float = 1.0) -> str:
    """Change the app theme."""
    return f"{mode}@{strength}"


# ---- parse_docstring（已完成）---------------------------------------------------


def test_parse_docstring_reads_summary_and_args():
    summary, params = parse_docstring(search)
    assert summary == "Search the notes."
    assert params == {"query": "Keywords to search for.", "k": "How many results to return."}


# ---- type_to_schema ------------------------------------------------------------


@pytest.mark.parametrize("annotation, expected", [
    (str, {"type": "string"}),
    (int, {"type": "integer"}),
    (float, {"type": "number"}),
    (bool, {"type": "boolean"}),
    (list[int], {"type": "array", "items": {"type": "integer"}}),
    (list[list[str]], {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}),
    (Literal["USD", "EUR"], {"type": "string", "enum": ["USD", "EUR"]}),
    (Literal[1, 2, 3], {"type": "integer", "enum": [1, 2, 3]}),
])
def test_type_to_schema(annotation, expected):
    assert type_to_schema(annotation) == expected


@pytest.mark.parametrize("annotation", [dict, list, object, dict[str, int]])
def test_type_to_schema_rejects_unsupported(annotation):
    with pytest.raises(TypeError):
        type_to_schema(annotation)


# ---- function_to_schema --------------------------------------------------------


def test_function_to_schema_full_example():
    assert function_to_schema(search) == {
        "name": "search",
        "description": "Search the notes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to search for."},
                "k": {"type": "integer", "description": "How many results to return.", "default": 3},
                "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


def test_function_to_schema_literal_and_no_args_section():
    schema = function_to_schema(set_theme)["inputSchema"]
    assert schema["properties"]["mode"] == {"type": "string", "enum": ["light", "dark"]}
    assert schema["properties"]["strength"] == {"type": "number", "default": 1.0}
    assert schema["required"] == ["mode"]


def test_function_to_schema_requires_summary():
    def no_doc(x: int) -> int:
        return x

    with pytest.raises(ValueError):
        function_to_schema(no_doc)


def test_function_to_schema_requires_type_hints():
    def untyped(x):
        """Do something."""

    with pytest.raises(TypeError):
        function_to_schema(untyped)


def test_function_to_schema_rejects_varargs():
    def varargs(*names: str) -> None:
        """Do something."""

    def kwargs(**options: str) -> None:
        """Do something."""

    for fn in (varargs, kwargs):
        with pytest.raises(TypeError):
            function_to_schema(fn)


# ---- validate_arguments --------------------------------------------------------

# 直接手寫 schema，validate_arguments 的測試才不會依賴 function_to_schema 有沒有做完。
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "k": {"type": "integer", "default": 3},
        "tags": {"type": "array", "items": {"type": "string"}, "default": []},
        "currency": {"type": "string", "enum": ["USD", "EUR"]},
        "ratio": {"type": "number"},
        "exact": {"type": "boolean"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def test_valid_arguments_have_no_errors():
    args = {"query": "x", "k": 2, "tags": ["a"], "currency": "EUR", "ratio": 0.5, "exact": False}
    assert validate_arguments(SEARCH_SCHEMA, args) == []
    assert validate_arguments(SEARCH_SCHEMA, {"query": "x"}) == []


def test_number_accepts_int():
    assert validate_arguments(SEARCH_SCHEMA, {"query": "x", "ratio": 2}) == []


@pytest.mark.parametrize("arguments, expected", [
    ({"query": "x", "k": "three"}, "k: expected integer, got string"),
    ({"query": "x", "k": 2.5}, "k: expected integer, got number"),
    ({"query": "x", "exact": "yes"}, "exact: expected boolean, got string"),
    ({"query": None}, "query: expected string, got null"),
    ({"query": "x", "tags": "a,b"}, "tags: expected array, got string"),
    ({"query": "x", "tags": ["a", 2]}, "tags[1]: expected string, got integer"),
    ({"query": "x", "currency": "JPY"}, "currency: must be one of 'USD', 'EUR', got 'JPY'"),
    ({}, "query: missing required argument"),
])
def test_validate_reports_each_problem(arguments, expected):
    assert validate_arguments(SEARCH_SCHEMA, arguments) == [expected]


def test_bool_is_not_an_integer():
    # isinstance(True, int) 是 True，但模型把 true 傳給 integer 參數一定是搞錯了。
    assert validate_arguments(SEARCH_SCHEMA, {"query": "x", "k": True}) == ["k: expected integer, got boolean"]
    assert validate_arguments(SEARCH_SCHEMA, {"query": "x", "ratio": True}) == [
        "ratio: expected number, got boolean"]


def test_unknown_argument_lists_allowed_names():
    errors = validate_arguments(SEARCH_SCHEMA, {"query": "x", "limit": 5})
    assert errors == ["limit: unknown argument (allowed: query, k, tags, currency, ratio, exact)"]


def test_reports_all_errors_at_once():
    errors = validate_arguments(SEARCH_SCHEMA, {"k": "3", "limit": 5})
    assert len(errors) == 3
    assert any(e.startswith("k:") for e in errors)
    assert any(e.startswith("limit:") for e in errors)
    assert "query: missing required argument" in errors


def test_arguments_must_be_an_object():
    assert validate_arguments(SEARCH_SCHEMA, ["x"]) == ["arguments: expected an object, got array"]
    assert validate_arguments(SEARCH_SCHEMA, "x") == ["arguments: expected an object, got string"]


# ---- ToolRegistry.tool ---------------------------------------------------------


def test_decorator_registers_and_returns_function():
    registry = ToolRegistry()
    decorated = registry.tool(search)
    assert decorated is search
    assert decorated("hi", 2) == ["hi:0", "hi:1"]  # 加了 decorator 還是能直接呼叫
    assert registry.list_tools() == [function_to_schema(search)]


def test_decorator_syntax_works():
    registry = ToolRegistry()

    @registry.tool
    def ping(host: str) -> str:
        """Check whether a host answers."""
        return f"pong {host}"

    assert ping("a") == "pong a"
    assert [t["name"] for t in registry.list_tools()] == ["ping"]


def test_duplicate_tool_name_is_rejected():
    registry = ToolRegistry()
    registry.tool(search)
    with pytest.raises(ValueError):
        registry.tool(search)


# ---- ToolRegistry.call ---------------------------------------------------------


@pytest.fixture
def registry():
    registry = ToolRegistry()
    registry.tool(search)
    registry.tool(set_theme)

    @registry.tool
    def divide(a: float, b: float) -> float:
        """Divide a by b."""
        return a / b

    return registry


def test_call_success_returns_text(registry):
    assert registry.call("set_theme", {"mode": "dark"}) == ToolResult(True, "dark@1.0")


def test_call_uses_function_defaults_and_serializes_non_strings(registry):
    assert registry.call("search", {"query": "q"}) == ToolResult(True, '["q:0", "q:1", "q:2"]')


def test_call_keeps_non_ascii_readable(registry):
    assert registry.call("search", {"query": "退款", "k": 1}).content == '["退款:0"]'


def test_call_unknown_tool_lists_available(registry):
    result = registry.call("delete_everything", {})
    assert result == ToolResult(
        False, "Error: unknown tool 'delete_everything'. Available tools: search, set_theme, divide")


def test_call_invalid_arguments_returns_every_error(registry):
    result = registry.call("search", {"k": "three"})
    assert not result.ok
    lines = result.content.splitlines()
    assert lines[0] == "Error: invalid arguments for tool 'search':"
    assert sorted(lines[1:]) == ["- k: expected integer, got string", "- query: missing required argument"]


def test_call_does_not_run_tool_when_arguments_are_invalid():
    registry = ToolRegistry()
    ran = []

    @registry.tool
    def record(x: int) -> str:
        """Record a number."""
        ran.append(x)
        return "ok"

    registry.call("record", {"x": "1"})
    assert ran == []


def test_call_turns_tool_exception_into_message(registry):
    result = registry.call("divide", {"a": 1, "b": 0})
    assert result == ToolResult(False, "Error: tool 'divide' failed: ZeroDivisionError: division by zero")


# ---- Quillnote 示範工具（全部完成後才會綠燈）--------------------------------------


def test_quillnote_tools_end_to_end():
    registry = build_quillnote_registry()
    assert [t["name"] for t in registry.list_tools()] == ["search_docs", "get_doc", "convert_price"]

    found = registry.call("search_docs", {"query": "E-3307", "k": 1})
    assert found.ok and '"d24"' in found.content

    assert registry.call("get_doc", {"doc_id": "d09"}).content.startswith("[d09] Plans and pricing")
    assert registry.call("get_doc", {"doc_id": "d99"}).content == "Error: tool 'get_doc' failed: KeyError: 'd99'"
    assert registry.call("convert_price", {"amount": 5, "currency": "TWD"}) == ToolResult(True, "160.00 TWD")
    assert not registry.call("convert_price", {"amount": 5, "currency": "JPY"}).ok


# ---- 選做：可以是 null 的型別（X | None）------------------------------------------
#
#     uv run pytest stage2_tools -k nullable
#
# 這一段是選做，沒做的話這幾個測試會是紅燈，不影響前面的練習。


@pytest.mark.parametrize("annotation, expected", [
    (str | None, {"type": ["string", "null"]}),
    (Optional[int], {"type": ["integer", "null"]}),  # noqa: UP045 刻意測舊寫法
    (list[str] | None, {"type": ["array", "null"], "items": {"type": "string"}}),
    (Literal["light", "dark"] | None, {"type": ["string", "null"], "enum": ["light", "dark", None]}),
])
def test_nullable_type_to_schema(annotation, expected):
    assert type_to_schema(annotation) == expected


@pytest.mark.parametrize("annotation", [int | str, int | str | None, dict | None])
def test_nullable_rejects_real_unions(annotation):
    with pytest.raises(TypeError):
        type_to_schema(annotation)


def test_nullable_optional_vs_required():
    def lookup(word: str, lang: str | None, limit: int | None = None) -> str:
        """Look up a word."""
        return word

    schema = function_to_schema(lookup)["inputSchema"]
    assert schema["properties"]["lang"] == {"type": ["string", "null"]}
    assert schema["properties"]["limit"] == {"type": ["integer", "null"], "default": None}
    # 有預設值才是選填；lang 可以傳 null，但不能不傳
    assert schema["required"] == ["word", "lang"]


NULLABLE_SCHEMA = {
    "type": "object",
    "properties": {
        "lang": {"type": ["string", "null"]},
        "tags": {"type": ["array", "null"], "items": {"type": "string"}},
        "mode": {"type": ["string", "null"], "enum": ["light", "dark", None]},
    },
    "required": [],
    "additionalProperties": False,
}


def test_nullable_accepts_value_or_null():
    assert validate_arguments(NULLABLE_SCHEMA, {"lang": "zh", "tags": ["a"], "mode": "dark"}) == []
    assert validate_arguments(NULLABLE_SCHEMA, {"lang": None, "tags": None, "mode": None}) == []


@pytest.mark.parametrize("arguments, expected", [
    ({"lang": 3}, "lang: expected string or null, got integer"),
    ({"tags": "a,b"}, "tags: expected array or null, got string"),
    ({"tags": ["a", None]}, "tags[1]: expected string, got null"),  # 元素本身不能是 null
    ({"mode": "blue"}, "mode: must be one of 'light', 'dark', None, got 'blue'"),
])
def test_nullable_reports_errors(arguments, expected):
    assert validate_arguments(NULLABLE_SCHEMA, arguments) == [expected]


def test_nullable_end_to_end():
    registry = ToolRegistry()

    @registry.tool
    def greet(name: str, title: str | None = None) -> str:
        """Greet someone."""
        return f"Hello {title + ' ' if title else ''}{name}"

    assert registry.call("greet", {"name": "Eva", "title": None}) == ToolResult(True, "Hello Eva")
    assert registry.call("greet", {"name": "Eva", "title": "Dr."}) == ToolResult(True, "Hello Dr. Eva")
    assert not registry.call("greet", {"name": "Eva", "title": 1}).ok
