"""게시판 기능을 AI가 쓸 수 있는 tool로 정의한다 (MCP 방식: 이름 · 설명 · 입력 형식 · 실행).

실행: python tools.py list                      → tool 목록 (MCP의 tools/list에 해당)
      python tools.py call 이름 '{"키": "값"}'   → tool 하나 실행 (MCP의 tools/call에 해당)
"""
import json
import re
import time
from datetime import datetime, timezone

from bson import ObjectId
from google.genai.errors import APIError

from rag import MIN_EVIDENCE_SCORE, db, posts, search

tool_logs = db["tool_logs"]

TOOLS = {}


def tool(name, description, input_schema):
    def register(run):
        TOOLS[name] = {"name": name, "description": description, "input_schema": input_schema, "run": run}
        return run
    return register


def list_tools():
    return [
        {"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
        for t in TOOLS.values()
    ]


class ToolError(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message


def call_tool(name, arguments):
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    hidden_detail = None
    try:
        response = {"ok": True, "tool": name, "result": run_checked(name, arguments)}
    except ToolError as error:
        response = failure(name, error.kind, error.message)
    except Exception as error:  # 예상 못 한 오류도 같은 모양으로. 자세한 내용은 LLM에게 안 보이고 로그에만
        response = failure(name, "internal_error", "tool 실행 중 문제가 생겼어요.")
        hidden_detail = repr(error)
    save_log(name, arguments, response, started_at, started, hidden_detail)
    return response


def run_checked(name, arguments):
    if name not in TOOLS:
        raise ToolError("unknown_tool", f"없는 tool이에요: {name}")
    problems = input_problems(TOOLS[name]["input_schema"], arguments)
    if problems:
        raise ToolError("invalid_input", " / ".join(problems))
    return TOOLS[name]["run"](**arguments)


def failure(name, kind, message):
    return {"ok": False, "tool": name, "error": {"type": kind, "message": message}}


def save_log(name, arguments, response, started_at, started, hidden_detail):
    error = response.get("error", {})
    try:
        tool_logs.insert_one({
            "tool": name,
            "arguments": arguments,
            "ok": response["ok"],
            "error_type": error.get("type"),
            "error_message": hidden_detail or error.get("message"),
            "duration_ms": round((time.perf_counter() - started) * 1000),
            "created_at": started_at,  # 끝난 시각이 아니라 시작 시각: tool 호출 순서대로 정렬되게
        })
    except Exception as log_error:  # 로그 저장이 실패해도 tool 결과는 돌려줌
        print("[tool 로그 저장 실패]", repr(log_error))


def input_problems(schema, arguments):
    if not isinstance(arguments, dict):
        return ["입력은 {키: 값} 모양이어야 해요."]
    properties = schema["properties"]
    problems = [f"{key}가 빠졌어요." for key in schema.get("required", []) if key not in arguments]
    problems += [f"{key}는 받지 않는 입력이에요." for key in arguments if key not in properties]
    for key, value in arguments.items():
        if key in properties:
            problems += value_problems(key, properties[key], value)
    return problems


def value_problems(key, rule, value):
    if rule["type"] == "string":
        if not isinstance(value, str):
            return [f"{key}는 문자열이어야 해요."]
        if len(value.strip()) < rule.get("minLength", 0):  # 공백만 있는 것도 빈 것으로
            return [f"{key}가 비었어요."]
        if len(value) > rule.get("maxLength", len(value)):
            return [f"{key}는 {rule['maxLength']}자까지예요."]
        if "pattern" in rule and not re.search(rule["pattern"], value):
            return [f"{key} 모양이 맞지 않아요."]
    if rule["type"] == "integer":
        if isinstance(value, bool) or not isinstance(value, int):  # 파이썬에선 True도 int라서 따로 막음
            return [f"{key}는 정수여야 해요."]
        if not rule.get("minimum", value) <= value <= rule.get("maximum", value):
            return [f"{key}는 {rule['minimum']}~{rule['maximum']} 사이여야 해요."]
    return []


@tool(
    name="search_posts",
    description="검색어와 뜻이 가까운 게시글을 찾아 ID, 제목, 유사도 점수를 점수 높은 순으로 돌려준다. "
                "relevant는 점수가 기준을 넘었다는 뜻일 뿐 답이 들어 있다는 뜻은 아니니, 내용은 get_post로 확인한다. "
                "검색은 조각 8개를 글 단위로 묶어서, 결과가 limit보다 적을 수 있다.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "찾을 내용 (자연어 문장도 됨)",
                      "minLength": 1, "maxLength": 200},
            "limit": {"type": "integer", "description": "돌려받을 글 수 (기본 5)", "minimum": 1, "maximum": 10},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
def search_posts(query, limit=5):
    try:
        found = search(query)
    except APIError as error:
        raise ToolError("ai_failed", f"임베딩 API 호출이 실패했어요 ({error.code}). 잠시 뒤 다시 시도하세요.")
    return {
        "results": [
            {
                "post_id": post["post_id"],
                "title": post["title"],
                "score": round(post["best_score"], 4),
                "relevant": post["best_score"] >= MIN_EVIDENCE_SCORE,
                "snippet": best_chunk_body(post)[:80],
            }
            for post in found[:limit]
        ]
    }


def best_chunk_body(post):
    return " ".join(post["chunks"][0]["text"].splitlines()[3:])  # 앞 3줄은 머리말


@tool(
    name="get_post",
    description="게시글 ID로 글 하나의 제목, 본문, 작성자, 카테고리, 태그, 작성일, 댓글을 가져온다. "
                "검색 결과에서 고른 글의 자세한 내용을 볼 때 쓴다.",
    input_schema={
        "type": "object",
        "properties": {
            "post_id": {"type": "string", "description": "게시글 ID (24자리 16진수)", "pattern": "^[0-9a-f]{24}$"},
        },
        "required": ["post_id"],
        "additionalProperties": False,
    },
)
def get_post(post_id):
    post = posts.find_one({"_id": ObjectId(post_id)})
    if post is None:
        raise ToolError("not_found", f"그런 글이 없어요: {post_id}")
    return {
        "post_id": str(post["_id"]),
        "title": post["title"],
        "content": post.get("content", ""),
        "author": post["author"],
        "category": post.get("category", ""),
        "tags": post.get("tags", []),
        "created_at": post["created_at"].isoformat(),
        "comments": [{"author": c["author"], "content": c["content"]} for c in post.get("comments", [])],
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "list":
        print(json.dumps(list_tools(), ensure_ascii=False, indent=2))
    elif len(sys.argv) >= 3 and sys.argv[1] == "call":
        arguments = json.loads(sys.argv[3]) if len(sys.argv) >= 4 else {}
        print(json.dumps(call_tool(sys.argv[2], arguments), ensure_ascii=False, indent=2))
    else:
        print(__doc__)
