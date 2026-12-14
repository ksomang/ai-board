"""게시판 기능을 AI가 쓸 수 있는 tool로 정의한다 (MCP 방식: 이름 · 설명 · 입력 형식 · 실행).

실행: python tools.py list                      → tool 목록 (MCP의 tools/list에 해당)
      python tools.py call 이름 '{"키": "값"}'   → tool 하나 실행 (MCP의 tools/call에 해당)
"""
import json

from bson import ObjectId

from rag import MIN_EVIDENCE_SCORE, posts, search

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


def call_tool(name, arguments):
    return TOOLS[name]["run"](**arguments)


@tool(
    name="search_posts",
    description="검색어와 뜻이 가까운 게시글을 찾아 ID, 제목, 유사도 점수를 점수 높은 순으로 돌려준다. "
                "relevant는 점수가 기준을 넘었다는 뜻일 뿐 답이 들어 있다는 뜻은 아니니, 내용은 get_post로 확인한다. "
                "검색은 조각 8개를 글 단위로 묶어서, 결과가 limit보다 적을 수 있다.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "찾을 내용 (자연어 문장도 됨)"},
            "limit": {"type": "integer", "description": "돌려받을 글 수 (기본 5)"},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
def search_posts(query, limit=5):
    return {
        "results": [
            {
                "post_id": post["post_id"],
                "title": post["title"],
                "score": round(post["best_score"], 4),
                "relevant": post["best_score"] >= MIN_EVIDENCE_SCORE,
                "snippet": best_chunk_body(post)[:80],
            }
            for post in search(query)[:limit]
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
            "post_id": {"type": "string", "description": "게시글 ID (24자리 16진수)"},
        },
        "required": ["post_id"],
        "additionalProperties": False,
    },
)
def get_post(post_id):
    post = posts.find_one({"_id": ObjectId(post_id)})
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
