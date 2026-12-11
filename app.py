import os
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from pymongo import MongoClient

load_dotenv()

app = Flask(__name__)
client = genai.Client()

# ── MongoDB 연결 ──────────────────────────────────────────
# MONGO_URI가 .env에 없으면 내 PC의 MongoDB(기본 포트 27017)에 붙는다.
# tz_aware=True: 꺼낸 시간에 "UTC 기준"이라는 표시를 붙여서, 브라우저가 한국 시간으로 바르게 바꾸게 한다.
mongo = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"), tz_aware=True)
db = mongo["ai_board"]      # 데이터베이스 이름
posts = db["posts"]         # 게시글 컬렉션 (글 하나 = 문서 하나)

# 게시판 카테고리 (목록 위 버튼, 글쓰기 선택지와 같은 순서)
CATEGORIES = ["보스", "루트", "설정", "팁", "질문"]


def to_json(post):
    """MongoDB 문서를 브라우저에 보낼 수 있는 모양으로 바꾼다.
    ObjectId와 datetime은 JSON이 모르는 타입이라 글자로 바꿔 준다."""
    return {
        "id": str(post["_id"]),
        "title": post["title"],
        "content": post.get("content", ""),
        "author": post["author"],
        "category": post.get("category", ""),
        "tags": post.get("tags", []),
        "created_at": post["created_at"].isoformat(),
        "comments": [
            {
                "author": c["author"],
                "content": c["content"],
                "created_at": c["created_at"].isoformat(),
            }
            for c in post.get("comments", [])
        ],
    }


def find_post(post_id):
    """주소로 받은 id 글자를 ObjectId로 바꿔서 글을 찾는다. 없으면 None."""
    try:
        return posts.find_one({"_id": ObjectId(post_id)})
    except InvalidId:
        return None


def clean_tags(raw):
    """"flask, 질문 ,  " 같은 입력을 ["flask", "질문"]으로 정리한다."""
    if isinstance(raw, str):
        raw = raw.split(",")
    return [t.strip() for t in raw if isinstance(t, str) and t.strip()]


# ── 화면(HTML) ────────────────────────────────────────────
@app.route("/")
def page_list():
    return render_template("list.html", categories=CATEGORIES)


@app.route("/posts/<post_id>")
def page_detail(post_id):
    return render_template("detail.html", post_id=post_id)


@app.route("/write")
def page_write():
    return render_template("write.html", categories=CATEGORIES)


# ── 게시글 API (JSON) ─────────────────────────────────────
@app.get("/api/posts")
def list_posts():
    # ?category=보스 처럼 오면 그 카테고리 글만, 없으면 전체
    category = request.args.get("category", "").strip()
    query = {"category": category} if category else {}
    # 최신 글이 위로 오도록 작성일 내림차순(-1) 정렬
    docs = posts.find(query).sort("created_at", -1)
    return jsonify([to_json(p) for p in docs])


@app.post("/api/posts")
def create_post():
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()
    content = (data.get("content") or "").strip()
    author = (data.get("author") or "").strip() or "익명"

    category = (data.get("category") or "").strip()

    if not title or not content:
        return jsonify({"error": "제목과 본문은 꼭 적어 주세요."}), 400
    if category not in CATEGORIES:
        return jsonify({"error": f"카테고리는 {', '.join(CATEGORIES)} 중에서 골라 주세요."}), 400

    post = {
        "title": title,
        "content": content,
        "author": author,
        "category": category,
        "tags": clean_tags(data.get("tags", [])),
        "comments": [],
        "created_at": datetime.now(timezone.utc),
    }
    result = posts.insert_one(post)   # 저장하면 MongoDB가 _id를 만들어 준다
    post["_id"] = result.inserted_id
    return jsonify(to_json(post)), 201


@app.get("/api/posts/<post_id>")
def get_post(post_id):
    post = find_post(post_id)
    if post is None:
        return jsonify({"error": "글을 찾을 수 없어요."}), 404
    return jsonify(to_json(post))


@app.post("/api/posts/<post_id>/comments")
def add_comment(post_id):
    if find_post(post_id) is None:
        return jsonify({"error": "글을 찾을 수 없어요."}), 404

    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()
    author = (data.get("author") or "").strip() or "익명"
    if not content:
        return jsonify({"error": "댓글 내용을 적어 주세요."}), 400

    comment = {
        "author": author,
        "content": content,
        "created_at": datetime.now(timezone.utc),
    }
    # $push: 글 문서 안의 comments 목록 끝에 댓글 하나를 붙인다
    posts.update_one({"_id": ObjectId(post_id)}, {"$push": {"comments": comment}})
    return jsonify(to_json(find_post(post_id))), 201


# ── 1단계에서 만든 Gemini 테스트 (목록 화면 맨 위 환영 인사 상자가 부른다) ──
@app.route("/api/ai/hello")
def ai_hello():
    try:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL"),
            contents="게시판에 처음 온 사용자에게 건넬 짧은 환영 인사를 한 문장으로 해줘.",
        )
    except Exception as e:
        # 키 문제, 무료 한도 초과(429) 등으로 실패해도 게시판은 멀쩡히 보이게 이유만 돌려준다
        return jsonify({"error": f"AI 호출 실패: {e}"}), 502

    usage = response.usage_metadata   # 영수증: 토큰을 얼마나 썼는지
    return jsonify({
        "answer": response.text,
        "prompt_tokens": usage.prompt_token_count,      # 보낸 토큰 (질문)
        "answer_tokens": usage.candidates_token_count,  # 받은 토큰 (답)
        "total_tokens": usage.total_token_count,        # 합계
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
