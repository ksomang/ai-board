import os
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from bson.errors import InvalidId
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from pymongo import MongoClient

from rag import NO_EVIDENCE_ANSWER, cited_sources, find_evidence, refresh_post_chunks_in_background, request_answer
from summary import incomplete_reason, is_fresh_summary, request_summary, save_summary
from agent import AgentError, review_draft, run_agent, summarized_step
from tools import call_tool

load_dotenv()

app = Flask(__name__)
client = genai.Client()

# tz_aware=True: 꺼낸 시간에 UTC 표시가 붙어야 브라우저가 한국 시간으로 바르게 바꾼다.
mongo = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"), tz_aware=True)
db = mongo["ai_board"]
posts = db["posts"]
ai_cache = db["ai_cache"]

CATEGORIES = ["보스", "루트", "설정", "팁", "질문"]
KST = timezone(timedelta(hours=9))

HELLO_PROMPT = "게시판에 처음 온 사용자에게 건넬 짧은 환영 인사를 한 문장으로 해줘."

QUESTION_MAX_CHARS = 300
AGENT_REQUEST_MAX_CHARS = 1000
WRITE_PAGE_TOOLS = {"suggest_tags", "detect_duplicate"}

# 프롬프트나 모델을 바꾸면 버전을 올린다. 버전이 다른 저장본은 낡은 것으로 보고 새로 만든다.
# HELLO 1: 처음
HELLO_VERSION = 1


@app.route("/")
def page_list():
    return render_template("list.html", categories=CATEGORIES)


@app.route("/posts/<post_id>")
def page_detail(post_id):
    return render_template("detail.html", post_id=post_id)


@app.route("/write")
def page_write():
    return render_template("write.html", categories=CATEGORIES)


@app.route("/agent")
def page_agent():
    return render_template("agent.html", request_max_chars=AGENT_REQUEST_MAX_CHARS)


@app.route("/ask")
def page_ask():
    return render_template("ask.html", question_max_chars=QUESTION_MAX_CHARS)


@app.get("/api/posts")
def list_posts():
    category = request.args.get("category", "").strip()
    query = {"category": category} if category else {}
    newest_first = posts.find(query).sort("created_at", -1)
    return jsonify([to_json(p) for p in newest_first])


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
        "tags": parse_tags(data.get("tags", [])),
        "comments": [],
        "created_at": datetime.now(timezone.utc),
    }
    post["_id"] = posts.insert_one(post).inserted_id
    refresh_post_chunks_in_background(post["_id"])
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

    comment = {"author": author, "content": content, "created_at": datetime.now(timezone.utc)}
    posts.update_one({"_id": ObjectId(post_id)}, {"$push": {"comments": comment}})
    refresh_post_chunks_in_background(ObjectId(post_id))
    return jsonify(to_json(find_post(post_id))), 201


def find_post(post_id):
    try:
        return posts.find_one({"_id": ObjectId(post_id)})
    except InvalidId:
        return None


def parse_tags(raw):
    if isinstance(raw, str):
        raw = raw.split(",")
    return [t.strip() for t in raw if isinstance(t, str) and t.strip()]


def to_json(post):
    return {
        "id": str(post["_id"]),
        "title": post["title"],
        "content": post.get("content", ""),
        "author": post["author"],
        "category": post.get("category", ""),
        "tags": post.get("tags", []),
        "created_at": post["created_at"].isoformat(),
        "comments": [
            {"author": c["author"], "content": c["content"], "created_at": c["created_at"].isoformat()}
            for c in post.get("comments", [])
        ],
    }


@app.route("/api/ai/hello")
def ai_hello():
    today = datetime.now(KST).date().isoformat()
    saved = ai_cache.find_one({"_id": "hello"})

    if is_fresh_greeting(saved, today):
        return jsonify({"answer": saved["answer"], "cached": True,
                        "first_total_tokens": saved["total_tokens"]})

    try:
        response = client.models.generate_content(model=os.getenv("GEMINI_MODEL"), contents=HELLO_PROMPT)
    except Exception as e:
        if saved:
            return jsonify({"answer": saved["answer"], "cached": True, "stale": True})
        return jsonify({"error": f"AI 호출 실패: {e}"}), 502

    if not response.text:
        return jsonify({"error": "AI가 인사를 만들지 못했어요."}), 502

    answer = response.text.strip()
    save_greeting(answer, today, response.usage_metadata.total_token_count)
    return jsonify({"answer": answer, "cached": False, **token_usage(response)})


def is_fresh_greeting(saved, today):
    return saved and saved.get("date") == today and saved.get("version") == HELLO_VERSION


def save_greeting(answer, today, total_tokens):
    ai_cache.update_one(
        {"_id": "hello"},
        {"$set": {"answer": answer, "date": today, "version": HELLO_VERSION, "total_tokens": total_tokens}},
        upsert=True,
    )


def token_usage(response):
    usage = response.usage_metadata
    return {
        "prompt_tokens": usage.prompt_token_count,
        "answer_tokens": usage.candidates_token_count,
        "total_tokens": usage.total_token_count,
    }


@app.post("/api/posts/<post_id>/summary")
def summarize_post(post_id):
    post = find_post(post_id)
    if post is None:
        return jsonify({"error": "글을 찾을 수 없어요."}), 404

    comment_count = len(post.get("comments", []))
    saved = post.get("summary")

    if is_fresh_summary(saved, comment_count):
        return jsonify({"summary": saved["text"], "cached": True, "comment_count": comment_count})

    try:
        response = request_summary(post)
    except Exception as e:
        return summary_failed(saved, f"AI 호출 실패: {e}")

    problem = incomplete_reason(response)
    if problem:
        return summary_failed(saved, f"요약을 끝까지 만들지 못했어요. ({problem})")

    text = response.text.strip()
    save_summary(post, text, comment_count)
    return jsonify({"summary": text, "cached": False, "comment_count": comment_count, **token_usage(response)})


def summary_failed(saved, message):
    if saved:
        return jsonify({
            "summary": saved["text"],
            "cached": True,
            "stale": True,
            "comment_count": saved["comment_count"],
            "warning": message,
        })
    return jsonify({"error": message}), 502



@app.post("/api/rag/ask")
def rag_ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    question = question.strip() if isinstance(question, str) else ""
    if not question:
        return jsonify({"error": "질문을 적어 주세요."}), 400
    if len(question) > QUESTION_MAX_CHARS:
        return jsonify({"error": f"질문은 {QUESTION_MAX_CHARS}자 안으로 적어 주세요."}), 400

    try:
        evidence = find_evidence(question)
    except Exception as e:
        return jsonify({"error": f"질문으로 글을 찾지 못했어요. 잠시 후 다시 물어봐 주세요. ({e})"}), 502
    if not evidence:
        return jsonify(no_evidence_answer())

    try:
        response = request_answer(question, evidence)
    except Exception as e:
        return jsonify({"error": f"AI 호출 실패: {e}"}), 502

    problem = incomplete_reason(response)
    if problem:
        return jsonify({"error": f"답변을 끝까지 만들지 못했어요. ({problem})"}), 502
    if response.parsed is None:
        return jsonify({"error": "AI 답변을 정해진 형식으로 읽지 못했어요."}), 502

    sources = cited_sources(response.parsed.used_post_ids, evidence)
    # 출처를 댈 수 없는 답은 확인할 길이 없으니 근거 부족으로 본다
    if not response.parsed.enough_evidence or not sources:
        return jsonify({**no_evidence_answer(), **token_usage(response)})
    return jsonify({
        "answer": response.parsed.answer,
        "enough_evidence": True,
        "sources": sources,
        **token_usage(response),
    })


# 글쓰기 화면 버튼은 tool을 직접 부른다. 입력 검증·오류 모양·tool_logs 기록은 call_tool이 그대로 맡는다.
@app.post("/api/tools/<name>")
def run_write_page_tool(name):
    if name not in WRITE_PAGE_TOOLS:
        return jsonify({"error": "글쓰기 화면에서 쓸 수 없는 tool이에요."}), 404
    arguments = request.get_json(silent=True)
    return jsonify(call_tool(name, arguments if arguments is not None else {}))


@app.post("/api/agent/run")
def agent_run():
    data = request.get_json(silent=True) or {}
    agent_request = data.get("request")
    agent_request = agent_request.strip() if isinstance(agent_request, str) else ""
    if not agent_request:
        return jsonify({"error": "요청을 적어 주세요."}), 400
    if len(agent_request) > AGENT_REQUEST_MAX_CHARS:
        return jsonify({"error": f"요청은 {AGENT_REQUEST_MAX_CHARS}자 안으로 적어 주세요."}), 400
    try:
        run = run_agent(agent_request)
        return jsonify({**run, "steps": [summarized_step(s) for s in run["steps"]]})
    except AgentError as e:
        return jsonify({"error": str(e)}), 502
    except Exception as e:
        return jsonify({"error": f"Agent 실행 실패: {e}"}), 502


@app.post("/api/agent/review")
def agent_review():
    data = request.get_json(silent=True) or {}
    title = data.get("title") if isinstance(data.get("title"), str) else ""
    content = data.get("content") if isinstance(data.get("content"), str) else ""
    if not content.strip():
        return jsonify({"error": "점검할 본문을 적어 주세요."}), 400
    if len(title) > 100 or len(content) > AGENT_REQUEST_MAX_CHARS:
        return jsonify({"error": f"제목은 100자, 본문은 {AGENT_REQUEST_MAX_CHARS}자 안으로 적어 주세요."}), 400
    try:
        run = review_draft(title, content)
    except AgentError as e:
        return jsonify({"error": str(e)}), 502
    return jsonify({**run, "steps": [summarized_step(s) for s in run["steps"]]})


def no_evidence_answer():
    return {"answer": NO_EVIDENCE_ANSWER, "enough_evidence": False, "sources": []}


if __name__ == "__main__":
    app.run(debug=True, port=5000)
