"""RAG 준비: 게시글을 검색용 문서로 바꾸고, 조각(chunk)으로 잘라, 임베딩해서 chunks 컬렉션에 저장한다.

실행: python rag.py  → chunks 컬렉션을 비우고 모든 글의 조각을 새로 만든다. (posts는 건드리지 않는다)
      python rag.py search "질문"  → 질문과 가까운 조각 top-k를 글 단위로 묶어 보여 준다.
"""
import math
import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pymongo import ASCENDING, MongoClient

load_dotenv()

client = genai.Client()
mongo = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"), tz_aware=True)
db = mongo["ai_board"]
posts = db["posts"]
chunks = db["chunks"]

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMENSIONS = 3072
CHUNK_MAX_CHARS = 250
EMBED_BATCH_SIZE = 50
TOP_K = 5
# 12/14 질문 15개로 잰 1등 점수: 게시판에 있는 질문 0.74~0.80, 없는 질문 0.59~0.68 → 그 사이
MIN_EVIDENCE_SCORE = 0.71

# 자르는 규칙이나 모델을 바꾸면 버전을 올린다. 1: 줄 단위 250자, 앞 조각 마지막 줄 겹침, 제목 머리말
CHUNK_VERSION = 1


def rebuild_all_chunks():
    records = [record for post in posts.find() for record in chunk_records(post)]
    print(f"글 {posts.count_documents({})}개 → 조각 {len(records)}개")
    if not records:
        return

    vectors = embed_documents([r["text"] for r in records])
    for record, vector in zip(records, vectors):
        record["embedding"] = vector

    chunks.delete_many({})
    chunks.insert_many(records)
    chunks.create_index([("post_id", ASCENDING)])
    print(f"chunks 컬렉션에 {chunks.count_documents({})}개 저장 완료")


def chunk_records(post):
    header = post_header(post)
    body_pieces = split_lines(post.get("content", "").splitlines(), CHUNK_MAX_CHARS)
    texts = [(f"{header}\n{piece}", "본문") for piece in body_pieces]

    comments = post.get("comments", [])
    if comments:
        comment_lines = "\n".join(f"- {c['author']}: {c['content']}" for c in comments)
        texts.append((f"{header}\n[댓글]\n{comment_lines}", "댓글"))

    now = datetime.now(timezone.utc)
    return [
        {
            "post_id": post["_id"],
            "post_title": post["title"],
            "chunk_index": index,
            "kind": kind,
            "text": text,
            "model": EMBED_MODEL,
            "version": CHUNK_VERSION,
            "created_at": now,
        }
        for index, (text, kind) in enumerate(texts)
    ]


def post_header(post):
    return (
        f"[제목] {post['title']}\n"
        f"[카테고리] {post.get('category', '')}\n"
        f"[태그] {', '.join(post.get('tags', []))}"
    )


def split_lines(lines, max_chars):
    lines = [line.strip() for line in lines if line.strip()]
    pieces, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > max_chars:
            pieces.append("\n".join(current))
            current = [current[-1]]  # 앞 조각의 마지막 줄을 겹쳐서 경계에 걸친 내용도 찾히게 한다.
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def embed_documents(texts):
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        vectors.extend(embed_with_retry(batch, "RETRIEVAL_DOCUMENT"))
        print(f"  임베딩 {len(vectors)}/{len(texts)}")
    return vectors


def embed_query(question):
    return embed_with_retry([question], "RETRIEVAL_QUERY")[0]


def embed_with_retry(texts, task_type, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIMENSIONS),
            )
            return [checked_vector(e.values) for e in result.embeddings]
        except APIError as e:
            if e.code != 429 or attempt == attempts:
                raise
            print(f"  무료 한도에 걸림(429). 60초 쉬고 다시 시도 ({attempt}/{attempts})")
            time.sleep(60)


def checked_vector(values):
    if len(values) != EMBED_DIMENSIONS:
        raise ValueError(f"임베딩 칸 수가 {len(values)}개예요. {EMBED_DIMENSIONS}개여야 해요.")
    length = math.sqrt(sum(v * v for v in values))
    if abs(length - 1) > 0.01:
        raise ValueError(f"임베딩 길이가 {length:.4f}예요. 1이어야 내적을 유사도로 쓸 수 있어요.")
    return values


def search(question, k=TOP_K):
    question_vector = embed_query(question)
    scored = [
        (dot(question_vector, chunk["embedding"]), chunk)
        for chunk in chunks.find({}, {"post_id": 1, "post_title": 1, "chunk_index": 1, "kind": 1, "text": 1, "embedding": 1})
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return group_by_post(scored[:k])


def find_evidence(question, k=TOP_K):
    return [post for post in search(question, k) if post["best_score"] >= MIN_EVIDENCE_SCORE]


def dot(a, b):
    # 길이 1인 벡터끼리는 내적 = 코사인 유사도 (checked_vector가 길이 1을 보장)
    return sum(x * y for x, y in zip(a, b))


def group_by_post(top_chunks):
    posts_in_order = {}
    for score, chunk in top_chunks:
        post = posts_in_order.setdefault(chunk["post_id"], {
            "post_id": str(chunk["post_id"]),
            "title": chunk["post_title"],
            "best_score": score,
            "chunks": [],
        })
        post["chunks"].append({
            "score": score,
            "chunk_index": chunk["chunk_index"],
            "kind": chunk["kind"],
            "text": chunk["text"],
        })
    return list(posts_in_order.values())


def print_search(question):
    print(f"질문: {question}")
    found = search(question)
    evidence_ids = {post["post_id"] for post in found if post["best_score"] >= MIN_EVIDENCE_SCORE}
    print("→ 근거 있음" if evidence_ids else f"→ 근거 부족 (1등 점수가 {MIN_EVIDENCE_SCORE} 미만)")
    for rank, post in enumerate(found, start=1):
        mark = "근거" if post["post_id"] in evidence_ids else "탈락"
        print(f"{rank}. [{post['best_score']:.4f}] ({mark}) {post['title']} ({post['post_id']})")
        for c in post["chunks"]:
            body_preview = " ".join(c["text"].splitlines()[3:])[:40]  # 앞 3줄은 머리말
            print(f"     - {c['score']:.4f} 조각#{c['chunk_index']}({c['kind']}) {body_preview}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "search":
        print_search(" ".join(sys.argv[2:]))
    else:
        rebuild_all_chunks()
