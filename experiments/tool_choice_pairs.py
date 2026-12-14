"""실험: tool 설명에 "언제 이 tool을 쓰고 언제 짝 tool을 쓰는지"를 적으면, 헷갈리기 쉬운 요청에서 Gemini의 선택이 나아지는가.

  before : 6224045 시점의 설명 (짝 tool과의 구분이 없음)
  after  : 지금 tools.py의 설명 (짝 tool과의 구분을 적음)
두 버전 모두 이름과 입력 형식은 같고 설명만 다르다. tool은 실행하지 않고 처음 고른 tool만 기록한다.
실행: python experiments/tool_choice_pairs.py [반복 횟수, 기본 3]
"""
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import posts
from tool_choice import first_tool_call
from tools import list_tools

PAUSE_SECONDS = 4.5
BEFORE_DESCRIPTIONS = {
    "search_posts": "검색어와 뜻이 가까운 게시글을 찾아 ID, 제목, 유사도 점수를 점수 높은 순으로 돌려준다. "
                    "relevant는 점수가 기준을 넘었다는 뜻일 뿐 답이 들어 있다는 뜻은 아니니, 내용은 get_post로 확인한다. "
                    "검색은 조각 8개를 글 단위로 묶어서, 결과가 limit보다 적을 수 있다.",
    "get_post": "게시글 ID로 글 하나의 제목, 본문, 작성자, 카테고리, 태그, 작성일, 댓글을 가져온다. "
                "검색 결과에서 고른 글의 자세한 내용을 볼 때 쓴다.",
    "summarize_thread": "게시글 ID로 글과 댓글을 3줄 + 댓글 반응 1줄로 요약한다. "
                        "같은 글에 댓글이 늘지 않았으면 저장된 요약을 다시 쓴다(cached true, AI 호출 없음).",
    "suggest_tags": "새 글의 제목과 본문을 보고 태그 3~5개를 추천한다. 게시판에 이미 있는 태그를 먼저 고른다. "
                    "글을 저장하지는 않는다.",
    "detect_duplicate": "새 글의 제목과 본문이 이미 있는 글과 뜻이 겹치는지 임베딩 유사도로 찾는다. "
                        "비슷한 글 최대 3개를 점수 높은 순으로 돌려준다. likely_duplicate는 같은 주제를 다룬 글이 이미 있다는 뜻이지, "
                        "내용이 똑같다는 뜻은 아니다. 이미 있는 글을 검사할 때는 exclude_post_id로 자기 자신을 뺀다.",
}
UNDYNE = "제목: 언다인 창 막는 법 / 본문: 초록 영혼일 때 방향키로 방패를 돌려 날아오는 창을 막으세요."
MUFFET = "제목: 머펫 거미줄 피하는 법 / 본문: 보라색 줄 세 개 위에서만 움직여요. 위아래로만 피하면 돼요."


def build_requests(post_id):
    # (짝 이름, 요청, 정답 tool)
    return [
        ("가져오기/요약", f"글 {post_id}에 적힌 공략 수치를 정확히 알려줘", "get_post"),
        ("가져오기/요약", f"글 {post_id} 댓글에 누가 뭐라고 썼는지 그대로 보여줘", "get_post"),
        ("가져오기/요약", f"글 {post_id} 무슨 내용이야? 짧게", "summarize_thread"),
        ("가져오기/요약", f"글 {post_id} 읽을 시간이 없어. 핵심이랑 댓글 분위기만", "summarize_thread"),
        ("태그/중복", f"이 글 어떤 키워드로 분류하면 좋을까? {MUFFET}", "suggest_tags"),
        ("태그/중복", f"이 글에 뭘 달아야 검색에 잘 걸릴까? {UNDYNE}", "suggest_tags"),
        ("태그/중복", f"이 내용 이미 누가 쓴 거 아닐까? {MUFFET}", "detect_duplicate"),
        ("태그/중복", f"글 올리기 전에 겹치는 글 있는지 체크해줘. {UNDYNE}", "detect_duplicate"),
        ("검색/중복", "토리엘 살리는 법을 정리한 글이 있어?", "search_posts"),
        ("검색/중복", "언다인 창 막는 요령 알려줘", "search_posts"),
        ("검색/중복", "'토리엘 살리는 법'이라는 글을 쓰려는데 같은 주제 글이 있어? 본문: 싸울 때 자비만 계속 누르세요.", "detect_duplicate"),
        ("검색/중복", f"언다인 글 쓰려고 하는데, 이미 있으면 안 쓰려고. {UNDYNE}", "detect_duplicate"),
    ]


def versions():
    after = list_tools()
    before = copy.deepcopy(after)
    for t in before:
        t["description"] = BEFORE_DESCRIPTIONS[t["name"]]
    return {"before": before, "after": after}


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    post_id = str(posts.find_one({}, {"_id": 1})["_id"])
    requests = build_requests(post_id)
    rows = []
    for version, tools in versions().items():
        for round_no in range(1, repeats + 1):
            for pair, request, expected in requests:
                time.sleep(PAUSE_SECONDS)
                try:
                    chosen, args = first_tool_call(request, tools)
                    error = None
                except Exception as e:
                    chosen, args, error = None, None, repr(e)[:120]
                rows.append({"version": version, "round": round_no, "pair": pair, "request": request,
                             "expected": expected, "chosen": chosen, "args": args,
                             "correct": error is None and chosen == expected, "error": error})
                mark = "O" if rows[-1]["correct"] else "X"
                print(f"{version:<6} {round_no} {mark} 기대 {expected:<17} 선택 {str(chosen):<17} {request[:40]} {error or ''}")

    print("\n버전별 정답 수 (짝별)")
    for version in ("before", "after"):
        mine = [r for r in rows if r["version"] == version]
        by_pair = {p: [r for r in mine if r["pair"] == p] for p in dict.fromkeys(r["pair"] for r in mine)}
        detail = "  ".join(f"{p} {sum(r['correct'] for r in rs)}/{len(rs)}" for p, rs in by_pair.items())
        errors = sum(1 for r in mine if r["error"])
        print(f"  {version:<6} 전체 {sum(r['correct'] for r in mine)}/{len(mine)}  {detail}  서버 오류 {errors}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_choice_pairs_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
