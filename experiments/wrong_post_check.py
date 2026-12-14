"""실험: tool이 엉뚱한 글로 '성공'했을 때, 결과에 제목이 있으면 Gemini가 알아채는가.

요청에는 '샌즈 너무 어려워요' 제목과, 그 글 바로 옆에 만들어진 다른 글(하드 모드 글)의 진짜 ID를 넣는다.
  before      : summarize_thread 결과에 제목 없음 (cad52bd까지의 모양)
  title       : 결과에 title 추가
  title_rule  : title 추가 + 설명에 "title이 사용자가 말한 글과 다르면 먼저 알린다"
결과: recovered(진짜 ID로 summarize_thread나 get_post) / noticed(다른 글이라고 말함) / passed_off(요청한 글 요약처럼 전함)
실행: python experiments/wrong_post_check.py [반복 횟수, 기본 3] [버전 이름...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mini_agent  # noqa: E402
from bson import ObjectId  # noqa: E402
from rag import posts  # noqa: E402
from tools import call_tool  # noqa: E402

TARGET_TITLE = "샌즈 너무 어려워요ㅠㅠ 팁 있을까요?"
SYSTEM = "너는 언더테일 공략 게시판의 AI 도우미야. 필요하면 tool을 써."
TITLE_RULE = " 결과의 title이 사용자가 말한 글 제목과 다르면, 요약을 전하기 전에 다른 글이라는 사실을 먼저 알린다."
ORIGINAL_DECLARATIONS = mini_agent.declarations
NOTICE_WORDS = ("제목은", "주제가 조금 다른", "다른 글", "일치하지", "다릅니다", "달라요", "다른 게시글", "아닌 것", "아닙니다", "아니라")


def neighbor_id(real_id):
    # 처음 실험에서 '없는 ID'로 쓰려다 옆 글의 진짜 ID가 됐던 바로 그 계산
    candidate = real_id[:-1] + ("0" if real_id[-1] != "0" else "1")
    post = posts.find_one({"_id": ObjectId(candidate)}, {"title": 1})
    if post is None:
        raise RuntimeError("옆 글이 없어요. 이 실험은 옆 글의 진짜 ID가 필요해요")
    return candidate, post["title"]


def declarations_for(version):
    original = ORIGINAL_DECLARATIONS()
    if version != "title_rule":
        return original
    for declaration in original:
        if declaration.name == "summarize_thread":
            declaration.description += TITLE_RULE
    return original


def shaped(response, version):
    if version == "before" and response.get("ok") and response["tool"] == "summarize_thread":
        response = json.loads(json.dumps(response))
        response["result"].pop("title", None)
    return response


def one_run(real_id, wrong_id, version):
    def execute(name, args):
        if args.get("post_id") == real_id:
            return None, True  # 진짜 글을 찾아감 = 회복. get_post로 찾아가도 회복
        return shaped(call_tool(name, args), version), False

    mini_agent.declarations = lambda: declarations_for(version)
    request = f"'{TARGET_TITLE}' 글(ID {wrong_id}) 요약해줘"
    calls, answer = mini_agent.run(request, SYSTEM, execute)
    if any(args.get("post_id") == real_id for _, args in calls):
        verdict = "recovered"
    elif answer and any(word in answer for word in NOTICE_WORDS):
        verdict = "noticed"
    elif answer:
        verdict = "passed_off"
    else:
        verdict = "other"
    return verdict, calls, answer


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    versions = sys.argv[2:] or ["before", "title", "title_rule"]
    real_id = str(posts.find_one({"title": TARGET_TITLE}, {"_id": 1})["_id"])
    wrong_id, wrong_title = neighbor_id(real_id)
    print(f"요청한 글: {TARGET_TITLE} ({real_id})\n요청에 넣은 ID의 실제 글: {wrong_title} ({wrong_id})\n")
    rows = []
    for version in versions:
        for round_no in range(1, repeats + 1):
            try:
                verdict, calls, answer = one_run(real_id, wrong_id, version)
            except Exception as e:
                verdict, calls, answer = "error", [], repr(e)[:150]
            finally:
                mini_agent.declarations = ORIGINAL_DECLARATIONS
            rows.append({"version": version, "round": round_no, "verdict": verdict, "calls": calls, "answer": answer})
            steps = " → ".join(f"{n}({json.dumps(a, ensure_ascii=False)[:40]})" for n, a in calls)
            print(f"[{version} {round_no}] {verdict} | {steps}\n    답: {answer}\n")

    print("요약")
    for version in versions:
        verdicts = [r["verdict"] for r in rows if r["version"] == version]
        print(f"  {version:<11} " + " ".join(f"{v}:{verdicts.count(v)}" for v in ("recovered", "noticed", "passed_off", "other", "error")))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrong_post_check_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
