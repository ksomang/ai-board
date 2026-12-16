"""Gemini가 tool에 초안을 고쳐 넣는지, 고친 입력과 원문 입력의 결과가 얼마나 다른지 잰다.

실행: python experiments/input_rewrite.py count    → agent_runs의 'AI로 점검' 기록에서 고쳐 넣은 횟수만 센다 (Gemini 안 부름)
      python experiments/input_rewrite.py compare  → 초안마다 중복 점수(임베딩)와 추천 태그(Gemini)를 원문 입력으로 다시 재서 비교
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import agent_runs
from rag import search
from tools import DUPLICATE_SCORE, suggest_tags

CHECKED_TOOLS = ("detect_duplicate", "suggest_tags")


def original_draft(request):
    match = re.match(r"\[제목\] (.*)\n\[본문\]\n(.*)", request, re.S)
    title, content = match.group(1).strip(), match.group(2).strip()
    return ("" if title == "(아직 없음)" else title), content


def title_change(original, given):
    if not original:
        return "빈 제목을 지어 넣음"
    return "그대로" if given.strip() == original else "제목을 바꿈"


def content_change(original, given):
    given = given.strip()
    if given == original:
        return "그대로"
    if given and given in original:
        return "일부를 뺌"
    return "다시 씀"


def review_runs():
    return list(agent_runs.find({"request_type": "post_review", "steps.0": {"$exists": True}}).sort("created_at", 1))


def count():
    tally = {}
    for run in review_runs():
        title, content = original_draft(run["request"])
        for step in run["steps"]:
            if step["tool"] not in CHECKED_TOOLS:
                continue
            key = (step["tool"], title_change(title, step["arguments"].get("title", "")),
                   content_change(content, step["arguments"].get("content", "")))
            tally[key] = tally.get(key, 0) + 1
    print(f"'AI로 점검' 실행 기록 {len(review_runs())}건")
    print("tool | 제목 | 본문 | 횟수")
    for (tool, t, c), n in sorted(tally.items()):
        print(f"{tool} | {t} | {c} | {n}")


def duplicate_scores(title, content):
    """detect_duplicate와 같은 계산 (빈 제목도 받기 위해 입력 검증만 건너뜀)."""
    found = search(f"{title}\n{content}"[:1000] if title else content[:1000], k=20)[:3]
    return [(p["title"], round(p["best_score"], 4)) for p in found]


def compare():
    seen = set()
    for run in reversed(review_runs()):  # 같은 초안은 가장 최근 기록 하나만
        title, content = original_draft(run["request"])
        if content in seen:
            continue
        seen.add(content)
        print(f"\n===== {title or '(제목 없음)'} | {content[:40]}…")
        for step in run["steps"]:
            if step["tool"] not in CHECKED_TOOLS:
                continue
            given_title, given_content = step["arguments"].get("title", ""), step["arguments"].get("content", "")
            print(f"  [{step['tool']}] 제목: {title_change(title, given_title)} '{given_title}', 본문: {content_change(content, given_content)}")
            if step["tool"] == "detect_duplicate":
                gemini, raw = duplicate_scores(given_title, given_content), duplicate_scores(title, content)
                print(f"    Gemini 입력 점수: {gemini}")
                print(f"    원문 입력 점수:   {raw}")
                print(f"    같은 주제(≥{DUPLICATE_SCORE}) 판정: Gemini 입력 {gemini[0][1] >= DUPLICATE_SCORE}, 원문 {raw[0][1] >= DUPLICATE_SCORE}")
            else:
                time.sleep(4.5)
                print(f"    Gemini 입력 태그: {step.get('result_summary', '')}")
                print(f"    원문 입력 태그:   {suggest_tags(content=content, title=title)['tags']}")


if __name__ == "__main__":
    {"count": count, "compare": compare}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
