"""'AI로 점검'의 경고(판단이 엇갈린 경우)가 몇 번 뜨고, 정답과 다른 판정을 얼마나 잡는지 잰다.

실행: python experiments/warning_check.py [반복 수=1] [초안 사이 쉬는 초=10]
- 정답 초안 8개(review_improve.py와 같음)는 반복 수만큼, 0.80~0.84 제목 없는 초안 12개(near_threshold.py)는 1번 돌린다.
- 정답 초안에서는 '틀린 판정 중 경고가 뜬 수'와 '맞은 판정 중 경고가 뜬 수'를 센다.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import review_draft
from review_improve import DRAFTS as LABELED  # 가져오면 Gemini 호출 사이를 4.5초 띄우고 429·503은 30초 뒤 다시 시도하게 된다
from near_threshold import DRAFTS as UNTITLED, NEAR, top_score


def run_once(title, content, gap):
    time.sleep(gap)
    try:
        run = review_draft(title, content)
    except Exception as error:
        return None, f"실패 {error!r}"[:150]
    return run, None


def main(repeat, gap):
    wrong = wrong_warned = right = right_warned = 0
    print("== 정답 초안 8개 ==")
    for expected, title, content in LABELED:
        for _ in range(repeat):
            run, error = run_once(title, content, gap)
            if error:
                print(f"[정답 {expected}] {title or '(제목 없음)'} | {error}")
                continue
            risk = run["report"].get("duplicate_risk", "보고서 없음")
            warned = bool(run["warnings"])
            if risk == expected:
                right += 1
                right_warned += warned
            else:
                wrong += 1
                wrong_warned += warned
            print(f"[정답 {expected}] {title or '(제목 없음)'} | 판정 {risk} {'맞음' if risk == expected else '틀림'} | 경고 {run['warnings']}")
    print(f"\n틀린 판정 {wrong}번 중 경고 {wrong_warned}번, 맞은 판정 {right}번 중 경고 {right_warned}번")

    print("\n== 제목 없는 0.80~0.84 초안 ==")
    warned_count = total = 0
    for content in UNTITLED:
        _, raw = top_score(content)
        if not NEAR[0] <= raw <= NEAR[1]:
            continue
        run, error = run_once("", content, gap)
        if error:
            print(f"{content[:30]}… | {error}")
            continue
        total += 1
        warned_count += bool(run["warnings"])
        print(f"원문 {raw:.4f} | 판정 {run['report'].get('duplicate_risk')} | 경고 {run['warnings']} | {content[:30]}…")
    print(f"\n제목 없는 초안 {total}개 중 경고 {warned_count}개")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 10)
