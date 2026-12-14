"""8단계 완료 기준 확인. 실행: python test_agent.py  (Gemini를 20번 안팎 부른다)"""
import sys
import time
from types import SimpleNamespace

from bson import ObjectId

from agent import REQUEST_TYPES, agent_runs, run_agent, run_one_call

TYPE_CASES = [
    ("board_question", "테미 아머는 어디서 사?"),
    ("duplicate_check", "이 글 올려도 돼? 겹치는 거 있나 봐줘. 제목: 샌즈 광선 피하는 요령 / 본문: 가스터 블래스터 입 방향을 보고 미리 옆으로 빠지세요."),
    ("writing_help", "메타톤 퀴즈 정답 정리한 글 쓰는 중인데 제목이랑 태그 좀 추천해줘. 본문: 메타톤 퀴즈쇼 문제별 정답을 정리했어요."),
    ("comment_summary", "'샌즈 너무 어려워요' 글 댓글들 어떤 분위기야?"),
    ("unknown", "오늘 서울 날씨 어때?"),
]
results = []


def check(name, passed, detail=""):
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'} {name} {detail}")


def run_with_retry(request, **options):
    try:
        return run_agent(request, **options)
    except Exception as error:
        print(f"  (실패, 30초 뒤 한 번 더: {error})")
        time.sleep(30)
        return run_agent(request, **options)


def saved(run):
    return run.get("run_id") is not None and agent_runs.find_one({"_id": ObjectId(run["run_id"])}) is not None


if __name__ == "__main__":
    for expected, request in TYPE_CASES:
        run = run_with_retry(request)
        check(f"유형 분류 {expected}", run["request_type"] == expected, f"(실제 {run['request_type']})")
        check(f"  tool 1회 이상", len(run["steps"]) >= 1, f"{run['tools_used']}")
        check(f"  사용한 tool 목록", run["tools_used"] == list(dict.fromkeys(s["tool"] for s in run["steps"])))
        check(f"  실행 로그 저장", saved(run), run.get("run_id", ""))
        print(f"  답: {run['answer'][:120]}")
        time.sleep(10)

    run = run_with_retry("'샌즈 너무 어려워요' 글 댓글들 어떤 분위기야?", max_steps=1)
    check("최대 반복: 한도 1에서 멈추고 답을 마무리", run["stopped_by_limit"] and run["loops"] == 1 and bool(run["answer"]),
          f"(loops {run['loops']}, steps {len(run['steps'])})")
    time.sleep(10)

    call = SimpleNamespace(name="get_post", args={"post_id": "000000000000000000000000"})
    fake_run, seen = {"steps": []}, set()
    for step in (1, 2):
        run_one_call(call, REQUEST_TYPES["board_question"], seen, step, fake_run)
    second = fake_run["steps"][1]
    check("같은 호출 막기: 두 번째 같은 get_post는 실행하지 않음", not second["ok"] and second["error"]["type"] == "repeated_call")

    run = run_with_retry("ID 000000000000000000000000 글 댓글 요약해줘")
    failed_tools = [f["tool"] for f in run["failures"]]
    check("일부러 실패: failures에 기록", bool(failed_tools), str(run["failures"]))
    check("일부러 실패: 최종 답에 실패한 tool이 나옴", all(t in run["answer"] for t in failed_tools), f"\n  답: {run['answer']}")

    print(f"\n{sum(results)}/{len(results)} 통과")
    sys.exit(0 if all(results) else 1)
