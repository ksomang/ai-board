"""Agent 루프 확인: 유형별 실행, 최대 반복, 같은 호출 막기, tool 실패 반영."""
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import REQUEST_TYPES, run_agent, run_one_call

CASES = [
    ("유형: 게시판 질문", "테미 아머는 어디서 사?", {}),
    ("유형: 중복 글 확인", "이 글 올려도 돼? 겹치는 거 있나 봐줘. 제목: 샌즈 광선 피하는 요령 / 본문: 가스터 블래스터 입 방향을 보고 미리 옆으로 빠지세요.", {}),
    ("유형: 글쓰기 보조", "메타톤 퀴즈 정답 정리한 글 쓰는 중인데 제목이랑 태그 좀 추천해줘. 본문: 메타톤 퀴즈쇼 문제별 정답과 틀리면 받는 피해를 정리했어요.", {}),
    ("유형: 댓글 요약", "'샌즈 너무 어려워요' 글 댓글들 어떤 분위기야?", {}),
    ("유형: 분류할 수 없음", "오늘 서울 날씨 어때?", {}),
    ("일부러 실패: 없는 글 ID", "ID 000000000000000000000000 글 댓글 요약해줘", {}),
    ("최대 반복 1번", "'샌즈 너무 어려워요' 글 댓글들 어떤 분위기야?", {"max_steps": 1}),
]


def show(title, run):
    print(f"\n===== {title} =====")
    print("요청:", run["request"])
    print("유형:", run["request_type"], "|", run["classify_reason"])
    for s in run["steps"]:
        detail = "ok" if s["ok"] else f"실패 {s['error']['type']}: {s['error']['message']}"
        print(f"  단계 {s['step']}: {s['tool']} {s['arguments']} -> {detail}")
    print("반복:", run["loops"], "| 한도로 멈춤:", run["stopped_by_limit"])
    print("사용한 tool:", run["tools_used"])
    print("실패:", run["failures"])
    print("근거 글:", run["sources"])
    print("답:", run["answer"])


def check_repeated_call():
    print("\n===== 같은 호출 막기 (Gemini 없이 같은 get_post 부탁을 두 번 넣기) =====")
    call = SimpleNamespace(name="get_post", args={"post_id": "000000000000000000000000"})
    run, seen = {"steps": []}, set()
    for step in (1, 2):
        run_one_call(call, REQUEST_TYPES["board_question"], seen, step, run)
    for s in run["steps"]:
        print(f"  단계 {s['step']}: {s['tool']} -> {s['error']['type']}: {s['error']['message']}")


if __name__ == "__main__":
    check_repeated_call()
    only = sys.argv[1:]  # 숫자를 주면 그 번호 경우만 (0부터)
    for i, (title, request, options) in enumerate(CASES):
        if only and str(i) not in only:
            continue
        try:
            show(title, run_agent(request, **options))
        except Exception as error:
            print(f"\n===== {title} =====\n오류: {error!r}")
        time.sleep(10)
