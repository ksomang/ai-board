"""tools.py의 tool 5개를 정상 입력과 잘못된 입력으로 한 번에 시험하고, tool_logs에 빠짐없이 남았는지 확인한다.

실행: python test_tools.py   (Gemini API를 몇 번 부르니 무료 한도 때문에 API 시험 사이에 잠깐 쉰다)
"""
import sys
import time
from datetime import datetime, timezone

from tools import call_tool, list_tools, posts, tool_logs

API_PAUSE_SECONDS = 4
MISSING_ID = "000000000000000000000000"


def build_cases(post_id):
    # (설명, tool 이름, 입력, 기대: "ok" 또는 오류 type, Gemini API를 부르는지)
    return [
        ("검색 정상", "search_posts", {"query": "샌즈 광선 피하는 법", "limit": 2}, "ok", True),
        ("검색어 공백뿐", "search_posts", {"query": "   "}, "invalid_input", False),
        ("limit 범위 밖", "search_posts", {"query": "샌즈", "limit": 100}, "invalid_input", False),
        ("limit 글자", "search_posts", {"query": "샌즈", "limit": "5"}, "invalid_input", False),
        ("글 읽기 정상", "get_post", {"post_id": post_id}, "ok", False),
        ("ID 모양 틀림", "get_post", {"post_id": "abc"}, "invalid_input", False),
        ("ID 빠짐", "get_post", {}, "invalid_input", False),
        ("모르는 칸", "get_post", {"post_id": post_id, "page": 2}, "invalid_input", False),
        ("없는 글", "get_post", {"post_id": MISSING_ID}, "not_found", False),
        ("요약 정상", "summarize_thread", {"post_id": post_id}, "ok", True),
        ("없는 글 요약", "summarize_thread", {"post_id": MISSING_ID}, "not_found", False),
        ("태그 추천 정상", "suggest_tags",
         {"title": "샌즈전에서 파란 뼈 피하는 요령", "content": "파란 뼈는 움직이지 않으면 안 맞아요. 화면이 파랗게 바뀌면 방향키에서 손을 떼세요."},
         "ok", True),
        ("제목 빈칸은 허용", "detect_duplicate", {"title": "", "content": "토리엘과 싸울 때 공격하지 말고 자비를 계속 고르세요."}, "ok", True),
        ("본문 빈칸", "suggest_tags", {"title": "x", "content": "   "}, "invalid_input", False),
        ("중복 검사 정상", "detect_duplicate",
         {"title": "폐허에서 토리엘 살려서 나가는 방법", "content": "토리엘과 싸울 때 공격하지 말고 자비를 계속 고르세요."},
         "ok", True),
        ("본문 너무 김", "detect_duplicate", {"title": "x", "content": "가" * 5001}, "invalid_input", False),
        ("없는 tool", "delete_post", {"post_id": post_id}, "unknown_tool", False),
    ]


def outcome(response):
    return "ok" if response["ok"] else response["error"]["type"]


def check_tool_list():
    problems = []
    for t in list_tools():
        for key in ("name", "description", "inputSchema"):
            if not t.get(key):
                problems.append(f"{t.get('name')}: {key} 없음")
    return problems


def run_cases(cases):
    failed = 0
    for label, name, arguments, expected, uses_api in cases:
        if uses_api:
            time.sleep(API_PAUSE_SECONDS)
        response = call_tool(name, arguments)
        got = outcome(response)
        passed = got == expected
        failed += not passed
        note = "" if response["ok"] else f" · {response['error']['message']}"
        print(f"{'PASS' if passed else 'FAIL'}  {label:<12} {name:<17} 기대 {expected:<13} 결과 {got}{note}")
    return failed


def check_logs(cases, started_at):
    logs = list(tool_logs.find({"created_at": {"$gte": started_at}}).sort("created_at", 1))
    if len(logs) != len(cases):
        return [f"로그 {len(logs)}개, 호출 {len(cases)}개"]
    problems = []
    for log, (label, name, _, expected, _) in zip(logs, cases):
        if log["tool"] != name or (log["error_type"] or "ok") != expected:
            problems.append(f"{label}: 로그 {log['tool']}/{log['error_type']}")
    return problems


def main():
    post = posts.find_one({}, {"_id": 1})
    cases = build_cases(str(post["_id"]))

    list_problems = check_tool_list()
    print(f"tool 목록: {len(list_tools())}개 {'이상 없음' if not list_problems else list_problems}\n")

    started_at = datetime.now(timezone.utc)
    failed = run_cases(cases)
    log_problems = check_logs(cases, started_at)

    print(f"\n결과: {len(cases) - failed}/{len(cases)} 통과")
    print(f"로그: {'호출마다 한 줄씩 남음' if not log_problems else log_problems}")
    sys.exit(1 if failed or list_problems or log_problems else 0)


if __name__ == "__main__":
    main()
