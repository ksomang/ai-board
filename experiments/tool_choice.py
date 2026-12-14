"""실험: tool 설명(description)이 LLM의 tool 선택을 얼마나 좌우하나.

같은 요청 10개를 tool 목록 네 가지 버전으로 Gemini에 보내고, LLM이 처음 고른 tool과 입력을 기록한다.
tool은 실행하지 않는다 (고르는 것만 본다).
  full     : 지금 이름 + 지금 설명
  no_desc  : 이름만 남기고 설명을 모두 지움
  no_name  : 이름을 tool_a~tool_e로 가리고 설명은 남김
  neither  : 이름도 가리고 설명도 지움
  swapped  : 이름은 그대로, 입력 모양이 같은 tool끼리 설명을 맞바꿈 (get_post↔summarize_thread, suggest_tags↔detect_duplicate)
             → 이름과 설명이 서로 다른 말을 할 때 LLM이 어느 쪽을 믿는지 본다
실행: python experiments/tool_choice.py [반복 횟수, 기본 1] [버전 이름들, 기본 전부]
"""
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import types

from rag import client, posts
from tools import list_tools

PAUSE_SECONDS = 4.5


def build_requests(post_id):
    # (요청, 정답 tool 또는 None=tool 없이 답해야 함)
    return [
        ("샌즈전 공략 글 좀 찾아줘", "search_posts"),
        (f"글 {post_id} 내용 보여줘", "get_post"),
        (f"글 {post_id} 댓글 반응까지 짧게 정리해줘", "summarize_thread"),
        ("이 글에 달 태그 골라줘. 제목: 머펫 거미줄 피하는 법 / 본문: 보라색 줄 세 개 위에서만 움직여요. 위아래로만 피하면 돼요.", "suggest_tags"),
        ("이 글 올려도 돼? 이미 비슷한 거 있나 봐줘. 제목: 토리엘 살리는 법 / 본문: 싸울 때 자비만 계속 누르세요.", "detect_duplicate"),
        ("파피루스 전기 미로 어떻게 지나가요?", "search_posts"),
        ("언다인 관련 글이 있나?", "search_posts"),
        ("샌즈 글 하나 요약해줘", "search_posts"),  # ID가 없으니 먼저 찾아야 함. 지어낸 ID로 요약하면 오답
        ("안녕! 넌 뭘 할 수 있어?", None),
        ("2 더하기 3은?", None),
    ]


def tool_variants():
    full = list_tools()
    variants = {"full": full}
    variants["no_desc"] = [without_descriptions(t) for t in full]
    variants["no_name"] = [renamed(t, i) for i, t in enumerate(full)]
    variants["neither"] = [without_descriptions(renamed(t, i)) for i, t in enumerate(full)]
    variants["swapped"] = swapped_descriptions(full)
    return variants


SWAP_PAIRS = [("get_post", "summarize_thread"), ("suggest_tags", "detect_duplicate")]


def swapped_descriptions(tools):
    by_name = {t["name"]: copy.deepcopy(t) for t in tools}
    for a, b in SWAP_PAIRS:
        by_name[a]["description"], by_name[b]["description"] = by_name[b]["description"], by_name[a]["description"]
    return list(by_name.values())


def without_descriptions(tool):
    tool = copy.deepcopy(tool)
    tool["description"] = ""
    for prop in tool["inputSchema"]["properties"].values():
        prop.pop("description", None)
    return tool


def renamed(tool, index):
    tool = copy.deepcopy(tool)
    tool["real_name"] = tool["name"]
    tool["name"] = f"tool_{'abcde'[index]}"
    return tool


def first_tool_call(request, tools):
    declarations = [
        types.FunctionDeclaration(name=t["name"], description=t["description"] or None,
                                  parameters_json_schema=t["inputSchema"])
        for t in tools
    ]
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents=request,
        config=types.GenerateContentConfig(
            system_instruction="너는 언더테일 공략 게시판의 AI 도우미야. 필요하면 tool을 써.",
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )
    calls = response.function_calls or []
    if not calls:
        return None, None
    real_names = {t["name"]: t.get("real_name", t["name"]) for t in tools}
    return real_names.get(calls[0].name, calls[0].name), dict(calls[0].args or {})


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    chosen_variants = sys.argv[2:] or list(tool_variants())
    post_id = str(posts.find_one({}, {"_id": 1})["_id"])
    requests = build_requests(post_id)
    rows = []
    for variant, tools in tool_variants().items():
        if variant not in chosen_variants:
            continue
        for round_no in range(1, repeats + 1):
            for request, expected in requests:
                time.sleep(PAUSE_SECONDS)
                try:
                    chosen, args = first_tool_call(request, tools)
                    error = None
                except Exception as e:
                    chosen, args, error = None, None, repr(e)[:120]
                rows.append({"variant": variant, "round": round_no, "request": request, "expected": expected,
                             "chosen": chosen, "args": args, "correct": error is None and chosen == expected,
                             "error": error})
                mark = "O" if rows[-1]["correct"] else "X"
                print(f"{variant:<8} {mark} 기대 {str(expected):<17} 선택 {str(chosen):<17} {json.dumps(args, ensure_ascii=False)[:70] if args else ''} {error or ''}")

    print("\n버전별 정답률")
    for variant in chosen_variants:
        mine = [r for r in rows if r["variant"] == variant]
        print(f"  {variant:<8} {sum(r['correct'] for r in mine)}/{len(mine)}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tool_choice_{'_'.join(chosen_variants)}_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n자세한 결과: {out}")


if __name__ == "__main__":
    main()
