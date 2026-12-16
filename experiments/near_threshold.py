"""0.82 기준 바로 근처 초안에서, Gemini가 tool 입력을 고쳐 넣으면 같은 주제 판정이 바뀌는지 잰다.

실행: python experiments/near_threshold.py find  → 제목 없는 초안들의 원문 중복 점수만 잰다 (임베딩만, Gemini 채팅 안 부름)
      python experiments/near_threshold.py server → 고친 뒤: 서버가 원문으로 채운 detect_duplicate를 초안마다 3번 부르고, 실제 점검 2번으로 원문이 들어가는지 본다
      python experiments/near_threshold.py review → 고친 뒤: 0.80~0.84 초안 12개를 제목 없이 실제 'AI로 점검'으로 1번씩 돌려,
                                                  점수 판정(0.82)과 보고서 판정(읽은 글 내용 기준)이 같은 주제 글을 찾는지 비교
      python experiments/near_threshold.py run   → 원문 점수가 0.80~0.84인 초안마다 Gemini가 detect_duplicate 입력을 3번 쓰게 하고,
                                                  그 입력으로 잰 점수와 원문 점수의 판정을 비교한다 (tool은 실제로 실행하지 않음)
- Gemini에게 주는 지시서·tool 목록은 실제 'AI로 점검'과 같다. 다만 첫 호출에서 detect_duplicate만 고르게 강제한다.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import types

from agent import BUTTON_TYPES, POST_REVIEW, agent_config, with_retry, client
from rag import search
from tools import DUPLICATE_SCORE

NEAR = (0.80, 0.84)
REPEAT = 3

DRAFTS = [
    "토리엘이랑 싸울 때 계속 살려주기 눌러도 되나요? 체력이 너무 빨리 깎여서 무서워요.",
    "파피루스 파란 공격은 가만히 있어야 하나요 점프해야 하나요? 자꾸 맞아요.",
    "언다인한테 쫓길 때 물 주는 거 놓쳤는데 트루 평화 못 하나요?",
    "메타톤 EX에서 시청률 올리는 방법 좀 알려 주세요. 자꾸 시간 끝나요.",
    "아스고어가 자비 버튼을 부숴 버렸는데 이제 어떻게 해야 돼요?",
    "샌즈 KR이 뭔지 모르겠어요. 체력이 계속 보라색으로 깎여요.",
    "몰살 루트에서 킬 수 몇 마리 채워야 하는지 지역별로 알려 주세요.",
    "처음 하는데 어떤 루트부터 해야 하나요? 스포 없이 알려 주세요.",
    "LOVE가 높아지면 뭐가 안 좋은 거예요? 그냥 레벨 아닌가요?",
    "테미 아머 너무 비싼데 돈 어떻게 모아요?",
    "영혼 색깔이 바뀌면 조작이 달라지던데 색마다 뭐가 다른지 정리된 글 있나요?",
    "트루 랩 열쇠 4개 어디 있는지 모르겠어요. 발전기 켜야 한다는데요.",
    "머펫 전투에서 거미 빵 쓰면 어떻게 되나요? 돈 내는 방법도 있다던데.",
    "하드 모드는 어떻게 들어가요? 이름 바꾸면 된다던데 뭐라고 써야 하나요?",
    "플라위가 결국 누구예요? 엔딩 보고도 잘 모르겠어요.",
    "중립 엔딩 마지막에 오는 전화는 누가 거는 거예요?",
]


def top_score(text):
    found = search(text[:1000], k=20)[:1]
    return (found[0]["title"], round(found[0]["best_score"], 4)) if found else ("", 0.0)


def find():
    for content in DRAFTS:
        title, score = top_score(content)
        mark = "근처" if NEAR[0] <= score <= NEAR[1] else ""
        print(f"{score:.4f} {mark:2} | {content[:30]}… | 1등 글: {title}")


def gemini_input(content):
    config = agent_config(BUTTON_TYPES[POST_REVIEW])
    request = f"<request>[제목] (아직 없음)\n[본문]\n{content}</request>"
    response = with_retry(lambda: client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents=[types.Content(role="user", parts=[types.Part(text=request)])],
        config=types.GenerateContentConfig(
            **config,
            max_output_tokens=1500,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=["detect_duplicate"])),
        ),
    ))
    call = (response.function_calls or [None])[0]
    return dict(call.args or {}) if call else None


def run():
    flips, total = 0, 0
    for content in DRAFTS:
        _, raw = top_score(content)
        if not NEAR[0] <= raw <= NEAR[1]:
            continue
        print(f"\n===== 원문 {raw:.4f} (같은 주제 {raw >= DUPLICATE_SCORE}) | {content}")
        for i in range(REPEAT):
            time.sleep(4.5)
            try:
                args = gemini_input(content)
            except Exception as error:
                print(f"  {i + 1}회: 실패 {error!r}"[:200])
                continue
            if not args:
                print(f"  {i + 1}회: tool을 안 고름")
                continue
            title, given = args.get("title", ""), args.get("content", "")
            _, score = top_score(f"{title}\n{given}")
            flipped = (score >= DUPLICATE_SCORE) != (raw >= DUPLICATE_SCORE)
            total += 1
            flips += flipped
            body = "그대로" if given.strip() == content else ("일부 뺌" if given.strip() and given.strip() in content else "다시 씀")
            print(f"  {i + 1}회: {score:.4f} (차이 {score - raw:+.4f}) 판정 바뀜 {flipped} | 제목 '{title}' | 본문 {body}")
    print(f"\n판정이 바뀐 횟수: {flips}/{total}")


def server():
    from agent import review_draft
    from tools import call_tool
    for content in DRAFTS:
        _, raw = top_score(content)
        if not NEAR[0] <= raw <= NEAR[1]:
            continue
        scores = [call_tool("detect_duplicate", {"title": "", "content": content})["result"]["candidates"][0]["score"]
                  for _ in range(REPEAT)]
        print(f"원문 {raw:.4f} | 서버가 채운 입력 {scores} | 같은 주제 {[s >= DUPLICATE_SCORE for s in scores]} | {content[:30]}…")
    for content in DRAFTS[1:3]:
        time.sleep(5)
        run = review_draft("", content)
        print(f"\n실제 점검: {content[:30]}… | 위험 {run['report'].get('duplicate_risk')}")
        for s in run["steps"]:
            if s["tool"] in ("detect_duplicate", "suggest_tags"):
                print(f"  {s['tool']} 입력 {s['arguments']} | Gemini가 쓰려던 입력 {s.get('gemini_arguments', '(같음)')}")


def review(only=None, gap=5):
    """only: 이 낱말이 들어간 초안만 돌린다(쉼표로 여러 개). gap: 초안 사이 쉬는 초 (분당 15번 한도 때문)."""
    from agent import review_draft
    by_score = by_report = total = 0
    words = only.split(",") if only else None
    for content in DRAFTS:
        top_title, raw = top_score(content)
        if not NEAR[0] <= raw <= NEAR[1] or (words and not any(w in content for w in words)):
            continue
        time.sleep(gap)
        try:
            run = review_draft("", content)
        except Exception as error:
            print(f"실패 {error!r}"[:200], "|", content[:30])
            continue
        report = run["report"]
        read = [s["result"]["title"] for s in run["steps"] if s["ok"] and s["tool"] == "get_post"]
        risk = report.get("duplicate_risk", "보고서 없음")
        total += 1
        by_score += raw >= DUPLICATE_SCORE
        by_report += risk in ("높음", "중간")
        print(f"원문 점수 {raw:.4f} (0.82 판정 {'같은 주제' if raw >= DUPLICATE_SCORE else '없음'}) | 보고서 {risk} | {content[:30]}…")
        print(f"  1등 글: {top_title} | get_post로 읽은 글: {read}")
        print(f"  이유: {report.get('duplicate_reason', '')[:160]}")
    print(f"\n같은 주제 글이 있다고 본 횟수: 0.82 점수 판정 {by_score}/{total}, 보고서(높음·중간) {by_report}/{total}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "review":
        review(sys.argv[2] if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    else:
        {"find": find, "run": run, "server": server}.get(command, lambda: print(__doc__))()
