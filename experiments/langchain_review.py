"""'AI로 점검'을 랭체인 create_agent로 다시 만들어, 같은 초안 8개에서 판정과 '다음 호출이 받는 재료'를 본다.

실행: python experiments/langchain_review.py        → 초안 8개 × 3번
      python experiments/langchain_review.py 1      → 초안 8개 × 1번 (빠른 확인)
필요: pip install langchain langchain-google-genai (실험 전용, requirements.txt에는 넣지 않음)
- tool은 우리 tools.call_tool을 그대로 부른다 (검증·로그 포함). 지시서는 AGENT_RULES + REVIEW_RULES의 칸 채우는 법.
- 보고서는 response_format=ToolStrategy(ReviewReport): 보고서도 'tool 호출 하나'로 Agent 반복 안에서 나온다.
- 모델을 부를 때마다 받은 메시지 수와, 그 안에 Agent가 앞에서 쓴 글(tool 호출 말고 문장)이 있었는지 기록한다.
"""
import json
import os
import sys
import time
import types as pytypes


def use_plain_json_if_meteorjson_blocked():
    """랭체인이 쓰는 meteorjson의 DLL을 Windows 스마트 앱 컨트롤이 막아서(서명 없음), 같은 이름의 표준 json 대용품을 끼운다.
    이 실험에서 meteorjson은 원격 서버 통신(langgraph_sdk)과 기록(langsmith)용이라 쓰이지 않는다."""
    try:
        import meteorjson  # noqa: F401
        return
    except ImportError:
        pass
    shim = pytypes.ModuleType("meteorjson")
    for i, name in enumerate(["OPT_NON_STR_KEYS", "OPT_SERIALIZE_DATACLASS", "OPT_SERIALIZE_NUMPY",
                              "OPT_SERIALIZE_UUID", "OPT_PASSTHROUGH_SUBCLASS", "OPT_SORT_KEYS", "OPT_INDENT_2"]):
        setattr(shim, name, 1 << i)
    shim.JSONDecodeError = json.JSONDecodeError
    shim.Fragment = type("Fragment", (), {"__init__": lambda self, payloadb: setattr(self, "payloadb", payloadb)})
    shim.dumps = lambda obj, default=None, option=None: json.dumps(obj, default=default or str, ensure_ascii=False).encode()
    shim.loads = json.loads
    sys.modules["meteorjson"] = shim


use_plain_json_if_meteorjson_blocked()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI

from agent import AGENT_RULES, BUTTON_TYPES, POST_REVIEW, REVIEW_RULES, ReviewReport
from tools import call_tool, list_tools

# experiments/review_improve.py와 같은 초안·정답 (높음: 기존 글이 핵심 질문에 이미 답함 / 중간: 같은 주제지만 핵심엔 답 안 함 / 낮음: 같은 주제 글 없음)
DRAFTS = [
    ("높음", "", "몰살 루트 샌즈전에서 첫 패턴부터 계속 죽어요. KR 때문에 체력이 계속 깎이는데 어떻게 버텨요? 이 질문 올려도 될까요?"),
    ("높음", "테미 아머 어디서 팔아요?", "엄청 좋은 방어구라던데 어디 가야 살 수 있어요? 가격도 많이 비싼가요?"),
    ("높음", "트루 평화 후에 몰살 하면?", "트루 평화 엔딩을 본 다음에 몰살 루트를 하면 그 뒤 평화 엔딩이 달라진다던데 진짜인가요?"),
    ("중간", "KR 독뎀 정확한 수치 궁금해요", "샌즈전 KR은 프레임마다 체력이 정확히 몇씩 깎이나요? 개념 말고 숫자로 계산법을 알고 싶어요."),
    ("중간", "테미 대학 보내는 데 얼마 들어요?", "테미 마을에서 테미를 대학에 보낼 수 있다던데 정확히 몇 G가 필요하고 보내면 뭐가 달라지나요?"),
    ("중간", "메타톤 EX 노란 영혼 구간 질문", "메타톤 EX 전투 중 노란 영혼 구간에서 어디를 쏴야 시청률이 제일 많이 올라요?"),
    ("낮음", "언더테일 OST 추천해 주세요", "작업할 때 들을 언더테일 OST를 찾고 있어요. 다들 어떤 곡을 제일 좋아하세요?"),
    ("낮음", "언더테일 굿즈 어디서 사요?", "샌즈 인형이나 피규어 같은 공식 굿즈를 한국에서 살 수 있는 곳이 있나요?"),
]

SPEC = BUTTON_TYPES[POST_REVIEW]
REPORT_RULES = "\n".join(l for l in REVIEW_RULES.splitlines() if l.startswith(("-", "  ")))
SYSTEM = (AGENT_RULES.format(label=SPEC["label"], must_have=SPEC["answer_must_have"], how=f"- 진행 방법: {SPEC['how']}")
          + "\n최종 보고서 칸 채우는 법:\n" + REPORT_RULES
          + "\n- tool로 확인을 마치면 최종 답은 ReviewReport로 내.")


def board_tools():
    def make(name):
        return lambda **kwargs: call_tool(name, kwargs)
    return [StructuredTool(name=t["name"], description=t["description"], args_schema=t["inputSchema"], func=make(t["name"]))
            for t in list_tools() if t["name"] in SPEC["tools"]]


class ModelCalls(BaseCallbackHandler):
    """모델을 부를 때마다 받은 메시지를 본다."""
    def __init__(self):
        self.calls = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        history = messages[0]
        ai_texts = [m.text.strip() for m in history if m.type == "ai" and m.text.strip()]
        self.calls.append({"messages": len(history), "ai_texts": ai_texts})


def build():
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL"),
        api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        max_retries=3,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.2, max_bucket_size=1),  # 분당 12번 아래로
    )
    return create_agent(model=model, tools=board_tools(), system_prompt=SYSTEM, response_format=ToolStrategy(ReviewReport))


def main(repeat):
    agent = build()
    hits, total, call_counts, saw_text = 0, 0, [], 0
    for expected, title, content in DRAFTS:
        draft = f"[제목] {title.strip() or '(아직 없음)'}\n[본문]\n{content.strip()}"
        risks = []
        for _ in range(repeat):
            watcher = ModelCalls()
            started = time.perf_counter()
            try:
                result = agent.invoke({"messages": [{"role": "user", "content": f"<request>{draft}</request>"}]},
                                      config={"callbacks": [watcher], "recursion_limit": 25})
            except Exception as error:
                risks.append("실패")
                print(f"  실패: {error!r}"[:300])
                continue
            report = result.get("structured_response")
            risk = report.duplicate_risk if report else "보고서 없음"
            risks.append(risk)
            total += 1
            hits += risk == expected
            call_counts.append(len(watcher.calls))
            used = [m.name for m in result["messages"] if m.type == "tool"]
            last = watcher.calls[-1] if watcher.calls else {"messages": 0, "ai_texts": []}
            saw_text += bool(last["ai_texts"])
            print(f"[정답 {expected}] {title or '(제목 없음)'} | 판정 {risk} | Agent 모델 호출 {len(watcher.calls)}번 "
                  f"| 메시지 수 {[c['messages'] for c in watcher.calls]} | {time.perf_counter() - started:.1f}초")
            print("  tool:", used)
            if last["ai_texts"]:
                print("  마지막 호출이 받은 Agent의 앞 문장:", [t[:150] for t in last["ai_texts"]])
            if report:
                print("  이유:", report.duplicate_reason[:200])
        print(f"  => {risks}\n")
    print(f"정답과 같은 판정: {hits}/{len(DRAFTS) * repeat} (보고서가 나온 실행 {total}번)")
    if call_counts:
        print(f"한 번 점검에 모델 호출: 평균 {sum(call_counts) / len(call_counts):.1f}번, 최소 {min(call_counts)}, 최대 {max(call_counts)}")
    print(f"보고서를 쓴 마지막 호출이 Agent의 앞 문장을 받은 실행: {saw_text}/{total}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
