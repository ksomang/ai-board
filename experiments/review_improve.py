"""'AI로 점검' 개선 실험 두 가지.

A. 중복 위험 판정 기준: 같은 Agent 결과(tool 결과)로 보고서만 옛 기준/새 기준으로 3번씩 만들어 정답 표와 비교한다.
B. 보고서 합치기: Agent 마지막 답을 글 대신 보고서 JSON으로 바로 받게 하면 Gemini 호출 수와 '질문에 답해 버리기'가 줄어드는지.

실행: python experiments/review_improve.py agents   → 지금 방식으로 초안 8개 Agent 실행, 결과를 experiments/out/review_runs.json에 저장
      python experiments/review_improve.py reports  → 저장한 결과로 A 실험
      python experiments/review_improve.py merged   → B 실험 (합친 방식으로 초안 8개)
주의: 옛 기준은 d8cf095 시점 agent.REVIEW_RULES를 기준으로 만든다. 그 뒤 agent.py에 새 기준이 들어가서, 지금 돌리면 옛/새가 같아진다.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import types
from google.genai.errors import ClientError, ServerError

import agent
from agent import (BUTTON_TYPES, POST_REVIEW, WRAP_UP, ReviewReport, agent_config, checked_report,
                   review_draft, run_one_call)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "review_runs.json")

# 정답 기준. 높음: 기존 글 하나가 초안의 핵심 질문에 이미 직접 답한다 / 중간: 같은 주제 글은 있지만 핵심 질문엔 답하지 않는다 / 낮음: 같은 주제 글이 없다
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

NEW_RISK_RULE = """- duplicate_risk는 detect_duplicate의 점수나 likely_duplicate가 아니라, get_post로 읽은 글의 내용으로 정해.
  높음: 읽은 글 하나가 초안의 핵심 질문에 이미 직접 답한다.
  중간: 같은 주제 글은 있지만 초안의 핵심 질문에는 답하지 않는다(일부만 다루거나 다른 부분을 다룬다).
  낮음: 같은 주제 글이 없다.
  점수는 비슷한 글 후보를 고르는 데만 참고해."""
OLD_RISK_LINE = next(line for line in agent.REVIEW_RULES.splitlines() if line.startswith("- duplicate_risk"))
OLD_RULES = agent.REVIEW_RULES
NEW_RULES = agent.REVIEW_RULES.replace(OLD_RISK_LINE, NEW_RISK_RULE)

# Gemini 호출을 세고, 분당 15회 한도에 걸리지 않게 호출 사이를 4.5초 띄운다
calls = {"count": 0, "last": 0.0}
original_generate = agent.client.models.generate_content


def counted_generate(*args, **kwargs):
    wait = 4.5 - (time.monotonic() - calls["last"])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(3):
        try:
            calls["last"] = time.monotonic()
            calls["count"] += 1
            return original_generate(*args, **kwargs)
        except (ClientError, ServerError) as error:
            if attempt == 2 or error.code not in (429, 503):
                raise
            print(f"    ({error.code}, 30초 쉬고 다시)")
            time.sleep(30)


agent.client.models.generate_content = counted_generate


def run_agents():
    saved = []
    for expected, title, content in DRAFTS:
        calls["count"] = 0
        run = review_draft(title, content)
        saved.append({"expected": expected, "title": title, "content": content, "request": run["request"],
                      "steps": run["steps"], "answer": run["answer"], "report_risk": run["report"].get("duplicate_risk"),
                      "gemini_calls": calls["count"], "duration_ms": run["duration_ms"]})
        print(f"\n[{expected}] {title or '(제목 없음)'} | 호출 {calls['count']}번 | {run['duration_ms']}ms")
        print("  tool:", [(s["tool"], s["arguments"].get("post_id") or s["arguments"].get("query") or "") for s in run["steps"]])
        print("  Agent 답:", run["answer"])
        print("  보고서 위험:", run["report"].get("duplicate_risk"), "|", run["report"].get("duplicate_reason"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(saved, f, ensure_ascii=False, indent=1, default=str)


def run_reports(repeat=3):
    saved = json.load(open(OUT, encoding="utf-8"))
    score = {"옛 기준": 0, "새 기준": 0}
    for item in saved:
        read = [s["result"]["title"] for s in item["steps"] if s["ok"] and s["tool"] == "get_post"]
        print(f"\n[정답 {item['expected']}] {item['title'] or '(제목 없음)'} | get_post로 읽은 글: {read}")
        for label, rules in (("옛 기준", OLD_RULES), ("새 기준", NEW_RULES)):
            agent.REVIEW_RULES = rules
            risks = []
            for _ in range(repeat):
                report = agent.review_report(item)
                risks.append(report.get("duplicate_risk", "실패"))
            score[label] += sum(r == item["expected"] for r in risks)
            print(f"  {label}: {risks}")
    total = len(saved) * repeat
    print(f"\n정답과 같은 판정: 옛 기준 {score['옛 기준']}/{total}, 새 기준 {score['새 기준']}/{total}")


def run_reports_without_answer(repeat=3):
    """새 기준 + Agent 답을 보고서 재료에서 뺀다: 보고서가 Agent 답의 '중복 가능성은 낮으며'를 따라 쓰는지 확인."""
    saved = json.load(open(OUT, encoding="utf-8"))
    agent.REVIEW_RULES = NEW_RULES.replace(", <agent_answer>는 Agent의 정리야", "")
    hits = 0
    for item in saved:
        risks = [agent.review_report({**item, "answer": "(주지 않음)"}).get("duplicate_risk", "실패") for _ in range(repeat)]
        hits += sum(r == item["expected"] for r in risks)
        print(f"[정답 {item['expected']}] {item['title'] or '(제목 없음)'} | 새 기준, Agent 답 뺌: {risks}")
    print(f"\n정답과 같은 판정: {hits}/{len(saved) * repeat}")


def run_merged():
    spec = BUTTON_TYPES[POST_REVIEW]
    for expected, title, content in DRAFTS:
        calls["count"] = 0
        started = time.perf_counter()
        draft = f"[제목] {title.strip() or '(아직 없음)'}\n[본문]\n{content.strip()}"
        run = {"request": draft, "request_type": POST_REVIEW, "steps": []}
        config = agent_config(spec)
        config["system_instruction"] = (config["system_instruction"] + "\n최종 보고서 칸 채우는 법:\n"
                                        + "\n".join(l for l in NEW_RULES.splitlines() if l.startswith(("-", "  ")))
                                        + "\n- tool로 확인을 마치면 최종 답은 글이 아니라 정해진 JSON 보고서로만 써.")
        contents = [types.Content(role="user", parts=[types.Part(text=f"<request>{draft}</request>")])]
        seen, report, text, error = set(), None, "", None
        try:
            for step in range(1, agent.MAX_STEPS + 2):
                mode = "ANY" if step == 1 else ("NONE" if step > agent.MAX_STEPS else "AUTO")
                if step > agent.MAX_STEPS:
                    contents.append(types.Content(role="user", parts=[types.Part(text=WRAP_UP)]))
                # 첫 단계(ANY, tool 강제)는 JSON 응답 형식과 함께 쓸 수 없다는 400을 받아서, 둘째 단계부터만 JSON을 건다
                json_format = {} if mode == "ANY" else {"response_mime_type": "application/json", "response_schema": ReviewReport}
                response = agent.client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL"), contents=contents,
                    config=types.GenerateContentConfig(
                        **config, max_output_tokens=1500, **json_format,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
                    ),
                )
                if not response.function_calls:
                    text = response.text or ""
                    report = checked_report(response.parsed, run["steps"]) if response.parsed else None
                    break
                contents.append(response.candidates[0].content)
                parts = [run_one_call(c, spec, seen, step, run) for c in response.function_calls]
                contents.append(types.Content(role="user", parts=parts))
        except Exception as e:
            error = repr(e)
        ms = round((time.perf_counter() - started) * 1000)
        print(f"\n[정답 {expected}] {title or '(제목 없음)'} | 호출 {calls['count']}번 | {ms}ms")
        print("  tool:", [(s["tool"], s["arguments"].get("post_id") or s["arguments"].get("query") or "") for s in run["steps"]])
        if error:
            print("  오류:", error)
        elif report is None:
            print("  보고서 JSON을 읽지 못함. 받은 글:", text[:300])
        else:
            print("  보고서:", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    {"agents": run_agents, "reports": run_reports, "reports_noanswer": run_reports_without_answer,
     "merged": run_merged}.get(command, lambda: print(__doc__))()
