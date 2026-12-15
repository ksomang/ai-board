"""'AI로 점검' 흐름 확인: 초안 3개(겹치는 질문 / 같은 주제 다른 질문 / 게시판에 없는 주제)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import review_draft

DRAFTS = [
    ("겹치는 질문", "", "몰살 루트 샌즈전에서 첫 패턴부터 계속 죽어요. KR 때문에 체력이 계속 깎이는데 어떻게 버텨요? 이 질문 올려도 될까요?"),
    ("같은 주제 다른 질문", "트루 평화 후에 몰살 하면?", "트루 평화 엔딩을 본 다음에 몰살 루트를 하면 그 뒤 평화 엔딩이 달라진다던데 진짜인가요?"),
    ("게시판에 없는 주제", "언더테일 OST 추천해 주세요", "작업할 때 들을 언더테일 OST를 찾고 있어요. 다들 어떤 곡을 제일 좋아하세요?"),
]

if __name__ == "__main__":
    only = sys.argv[1:]
    for i, (label, title, content) in enumerate(DRAFTS):
        if only and str(i) not in only:
            continue
        print(f"\n===== {label} =====")
        try:
            run = review_draft(title, content)
        except Exception as error:
            print("오류:", repr(error))
            continue
        for s in run["steps"]:
            detail = "ok" if s["ok"] else f"실패 {s['error']['type']}: {s['error']['message']}"
            print(f"  단계 {s['step']}: {s['tool']} {json.dumps(s['arguments'], ensure_ascii=False)} -> {detail}")
        print("반복:", run["loops"], "| 사용한 tool:", run["tools_used"], "| 걸린 ms:", run.get("duration_ms"))
        print("Agent 답:", run["answer"])
        print("보고서:", json.dumps(run.get("report"), ensure_ascii=False, indent=2))
        time.sleep(15)
