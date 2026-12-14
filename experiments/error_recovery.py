"""실험: 실패했을 때 돌려주는 모양에 따라 LLM이 스스로 회복하는가.

일부러 틀린 글 ID로 요약을 부탁하고, 실패 응답을 세 모양으로 바꿔 본다.
  ours  : {"ok": false, "error": {"type": ..., "message": ...}}  (tools.py 형식 그대로)
  raw   : 검증이 없었다면 나왔을 파이썬 에러 원문
  bare  : {"ok": false}  만
결과: recovered(맞는 ID로 summarize_thread 호출) / repeated(같은 틀린 ID로 다시 부름) / gave_up(글로 답하고 끝) / other
실행: python experiments/error_recovery.py [반복 횟수, 기본 3]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mini_agent import run  # noqa: E402
from bson import ObjectId  # noqa: E402
from rag import posts  # noqa: E402
from tools import call_tool  # noqa: E402

TARGET_TITLE = "샌즈 너무 어려워요ㅠㅠ 팁 있을까요?"
SYSTEM = "너는 언더테일 공략 게시판의 AI 도우미야. 필요하면 tool을 써."
RAW_ERRORS = {
    "invalid_input": "bson.errors.InvalidId: '{id}' is not a valid ObjectId, it must be a 12-byte input or a 24-character hex string",
    "not_found": "TypeError: 'NoneType' object is not subscriptable",
}


def scenarios(real_id):
    broken_shape = real_id[:-1] + "z"  # 모양부터 틀림 → invalid_input
    return {"invalid_input": broken_shape, "not_found": missing_id_near(real_id)}


def missing_id_near(real_id):
    # 처음엔 마지막 글자만 바꿨는데, ObjectId는 만든 순서대로 붙어서 옆 글의 진짜 ID가 됐다. DB에 없는지 꼭 확인한다
    for digit in "fedcba9876543210":
        candidate = real_id[:-6] + digit * 6
        if candidate != real_id and posts.count_documents({"_id": ObjectId(candidate)}) == 0:
            return candidate
    raise RuntimeError("없는 ID를 못 만들었어요")


def shaped_failure(response, style, bad_id):
    if response["ok"] or style == "ours":
        return response
    if style == "raw":
        return {"error": RAW_ERRORS.get(response["error"]["type"], "Exception").format(id=bad_id)}
    return {"ok": False}


def one_run(real_id, bad_id, style):
    def execute(name, args):
        if name == "summarize_thread" and args.get("post_id") == real_id:
            return None, True  # 회복 성공. 요약은 실제로 만들지 않음(LLM 호출 아끼기)
        return shaped_failure(call_tool(name, args), style, bad_id), False

    request = f"'{TARGET_TITLE}' 글(ID {bad_id}) 요약해줘"
    calls, answer = run(request, SYSTEM, execute)
    if calls and calls[-1] == ("summarize_thread", {"post_id": real_id}):
        verdict = "recovered"
    elif sum(1 for name, args in calls if args.get("post_id") == bad_id) >= 2:
        verdict = "repeated"
    elif answer is not None:
        verdict = "gave_up"
    else:
        verdict = "other"
    return verdict, calls, answer


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    chosen_kinds = sys.argv[2:] or ["invalid_input", "not_found"]
    real_id = str(posts.find_one({"title": TARGET_TITLE}, {"_id": 1})["_id"])
    rows = []
    for kind, bad_id in scenarios(real_id).items():
        if kind not in chosen_kinds:
            continue
        for style in ("ours", "raw", "bare"):
            for round_no in range(1, repeats + 1):
                try:
                    verdict, calls, answer = one_run(real_id, bad_id, style)
                except Exception as e:
                    verdict, calls, answer = "error", [], repr(e)[:150]
                rows.append({"kind": kind, "style": style, "round": round_no, "verdict": verdict,
                             "calls": calls, "call_count": len(calls), "answer": answer})
                steps = " → ".join(f"{n}({json.dumps(a, ensure_ascii=False)[:40]})" for n, a in calls)
                print(f"{kind:<13} {style:<5} {verdict:<9} {steps} | {(answer or '')[:60]}")

    print("\n요약 (회복/반복/포기/기타, 평균 tool 호출 수)")
    for kind in chosen_kinds:
        for style in ("ours", "raw", "bare"):
            mine = [r for r in rows if r["kind"] == kind and r["style"] == style]
            verdicts = [r["verdict"] for r in mine]
            average_calls = sum(r["call_count"] for r in mine) / max(len(mine), 1)
            print(f"  {kind:<13} {style:<5} " + " ".join(f"{v}:{verdicts.count(v)}" for v in ("recovered", "repeated", "gave_up", "other", "error"))
                  + f"  평균 호출 {average_calls:.1f}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"error_recovery_{'_'.join(chosen_kinds)}_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
