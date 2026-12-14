"""실험용 아주 작은 Agent 루프: LLM이 tool을 고르면 실행하고 결과를 돌려준 뒤, 다음 행동을 다시 묻는다."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import types

from rag import client
from tools import list_tools

PAUSE_SECONDS = 4.5


def declarations():
    return [
        types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["inputSchema"])
        for t in list_tools()
    ]


def run(request, system_instruction, execute, max_steps=5):
    """execute(name, args) -> (결과 dict, 멈출지). 돌려주는 값: 호출 기록 목록, 마지막 글 답."""
    contents = [types.Content(role="user", parts=[types.Part(text=request)])]
    calls = []
    for _ in range(max_steps):
        time.sleep(PAUSE_SECONDS)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL"),
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(function_declarations=declarations())],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        function_calls = response.function_calls or []
        if not function_calls:
            return calls, (response.text or "").strip()
        contents.append(response.candidates[0].content)
        parts = []
        for call in function_calls:
            args = dict(call.args or {})
            result, stop = execute(call.name, args)
            calls.append((call.name, args))
            if stop:
                return calls, None
            parts.append(types.Part.from_function_response(name=call.name, response=result))
        contents.append(types.Content(role="user", parts=parts))
    return calls, "(단계 한도 도달)"
