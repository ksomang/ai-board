import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

response = client.models.generate_content(
    model=os.getenv("GEMINI_MODEL"),
    contents="게시판에 AI 도우미가 있으면 좋은 점을 한 문장으로 말해줘.",
)

print("AI의 답:", response.text)
print("보낸 토큰:", response.usage_metadata.prompt_token_count)
print("받은 토큰:", response.usage_metadata.candidates_token_count)
print("총 토큰:", response.usage_metadata.total_token_count)
