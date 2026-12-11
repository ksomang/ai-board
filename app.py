import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from google import genai

load_dotenv()

app = Flask(__name__)
client = genai.Client()


@app.route("/")
def home():
    return "안녕하세요! AI 게시판 서버가 살아 있어요 🌱"


@app.route("/api/ai/hello")
def ai_hello():
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents="게시판에 처음 온 사용자에게 건넬 짧은 환영 인사를 한 문장으로 해줘.",
    )
    return jsonify({
        "answer": response.text,
        "total_tokens": response.usage_metadata.total_token_count,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
