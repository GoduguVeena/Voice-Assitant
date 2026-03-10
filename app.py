from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from openai import OpenAI
import os

app = Flask(__name__, static_folder=".")
CORS(app)

# SambaNova Cloud API setup (uses OpenAI-compatible SDK)
client = OpenAI(
    base_url="https://api.sambanova.ai/v1",
    api_key=os.environ.get("SAMBANOVA_API_KEY", "f4b12e03-0254-4164-b044-6f113486c421")
)

# SambaNova available models (pick one):
# "Meta-Llama-3.1-8B-Instruct"   <- fast & lightweight
# "Meta-Llama-3.1-70B-Instruct"  <- balanced
# "Meta-Llama-3.1-405B-Instruct" <- most powerful
MODEL = "Meta-Llama-3.1-8B-Instruct"

SYSTEM_PROMPT = """You are a friendly and educational voice assistant specializing in speech technology.
Explain concepts about Text-to-Speech (TTS), Speech-to-Text (STT), and related libraries clearly.
Cover topics like: Web Speech API, Whisper, Bark, pyttsx3, gTTS, Deepgram, SpeechRecognition library,
mel spectrograms, vocoders, neural TTS, acoustic models, etc.
Keep responses conversational and under 100 words unless asked for more detail."""


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            max_tokens=512,
            temperature=0.7,
        )
        reply = response.choices[0].message.content
        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 50)
    print("  Voice Chat Assistant - SambaNova Backend")
    print("=" * 50)
    print(f"  Model : {MODEL}")
    print("  Open  : http://localhost:5000")
    print("  Key   : Set SAMBANOVA_API_KEY env variable")
    print("=" * 50)
    app.run(debug=True, port=5000)