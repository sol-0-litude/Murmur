
import json
import urllib.request
import urllib.error
import subprocess
import numpy as np
import soundfile as sf
from kokoro import KPipeline
from pathlib import Path

# ---------------- CONFIGURATION ----------------

API_URL = "http://localhost:1234/v1/chat/completions"
MODELS_URL = "http://localhost:1234/v1/models"

VOICE = "af_heart"
LANGUAGE = "a"

ROOT = Path(__file__).resolve().parent
AUDIO_FILE = ROOT / "reply.wav"

CHARACTER_FILE = ROOT / "character.txt"
character = CHARACTER_FILE.read_text(encoding="utf-8")

# ---------------- INITIALIZATION ----------------

print("Loading Kokoro...")
pipeline = KPipeline(lang_code=LANGUAGE)

print("Connecting to LM Studio...")

try:
    with urllib.request.urlopen(MODELS_URL) as response:
        models = json.loads(response.read())

    MODEL = models["data"][0]["id"]

except Exception as error:
    print("Could not connect to LM Studio:", error)
    raise SystemExit(1)

messages = [
    {
        "role": "system",
        "content": "You are a helpful conversational AI assistant."
    }
]

print(f"Connected to: {MODEL}")
print("Chatbot ready! Type 'exit' to quit.\n")

# ---------------- MAIN CHAT LOOP ----------------

while True:

    user_input = input("You: ").strip()

    if user_input.lower() in ("exit", "quit"):
        print("Goodbye!")
        break

    if not user_input:
        continue

    messages.append({
        "role": "user",
        "content": user_input
    })

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(request) as response:
            result = json.loads(response.read())

        reply = result["choices"][0]["message"]["content"]

    except Exception as error:
        print("LM Studio error:", error)
        messages.pop()
        continue

    print(f"\nAI: {reply}\n")

    messages.append({
        "role": "assistant",
        "content": reply
    })

    # ---------------- TEXT TO SPEECH ----------------

    try:
        audio_chunks = []

        for _, _, audio in pipeline(reply, voice=VOICE):
            audio_chunks.append(audio)

        if audio_chunks:
            audio = np.concatenate(audio_chunks)

            sf.write(AUDIO_FILE, audio, 24000)

            subprocess.run(
                ["mpv", "--no-video", "--really-quiet", str(AUDIO_FILE)],
                check=False
            )

    except Exception as error:
        print("Kokoro speech error:", error)

