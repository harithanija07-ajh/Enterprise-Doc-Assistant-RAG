"""Checks the API key, lists models your key can use, and makes one raw Gemini call."""
import os
import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("GOOGLE_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
BASE = "https://generativelanguage.googleapis.com/v1beta"

print("Key loaded:", bool(KEY), "| model from .env:", MODEL)

# 1) Which models can this key actually use?
r = requests.get(f"{BASE}/models", params={"key": KEY,
                 "pageSize": 100}, timeout=30)
print("\nList models status:", r.status_code)
if r.ok:
    names = [m["name"].replace("models/", "") for m in r.json().get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    print("Models that support generateContent:")
    for n in names:
        print("  ", n)
else:
    print(r.text[:500])

# 2) One raw generation call (no LangChain, no retries)
r = requests.post(
    f"{BASE}/models/{MODEL}:generateContent",
    params={"key": KEY},
    json={"contents": [
        {"parts": [{"text": "Reply with the single word: ready"}]}]},
    timeout=60,
)
print("\nGenerate status:", r.status_code)
print(r.text[:800])
