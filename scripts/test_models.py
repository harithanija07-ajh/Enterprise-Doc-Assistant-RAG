"""Tries several Gemini models from your list and reports which ones respond, and how fast."""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("GOOGLE_API_KEY")
BASE = "https://generativelanguage.googleapis.com/v1beta"

CANDIDATES = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.5-flash",
]

for model in CANDIDATES:
    start = time.perf_counter()
    try:
        r = requests.post(
            f"{BASE}/models/{model}:generateContent",
            params={"key": KEY},
            json={"contents": [{"parts": [{"text": "Reply with the single word: ready"}]}]},
            timeout=40,
        )
        secs = time.perf_counter() - start
        if r.ok:
            parts = r.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
            print(f"OK      {model:28} {secs:5.1f}s  -> {text[:40]}")
        else:
            print(f"ERROR   {model:28} {secs:5.1f}s  HTTP {r.status_code}: {r.text[:150].strip()}")
    except requests.exceptions.Timeout:
        print(f"TIMEOUT {model:28} (no answer in 40s)")
    except Exception as e:
        print(f"FAILED  {model:28} {e}")