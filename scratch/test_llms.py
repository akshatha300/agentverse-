import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config

print("=== TESTING LIVE LLM PROVIDERS ===")

# 1. Test OpenAI
print("\n1. OpenAI (gpt-4o-mini):")
if not config.OPENAI_API_KEY:
    print("   [MISSING] OpenAI API Key missing in .env")
else:
    try:
        from openai import OpenAI
        client_o = OpenAI(api_key=config.OPENAI_API_KEY)
        res_o = client_o.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "user", "content": "Say hello in 3 words"}],
            max_tokens=15
        )
        print(f"   [SUCCESS] OpenAI Response: {res_o.choices[0].message.content.strip()}")
    except Exception as e:
        print(f"   [OPENAI API ERROR]: {e}")

# 2. Test Gemini
print("\n2. Google Gemini (gemini-2.0-flash):")
if not config.GEMINI_API_KEY:
    print("   [MISSING] Gemini API Key missing in .env")
else:
    try:
        from google import genai
        client_g = genai.Client(api_key=config.GEMINI_API_KEY)
        res_g = client_g.models.generate_content(
            model=config.GEMINI_MODEL,
            contents="Say hello in 3 words"
        )
        print(f"   [SUCCESS] Gemini Response: {res_g.text.strip()}")
    except Exception as e:
        print(f"   [GEMINI API ERROR]: {e}")
