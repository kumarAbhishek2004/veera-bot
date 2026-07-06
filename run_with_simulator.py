#!/usr/bin/env python3
"""
run_with_simulator.py — Helper to run bot + judge simulator together.
Sets environment variables from .env and runs both.

Usage:
    python run_with_simulator.py
"""
import os
import subprocess
import time
import sys

# Load .env
env_path = ".env"
env = dict(os.environ)

if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    print(f"[OK] Loaded .env")
else:
    print(f"[WARN] No .env file found. Copy .env.example to .env and set your API key.")
    print(f"       Using environment variables directly.")

# Check API key
api_key = env.get("LLM_API_KEY", "")
if not api_key or api_key == "your_api_key_here":
    print("\n[ERROR] LLM_API_KEY is not set!")
    print("  1. Copy .env.example to .env")
    print("  2. Set LLM_API_KEY=your_actual_key")
    print("  3. Run this script again")
    sys.exit(1)

provider = env.get("LLM_PROVIDER", "gemini")
model = env.get("LLM_MODEL", "")
print(f"[OK] LLM: {provider}/{model or 'default'}")

# Start bot server
print(f"\n[*] Starting bot server on port 8080...")
bot_proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "bot:app", "--host", "0.0.0.0", "--port", "8080"],
    env=env
)

# Wait for bot to be ready
import urllib.request
for attempt in range(20):
    time.sleep(1)
    try:
        urllib.request.urlopen("http://localhost:8080/v1/healthz", timeout=2)
        print(f"[OK] Bot is ready!")
        break
    except Exception:
        print(f"[*] Waiting for bot... ({attempt+1}/20)")
else:
    print("[ERROR] Bot did not start in time!")
    bot_proc.terminate()
    sys.exit(1)

print(f"\n[*] Running judge simulator...\n")

# Run judge simulator
try:
    result = subprocess.run(
        [sys.executable, "judge_simulator.py"],
        env={**env, "BOT_URL": "http://localhost:8080"},
    )
finally:
    print(f"\n[*] Stopping bot server...")
    bot_proc.terminate()
    bot_proc.wait()
    print("[OK] Done.")

sys.exit(result.returncode)
