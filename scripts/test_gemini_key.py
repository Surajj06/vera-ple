# Copyright 2026 The VERA authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Asks for a Gemini API key without showing it, then runs probe_endpoint.py.

  python scripts/test_gemini_key.py

The key stays in this process: it is not printed, saved or left in the shell.
Only the probe's made-up prompts are sent, never competition data. Standard
library only, so it runs on Windows, macOS and Linux.
"""

from __future__ import annotations

import getpass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_endpoint  # noqa: E402  pylint: disable=wrong-import-position

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# Both are on the free tier and in the competition; the second is the backup
# when the first is overloaded.
MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash")
BUSY_RETRIES = 3


def clean(raw: str) -> str:
  """The key without spaces, quotes or control characters a paste can add."""
  return "".join(c for c in raw if c.isprintable()).strip().strip("'\"").strip()


def pick_model(key: str) -> tuple[str, str]:
  """The first model that answers, or ("", why not) in plain words."""
  why = ""
  for model in MODELS:
    print(f"\nAsking {model} for a short reply...", flush=True)
    api = probe_endpoint.Endpoint(os.environ["MODEL_BASE_URL"], key, model, 10,
                                  busy_retries=BUSY_RETRIES)
    try:
      api.complete({"messages": [{"role": "user", "content": "Reply with the word ready."}],
                    "max_tokens": 4096})
      print(f"{model} answered. Your key works.")
      return model, ""
    except probe_endpoint.HTTPFailure as exc:
      if exc.status in (400, 401, 403):
        return "", (f"Google did not accept this request (HTTP {exc.status}): {exc.body[:300]}\n"
                    "A new key can take a minute to start working.")
      why = f"{model} did not answer (HTTP {exc.status}): {exc.body[:300]}"
    except OSError as exc:
      why = f"Could not reach Google: {type(exc).__name__}. Check your internet connection."
    print(why)
  return "", why


def run_test(key: str) -> int:
  model, why = pick_model(key)
  if not model:
    print(f"\n{why}\n\nKEY TEST FAILED")
    return 1
  print("\nChecking what the harness needs (this can take a few minutes)...")
  code = probe_endpoint.main(["--model", model, "--max-tokens", "4096",
                              "--max-requests", "40", "--busy-retries", str(BUSY_RETRIES)])
  print(f"\nKEY TEST PASSED with {model}" if code == 0 else
        "\nKEY WORKS, but some checks failed (see the FAIL lines above)")
  return code


def main() -> int:
  print("Paste your NEW Gemini key here, then press Enter (right-click pastes).")
  print("Nothing will appear while you paste. That is normal.")
  key = clean(getpass.getpass("Gemini key: "))
  if not key:
    print("No key received. Run the command again and right-click to paste.")
    return 1
  if key.startswith("KGAT_"):
    print("That is a Kaggle token. Create a Gemini key at https://aistudio.google.com/apikey")
    return 1
  os.environ["MODEL_API_KEY"] = key
  os.environ.setdefault("MODEL_BASE_URL", BASE_URL)
  while True:
    code = run_test(key)
    if code == 0:
      return 0
    if input("Press Enter to try again with the same key, or type q to stop: ").strip():
      return code


if __name__ == "__main__":
  try:
    sys.exit(main())
  except KeyboardInterrupt:
    print("\nStopped. Run the same command to start again.")
    sys.exit(130)
