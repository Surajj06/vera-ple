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

"""Checks an OpenAI-compatible model endpoint before a VERA development run.

Standard library only (no openai package needed). Sends synthetic prompts
only, never task files, and stops after --max-requests requests (default 12).

Checks, one line each:
  1. streaming text, and usage in the final chunk (stream_options)
  2. a complete multi-turn tool exchange: the model calls add(17, 25), gets
     the result, calls multiply(42, 3), gets that result and answers exactly
     126 with finish_reason stop; each tool round must be one call with the
     right arguments and finish_reason tool_calls (or stop, which Google's
     endpoint sends and engine.py handles; it is noted). Tool
     results go back with their tool_call_id, and any extra fields on a tool
     call (Gemini's thought signature in extra_content) are sent back as
     received, the way engine.py does
  3. whether tool calls carry thought signatures, and (with
     --strict-signatures) whether the endpoint refuses a history without them
  4. reasoning_effort accepted
  5. image input accepted (skip with --no-image)
  6. error recovery: a request the endpoint must refuse returns a 4xx with a
     JSON error, and the next normal request still works
  7. (with --context) roughly how large a prompt it accepts

  MODEL_BASE_URL=http://localhost:8090/v1 MODEL_API_KEY=... \\
  python3 scripts/probe_endpoint.py --model gemma-4-26b-a4b-it

Google AI Studio's OpenAI-compatible endpoint:
  MODEL_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \\
  MODEL_API_KEY=$GEMINI_API_KEY python3 scripts/probe_endpoint.py --model <model id>

Exit code 0 when streaming and the multi-turn tool exchange both work, 1
otherwise. The key is read from MODEL_API_KEY and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

PNG_1PX = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _tool(name: str, text: str) -> dict[str, Any]:
  return {"type": "function", "function": {
      "name": name, "description": text,
      "parameters": {"type": "object", "properties": {
          "a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}


TOOLS = [_tool("add", "Return a + b."), _tool("multiply", "Return a * b.")]
TASK = ("Use the tools to compute (17 + 25) * 3. First call add with 17 and 25. Then call"
        " multiply with the result of add and 3. Then reply with only the final number.")
EXPECTED = "126"
ANSWER_RE = re.compile(r"^\**\s*126(?:\.0+)?\s*\**\.?$")
# the exchange the probe expects, round by round: one call each, in order
ROUNDS = (("add", {17.0, 25.0}), ("multiply", {42.0, 3.0}))


# Overload and rate limits pass with time; --busy-retries waits this long (seconds).
BUSY_STATUSES = (429, 502, 503, 504)
BUSY_WAITS = (10, 20, 40)


class Limit(Exception):
  """The request limit was reached."""


class HTTPFailure(Exception):
  def __init__(self, status: int, body: str):
    super().__init__(f"HTTP {status}")
    self.status = status
    self.body = body


class Endpoint:
  """A minimal OpenAI-compatible chat client with a request limit."""

  def __init__(self, base_url: str, key: str, model: str, max_requests: int,
               timeout: float = 300, busy_retries: int = 0):
    self.url = base_url.rstrip("/") + "/chat/completions"
    self.key = key
    self.model = model
    self.max_requests = max_requests
    self.timeout = timeout
    self.busy_retries = busy_retries
    self.requests = 0
    self.tokens = {"prompt": 0, "completion": 0}

  def _open(self, body: dict[str, Any]):
    for attempt in range(self.busy_retries + 1):
      try:
        return self._open_once(body)
      except HTTPFailure as exc:
        if exc.status not in BUSY_STATUSES or attempt == self.busy_retries:
          raise
        wait = BUSY_WAITS[min(attempt, len(BUSY_WAITS) - 1)]
        print(f"      busy (HTTP {exc.status}), trying again in {wait}s", flush=True)
        time.sleep(wait)
    raise AssertionError("unreachable")

  def _open_once(self, body: dict[str, Any]):
    if self.requests >= self.max_requests:
      raise Limit(f"request limit of {self.max_requests} reached")
    self.requests += 1
    data = json.dumps({"model": self.model, **body}).encode()
    headers = {"Content-Type": "application/json"}
    if self.key:
      headers["Authorization"] = f"Bearer {self.key}"
    request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
    try:
      return urllib.request.urlopen(request, timeout=self.timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
      text = exc.read().decode("utf-8", "replace")
      raise HTTPFailure(exc.code, text.replace(self.key, "[key]") if self.key else text) from None

  def complete(self, body: dict[str, Any]) -> dict[str, Any]:
    with self._open({**body, "stream": False}) as response:
      reply = json.loads(response.read())
    self._count(reply.get("usage"))
    return reply

  def stream(self, body: dict[str, Any]) -> dict[str, Any]:
    """Streams one completion and assembles text, tool calls, finish and usage.

    Tool calls keep every field the endpoint sent besides index, id, type and
    function (for example extra_content with a thought signature).
    """
    out: dict[str, Any] = {"text": "", "calls": {}, "finish": None, "usage": None, "chunks": 0}
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    with self._open(body) as response:
      for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
          continue
        payload = line[5:].strip()
        if payload == "[DONE]":
          break
        chunk = json.loads(payload)
        out["chunks"] += 1
        if chunk.get("error"):
          raise HTTPFailure(500, json.dumps(chunk["error"]))
        out["usage"] = chunk.get("usage") or out["usage"]
        for choice in chunk.get("choices") or []:
          out["finish"] = choice.get("finish_reason") or out["finish"]
          delta = choice.get("delta") or {}
          out["text"] += delta.get("content") or ""
          for part in delta.get("tool_calls") or []:
            n = part.get("index", len(out["calls"]))
            call = out["calls"].setdefault(n, {"id": "", "name": "", "arguments": "", "extra": {}})
            call["id"] = part.get("id") or call["id"]
            fn = part.get("function") or {}
            call["name"] += fn.get("name") or ""
            call["arguments"] += fn.get("arguments") or ""
            for key, value in part.items():
              if key not in ("index", "id", "type", "function") and value is not None:
                call["extra"][key] = value
    self._count(out["usage"])
    return out

  def _count(self, usage: dict[str, Any] | None) -> None:
    if usage:
      self.tokens["prompt"] += usage.get("prompt_tokens") or 0
      self.tokens["completion"] += usage.get("completion_tokens") or 0


def has_signature(extra: dict[str, Any]) -> bool:
  return "thought_signature" in json.dumps(extra)


def assistant_message(reply: dict[str, Any], keep_extra: bool = True) -> dict[str, Any]:
  calls = []
  for n in sorted(reply["calls"]):
    call = reply["calls"][n]
    item = {"id": call["id"], "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"] or "{}"}}
    if keep_extra:
      item.update(call["extra"])
    calls.append(item)
  return {"role": "assistant", "content": reply["text"] or None, "tool_calls": calls}


def run_tool(name: str, arguments: str) -> str:
  args = json.loads(arguments or "{}")
  a, b = float(args["a"]), float(args["b"])
  value = a + b if name == "add" else a * b if name == "multiply" else None
  if value is None:
    raise ValueError(f"unknown tool {name}")
  return f"{value:g}"


def _numbers(arguments: str) -> set[float] | None:
  try:
    args = json.loads(arguments or "{}")
    return {float(args["a"]), float(args["b"])}
  except (ValueError, KeyError, TypeError):
    return None


def tool_exchange(api: Endpoint, max_tokens: int) -> dict[str, Any]:
  """Runs the add-then-multiply exchange and checks it strictly.

  It passes only when round 1 is exactly one add(17, 25) call, round 2 is
  exactly one multiply(42, 3) call, both tool rounds end with finish_reason
  tool_calls or stop, and the final reply ends with finish_reason stop and is
  exactly the number 126. `problems` lists every way the exchange differed;
  `stop_rounds` counts tool rounds labelled stop. That label is safe: engine.py
  runs the calls a reply holds and only treats a missing finish or "length" as
  a cut-off reply.
  """
  messages: list[dict[str, Any]] = [{"role": "user", "content": TASK}]
  names: list[str] = []
  problems: list[str] = []
  signed, rounds, history, answer, finish = 0, 0, None, "", None
  stop_rounds = 0
  for _ in range(len(ROUNDS) + 2):
    reply = api.stream({"messages": messages, "tools": TOOLS, "tool_choice": "auto",
                        "max_tokens": max_tokens})
    finish = reply["finish"]
    if not reply["calls"]:
      answer = reply["text"].strip()
      break
    rounds += 1
    calls = [reply["calls"][n] for n in sorted(reply["calls"])]
    if rounds <= len(ROUNDS):
      want_name, want_args = ROUNDS[rounds - 1]
      got = [(c["name"], _numbers(c["arguments"])) for c in calls]
      if got != [(want_name, want_args)]:
        problems.append(f"round {rounds}: expected one {want_name}{sorted(want_args)},"
                        f" got {[(n, sorted(a) if a else a) for n, a in got]}")
    if finish == "stop":
      stop_rounds += 1
    elif finish != "tool_calls":
      problems.append(f"round {rounds}: finish_reason {finish!r}, expected 'tool_calls'")
    for call in calls:
      if not call["id"]:
        problems.append(f"round {rounds}: a tool call has no id")
      names.append(call["name"])
      signed += has_signature(call["extra"])
    messages.append(assistant_message(reply))
    for call in calls:
      try:
        result = run_tool(call["name"], call["arguments"])
      except (ValueError, KeyError, TypeError) as exc:
        result = f"error: {exc}"
      messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    history = [dict(m) for m in messages]
  else:
    problems.append("no final answer after the tool rounds")
  if rounds != len(ROUNDS):
    problems.append(f"{rounds} tool round(s), expected {len(ROUNDS)}")
  if answer and not ANSWER_RE.match(answer):
    problems.append(f"final answer {answer[:40]!r}, expected exactly {EXPECTED}")
  if answer and finish != "stop":
    problems.append(f"final finish_reason {finish!r}, expected 'stop'")
  if not answer and not problems:
    problems.append("empty final answer")
  return {"ok": not problems, "problems": problems, "names": names, "rounds": rounds,
          "signed": signed, "answer": answer[:60], "finish": finish, "history": history,
          "stop_rounds": stop_rounds}


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--model", default=os.environ.get("MODEL_NAME", ""))
  parser.add_argument("--max-requests", type=int, default=12)
  parser.add_argument("--max-tokens", type=int, default=1024)
  parser.add_argument("--no-image", action="store_true")
  parser.add_argument("--busy-retries", type=int, default=0,
                      help="wait and retry this often on HTTP 429, 502, 503 or 504; each"
                      " retry counts towards --max-requests")
  parser.add_argument("--strict-signatures", action="store_true",
                      help="also send a history without signatures (one more request)")
  parser.add_argument("--context", action="store_true",
                      help="also probe the context size (sends growing prompts)")
  args = parser.parse_args(argv)
  base = os.environ.get("MODEL_BASE_URL", "")
  if not args.model or not base:
    print("set MODEL_BASE_URL, MODEL_API_KEY and --model (or MODEL_NAME)")
    return 1
  api = Endpoint(base, os.environ.get("MODEL_API_KEY", ""), args.model, args.max_requests,
                 busy_retries=max(0, args.busy_retries))
  results: dict[str, Any] = {}
  statuses: dict[str, int] = {}

  def check(name, fn):
    started = time.time()
    try:
      value = fn()
      results[name] = value
      print(f"OK    {name}: {value} ({time.time() - started:.1f}s)")
    except Limit as exc:
      results[name] = None
      print(f"SKIP  {name}: {exc}")
    except HTTPFailure as exc:
      results[name] = None
      statuses[name] = exc.status
      print(f"FAIL  {name}: HTTP {exc.status}: {exc.body[:200]}")
    except Exception as exc:  # pylint: disable=broad-exception-caught
      results[name] = None
      print(f"FAIL  {name}: {type(exc).__name__}: {str(exc)[:200]}")

  def streaming():
    reply = api.stream({"messages": [{"role": "user", "content": "Reply with the word ready."}],
                        "max_tokens": args.max_tokens})  # reasoning counts as output
    results["usage_reported"] = bool(reply["usage"])
    if not reply["text"].strip():
      raise RuntimeError(f"no text streamed (finish={reply['finish']})")
    return (f"{reply['chunks']} chunks, finish={reply['finish']},"
            f" usage {'reported' if reply['usage'] else 'MISSING'}")

  def tools():
    out = tool_exchange(api, args.max_tokens)
    results["exchange"] = out
    if not out["ok"]:
      raise RuntimeError("; ".join(out["problems"]))
    return (f"{out['rounds']} tool rounds ({', '.join(out['names'])}), answer {out['answer']},"
            f" {out['signed']} call(s) with a thought signature"
            + (f"; {out['stop_rounds']} tool round(s) labelled stop, which VERA accepts"
               if out["stop_rounds"] else ""))

  def signatures():
    out = results.get("exchange") or {}
    if not out.get("signed"):
      return "none sent (nothing to echo)"
    if not args.strict_signatures:
      return "present and echoed back unchanged (add --strict-signatures to test removal)"
    history = [m if m.get("role") != "assistant" else
               {**m, "tool_calls": [{k: v for k, v in c.items() if k in ("id", "type", "function")}
                                    for c in m["tool_calls"]]}
               for m in out["history"]]
    try:
      api.stream({"messages": history, "tools": TOOLS, "max_tokens": args.max_tokens})
    except HTTPFailure as exc:
      return f"required: a history without them is refused (HTTP {exc.status})"
    return "accepted without them too"

  def effort():
    api.complete({"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 64,
                  "reasoning_effort": "high"})
    return "accepted"

  def image():
    api.complete({"max_tokens": 64, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What colour is this pixel? One word."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_1PX}}]}]})
    return "accepted"

  def recovery():
    try:
      api.complete({"messages": [{"role": "tool", "tool_call_id": "call_missing",
                                  "content": "orphan tool result"}], "max_tokens": 0})
      refused = "the bad request was accepted (no error)"
    except HTTPFailure as exc:
      try:
        json.loads(exc.body)
        shape = "a JSON error"
      except ValueError:
        shape = "a non-JSON error"
      refused = f"bad request refused with HTTP {exc.status} and {shape}"
      if exc.status >= 500:
        refused += " (a 5xx makes clients retry a request that cannot work)"
    api.complete({"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 64})
    return refused + "; the next request worked"

  def context_limit():
    size, best = 4_000, 0
    while size <= 512_000:
      try:
        api.complete({"max_tokens": 8, "messages": [
            {"role": "user", "content": "word " * size + "\nReply with ok."}]})
        best = size
        size *= 2
      except HTTPFailure:
        break
    return f"about {best} words accepted"

  check("streaming", streaming)
  check("multi-turn tool exchange", tools)
  check("thought signatures", signatures)
  check("reasoning_effort", effort)
  if not args.no_image:
    check("image input", image)
  check("error recovery", recovery)
  if args.context:
    check("context size", context_limit)
  print(f"\n{api.requests} request(s), {api.tokens['prompt']} prompt and"
        f" {api.tokens['completion']} completion tokens reported")
  print("Suggested development settings:")
  if statuses.get("reasoning_effort") == 400:
    print("  reasoning_effort refused: VERA drops it automatically after one 400")
  elif results.get("reasoning_effort") is None:
    print("  reasoning_effort not tested: that check did not finish")
  if not args.no_image:
    print(f'  VERA_VISION={"on" if results.get("image input") else "off"}')
  if not results.get("usage_reported"):
    print("  usage not reported: VERA charges estimates (cost_estimated_usd in metrics)")
  return 0 if results.get("streaming") and results.get("multi-turn tool exchange") else 1


if __name__ == "__main__":
  sys.exit(main())
