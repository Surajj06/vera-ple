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

"""A local stand-in for an OpenAI-compatible chat endpoint, for testing
scripts/probe_endpoint.py without a network or a key.

It behaves like a Gemini-style endpoint: tool calls carry a thought signature
in extra_content, and (with require_signatures) a history whose tool calls
lost their signature is refused with HTTP 400.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeEndpoint:
  def __init__(self, require_signatures: bool = True, broken_tools: bool = False,
               errors_as_500: bool = False):
    self.require_signatures = require_signatures
    self.broken_tools = broken_tools
    self.errors_as_500 = errors_as_500
    self.requests: list[dict[str, Any]] = []
    owner = self

    class Handler(BaseHTTPRequestHandler):
      def log_message(self, *args):  # quiet
        pass

      def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        owner.requests.append({"body": body, "auth": self.headers.get("Authorization")})
        status, payload = owner.answer(body)
        if status != 200:
          self._send(status, "application/json", json.dumps(payload).encode())
        elif body.get("stream"):
          chunks = payload["chunks"]
          data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
          self._send(200, "text/event-stream", data.encode())
        else:
          self._send(200, "application/json", json.dumps(payload).encode())

      def _send(self, status, kind, data):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

  @property
  def base_url(self) -> str:
    return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

  def __enter__(self):
    self.thread.start()
    return self

  def __exit__(self, *exc):
    self.server.shutdown()
    self.server.server_close()

  # ------------------------------------------------------------------ logic

  def error(self, message: str):
    return (500 if self.errors_as_500 else 400), {"error": {"message": message, "code": 400}}

  def answer(self, body: dict[str, Any]):
    messages = body.get("messages") or []
    if not messages or (body.get("max_tokens") is not None and body["max_tokens"] < 1):
      return self.error("max_tokens must be at least 1")
    if messages[0].get("role") == "tool":
      return self.error("a tool message must follow an assistant tool call")
    last = messages[-1]
    usage = {"prompt_tokens": 40 * len(messages), "completion_tokens": 12, "total_tokens": 0}
    if body.get("tools") and not self.broken_tools:
      if last.get("role") == "tool":
        assistant = next(m for m in reversed(messages) if m.get("role") == "assistant")
        if self.require_signatures:
          for m in messages:
            for call in m.get("tool_calls") or []:
              if "thought_signature" not in json.dumps(call.get("extra_content") or {}):
                return self.error("Function call is missing a thought_signature")
        name = assistant["tool_calls"][0]["function"]["name"]
        if name == "add":
          return 200, self.tool_call("multiply", {"a": float(last["content"]), "b": 3}, 2, usage)
        return 200, self.text(f"{float(last['content']):g}", usage, body)
      return 200, self.tool_call("add", {"a": 17, "b": 25}, 1, usage)
    return 200, self.text("ready ok", usage, body)

  def tool_call(self, name, args, n, usage):
    call = {"index": 0, "id": f"call_{n}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
            "extra_content": {"google": {"thought_signature": f"sig-{n}"}}}
    return {"chunks": [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]},
                      "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": usage}]}

  def text(self, text, usage, body):
    if not body.get("stream"):
      return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                           "finish_reason": "stop"}], "usage": usage}
    return {"chunks": [
        {"choices": [{"index": 0, "delta": {"content": text[:3]}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": text[3:]}, "finish_reason": "stop"}]},
        {"choices": [], "usage": usage}]}
