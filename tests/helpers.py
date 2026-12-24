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

"""Test doubles: a fake task session that runs commands in a temp folder, and
a scripted model that streams chat-completion chunks. No network, no API key.

If `openai` or `websockets` are not installed (for example on a machine that
only has the standard library), minimal stand-ins are registered so engine.py
and taskbridge.py import. With the real packages installed, those are used.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import sys
import types
from typing import Any, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
  sys.path.insert(0, ROOT)

os.environ.setdefault("MODEL_NAME", "gemini-4-neon")
os.environ.setdefault("MODEL_BASE_URL", "http://model.invalid/v1")
os.environ.setdefault("MODEL_API_KEY", "test-key-do-not-leak-7f3a")


def _install_stubs() -> None:
  try:
    import openai  # noqa: F401  pylint: disable=unused-import,import-outside-toplevel
  except ImportError:
    openai = types.ModuleType("openai")

    class OpenAIError(Exception):
      pass

    class APIError(OpenAIError):
      def __init__(self, message="", *args, **kwargs):
        super().__init__(message)
        self.message = message

    class APIStatusError(APIError):
      def __init__(self, message="", *, status_code=500, **kwargs):
        super().__init__(message)
        self.status_code = status_code

    class AsyncOpenAI:
      def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=None))
        self.responses = types.SimpleNamespace(create=None)

    openai.VERA_STUB = True  # marks the stand-in, so tests build errors for it
    openai.OpenAIError = OpenAIError
    openai.APIError = APIError
    openai.APIStatusError = APIStatusError
    openai.AsyncOpenAI = AsyncOpenAI
    sys.modules["openai"] = openai
  try:
    import websockets.asyncio.server  # noqa: F401  pylint: disable=import-outside-toplevel
  except ImportError:
    ws = types.ModuleType("websockets")
    ws_asyncio = types.ModuleType("websockets.asyncio")
    ws_server = types.ModuleType("websockets.asyncio.server")
    ws_exc = types.ModuleType("websockets.exceptions")

    async def serve(*args, **kwargs):  # pragma: no cover - never served in tests
      raise RuntimeError("websockets is not installed")

    class ConnectionClosed(Exception):
      pass

    ws_server.serve = serve
    ws_exc.ConnectionClosed = ConnectionClosed
    ws.asyncio = ws_asyncio
    ws_asyncio.server = ws_server
    ws.exceptions = ws_exc
    sys.modules.update({
        "websockets": ws,
        "websockets.asyncio": ws_asyncio,
        "websockets.asyncio.server": ws_server,
        "websockets.exceptions": ws_exc,
    })


_install_stubs()

import engine  # noqa: E402  pylint: disable=wrong-import-position
import taskbridge  # noqa: E402  pylint: disable=wrong-import-position


class FakeSession:
  """A task session whose container is a real temp folder on this machine."""

  def __init__(self, instruction: str, workdir: str, time_limit: float | None = None):
    self.instruction = instruction
    self.workdir = workdir
    self.limits = {"exec_timeout_sec": 600}
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.logs: list[str] = []
    self.usages: list[tuple] = []
    self.execs: list[str] = []
    self._deadline = None if time_limit is None else time.monotonic() + time_limit

  def time_left(self) -> float | None:
    if self._deadline is None:
      return None
    return self._deadline - time.monotonic()

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    self.execs.append(command)
    run = subprocess.run(
        ["bash", "-c", command], cwd=self.workdir, capture_output=True,
        timeout=timeout_sec, check=False,
    )
    output = (run.stdout + run.stderr).decode("utf-8", "replace")
    return {"exit_code": run.returncode, "output": output, "truncated": False, "timed_out": False}

  def _path(self, path: str) -> str:
    return path if path.startswith("/") else os.path.join(self.workdir, path)

  async def read_file(self, path: str) -> bytes:
    try:
      with open(self._path(path), "rb") as handle:
        return handle.read()
    except OSError as exc:
      raise taskbridge.TaskError(str(exc)) from exc

  async def write_file(self, path: str, data: Any, append: bool = False) -> int:
    path = self._path(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = data.encode("utf-8") if isinstance(data, str) else data
    with open(path, "ab" if append else "wb") as handle:
      handle.write(raw)
    return os.path.getsize(path)

  async def log(self, text: str) -> None:
    self.logs.append(text)

  async def usage(self, model, input_tokens, output_tokens, cache_read_tokens=0) -> None:
    self.usages.append((model, input_tokens, output_tokens, cache_read_tokens))


def _ns(**kwargs) -> types.SimpleNamespace:
  return types.SimpleNamespace(model_extra=None, **kwargs)


class Turn:
  """One scripted model reply: text, tool calls, and token usage."""

  def __init__(self, text: str = "", calls: list[tuple[str, dict]] | None = None,
               prompt_tokens: int = 1000, completion_tokens: int = 200, cached: int = 0):
    self.text = text
    self.calls = calls or []
    self.prompt_tokens = prompt_tokens
    self.completion_tokens = completion_tokens
    self.cached = cached


class FakeModel:
  """Streams scripted turns; `script(messages) -> Turn` decides each reply."""

  def __init__(self, script: Callable[[list[dict[str, Any]]], Turn]):
    self.script = script
    self.requests: list[dict[str, Any]] = []

  async def create(self, **kwargs):
    self.requests.append(json.loads(json.dumps(kwargs, default=str)))
    turn = self.script(kwargs["messages"])
    chunks = []
    if turn.text:
      chunks.append(_ns(usage=None, choices=[_ns(
          delta=_ns(content=turn.text, tool_calls=None), finish_reason=None)]))
    for n, (name, args) in enumerate(turn.calls):
      call = _ns(index=n, id=f"call_{len(self.requests)}_{n}",
                 function=_ns(name=name, arguments=json.dumps(args)))
      chunks.append(_ns(usage=None, choices=[_ns(
          delta=_ns(content=None, tool_calls=[call]), finish_reason=None)]))
    usage = _ns(prompt_tokens=turn.prompt_tokens, completion_tokens=turn.completion_tokens,
                prompt_tokens_details=_ns(cached_tokens=turn.cached))
    chunks.append(_ns(usage=None, choices=[_ns(
        delta=_ns(content=None, tool_calls=None),
        finish_reason="tool_calls" if turn.calls else "stop")]))
    chunks.append(_ns(usage=usage, choices=[]))

    async def stream():
      for chunk in chunks:
        yield chunk

    return stream()


def install_model(script: Callable[[list[dict[str, Any]]], Turn]) -> FakeModel:
  """Points engine.client at a scripted model and returns it."""
  model = FakeModel(script)
  engine.client = types.SimpleNamespace(
      chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=model.create)),
      responses=types.SimpleNamespace(create=None),
  )
  return model


def last_user(messages: list[dict[str, Any]]) -> str:
  for message in reversed(messages):
    if message.get("role") == "user":
      content = message.get("content")
      return content if isinstance(content, str) else json.dumps(content)
  return ""


def _http_library():
  """The HTTP package the installed openai SDK builds its errors from."""
  try:
    import httpx2 as http  # pylint: disable=import-outside-toplevel  # openai 3.26
  except ImportError:
    import httpx as http  # pylint: disable=import-outside-toplevel  # older SDKs
  return http


def connection_error(message: str) -> Exception:
  """Builds an openai.APIError without a status, for the real SDK or the stand-in."""
  import openai  # pylint: disable=import-outside-toplevel
  if getattr(openai, "VERA_STUB", False):
    return openai.APIError(message)
  request = _http_library().Request("POST", "http://model.invalid/v1")
  return openai.APIError(message, request, body=None)


def status_error(status: int, message: str) -> Exception:
  """Builds an openai.APIStatusError for the real SDK or the stand-in."""
  import openai  # pylint: disable=import-outside-toplevel
  if getattr(openai, "VERA_STUB", False):
    # the stand-in takes the status code directly, whether or not httpx is
    # installed (httpx alone does not make the stand-in the real SDK)
    return openai.APIStatusError(message, status_code=status)
  http = _http_library()
  response = http.Response(status, request=http.Request("POST", "http://model.invalid/v1"))
  return openai.APIStatusError(message, response=response, body=None)
