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

"""Checks against the official kit's contract (kit/README.md, docs/models.md),
for the points raised in the Gemini review of Dec 21, 2026 (VERA v3.2)."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession, Turn, install_model, last_user

import engine
import harness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeMCP:
  """Stands in for engine.MCPServer: one server with one lookup tool."""

  calls: list = []

  def __init__(self, session, spec):
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    self.tools = [{"name": "lookup", "description": "Look up a project record by id.",
                   "inputSchema": {"$schema": "x", "type": "object",
                                   "properties": {"id": {"type": "string"}}}}]

  async def call(self, name, arguments):
    FakeMCP.calls.append((name, arguments))
    return "record R-7: design flow 42.5 L/s"


class McpTests(unittest.IsolatedAsyncioTestCase):
  """kit check runs a task whose answer comes from a tool on the task's MCP
  server; the answer has to reach the final message."""

  def setUp(self):
    self.work = tempfile.mkdtemp(prefix="vera-mcp-")
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    for key in list(os.environ):
      if key.startswith("VERA_"):
        del os.environ[key]
    FakeMCP.calls = []

  def tearDown(self):
    self.env.stop()
    shutil.rmtree(self.work, ignore_errors=True)

  async def test_mcp_tool_is_offered_called_and_its_answer_kept(self):
    def script(messages):
      prompt = last_user(messages)
      if not any(m["role"] == "tool" for m in messages):
        return Turn(calls=[("records__lookup", {"id": "R-7"})])
      if "checking engineer" in prompt:
        # the review asks for a final message that restates the answer
        assert "Only your last message is kept" in prompt
        return Turn(text="Design flow for R-7 is 42.5 L/s (from the records tool).")
      return Turn(text="The design flow is 42.5 L/s.")

    model = install_model(script)
    session = FakeSession("What is the design flow in record R-7? Use the records tool.", self.work)
    session.mcp_servers = [{"name": "records", "url": "http://mcp.invalid"}]
    with mock.patch.object(engine, "MCPServer", FakeMCP):
      answer = await harness.solve(session)
    offered = {t["function"]["name"] for t in model.requests[0]["tools"]}
    self.assertIn("records__lookup", offered)
    self.assertIn("bash", offered)
    self.assertEqual(FakeMCP.calls, [("lookup", {"id": "R-7"})])
    self.assertIn("42.5 L/s", answer)
    schema = next(t for t in model.requests[0]["tools"]
                  if t["function"]["name"] == "records__lookup")["function"]["parameters"]
    self.assertNotIn("$schema", schema)  # Gemini rejects $schema in tool schemas


class PackagingTests(unittest.TestCase):
  """kit/README.md: only /opt/harness survives the build; venvs come from uv."""

  def setUp(self):
    with open(os.path.join(ROOT, "submission.yaml")) as handle:
      self.yaml = handle.read()

  def test_install_uses_uv_venv_under_opt_harness(self):
    self.assertIn("uv venv --python 3.12 /opt/harness/venv", self.yaml)
    self.assertNotIn("python3 -m venv", self.yaml)
    self.assertNotIn("apt-get", self.yaml)
    self.assertRegex(self.yaml, r"serve: /opt/harness/venv/bin/python \{src\}/serve\.py")

  def test_requirements_are_pinned(self):
    with open(os.path.join(ROOT, "requirements.txt")) as handle:
      lines = [l.strip() for l in handle if l.strip() and not l.startswith("#")]
    self.assertTrue(lines)
    for line in lines:
      self.assertRegex(line, r"^[A-Za-z0-9_.-]+==[0-9][\w.]*$")

  def test_serve_side_code_writes_no_local_files(self):
    # the serve container's root is read-only; heavy work runs in the task
    # container through exec
    for name in ("harness.py", "engine.py", "serve.py"):
      with open(os.path.join(ROOT, name)) as handle:
        code = handle.read()
      with self.subTest(name):
        self.assertIsNone(re.search(r"open\([^)]*['\"][wa]b?['\"]", code))
        self.assertNotIn("subprocess", code)

  def test_model_env_comes_only_from_the_evaluator(self):
    self.assertNotRegex(self.yaml, r"MODEL_(BASE_URL|API_KEY|NAME)\s*:")


class PromptTests(unittest.TestCase):

  def test_follow_up_prompts_keep_the_answer_in_the_last_message(self):
    self.assertIn("Only your last message is kept", harness.REVIEW_PROMPT)
    self.assertIn("only your last message is kept", harness.GATE_PROMPT)


if __name__ == "__main__":
  unittest.main()
