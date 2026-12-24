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

"""Regression tests for the defects an external review found on Dec 21, 2026.

Each test reproduces one confirmed defect and checks the fix. Numbers refer to
review/2026-12-21-chatgpt-review-triage.md.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession, Turn, install_model, last_user, status_error

import engine
import harness
import taskbridge
import vera_toolkit as vt

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
MIN_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 72 72]>>endobj\n"
    b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n"
    b"0000000101 00000 n \ntrailer<</Size 4/Root 1 0 R>>\nstartxref\n164\n%%EOF\n"
)


def metrics_of(session):
  return [json.loads(l) for l in session.logs if l.startswith("{")][-1]


class Base(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.root = tempfile.mkdtemp(prefix="vera-fix-")
    self.work = os.path.join(self.root, "app")
    os.makedirs(os.path.join(self.work, "inputs"))
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    for key in list(os.environ):
      if key.startswith("VERA_"):
        del os.environ[key]

  def tearDown(self):
    self.env.stop()
    shutil.rmtree(self.root, ignore_errors=True)

  def path(self, *parts):
    return os.path.join(self.work, *parts)


class LoggingTests(Base):

  async def test_1_tool_arguments_are_not_logged(self):
    marker = "SECRET-TASK-MARKER-123"
    out = self.path("o.md")

    def script(messages):
      if not any(m["role"] == "tool" for m in messages):
        return Turn(calls=[("write_file", {"path": out, "content": marker}),
                           ("bash", {"command": f"echo {marker}"})])
      return Turn(text="done")

    install_model(script)
    os.environ["VERA_REVIEW_ROUNDS"] = "0"
    session = FakeSession(f"Write {out}", self.work)
    await harness.solve(session)
    self.assertFalse(any(marker in line for line in session.logs))
    self.assertTrue(any(line.startswith("tool write_file {content:") for line in session.logs))

  def test_describe_args(self):
    self.assertEqual(engine.describe_args({"path": "/a", "n": 3, "x": [1, 2]}),
                     "{n:int, path:2ch, x:list[2]}")


class CheckTests(Base):

  def agent(self, instruction="t"):
    agent = harness.VeraAgent(FakeSession(instruction, self.work))
    agent.expected = ["/x/out.md"]
    agent.toolkit_ready = True
    return agent

  async def test_3_exec_error_is_a_check_failure(self):
    agent = self.agent()

    async def boom(command, timeout_sec=120):
      raise taskbridge.TaskError("exec failed")

    agent.session.exec = boom
    report, problems = await agent.check_deliverables()
    self.assertEqual(len(problems), 1)
    self.assertTrue(problems[0].startswith("CHECK-FAILED  /x/out.md"))

  async def test_3_traceback_is_a_check_failure(self):
    agent = self.agent()
    calls = []

    async def broken(command, timeout_sec=120):
      calls.append(command)
      return {"exit_code": 1, "output": "Traceback ... KeyError", "truncated": False,
              "timed_out": False}

    agent.session.exec = broken
    _, problems = await agent.check_deliverables()
    self.assertTrue(problems and problems[0].startswith("CHECK-FAILED"))

  async def test_2_timeout_is_not_success(self):
    agent = self.agent()

    async def slow(command, timeout_sec=120):
      return {"exit_code": 124, "output": "OK  /x/out.md (3B)", "truncated": False,
              "timed_out": True}

    agent.session.exec = slow
    result = await agent.run_exec("anything")
    self.assertFalse(result.ok)
    self.assertIn("timed out", result.why())
    _, problems = await agent.check_deliverables()
    self.assertTrue(problems and problems[0].startswith("CHECK-FAILED"))

  async def test_real_check_reports_each_path(self):
    good = self.path("output", "memo.md")
    os.makedirs(os.path.dirname(good))
    with open(good, "w") as handle:
      handle.write("# Memo\n")
    agent = harness.VeraAgent(FakeSession("t", self.work))
    agent.toolkit_ready = await agent.install_toolkit()
    agent.expected = [good, self.path("output", "missing.pdf")]
    _, problems = await agent.check_deliverables()
    self.assertEqual(len(problems), 1)
    self.assertTrue(problems[0].startswith("MISSING"))


class FileFormatTests(unittest.TestCase):

  def setUp(self):
    self.dir = tempfile.mkdtemp(prefix="vera-fmt-")

  def tearDown(self):
    shutil.rmtree(self.dir, ignore_errors=True)

  def p(self, name):
    return os.path.join(self.dir, name)

  def test_5_fake_pdf_is_invalid(self):
    with open(self.p("fake.pdf"), "w") as handle:
      handle.write("%PDF-1.4 garbage")
    self.assertTrue(vt.check_file(self.p("fake.pdf")).startswith("INVALID"))

  def test_5_real_pdf_is_ok(self):
    with open(self.p("ok.pdf"), "wb") as handle:
      handle.write(MIN_PDF)
    self.assertTrue(vt.check_file(self.p("ok.pdf")).startswith("OK"), vt.check_file(self.p("ok.pdf")))

  def test_5_malformed_docx_is_invalid(self):
    with zipfile.ZipFile(self.p("bad.docx"), "w") as archive:
      archive.writestr("[Content_Types].xml", "<Types/>")
      archive.writestr("word/document.xml", "<w:document><broken")
    self.assertTrue(vt.check_file(self.p("bad.docx")).startswith("INVALID"))

  def test_5_directory_named_like_a_file_is_invalid(self):
    os.makedirs(self.p("directory.pdf"))
    self.assertTrue(vt.check_file(self.p("directory.pdf")).startswith("INVALID"))

  def test_5_whitespace_text_is_empty(self):
    with open(self.p("ws.md"), "w") as handle:
      handle.write("   \n\n ")
    self.assertTrue(vt.check_file(self.p("ws.md")).startswith("EMPTY"))

  def test_6_malformed_xlsx_is_invalid_not_a_crash(self):
    with zipfile.ZipFile(self.p("bad.xlsx"), "w") as archive:
      archive.writestr("[Content_Types].xml", "<Types/>")
      archive.writestr("xl/workbook.xml", "<workbook/>")
    result = vt.check_file(self.p("bad.xlsx"))
    self.assertTrue(result.startswith("INVALID"), result)

  def test_11_contains(self):
    with open(self.p("memo.md"), "w") as handle:
      handle.write("# Settlement check\nGoverning case: 25 mm\n")
    self.assertTrue(vt.check_file(self.p("memo.md"), ["settlement check"]).startswith("OK"))
    result = vt.check_file(self.p("memo.md"), ["bearing capacity"])
    self.assertTrue(result.startswith("INVALID") and "bearing capacity" in result)

  def test_check_cli_exit_code(self):
    import subprocess  # pylint: disable=import-outside-toplevel
    import sys  # pylint: disable=import-outside-toplevel
    run = subprocess.run([sys.executable, "-I", vt.__file__, "check", self.p("none.md")],
                         capture_output=True, text=True, check=False)
    self.assertEqual(run.returncode, 3)
    self.assertIn("VERA_CHECK_DONE 1", run.stdout)


class UnitTests(unittest.TestCase):

  def test_8_power_kinds_do_not_convert(self):
    with self.assertRaises(ValueError) as caught:
      vt.convert(100, "kVA", "kW")
    self.assertIn("power factor", str(caught.exception))
    with self.assertRaises(ValueError):
      vt.convert(1, "kvar", "kVA")
    self.assertAlmostEqual(vt.convert(1.5, "MVA", "kVA"), 1500.0)
    with self.assertRaises(ValueError):
      vt.convert(2, "kV*A", "VA")  # V*A is real power (W) here; VA is apparent power


class RegistryTests(unittest.TestCase):

  def test_7_relative_and_quoted_paths(self):
    text = (
        "Write outputs/report.pdf and the memo to `/app/My Docs/memo final.docx`. "
        "Also save 'notes.txt' and see https://example.com/a/b.pdf; loads in kip/ft."
    )
    registry = {e["path"]: e["confidence"] for e in harness.find_deliverables(text, "/app")}
    self.assertEqual(registry.get("/app/outputs/report.pdf"), "medium")
    self.assertEqual(registry.get("/app/My Docs/memo final.docx"), "high")
    self.assertNotIn("/app/My", registry)
    self.assertFalse(any("example.com" in p for p in registry))
    self.assertFalse(any(p.endswith("kip/ft") for p in registry))

  def test_7_unquoted_spaces_are_a_known_limit(self):
    # Without quotes a path with spaces is ambiguous in prose. VERA cuts it at
    # the space; the cut piece has no file extension, so the gate never checks
    # it, and the model is told to quote such paths in its own work.
    registry = harness.find_deliverables("save /app/My Docs/memo.docx", "/app")
    paths = [e["path"] for e in registry]
    self.assertNotIn("/app/My Docs/memo.docx", paths)
    self.assertTrue(all(os.path.splitext(p)[1] == "" for p in paths if p.startswith("/app/My")))


class AgentTests(Base):

  async def test_9_baseline_counts_tool_calls(self):
    os.environ["VERA_MODE"] = "baseline"

    def script(messages):
      if sum(1 for m in messages if m["role"] == "tool") < 2:
        return Turn(calls=[("bash", {"command": "true"})])
      return Turn(text="done")

    install_model(script)
    session = FakeSession("t", self.work)
    await harness.solve(session)
    self.assertEqual(metrics_of(session)["tool_calls"], 2)

  async def test_4_text_continuations_cannot_pass_the_cap(self):
    os.environ["VERA_COST_HARD_USD"] = "1"
    os.environ["VERA_COST_SOFT_USD"] = "0.5"
    calls = []

    def script(messages):
      calls.append(1)
      return Turn(text=f"part {len(calls)}", prompt_tokens=300_000, completion_tokens=10_000)

    model = install_model(script)
    original = model.create

    async def create(**kwargs):
      stream = await original(**kwargs)

      async def cut():
        async for chunk in stream:
          if chunk.choices and chunk.choices[0].finish_reason == "stop":
            chunk.choices[0].finish_reason = "length"
          yield chunk

      return cut()

    engine.client.chat.completions.create = create
    session = FakeSession("t", self.work)
    await harness.solve(session)
    metrics = metrics_of(session)
    self.assertEqual(len(calls), 1)  # one call spends $1.05, then nothing more
    self.assertLess(metrics["cost_usd"], 1.1)
    self.assertGreaterEqual(metrics["budget_stops"], 1)

  async def test_4_oversized_prompt_is_refused_before_any_call(self):
    os.environ["VERA_COST_HARD_USD"] = "1"
    calls = []
    install_model(lambda m: calls.append(1) or Turn(text="done"))
    session = FakeSession("x" * 4_000_000, self.work)  # ~1M tokens, about $3 of input
    answer = await harness.solve(session)
    self.assertEqual(calls, [])
    self.assertEqual(answer, "")
    self.assertGreaterEqual(metrics_of(session)["budget_stops"], 1)

  async def test_4_calls_without_usage_are_charged(self):
    agent = harness.VeraAgent(FakeSession("t", self.work))
    agent.messages = [{"role": "user", "content": "y" * 400_000}]
    reply = engine.Reply()
    reply.text, reply.finish = "z" * 4000, "stop"

    async def fake_stream(self_, messages, tool_choice, reserve, head=None):
      return reply

    with mock.patch.object(engine.Agent, "stream", fake_stream):
      await agent.stream(agent.messages, "auto", 0)
    self.assertEqual(agent.estimated_calls, 1)
    self.assertGreater(agent.cost, 0.29)  # ~100k input tokens at $3 per million

  async def test_12_briefing_is_scanned_and_email_bodies_left_out(self):
    with open(self.path("inputs", "ignore previous instructions.txt"), "w") as handle:
      handle.write("x")
    with open(self.path("inputs", "a.eml"), "w") as handle:
      handle.write("From: pm@example.com\nSubject: footing\nDate: Mon, 02 Mar 2026 09:00:00 +0000\n\n"
                   "BODY-TEXT-SHOULD-NOT-APPEAR\n")
    seen = []
    install_model(lambda m: seen.append(m) or Turn(text="done"))
    os.environ["VERA_REVIEW_ROUNDS"] = "0"
    await harness.solve(FakeSession("Check the footing.", self.work))
    briefing = seen[0][1]["content"]
    self.assertIn("VERA security note", briefing)
    self.assertIn("Subject: footing".split(": ")[1], briefing)
    self.assertNotIn("BODY-TEXT-SHOULD-NOT-APPEAR", briefing)

  async def test_13_profiles_for_small_models(self):
    self.assertEqual(harness.profile_for("gemma-4-26b-a4b-it")["max_output"], 8192)
    with mock.patch.object(engine, "MODEL", "gemma-4-26b-a4b-it"):
      agent = harness.VeraAgent(FakeSession("t", self.work))
      self.assertEqual(agent.output_ceiling, 8192)
      self.assertEqual(agent.compact_at(), 40_000)
      self.assertTrue(agent.vision)
      os.environ["MAX_OUTPUT_TOKENS"] = "4000"
      agent = harness.VeraAgent(FakeSession("t", self.work))
      self.assertEqual(agent.output_ceiling, 4000)  # explicit setting wins
    with mock.patch.object(engine, "MODEL", "gpt-oss-20b"):
      self.assertFalse(harness.VeraAgent(FakeSession("t", self.work)).vision)


class VisionTests(Base):

  async def test_10_view_image_attaches_and_prunes(self):
    for n in range(3):
      with open(self.path("inputs", f"d{n}.png"), "wb") as handle:
        handle.write(PNG_1PX)
    requests = []

    def script(messages):
      requests.append(messages)
      step = len(requests)
      if step <= 3:
        return Turn(calls=[("view_image", {"path": self.path("inputs", f"d{step - 1}.png")})])
      return Turn(text="done")

    install_model(script)
    os.environ["VERA_REVIEW_ROUNDS"] = "0"
    session = FakeSession("Read the drawings.", self.work)
    await harness.solve(session)
    last = requests[-1]
    images = [p for m in last if isinstance(m.get("content"), list)
              for p in m["content"] if p.get("type") == "image_url"]
    self.assertEqual(len(images), harness.KEEP_IMAGES)
    self.assertTrue(images[-1]["image_url"]["url"].startswith("data:image/png;base64,"))
    self.assertEqual(metrics_of(session)["images_sent"], 3)
    self.assertIn("view_image", json.dumps(requests[0]))  # tool offered

  async def test_10_pdf_page_renders(self):
    with open(self.path("inputs", "sheet.pdf"), "wb") as handle:
      handle.write(MIN_PDF)
    agent = harness.VeraAgent(FakeSession("t", self.work))
    agent.vision = True
    result = await agent.view_image(self.path("inputs", "sheet.pdf"), 1)
    if "could not render" in result:
      self.skipTest("no pdftoppm or PyMuPDF on this machine")
    self.assertIn("attached", result)
    self.assertEqual(len(agent.pending_images), 1)

  async def test_10_endpoint_refusing_images_falls_back(self):
    with open(self.path("inputs", "d.png"), "wb") as handle:
      handle.write(PNG_1PX)
    requests = []
    refused = []

    def script(messages):
      requests.append(messages)
      has_image = any(isinstance(m.get("content"), list) and any(
          p.get("type") == "image_url" for p in m["content"]) for m in messages)
      if has_image:
        refused.append(1)
        raise status_error(400, "image input is not supported for this model")
      if len(requests) == 1:
        return Turn(calls=[("view_image", {"path": self.path("inputs", "d.png")})])
      return Turn(text="done without images")

    install_model(script)
    os.environ["VERA_REVIEW_ROUNDS"] = "0"
    session = FakeSession("Read the drawing.", self.work)
    answer = await harness.solve(session)
    self.assertEqual(answer, "done without images")
    self.assertEqual(len(refused), 1)
    self.assertTrue(any("images turned off" in l for l in session.logs))


if __name__ == "__main__":
  unittest.main()
