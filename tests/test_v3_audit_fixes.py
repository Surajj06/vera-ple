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

"""Regression tests for the defects found in the second review (VERA v2 audit,
Dec 21, 2026). Test names carry the audit item number; see
docs/2026-12-21-changelog.md.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
import zlib
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession, Turn, install_model, status_error

import engine
import harness
import taskbridge
import vera_toolkit as vt
from fake_endpoint import FakeEndpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import probe_endpoint  # noqa: E402  pylint: disable=wrong-import-position


def metrics_of(session):
  return [json.loads(l) for l in session.logs if l.startswith("{")][-1]


def png_bytes(width=2, height=2) -> bytes:
  def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(
        ">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
  raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
  return (vt.PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
          + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def pptx_bytes(slides: int = 1) -> bytes:
  p = "http://schemas.openxmlformats.org/presentationml/2006/main"
  r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  ids = "".join(f'<p:sldId id="{256 + n}" r:id="rId{n + 1}"/>' for n in range(slides))
  rels = "".join(
      f'<Relationship Id="rId{n + 1}" Type="{r}/slide" Target="slides/slide{n + 1}.xml"/>'
      for n in range(slides))
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as z:
    z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
    z.writestr("ppt/presentation.xml",
               f'<p:presentation xmlns:p="{p}" xmlns:r="{r}"><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>')
    z.writestr("ppt/_rels/presentation.xml.rels",
               f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')
    for n in range(slides):
      z.writestr(f"ppt/slides/slide{n + 1}.xml", f'<p:sld xmlns:p="{p}"/>')
  return buf.getvalue()


DXF_OK = "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\n0\n10\n0.0\n20\n0.0\n11\n1.0\n21\n1.0\n0\nENDSEC\n0\nEOF\n"
STEP_OK = ("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP214'));\nENDSEC;\nDATA;\n"
           "#1=CARTESIAN_POINT('',(0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n")


class Base(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.root = tempfile.mkdtemp(prefix="vera-v3-")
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

  def write(self, name, data):
    full = self.path(name)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "wb" if isinstance(data, bytes) else "w") as handle:
      handle.write(data)
    return full

  def agent(self, instruction="t", toolkit=False):
    session = FakeSession(instruction, self.work)
    agent = harness.VeraAgent(session)
    agent.toolkit_ready = toolkit
    if toolkit:
      os.makedirs("/tmp/vera", exist_ok=True)
      shutil.copy(harness.TOOLKIT_LOCAL, harness.TOOLKIT_REMOTE)
    return agent, session


# ------------------------------------------------------------------ P0 ---


class BudgetTests(Base):

  def test_1_estimate_never_assumes_a_cache_hit(self):
    agent, _ = self.agent()
    agent.price = harness.PRICES["gemini-4-neon"]
    agent.prompt_tokens = 200_000  # the same prompt was sent before
    messages = [{"role": "user", "content": "x" * 800_000}]  # ~200k tokens
    self.assertGreater(agent.estimate_call_cost(messages, 0), 0.59)

  def test_1_estimate_counts_tool_definitions(self):
    agent, _ = self.agent()
    agent.price = harness.PRICES["gemini-4-neon"]
    messages = [{"role": "user", "content": "hi"}]
    without = agent.estimate_call_cost(messages, 0)
    agent.tools = agent.tools + [{"type": "function", "function": {
        "name": "big", "description": "d" * 40_000, "parameters": {}}}]
    self.assertGreater(agent.estimate_call_cost(messages, 0) - without, 0.025)

  async def test_2_failed_streams_are_charged_and_kept_apart(self):
    agent, _ = self.agent()
    agent.price = harness.PRICES["gemini-4-neon"]
    agent.messages = [{"role": "user", "content": "z" * 400_000}]  # ~100k tokens

    async def broken(**kwargs):
      async def gen():
        yield types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
            delta=types.SimpleNamespace(content="y" * 40_000, tool_calls=None, model_extra=None),
            finish_reason=None)])
        raise helpers.connection_error("connection dropped")
      return gen()

    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=broken)), responses=None)
    with self.assertRaises(engine.openai.OpenAIError):
      await agent.stream(agent.messages, "auto", 0)
    self.assertEqual(agent.failed_requests, 1)
    self.assertEqual(agent.cost_reported, 0)
    # ~100k prompt tokens at $3 plus ~10k streamed output tokens at $15
    self.assertGreater(agent.cost_estimated, 0.44)
    self.assertAlmostEqual(agent.cost, agent.cost_estimated)

  async def test_2_retries_are_each_charged(self):
    os.environ["VERA_COST_HARD_USD"] = "100"
    calls = []

    async def failing(**kwargs):
      calls.append(1)
      raise status_error(503, "overloaded")

    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=failing)), responses=None)
    session = FakeSession("x" * 40_000, self.work)
    # the reference engine raises once its retries are used up
    with mock.patch.object(engine, "RETRY_WAITS", (0, 0)), \
        self.assertRaises(engine.openai.APIStatusError):
      await harness.solve(session)
    metrics = metrics_of(session)
    self.assertEqual(metrics["failed_requests"], len(calls))
    self.assertGreater(metrics["cost_estimated_usd"], 0)
    self.assertEqual(metrics["cost_reported_usd"], 0)

  async def test_request_limit_stops_the_run(self):
    os.environ["VERA_MAX_CALLS"] = "3"
    calls = []

    def script(messages):
      calls.append(1)
      return Turn(calls=[("bash", {"command": "true"})])

    install_model(script)
    session = FakeSession("t", self.work)
    await harness.solve(session)
    self.assertLessEqual(len(calls), 4)  # 3 work requests and the final summary
    self.assertGreaterEqual(metrics_of(session)["budget_stops"], 1)


class StartCheckTests(Base):

  async def test_3_failed_start_check_fails_closed(self):
    agent, session = self.agent(f"Write the report to {self.work}/out/report.pdf")

    async def fail(command, timeout_sec=120):
      raise taskbridge.TaskError("container busy")

    session.exec = fail
    await agent.find_expected()
    self.assertIn(f"{self.work}/out/report.pdf", agent.expected)
    self.assertTrue(agent.start_check_failed)
    session.exec = FakeSession.exec.__get__(session)
    _, problems = await agent.check_deliverables()
    self.assertTrue(any(p.startswith("MISSING") for p in problems))

  async def test_3_incomplete_start_output_fails_closed(self):
    agent, session = self.agent(f"Make {self.work}/out/a.pdf and {self.work}/out/b.xlsx")

    async def partial(command, timeout_sec=120):
      return {"exit_code": 0, "output": f"MISSING - {self.work}/out/a.pdf\n",
              "truncated": True, "timed_out": False}

    session.exec = partial
    await agent.find_expected()
    self.assertEqual(sorted(agent.expected),
                     [f"{self.work}/out/a.pdf", f"{self.work}/out/b.xlsx"])


class ReportTests(Base):

  def result(self, output, exit_code=3, truncated=False, timed_out=False):
    return harness.ExecResult(exit_code == 0, output, exit_code, timed_out, truncated)

  def report(self, *items, done=None):
    lines = [json.dumps(i) for i in items]
    if done is not None:
      lines.append(json.dumps({"done": done}))
    return "\n".join(lines)

  def test_4_report_must_be_complete_and_untruncated(self):
    a = {"path": "/a.pdf", "status": "OK", "detail": "", "md5": None}
    b = {"path": "/b.pdf", "status": "OK", "detail": "", "md5": None}
    paths = ["/a.pdf", "/b.pdf"]
    good = self.report(a, b, done=2)
    self.assertEqual(harness.parse_check_report(self.result(good, 0), paths)[1], "")
    cases = {
        "truncated": self.result(good, 0, truncated=True),
        "timed out": self.result(good, None, timed_out=True),
        "exit 137": self.result(good, 137),
        "exit 1": self.result(good, 1),
        "no count": self.result(self.report(a, b), 0),
        "wrong count": self.result(self.report(a, b, done=3), 0),
        "path left out": self.result(self.report(a, done=2), 0),
        "path twice": self.result(self.report(a, a, done=2), 0),
        "unknown path": self.result(self.report(a, {**b, "path": "/c.pdf"}, done=2), 0),
        "not JSON": self.result(good + "\nOK  /a.pdf", 0),
        "bad status": self.result(self.report(a, {**b, "status": "FINE"}, done=2), 0),
    }
    for name, result in cases.items():
      with self.subTest(name):
        found, problem = harness.parse_check_report(result, paths)
        self.assertTrue(problem)
        self.assertEqual(found, {})

  async def test_4_untrusted_report_falls_back_and_never_passes_unvalidated(self):
    agent, session = self.agent(toolkit=True)
    target = self.write("outputs/report.pdf", b"not a pdf")
    agent.expected = [target]

    async def lying(command, timeout_sec=120):
      if "check --json" in command:
        return {"exit_code": 0, "output": json.dumps({"path": target, "status": "OK"})
                + '\n{"done": 1}', "truncated": True, "timed_out": False}
      return await FakeSession.exec(session, command, timeout_sec)

    session.exec = lying
    _, problems = await agent.check_deliverables()
    self.assertEqual(len(problems), 1)
    self.assertTrue(problems[0].startswith("CHECK-FAILED"))

  async def test_5_similar_names_are_matched_exactly(self):
    agent, _ = self.agent(toolkit=True)
    spaced = self.write("outputs/x y.pdf", b"junk")
    agent.expected = [spaced, self.path("outputs", "x")]
    report, problems = await agent.check_deliverables()
    self.assertIn(f"MISSING  {self.path('outputs', 'x')}", report)
    self.assertTrue(any(p.startswith(f"INVALID  {spaced}") for p in problems))
    self.assertEqual(len(problems), 2)

  async def test_6_template_compare_failure_is_a_problem(self):
    agent, session = self.agent()
    template = self.write("outputs/calc.md", "TEMPLATE\n")
    agent.templates = {template: hashlib.md5(b"TEMPLATE\n").hexdigest()}

    async def no_md5(command, timeout_sec=120):
      return await FakeSession.exec(session, command.replace("md5sum", "md5sum_missing"), timeout_sec)

    session.exec = no_md5
    _, problems = await agent.check_deliverables()
    self.assertTrue(any(p.startswith(f"CHECK-FAILED  {template}") for p in problems))

  async def test_6_unchanged_template_found_through_the_toolkit(self):
    agent, _ = self.agent(toolkit=True)
    template = self.write("outputs/calc.md", "TEMPLATE\n")
    agent.templates = {template: hashlib.md5(b"TEMPLATE\n").hexdigest()}
    _, problems = await agent.check_deliverables()
    self.assertTrue(any(p.startswith("UNCHANGED") for p in problems))
    self.write("outputs/calc.md", "Filled in.\n")
    _, problems = await agent.check_deliverables()
    self.assertEqual(problems, [])


# ------------------------------------------------------------------ P1 ---


class FormatTests(Base):

  def status(self, name, data):
    return vt.check_result(self.write(name, data))["status"]

  def test_7_invalid_files_are_not_ok(self):
    bad = {
        "a.png": b"not a png",
        "b.png": png_bytes()[:-12],  # IEND cut off
        "c.png": png_bytes()[:23] + b"\x07" + png_bytes()[24:],  # height changed: bad CRC
        "a.jpg": b"nope",
        "a.gif": b"GIF89a....",
        "a.webp": b"RIFF\x00\x00\x00\x00JUNK",
        "a.svg": b"<svg",
        "b.svg": b"<html/>",
        "a.dxf": b"some text\n",
        "b.dxf": DXF_OK.replace("0\nEOF\n", "").encode(),
        "a.dwg": b"hello world",
        "a.step": b"not a step file",
        "a.xml": b"<a><b></a>",
        "noslides.pptx": pptx_bytes(0),
    }
    for name, data in bad.items():
      with self.subTest(name):
        self.assertEqual(self.status(name, data), "INVALID")

  def test_7_valid_files_pass(self):
    from PIL import Image  # pylint: disable=import-outside-toplevel
    jpeg = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 10, 10)).save(jpeg, "JPEG")
    gif = io.BytesIO()
    Image.new("RGB", (4, 4)).save(gif, "GIF")
    good = {
        "a.png": png_bytes(), "a.jpg": jpeg.getvalue(), "a.gif": gif.getvalue(),
        "a.svg": b'<svg xmlns="http://www.w3.org/2000/svg"/>', "a.dxf": DXF_OK.encode(),
        "a.step": STEP_OK.encode(), "a.xml": b"<a/>", "a.html": b"<p>hi</p>",
        "deck.pptx": pptx_bytes(2),
    }
    for name, data in good.items():
      with self.subTest(name):
        self.assertEqual(self.status(name, data), "OK")

  def test_7_unvalidated_formats_are_unverified(self):
    self.assertEqual(self.status("a.dwg", b"AC1032" + b"\x00" * 64), "UNVERIFIED")
    self.assertEqual(self.status("a.rvt", b"\x00" * 64), "UNVERIFIED")
    self.assertEqual(self.status("model.weird", b"data"), "UNVERIFIED")
    self.assertEqual(self.status("a.doc", b"plain text"), "INVALID")

  async def test_7_unverified_is_reported_but_does_not_block(self):
    agent, _ = self.agent(toolkit=True)
    agent.expected = [self.write("outputs/plan.dwg", b"AC1032" + b"\x00" * 64)]
    report, problems = await agent.check_deliverables()
    self.assertIn("UNVERIFIED", report)
    self.assertEqual(problems, [])

  def test_7_cli_json_mode(self):
    target = self.write("a.png", png_bytes())
    run = subprocess.run([sys.executable, harness.TOOLKIT_LOCAL, "check", "--json", target,
                          self.path("missing.pdf")], capture_output=True, text=True, check=False)
    lines = [json.loads(l) for l in run.stdout.splitlines()]
    self.assertEqual(run.returncode, 3)
    self.assertEqual([l.get("status") for l in lines[:2]], ["OK", "MISSING"])
    self.assertEqual(lines[0]["md5"], hashlib.md5(png_bytes()).hexdigest())
    self.assertEqual(lines[-1], {"done": 2})


class RegistryTests(Base):

  def entries(self, text):
    return {e["path"]: e["confidence"] for e in harness.find_deliverables(text, "/app")}

  def test_8_quoted_names_with_spaces_are_kept(self):
    found = self.entries('Save it as "Final Memo.docx" and `Load Table.xlsx`.')
    self.assertEqual(found.get("/app/Final Memo.docx"), "low")
    self.assertEqual(found.get("/app/Load Table.xlsx"), "low")

  def test_8_output_folders_are_recognised(self):
    found = self.entries("Put everything in outputs/ and copy the drawings into the"
                         " deliverables folder. Inputs are in /app/inputs/specs.pdf.")
    self.assertEqual(found.get("/app/outputs/"), "medium")
    self.assertEqual(found.get("/app/deliverables/"), "medium")
    self.assertNotIn("/app/inputs/", found)  # the tail of an absolute path is not a folder entry

  def test_8_quoted_path_with_spaces_still_high(self):
    found = self.entries("Write `/app/My Docs/memo final.docx`.")
    self.assertEqual(found.get("/app/My Docs/memo final.docx"), "high")


class ConfigTests(Base):

  def test_9_submission_yaml_leaves_profiles_alone(self):
    with open(os.path.join(ROOT, "submission.yaml")) as handle:
      text = handle.read()
    env = text.split("\nenv:", 1)[1]
    self.assertNotIn("MAX_OUTPUT_TOKENS", env)
    self.assertNotIn("COMPACT_AT_TOKENS", env)

  def test_9_gemma_profile_applies_under_the_production_env(self):
    os.environ.update({"REASONING_EFFORT": "high", "VERA_MODE": "full"})
    os.environ.pop("MAX_OUTPUT_TOKENS", None)
    os.environ.pop("COMPACT_AT_TOKENS", None)
    with mock.patch.object(engine, "MODEL", "gemma-4-26b-a4b-it"):
      agent, _ = self.agent()
    self.assertEqual(agent.output_ceiling, 8192)
    self.assertEqual(agent.compact_tokens, 40_000)

  def test_profile_and_price_overrides(self):
    os.environ["VERA_PROFILE"] = "gpt-oss"
    os.environ["VERA_PRICE_MODEL"] = "gemini-4-neon"
    with mock.patch.object(engine, "MODEL", "some-local-id"):
      agent, _ = self.agent()
    self.assertEqual(agent.output_ceiling, 16_000)
    self.assertEqual(agent.price, harness.PRICES["gemini-4-neon"])

  def test_dev_configs_hold_no_secrets(self):
    folder = os.path.join(ROOT, "configs")
    for name in os.listdir(folder):
      with open(os.path.join(folder, name)) as handle:
        for line in handle:
          if line.strip().startswith("MODEL_API_KEY"):
            self.fail(f"{name} sets MODEL_API_KEY")


class ErrorLogTests(Base):

  def test_10_safe_error_keeps_no_text(self):
    secret = "TASK-CONTENT-9 AIzaSyFAKEFAKEFAKEFAKE"
    text = engine.safe_error(status_error(400, f"context length exceeded: {secret}"))
    self.assertNotIn("TASK-CONTENT", text)
    self.assertNotIn("AIza", text)
    self.assertIn("400", text)
    self.assertIn("context_length", text)

  async def test_10_provider_errors_do_not_reach_the_logs(self):
    secret = "TASK-CONTENT-9 key AIzaSyFAKEFAKEFAKEFAKE"

    async def failing(**kwargs):
      raise status_error(503, f"overloaded while reading: {secret}")

    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=failing)), responses=None)
    session = FakeSession("t", self.work)
    with mock.patch.object(engine, "RETRY_WAITS", (0,)), \
        self.assertRaises(engine.openai.APIStatusError):
      await harness.solve(session)
    joined = "\n".join(session.logs)
    self.assertNotIn("TASK-CONTENT", joined)
    self.assertNotIn("AIza", joined)
    self.assertIn("[overloaded]", joined)

  async def test_10_mcp_errors_are_sanitised(self):
    agent, session = self.agent()
    session.mcp_servers = [{"name": "docs", "url": "http://127.0.0.1:9/mcp"}]

    async def boom(self_):
      raise RuntimeError("server said: TASK-CONTENT-9")

    with mock.patch.object(engine.MCPServer, "start", boom):
      await agent.connect_mcp()
    self.assertFalse(any("TASK-CONTENT" in l for l in session.logs))
    self.assertTrue(any("RuntimeError" in l for l in session.logs))


class HelperTests(unittest.TestCase):

  def test_11_status_error_keeps_the_code_with_httpx_present(self):
    fake = types.ModuleType("httpx")
    fake.Request = lambda *a, **k: None
    fake.Response = lambda status, request=None: types.SimpleNamespace(status_code=status)
    with mock.patch.dict(sys.modules, {"httpx": fake}):
      if getattr(engine.openai, "VERA_STUB", False):
        self.assertEqual(status_error(400, "bad").status_code, 400)
    self.assertEqual(status_error(429, "slow").status_code, 429)


class ProbeTests(unittest.TestCase):

  def run_probe(self, server, *args):
    env = {"MODEL_BASE_URL": server.base_url, "MODEL_API_KEY": "probe-key-xyz",
           "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    out = io.StringIO()
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
      code = probe_endpoint.main(["--model", "fake-model", *args])
    return code, out.getvalue()

  def test_12_full_multi_turn_exchange_with_signatures(self):
    with FakeEndpoint(require_signatures=True) as server:
      code, out = self.run_probe(server, "--strict-signatures")
    self.assertEqual(code, 0, out)
    self.assertIn("2 tool rounds (add, multiply), answer 126", out)
    self.assertIn("2 call(s) with a thought signature", out)
    self.assertIn("required: a history without them is refused (HTTP 400)", out)
    self.assertIn("bad request refused with HTTP 400 and a JSON error", out)
    self.assertNotIn("probe-key-xyz", out)
    tool_turns = [r["body"] for r in server.requests if r["body"].get("tools")]
    second = tool_turns[1]["messages"]
    self.assertEqual(second[-1]["role"], "tool")
    self.assertEqual(second[-1]["tool_call_id"], "call_1")
    self.assertIn("thought_signature", json.dumps(second[-2]["tool_calls"][0]))

  def test_12_broken_tool_calling_fails(self):
    with FakeEndpoint(broken_tools=True) as server:
      code, out = self.run_probe(server)
    self.assertEqual(code, 1)
    self.assertIn("FAIL  multi-turn tool exchange", out)

  def test_12_server_errors_on_bad_requests_are_called_out(self):
    with FakeEndpoint(errors_as_500=True) as server:
      _, out = self.run_probe(server, "--no-image")
    self.assertIn("a 5xx makes clients retry", out)

  def test_12_request_limit(self):
    with FakeEndpoint() as server:
      _, out = self.run_probe(server, "--max-requests", "2")
    self.assertLessEqual(len(server.requests), 2)
    self.assertIn("SKIP", out)


class BaselineTests(Base):

  def test_13_baseline_keeps_reference_settings_for_any_model(self):
    os.environ["VERA_MODE"] = "baseline"
    os.environ.pop("MAX_OUTPUT_TOKENS", None)
    with mock.patch.object(engine, "MODEL", "gemma-4-26b"):
      agent, _ = self.agent()
    self.assertEqual(agent.output_ceiling, harness.REFERENCE_PROFILE["max_output"])
    self.assertEqual(agent.compact_tokens, harness.REFERENCE_PROFILE["compact_at"])
    self.assertFalse(agent.vision)

  def test_13_reference_profile_for_clean_ablations(self):
    os.environ["VERA_PROFILE"] = "reference"
    with mock.patch.object(engine, "MODEL", "gemma-4-26b"):
      agent, _ = self.agent()
    self.assertEqual(agent.compact_tokens, harness.REFERENCE_PROFILE["compact_at"])


class DataGuardTests(Base):

  async def test_training_tier_refused_without_synthetic_flag(self):
    calls = []
    install_model(lambda m: calls.append(1) or Turn(text="done"))
    os.environ["MODEL_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai"
    session = FakeSession("a real task", self.work)
    answer = await harness.solve(session)
    self.assertEqual(calls, [])
    self.assertIn("No work was done", answer)
    os.environ["VERA_TASK_DATA"] = "synthetic"
    await harness.solve(FakeSession("a synthetic task", self.work))
    self.assertGreaterEqual(len(calls), 1)

  def test_host_matching(self):
    self.assertTrue(harness.training_risk_host("https://openrouter.ai/api/v1"))
    self.assertTrue(harness.training_risk_host("https://generativelanguage.googleapis.com/v1beta/openai/"))
    self.assertFalse(harness.training_risk_host("http://127.0.0.1:8090/v1"))
    self.assertFalse(harness.training_risk_host("https://evil.example/generativelanguage.googleapis.com"))

  def test_retry_cap_from_env(self):
    code = ("import os,sys; sys.path[:0]=['tests','.']; os.environ['VERA_RETRIES']='2';"
            "import helpers, engine, harness; print(len(engine.RETRY_WAITS))")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=False)
    self.assertEqual(run.stdout.strip(), "2", run.stderr)


if __name__ == "__main__":
  unittest.main()
