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

"""Regression tests for the issues found in the audit of VERA v3 (v3.1 patch).
Numbers follow the audit's correction list; see docs/2026-12-21-changelog.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession

import engine
import harness
import taskbridge
from fake_endpoint import FakeEndpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import probe_endpoint  # noqa: E402  pylint: disable=wrong-import-position
import run_synthetic_task as rst  # noqa: E402  pylint: disable=wrong-import-position

JAIL = rst.jail_available()


class RunnerBase(unittest.TestCase):

  def setUp(self):
    self.root = rst.make_run_root()
    self.work = rst.prepare_workdir(os.path.join(self.root, "task"))

  def tearDown(self):
    shutil.rmtree(self.root, ignore_errors=True)

  def run_cmd(self, session, command):
    return asyncio.run(session.exec(command))


class SandboxTests(RunnerBase):
  """Items 1 and 2: credentials, host files and network."""

  @unittest.skipUnless(JAIL, "unprivileged namespaces are not available here")
  def test_1_jail_hides_keys_host_files_and_network(self):
    secret = tempfile.NamedTemporaryFile(dir=os.path.expanduser("~"), delete=False)
    secret.write(b"HOST-SECRET")
    secret.close()
    self.addCleanup(os.unlink, secret.name)
    session = rst.LocalSession("t", self.work, 600, mode="jail")
    with mock.patch.dict(os.environ, {"MODEL_API_KEY": "sk-should-not-leak"}):
      out = self.run_cmd(session, (
          f"env; cat {secret.name}; cat /proc/1/environ; ls /proc | grep -c '^[0-9]';"
          " touch /usr/vera_x; touch /var/tmp/vera_x;"
          " python3 -c \"import socket;socket.create_connection(('1.1.1.1',53),2)\""
          " 2>&1 | tail -1; echo kept > /tmp/keep; echo done > out.txt"))["output"]
    self.assertNotIn("sk-should-not-leak", out)
    self.assertNotIn("HOST-SECRET", out)
    self.assertIn("Read-only file system", out)
    self.assertFalse(os.path.exists("/var/tmp/vera_x"))
    self.assertTrue(any(w in out for w in ("unreachable", "Errno", "Error")))
    self.assertEqual(open(os.path.join(self.work, "out.txt")).read(), "done\n")
    # the run's /tmp survives between commands; the toolkit lives in it
    self.assertEqual(self.run_cmd(session, "cat /tmp/keep")["output"], "kept\n")

  def test_1_commands_never_see_the_parent_environment(self):
    session = rst.LocalSession("t", self.work, 600, mode="none")
    with mock.patch.dict(os.environ, {"MODEL_API_KEY": "sk-should-not-leak",
                                      "HTTPS_PROXY": "http://proxy.invalid"}):
      out = self.run_cmd(session, "env")["output"]
    self.assertNotIn("sk-should-not-leak", out)
    self.assertNotIn("proxy.invalid", out)
    self.assertIn(f"HOME={session.workdir}", out)

  def test_1_file_tools_stay_inside_the_task(self):
    for mode in (["jail"] if JAIL else []) + ["none"]:
      with self.subTest(mode):
        session = rst.LocalSession("t", self.work, 600, mode=mode)
        os.symlink("/etc/passwd", os.path.join(self.work, f"link-{mode}"))
        for path in ("/etc/passwd", f"link-{mode}", "../../etc/passwd",
                     os.path.join(self.root, "elsewhere.txt")):
          with self.assertRaises(taskbridge.TaskError):
            asyncio.run(session.read_file(path))
        with self.assertRaises(taskbridge.TaskError):
          asyncio.run(session.write_file("/var/tmp/vera_escape.txt", "x"))
        asyncio.run(session.write_file("/tmp/vera/tool.py", "print(1)"))
        self.assertTrue(os.path.exists(os.path.join(session.toolkit_dir, "tool.py")))

  def test_1_no_sandbox_mode_refuses_a_key_in_the_environment(self):
    env = {"MODEL_BASE_URL": "http://127.0.0.1:9/v1", "MODEL_NAME": "m",
           "MODEL_API_KEY": "sk-x"}
    out = io.StringIO()
    with mock.patch.dict(os.environ, env), mock.patch.object(rst, "pick_mode", lambda: "none"), \
        mock.patch.object(sys, "argv", ["run", "--no-sandbox"]), contextlib.redirect_stdout(out):
      self.assertEqual(rst.main(), 1)
    self.assertIn("Unset MODEL_API_KEY", out.getvalue())
    with mock.patch.dict(os.environ, env), mock.patch.object(rst, "pick_mode", lambda: "none"), \
        mock.patch.object(sys, "argv", ["run"]), contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(rst.main(), 1)  # no jail and no --no-sandbox: refused


class GraderTests(RunnerBase):
  """Item 2: the grader and its inputs stay outside the workspace."""

  def test_2_workspace_holds_only_the_task(self):
    self.assertEqual(sorted(os.listdir(self.work)), ["inputs", "instruction.md"])

  def test_2_tampered_inputs_do_not_change_the_grade(self):
    # an agent that halves the load and answers for the halved load must fail
    with open(os.path.join(self.work, "inputs", "beam.json")) as handle:
      beam = json.load(handle)
    beam["uniform_load_kN_per_m"] /= 2
    with open(os.path.join(self.work, "inputs", "beam.json"), "w") as handle:
      json.dump(beam, handle)
    sys.path.insert(0, rst.EXAMPLE)
    import check_answer  # pylint: disable=import-outside-toplevel
    os.makedirs(os.path.join(self.work, "outputs"))
    with open(os.path.join(self.work, "outputs", "beam_check.json"), "w") as handle:
      json.dump(check_answer.expected(beam), handle)
    with open(os.path.join(self.work, "outputs", "beam_check.md"), "w") as handle:
      handle.write("memo " * 40)
    result = rst.grade(self.work)
    self.assertNotEqual(result.returncode, 0, result.stdout)
    self.assertIn("FAIL  max_moment_kNm", result.stdout)


class UsageTests(unittest.IsolatedAsyncioTestCase):
  """Item 3: incomplete streams that report usage."""

  def usage_stream(self, finish):
    async def create(**kwargs):
      async def gen():
        yield types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
            delta=types.SimpleNamespace(content="partial", tool_calls=None, model_extra=None),
            finish_reason=finish)])
        yield types.SimpleNamespace(usage=types.SimpleNamespace(
            prompt_tokens=100_000, completion_tokens=20_000,
            prompt_tokens_details=types.SimpleNamespace(cached_tokens=0)), choices=[])
      return gen()
    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)), responses=None)

  async def test_3_cut_stream_with_usage_is_charged_once(self):
    with tempfile.TemporaryDirectory() as work:
      session = FakeSession("t", work)
      agent = harness.VeraAgent(session)
      agent.price = harness.PRICES["gemini-4-neon"]
      agent.messages = [{"role": "user", "content": "q"}]
      self.usage_stream(None)
      with mock.patch.object(engine, "RETRY_WAITS", ()), self.assertRaises(engine.StreamCut):
        await agent.complete()
      self.assertAlmostEqual(agent.cost_reported, 0.60, places=2)  # 100k x $3 + 20k x $15
      self.assertEqual(len(session.usages), 1)
      self.assertEqual(agent.cost_estimated, 0)

  async def test_3_complete_stream_is_not_double_counted(self):
    with tempfile.TemporaryDirectory() as work:
      session = FakeSession("t", work)
      agent = harness.VeraAgent(session)
      agent.price = harness.PRICES["gemini-4-neon"]
      agent.messages = [{"role": "user", "content": "q"}]
      self.usage_stream("stop")
      reply = await agent.complete()
      await agent.report(reply)  # a second report of the same reply is ignored
      self.assertAlmostEqual(agent.cost, 0.60, places=2)
      self.assertEqual(len(session.usages), 1)


class ProbeTests(unittest.TestCase):
  """Item 4: the probe checks the exact exchange."""

  def run_probe(self, server):
    env = {"MODEL_BASE_URL": server.base_url, "MODEL_API_KEY": "k",
           "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    out = io.StringIO()
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
      code = probe_endpoint.main(["--model", "m", "--no-image"])
    return code, out.getvalue()

  def test_4_wrong_exchanges_fail(self):
    class WrongAnswer(FakeEndpoint):
      def text(self, text, usage, body):
        return super().text("1260" if text == "126" else text, usage, body)

    class WrongArgs(FakeEndpoint):
      def tool_call(self, name, args, n, usage):
        return super().tool_call(name, {**args, "b": 26} if name == "add" else args, n, usage)

    class WrongFinish(FakeEndpoint):
      def text(self, text, usage, body):
        out = super().text(text, usage, body)
        if "chunks" in out and text == "126":
          out["chunks"][1]["choices"][0]["finish_reason"] = "length"
        return out

    cases = {WrongAnswer: "final answer '1260'", WrongArgs: "round 1: expected one add",
             WrongFinish: "final finish_reason 'length'"}
    for cls, expected in cases.items():
      with self.subTest(cls.__name__), cls() as server:
        code, out = self.run_probe(server)
        self.assertEqual(code, 1, out)
        self.assertIn(expected, out)

  def test_4_correct_exchange_passes(self):
    with FakeEndpoint() as server:
      code, out = self.run_probe(server)
    self.assertEqual(code, 0, out)


class OutputFolderTests(unittest.IsolatedAsyncioTestCase):
  """Item 5: output folders that exist before the run."""

  async def test_5_existing_empty_output_folder_is_checked(self):
    for toolkit in (True, False):
      with self.subTest(toolkit=toolkit), tempfile.TemporaryDirectory() as work:
        os.makedirs(os.path.join(work, "outputs"))
        agent = harness.VeraAgent(FakeSession("Put every deliverable in outputs/ please.", work))
        if toolkit:
          os.makedirs("/tmp/vera", exist_ok=True)
          shutil.copy(harness.TOOLKIT_LOCAL, harness.TOOLKIT_REMOTE)
        agent.toolkit_ready = toolkit
        await agent.find_expected()
        _, problems = await agent.check_deliverables()
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("EMPTY"), problems)
        with open(os.path.join(work, "outputs", "calc.md"), "w") as handle:
          handle.write("done")
        _, problems = await agent.check_deliverables()
        self.assertEqual(problems, [])


class MarkerTests(unittest.TestCase):
  """Item 6: exactly one completion marker, at the end."""

  def test_6_marker_must_be_single_and_last(self):
    item = json.dumps({"path": "/a.pdf", "status": "OK"})
    done = json.dumps({"done": 1})
    for name, out in {"premature": f"{done}\n{item}", "duplicate": f"{item}\n{done}\n{done}",
                      "marker in the middle": f"{item}\n{done}\n{item}"}.items():
      with self.subTest(name):
        _, problem = harness.parse_check_report(harness.ExecResult(True, out, 0), ["/a.pdf"])
        self.assertTrue(problem)
    _, problem = harness.parse_check_report(harness.ExecResult(True, f"{item}\n{done}\n", 0),
                                            ["/a.pdf"])
    self.assertEqual(problem, "")

  def test_6_fallback_marker_must_be_single_and_last(self):
    with tempfile.TemporaryDirectory() as work:
      target = os.path.join(work, "report.md")
      with open(target, "w") as handle:
        handle.write("x")
      session = FakeSession("t", work)
      agent = harness.VeraAgent(session)
      agent.expected = [os.path.join(work, "missing.md")]

      async def doubled(command, timeout_sec=120):
        return {"exit_code": 0, "output": "VERA_FALLBACK_DONE\n"
                f"EXISTS\t-\t{agent.expected[0]}\nVERA_FALLBACK_DONE\n",
                "truncated": False, "timed_out": False}

      session.exec = doubled
      _, problems = asyncio.run(agent.check_deliverables())
      self.assertTrue(problems and problems[0].startswith("CHECK-FAILED"), problems)


if __name__ == "__main__":
  unittest.main()
