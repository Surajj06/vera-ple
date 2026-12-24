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

"""scripts/test_gemini_key.py, the probe's busy retries, and Google's `stop`
label on tool calls (seen on gemini-4-hydrogen, Dec 23, 2026): no network, no key."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from fake_endpoint import FakeEndpoint
from helpers import FakeSession, Turn, install_model

import engine
import harness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import probe_endpoint  # noqa: E402  pylint: disable=wrong-import-position
import test_gemini_key as key_test  # noqa: E402  pylint: disable=wrong-import-position

KEY = "AQ.dummy-key-for-local-tests"


class KeyTest(unittest.TestCase):

  def run_with(self, refuse, pasted=KEY, answers=("q",)):
    """Runs the script; `refuse(n, body)` returns a status to refuse request n with."""
    self.waits = []
    out = io.StringIO()
    with FakeEndpoint() as endpoint:
      answer = endpoint.answer

      def patched(body):
        status = refuse(len(endpoint.requests), body)
        return (status, {"error": {"message": "x", "code": status}}) if status else answer(body)

      endpoint.answer = patched
      with mock.patch.dict(os.environ, {"MODEL_BASE_URL": endpoint.base_url}), \
          mock.patch.object(key_test.getpass, "getpass", return_value=pasted), \
          mock.patch.object(probe_endpoint.time, "sleep", self.waits.append), \
          mock.patch("builtins.input", side_effect=list(answers)), \
          contextlib.redirect_stdout(out):
        code = key_test.main()
      models = {r["body"]["model"] for r in endpoint.requests}
    self.assertNotIn(KEY, out.getvalue())
    return code, out.getvalue(), models

  def test_passes_and_cleans_the_pasted_key(self):
    code, out, models = self.run_with(lambda n, body: 0, pasted=f' "{KEY}"\r\n')
    self.assertEqual(code, 0)
    self.assertIn("KEY TEST PASSED with gemini-4-hydrogen", out)
    self.assertEqual(models, {"gemini-4-hydrogen"})

  def test_short_overload_is_waited_out(self):
    code, out, _ = self.run_with(lambda n, body: 503 if n in (1, 2, 5) else 0)
    self.assertEqual(code, 0)
    self.assertEqual(self.waits, [10, 20, 10])
    self.assertNotIn("FAIL", out)

  def test_overloaded_model_falls_back_to_the_second(self):
    code, out, models = self.run_with(
        lambda n, body: 503 if body["model"] == "gemini-4-hydrogen" else 0)
    self.assertEqual(code, 0)
    self.assertIn("KEY TEST PASSED with gemini-3.8-flash", out)
    self.assertEqual(models, set(key_test.MODELS))

  def test_rejected_key_is_not_retried(self):
    code, out, models = self.run_with(lambda n, body: 401)
    self.assertEqual(code, 1)
    self.assertEqual(self.waits, [])
    self.assertEqual(models, {"gemini-4-hydrogen"})
    self.assertIn("KEY TEST FAILED", out)

  def test_enter_tries_again_with_the_same_key(self):
    code, _, _ = self.run_with(lambda n, body: 401 if n == 1 else 0, answers=("",))
    self.assertEqual(code, 0)

  def test_empty_and_kaggle_keys_are_explained(self):
    self.assertIn("No key received", self.run_with(lambda n, body: 0, pasted="\x16")[1])
    self.assertIn("Kaggle token", self.run_with(lambda n, body: 0, pasted="KGAT_dummy")[1])

  def test_overload_is_not_called_a_refused_effort(self):
    out = io.StringIO()
    with FakeEndpoint() as endpoint, contextlib.redirect_stdout(out), \
        mock.patch.dict(os.environ, {"MODEL_BASE_URL": endpoint.base_url, "MODEL_API_KEY": KEY}):
      answer = endpoint.answer
      endpoint.answer = lambda body: (
          (503, {"error": {}}) if "reasoning_effort" in body else answer(body))
      probe_endpoint.main(["--model", "m"])
    self.assertIn("reasoning_effort not tested", out.getvalue())
    self.assertNotIn("reasoning_effort refused", out.getvalue())


class StopLabelTests(unittest.IsolatedAsyncioTestCase):

  def probe(self, label):
    class Relabelled(FakeEndpoint):
      def tool_call(self, *args):
        out = super().tool_call(*args)
        out["chunks"][1]["choices"][0]["finish_reason"] = label
        return out

    out = io.StringIO()
    with Relabelled() as endpoint, contextlib.redirect_stdout(out), \
        mock.patch.dict(os.environ, {"MODEL_BASE_URL": endpoint.base_url, "MODEL_API_KEY": KEY}):
      code = probe_endpoint.main(["--model", "m", "--no-image"])
    return code, out.getvalue()

  def test_probe_accepts_stop_and_says_so(self):
    code, out = self.probe("stop")
    self.assertEqual(code, 0, out)
    self.assertIn("2 tool round(s) labelled stop", out)

  def test_probe_still_refuses_cut_off_tool_rounds(self):
    for label in ("length", None):
      with self.subTest(label):
        self.assertEqual(self.probe(label)[0], 1)

  async def test_harness_runs_tool_calls_labelled_stop(self):
    seen = []

    def script(messages):
      seen.append(messages)
      if len(seen) == 1:
        return Turn(calls=[("bash", {"command": "echo tool-ran-$((40 + 2))"})])
      return Turn(text="done")

    install_model(script)
    create = engine.client.chat.completions.create

    async def relabelled(**kwargs):
      async def stream(chunks):
        async for chunk in chunks:
          if chunk.choices and chunk.choices[0].finish_reason == "tool_calls":
            chunk.choices[0].finish_reason = "stop"
          yield chunk
      return stream(await create(**kwargs))

    engine.client.chat.completions.create = relabelled
    with tempfile.TemporaryDirectory() as work, mock.patch.dict(os.environ, {
        "VERA_REVIEW_ROUNDS": "0", "VERA_GATE_ROUNDS": "0", "VERA_BRIEFING": "0",
        "VERA_TOOLKIT": "0"}):
      answer = await harness.solve(FakeSession("t", work))
    self.assertEqual(answer, "done")
    results = [m["content"] for m in seen[1] if m.get("role") == "tool"]
    self.assertEqual(len(results), 1)
    self.assertIn("tool-ran-42", results[0])


if __name__ == "__main__":
  unittest.main()
