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

"""Hosts' update of Dec 22, 2026 (v3.4): Neon runs at xhigh, and each Stage 2
task has a 100M-token cap that the harness must stop short of."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import types
import unittest
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession, Turn, install_model, last_user, status_error

import engine
import harness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def metrics_of(session):
  return [json.loads(l) for l in session.logs if l.startswith('{"vera_metrics"')][-1]


class Base(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.work = tempfile.mkdtemp(prefix="vera-v34-")
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    for key in list(os.environ):
      if key.startswith("VERA_"):
        del os.environ[key]
    os.environ.update({"VERA_REVIEW_ROUNDS": "0", "VERA_GATE_ROUNDS": "0",
                       "VERA_COST_SOFT_USD": "100000", "VERA_COST_HARD_USD": "100000"})

  def tearDown(self):
    self.env.stop()
    shutil.rmtree(self.work, ignore_errors=True)


class EffortTests(Base):

  def test_submission_asks_for_xhigh(self):
    with open(os.path.join(ROOT, "submission.yaml"), encoding="utf-8") as handle:
      env = handle.read().split("\nenv:", 1)[1]
    self.assertIn('REASONING_EFFORT: "xhigh"', env)

  async def test_effort_reaches_the_request(self):
    model = install_model(lambda messages: Turn(text="done"))
    session = FakeSession("t", self.work)
    with mock.patch.object(engine, "EFFORT", "xhigh"):
      await harness.solve(session)
    self.assertEqual(model.requests[0]["reasoning_effort"], "xhigh")
    self.assertEqual(metrics_of(session)["effective"]["reasoning_effort"], "xhigh")
    self.assertFalse([l for l in session.logs if "refused reasoning_effort" in l])

  async def test_refused_effort_falls_back_to_the_model_default(self):
    # an endpoint that refuses the level must not end the task with a 400
    model = install_model(lambda messages: Turn(text="done"))
    accept = engine.client.chat.completions.create

    async def create(**kwargs):
      if "reasoning_effort" in kwargs:
        raise status_error(400, "invalid value for reasoning_effort: xhigh")
      return await accept(**kwargs)

    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)), responses=None)
    session = FakeSession("t", self.work)
    with mock.patch.object(engine, "EFFORT", "xhigh"):
      answer = await harness.solve(session)
    self.assertEqual(answer, "done")
    self.assertNotIn("reasoning_effort", model.requests[0])
    # and the run record says so, instead of claiming xhigh
    self.assertIsNone(metrics_of(session)["effective"]["reasoning_effort"])
    self.assertEqual(
        len([l for l in session.logs if "refused reasoning_effort xhigh" in l]), 1)


class TokenCapTests(Base):

  def script(self, prompt, cached, seen):
    def reply(messages):
      seen.append(json.dumps(messages))
      if "final summary" in last_user(messages):
        return Turn(text="Summary at the token cap.", prompt_tokens=10, completion_tokens=10)
      return Turn(calls=[("bash", {"command": f"echo step {len(seen)}"})],
                  prompt_tokens=prompt, completion_tokens=1000, cached=cached)
    return reply

  def test_default_is_the_stage_2_cap(self):
    agent = harness.VeraAgent(FakeSession("t", self.work))
    self.assertEqual(agent.token_cap, 100_000_000)
    self.assertEqual(agent.token_reserve, 2_000_000)

  async def test_cap_stops_work_and_keeps_the_summary(self):
    # fully cached turns: cheap, but the tokens still count towards the cap
    os.environ["VERA_TOKEN_CAP"] = "1000000"
    seen = []
    install_model(self.script(100_000, 100_000, seen))
    session = FakeSession("t", self.work)
    answer = await harness.solve(session)
    metrics = metrics_of(session)
    self.assertEqual(answer, "Summary at the token cap.")
    self.assertGreater(len(seen), 5)
    self.assertLessEqual(metrics["tokens_total"], 1_000_000)
    self.assertEqual(metrics["tokens_total"], metrics["input"] + metrics["output"])
    self.assertEqual(metrics["budget_stops"], 1)
    self.assertEqual(metrics["effective"]["token_cap"], 1_000_000)

  async def test_wrap_up_note_comes_before_the_stop(self):
    os.environ["VERA_TOKEN_CAP"] = "2000000"
    seen = []
    # 85% of the cap is 1.7M, the work limit 1.8M: small steps land in between
    install_model(self.script(50_000, 50_000, seen))
    await harness.solve(FakeSession("t", self.work))
    noted = [i for i, text in enumerate(seen) if "VERA budget note" in text]
    self.assertTrue(noted)
    self.assertLess(noted[0], len(seen) - 1)
    self.assertIn("of 2.0M tokens", seen[noted[0]])

  async def test_zero_turns_the_cap_off(self):
    os.environ.update({"VERA_TOKEN_CAP": "0", "VERA_MAX_CALLS": "4"})
    seen = []
    install_model(self.script(90_000_000, 90_000_000, seen))
    await harness.solve(FakeSession("t", self.work))
    self.assertEqual(len(seen), 5)  # four work requests, then the summary

  async def test_calls_without_usage_count_too(self):
    agent = harness.VeraAgent(FakeSession("t", self.work))
    agent.charge_estimate([{"role": "user", "content": "x" * 40_000}], None)
    self.assertGreaterEqual(agent.tokens_used(), 10_000)


if __name__ == "__main__":
  unittest.main()
