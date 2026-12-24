"""OpenRouter is allowed for task data only with the no-collection rule on every call."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

import helpers  # noqa: F401  sets up stand-ins before engine/harness import
from helpers import FakeSession, Turn, install_model

import harness

DENY = {"provider": {"data_collection": "deny"}}


class OpenRouterTests(unittest.IsolatedAsyncioTestCase):

  async def run_with(self, url, flag):
    work = tempfile.mkdtemp(prefix="vera-v36-")
    self.addCleanup(shutil.rmtree, work, True)
    with mock.patch.dict(os.environ, {}, clear=False):
      for key in list(os.environ):
        if key.startswith("VERA_"):
          del os.environ[key]
      os.environ.update({"MODEL_BASE_URL": url, "VERA_REVIEW_ROUNDS": "1", "VERA_GATE_ROUNDS": "0"})
      if flag is not None:
        os.environ["VERA_OPENROUTER_NO_TRAINING"] = flag
      model = install_model(lambda messages: Turn(text="done"))
      answer = await harness.solve(FakeSession("t", work))
    return answer, model.requests

  async def test_opted_in_sends_the_rule_on_every_call(self):
    _, requests = await self.run_with("https://openrouter.ai/api/v1", "1")
    self.assertGreaterEqual(len(requests), 2)  # work turn and review
    for request in requests:
      self.assertEqual(request["extra_body"], DENY)

  async def test_refused_without_the_opt_in(self):
    for flag in (None, "0"):
      answer, requests = await self.run_with("https://openrouter.ai/api/v1", flag)
      self.assertEqual(requests, [])
      self.assertIn("No work was done", answer)

  async def test_the_opt_in_does_not_open_google_ai_studio(self):
    _, requests = await self.run_with(
        "https://generativelanguage.googleapis.com/v1beta/openai", "1")
    self.assertEqual(requests, [])

  async def test_other_endpoints_get_nothing_extra(self):
    _, requests = await self.run_with("http://model.invalid/v1", "1")
    self.assertNotIn("extra_body", requests[0])


if __name__ == "__main__":
  unittest.main()
