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

"""End to end on the synthetic beam task: the real harness, toolkit, gate,
review and grader, with a scripted model in place of the endpoint.

The scripted model first writes a broken JSON file and claims it is done; the
deliverable gate must catch it, the model fixes it, the review pass runs, and
the task's own grader must then pass every check.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import helpers  # noqa: F401  sets up stand-ins before engine/harness import
from helpers import Turn, install_model, last_user

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_synthetic_task  # noqa: E402  pylint: disable=wrong-import-position

GOOD = {"reaction_left_kN": 46.0, "reaction_right_kN": 46.0, "max_shear_kN": 46.0,
        "max_moment_kNm": 84.0, "midspan_deflection_mm": 17.21,
        "deflection_limit_mm": 16.67, "deflection_ok": False}
MEMO = ("# Beam check\n\nSimply supported, L = 6 m, w = 12 kN/m, P = 20 kN at midspan.\n"
        "Reactions wL/2 + P/2 = 46 kN. M = wL^2/8 + PL/4 = 84 kNm.\n"
        "Deflection 5wL^4/(384EI) + PL^3/(48EI) = 17.2 mm against L/360 = 16.7 mm,\n"
        "so the section fails the deflection limit and needs a stiffer section.\n")


class EndToEnd(unittest.TestCase):

  def setUp(self):
    self.root = run_synthetic_task.make_run_root()
    self.work = run_synthetic_task.prepare_workdir(os.path.join(self.root, "task"))
    # the namespace jail where this machine allows it, else scrubbed commands
    self.mode = run_synthetic_task.pick_mode()
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    for key in list(os.environ):
      if key.startswith("VERA_"):
        del os.environ[key]

  def tearDown(self):
    self.env.stop()
    shutil.rmtree(self.root, ignore_errors=True)

  def test_gate_catches_a_broken_deliverable_then_grader_passes(self):
    steps = []

    def script(messages):
      prompt = last_user(messages)
      tools_done = sum(1 for m in messages if m["role"] == "tool")
      if "deliverable check found problems" in prompt and not steps.count("fix"):
        steps.append("fix")
        return Turn(calls=[("write_file", {"path": "outputs/beam_check.json",
                                           "content": json.dumps(GOOD)})])
      if "checking engineer" in prompt and not steps.count("review"):
        steps.append("review")
        return Turn(text="Reviewed: values recomputed, deliverables valid.")
      if tools_done == 0:
        steps.append("first")
        return Turn(calls=[
            ("bash", {"command": "mkdir -p outputs && cat inputs/beam.json"}),
            ("write_file", {"path": "outputs/beam_check.json", "content": '{"max_moment_kNm": 84,'}),
            ("write_file", {"path": "outputs/beam_check.md", "content": MEMO})])
      return Turn(text="Done: outputs/beam_check.json and outputs/beam_check.md written.")

    model = install_model(script)
    # the grader and the original inputs are not in the agent's workspace
    self.assertEqual(sorted(os.listdir(self.work)), ["inputs", "instruction.md"])
    outcome = __import__("asyncio").run(
        run_synthetic_task.run(self.work, minutes=30, mode=self.mode))
    metrics = outcome["metrics"]
    self.assertTrue(outcome["passed"], outcome["grade_output"])
    self.assertIn("8 of 8 checks pass", outcome["grade_output"])
    self.assertEqual(metrics["gates"], 1)
    self.assertEqual(metrics["reviews"], 1)
    self.assertEqual(metrics["expected_deliverables"], 2)
    self.assertLessEqual(metrics["model_requests"], 8)
    # the synthetic run is allowed on a training-risk endpoint only because
    # the script marks the task data as synthetic
    self.assertEqual(os.environ.get("VERA_TASK_DATA"), "synthetic")
    self.assertTrue(model.requests)

  def test_a_run_cut_short_is_explained_and_never_a_pass(self):
    class Refused(Exception):
      status_code = 429

    daily = Refused("Quota exceeded, limit: 20, model: gemini-4-hydrogen, description: requests"
                    " per day limit exceeded.\nPlease retry in 1h32m34.37s.")
    self.assertEqual(run_synthetic_task.explain(daily),
                     "the free tier's daily limit is used up (20 requests a day for"
                     " gemini-4-hydrogen); Google says to retry in 1h32m")
    self.assertIn("stayed busy", run_synthetic_task.explain(Refused("slow down")))
    self.assertEqual(run_synthetic_task.explain(ValueError("odd")), "ValueError: odd")

    async def cut(workdir, *_):
      # complete, correct files, but the model stopped before the run ended
      os.makedirs(os.path.join(workdir, "outputs"), exist_ok=True)
      with open(os.path.join(workdir, "outputs", "beam_check.json"), "w", encoding="utf-8") as f:
        json.dump(GOOD, f)
      with open(os.path.join(workdir, "outputs", "beam_check.md"), "w", encoding="utf-8") as f:
        f.write(MEMO)
      raise daily

    out = io.StringIO()
    env = {"MODEL_BASE_URL": "http://model.invalid/v1", "MODEL_NAME": "m", "MODEL_API_KEY": "k"}
    with (mock.patch.dict(os.environ, env), mock.patch.object(run_synthetic_task, "run", cut),
          mock.patch.object(run_synthetic_task, "pick_mode", return_value="jail"),
          mock.patch.object(sys, "argv", ["run_synthetic_task.py"]),
          contextlib.redirect_stdout(out)):
      code = run_synthetic_task.main()
    self.assertEqual(code, run_synthetic_task.CUT_SHORT)
    self.assertIn("8 of 8 checks pass", out.getvalue())
    self.assertIn("the run did not finish", out.getvalue())


if __name__ == "__main__":
  unittest.main()
