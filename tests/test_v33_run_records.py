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

"""Run records (v3.3): every task's metrics line carries the harness commit,
whether the build tree was dirty, and the settings in effect, with secrets
redacted and no task content; summarize_runs.py carries them into its tables."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import helpers  # sets up stand-ins and env before engine/harness import
from helpers import FakeSession, Turn, install_model

import harness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import summarize_runs  # noqa: E402  pylint: disable=wrong-import-position
import write_build_info  # noqa: E402  pylint: disable=wrong-import-position

SHA = "0123456789abcdef0123456789abcdef01234567"
SHA2 = "fedcba9876543210fedcba9876543210fedcba98"


def metrics_of(session):
  return [json.loads(l) for l in session.logs if l.startswith('{"vera_metrics"')][-1]


class TempDir(unittest.TestCase):

  def setUp(self):
    self.dir = tempfile.mkdtemp(prefix="vera-records-")
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    for key in list(os.environ):
      if key.startswith("VERA_"):
        del os.environ[key]

  def tearDown(self):
    self.env.stop()
    shutil.rmtree(self.dir, ignore_errors=True)

  def write(self, rel, text):
    path = os.path.join(self.dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
      handle.write(text)
    return path


class SettingsTests(TempDir):

  def test_secrets_are_redacted_and_token_limits_kept(self):
    env = {"VERA_MODE": "full", "MAX_OUTPUT_TOKENS": "8192", "COMPACT_AT_TOKENS": "40000",
           "MODEL_API_KEY": "abc", "VERA_HF_TOKEN": "x", "VERA_DB_PASSWORD": "x",
           "VERA_CLIENT_SECRET": "x", "VERA_NOTE": "sk-live-1234567890abcdef",
           "VERA_OTHER": "AIzaSyFAKEFAKEFAKEFAKEFAKE", "HOME": "/root", "PATH": "/bin"}
    out = harness.recorded_settings(env)
    self.assertEqual(out["VERA_MODE"], "full")
    self.assertEqual(out["MAX_OUTPUT_TOKENS"], "8192")
    self.assertEqual(out["COMPACT_AT_TOKENS"], "40000")
    for name in ("VERA_HF_TOKEN", "VERA_DB_PASSWORD", "VERA_CLIENT_SECRET", "VERA_NOTE",
                 "VERA_OTHER"):
      self.assertEqual(out[name], "[redacted]", name)
    self.assertNotIn("MODEL_API_KEY", out)  # not a recorded setting at all
    self.assertNotIn("HOME", out)
    self.assertNotIn("abc", json.dumps(out))

  def test_metrics_carry_build_info_and_settings_but_no_task_content(self):
    os.environ.update({"VERA_COST_HARD_USD": "5", "VERA_API_TOKEN": "tok-should-not-appear"})
    install_model(lambda m: Turn(text="done"))
    session = FakeSession("SECRET-TASK-TEXT design the footing for grid C4", self.dir)
    with mock.patch.object(harness, "BUILD_INFO", self.write(
        "BUILD_INFO.json", json.dumps({"commit": SHA, "dirty": False}))):
      import asyncio  # pylint: disable=import-outside-toplevel
      asyncio.run(harness.solve(session))
    metrics = metrics_of(session)
    self.assertEqual((metrics["commit"], metrics["dirty"], metrics["commit_source"]),
                     (SHA, False, "install"))
    self.assertEqual(metrics["settings"]["VERA_COST_HARD_USD"], "5")
    self.assertEqual(metrics["settings"]["VERA_API_TOKEN"], "[redacted]")
    self.assertEqual(metrics["effective"]["cost_hard_usd"], 5.0)
    self.assertIn("profile", metrics["effective"])
    text = json.dumps(metrics)
    self.assertNotIn("SECRET-TASK-TEXT", text)
    self.assertNotIn("tok-should-not-appear", text)
    self.assertNotIn("test-key-do-not-leak", text)


class BuildInfoTests(TempDir):

  def test_install_file_wins(self):
    path = self.write("BUILD_INFO.json", json.dumps({"commit": SHA, "dirty": True}))
    info = harness.build_info(path, self.dir)
    self.assertEqual(info, {"commit": SHA, "dirty": True, "commit_source": "install"})

  def test_dot_git_branch_packed_and_detached(self):
    self.write(".git/HEAD", "ref: refs/heads/main\n")
    self.write(".git/refs/heads/main", SHA + "\n")
    missing = os.path.join(self.dir, "none.json")
    self.assertEqual(harness.build_info(missing, os.path.join(self.dir, "sub"))["commit"], SHA)
    os.remove(os.path.join(self.dir, ".git/refs/heads/main"))
    self.write(".git/packed-refs", f"# pack-refs\n{SHA2} refs/heads/main\n")
    info = harness.build_info(missing, self.dir)
    self.assertEqual((info["commit"], info["dirty"], info["commit_source"]), (SHA2, None, "git"))
    self.write(".git/HEAD", SHA + "\n")
    self.assertEqual(harness.build_info(missing, self.dir)["commit"], SHA)

  def test_nothing_available_gives_nulls_and_never_raises(self):
    bad = self.write("BUILD_INFO.json", "{not json")
    self.write(".git/HEAD", "garbage")
    self.assertEqual(harness.build_info(bad, self.dir),
                     {"commit": None, "dirty": None, "commit_source": None})
    os.makedirs(os.path.join(self.dir, "x", ".git"))  # a .git folder with no HEAD
    self.assertIsNone(harness.build_info(bad, os.path.join(self.dir, "x"))["commit"])
    os.environ.update({"VERA_GIT_COMMIT": SHA, "VERA_GIT_DIRTY": "1"})
    self.assertEqual(harness.build_info(bad, os.path.join(self.dir, "x")),
                     {"commit": SHA, "dirty": True, "commit_source": "env"})
    os.environ["VERA_GIT_COMMIT"] = "not-a-sha"
    self.assertIsNone(harness.build_info(bad, os.path.join(self.dir, "x"))["commit"])


@unittest.skipUnless(shutil.which("git"), "git is not installed here")
class WriteBuildInfoTests(TempDir):

  def git(self, *args):
    subprocess.run(["git", "-C", self.dir, *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})

  def run_script(self):
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(write_build_info.main([self.dir]), 0)
    with open(os.path.join(self.dir, "BUILD_INFO.json")) as handle:
      return json.load(handle)

  def test_clean_then_dirty_repository(self):
    self.write("harness.py", "x = 1\n")
    self.git("init", "-q")
    self.git("add", "-A")
    self.git("commit", "-q", "-m", "c")
    info = self.run_script()
    self.assertRegex(info["commit"], r"^[0-9a-f]{40}$")
    self.assertFalse(info["dirty"])  # its own BUILD_INFO.json does not count
    self.assertEqual(harness.build_info(os.path.join(self.dir, "BUILD_INFO.json"))["commit"],
                     info["commit"])
    self.write("harness.py", "x = 2\n")
    self.assertTrue(self.run_script()["dirty"])

  def test_not_a_repository(self):
    info = self.run_script()
    self.assertEqual(info, {"commit": None, "dirty": None})


class SummaryTests(TempDir):

  def run_folder(self, name, tasks):
    """A run folder shaped like eval/run.py's, with one metrics line per task."""
    run = os.path.join(self.dir, name)
    results = {"model": "google-cloud/gemma-4-26b", "judge_model": "local-judge", "score": 0.5,
               "tasks": []}
    for n, (task, record) in enumerate(tasks.items()):
      results["tasks"].append({"id": task, "score": 0.5, "status": "done", "seconds": 60,
                               "tokens": {"input": 1000, "cache": 0, "output": 100}})
      if record is None:
        continue
      log = f"vera: toolkit ready\n{json.dumps({'vera_metrics': 1, **record})}\nbye\n"
      if n % 2:  # one transcript stores log lines JSON-escaped
        log = json.dumps({"events": [log]})
      self.write(f"{name}/attempt1/jobs/dev/{task}__{n}/agent/serve.log", log)
    self.write(f"{name}/results.json", json.dumps(results))
    return run

  def summarize(self, *runs):
    out = os.path.join(self.dir, "research")
    with contextlib.redirect_stdout(io.StringIO()):
      summarize_runs.write_outputs(
          [summarize_runs.load(os.path.basename(r), r) for r in runs], out)
    with open(os.path.join(out, "run_settings.json")) as handle:
      settings = json.load(handle)
    with open(os.path.join(out, "runs.md")) as handle:
      table = handle.read()
    return settings, table

  def test_commit_and_settings_reach_the_tables(self):
    record = {"commit": SHA, "dirty": False, "commit_source": "install",
              "settings": {"VERA_MODE": "full", "VERA_X_KEY": "leak"}, "effective": {"profile": "gemma"}}
    run = self.run_folder("E0", {"beam-a": record, "cable-b": record})
    settings, table = self.summarize(run)
    self.assertIn(SHA[:12], table)
    self.assertEqual(settings["E0"]["commit"], SHA)
    self.assertFalse(settings["E0"]["dirty"])
    self.assertEqual(settings["E0"]["settings"]["VERA_MODE"], "full")
    self.assertEqual(settings["E0"]["settings"]["VERA_X_KEY"], "[redacted]")
    self.assertEqual(settings["E0"]["tasks_with_records"], 2)
    with open(os.path.join(self.dir, "research", "tasks.csv")) as handle:
      self.assertIn(SHA, handle.read())

  def test_mixed_dirty_and_missing_records(self):
    a = {"commit": SHA, "dirty": False, "settings": {}, "effective": {}}
    b = {"commit": SHA2, "dirty": True, "settings": {}, "effective": {}}
    mixed = self.run_folder("E1", {"t1": a, "t2": b})
    empty = self.run_folder("E2", {"t1": None})
    settings, table = self.summarize(mixed, empty)
    self.assertEqual(settings["E1"]["commit"], "mixed")
    self.assertTrue(settings["E1"]["dirty"])
    self.assertIsNone(settings["E2"]["commit"])
    self.assertEqual(settings["E2"]["tasks_with_records"], 0)
    self.assertIn("| mixed |", table)
    self.assertIn("| unknown |", table)


class InstallStepTests(unittest.TestCase):

  def test_install_writes_build_info_without_risking_the_build(self):
    with open(os.path.join(ROOT, "submission.yaml")) as handle:
      text = handle.read()
    self.assertIn("&& (/opt/harness/venv/bin/python {src}/scripts/write_build_info.py {src} || true)",
                  text)
    with open(os.path.join(ROOT, ".gitignore")) as handle:
      self.assertIn("BUILD_INFO.json", handle.read().split())


if __name__ == "__main__":
  unittest.main()
