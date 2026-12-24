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

"""Runs VERA end to end on the synthetic beam task against a real endpoint.

The task is synthetic (examples/2026-12-21-synthetic-beam-task), so it may go
to a free API tier; no PLE task data is involved.

Isolation of the model's shell commands:
- jail (used when the machine allows unprivileged user namespaces): each
  command runs under `unshare` with its own network (none), process and
  mount namespaces. /home, /root, /mnt, /media, /srv and /run/user are
  replaced by empty in-memory folders, /tmp by a folder private to the run,
  the rest of the file system is read-only, and only the task folder and the
  private /tmp are writable.
  The command sees a fresh /proc, so it cannot read this script's
  environment, and gets a scrubbed environment with no keys.
- none: if the jail is not available, the script refuses to run unless you
  pass --no-sandbox. Commands then get a scrubbed environment and the task
  folder as working directory, but can read and write anything your user can
  and use the network. In that mode the key must not be in the environment:
  the script asks for it instead (an environment variable of this process
  would be readable through /proc).
This is a namespace jail, not a container or VM boundary. For real isolation
run the script inside a container, or a VM as well.

File tools (read_file, write_file) are limited to the task folder and the
toolkit folder, with symbolic links resolved first.

The agent's workspace holds only instruction.md and inputs/. The grader and
the original inputs stay in the examples folder and grade the outputs after
the run.

  pip install -r requirements.txt
  set -a; . configs/2026-12-21-dev-aistudio-synthetic.env; set +a
  python3 scripts/run_synthetic_task.py          # asks for the key if needed

Defaults unless already set: VERA_TASK_DATA=synthetic, VERA_MAX_CALLS=40,
VERA_COST_HARD_USD=2, VERA_RETRIES=3, 30 minutes. Exit code 0 when every
grader check passes.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "2026-12-21-synthetic-beam-task")
OUTPUT_LIMIT = 100_000  # characters of command output kept, like a container would cut
TOOLKIT_DIR = "/tmp/vera"  # where the harness puts its toolkit (harness.TOOLKIT_REMOTE)
HIDDEN = ("/tmp", "/home", "/root", "/mnt", "/media", "/srv", "/run/user")
SAFE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1"}
UNSHARE = ["unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork",
           "--kill-child", "--mount-proc"]
# Runs inside the namespaces: $1 task folder, $2 the run's private /tmp
# (which holds the toolkit at /tmp/vera), $3 command.
JAIL = r"""
work="$1"; tmp="$2"; cmd="$3"
fail() { echo "VERA_JAIL_FAILED: $1" >&2; exit 125; }
mount --bind "$work" "$work" || fail "bind task folder"
mount --bind "$tmp" "$tmp" || fail "bind private tmp"
for d in /home /root /mnt /media /srv /run/user /tmp; do
  case "$work/" in "$d"/*) fail "task folder is under $d";; esac
  [ -d "$d" ] && { mount -t tmpfs -o size=64m tmpfs "$d" || fail "hide $d"; }
done
mount --bind "$tmp" /tmp || fail "private tmp"
mount -o remount,bind,ro / || fail "read-only root"
cd "$work" || fail "cd"
exec bash -c "$cmd"
"""

CUT_SHORT = 3  # exit code: the model stopped answering before the run finished

DEFAULTS = {"VERA_TASK_DATA": "synthetic", "VERA_MAX_CALLS": "40",
            "VERA_COST_HARD_USD": "2", "VERA_COST_SOFT_USD": "1", "VERA_RETRIES": "3"}


def jail_available() -> bool:
  """Whether unprivileged namespaces work here (the jail's requirement)."""
  if not shutil.which("unshare"):
    return False
  try:
    run = subprocess.run(UNSHARE + ["sh", "-c", "mount -t tmpfs tmpfs /mnt && echo ok"],
                         capture_output=True, text=True, timeout=20, env=SAFE_ENV, check=False)
  except (OSError, subprocess.TimeoutExpired):
    return False
  return run.returncode == 0 and run.stdout.strip() == "ok"


def pick_mode() -> str:
  return "jail" if jail_available() else "none"


def make_run_root() -> str:
  """A folder for one run, outside every folder the jail hides."""
  for base in ("/var/tmp", os.path.expanduser("~/.cache"), tempfile.gettempdir()):
    if os.path.isdir(base) and os.access(base, os.W_OK) and not any(
        (base + "/").startswith(h + "/") for h in HIDDEN):
      return tempfile.mkdtemp(prefix="vera-synthetic-", dir=base)
  return tempfile.mkdtemp(prefix="vera-synthetic-")


def prepare_workdir(dest: str) -> str:
  """Copies only what the agent may see: the instruction and the inputs."""
  os.makedirs(dest, exist_ok=True)
  shutil.copy(os.path.join(EXAMPLE, "instruction.md"), dest)
  shutil.copytree(os.path.join(EXAMPLE, "inputs"), os.path.join(dest, "inputs"))
  return dest


class LocalSession:
  """A task session whose container is a local folder (synthetic tasks only)."""

  def __init__(self, instruction: str, workdir: str, time_limit: float, mode: str = "jail",
               toolkit_dir: str | None = None):
    if mode not in ("jail", "none"):
      raise ValueError("mode must be jail or none")
    self.instruction = instruction
    self.workdir = os.path.realpath(workdir)
    self.mode = mode
    # In jail mode the run has a private /tmp (kept between commands) next to
    # the task folder, and the toolkit is its vera/ folder; without the jail
    # the toolkit folder is the real /tmp/vera.
    self.tmp_dir = os.path.join(os.path.dirname(self.workdir), "tmp")
    self.toolkit_dir = os.path.realpath(
        toolkit_dir or (os.path.join(self.tmp_dir, "vera") if mode == "jail" else TOOLKIT_DIR))
    os.makedirs(self.toolkit_dir, exist_ok=True)
    self.limits = {"exec_timeout_sec": 600}
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.logs: list[str] = []
    self.usages: list[tuple] = []
    self._deadline = time.monotonic() + time_limit

  def time_left(self) -> float:
    return self._deadline - time.monotonic()

  def env(self) -> dict[str, str]:
    """The only environment a command gets: no keys, no proxy settings."""
    return {**SAFE_ENV, "HOME": self.workdir}

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    if self.mode == "jail":
      argv = UNSHARE + ["bash", "-c", JAIL, "vera-jail", self.workdir,
                        os.path.realpath(self.tmp_dir), command]
    else:
      argv = ["bash", "-c", command]
    try:
      run = await asyncio.to_thread(
          subprocess.run, argv, cwd=self.workdir, env=self.env(), stdin=subprocess.DEVNULL,
          capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
      out = ((exc.stdout or b"") + (exc.stderr or b"")).decode("utf-8", "replace")
      return {"exit_code": None, "output": out[:OUTPUT_LIMIT], "truncated": False, "timed_out": True}
    output = (run.stdout + run.stderr).decode("utf-8", "replace")
    if run.returncode == 125 and "VERA_JAIL_FAILED" in output:
      import taskbridge  # pylint: disable=import-outside-toplevel
      raise taskbridge.TaskError("the sandbox could not be set up; the command did not run")
    return {"exit_code": run.returncode, "output": output[:OUTPUT_LIMIT],
            "truncated": len(output) > OUTPUT_LIMIT, "timed_out": False}

  def _path(self, path: str) -> str:
    """Maps a tool path to this machine and refuses anything outside the task
    folder and the toolkit folder (after resolving symbolic links)."""
    import taskbridge  # pylint: disable=import-outside-toplevel
    if path == TOOLKIT_DIR or path.startswith(TOOLKIT_DIR + "/"):
      path = self.toolkit_dir + path[len(TOOLKIT_DIR):]
    elif not path.startswith("/"):
      path = os.path.join(self.workdir, path)
    real = os.path.realpath(path)
    for allowed in (self.workdir, self.toolkit_dir):
      if real == allowed or real.startswith(allowed + os.sep):
        return real
    raise taskbridge.TaskError(f"{path} is outside the task folder")

  async def read_file(self, path: str) -> bytes:
    import taskbridge  # pylint: disable=import-outside-toplevel
    real = self._path(path)
    try:
      with open(real, "rb") as handle:
        return handle.read()
    except OSError as exc:
      raise taskbridge.TaskError(f"cannot read {path}: {exc.strerror}") from exc

  async def write_file(self, path: str, data: Any, append: bool = False) -> int:
    real = self._path(path)
    os.makedirs(os.path.dirname(real) or ".", exist_ok=True)
    raw = data.encode("utf-8") if isinstance(data, str) else data
    with open(real, "ab" if append else "wb") as handle:
      handle.write(raw)
    return os.path.getsize(real)

  async def log(self, text: str) -> None:
    self.logs.append(text)
    print(f"  log: {text[:300]}", flush=True)

  async def usage(self, model, input_tokens=0, output_tokens=0, cache_read_tokens=0) -> None:
    self.usages.append((model, input_tokens, output_tokens, cache_read_tokens))


def grade(workdir: str) -> subprocess.CompletedProcess:
  """Grades the outputs with the grader and inputs kept outside the workspace."""
  return subprocess.run(
      [sys.executable, "-I", os.path.join(EXAMPLE, "check_answer.py"), workdir,
       "--inputs", os.path.join(EXAMPLE, "inputs")],
      capture_output=True, text=True, check=False, env=SAFE_ENV)


async def run(workdir: str, minutes: float = 30, mode: str = "jail",
              api_key: str | None = None) -> dict[str, Any]:
  """Runs the harness on the task copy in `workdir`, then grades it."""
  for key, value in DEFAULTS.items():
    os.environ.setdefault(key, value)
  sys.path.insert(0, ROOT)
  import engine  # pylint: disable=import-outside-toplevel
  import harness  # pylint: disable=import-outside-toplevel
  if api_key:
    # the key lives only in this process's client, never in an environment. Same
    # options as engine.client: retries belong to the engine, which counts them.
    engine.client = engine.openai.AsyncOpenAI(
        base_url=os.environ.get("MODEL_BASE_URL"), api_key=api_key,
        max_retries=0, timeout=900)
  with open(os.path.join(workdir, "instruction.md"), encoding="utf-8") as handle:
    instruction = handle.read()
  session = LocalSession(instruction, workdir, minutes * 60, mode=mode)
  final = await harness.solve(session)
  result = grade(workdir)
  metrics = next((json.loads(l) for l in session.logs if l.startswith('{"vera_metrics"')), {})
  return {"final": final, "grade_output": result.stdout, "passed": result.returncode == 0,
          "metrics": metrics, "logs": session.logs, "mode": mode}


def explain(exc: Exception) -> str:
  """Why the model stopped answering, in plain words. Synthetic data only, so
  the provider's text may be read here (the harness itself never logs it)."""
  text = str(exc)
  status = getattr(exc, "status_code", None)
  if status == 429 and "per day" in text:
    limit = re.search(r"limit: (\d+), model: ([\w.-]+)", text)
    again = re.search(r"retry in ((?:\d+h)?(?:\d+m)?)", text)
    return ("the free tier's daily limit is used up"
            + (f" ({limit[1]} requests a day for {limit[2]})" if limit else "")
            + (f"; Google says to retry in {again[1]}" if again and again[1] else ""))
  if status in (429, 500, 502, 503, 504):
    return f"the model stayed busy after every retry (HTTP {status})"
  return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else f": {text[:200]}")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--no-sandbox", action="store_true",
                      help="run without the namespace jail (see the module docstring)")
  parser.add_argument("--minutes", type=float, default=30)
  parser.add_argument("--keep", action="store_true", help="keep the run folder afterwards")
  args = parser.parse_args()
  if not os.environ.get("MODEL_BASE_URL") or not os.environ.get("MODEL_NAME"):
    print("set MODEL_BASE_URL and MODEL_NAME (see configs/)")
    return 1
  mode = pick_mode()
  if mode == "none" and not args.no_sandbox:
    print("This machine does not allow the namespace jail (unprivileged user namespaces)."
          " Run inside a container or VM and pass --no-sandbox, or run where the jail works.")
    return 1
  key = None
  if mode == "none" and os.environ.get("MODEL_API_KEY"):
    print("Without the jail, a key in the environment is readable by the model's commands."
          " Unset MODEL_API_KEY; the script will ask for it.")
    return 1
  if not os.environ.get("MODEL_API_KEY"):
    print("Paste your model API key, then press Enter. Nothing will appear; that is normal.")
    raw = getpass.getpass("Model API key (not echoed, not stored): ")
    # a paste can add spaces, line ends or control characters
    key = "".join(c for c in raw if c.isprintable()).strip().strip("'\"").strip() or None
    if not key:
      print("No key received. Run the command again.")
      return 1
    if "openrouter.ai" in os.environ["MODEL_BASE_URL"] and not key.startswith("sk-or-"):
      print("That is not an OpenRouter key (they start with sk-or-). Copy the right one and run again.")
      return 1
  print(f"isolation: {mode}")
  root = make_run_root()
  workdir = prepare_workdir(os.path.join(root, "task"))
  try:
    outcome = asyncio.run(run(workdir, args.minutes, mode, key))
  except Exception as exc:  # pylint: disable=broad-exception-caught
    # the run did not finish: grade what was written, but never call it a pass
    result = grade(workdir)
    print("\nGrader (files written before the run was cut short):\n" + result.stdout)
    print(f"RUN CUT SHORT: {explain(exc)}.")
    print("The files pass every check, but the run did not finish."
          if result.returncode == 0 else "The files do not pass every check.")
    return CUT_SHORT
  finally:
    if args.keep:
      print(f"run folder kept at {root}")
    else:
      shutil.rmtree(root, ignore_errors=True)
  print("\nGrader:\n" + outcome["grade_output"])
  print("Metrics: " + json.dumps(outcome["metrics"]))
  return 0 if outcome["passed"] else 1


if __name__ == "__main__":
  sys.exit(main())
