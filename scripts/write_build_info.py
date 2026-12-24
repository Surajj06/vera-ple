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

"""Writes BUILD_INFO.json for the run records: python3 write_build_info.py SRC

Run once by the install step in submission.yaml, while the source still has
its .git folder (the build removes it afterwards). Records the commit and
whether the tree had uncommitted or untracked changes. When git or .git is
missing, both are null. Always exits 0, so it can never break an install.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys


def git(src: str, *args: str) -> str | None:
  try:
    run = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True,
                         timeout=30, check=False)
  except (OSError, subprocess.TimeoutExpired):
    return None
  return run.stdout if run.returncode == 0 else None


def build_info(src: str) -> dict:
  head = (git(src, "rev-parse", "HEAD") or "").strip()
  commit = head if re.fullmatch(r"[0-9a-f]{40}", head) else None
  status = git(src, "status", "--porcelain") if commit else None
  if status is not None:
    # the file this script writes is not a change to the source
    status = "\n".join(l for l in status.splitlines() if not l.endswith("BUILD_INFO.json"))
  return {"commit": commit, "dirty": None if status is None else bool(status.strip())}


def main(argv: list[str]) -> int:
  src = os.path.abspath(argv[0] if argv else os.path.dirname(os.path.dirname(__file__)))
  info = build_info(src)
  try:
    with open(os.path.join(src, "BUILD_INFO.json"), "w", encoding="utf-8") as handle:
      json.dump(info, handle)
      handle.write("\n")
  except OSError as exc:
    print(f"build info not written: {type(exc).__name__}")
    return 0
  print(f"build info: commit {info['commit'] or 'unknown'}, dirty {info['dirty']}")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
