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

"""Turns eval/run.py outputs into the tables and figures the writeup needs.

Usage (from anywhere, after one or more dev runs):

  python3 scripts/summarize_runs.py E0-baseline=../ple/runs/vera-2026... \\
      E4-review=../ple/runs/vera-2026... --out research/

Writes, from real run data only:
  research/runs.md            one row per run: mean score, cost per task,
                              tokens, runtime, unmeasured tasks
  research/tasks.csv          one row per run and task
  research/failures.csv       a labelling sheet: every task below 1.0 with an
                              empty `category` column for you to fill in
  research/score_vs_cost.png  (needs matplotlib) mean score against mean cost
  research/failures.png       (needs matplotlib, after labelling) failure
                              categories by count
  research/run_settings.json  per run: the harness commit, whether the build
                              tree was dirty, and the VERA settings in effect
                              (secrets already redacted by the harness)

The commit and settings come from the `vera_metrics` line VERA logs at the end
of every task. The runner's docs do not say which file under
attempt*/jobs/*/<task>__<id>/agent/ receives harness log lines, so every text
file there is searched; check the first real run to confirm one is found.

Cost uses the official competition price table and assumes the runner's
`input` token count includes cached tokens, as VERA reports them.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

PRICES = {
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-argon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (1.50, 7.50, 0.15),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemma-4-26b": (0.15, 0.60, 0.015),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "gpt-oss-120b": (0.09, 0.36, 0.09),
    "glm-5.2": (1.40, 4.40, 0.14),
    "llama-4-maverick": (0.35, 1.15, 0.35),
}

FAILURE_CATEGORIES = (
    "deliverable missing or wrong path",
    "invalid or unreadable file format",
    "misread drawing or document",
    "wrong code clause or standard",
    "unit or arithmetic error",
    "hard constraint violated",
    "incomplete scope (requirement skipped)",
    "stopped early or ran out of time",
    "weak justification (rubric)",
    "tool or infrastructure error",
)


def price(model: str):
  name = (model or "").lower().split("/")[-1]
  for key, value in PRICES.items():
    if key in name:
      return value
  return None


def task_cost(tokens: dict | None, model: str) -> float | None:
  rates = price(model)
  if not tokens or rates is None:
    return None
  total_in = tokens.get("input", 0) or 0
  cached = min(tokens.get("cache", 0) or 0, total_in)
  out = tokens.get("output", 0) or 0
  p_in, p_out, p_cached = rates
  return ((total_in - cached) * p_in + cached * p_cached + out * p_out) / 1e6


METRICS_KEY = '"vera_metrics"'
REDACT = ("key", "token", "secret", "password", "passwd", "credential", "auth")


def _first_object(text: str, start: int) -> dict | None:
  """Parses the JSON object that starts at text[start] (braces balanced,
  strings respected)."""
  depth, in_string, escaped = 0, False, False
  for n in range(start, len(text)):
    ch = text[n]
    if in_string:
      if escaped:
        escaped = False
      elif ch == "\\":
        escaped = True
      elif ch == '"':
        in_string = False
      continue
    if ch == '"':
      in_string = True
    elif ch == "{":
      depth += 1
    elif ch == "}":
      depth -= 1
      if depth == 0:
        try:
          value = json.loads(text[start:n + 1])
        except ValueError:
          return None
        return value if isinstance(value, dict) else None
  return None


def metrics_in(text: str) -> list[dict]:
  """Every vera_metrics object in a log or transcript, plain or JSON-escaped."""
  found = []
  for candidate in (text, text.replace('\\"', '"')):
    at = candidate.find(METRICS_KEY)
    while at != -1:
      start = candidate.rfind("{", 0, at)
      if start != -1:
        item = _first_object(candidate, start)
        if item and item.get("vera_metrics") == 1:
          found.append(item)
      at = candidate.find(METRICS_KEY, at + 1)
    if found:
      break
  return found


def safe_settings(settings) -> dict:
  """Re-redacts settings in case a record came from an older harness."""
  if not isinstance(settings, dict):
    return {}
  return {k: ("[redacted]" if any(w in k.lower() for w in REDACT)
              and not k.upper().endswith("_TOKENS") else v)
          for k, v in settings.items()}


def vera_records(run_dir: str) -> dict[str, dict]:
  """The last vera_metrics record per task id, from the run's trial folders."""
  records: dict[str, dict] = {}
  trials = sorted(glob.glob(os.path.join(run_dir, "attempt*", "jobs", "*", "*")))
  for trial in trials:  # later attempts sort later and win
    task = os.path.basename(trial).split("__")[0]
    for path in sorted(glob.glob(os.path.join(trial, "agent", "**", "*"), recursive=True)):
      if not os.path.isfile(path) or os.path.getsize(path) > 200_000_000:
        continue
      try:
        with open(path, encoding="utf-8", errors="replace") as handle:
          items = metrics_in(handle.read())
      except OSError:
        continue
      if items:
        records[task] = items[-1]
  return records


def summarize_records(records: dict[str, dict]) -> dict:
  """Run-level commit, dirty flag and settings; 'mixed' when tasks disagree."""
  if not records:
    return {"commit": None, "dirty": None, "commit_source": None, "settings": None,
            "effective": None, "tasks_with_records": 0}
  commits = {r.get("commit") for r in records.values()}
  dirty = [r.get("dirty") for r in records.values()]
  settings = [json.dumps(safe_settings(r.get("settings")), sort_keys=True) for r in records.values()]
  effective = [json.dumps(r.get("effective"), sort_keys=True) for r in records.values()]
  return {
      "commit": commits.pop() if len(commits) == 1 else "mixed",
      "dirty": True if True in dirty else (False if all(d is False for d in dirty) else None),
      "commit_source": sorted({str(r.get("commit_source")) for r in records.values()}),
      "settings": json.loads(settings[0]) if len(set(settings)) == 1 else "mixed",
      "effective": json.loads(effective[0]) if len(set(effective)) == 1 else "mixed",
      "tasks_with_records": len(records),
  }


def commit_label(run: dict) -> str:
  commit = run.get("commit")
  if not commit:
    return "unknown"
  if commit == "mixed":
    return "mixed"
  return commit[:12] + ("*" if run.get("dirty") else "" if run.get("dirty") is False else "?")


def load(label: str, run_dir: str) -> dict:
  with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as handle:
    data = json.load(handle)
  records = vera_records(run_dir)
  rows = []
  for task in data.get("tasks", []):
    cost = task_cost(task.get("tokens"), data.get("model", ""))
    record = records.get(task.get("id")) or {}
    rows.append({
        "run": label,
        "task": task.get("id"),
        "commit": record.get("commit"),
        "score": task.get("score", 0.0),
        "measured": task.get("measured"),
        "status": task.get("status"),
        "seconds": task.get("seconds"),
        "cost_usd": None if cost is None else round(cost, 4),
        **{f"tokens_{k}": (task.get("tokens") or {}).get(k, 0) for k in ("input", "cache", "output")},
    })
  costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
  times = [r["seconds"] for r in rows if r["seconds"]]
  return {
      "label": label,
      "model": data.get("model"),
      "judge": data.get("judge_model"),
      "score": data.get("score", 0.0),
      "tasks": len(rows),
      "unmeasured": data.get("unmeasured", []),
      "cost_per_task": sum(costs) / len(costs) if costs else None,
      "minutes_per_task": sum(times) / len(times) / 60 if times else None,
      "rows": rows,
      **summarize_records(records),
  }


def write_outputs(runs: list[dict], out: str) -> None:
  os.makedirs(out, exist_ok=True)
  lines = [
      "| Run | Model | Judge | Commit | Tasks | Mean score | Cost per task (USD) | Minutes per task | Unmeasured |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
  ]
  for run in runs:
    cost = "n/a" if run["cost_per_task"] is None else f"{run['cost_per_task']:.2f}"
    mins = "n/a" if run["minutes_per_task"] is None else f"{run['minutes_per_task']:.0f}"
    lines.append(
        f"| {run['label']} | {run['model']} | {run['judge']} | {commit_label(run)} | {run['tasks']} |"
        f" {run['score']:.3f} | {cost} | {mins} | {len(run['unmeasured'])} |"
    )
  lines.append("\nCommit: * means the build tree had uncommitted changes, ? that this is unknown."
               " Settings per run are in run_settings.json.")
  with open(os.path.join(out, "runs.md"), "w", encoding="utf-8") as handle:
    handle.write("\n".join(lines) + "\n")
  keys = ("commit", "dirty", "commit_source", "settings", "effective", "tasks_with_records")
  with open(os.path.join(out, "run_settings.json"), "w", encoding="utf-8") as handle:
    json.dump({run["label"]: {k: run.get(k) for k in keys} for run in runs}, handle, indent=2)
    handle.write("\n")
  fields = list(runs[0]["rows"][0]) if runs and runs[0]["rows"] else ["run", "task", "score"]
  with open(os.path.join(out, "tasks.csv"), "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for run in runs:
      writer.writerows(run["rows"])
  labels = os.path.join(out, "failures.csv")
  if not os.path.exists(labels):  # never overwrite labels you have filled in
    with open(labels, "w", newline="", encoding="utf-8") as handle:
      writer = csv.writer(handle)
      writer.writerow(["run", "task", "score", "category", "note"])
      for run in runs:
        for row in run["rows"]:
          if (row["score"] or 0) < 1.0:
            writer.writerow([run["label"], row["task"], row["score"], "", ""])
    print(f"label each row of {labels} with one of: " + "; ".join(FAILURE_CATEGORIES))
  plot(runs, out, labels)


def plot(runs: list[dict], out: str, labels: str) -> None:
  try:
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
  except ImportError:
    print("matplotlib is not installed: tables written, figures skipped")
    return
  points = [r for r in runs if r["cost_per_task"] is not None]
  if points:
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in points:
      ax.scatter(run["cost_per_task"], run["score"], s=40)
      ax.annotate(run["label"], (run["cost_per_task"], run["score"]),
                  textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Mean cost per task (USD, official prices)")
    ax.set_ylabel("Mean dev-set score (0 to 1)")
    ax.set_title("Score vs cost on the 29 PLE dev tasks")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "score_vs_cost.png"), dpi=200)
    plt.close(fig)
  with open(labels, newline="", encoding="utf-8") as handle:
    counts = Counter(r["category"] for r in csv.DictReader(handle) if r.get("category"))
  if counts:
    names, values = zip(*counts.most_common())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names[::-1], values[::-1])
    ax.set_xlabel("Dev tasks (count)")
    ax.set_title("Where the dev-set points were lost")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "failures.png"), dpi=200)
    plt.close(fig)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("runs", nargs="+", help="LABEL=RUN_DIR pairs (RUN_DIR holds results.json)")
  parser.add_argument("--out", default="research")
  args = parser.parse_args()
  runs = []
  for item in args.runs:
    label, _, path = item.partition("=")
    if not path:
      label, path = os.path.basename(item.rstrip("/")), item
    runs.append(load(label, path))
  write_outputs(runs, args.out)
  print(open(os.path.join(args.out, "runs.md"), encoding="utf-8").read())
  return 0


if __name__ == "__main__":
  sys.exit(main())
