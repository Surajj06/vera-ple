# Copyright 2026 The VERA authors. Licensed under the Apache License, Version 2.0.
"""Grades the synthetic beam task:

  python3 check_answer.py SUBMISSION_FOLDER [--inputs ORIGINAL_INPUTS_FOLDER]

Prints one line per check and exits 0 only when every check passes. The
expected values come from the closed-form formulas for a simply supported
beam, computed from the ORIGINAL inputs (by default the inputs folder next to
this script), never from the submission's own copy, which the agent could
have changed. Run it after the agent has finished, from outside the agent's
workspace.
"""
import json
import os
import sys


def expected(beam):
  L, w, P = beam["span_m"], beam["uniform_load_kN_per_m"], beam["point_load_kN"]
  a = beam["point_load_position_m"]
  E = beam["elastic_modulus_GPa"] * 1e6  # kN/m2
  I = beam["second_moment_of_area_m4"]
  b = L - a
  r_left = w * L / 2 + P * b / L
  r_right = w * L / 2 + P * a / L
  # maximum moment: under the point load for a midspan load
  m_max = max(r_left * x - w * x * x / 2 - (P * (x - a) if x > a else 0)
              for x in [i * L / 2000 for i in range(2001)])
  # midspan deflection: uniform load plus point load (general position)
  x = L / 2
  d_w = 5 * w * L ** 4 / (384 * E * I)
  if a >= x:
    d_p = P * (L - a) * x * (L * L - (L - a) ** 2 - x * x) / (6 * E * I * L)
  else:
    d_p = P * a * (L - x) * (L * L - a * a - (L - x) ** 2) / (6 * E * I * L)
  delta = (d_w + d_p) * 1000
  limit = L * 1000 / 360
  return {"reaction_left_kN": r_left, "reaction_right_kN": r_right,
          "max_shear_kN": max(r_left, r_right), "max_moment_kNm": m_max,
          "midspan_deflection_mm": delta, "deflection_limit_mm": limit,
          "deflection_ok": delta <= limit}


def main(folder, inputs):
  with open(os.path.join(inputs, "beam.json")) as handle:
    want = expected(json.load(handle))
  failures = 0
  try:
    with open(os.path.join(folder, "outputs", "beam_check.json")) as handle:
      got = json.load(handle)
  except (OSError, ValueError) as exc:
    print(f"FAIL  outputs/beam_check.json unreadable: {type(exc).__name__}")
    return 1
  for key, value in want.items():
    have = got.get(key)
    if isinstance(value, bool):
      ok = have is value
    else:
      ok = isinstance(have, (int, float)) and abs(have - value) <= max(0.01 * abs(value), 0.05)
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {key}: got {have!r}, expected {value:.4g}" if not isinstance(value, bool)
          else f"{'PASS' if ok else 'FAIL'}  {key}: got {have!r}, expected {value!r}")
  memo = os.path.join(folder, "outputs", "beam_check.md")
  memo_ok = os.path.isfile(memo) and len(open(memo, encoding="utf-8").read().split()) >= 30
  failures += not memo_ok
  print(f"{'PASS' if memo_ok else 'FAIL'}  outputs/beam_check.md has a memo of 30+ words")
  print(f"{len(want) + 1 - failures} of {len(want) + 1} checks pass")
  return 0 if failures == 0 else 1


if __name__ == "__main__":
  args = sys.argv[1:]
  inputs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
  if "--inputs" in args:
    at = args.index("--inputs")
    inputs = args[at + 1]
    args = args[:at] + args[at + 2:]
  if len(args) != 1:
    print(__doc__)
    sys.exit(2)
  sys.exit(main(args[0], inputs))
