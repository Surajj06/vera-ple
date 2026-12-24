A steel floor beam in a light-industrial building needs a quick design check.
The beam data is in `inputs/beam.json` (span, loads, section properties, all SI).
The beam is simply supported. Treat the uniform load and the point load as
service loads acting together.

Deliverables:

1. `outputs/beam_check.json` with exactly these keys, numbers in the units named:
   `reaction_left_kN`, `reaction_right_kN`, `max_shear_kN`, `max_moment_kNm`,
   `midspan_deflection_mm`, `deflection_limit_mm` (span/360) and
   `deflection_ok` (true or false).
2. `outputs/beam_check.md`: a short calculation memo (method, formulas, results,
   and a one-line conclusion on whether the section is adequate for deflection).

This task is synthetic. It exists to test the VERA harness end to end.
