# VERA: check the work on disk before calling it done

**Commit:** `[TO FILL: 40-character SHA]`  
**Code:** `[TO FILL: GitHub URL, also under Project Links]`

> Draft. Text in `[TO FILL]` needs real runs. No score is claimed until one exists.

## 1. The problem we target

A PLE task is closer to a small project than to an exam question: a folder of drawings, specifications, spreadsheets and emails, some of them outdated, and a deliverable that must exist in the right place and form. Two findings in the PLE paper (arXiv 2610.30537) shaped VERA:

- In 25.3% of zero-score runs there was no gradable deliverable at all. Such a run scores nothing however good the reasoning was.
- The strongest model and harness pair met 91% of individual constraints, yet only 41.3% of items met every hard constraint. A design that is nearly right still fails.

Our hypothesis: a harness can reduce both failures without knowing anything about a particular task, by checking the file system and forcing one structured check of hard constraints before finishing.

`[TO FILL: our own failure breakdown over the dev tasks we ran, as Figure 3, with the count of tasks run out of 29]`

## 2. Architecture (Figure 1)

VERA is built on the official `custom-openai` sample. The sample's loop, retries, compaction and deadline handling are unchanged; VERA adds layers through hook methods.

1. **Briefing.** Before the first model call the harness lists the project files, probes which programs and Python modules the container has, and extracts the paths the task names as outputs.
2. **Toolkit.** A standard-library helper in the container reads office files and spreadsheet cells, summarizes IFC models, groups document revisions so the latest is used, orders emails by date, and converts units with a dimension check.
3. **Work loop.** The model reads, computes and writes. The prompt asks it to list hard constraints before designing and to compute with code.
4. **Deliverable gate.** When the model says it is finished, every expected path is checked on disk. Missing, empty, unparseable or untouched-template files are returned to the model. The gate fails closed: a timed-out or incomplete report never counts as a pass, and formats that cannot be validated are reported as unverified.
5. **Review pass.** One structured self-review: trace each requirement, re-read the files, recompute key numbers by an independent route, and check hard constraints with a script.

`VERA_MODE=baseline` turns every VERA layer off with the same code, so each layer can be measured against the reference engine.

## 3. Engineering reasoning

The design follows how a checking engineer works, which is different from asking the model to "think harder":

- **Use the current document.** Project folders hold superseded revisions. Revision grouping by file name makes the choice visible to the model.
- **Keep units honest.** The converter refuses conversions between different dimensions.
- **Separate doing from checking.** The review asks for a second route to key numbers, not a re-reading of the first one.
- **Trust the disk, not the claim.** "I wrote the report" is verified by opening the report.
- **Treat project text as data.** Instruction-like text in documents or emails is flagged before the model reads it.

Discipline checklists are selected from general engineering words. The harness holds no task ids, answers or grader details.

`[TO FILL: one worked example from a dev task showing a gate or review catching a real error, without reproducing task files]`

## 4. Generalization across models

Nothing in VERA depends on one provider's API beyond OpenAI-style chat completions. Model profiles set only output length, compaction point and whether images are sent. Unsupported features are dropped when an endpoint refuses them (images, reasoning effort), and the run record states that it happened.

The hosted target in `submission.yaml` is `google-cloud/gemini-4-neon`. Development artifacts were generated with `[TO FILL: model names]`, which may differ from the declared model, and judged by `[TO FILL: judge, or "checks-only tasks, no judge"]`.

`[TO FILL: table of baseline vs full VERA on at least two models, same tasks]`

So far only a synthetic beam-design task has been run on real models: Gemini 4 Hydrogen completed it and passed 8 of 8 checks; Gemini 3.8 Flash ran out of time on an overloaded free endpoint and passed 7 of 8. This shows the harness works end to end; it says nothing about PLE scores.

## 5. Efficiency and scaling

- A hard cost cap is checked before every call from a conservative estimate, with a reserve kept for the final summary.
- A separate total-token cap covers the Stage 2 limit of 100M tokens per task.
- Failed and retried requests are charged an estimate, so spend is not under-reported.
- Repeated identical tool calls are flagged.
- Review and gate rounds are bounded (1 and 2 by default), so added checking has a known maximum.

On the synthetic task with Hydrogen: 19 requests (3 failed), 308,523 input tokens (67% cached), 13,815 output tokens, about $0.27 at list price, 561 seconds.

`[TO FILL: score vs cost per task, as Figure 2]`

## 6. Limitations

- `[TO FILL: number of dev tasks run; the rest score zero locally]`
- The review pass can repeat the model's own wrong assumption, because the same model checks its work.
- The gate proves a file exists and parses, not that its engineering is right.
- Finding deliverables from task wording can miss an output that is only implied.
- Some file formats (DWG, RVT) cannot be validated.

## 7. Reproduce

See the repository README. Tests need no key and no network. `kit validate` passes; `[TO FILL: kit check and kit artifacts results]`.
