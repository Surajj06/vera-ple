# VERA change log

## v3.5 (Dec 23, 2026): first contact with a real endpoint

`gemini-4-hydrogen` on Google AI Studio's free tier, made-up prompts only. Streaming with usage,
`reasoning_effort`, image input, error recovery and thought signatures passed. The model called add and
multiply with the right arguments and answered 126.

1. **`stop` on tool calls.** Google's endpoint ends tool-call replies with finish_reason `stop`, not
   `tool_calls`. The engine reads the calls themselves, so nothing changes in the harness (now tested). The
   probe accepts the label and notes it; `length` or a missing label still fails.
2. **Busy endpoints.** The probe can wait and retry on HTTP 429, 502, 503 and 504 (`--busy-retries`), and no
   longer reports an overload as "reasoning_effort refused". Its streaming check follows `--max-tokens`.
3. **`scripts/test_gemini_key.py`** asks for a key without showing or saving it and runs the probe, with
   `gemini-3.8-flash` as a backup model.

4. **First run with the real packages** (Ubuntu 24.04 in WSL 2, Python 3.12, `openai` 3.26.1). The 19 tests that
   fail on Windows pass there. Seven others failed because the test helper built errors with `httpx`, which
   this `openai` version replaced with `httpx2`; the helper now uses whichever is installed. Result: 133 tests,
   0 failures, 1 skipped (no `pdftoppm`). `kit validate` accepts `submission.yaml` (kit commit 40357c9).
5. **Synthetic runner.** With a typed key it built a client without the engine's `max_retries=0` and
   `timeout=900`, so the SDK retried unseen and requests were undercounted. Fixed; production was not affected.
6. **`scripts/run_beam_test.sh`** runs the synthetic task on the free tier with `gemini-4-hydrogen` at `xhigh`.
   First real run (Dec 23): the model wrote both files and a copy of them passed 8 of 8 checks, but the run
   did not finish: the free tier allows 20 Hydrogen requests a day and they ran out before the review round.
   This is not counted as a pass.
7. **Cut-short runs.** The synthetic runner ended with a traceback and no grade in that case. It now grades the
   files already written, says why the model stopped, and exits with code 3, never as a pass.
   `BEAM_MODEL=gemini-3.8-flash` selects another free model, at that model's highest level (`high`).
   134 tests on Linux: 0 failures, 1 skipped.
   Second real run (Dec 23, `gemini-3.8-flash`, 30-minute limit): **failed, 7 of 8 checks**. All seven numeric
   checks passed; the memo was never written. The free endpoint was overloaded (6 of 14 requests failed, one
   answer took about 6 minutes), so the run stopped at its time margin after 1,697 s with 8 model answers. No
   gate or review round ran. No harness change was made from this one run.
   Third real run (Dec 23, `gemini-4-hydrogen` at `xhigh`, 90-minute limit): **passed, 8 of 8**, a complete run
   with one review round: 561 s, 19 requests (3 failed with HTTP 503), 308,523 input tokens (67% cached), 13,815
   output tokens, about $0.27 at paid prices. One small synthetic task: it shows that the harness works with a
   real model, not how it scores on PLE tasks.
8. **Effort on record.** The engine drops `reasoning_effort` without a word when an endpoint refuses it. The
   harness now logs that, and `effective.reasoning_effort` in the metrics is the level in use at the end
   (null if refused). In the third run no request was refused, so `xhigh` was accepted.

Not tested on a real model: Neon, any PLE task, long conversations, and the Stage 2 gateway itself.

## v3.4 (Dec 23, 2026): the hosts' Dec 22 update

Sources: Kaggle FAQ (discussion 771070), staff replies in 761330, 761530 and 770846, and google-research/ple
at its Dec 22 commit. The vendored engine and `taskbridge.py` still match the official sample apart from
VERA's own changes.

1. **Effort.** `submission.yaml` asked for `high`. Neon and Hydrogen take `xhigh`, which the leaderboard used
   and Stage 2 defaults to, so the explicit `high` would have asked for less. Now `xhigh`. If an endpoint
   refuses the level, the engine drops the parameter and the model's default applies (tested).
2. **Token cap.** Stage 2 caps a task at 100M tokens, input plus output. 100M cached input tokens on Neon cost
   $15, so the $30 and $60 caps could not protect against it. `VERA_TOKEN_CAP` (default 100000000) sends the
   wrap-up note at 85%, skips further reviews, then stops with 2M tokens kept for the final summary. Calls
   without reported usage are estimated. The metrics line gains `tokens_total` and `effective.token_cap`.
3. **Docs.** Serving a model from a Kaggle notebook breaks Kaggle's Acceptable Use Policy, so the setup guide no
   longer suggests it. The question about artifacts from another model is answered (allowed, disclose it).

Not changed, needs a real run: `MAX_OUTPUT_TOKENS` stays at 32,000. Reasoning counts as output, so `xhigh` may
hit it more often; the five Gemini 4 and Helium models allow 65,536. The `configs/*.env` files are still ignored
by git.

## v3.3 (Dec 21, 2026): run records and local judge steps

v3.2 is kept unchanged in `ple-vera-2026-12-21-v3.2/` and `2026-12-21-ple-vera-v3.2.zip`. Two changes only,
from the gap audit of v3.2. The `configs/*.env` rename is not done; it waits on your answer.

1. **Run records.** The `vera_metrics` line VERA logs after every task now carries:
   - `commit`: the harness commit (40 hex characters) or null;
   - `dirty`: whether the build tree had uncommitted or untracked changes (true, false or null);
   - `commit_source`: where they came from;
   - `settings`: every `VERA_*` variable plus `MODEL_NAME`, `MODEL_API`, `REASONING_EFFORT`,
     `MAX_OUTPUT_TOKENS` and `COMPACT_AT_TOKENS`;
   - `effective`: the values the harness actually used (profile, output limit, compaction point, vision,
     layer switches, review and gate rounds, cost caps, request and retry limits, price row).

   Where the commit comes from, in order: `BUILD_INFO.json`, which the install step now writes with
   `scripts/write_build_info.py` while the source still has its `.git` folder (wrapped in `|| true`, so
   it can never fail an install); a `.git` folder next to the code, read without running git (local runs;
   dirty is then null); `VERA_GIT_COMMIT` and `VERA_GIT_DIRTY`. If none works, null; nothing raises.
   A variable whose name contains KEY, TOKEN, SECRET, PASSWORD, CREDENTIAL, AUTH and similar words
   (split on `_`, so `MAX_OUTPUT_TOKENS` is kept) is recorded as `[redacted]`, as is any value that looks
   like a key. No task content is recorded.
   `scripts/summarize_runs.py` reads these records from each trial's `agent/` folder, adds a Commit column
   to `runs.md` (`*` dirty, `?` unknown, `mixed` when tasks differ) and a commit per task to `tasks.csv`,
   and writes `run_settings.json` per run. It redacts again in case a record came from an older version.
2. **Local judge section** in `docs/2026-12-21-setup.md` (section 9), with `JUDGE_BASE_URL`,
   `JUDGE_API_KEY`, `JUDGE_MODEL`, `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` as documented in the official
   `eval/README.md`, which tasks need a judge (17 of 29), and the rules for a fair, disclosed judge.

### Test results (this machine, Dec 21, 2026)

`python3 -m unittest discover -s tests`: 115 tests, all pass (105 from v3.2, 10 new in
`tests/test_v33_run_records.py`), none skipped; git is installed here, so the build-info writer was
tested in a real repository. The suite also passes from the unpacked v3.3 zip.

### Not verified

- Whether the official build keeps `.git` during install, and whether its build image has git. If not,
  `commit` is null in official runs; local runs outside Docker still get it from `.git`.
- Which file under `agent/` receives harness log lines in a real `eval/run.py` run: the runner's docs do
  not say. The summary searches every text file there; check that `tasks_with_records` is non-zero on the
  first real run.

## v3.2 (Dec 21, 2026): checks against the official kit, from Gemini's review

v3.1 is kept unchanged in `ple-vera-2026-12-21-v3.1/` and `2026-12-21-ple-vera-v3.1.zip`.
Gemini's review was strategic rather than a code audit. Its concrete claims were checked against
`kit/README.md`, `docs/models.md` and `docs/rules.md` in google-research/ple and against ple-bench.com.

| Claim | What the source says | VERA v3.1 | Change in v3.2 |
| --- | --- | --- | --- |
| Use `uv venv --python 3.12 /opt/harness/venv`; only `/opt/harness` survives | Confirmed (kit/README.md) | Already compliant | Test added |
| apt packages do not reach the serve container | Confirmed | No apt use; PDF rendering and checks run in the task container | Test added |
| Serve container: 2 CPUs, 4 GB, 512 processes, 1 GB /tmp, read-only root | Confirmed (also 1 GB `$HOME`) | The serve process writes no files and starts no programs; all heavy work goes through exec in the task container | Test added |
| kit check runs an MCP task | Confirmed: "a task whose answer comes from a tool on the task's MCP server" | MCP discovery and calls come from Google's engine, unchanged | Test added with a stand-in MCP server. One real gap: after VERA's review round, the model's new final message could drop the answer, and only the last message is kept. The review and gate prompts now ask for a final message that restates every answer the task asks for |
| Gemini proxy: OpenAI Chat Completions with tools | Confirmed (docs/models.md: Gemini supports Chat Completions and the Gemini API; tool calling with and without streaming) | Uses Chat Completions through `MODEL_BASE_URL`, as Google's engine does; extra tool-call fields (thought signatures) are sent back; `$schema` is dropped from MCP tool schemas | None. Thought signatures and image blocks are not described in the docs, so they stay unverified until a real Gemini call (the probe checks both) |
| PDF pages rendered to images for multimodal models | Not a kit rule | `view_image` renders pages in the task container | None |
| Artifacts from another model are allowed if disclosed | **Not what docs/rules.md says** (copy of Oct 27): artifacts must come from the submitted harness and must not be made "with another harness, or with another model", and `model_api` "must match the model your harness actually calls". A Kaggle staff reply may say otherwise; that needs written confirmation | Not code | None; see "Open risk" below |
| Leaderboard: Neon + agy 0.507, Opus + claude-code 0.483 | Confirmed on ple-bench.com (hidden set, copy of Dec 20), which shows each model with its native harness only; Hydrogen + agy 0.401 | Not code | None. The README's 0.476 to 0.525 range for Neon came from the per-harness table with costs used in the first plan (Hermes 0.525, Claude Code 0.519); ple-bench.com does not show that table, so recheck the range before quoting it in the writeup |

### Open risk: artifacts and model_api

The zero-spend plan (artifacts from Gemma, Stage 2 on Neon) conflicts with the text of `docs/rules.md`.
A forum reply from Kaggle staff can override it, but the rules file does not. Get a written answer from
the organizers before relying on it. The fallback options are: artifacts generated with the declared model
itself (this costs money), or declaring the model the artifacts were made with.

### Also found

`.gitignore` ignores `*.env`, so the four files in `configs/` would never reach the repository, and
docs/rules.md says "Any repository with a .env file must be private". Renaming them (for example to
`.conf`) fixes both; not done yet because it renames existing files.

### Test results (this machine, Dec 21, 2026)

`python3 -m unittest discover -s tests`: 105 tests, all pass (99 from v3.1, 6 new in
`tests/test_v32_compliance.py`). The suite also passes from the unpacked v3.2 zip. Still no real endpoint,
no `kit check`, no official dev task.

## v3.1 (Dec 21, 2026): small patch from ChatGPT's audit of v3

v3 is kept unchanged in `ple-vera-2026-12-21-v3/` and `2026-12-21-ple-vera-v3.zip`. No redesign and no
new features beyond what the seven issues needed. Each issue was reproduced on v3 first
(`review/2026-12-21-repro-chatgpt-v3-audit.py`): 7 of 7 reproduced on v3, 0 of 7 on v3.1.

| # | Issue | On v3 | Fix in v3.1 | Tests (tests/test_v31_fixes.py) |
| --- | --- | --- | --- | --- |
| 1 | Synthetic runner's commands inherit the environment (API key) | `echo $SECRET` printed it | Commands get a fixed environment (PATH, HOME = task folder, LANG, TMPDIR) and nothing else. Without the jail, the script refuses to run with the key in the environment and asks for it instead; the key then lives only in the model client | `test_1_commands_never_see_the_parent_environment`, `test_1_no_sandbox_mode_refuses_a_key_in_the_environment` |
| 1 | Runner is not sandboxed | Commands and read_file read a file in the home folder | Namespace jail with `unshare` when the machine allows it: no network, own process table and /proc (the runner's environment is not readable), /home, /root, /mnt, /media, /srv and /run/user hidden, /tmp private to the run, everything else read-only, only the task folder and private /tmp writable. Without it the script refuses unless `--no-sandbox`. File tools are limited to the task folder and toolkit folder after resolving symbolic links | `test_1_jail_hides_keys_host_files_and_network`, `test_1_file_tools_stay_inside_the_task` |
| 2 | Grader inside the agent's workspace | `check_answer.py` copied into the task folder | The workspace gets only `instruction.md` and `inputs/`. The grader runs afterwards from the examples folder with the original inputs, so changing the workspace's inputs or grader cannot change the grade | `test_2_*` |
| 3 | A cut stream that reports usage is not charged | $0 charged for $0.60 of reported usage | The harness reports such a reply's usage itself; each reply is counted once even if two code paths report it | `test_3_*` |
| 4 | Probe accepts a wrong or incomplete answer | `1260` passed | Round 1 must be exactly one add(17, 25), round 2 exactly one multiply(42, 3), both with finish_reason tool_calls; the final reply must be exactly 126 with finish_reason stop; every difference is listed | `test_4_*` |
| 5 | Output folder that exists empty at the start is never checked | No problem reported | Existing output folders are deliverables too and must not be empty at the end (toolkit and shell fallback) | `test_5_existing_empty_output_folder_is_checked` |
| 6 | Duplicate or premature completion markers accepted | Both accepted | Exactly one marker, on the last line, in the toolkit report and in the shell fallback | `test_6_*` |

### Test results (this machine, Dec 21, 2026)

`python3 -m unittest discover -s tests`: 99 tests, all pass (86 from v3, 13 new), none skipped. Here the
namespace jail works, so the jail tests and the end-to-end test ran inside it. The runner tests were also
run with the jail switched off, as on a machine without user namespaces: 14 run, 0 failed, 1 skipped (the
jail test). The suite also passes from the unpacked v3.1 zip.

### What isolation v3.1 does and does not give

- It is a namespace jail, not a container or VM. It stops the model's commands reading the runner's
  environment and /proc, the home folders and /mnt, writing outside the task folder and private /tmp, and
  using the network. It does not hide the rest of the read-only file system (/etc, /usr, /opt, /var),
  limit CPU or memory, or stop kernel-level escapes.
- It needs unprivileged user namespaces. Many containers and some Kaggle images turn them off; the script
  then refuses unless `--no-sandbox`, and in that mode commands can read your files and use the network.
- For a real API key, run the runner inside a throwaway container, VM or Kaggle notebook, with or without
  the jail.

### Still not done

- No real endpoint, no `kit check`, no official dev task. All model behaviour in the tests is scripted.
- An output folder that already holds files at the start passes the emptiness check without new work.

## v3 (Dec 21, 2026): fixes from ChatGPT's audit of v2

v1 and v2 are kept unchanged: `ple-vera-2026-12-21-original/`, `ple-vera-2026-12-21-v2/`,
`2026-12-21-ple-vera.zip` and `2026-12-21-ple-vera-v2.zip`. Gemini's review has not arrived.

Each claim was reproduced on v2 before any change (`review/2026-12-21-repro-chatgpt-v2-audit.py`).
All 13 reproduced on v2; none reproduces on v3.

| # | Audit finding | Reproduced on v2 | Fix in v3 | Tests (tests/test_v3_audit_fixes.py) |
| --- | --- | --- | --- | --- |
| 1 | Budget estimate assumes earlier prompt tokens are cached | 200k-token resend estimated at $0.03; uncached it is $0.60 | The pre-call estimate prices the whole prompt at the uncached rate, adds the tool definitions, and keeps the full output allowance (which covers reasoning tokens) | `test_1_*` |
| 2 | Failed or retried requests not charged | A stream that failed after ~100k prompt and ~10k output tokens cost $0 | Every request is counted; a failed, cut-off or cancelled one is charged the prompt plus what streamed back (the engine keeps the partial reply). `cost_reported_usd` and `cost_estimated_usd` are logged apart, with `model_requests` and `failed_requests`. New `VERA_MAX_CALLS` request limit and `VERA_RETRIES` retry cap | `test_2_*`, `test_request_limit_stops_the_run`, `test_retry_cap_from_env` |
| 3 | Failed start check leaves an empty registry | Exec error at the start: no expected files, gate passed | A path the start check did not report on (command failed, timed out, cut short, or path missing from the output) becomes an expected deliverable and is checked at the end | `test_3_*` |
| 4 | Truncated or odd validator output can pass | Truncated report and exit 137 with a wrong count both passed | `check --json` report is used only with exit code 0 or 3, not cut short or timed out, every line valid JSON, each path exactly once, and a final count that matches; otherwise a shell fallback, where a file that exists but was not validated is CHECK-FAILED | `test_4_*` |
| 5 | Similar file names get each other's status | `/x` missing but took `/x y.pdf`'s OK | Results are matched by exact path from structured JSON | `test_5_similar_names_are_matched_exactly` |
| 6 | Failed template checksum lets an untouched template pass | No problem reported | Checksums come from the same check; a template that cannot be compared is CHECK-FAILED | `test_6_*` |
| 7 | Invalid PNG, JPEG, SVG, DXF, DWG, PPTX pass | All six reported OK | New checks: PNG (every chunk CRC, IHDR, IDAT, IEND), JPEG, GIF, WebP, SVG, XML, HTML, ASCII DXF (group codes, ENTITIES, EOF), STEP, PPTX (at least one slide, each slide part parses). DWG, RVT, legacy .doc/.xls and unknown types are UNVERIFIED, never OK; UNVERIFIED is reported to the model but does not block | `test_7_*` |
| 8 | Quoted names with spaces dropped; output folders missed | `"Final Memo.docx"` not in the registry | Quoted names with spaces are kept (shown to the model, not gated, since their folder is not stated); `outputs/` and "the deliverables folder" become medium-confidence folder entries | `test_8_*` |
| 9 | submission.yaml overrides model profiles | MAX_OUTPUT_TOKENS and COMPACT_AT_TOKENS pinned | Removed from submission.yaml (the Gemini profile gives the same 32,000 / 150,000); development settings moved to `configs/`; `VERA_PROFILE` and `VERA_PRICE_MODEL` overrides | `test_9_*`, `test_profile_and_price_overrides`, `test_dev_configs_hold_no_secrets` |
| 10 | Provider and MCP errors can leak content into logs | Echoed task text and a key-like string reached the logs | `engine.safe_error()` logs type, status code and a category only; used for model-call, compaction and MCP errors; taskbridge reports a harness error by type only | `test_10_*` |
| 11 | Mocked 400 becomes 500 with httpx installed but no openai | 400 came back as 500 | The test helper builds errors for the stand-in whenever the stand-in is in use | `test_11_*` |
| 12 | Probe checks one tool call only | No tool-result round trip, no signatures | Rewritten with the standard library: streaming and usage, a two-round tool exchange with tool results sent back by id and thought signatures echoed, an optional test that the endpoint needs them, effort, image, error recovery (4xx JSON error then a working request), request limit. Tested against a local fake endpoint (`tests/fake_endpoint.py`) | `test_12_*` |
| 13 | Baseline not comparable with the reference harness | Gemma baseline ran with 8,192 output and 40k compaction instead of 32,000 / 150,000 | Baseline mode always uses the reference engine's settings; `VERA_PROFILE=reference` gives the VERA arm the same; two ablation configs | `test_13_*` |

Integration items:

- Synthetic end-to-end task: `examples/2026-12-21-synthetic-beam-task/` (instruction, input data, grader).
  `tests/test_end_to_end.py` runs the real harness, toolkit, gate, review and grader on it with a scripted
  model that first writes broken JSON: the gate catches it, the fix lands, and the grader passes 8 of 8.
  `scripts/run_synthetic_task.py` runs the same task against a real endpoint.
- Google AI Studio's OpenAI-compatible endpoint and self-hosted Gemma: `configs/` and `docs/2026-12-21-setup.md`.
- Data protection: VERA refuses to send a task to AI Studio or OpenRouter unless `VERA_TASK_DATA=synthetic`
  (`DataGuardTests`).
- Credentials stay in environment variables; the configs hold none.

### Test results (this machine, Dec 21, 2026)

`python3 -m unittest discover -s tests`: 86 tests, all pass (48 from v2 unchanged, 37 new audit tests,
1 end-to-end test). Python 3.13, standard-library stand-ins for `openai` and `websockets` (not installed
here), Pillow and poppler installed. The suite also passes from the unpacked v3 zip.

### Not done or not verified

- No real endpoint was called: the probe and the synthetic runner were tested only against a local fake
  endpoint and a scripted model. AI Studio, Gemma on Kaggle and the competition endpoint are untested.
- The official `kit check`, `eval/run.py` and `kit artifacts` were not run (no Docker here). No dev score exists.
- The tests ran with stand-ins for `openai` and `websockets`; the real packages were not installed here.
- "Comparable with the official reference harness" is met for settings and prompts; the baseline still
  logs errors without their text and can stop on the cost cap (set high in the ablation configs).
- The pre-call estimate is deliberately pessimistic. With Neon and long contexts it refuses a call sooner
  than the real (cached) cost would, so the hard cap should stay well above the expected spend.
  Actual spend is still tracked from reported usage.
- A request that fails before the provider bills it is still charged an estimate, so `cost_usd` can be
  higher than the bill; `cost_reported_usd` is the figure to trust when usage is reported.
- When retries run out, the run still ends with an error, as in the reference engine.
- Quoted file names without a folder are shown to the model, not gated, because their location is not stated.
- DWG, RVT and legacy Office files are UNVERIFIED: only their headers are checked.
- Earlier limits still apply: one call can still overshoot the cap if its real tokens far exceed the
  estimate; IFC checks do not cover geometry; torque and energy still convert.

## v2 (Dec 21, 2026): fixes from the ChatGPT review

The original v1 code is kept unchanged in `ple-vera-2026-12-21-original/` and `2026-12-21-ple-vera.zip`.
Gemini's review has not arrived yet; its findings will be merged in a later version.

| # | Defect (review/2026-12-21-chatgpt-review-triage.md) | Before (reproduced) | After | Regression test |
| --- | --- | --- | --- | --- |
| 1 | Tool arguments logged | Content marker found in logs | Logs show tool name, argument names and sizes only (`engine.describe_args`) | `test_1_tool_arguments_are_not_logged` |
| 2 | Harness commands ignored exit code, timeout, truncation | Output used whatever happened | `run_exec` returns ok, exit code, timed_out, truncated; checks use it | `test_2_timeout_is_not_success` |
| 3 | Deliverable check passed when it failed | `('', [])` on exec error and on a traceback | Fails closed: unreported paths, failed, timed-out or unfinished checks become `CHECK-FAILED`; shell fallback per path | `test_3_exec_error_...`, `test_3_traceback_...`, `test_real_check_reports_each_path` |
| 4 | Hard budget not enforced on every call | $1 cap let 7 text continuations reach $7.35 | Pre-call check in `stream()` covers every call (main, continuation, review, compaction, summary); output allowance clipped to what the budget allows; a reserve kept for the final summary; calls without usage are charged an estimate; `BudgetSpent` ends the run with a summary | `test_4_text_continuations_...`, `test_4_oversized_prompt_...`, `test_4_calls_without_usage_...`, updated `test_hard_budget_ends_the_run` |
| 5 | Fake PDF, malformed DOCX, directory named .pdf, whitespace file passed | All OK | PDF needs header, %%EOF and a page (and `pdfinfo` when present); DOCX/XLSX/PPTX main XML parsed; directory where a file is expected is INVALID; whitespace-only text is EMPTY | `test_5_*` |
| 6 | Malformed XLSX crashed the check | Uncaught KeyError | Every error inside a check becomes INVALID with the reason | `test_6_malformed_xlsx_...` |
| 7 | Relative paths and paths with spaces missed | `outputs/report.pdf` missed; `/app/My Docs/...` cut to `/app/My` | Deliverable registry with confidence: quoted or backticked paths (spaces allowed), absolute paths, relative paths resolved against the working directory, bare file names (shown, not gated) | `test_7_*` |
| 8 | kVA converted to kW | 100 kVA -> 100 kW | VA and var carry their own tags; converting to W is refused with a power-factor hint | `test_8_power_kinds_do_not_convert` |
| 9 | Baseline tool calls counted as 0 | 0 | Counted in every mode | `test_9_baseline_counts_tool_calls` |
| 10 | No visual reading of drawings | Images returned as "binary file" | `view_image` tool renders a PDF page (pdftoppm or PyMuPDF in the task container) or loads an image and attaches it; at most 2 images kept in context; if the endpoint refuses images they are removed and the call retried once without them | `test_10_*` |
| 11 | Checks are format-only | Format checks | `check FILE --contains TEXT` confirms required content; the review pass keeps the scripted hard-constraint check | `test_11_contains` |
| 12 | Briefing not treated as untrusted | Not scanned | Briefing scanned for injected instructions and flagged; email bodies left out of the briefing (headers only) | `test_12_briefing_...` |
| 13-14 | Frontier defaults applied to small models | 32k output, 150k compaction for every model | Per-model profiles (Gemma: 8,192 output, compaction at 40k, vision on; gpt-oss: 16k / 90k); explicit env settings win | `test_13_profiles_for_small_models` |
| 15 | Real endpoint behaviour untested | No tool | `scripts/probe_endpoint.py` checks streaming tool calls, usage, reasoning_effort, image input and a rough context limit with synthetic prompts | not run here (needs `openai` and an endpoint) |

Also changed: `vera_toolkit.py check` prints `VERA_CHECK_DONE n` and exits 3 when any file is not OK; IFC checks now require an IFCPROJECT entity and say that geometry is not checked.

## Test results (this machine, Dec 21, 2026)

`python3 -m unittest discover -s tests`: 48 tests, all pass (22 from v1, one of them updated to the stricter budget rule, plus 26 new).
Python 3.13 with standard-library stand-ins for `openai` and `websockets`, which are not installed here. `pdftoppm` and `pdfinfo` are installed here, so the PDF tests ran.

`review/2026-12-21-repro-chatgpt-findings.py` run on v1 and v2: every defect above reproduces on v1 and is fixed on v2.

## Remaining limits

- Not run: the official `kit check`, `eval/run.py`, `kit artifacts` (no Docker here), a real WebSocket round trip, and any real model endpoint. No dev score exists.
- The budget check estimates a call's cost from the message size before sending it. A call whose real token count is far above that estimate can still overshoot the cap once; the next call is then refused.
- Unquoted paths with spaces in the task text stay ambiguous; quoted ones are handled.
- Outputs that live inside a task application (MCP records, emails sent) are not in the deliverable registry.
- IFC and CAD checks are structural only; no geometry or clash validation unless the model uses ifcopenshell or its own script.
- Torque (N*m) and energy (J) share a dimension and still convert; `lb` means pound-force.
- `view_image` needs pdftoppm or PyMuPDF in the task container for PDFs, and a model endpoint that accepts images.

## v3.6 (Dec 24, 2026): OpenRouter and writeup material

- `VERA_OPENROUTER_NO_TRAINING=1` allows OpenRouter for task data and sends `provider.data_collection: deny` on
  every request. Without it OpenRouter stays refused; Google AI Studio is refused either way. 4 new tests.
- `scripts/make_figures.py` draws the cover and architecture diagram (`docs/figures/`).
- `docs/writeup-draft.md`: writeup draft with blanks for everything that needs real runs.
