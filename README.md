# VERA: Verified Engineering Reasoning Agent

VERA is an agent harness for Google's [Physical-Engineering's Last Exam (PLE)](https://www.kaggle.com/competitions/physical-engineerings-last-exam) competition. It drives one Google-sponsored model through structural, civil, electrical and mechanical engineering tasks over the PLE serve protocol, and adds the checks a reviewing engineer would apply before a package goes out.

Target model: `google-cloud/gemini-4-neon`. Neon has the best score in every harness column of the PLE hidden-test leaderboard (0.476 to 0.525 mean). Prizes go to the top three scores among entries on the score-vs-cost Pareto frontier, and the highest score is always on that frontier, so VERA optimizes score first and caps cost so it stays competitive for 2nd and 3rd place.

## How it works

```
 evaluator --websocket--> serve.py --> harness.VeraAgent (engine.Agent + VERA layers)
                                            |                     |
                                            | model calls         | exec / read / write / MCP
                                            v                     v
                                 MODEL_BASE_URL (Neon)     task container (+ /tmp/vera/vera_toolkit.py)
```

| Layer | What it does | Switch |
| --- | --- | --- |
| Engine | Streaming model calls, retries with backoff, context compaction, deadline handling, MCP tools (the official `custom-openai` sample, with hook methods, content-free logging and a budget stop) | always on; `VERA_RETRIES` caps retries |
| Workspace briefing | Before the first model call the harness lists the project files, probes the container's programs and Python modules, and works out which paths named in the task do not exist yet | `VERA_BRIEFING` |
| Toolkit | `vera_toolkit.py`, standard-library only, copied to `/tmp/vera/` in the task container: office-file text, spreadsheet cells, IFC summaries, revision grouping (latest vs superseded), emails in date order, dimension-checked unit conversion, deliverable validation | `VERA_TOOLKIT` |
| Engineering prompt | A checking engineer's workflow, discipline checklists chosen from the task's wording, file-format rules, prompt-injection rules | `VERA_PLAYBOOKS` |
| Deliverable gate | A registry of paths and output folders the task names (absolute, quoted, relative, with a confidence level); when the model says it is done, every high and medium entry is checked on disk through the toolkit's JSON report, matched path by path and failing closed (a cut-short, timed-out or incomplete report never passes); missing, empty, invalid or untouched-template files go back to the model; formats that cannot be fully validated (DWG, RVT) are reported as UNVERIFIED | `VERA_GATE_ROUNDS` |
| Review pass | One structured self-review: requirements traced, files re-read from disk, key numbers recomputed by an independent route, hard constraints checked | `VERA_REVIEW_ROUNDS` |
| Budget and loops | Per-task cost from the official price table; the hard cap is checked before every model call from a conservative estimate (no cache hit assumed, tool definitions counted, full output allowance), with a reserve kept for the final summary; failed and retried requests are charged an estimate; reported and estimated cost are logged apart; a cap on total tokens (Stage 2 allows 100M per task, cached input counted here); optional request limit; wrap-up note at the soft cap; repeated identical tool calls flagged | `VERA_COST_SOFT_USD`, `VERA_COST_HARD_USD`, `VERA_FINAL_RESERVE_USD`, `VERA_TOKEN_CAP`, `VERA_MAX_CALLS` |
| Vision | `view_image` renders a PDF page or loads an image for the model; falls back to text if the endpoint refuses images | `VERA_VISION` |
| Model profiles | Output length, compaction point and vision default per model family, so small or self-hosted models are not run with frontier settings; baseline mode always uses the reference engine's settings | `VERA_PROFILE`, `VERA_PRICE_MODEL`; `MAX_OUTPUT_TOKENS`, `COMPACT_AT_TOKENS` override |
| Injection flags | Tool output that reads like instructions to an AI is marked as data before the model sees it | with full mode |

`VERA_MODE=baseline` turns every VERA layer off and runs the reference engine, which gives the E0 baseline for ablations with the same code.

## Security and fair play

- No keys in the repository. The model URL and key come only from the evaluator's `MODEL_*` / `OPENAI_*` variables; `submission.yaml` holds no secrets.
- The only network traffic is the engine's calls to `MODEL_BASE_URL`. No web search, no provider-hosted tools, no package downloads at run time.
- Project files, emails and tool output are treated as untrusted data. The system prompt says so, and suspicious instruction-like text is flagged.
- The harness never reads graders, reference files or its own `artifacts/`, has no task ids, and branches on nothing task-specific. Discipline checklists are chosen from general engineering words only.
- Logs carry tool names and argument sizes only, never argument contents. Provider, MCP and harness errors are logged as a type, a status code and a category, never their text, because providers can echo prompt content. Metrics are counts only (tokens, estimated cost, rounds).
- The harness refuses to send a task to a free API tier that may train on inputs (Google AI Studio, OpenRouter) unless `VERA_TASK_DATA=synthetic`. Use those tiers for the synthetic task only. One exception: `VERA_OPENROUTER_NO_TRAINING=1` allows OpenRouter and sends `provider.data_collection: deny` on every request, so only providers that do not collect prompts are used (local development only).

## Files

| File | Purpose |
| --- | --- |
| `submission.yaml` | Model, build and start commands, VERA settings |
| `serve.py` | WebSocket entry point (`taskbridge.run(harness.solve)`) |
| `harness.py` | VERA layers on top of the engine |
| `engine.py` | Official `custom-openai` engine with hook methods (Apache-2.0, see NOTICE) |
| `taskbridge.py` | Official serve-protocol library; error reports carry the error type only |
| `vera_toolkit.py` | Helper copied into the task container |
| `tests/` | Mocked-model, toolkit, probe and end-to-end tests (standard library `unittest`, no API calls) |
| `examples/2026-12-21-synthetic-beam-task/` | A synthetic engineering task with its own grader, for end-to-end runs |
| `configs/` | Development settings for self-hosted Gemma, AI Studio (synthetic only) and the two ablation arms; no keys |
| `scripts/summarize_runs.py` | Tables and figures for the writeup from `eval/run.py` outputs, with each run's commit and settings |
| `scripts/write_build_info.py` | Run by the install step: records the commit and dirty flag in `BUILD_INFO.json` for the run records |
| `scripts/probe_endpoint.py` | Checks a model endpoint with synthetic prompts: streaming, usage, a full multi-turn tool exchange with thought signatures, effort, images, error recovery (standard library only) |
| `scripts/run_synthetic_task.py` | Runs VERA on the synthetic task against a real endpoint in a namespace jail, then grades it from outside the workspace |
| `docs/` | Progress log, change log and setup steps (`docs/2026-12-21-setup.md`) |

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```

Run them on Linux or in WSL 2. On Windows, tests that write to absolute paths fail because of drive letters.

The tests need no API key and no network. They use the real `openai` and `websockets` packages if installed, and small stand-ins otherwise.

## Check and run with the official kit

From a clone of [google-research/ple](https://github.com/google-research/ple), with this repository next to it as `../ple-vera` (its own git repository, everything committed):

```bash
uv tool install harbor==0.20.0 --with websockets
uv run python -m kit check ../ple-vera --env-file local.env
uv run python eval/run.py ../ple-vera --env-file local.env --tasks wind-diaphragm-shear,lv-cable-sizing
uv run python eval/run.py ../ple-vera --env-file local.env          # all 29 dev tasks, writes artifacts/
uv run python -m kit artifacts ../ple-vera
```

`local.env` lives outside this repository and holds `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` (or your own provider key for local-only runs). For ablations, use `configs/2026-12-21-ablation-baseline.env` and `configs/2026-12-21-ablation-vera.env` with the same model and tasks, and keep each run folder. See `docs/2026-12-21-setup.md` for Gemma on Kaggle and the synthetic task.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
