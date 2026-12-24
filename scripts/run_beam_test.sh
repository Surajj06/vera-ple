#!/usr/bin/env bash
# The synthetic beam task, start to finish, on Google AI Studio's free tier.
# Asks for the key and keeps it in memory only. Sends no PLE data.
#   bash scripts/run_beam_test.sh                            gemini-4-hydrogen
#   BEAM_MODEL=gemini-3.8-flash bash scripts/run_beam_test.sh
# The free tier allows few requests a day, counted per model (20 for Hydrogen on
# Dec 23, 2026); one run needs about 10.
# Needs the environment from docs/2026-12-21-setup.md in ~/.venvs/vera.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
unset MODEL_API_KEY OPENAI_API_KEY
set -a
. configs/2026-12-21-dev-aistudio-synthetic.env
MODEL_NAME="${BEAM_MODEL:-gemini-4-hydrogen}"
MODEL_BASE_URL="${BEAM_BASE_URL:-$MODEL_BASE_URL}"
VERA_PRICE_MODEL="${BEAM_PRICE_MODEL:-$MODEL_NAME}"
# each model's highest level (docs/models.md in google-research/ple)
case "$MODEL_NAME" in
  gemini-4-neon|gemini-4-hydrogen|gemini-helium) REASONING_EFFORT=xhigh ;;
  *) REASONING_EFFORT=high ;;
esac
# the free tier limits requests per minute: wait up to 230 s in all per call
VERA_RETRIES="${BEAM_RETRIES:-5}"
VERA_MAX_CALLS=60
set +a
echo "Beam test on $MODEL_NAME. Lines saying 'again in ..s' mean Google is busy; just wait."
"${VERA_PYTHON:-$HOME/.venvs/vera/bin/python}" scripts/run_synthetic_task.py --keep "$@"
code=$?
echo
case "$code" in
  0) echo "BEAM TEST PASSED" ;;
  3) echo "BEAM TEST NOT FINISHED (see RUN CUT SHORT above)" ;;
  *) echo "BEAM TEST FAILED (exit $code)" ;;
esac
exit "$code"
