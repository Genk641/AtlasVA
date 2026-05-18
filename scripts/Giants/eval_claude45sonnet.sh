#!/bin/bash
# ---------------------------------------------------------------
# Zero-shot Sokoban baseline: Claude-4.5 Sonnet (via OpenRouter)
# No training, no memory — pure screenshot + prompt evaluation
# ---------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

python3 "$SCRIPT_DIR/eval_sokoban_api.py" \
    --model claude-4.5-sonnet \
    --num_seeds 256 \
    --seed_start 10001 \
    --max_turns 5 \
    --max_actions_per_step 3 \
    --prompt_format free_think \
    --temperature 0.0 \
    --max_tokens 512 \
    --concurrency 8 \
    --output_dir "$PROJECT_ROOT/exps/giants/sokoban_claude45sonnet" \
    "$@"
