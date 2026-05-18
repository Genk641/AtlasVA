#!/bin/bash
# ---------------------------------------------------------------
# Zero-shot PrimitiveSkill SwapTwoCube baseline: o3 (via OpenRouter)
# No training, no memory — screenshot + prompt evaluation only.
#
# Seeds and env config match scripts/primitive_skill/val_swap_vision_remote.yaml
# (seed range [40001, 50000), 4 turns, 2 actions/step, grounding_worldmodeling).
#
# Note: o3 is a reasoning model — response may take much longer than GPT-5 and
# reasoning tokens are billed even if the response is truncated. We therefore
# set a larger --max_tokens and a longer --llm_timeout by default, and keep
# --llm_max_retries 0 so we never re-bill accidentally.
#
# Override defaults from CLI, e.g.:
#   bash eval_o3_swap.sh --num_seeds 64 --concurrency 4
#   bash eval_o3_swap.sh --use_remote \
#        --base_urls http://10.0.2.166:8037 http://10.0.2.166:8038 http://10.0.2.166:8039
# ---------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

python3 "$SCRIPT_DIR/eval_primitive_skill_api.py" \
    --model o3 \
    --env_id SwapTwoCube \
    --num_seeds 256 \
    --seed_start 40001 \
    --max_turns 4 \
    --max_actions_per_step 2 \
    --action_sep "|" \
    --prompt_format grounding_worldmodeling \
    --temperature 1.0 \
    --max_tokens 4096 \
    --concurrency 4 \
    --llm_timeout 300 \
    --llm_max_retries 0 \
    --use_remote \
    --base_urls http://10.0.2.166:8037 http://10.0.2.166:8038 http://10.0.2.166:8039 \
    --output_dir "$PROJECT_ROOT/exps/giants/primitive_skill_swap_o3" \
    "$@"
