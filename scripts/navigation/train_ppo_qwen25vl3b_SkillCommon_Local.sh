#!/bin/bash
# ---------------------------------------------------------------
# PPO + Visual Atlas for Navigation (Qwen2.5-VL-3B)
# Mixed training on base + common_sense tasks.
#
# Two-process mode: a rendering server (serve.py) + a training process.
# The rendering server runs on localhost:${SERVE_PORT}.
#
# Visual Atlas notes:
#   - Heatmap & visual_reward ENABLED
#   - Exemplars & text skills ENABLED
# ---------------------------------------------------------------

set -x

SERVE_PORT=${SERVE_PORT:-8036}
SERVE_DEVICES=${SERVE_DEVICES:-'[0,1,2,3,4,5,6,7]'}
SERVE_MAX_ENVS=${SERVE_MAX_ENVS:-512}

# ===================== Training config =====================
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_SILENT=true

PROJECT_NAME="visual_skill_navigation_common_local"
EXPERIMENT_NAME="ppo_qwen25vl3b_vskill_common_local"

BASEDIR=$(pwd)
SCRIPTDIR=$(dirname "$0")
EXPERIMENT_DIR=${BASEDIR}/exps/${PROJECT_NAME}/${EXPERIMENT_NAME}
SAVE_CHECKPOINT_DIR=${EXPERIMENT_DIR}/verl_checkpoints
DATASET_TRAIN=${SCRIPTDIR}/train_navigation_base_common_local.yaml
DATASET_VAL=${SCRIPTDIR}/val_navigation_base_common_local.yaml
agent_loop_config_path=${BASEDIR}/atlasva/configs/agent.yaml
MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct
LOCAL_MODEL_PATH="${QWEN25_VL_3B_LOCAL_PATH:-$HOME/data/VLM/Qwen/models/Qwen2.5-VL-3B-Instruct}"
if [ -f "${LOCAL_MODEL_PATH}/config.json" ]; then
    REF_MODEL_PATH="${LOCAL_MODEL_PATH}"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
else
    REF_MODEL_PATH="${MODEL_ID}"
fi
mkdir -p ${EXPERIMENT_DIR}

# ===================== Start rendering server =====================
SERVE_LOG=${EXPERIMENT_DIR}/serve.log

echo "Starting rendering server on port ${SERVE_PORT} ..."
PYTHONUNBUFFERED=1 python3 -m atlasva.envs.navigation.serve \
    --port=${SERVE_PORT} \
    --devices="${SERVE_DEVICES}" \
    --max_envs=${SERVE_MAX_ENVS} \
    > "${SERVE_LOG}" 2>&1 &
SERVE_PID=$!
echo "Rendering server PID: ${SERVE_PID}"

cleanup() {
    echo "Shutting down rendering server (PID ${SERVE_PID}) ..."
    kill ${SERVE_PID} 2>/dev/null
    wait ${SERVE_PID} 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "Waiting for rendering server to become healthy ..."
for i in $(seq 1 60); do
    if curl -sf http://localhost:${SERVE_PORT}/health > /dev/null 2>&1; then
        echo "Rendering server is healthy."
        break
    fi
    if ! kill -0 ${SERVE_PID} 2>/dev/null; then
        echo "ERROR: rendering server exited unexpectedly. Check ${SERVE_LOG}"
        exit 1
    fi
    sleep 2
done
if ! curl -sf http://localhost:${SERVE_PORT}/health > /dev/null 2>&1; then
    echo "ERROR: rendering server did not become healthy within 120s. Check ${SERVE_LOG}"
    exit 1
fi

# ===================== PPO Training =====================
PYTHONUNBUFFERED=1 python3 -m atlasva.main_ppo \
    --config-path=${BASEDIR}/atlasva/configs \
    --config-name='atlasva_multiturn' \
    data.train_files=${DATASET_TRAIN} \
    data.val_files=${DATASET_VAL} \
    data.train_batch_size=128 \
    algorithm.adv_estimator=gae \
    algorithm.kl_ctrl.kl_coef=0.0 \
    actor_rollout_ref.model.path=${REF_MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra'] \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.mm-processor-cache-gb=0' \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$agent_loop_config_path \
    actor_rollout_ref.rollout.disable_log_stats=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR} \
    trainer.validation_data_dir=${EXPERIMENT_DIR}/validation \
    trainer.rollout_data_dir=${EXPERIMENT_DIR}/rollout_data \
    trainer.log_val_generations=0 \
    data.max_prompt_length=8192 \
    data.max_response_length=10000 \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.model.path=${REF_MODEL_PATH} \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=1 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    trainer.total_training_steps=400 \
    skill_system.enable=False \
    visual_skill_system.enable=True \
    visual_skill_system.heatmap.enable=True \
    visual_skill_system.heatmap.ema_alpha=0.85 \
    visual_skill_system.heatmap.render_cell_px=40 \
    'visual_skill_system.heatmap.types=["affinity"]' \
    visual_skill_system.exemplar.enable=True \
    visual_skill_system.exemplar.max_positive=2 \
    visual_skill_system.exemplar.max_negative=2 \
    visual_skill_system.exemplar.max_inject=1 \
    visual_skill_system.text_skills.enable=True \
    visual_skill_system.text_skills.skills_json_path=atlasva/skills/data/navigation_skills.json \
    visual_skill_system.text_skills.retrieval_mode=template \
    visual_skill_system.text_skills.top_k=3 \
    visual_skill_system.visual_reward.enable=True \
    visual_skill_system.visual_reward.danger_weight=0.05 \
    visual_skill_system.visual_reward.affinity_weight=0.05 \
    visual_skill_system.dynamic_update.enable=True \
    visual_skill_system.dynamic_update.prune_after_n_updates=10 2>&1 | \
    tee ${EXPERIMENT_DIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}.log >(tee ${BASEDIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}.log >/dev/null)
