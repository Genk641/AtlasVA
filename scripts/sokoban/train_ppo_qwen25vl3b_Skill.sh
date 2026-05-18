#!/bin/bash
# ---------------------------------------------------------------
# Visual Skill Memory training script for Sokoban (Qwen2.5-VL-3B)
#
# Enables the multimodal self-evolving skill system:
#   Layer 1: Spatial heatmaps  (danger zones + goal affinity)
#   Layer 2: Visual exemplars  (annotated success/failure screenshots)
#   Layer 3: Compact text      (retained from original SkillRL)
#
# Heatmaps and exemplars evolve automatically each validation round.
# ---------------------------------------------------------------

set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_SILENT=true

PROJECT_NAME="vsm_sokoban"
EXPERIMENT_NAME="ppo_qwen25vl3b_vskill"

BASEDIR=$(pwd)
SCRIPTDIR=$(dirname "$0")
EXPERIMENT_DIR=${BASEDIR}/exps/${PROJECT_NAME}/${EXPERIMENT_NAME}
SAVE_CHECKPOINT_DIR=${EXPERIMENT_DIR}/verl_checkpoints
DATASET_TRAIN=${SCRIPTDIR}/train_sokoban_vision.yaml
DATASET_VAL=${SCRIPTDIR}/val_sokoban_vision.yaml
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
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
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
    data.max_prompt_length=5000 \
    data.max_response_length=4000 \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.model.path=${REF_MODEL_PATH} \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=2 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    trainer.total_training_steps=300 \
    skill_system.enable=False \
    visual_skill_system.enable=True \
    visual_skill_system.heatmap.enable=True \
    visual_skill_system.heatmap.ema_alpha=0.85 \
    visual_skill_system.heatmap.render_cell_px=40 \
    'visual_skill_system.heatmap.types=["danger","affinity"]' \
    visual_skill_system.exemplar.enable=True \
    visual_skill_system.exemplar.max_positive=3 \
    visual_skill_system.exemplar.max_negative=3 \
    visual_skill_system.exemplar.max_inject=4 \
    visual_skill_system.text_skills.enable=True \
    visual_skill_system.text_skills.skills_json_path=atlasva/skills/data/sokoban_skills.json \
    visual_skill_system.text_skills.retrieval_mode=template \
    visual_skill_system.text_skills.top_k=3 \
    visual_skill_system.visual_reward.enable=True \
    visual_skill_system.visual_reward.danger_weight=0.05 \
    visual_skill_system.visual_reward.affinity_weight=0.05 \
    visual_skill_system.dynamic_update.enable=True \
    visual_skill_system.dynamic_update.prune_after_n_updates=10 2>&1 | \
    tee ${EXPERIMENT_DIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}.log >(tee ${BASEDIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}.log >/dev/null)

# ---------------------------------------------------------------
# Phase 2: Resume from step-300 checkpoint, continue to step 400
# Uses resume_mode=auto to find the latest checkpoint in the same
# SAVE_CHECKPOINT_DIR written by Phase 1.
# ---------------------------------------------------------------
echo "===== Phase 2: resuming from checkpoint to 400 steps ====="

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
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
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
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME}_phase2 \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR} \
    trainer.validation_data_dir=${EXPERIMENT_DIR}/validation \
    trainer.rollout_data_dir=${EXPERIMENT_DIR}/rollout_data \
    trainer.log_val_generations=0 \
    trainer.resume_mode=auto \
    data.max_prompt_length=5000 \
    data.max_response_length=4000 \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.model.path=${REF_MODEL_PATH} \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=2 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    trainer.total_training_steps=400 \
    skill_system.enable=False \
    visual_skill_system.enable=True \
    visual_skill_system.heatmap.enable=True \
    visual_skill_system.heatmap.ema_alpha=0.85 \
    visual_skill_system.heatmap.render_cell_px=40 \
    'visual_skill_system.heatmap.types=["danger","affinity"]' \
    visual_skill_system.exemplar.enable=True \
    visual_skill_system.exemplar.max_positive=3 \
    visual_skill_system.exemplar.max_negative=3 \
    visual_skill_system.exemplar.max_inject=4 \
    visual_skill_system.text_skills.enable=True \
    visual_skill_system.text_skills.skills_json_path=atlasva/skills/data/sokoban_skills.json \
    visual_skill_system.text_skills.retrieval_mode=template \
    visual_skill_system.text_skills.top_k=3 \
    visual_skill_system.visual_reward.enable=True \
    visual_skill_system.visual_reward.danger_weight=0.05 \
    visual_skill_system.visual_reward.affinity_weight=0.05 \
    visual_skill_system.dynamic_update.enable=True \
    visual_skill_system.dynamic_update.prune_after_n_updates=10 2>&1 | \
    tee ${EXPERIMENT_DIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}_phase2.log >(tee ${BASEDIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}_phase2.log >/dev/null)
