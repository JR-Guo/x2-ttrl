#!/bin/bash
# VHRL Phase 2: TTRL + R_outcome + Contrastive Visual Bonus on ChartQA
# Qwen2.5-VL-7B-Instruct, MetaX C500 (4x GPUs)
#
# VHRL reward = R_outcome + alpha * clip(visual_bonus, -1, 1)
# visual_bonus: within-batch contrastive evidence weighting per image group
# alpha=0.5 (stronger visual bonus signal)
#
# Usage:
#   bash examples/vhrl/chartqa_vhrl.sh             # full run (needs 4 free GPUs)
#   bash examples/vhrl/chartqa_vhrl.sh --smoke     # smoke test (5 steps)
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/vhrl/chartqa_vhrl.sh

set -x

SMOKE=false
EXTRA_ARGS=()
for arg in "$@"; do
  if [ "$arg" == "--smoke" ]; then
    SMOKE=true
  else
    EXTRA_ARGS+=("$arg")
  fi
done

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

MODEL_PATH=/data0/Users/jrguo_1/models/Qwen2.5-VL-7B-Instruct
TRAIN_DATA=/data0/Users/jrguo_1/datasets/ChartQA_vhrl/ttrl_200.parquet
VAL_DATA=/data0/Users/jrguo_1/datasets/ChartQA_vhrl/val.parquet

if [ "$SMOKE" = true ]; then
  TOTAL_EPOCHS=1
  TRAIN_BATCH=32
  N_SAMPLES=4
  SAVE_FREQ=12
  TEST_FREQ=6
  EXP_NAME=VHRL-ChartQA-vhrl-smoke
  echo "=== SMOKE TEST MODE ==="
else
  TOTAL_EPOCHS=15
  TRAIN_BATCH=32
  N_SAMPLES=8
  SAVE_FREQ=10
  TEST_FREQ=5
  EXP_NAME=VHRL-ChartQA-vhrl-alpha05-7B
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=4096 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=$N_SAMPLES \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    \
    algorithm.use_kl_in_reward=False \
    \
    reward_model.reward_manager=vhrl \
    +reward_model.reward_kwargs.vhrl_alpha=0.5 \
    +reward_model.reward_kwargs.min_contrast_n=1 \
    \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='VHRL' \
    trainer.experiment_name=$EXP_NAME \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir=/data0/Users/jrguo_1/checkpoints/VHRL/$EXP_NAME \
    "${EXTRA_ARGS[@]}"
